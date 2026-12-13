/* uirvm_x64_packed.S: EXPERIMENTAL (branch asm; plans/uirvm-asm/PACKED.md). uir_rows on LANES points at once
 * (uir_rows_packed, called by uirvm.c's uir_run_lanes): the arena of a block, ld = LANES, i = 0, so the re (im)
 * part of a plane component for the block's points is one vector. Preprocess with -DLANES=4 (ymm, AVX2 + FMA)
 * or -DLANES=8 (zmm, AVX-512 F + DQ); System V ABI, ELF (Linux), GNU as.
 *
 * The scalar VM's structure (uirvm_x64.s): the loop, its branch table, the same callee-saved registers
 *
 *     rbx  w, the current row          r12  planes (+ 8 i)            r13  8 ld = VW: re to im of a component
 *     r14  out (output h at r14 + h r13)   r15  g->edges              rbp  g->rfactors
 *
 * and the frame: AVX2's vertex-run sum (6 components x re, im x 32 bytes; AVX-512 keeps it in zmm20-31), then g,
 * a and the tables' pointers (F_*).
 *
 * Complex values are SoA: a component is a pair of vectors (re, im). A product A B is (A.re B.re - A.im B.im,
 * A.re B.im + A.im B.re) (CMULP): the products and sums of the scalar VM's CMUL, so each lane is the scalar
 * VM's bit for bit. A row's constants (factors, couplings, weights) are the same in every lane: the scalar
 * code computes them, broadcast.
 *
 * Steps 2-4: every row but SOURCE and the kernels packed; those call uirvm.c's helpers, which run the C rows on
 * each lane in turn. */

#ifndef LANES
#define LANES PAC_UIR_PACKED                    /* a library build: the C's -DPAC_UIR_PACKED */
#endif
#if LANES == 4
#define V(n) ymm##n
#define VW 32
#elif LANES == 8
#define V(n) zmm##n
#define VW 64
#else
#error "LANES: 4 or 8"
#endif

    .intel_syntax noprefix

    /* uir_program and uir_arena (uirvm.h; uirvm.c asserts them) */
    .equ G_ROWS, 24
    .equ G_EDGES, 40
    .equ G_SCALES, 48
    .equ G_FACTORS, 56
    .equ G_LIST_FIRST, 104
    .equ G_LIST_FACTOR, 112
    .equ G_SCALESET_FIRST, 152
    .equ G_SCALESET_SCALE, 160
    .equ G_INSTANCE, 168
    .equ G_WEIGHTS, 176
    .equ G_RSCALES, 200
    .equ G_RFACTORS, 208
    .equ A_FORMS, 0
    .equ A_AMPLITUDES, 8
    .equ A_PLANES, 16
    .equ A_LD, 24
    .equ A_I, 32

    /* the frame: the lanes' vertex sums at [rsp] (6 x 16 bytes a lane), then these */
    .equ ACCB, 96 * LANES
    .equ F_G, ACCB
    .equ F_A, ACCB + 8
    .equ F_AMP, ACCB + 16
    .equ F_LIST_FIRST, ACCB + 24
    .equ F_LIST_FACTOR, ACCB + 32
    .equ F_WEIGHTS, ACCB + 40
    .equ F_FACTORS, ACCB + 48
    .equ F_FORMS, ACCB + 56
    .equ F_RSCALES, ACCB + 64
#ifndef UIR_KSTACK_BYTES
#define UIR_KSTACK_BYTES 0              /* the inlined kernels' scratch (uir_stubs.inc; a multiple of 64) */
#endif
    .equ F_KS, ACCB + 72                /* aligned up to 64 where used */
    .equ FRAME, ACCB + 72 + UIR_KSTACK_BYTES + 64   /* 8 (return) + 48 (6 pushes) + FRAME: 16-byte aligned */

/* r64 = the address of the first component (re) of edge r64's current: plane edge_start = 2 (edges[e] & 0x7fff) */
.macro EDGE_PLANE r64, r32
    mov \r32, [r15 + 4 * \r64]
    and \r32, 0x7fff
    imul \r64, r13
    lea \r64, [r12 + 4 * \r64]
.endm

/* r32 = the row's field D (bits 9-21 of the low half) */
.macro FIELD_D r32
    mov \r32, [rbx]
    shr \r32, 9
    and \r32, 0x1fff
.endm

/* the component at r: re, im vectors; and back */
.macro LOADV re, im, r
    vmovupd \re, [\r]
    vmovupd \im, [\r + r13]
.endm
.macro STOREV r, re, im
    vmovupd [\r], \re
    vmovupd [\r + r13], \im
.endm

/* (dre, dim) = A B, A = (are, aim), B = (bre, bim); t a scratch; the outputs distinct from the inputs */
.macro CMULP dre, dim, are, aim, bre, bim, t
    vmulpd \t, \aim, \bim
    vmulpd \dre, \are, \bre
    vsubpd \dre, \dre, \t
    vmulpd \t, \aim, \bre
    vmulpd \dim, \are, \bim
    vaddpd \dim, \dim, \t
.endm

/* the row's factor X: V6 = f.re, V7 = f.im (broadcast); xmm5 = (f.re, f.im), xmm4 = (f.im, f.re) (scalar) */
.macro FACTORP                         /* scratch: r10 */
    mov r10d, [rbx + 4]
    shr r10d, 26
    shl r10d, 4
    vbroadcastsd V(6), [rbp + r10]
    vbroadcastsd V(7), [rbp + r10 + 8]
    vmovupd xmm5, [rbp + r10]
    vpermilpd xmm4, xmm5, 1
.endm

    .text
    .globl uir_rows_packed
    .hidden uir_rows_packed
    .type uir_rows_packed, @function
    .p2align 4
uir_rows_packed:
    /* rdi = g, rsi = a, rdx = out */
    endbr64
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, FRAME
    mov [rsp + F_G], rdi
    mov [rsp + F_A], rsi
    mov r14, rdx
    mov rbx, [rdi + G_ROWS]
    mov r15, [rdi + G_EDGES]
    mov rbp, [rdi + G_RFACTORS]
    mov rax, [rdi + G_LIST_FIRST]
    mov [rsp + F_LIST_FIRST], rax
    mov rax, [rdi + G_LIST_FACTOR]
    mov [rsp + F_LIST_FACTOR], rax
    mov rax, [rdi + G_WEIGHTS]
    mov [rsp + F_WEIGHTS], rax
    mov rax, [rdi + G_FACTORS]
    mov [rsp + F_FACTORS], rax
    mov rax, [rdi + G_RSCALES]
    mov [rsp + F_RSCALES], rax
    mov r13, [rsi + A_LD]
    shl r13, 3
    mov rax, [rsi + A_I]
    shl rax, 3
    mov r12, [rsi + A_PLANES]
    add r12, rax
    mov rcx, [rsi + A_FORMS]
    add rcx, rax
    mov [rsp + F_FORMS], rcx
    add rax, [rsi + A_AMPLITUDES]
    mov [rsp + F_AMP], rax
    jmp .Lloop

.Lnext:
    add rbx, 8
.Lloop:
    mov eax, [rbx]
    and eax, 31                         /* UIR_OP */
    lea rdx, [rip + .Ltable]
    movsxd rcx, dword ptr [rdx + 4 * rax]
    add rcx, rdx
    notrack jmp rcx

/* ---- the rows that run per lane in C: fn(g, a, w) ------------------------------------------------------ */

.macro LANES_ROW fn
    vzeroupper
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    call \fn@PLT
    jmp .Lnext
.endm

.Lsource:               LANES_ROW uir_asm_lanes_source

.Lkernel:               /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
#ifdef UIR_STUBS
    /* the row's stub (g->instance[2 T]) inlined (uir_stubs.inc): rdi = its scale set, rsi = g->scales */
    mov eax, [rbx]
    shr eax, 22                         /* T */
    mov rdx, [rsp + F_G]
    mov rcx, [rdx + G_INSTANCE]
    mov r8d, [rcx + 8 * rax]            /* the stub */
    mov r9d, [rcx + 8 * rax + 4]        /* its scale set */
    mov rcx, [rdx + G_SCALESET_FIRST]
    mov r9d, [rcx + 4 * r9]
    mov rcx, [rdx + G_SCALESET_SCALE]
    lea rdi, [rcx + 4 * r9]
    mov rsi, [rdx + G_SCALES]
    cmp r8d, UIR_STUBS_COUNT
    jae .Lkernel_c
    lea rdx, [rip + .Lstubs_table]
    movsxd rcx, dword ptr [rdx + 4 * r8]
    add rcx, rdx
    notrack jmp rcx
#endif
.Lkernel_c:
    vzeroupper
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    call uir_asm_lanes_kernel@PLT
    test eax, eax
    jz .Lnext
    jmp .Lreturn                        /* the kernel's status */

#ifdef UIR_STUBS
#include "uir_stubs.inc"
#endif

/* ---- CLEAR: N components of edge D's current = 0 ---------------------------------------------------- */
.Lclear:
    FIELD_D eax
    EDGE_PLANE rax, eax
    movzx ecx, word ptr [rbx + 4]       /* N */
    test ecx, ecx
    jz .Lnext
    vxorpd xmm0, xmm0, xmm0             /* the whole V(0) */
    lea rdx, [r13 + r13]
1:  vmovupd [rax], V(0)
    vmovupd [rax + r13], V(0)
    add rax, rdx
    dec ecx
    jnz 1b
    jmp .Lnext

/* ---- CLEAR_AMPLITUDE: amplitude D = 0 --------------------------------------------------------------- */
.Lclear_amplitude:
    FIELD_D eax
    imul rax, r13
    mov rdx, [rsp + F_AMP]
    lea rax, [rdx + 2 * rax]
    vxorpd xmm0, xmm0, xmm0
    STOREV rax, V(0), V(0)
    jmp .Lnext

/* ---- SCALE: N (1-6) components of edge D's current = factor X x each (pacops' scale: rmul(f, c)) ---- */
.Lscale:
    movzx ecx, word ptr [rbx + 4]       /* N */
    lea edx, [rcx - 1]
    cmp edx, 5
    ja .Lnext                           /* 0, or more than 6 (compile refuses them) */
    FIELD_D eax
    EDGE_PLANE rax, eax
    FACTORP
    lea rdx, [r13 + r13]
1:  LOADV V(0), V(1), rax
    CMULP V(2), V(3), V(6), V(7), V(0), V(1), V(8)
    STOREV rax, V(2), V(3)
    add rax, rdx
    dec ecx
    jnz 1b
    jmp .Lnext

/* ---- COPY, SCATTER: the components (1-6, edge D's count) of edge L's current into edge D's ---------
 * rax = destination, rdx = source, ecx = n, r8 = the step; when the destination follows the source,
 * from the last component down (each source component read before it is written, as the C). */
.macro COPY_SETUP
    FIELD_D eax
    mov ecx, [r15 + 4 * rax]
    shr ecx, 23
    and ecx, 15                         /* edge_components(D) */
    lea edx, [rcx - 1]
    cmp edx, 5
    ja .Lnext                           /* refused by compile */
    EDGE_PLANE rax, eax
    mov edx, [rbx + 4]
    and edx, 0x1fff                     /* L */
    EDGE_PLANE rdx, edx
    lea r8, [r13 + r13]
    cmp rax, rdx
    jbe 2f
    lea r9d, [rcx - 1]
    imul r9, r8
    add rax, r9
    add rdx, r9
    neg r8
2:
    FACTORP
.endm

.Lcopy:                                 /* pacops' copy_row: 0 if the factor is 0, else rmul(f, c) */
    COPY_SETUP
    vxorpd xmm3, xmm3, xmm3
    vcmpeqpd xmm3, xmm5, xmm3           /* ordered: a NaN is not 0 */
    vmovmskpd esi, xmm3
    cmp esi, 3
    je 4f
3:  LOADV V(0), V(1), rdx
    CMULP V(2), V(3), V(6), V(7), V(0), V(1), V(8)
    STOREV rax, V(2), V(3)
    add rax, r8
    add rdx, r8
    dec ecx
    jnz 3b
    jmp .Lnext
4:  vxorpd xmm2, xmm2, xmm2
5:  STOREV rax, V(2), V(2)
    add rax, r8
    dec ecx
    jnz 5b
    jmp .Lnext

/* SCATTER (pacops' scatter): value = the source component x the factor, with scatter_value's cases
 * (f = 1: v; -1: -v; real: v f.re; imaginary: (-(v.im f.im), v.re f.im); else rmul(f, v)); SET (bit 6):
 * the destination = value, else old + value. V9 = the sign mask (case 1, 3) */
.macro SCATTER_LOOP case
3:  LOADV V(0), V(1), rdx
    .if \case == 0
    vmovapd V(2), V(0)
    vmovapd V(3), V(1)
    .elseif \case == 1
    vxorpd V(2), V(0), V(9)
    vxorpd V(3), V(1), V(9)
    .elseif \case == 2
    vmulpd V(2), V(0), V(6)
    vmulpd V(3), V(1), V(6)
    .elseif \case == 3
    vmulpd V(2), V(1), V(7)
    vxorpd V(2), V(2), V(9)
    vmulpd V(3), V(0), V(7)
    .else
    CMULP V(2), V(3), V(6), V(7), V(0), V(1), V(8)
    .endif
    test esi, esi
    jnz 4f
    LOADV V(10), V(11), rax
    vaddpd V(2), V(10), V(2)
    vaddpd V(3), V(11), V(3)
4:  STOREV rax, V(2), V(3)
    add rax, r8
    add rdx, r8
    dec ecx
    jnz 3b
    jmp .Lnext
.endm

.Lscatter:
    COPY_SETUP
    vbroadcastsd V(9), [rip + .LNEG]
    mov esi, [rbx]
    and esi, 64                         /* SET */
    vxorpd xmm3, xmm3, xmm3
    vucomisd xmm4, xmm3                 /* f.im == 0 (unordered: no) */
    jp .Lscatter_im
    jne .Lscatter_im
    vucomisd xmm5, [rip + .LONE]
    jp 6f
    je .Lscatter_one
6:  vucomisd xmm5, [rip + .LMINUS_ONE]
    jp .Lscatter_real
    je .Lscatter_minus_one
    jmp .Lscatter_real
.Lscatter_im:
    vucomisd xmm5, xmm3                 /* f.re == 0 */
    jp .Lscatter_general
    je .Lscatter_imaginary
    jmp .Lscatter_general
.Lscatter_one:          SCATTER_LOOP 0
.Lscatter_minus_one:    SCATTER_LOOP 1
.Lscatter_real:         SCATTER_LOOP 2
.Lscatter_imaginary:    SCATTER_LOOP 3
.Lscatter_general:      SCATTER_LOOP 4

/* ---- REDUCE: output D += weight N x |amplitude T (x scale X, unless 0x3f)|^2 (pacops' reduce_term:
 * acc + weight fma(a.re, a.re, a.im a.im)) ------------------------------------------------------------ */
.Lreduce:
    mov eax, [rbx]
    shr eax, 22                         /* T */
    imul rax, r13
    mov rdx, [rsp + F_AMP]
    lea rax, [rdx + 2 * rax]
    LOADV V(0), V(1), rax               /* a */
    mov ecx, [rbx + 4]
    shr ecx, 26                         /* X */
    cmp ecx, 0x3f
    je 1f
    shl ecx, 4
    mov rdx, [rsp + F_FACTORS]
    vbroadcastsd V(6), [rdx + rcx]
    vbroadcastsd V(7), [rdx + rcx + 8]
    CMULP V(2), V(3), V(6), V(7), V(0), V(1), V(4)   /* mul(a, s) */
    vmovapd V(0), V(2)
    vmovapd V(1), V(3)
1:  vmulpd V(2), V(1), V(1)             /* a.im a.im */
    vfmadd231pd V(2), V(0), V(0)        /* fma(a.re, a.re, a.im a.im) */
    movzx ecx, word ptr [rbx + 4]       /* N */
    mov rdx, [rsp + F_WEIGHTS]
    vbroadcastsd V(3), [rdx + 8 * rcx]
    vmulpd V(2), V(2), V(3)             /* weight x */
    FIELD_D eax
    imul rax, r13
    vmovupd V(3), [r14 + rax]
    vaddpd V(2), V(2), V(3)             /* acc + */
    vmovupd [r14 + rax], V(2)
    jmp .Lnext

/* ---- CLOSURE: amplitude D += sum_j rmul(rmul(l_j, r_j), rmul(cf_j, f)) over list T (0-6 components;
 * pacops' closure: re, im summed in component order). q = rmul(cf_j, f) is a constant: scalar, broadcast
 * to V10/V11; the amplitude in V8/V9 --------------------------------------------------------------------- */
.Lclosure:
    mov eax, [rbx]
    shr eax, 22                         /* T */
    mov rdx, [rsp + F_LIST_FIRST]
    mov r8d, [rdx + 4 * rax]            /* first */
    mov ecx, [rdx + 4 * rax + 4]
    sub ecx, r8d                        /* n */
    lea edx, [rcx - 1]
    cmp edx, 5
    ja .Lnext                           /* 0, or more than 6 (compile refuses them) */
    mov r9, [rsp + F_LIST_FACTOR]
    lea r9, [r9 + 4 * r8]               /* the component factors' indices */
    FACTORP
    mov edx, [rbx + 4]
    mov esi, edx
    and edx, 0x1fff                     /* L */
    EDGE_PLANE rdx, edx
    shr esi, 13
    and esi, 0x1fff                     /* R */
    EDGE_PLANE rsi, esi
    FIELD_D eax
    imul rax, r13
    mov r10, [rsp + F_AMP]
    lea r10, [r10 + 2 * rax]            /* the amplitude */
    LOADV V(8), V(9), r10
    lea r11, [r13 + r13]
1:  mov eax, [r9]
    shl eax, 4
    vmovddup xmm0, [rbp + rax]          /* cf */
    vmovddup xmm1, [rbp + rax + 8]
    vmulpd xmm2, xmm1, xmm4
    vmulpd xmm3, xmm0, xmm5
    vaddsubpd xmm3, xmm3, xmm2          /* q = rmul(cf, f) (the scalar VM's CMUL) */
    vbroadcastsd V(10), xmm3
    vpermilpd xmm2, xmm3, 1
    vbroadcastsd V(11), xmm2
    LOADV V(0), V(1), rdx               /* l */
    LOADV V(2), V(3), rsi               /* r */
    CMULP V(12), V(13), V(0), V(1), V(2), V(3), V(14)       /* p = rmul(l, r) */
    CMULP V(14), V(15), V(12), V(13), V(10), V(11), V(0)    /* t = rmul(p, q) */
    vaddpd V(8), V(8), V(14)
    vaddpd V(9), V(9), V(15)
    add rdx, r11
    add rsi, r11
    add r9, 4
    dec ecx
    jnz 1b
    STOREV r10, V(8), V(9)
    jmp .Lnext

/* ---- the vertices (uirvm.c's vertex_row, pacops' vertex_*; the scalar VM's, step by step in SoA): o = the
 * vertex of l (edge L) and r (edge R), acc_j += rmul(s, o_j), s = rmul(rscales[T], rfactors[X]) (scalar,
 * broadcast: V8, V9); at FIRST acc_j = SET ? -0 : the destination's component (-0 + c = c bit for bit); at LAST
 * acc into the destination. A run's sum (acc) is in zmm20-31 (AVX-512: component j's re in zmm(20 + 2 j), im in
 * zmm(21 + 2 j)) or in the frame (AVX2: [rsp + 64 j], re then im; ACCB = 384 bytes): validate allows only vertex
 * rows on one destination inside a run, so no other row runs between its rows.
 * rax = D's component 0, rdx = l_0, rsi = r_0, rdi = 2 r13 (one component), r10 a scratch pointer; V15 = the
 * sign mask (-0); o = (V10, V11), a product P = (V12, V13), V0-V4 the products' scratch. -------------------- */

/* dst = the address of component k (0-5) from base (rdi = one component) */
.macro CPTR dst, base, k
    .if \k == 0
    mov \dst, \base
    .elseif \k == 1
    lea \dst, [\base + rdi]
    .elseif \k == 2
    lea \dst, [\base + 2 * rdi]
    .elseif \k == 3
    lea \dst, [\base + 2 * rdi]
    add \dst, rdi
    .elseif \k == 4
    lea \dst, [\base + 4 * rdi]
    .else
    lea \dst, [\base + 4 * rdi]
    add \dst, rdi
    .endif
.endm

#if LANES == 8
.macro ACC_NEG0 j
    .if \j == 0
    vmovapd zmm20, zmm15
    vmovapd zmm21, zmm15
    .elseif \j == 1
    vmovapd zmm22, zmm15
    vmovapd zmm23, zmm15
    .elseif \j == 2
    vmovapd zmm24, zmm15
    vmovapd zmm25, zmm15
    .elseif \j == 3
    vmovapd zmm26, zmm15
    vmovapd zmm27, zmm15
    .elseif \j == 4
    vmovapd zmm28, zmm15
    vmovapd zmm29, zmm15
    .elseif \j == 5
    vmovapd zmm30, zmm15
    vmovapd zmm31, zmm15
    .endif
.endm
.macro ACC_LOAD j, r
    .if \j == 0
    vmovupd zmm20, [\r]
    vmovupd zmm21, [\r + r13]
    .elseif \j == 1
    vmovupd zmm22, [\r]
    vmovupd zmm23, [\r + r13]
    .elseif \j == 2
    vmovupd zmm24, [\r]
    vmovupd zmm25, [\r + r13]
    .elseif \j == 3
    vmovupd zmm26, [\r]
    vmovupd zmm27, [\r + r13]
    .elseif \j == 4
    vmovupd zmm28, [\r]
    vmovupd zmm29, [\r + r13]
    .elseif \j == 5
    vmovupd zmm30, [\r]
    vmovupd zmm31, [\r + r13]
    .endif
.endm
.macro ACC_STORE j, r
    .if \j == 0
    vmovupd [\r], zmm20
    vmovupd [\r + r13], zmm21
    .elseif \j == 1
    vmovupd [\r], zmm22
    vmovupd [\r + r13], zmm23
    .elseif \j == 2
    vmovupd [\r], zmm24
    vmovupd [\r + r13], zmm25
    .elseif \j == 3
    vmovupd [\r], zmm26
    vmovupd [\r + r13], zmm27
    .elseif \j == 4
    vmovupd [\r], zmm28
    vmovupd [\r + r13], zmm29
    .elseif \j == 5
    vmovupd [\r], zmm30
    vmovupd [\r + r13], zmm31
    .endif
.endm
.macro ACC_ADD j, cre, cim
    .if \j == 0
    vaddpd zmm20, zmm20, \cre
    vaddpd zmm21, zmm21, \cim
    .elseif \j == 1
    vaddpd zmm22, zmm22, \cre
    vaddpd zmm23, zmm23, \cim
    .elseif \j == 2
    vaddpd zmm24, zmm24, \cre
    vaddpd zmm25, zmm25, \cim
    .elseif \j == 3
    vaddpd zmm26, zmm26, \cre
    vaddpd zmm27, zmm27, \cim
    .elseif \j == 4
    vaddpd zmm28, zmm28, \cre
    vaddpd zmm29, zmm29, \cim
    .elseif \j == 5
    vaddpd zmm30, zmm30, \cre
    vaddpd zmm31, zmm31, \cim
    .endif
.endm
#else
.macro ACC_NEG0 j
    vmovupd [rsp + 64 * \j], V(15)
    vmovupd [rsp + 64 * \j + 32], V(15)
.endm
.macro ACC_LOAD j, r
    vmovupd V(0), [\r]
    vmovupd [rsp + 64 * \j], V(0)
    vmovupd V(0), [\r + r13]
    vmovupd [rsp + 64 * \j + 32], V(0)
.endm
.macro ACC_STORE j, r
    vmovupd V(0), [rsp + 64 * \j]
    vmovupd [\r], V(0)
    vmovupd V(0), [rsp + 64 * \j + 32]
    vmovupd [\r + r13], V(0)
.endm
.macro ACC_ADD j, cre, cim
    vaddpd \cre, \cre, [rsp + 64 * \j]
    vmovupd [rsp + 64 * \j], \cre
    vaddpd \cim, \cim, [rsp + 64 * \j + 32]
    vmovupd [rsp + 64 * \j + 32], \cim
.endm
#endif

.macro VSETUP n
    FIELD_D eax
    EDGE_PLANE rax, eax
    mov edx, [rbx + 4]
    mov esi, edx
    and edx, 0x1fff                     /* L */
    EDGE_PLANE rdx, edx
    shr esi, 13
    and esi, 0x1fff                     /* R */
    EDGE_PLANE rsi, esi
    lea rdi, [r13 + r13]
    mov ecx, [rbx]
    shr ecx, 22
    shl ecx, 4                          /* T */
    mov r10, [rsp + F_RSCALES]
    vmovddup xmm0, [r10 + rcx]
    vmovddup xmm1, [r10 + rcx + 8]
    mov ecx, [rbx + 4]
    shr ecx, 26
    shl ecx, 4                          /* X */
    vmovupd xmm2, [rbp + rcx]
    vpermilpd xmm3, xmm2, 1
    vmulpd xmm5, xmm1, xmm3             /* s = rmul(coupling, factor): the scalar VM's CMUL */
    vmulpd xmm4, xmm0, xmm2
    vaddsubpd xmm4, xmm4, xmm5
    vbroadcastsd V(8), xmm4
    vpermilpd xmm5, xmm4, 1
    vbroadcastsd V(9), xmm5
    vbroadcastsd V(15), [rip + .LNEG]
    mov ecx, [rbx]
    test ecx, 0x80                      /* FIRST */
    jz 9f
    test ecx, 0x40                      /* SET */
    jz 8f
    .irp j, 0, 1, 2, 3, 4, 5
    .if \j < \n
    ACC_NEG0 \j
    .endif
    .endr
    jmp 9f
8:
    .irp j, 0, 1, 2, 3, 4, 5
    .if \j < \n
    CPTR r10, rax, \j
    ACC_LOAD \j, r10
    .endif
    .endr
9:
.endm

/* LAST: acc into the destination */
.macro VEND n
    test dword ptr [rbx], 0x100
    jz .Lnext
    .irp j, 0, 1, 2, 3, 4, 5
    .if \j < \n
    CPTR r10, rax, \j
    ACC_STORE \j, r10
    .endif
    .endr
    jmp .Lnext
.endm

/* (dre, dim) = rmul(l_a, r_b) (scratch V0-V4) */
.macro PROD dre, dim, a, b
    CPTR r10, rdx, \a
    LOADV V(0), V(1), r10
    CPTR r10, rsi, \b
    LOADV V(2), V(3), r10
    CMULP \dre, \dim, V(0), V(1), V(2), V(3), V(4)
.endm

/* acc_j += rmul(s, o), o = (V10, V11) (scratch V0-V2) */
.macro OUT j
    CMULP V(0), V(1), V(8), V(9), V(10), V(11), V(2)
    ACC_ADD \j, V(0), V(1)
.endm

/* o += i P (the scalar VM's addsub(o, swap(P))): o.re - P.im, o.im + P.re */
.macro O_ADD_IP
    vsubpd V(10), V(10), V(13)
    vaddpd V(11), V(11), V(12)
.endm

.Lv_weyl_vector_a:
    VSETUP 2
    /* o0 = ((-i l0 r3 - i l1 r1) + l1 r2) + i l0 r0 */
    PROD V(12), V(13), 0, 3
    vmovapd V(10), V(13)
    vxorpd V(11), V(12), V(15)          /* rneg(rmul_i(P03)) = (P.im, -P.re) */
    PROD V(12), V(13), 1, 1
    vxorpd V(14), V(13), V(15)
    vsubpd V(10), V(10), V(14)          /* - rmul_i(P11) = - (-P.im, P.re) */
    vsubpd V(11), V(11), V(12)
    PROD V(12), V(13), 1, 2
    vaddpd V(10), V(10), V(12)
    vaddpd V(11), V(11), V(13)
    PROD V(12), V(13), 0, 0
    O_ADD_IP
    OUT 0
    /* o1 = ((-l0 r2 - i l0 r1) + i l1 r0) + i l1 r3 */
    PROD V(12), V(13), 0, 2
    vxorpd V(10), V(12), V(15)
    vxorpd V(11), V(13), V(15)
    PROD V(12), V(13), 0, 1
    vxorpd V(14), V(13), V(15)
    vsubpd V(10), V(10), V(14)
    vsubpd V(11), V(11), V(12)
    PROD V(12), V(13), 1, 0
    O_ADD_IP
    PROD V(12), V(13), 1, 3
    O_ADD_IP
    OUT 1
    VEND 2

.Lv_weyl_vector_b:
    VSETUP 2
    /* o0 = ((-l1 r2 + i l0 r0) + i l0 r3) + i l1 r1 */
    PROD V(12), V(13), 1, 2
    vxorpd V(10), V(12), V(15)
    vxorpd V(11), V(13), V(15)
    PROD V(12), V(13), 0, 0
    O_ADD_IP
    PROD V(12), V(13), 0, 3
    O_ADD_IP
    PROD V(12), V(13), 1, 1
    O_ADD_IP
    OUT 0
    /* o1 = ((-i l1 r3 + l0 r2) + i l0 r1) + i l1 r0 */
    PROD V(12), V(13), 1, 3
    vmovapd V(10), V(13)
    vxorpd V(11), V(12), V(15)
    PROD V(12), V(13), 0, 2
    vaddpd V(10), V(10), V(12)
    vaddpd V(11), V(11), V(13)
    PROD V(12), V(13), 0, 1
    O_ADD_IP
    PROD V(12), V(13), 1, 0
    O_ADD_IP
    OUT 1
    VEND 2

/* o_j = (P(a0, b0) op1 P(a1, b1)) op2 P(a2, b2) */
.macro TV3 j, a0, b0, op1, a1, b1, op2, a2, b2
    PROD V(10), V(11), \a0, \b0
    PROD V(12), V(13), \a1, \b1
    \op1 V(10), V(10), V(12)
    \op1 V(11), V(11), V(13)
    PROD V(12), V(13), \a2, \b2
    \op2 V(10), V(10), V(12)
    \op2 V(11), V(11), V(13)
    OUT \j
.endm

.Lv_tensor_vector:
    VSETUP 4
    TV3 0, 0, 1, vaddpd, 1, 2, vaddpd, 2, 3
    TV3 1, 0, 0, vaddpd, 3, 2, vaddpd, 4, 3
    TV3 2, 1, 0, vsubpd, 3, 1, vaddpd, 5, 3
    TV3 3, 2, 0, vsubpd, 4, 1, vsubpd, 5, 2
    VEND 4

.macro WEDGE j, a, b
    PROD V(10), V(11), \a, \b
    PROD V(12), V(13), \b, \a
    vsubpd V(10), V(10), V(12)
    vsubpd V(11), V(11), V(13)
    OUT \j
.endm

.Lv_vector_wedge:
    VSETUP 6
    WEDGE 0, 0, 1
    WEDGE 1, 0, 2
    WEDGE 2, 0, 3
    WEDGE 3, 1, 2
    WEDGE 4, 1, 3
    WEDGE 5, 2, 3
    VEND 6

/* the three-vector vertices: rcx = u (L's form, component 0), r8 = u + 2 r13 (component 2); r9, r11 = v (R's).
 * The forms are per point (vectors). lr = (V12, V13), a = l.wl = (V5, V6), b = r.wr = (V7, V14) */
.macro FORMS_UV
    mov ecx, [rbx + 4]
    mov r9d, ecx
    and ecx, 0x1fff
    mov ecx, [r15 + 4 * rcx]
    shr ecx, 15
    and ecx, 0xff
    shl ecx, 2
    imul rcx, r13
    add rcx, [rsp + F_FORMS]
    lea r8, [rcx + 2 * r13]
    shr r9d, 13
    and r9d, 0x1fff
    mov r9d, [r15 + 4 * r9]
    shr r9d, 15
    and r9d, 0xff
    shl r9d, 2
    imul r9, r13
    add r9, [rsp + F_FORMS]
    lea r11, [r9 + 2 * r13]
.endm

/* the address of a form's component j */
.macro FC dst, base, base2, j
    .if \j == 0
    lea \dst, [\base]
    .elseif \j == 1
    lea \dst, [\base + r13]
    .elseif \j == 2
    lea \dst, [\base2]
    .else
    lea \dst, [\base2 + r13]
    .endif
.endm

/* lr = dot(l, r) = ((P00 - P11) - P22) - P33 into (V12, V13) (o's registers as scratch) */
.macro DOT_LR
    PROD V(12), V(13), 0, 0
    .irp k, 1, 2, 3
    PROD V(10), V(11), \k, \k
    vsubpd V(12), V(12), V(10)
    vsubpd V(13), V(13), V(11)
    .endr
.endm

/* (dre, dim) = dot_real(x (base xb), w) = (((x0 w0 - x1 w1) - x2 w2) - x3 w3); w_j a vector from `wj` (in V2) */
.macro DOT_REAL dre, dim, xb, wj
    .irp j, 0, 1, 2, 3
    CPTR r10, \xb, \j
    LOADV V(0), V(1), r10
    \wj \j
    .if \j == 0
    vmulpd \dre, V(0), V(2)
    vmulpd \dim, V(1), V(2)
    .else
    vmulpd V(0), V(0), V(2)
    vmulpd V(1), V(1), V(2)
    vsubpd \dre, \dre, V(0)
    vsubpd \dim, \dim, V(1)
    .endif
    .endr
.endm

.macro W_V j                            /* v_j */
    FC r10, r9, r11, \j
    vmovupd V(2), [r10]
.endm
.macro W_U j                            /* u_j */
    FC r10, rcx, r8, \j
    vmovupd V(2), [r10]
.endm
.macro W_UV2 j                          /* (v_j + v_j) + u_j: pacops' u + 2 v */
    FC r10, r9, r11, \j
    vmovupd V(2), [r10]
    vaddpd V(2), V(2), V(2)
    FC r10, rcx, r8, \j
    vaddpd V(2), V(2), [r10]
.endm
.macro W_2UV j                          /* (u_j + u_j) + v_j */
    FC r10, rcx, r8, \j
    vmovupd V(2), [r10]
    vaddpd V(2), V(2), V(2)
    FC r10, r9, r11, \j
    vaddpd V(2), V(2), [r10]
.endm

/* o_j = radd(rmulr(lr, u_j - v_j), d (x 2 if `twice`)), d = rmul(a, r_j) - rmul(b, l_j), rmul(b, l_j)
 * subtracted part by part (the scalar CMUL's operations; AVX2 has no register to spare) */
.macro THREE_OUT j, twice
    FC r10, rcx, r8, \j
    vmovupd V(0), [r10]
    FC r10, r9, r11, \j
    vsubpd V(0), V(0), [r10]            /* u_j - v_j */
    vmulpd V(10), V(12), V(0)           /* rmulr(lr, u_j - v_j) */
    vmulpd V(11), V(13), V(0)
    CPTR r10, rsi, \j
    LOADV V(1), V(2), r10
    CMULP V(3), V(4), V(5), V(6), V(1), V(2), V(0)  /* rmul(a, r_j) */
    CPTR r10, rdx, \j
    LOADV V(1), V(2), r10               /* l_j */
    vmulpd V(0), V(14), V(2)            /* rmul(b, l_j).re = b.re l.re - b.im l.im */
    vmulpd V(15), V(7), V(1)
    vsubpd V(15), V(15), V(0)
    vsubpd V(3), V(3), V(15)
    vmulpd V(0), V(14), V(1)            /* .im = b.re l.im + b.im l.re */
    vmulpd V(15), V(7), V(2)
    vaddpd V(15), V(15), V(0)
    vsubpd V(4), V(4), V(15)
    .if \twice
    vaddpd V(3), V(3), V(3)             /* rmulr(, 2): exact */
    vaddpd V(4), V(4), V(4)
    .endif
    vaddpd V(10), V(10), V(3)
    vaddpd V(11), V(11), V(4)
    OUT \j
.endm

.macro THREE wl, wr, twice
    VSETUP 4
    FORMS_UV
    DOT_LR
    DOT_REAL V(5), V(6), rdx, \wl       /* l.v (l.(u + 2 v)) */
    DOT_REAL V(7), V(14), rsi, \wr      /* r.u (r.(2 u + v)) */
    .irp j, 0, 1, 2, 3
    THREE_OUT \j, \twice
    .endr
    VEND 4
.endm

.Lv_three_vector:
    THREE W_V, W_U, 1

.Lv_three_vector_full:
    THREE W_UV2, W_2UV, 0

/* ---- the propagators (pacops' propagator_*; the scalar VM's .Lp_*, step by step in SoA): k = form
 * edge_form(D) (rcx = component 0, r8 = component 2; read as memory operands), n = 1 / (((k0 k0 - k1 k1) -
 * k2 k2) - k3 k3) in V12, the numerators o from the current's components (x k a multiply, i z a swap and a
 * sign, the scalar VM's x addsub y = (x.re - y.re, x.im + y.im)), then out = rmul(s, o), s = f n (vector:
 * rmul(f, -i) n). V15 = the sign mask. -------------------------------------------------------------------- */
#define K0 [rcx]
#define K1 [rcx + r13]
#define K2 [r8]
#define K3 [r8 + r13]

.macro PROPAGATOR_SETUP
    FIELD_D eax
    mov ecx, eax
    EDGE_PLANE rax, eax
    mov ecx, [r15 + 4 * rcx]
    shr ecx, 15
    and ecx, 0xff                       /* edge_form(D) */
    shl ecx, 2
    imul rcx, r13
    add rcx, [rsp + F_FORMS]            /* the form's component 0 */
    lea r8, [rcx + 2 * r13]
    vmovupd V(0), K0
    vmulpd V(0), V(0), K0
    vmovupd V(1), K1
    vmulpd V(1), V(1), K1
    vsubpd V(0), V(0), V(1)
    vmovupd V(1), K2
    vmulpd V(1), V(1), K2
    vsubpd V(0), V(0), V(1)
    vmovupd V(1), K3
    vmulpd V(1), V(1), K3
    vsubpd V(0), V(0), V(1)
    vbroadcastsd V(12), [rip + .LONE]
    vdivpd V(12), V(12), V(0)           /* n */
    FACTORP
.endm

/* c0 = (V0, V1) at rax, c1 = (V2, V3) at rdx; s = rmulr(f, n) in V6/V7 */
.macro WEYL_SETUP
    PROPAGATOR_SETUP
    vmulpd V(6), V(6), V(12)
    vmulpd V(7), V(7), V(12)
    lea rdx, [rax + 2 * r13]
    LOADV V(0), V(1), rax
    LOADV V(2), V(3), rdx
    vbroadcastsd V(15), [rip + .LNEG]
.endm

/* out0 = rmul(s, o0 (V4, V5)), out1 = rmul(s, o1 (V8, V9)) */
.macro WEYL_STORE
    CMULP V(0), V(1), V(6), V(7), V(4), V(5), V(10)
    STOREV rax, V(0), V(1)
    CMULP V(2), V(3), V(6), V(7), V(8), V(9), V(10)
    STOREV rdx, V(2), V(3)
    jmp .Lnext
.endm

/* o += i (z k): z = (zre, zim), the scalar VM's addsub(o, swap(z) k) */
.macro ADD_I ore, oim, zre, zim, k
    vmulpd V(10), \zim, \k
    vmulpd V(11), \zre, \k
    vsubpd \ore, \ore, V(10)
    vaddpd \oim, \oim, V(11)
.endm

.Lp_weyl_a:                             /* c0 = (A, B) = (V0, V1), c1 = (C, D) = (V2, V3) */
    WEYL_SETUP
    /* o0 = ((-i c0 k3 - i c1 k1) + c1 k2) + i c0 k0 */
    vmulpd V(4), V(1), K3
    vmulpd V(5), V(0), K3
    vxorpd V(5), V(5), V(15)            /* rneg(rmul_i(c0 k3)) = (B k3, -(A k3)) */
    vmulpd V(10), V(3), K1
    vxorpd V(10), V(10), V(15)
    vmulpd V(11), V(2), K1              /* rmul_i(c1 k1) = (-(D k1), C k1) */
    vsubpd V(4), V(4), V(10)
    vsubpd V(5), V(5), V(11)
    vmulpd V(10), V(2), K2
    vmulpd V(11), V(3), K2
    vaddpd V(4), V(4), V(10)            /* + c1 k2 */
    vaddpd V(5), V(5), V(11)
    ADD_I V(4), V(5), V(0), V(1), K0    /* + i c0 k0 */
    /* o1 = ((-c0 k2 - i c0 k1) + i c1 k0) + i c1 k3 */
    vmulpd V(8), V(0), K2
    vxorpd V(8), V(8), V(15)
    vmulpd V(9), V(1), K2
    vxorpd V(9), V(9), V(15)            /* rneg(c0 k2) */
    vmulpd V(10), V(1), K1
    vxorpd V(10), V(10), V(15)
    vmulpd V(11), V(0), K1              /* rmul_i(c0 k1) */
    vsubpd V(8), V(8), V(10)
    vsubpd V(9), V(9), V(11)
    ADD_I V(8), V(9), V(2), V(3), K0    /* + i c1 k0 */
    ADD_I V(8), V(9), V(2), V(3), K3    /* + i c1 k3 */
    WEYL_STORE

.Lp_weyl_b:
    WEYL_SETUP
    /* o0 = ((-c1 k2 + i c0 k0) + i c0 k3) + i c1 k1 */
    vmulpd V(4), V(2), K2
    vxorpd V(4), V(4), V(15)
    vmulpd V(5), V(3), K2
    vxorpd V(5), V(5), V(15)            /* rneg(c1 k2) */
    ADD_I V(4), V(5), V(0), V(1), K0
    ADD_I V(4), V(5), V(0), V(1), K3
    ADD_I V(4), V(5), V(2), V(3), K1
    /* o1 = ((-i c1 k3 + c0 k2) + i c0 k1) + i c1 k0 */
    vmulpd V(8), V(3), K3
    vmulpd V(9), V(2), K3
    vxorpd V(9), V(9), V(15)            /* rneg(rmul_i(c1 k3)) = (D k3, -(C k3)) */
    vmulpd V(10), V(0), K2
    vmulpd V(11), V(1), K2
    vaddpd V(8), V(8), V(10)            /* + c0 k2 */
    vaddpd V(9), V(9), V(11)
    ADD_I V(8), V(9), V(0), V(1), K1
    ADD_I V(8), V(9), V(2), V(3), K0
    WEYL_STORE

.Lp_vector:                             /* out_j = rmul(s, c_j), s = rmulr(rmul(f, (0, -1)), n) */
    PROPAGATOR_SETUP
    vmovddup xmm8, xmm5                 /* rmul(f, -i): the scalar VM's CMUL, then broadcast */
    vpermilpd xmm9, xmm5, 3
    vmovapd xmm0, [rip + .LMINUS_I]
    vpermilpd xmm1, xmm0, 1
    vmulpd xmm2, xmm9, xmm1
    vmulpd xmm3, xmm8, xmm0
    vaddsubpd xmm3, xmm3, xmm2
    vbroadcastsd V(10), xmm3
    vpermilpd xmm2, xmm3, 1
    vbroadcastsd V(11), xmm2
    vmulpd V(10), V(10), V(12)
    vmulpd V(11), V(11), V(12)
    lea rdx, [r13 + r13]
    mov ecx, 4
1:  LOADV V(0), V(1), rax
    CMULP V(2), V(3), V(10), V(11), V(0), V(1), V(4)
    STOREV rax, V(2), V(3)
    add rax, rdx
    dec ecx
    jnz 1b
    jmp .Lnext

/* ---- END -------------------------------------------------------------------------------------------- */
.Lend:
    xor eax, eax
.Lreturn:
    add rsp, FRAME
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    vzeroupper
    ret
    .size uir_rows_packed, . - uir_rows_packed

    .section .rodata
    .p2align 4
.LMINUS_I:                              /* (0, -1) */
    .quad 0, 0xbff0000000000000
.LNEG:
    .quad 0x8000000000000000
.LONE:
    .quad 0x3ff0000000000000
.LMINUS_ONE:
    .quad 0xbff0000000000000

    .p2align 2
.Ltable:                                /* by opcode (uirvm.h): the branch's offset from .Ltable */
    .long .Lv_weyl_vector_a - .Ltable       /*  0 V_WEYL_VECTOR_A */
    .long .Lv_weyl_vector_b - .Ltable       /*  1 V_WEYL_VECTOR_B */
    .long .Lv_tensor_vector - .Ltable       /*  2 V_TENSOR_VECTOR */
    .long .Lv_vector_wedge - .Ltable        /*  3 V_VECTOR_WEDGE */
    .long .Lv_three_vector - .Ltable        /*  4 V_THREE_VECTOR */
    .long .Lp_weyl_a - .Ltable              /*  5 P_WEYL_A */
    .long .Lp_weyl_b - .Ltable              /*  6 P_WEYL_B */
    .long .Lp_vector - .Ltable              /*  7 P_VECTOR */
    .long .Lclosure - .Ltable               /*  8 CLOSURE */
    .long .Lscale - .Ltable                 /*  9 SCALE */
    .long .Lclear - .Ltable                 /* 10 CLEAR */
    .long .Lkernel - .Ltable                /* 11 KERNEL */
    .long .Lkernel - .Ltable                /* 12 KERNEL_DIRECT */
    .long .Lsource - .Ltable                /* 13 SOURCE */
    .long .Lclear_amplitude - .Ltable       /* 14 CLEAR_AMPLITUDE */
    .long .Lcopy - .Ltable                  /* 15 COPY */
    .long .Lscatter - .Ltable               /* 16 SCATTER */
    .long .Lreduce - .Ltable                /* 17 REDUCE */
    .long .Lv_three_vector_full - .Ltable   /* 18 V_THREE_VECTOR_FULL */
    .rept 12                                /* 19-30: not opcodes (validate refuses them) */
    .long .Lkernel - .Ltable
    .endr
    .long .Lend - .Ltable                   /* 31 END */

    .section .note.GNU-stack, "", @progbits
