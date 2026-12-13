/* uirvm_x64_mixed.S: EXPERIMENTAL (branch asm; plans/uirvm-asm/SPLIT.md). The mixed packed VM: uir_rows on a
 * block of LANES points at once in the GPU's mixed precision (PAC_MIXED, uirvm.c built with PAC_MIXED_CPU):
 * the planes are floats, so the re (im) part of a plane component for the block's points is one vector of
 * LANES floats (ymm: 8, zmm: 16), twice the f64 packed VM's points (uirvm_x64_packed.S) in the same registers;
 * the amplitudes and outputs are doubles, two vectors a part (the low and the high half of the block). Called
 * by uirvm.c's uir_run_lanes (uir_rows_packed). Preprocess with -DLANES=8 (ymm, AVX2 + FMA) or -DLANES=16
 * (zmm, AVX-512 F + DQ); System V ABI, ELF (Linux), GNU as.
 *
 * The f64 packed VM's structure and registers:
 *
 *     rbx  w, the current row          r12  planes (+ 4 i)            r13  4 ld = VW: re to im of a component
 *     r14  out (output h at r14 + 2 h r13)   r15  g->edges            rbp  g->rfactors (floats)
 *
 * and the frame: AVX2's vertex-run sum (AVX-512 keeps it in zmm20-31), g, a and the tables' pointers (F_*),
 * and the scratch of the propagators and the three-vector vertices (k, u and v rounded to floats). Each lane computes uirvm.c's PAC_MIXED rows bit for bit: the same float
 * operations in the same order (rmul's products and sums, no contraction), the amplitudes' sums in double.
 *
 * Every row but SOURCE and the kernels here; SOURCE calls uirvm.c's helper, which runs the C row on each lane in
 * turn. A kernel row runs its stub inlined (UIR_STUBS: uir_stubs.inc, codegen/compile_vm_packed.py's
 * inline_stub_mixed: symjit's f64 SIMD body on each half of the block), or the f64 C stub lane by lane. The vertex
 * sums are floats (PAC_MIXED without PAC_ACC64). */

#ifndef LANES
#define LANES PAC_UIR_PACKED                    /* a library build: the C's -DPAC_UIR_PACKED */
#endif
#if LANES == 8
#define V(n) ymm##n
#define H(n) xmm##n                             /* half a vector: 4 floats, widened to V(n)'s 4 doubles */
#define VW 32
#elif LANES == 16
#define V(n) zmm##n
#define H(n) ymm##n
#define VW 64
#else
#error "LANES: 8 or 16"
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

    /* the frame: the vertex run's sum at [rsp] (6 components x re, im x VW; AVX2), then these */
    .equ ACCB, 12 * VW                  /* AVX2: the vertex sums (AVX-512: zmm20-31) */
    .equ F_G, ACCB
    .equ F_A, ACCB + 8
    .equ F_AMP, ACCB + 16
    .equ F_LIST_FIRST, ACCB + 24
    .equ F_LIST_FACTOR, ACCB + 32
    .equ F_WEIGHTS, ACCB + 40
    .equ F_FACTORS, ACCB + 48
    .equ F_FORMS, ACCB + 56
    .equ F_RSCALES, ACCB + 64
    .equ F_K, ACCB + 72                 /* a propagator's k rounded to floats: 4 vectors */
    .equ F_N, F_K + 4 * VW              /* and its (float) 1 / (k.k) */
    .equ F_U, F_N + VW                  /* a three-vector vertex's forms rounded to floats: 4 vectors each */
    .equ F_V, F_U + 4 * VW
#ifndef UIR_KSTACK_BYTES
#define UIR_KSTACK_BYTES 0              /* the inlined kernels' scratch (uir_stubs.inc; a multiple of 64) */
#endif
    .equ F_KS, F_V + 4 * VW             /* aligned up to 64 where used */
    .equ FRAME, F_KS + UIR_KSTACK_BYTES + 64           /* 8 (return) + 48 (6 pushes) + FRAME: 16-byte aligned */

/* r64 = the address of the first component (re) of edge r64's current: plane edge_start = 2 (edges[e] & 0x7fff),
 * at 2 edge_start ld floats = 4 (edges[e] & 0x7fff) r13 bytes (as the f64 VM's, with r13 = 4 ld) */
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

/* the address of amplitude r64's re part (its low half; the high half at + r13, im at + 2 r13): amplitude t's
 * re at 2 t ld doubles = 4 t r13 bytes */
.macro AMP_ADDR r64
    imul \r64, r13
    shl \r64, 2
    add \r64, [rsp + F_AMP]
.endm

/* the component at r: re, im vectors; and back */
.macro LOADV re, im, r
    vmovups \re, [\r]
    vmovups \im, [\r + r13]
.endm
.macro STOREV r, re, im
    vmovups [\r], \re
    vmovups [\r + r13], \im
.endm

/* (dre, dim) = A B in floats, A = (are, aim), B = (bre, bim): rmul's (a.re b.re - a.im b.im,
 * a.re b.im + a.im b.re); t a scratch; the outputs distinct from the inputs */
.macro CMULP dre, dim, are, aim, bre, bim, t
    vmulps \t, \aim, \bim
    vmulps \dre, \are, \bre
    vsubps \dre, \dre, \t
    vmulps \t, \aim, \bre
    vmulps \dim, \are, \bim
    vaddps \dim, \dim, \t
.endm

/* the row's factor X (rfactors, floats): V6 = f.re, V7 = f.im (broadcast); xmm5 = (f.re, f.im, ..),
 * xmm4 = (f.im, f.re, ..) (scalar) */
.macro FACTORP                         /* scratch: r10 */
    mov r10d, [rbx + 4]
    shr r10d, 26
    shl r10d, 3
    vbroadcastss V(6), [rbp + r10]
    vbroadcastss V(7), [rbp + r10 + 4]
    vmovsd xmm5, [rbp + r10]
    vpermilps xmm4, xmm5, 0xe1
.endm

/* d (doubles) += the floats of s's low half (sh: its half register), widened; t (th its half) a scratch */
.macro ADD_LOW d, s, sh, t
    vcvtps2pd \t, \sh
    vaddpd \d, \d, \t
.endm
/* d += the floats of s's high half, widened */
.macro ADD_HIGH d, s, t, th
#if LANES == 16
    vextractf32x8 \th, \s, 1
#else
    vextractf128 \th, \s, 1
#endif
    vcvtps2pd \t, \th
    vaddpd \d, \d, \t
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
    shl r13, 2
    mov rax, [rsi + A_I]
    lea rcx, [4 * rax]
    mov r12, [rsi + A_PLANES]
    add r12, rcx
    shl rax, 3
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
    /* the row's stub (g->instance[2 T]) inlined (uir_stubs.inc, the f64 kernels): rdi = its scale set,
     * rsi = g->scales */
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
    vxorps xmm0, xmm0, xmm0             /* the whole V(0) */
    lea rdx, [r13 + r13]
1:  vmovups [rax], V(0)
    vmovups [rax + r13], V(0)
    add rax, rdx
    dec ecx
    jnz 1b
    jmp .Lnext

/* ---- CLEAR_AMPLITUDE: amplitude D = 0 (doubles: re's halves, then im's) ----------------------------- */
.Lclear_amplitude:
    FIELD_D eax
    AMP_ADDR rax
    vxorps xmm0, xmm0, xmm0
    vmovupd [rax], V(0)
    vmovupd [rax + r13], V(0)
    lea rax, [rax + 2 * r13]
    vmovupd [rax], V(0)
    vmovupd [rax + r13], V(0)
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

.Lcopy:                                 /* pacops' copy_row: 0 if the factor is 0, else rmul(c, f) */
    COPY_SETUP
    vxorps xmm3, xmm3, xmm3
    vcmpeqps xmm3, xmm5, xmm3           /* ordered: a NaN is not 0 */
    vmovmskps esi, xmm3
    and esi, 3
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
4:  vxorps xmm2, xmm2, xmm2
5:  STOREV rax, V(2), V(2)
    add rax, r8
    dec ecx
    jnz 5b
    jmp .Lnext

/* SCATTER (pacops' scatter): value = the source component x the factor, with scatter_value's cases
 * (f = 1: v; -1: -v; real: v f.re; imaginary: (-(v.im f.im), v.re f.im); else rmul(v, f)); SET (bit 6):
 * the destination = value, else old + value. V9 = the sign mask (case 1, 3) */
.macro SCATTER_LOOP case
3:  LOADV V(0), V(1), rdx
    .if \case == 0
    vmovaps V(2), V(0)
    vmovaps V(3), V(1)
    .elseif \case == 1
    vxorps V(2), V(0), V(9)
    vxorps V(3), V(1), V(9)
    .elseif \case == 2
    vmulps V(2), V(0), V(6)
    vmulps V(3), V(1), V(6)
    .elseif \case == 3
    vmulps V(2), V(1), V(7)
    vxorps V(2), V(2), V(9)
    vmulps V(3), V(0), V(7)
    .else
    CMULP V(2), V(3), V(6), V(7), V(0), V(1), V(8)
    .endif
    test esi, esi
    jnz 4f
    LOADV V(10), V(11), rax
    vaddps V(2), V(10), V(2)
    vaddps V(3), V(11), V(3)
4:  STOREV rax, V(2), V(3)
    add rax, r8
    add rdx, r8
    dec ecx
    jnz 3b
    jmp .Lnext
.endm

.Lscatter:
    COPY_SETUP
    vbroadcastss V(9), [rip + .LNEG]
    mov esi, [rbx]
    and esi, 64                         /* SET */
    vxorps xmm3, xmm3, xmm3
    vucomiss xmm4, xmm3                 /* f.im == 0 (unordered: no) */
    jp .Lscatter_im
    jne .Lscatter_im
    vucomiss xmm5, [rip + .LONE]
    jp 6f
    je .Lscatter_one
6:  vucomiss xmm5, [rip + .LMINUS_ONE]
    jp .Lscatter_real
    je .Lscatter_minus_one
    jmp .Lscatter_real
.Lscatter_im:
    vucomiss xmm5, xmm3                 /* f.re == 0 */
    jp .Lscatter_general
    je .Lscatter_imaginary
    jmp .Lscatter_general
.Lscatter_one:          SCATTER_LOOP 0
.Lscatter_minus_one:    SCATTER_LOOP 1
.Lscatter_real:         SCATTER_LOOP 2
.Lscatter_imaginary:    SCATTER_LOOP 3
.Lscatter_general:      SCATTER_LOOP 4

/* ---- REDUCE (doubles): output D += weight N x |amplitude T (x scale X, unless 0x3f; g->factors)|^2
 * (pacops' reduce_term: acc + weight fma(a.re, a.re, a.im a.im)), the block's two halves in turn ------- */
.macro REDUCE_HALF h
    .if \h == 0
    vmovupd V(0), [rax]                 /* a.re */
    vmovupd V(1), [rax + 2 * r13]       /* a.im */
    .else
    vmovupd V(0), [rax + r13]
    vmovupd V(1), [rdi + r13]
    .endif
    test r8d, r8d
    jz 1f
    vmulpd V(4), V(1), V(7)             /* mul(a, s) = (a.re s.re - a.im s.im, a.re s.im + a.im s.re) */
    vmulpd V(2), V(0), V(6)
    vsubpd V(2), V(2), V(4)
    vmulpd V(4), V(1), V(6)
    vmulpd V(3), V(0), V(7)
    vaddpd V(3), V(3), V(4)
    vmovapd V(0), V(2)
    vmovapd V(1), V(3)
1:  vmulpd V(2), V(1), V(1)             /* a.im a.im */
    vfmadd231pd V(2), V(0), V(0)        /* fma(a.re, a.re, a.im a.im) */
    vmulpd V(2), V(2), V(8)             /* weight x */
    .if \h == 0
    vaddpd V(2), V(2), [rsi]            /* acc + */
    vmovupd [rsi], V(2)
    .else
    vaddpd V(2), V(2), [rsi + r13]
    vmovupd [rsi + r13], V(2)
    .endif
.endm

.Lreduce:
    mov eax, [rbx]
    shr eax, 22                         /* T */
    AMP_ADDR rax
    lea rdi, [rax + 2 * r13]            /* a.im's low half */
    mov ecx, [rbx + 4]
    shr ecx, 26                         /* X */
    xor r8d, r8d
    cmp ecx, 0x3f
    je 2f
    mov r8d, 1
    shl ecx, 4
    mov rdx, [rsp + F_FACTORS]
    vbroadcastsd V(6), [rdx + rcx]
    vbroadcastsd V(7), [rdx + rcx + 8]
2:  movzx ecx, word ptr [rbx + 4]       /* N */
    mov rdx, [rsp + F_WEIGHTS]
    vbroadcastsd V(8), [rdx + 8 * rcx]
    FIELD_D esi
    imul rsi, r13
    lea rsi, [r14 + 2 * rsi]            /* output D's low half */
    REDUCE_HALF 0
    REDUCE_HALF 1
    jmp .Lnext

/* ---- CLOSURE: amplitude D += sum_j (double) rmul(rmul(l_j, r_j), rmul(cf_j, f)) over list T (0-6
 * components; pacops' closure: re, im summed in component order, in double). q = rmul(cf_j, f) is a constant:
 * scalar, broadcast to V10/V11; the amplitude's halves in V6, V7 (re) and V8, V9 (im) ------------------- */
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
    AMP_ADDR rax
    mov r10, rax                        /* the amplitude's re, low half */
    lea rdi, [rax + 2 * r13]            /* its im */
    vmovupd V(6), [r10]
    vmovupd V(7), [r10 + r13]
    vmovupd V(8), [rdi]
    vmovupd V(9), [rdi + r13]
    lea r11, [r13 + r13]
1:  mov eax, [r9]
    vbroadcastss xmm0, [rbp + 8 * rax]  /* cf */
    vbroadcastss xmm1, [rbp + 8 * rax + 4]
    vmulps xmm2, xmm1, xmm4
    vmulps xmm3, xmm0, xmm5
    vaddsubps xmm3, xmm3, xmm2          /* q = rmul(cf, f): (cf.re f.re - cf.im f.im, cf.re f.im + cf.im f.re) */
    vbroadcastss V(10), xmm3
    vmovshdup xmm2, xmm3
    vbroadcastss V(11), xmm2
    LOADV V(0), V(1), rdx               /* l */
    LOADV V(2), V(3), rsi               /* r */
    CMULP V(12), V(13), V(0), V(1), V(2), V(3), V(14)       /* p = rmul(l, r) */
    CMULP V(14), V(15), V(12), V(13), V(10), V(11), V(0)    /* t = rmul(p, q) */
    ADD_LOW V(6), V(14), H(14), V(0)
    ADD_HIGH V(7), V(14), V(1), H(1)
    ADD_LOW V(8), V(15), H(15), V(2)
    ADD_HIGH V(9), V(15), V(3), H(3)
    add rdx, r11
    add rsi, r11
    add r9, 4
    dec ecx
    jnz 1b
    vmovupd [r10], V(6)
    vmovupd [r10 + r13], V(7)
    vmovupd [rdi], V(8)
    vmovupd [rdi + r13], V(9)
    jmp .Lnext

/* ---- the vertices (uirvm.c's vertex_row, pacops' vertex_*; the f64 VM's in floats): o = the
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

#if LANES == 16
.macro ACC_NEG0 j
    .if \j == 0
    vmovaps zmm20, zmm15
    vmovaps zmm21, zmm15
    .elseif \j == 1
    vmovaps zmm22, zmm15
    vmovaps zmm23, zmm15
    .elseif \j == 2
    vmovaps zmm24, zmm15
    vmovaps zmm25, zmm15
    .elseif \j == 3
    vmovaps zmm26, zmm15
    vmovaps zmm27, zmm15
    .elseif \j == 4
    vmovaps zmm28, zmm15
    vmovaps zmm29, zmm15
    .elseif \j == 5
    vmovaps zmm30, zmm15
    vmovaps zmm31, zmm15
    .endif
.endm
.macro ACC_LOAD j, r
    .if \j == 0
    vmovups zmm20, [\r]
    vmovups zmm21, [\r + r13]
    .elseif \j == 1
    vmovups zmm22, [\r]
    vmovups zmm23, [\r + r13]
    .elseif \j == 2
    vmovups zmm24, [\r]
    vmovups zmm25, [\r + r13]
    .elseif \j == 3
    vmovups zmm26, [\r]
    vmovups zmm27, [\r + r13]
    .elseif \j == 4
    vmovups zmm28, [\r]
    vmovups zmm29, [\r + r13]
    .elseif \j == 5
    vmovups zmm30, [\r]
    vmovups zmm31, [\r + r13]
    .endif
.endm
.macro ACC_STORE j, r
    .if \j == 0
    vmovups [\r], zmm20
    vmovups [\r + r13], zmm21
    .elseif \j == 1
    vmovups [\r], zmm22
    vmovups [\r + r13], zmm23
    .elseif \j == 2
    vmovups [\r], zmm24
    vmovups [\r + r13], zmm25
    .elseif \j == 3
    vmovups [\r], zmm26
    vmovups [\r + r13], zmm27
    .elseif \j == 4
    vmovups [\r], zmm28
    vmovups [\r + r13], zmm29
    .elseif \j == 5
    vmovups [\r], zmm30
    vmovups [\r + r13], zmm31
    .endif
.endm
.macro ACC_ADD j, cre, cim
    .if \j == 0
    vaddps zmm20, zmm20, \cre
    vaddps zmm21, zmm21, \cim
    .elseif \j == 1
    vaddps zmm22, zmm22, \cre
    vaddps zmm23, zmm23, \cim
    .elseif \j == 2
    vaddps zmm24, zmm24, \cre
    vaddps zmm25, zmm25, \cim
    .elseif \j == 3
    vaddps zmm26, zmm26, \cre
    vaddps zmm27, zmm27, \cim
    .elseif \j == 4
    vaddps zmm28, zmm28, \cre
    vaddps zmm29, zmm29, \cim
    .elseif \j == 5
    vaddps zmm30, zmm30, \cre
    vaddps zmm31, zmm31, \cim
    .endif
.endm
#else
.macro ACC_NEG0 j
    vmovups [rsp + 64 * \j], V(15)
    vmovups [rsp + 64 * \j + 32], V(15)
.endm
.macro ACC_LOAD j, r
    vmovups V(0), [\r]
    vmovups [rsp + 64 * \j], V(0)
    vmovups V(0), [\r + r13]
    vmovups [rsp + 64 * \j + 32], V(0)
.endm
.macro ACC_STORE j, r
    vmovups V(0), [rsp + 64 * \j]
    vmovups [\r], V(0)
    vmovups V(0), [rsp + 64 * \j + 32]
    vmovups [\r + r13], V(0)
.endm
.macro ACC_ADD j, cre, cim
    vaddps \cre, \cre, [rsp + 64 * \j]
    vmovups [rsp + 64 * \j], \cre
    vaddps \cim, \cim, [rsp + 64 * \j + 32]
    vmovups [rsp + 64 * \j + 32], \cim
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
    shl ecx, 3                          /* T */
    mov r10, [rsp + F_RSCALES]
    vbroadcastss xmm0, [r10 + rcx]
    vbroadcastss xmm1, [r10 + rcx + 4]
    mov ecx, [rbx + 4]
    shr ecx, 26
    shl ecx, 3                          /* X */
    vmovsd xmm2, [rbp + rcx]
    vpermilps xmm3, xmm2, 0xe1
    vmulps xmm5, xmm1, xmm3             /* s = rmul(coupling, factor): the scalar VM's CMUL in floats */
    vmulps xmm4, xmm0, xmm2
    vaddsubps xmm4, xmm4, xmm5
    vbroadcastss V(8), xmm4
    vmovshdup xmm5, xmm4
    vbroadcastss V(9), xmm5
    vbroadcastss V(15), [rip + .LNEG]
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
    vsubps V(10), V(10), V(13)
    vaddps V(11), V(11), V(12)
.endm

.Lv_weyl_vector_a:
    VSETUP 2
    /* o0 = ((-i l0 r3 - i l1 r1) + l1 r2) + i l0 r0 */
    PROD V(12), V(13), 0, 3
    vmovaps V(10), V(13)
    vxorps V(11), V(12), V(15)          /* rneg(rmul_i(P03)) = (P.im, -P.re) */
    PROD V(12), V(13), 1, 1
    vxorps V(14), V(13), V(15)
    vsubps V(10), V(10), V(14)          /* - rmul_i(P11) = - (-P.im, P.re) */
    vsubps V(11), V(11), V(12)
    PROD V(12), V(13), 1, 2
    vaddps V(10), V(10), V(12)
    vaddps V(11), V(11), V(13)
    PROD V(12), V(13), 0, 0
    O_ADD_IP
    OUT 0
    /* o1 = ((-l0 r2 - i l0 r1) + i l1 r0) + i l1 r3 */
    PROD V(12), V(13), 0, 2
    vxorps V(10), V(12), V(15)
    vxorps V(11), V(13), V(15)
    PROD V(12), V(13), 0, 1
    vxorps V(14), V(13), V(15)
    vsubps V(10), V(10), V(14)
    vsubps V(11), V(11), V(12)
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
    vxorps V(10), V(12), V(15)
    vxorps V(11), V(13), V(15)
    PROD V(12), V(13), 0, 0
    O_ADD_IP
    PROD V(12), V(13), 0, 3
    O_ADD_IP
    PROD V(12), V(13), 1, 1
    O_ADD_IP
    OUT 0
    /* o1 = ((-i l1 r3 + l0 r2) + i l0 r1) + i l1 r0 */
    PROD V(12), V(13), 1, 3
    vmovaps V(10), V(13)
    vxorps V(11), V(12), V(15)
    PROD V(12), V(13), 0, 2
    vaddps V(10), V(10), V(12)
    vaddps V(11), V(11), V(13)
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
    TV3 0, 0, 1, vaddps, 1, 2, vaddps, 2, 3
    TV3 1, 0, 0, vaddps, 3, 2, vaddps, 4, 3
    TV3 2, 1, 0, vsubps, 3, 1, vaddps, 5, 3
    TV3 3, 2, 0, vsubps, 4, 1, vsubps, 5, 2
    VEND 4

.macro WEDGE j, a, b
    PROD V(10), V(11), \a, \b
    PROD V(12), V(13), \b, \a
    vsubps V(10), V(10), V(12)
    vsubps V(11), V(11), V(13)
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
/* the form at src (doubles, a block: component j at + 2 j r13, the high half + r13) rounded to floats into the
 * frame at rsp + off (load_form_r); src is moved */
.macro FORM_ROUND src, off
    .irp j, 0, 1, 2, 3
    vmovupd V(0), [\src]
    vcvtpd2ps H(0), V(0)
    vmovups [rsp + \off + \j * VW], H(0)
    vmovupd V(0), [\src + r13]
    vcvtpd2ps H(0), V(0)
    vmovups [rsp + \off + \j * VW + VW / 2], H(0)
    .if \j < 3
    lea \src, [\src + 2 * r13]
    .endif
    .endr
.endm

.macro FORMS_UV
    mov ecx, [rbx + 4]
    mov r9d, ecx
    and ecx, 0x1fff
    mov ecx, [r15 + 4 * rcx]
    shr ecx, 15
    and ecx, 0xff
    shl ecx, 3
    imul rcx, r13
    add rcx, [rsp + F_FORMS]
    FORM_ROUND rcx, F_U
    shr r9d, 13
    and r9d, 0x1fff
    mov r9d, [r15 + 4 * r9]
    shr r9d, 15
    and r9d, 0xff
    shl r9d, 3
    imul r9, r13
    add r9, [rsp + F_FORMS]
    FORM_ROUND r9, F_V
    lea rcx, [rsp + F_U]                /* u, rounded: component j at + j r13 (r13 = VW) */
    lea r8, [rsp + F_U + 2 * VW]
    lea r9, [rsp + F_V]
    lea r11, [rsp + F_V + 2 * VW]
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
    vsubps V(12), V(12), V(10)
    vsubps V(13), V(13), V(11)
    .endr
.endm

/* (dre, dim) = dot_real(x (base xb), w) = (((x0 w0 - x1 w1) - x2 w2) - x3 w3); w_j a vector from `wj` (in V2) */
.macro DOT_REAL dre, dim, xb, wj
    .irp j, 0, 1, 2, 3
    CPTR r10, \xb, \j
    LOADV V(0), V(1), r10
    \wj \j
    .if \j == 0
    vmulps \dre, V(0), V(2)
    vmulps \dim, V(1), V(2)
    .else
    vmulps V(0), V(0), V(2)
    vmulps V(1), V(1), V(2)
    vsubps \dre, \dre, V(0)
    vsubps \dim, \dim, V(1)
    .endif
    .endr
.endm

.macro W_V j                            /* v_j */
    FC r10, r9, r11, \j
    vmovups V(2), [r10]
.endm
.macro W_U j                            /* u_j */
    FC r10, rcx, r8, \j
    vmovups V(2), [r10]
.endm
.macro W_UV2 j                          /* (v_j + v_j) + u_j: pacops' u + 2 v */
    FC r10, r9, r11, \j
    vmovups V(2), [r10]
    vaddps V(2), V(2), V(2)
    FC r10, rcx, r8, \j
    vaddps V(2), V(2), [r10]
.endm
.macro W_2UV j                          /* (u_j + u_j) + v_j */
    FC r10, rcx, r8, \j
    vmovups V(2), [r10]
    vaddps V(2), V(2), V(2)
    FC r10, r9, r11, \j
    vaddps V(2), V(2), [r10]
.endm

/* o_j = radd(rmulr(lr, u_j - v_j), d (x 2 if `twice`)), d = rmul(a, r_j) - rmul(b, l_j), rmul(b, l_j)
 * subtracted part by part (the scalar CMUL's operations; AVX2 has no register to spare) */
.macro THREE_OUT j, twice
    FC r10, rcx, r8, \j
    vmovups V(0), [r10]
    FC r10, r9, r11, \j
    vsubps V(0), V(0), [r10]            /* u_j - v_j */
    vmulps V(10), V(12), V(0)           /* rmulr(lr, u_j - v_j) */
    vmulps V(11), V(13), V(0)
    CPTR r10, rsi, \j
    LOADV V(1), V(2), r10
    CMULP V(3), V(4), V(5), V(6), V(1), V(2), V(0)  /* rmul(a, r_j) */
    CPTR r10, rdx, \j
    LOADV V(1), V(2), r10               /* l_j */
    vmulps V(0), V(14), V(2)            /* rmul(b, l_j).re = b.re l.re - b.im l.im */
    vmulps V(15), V(7), V(1)
    vsubps V(15), V(15), V(0)
    vsubps V(3), V(3), V(15)
    vmulps V(0), V(14), V(1)            /* .im = b.re l.im + b.im l.re */
    vmulps V(15), V(7), V(2)
    vaddps V(15), V(15), V(0)
    vsubps V(4), V(4), V(15)
    .if \twice
    vaddps V(3), V(3), V(3)             /* rmulr(, 2): exact */
    vaddps V(4), V(4), V(4)
    .endif
    vaddps V(10), V(10), V(3)
    vaddps V(11), V(11), V(4)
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

/* ---- the propagators (pacops' PAC_MIXED propagator_*): k = form edge_form(D) (doubles), n = (float) 1 /
 * (((k0 k0 - k1 k1) - k2 k2) - k3 k3) in double on the block's halves, the numerators o from the current's
 * components and k rounded to floats (kr, in the frame: K0-K3), then out = rmul(o, s), s = rmulr(f, n)
 * (vector: rmulr(rmul(f, -i), n)); the f64 VM's code in floats. V15 = the sign mask. ------------------------ */
#define K0 [rsp + F_K]
#define K1 [rsp + F_K + VW]
#define K2 [rsp + F_K + 2 * VW]
#define K3 [rsp + F_K + 3 * VW]

/* half h of the block: rdi = k0's half, r9 = k2's (k1, k3 at + 2 r13); V14 = 1.0 (doubles) */
.macro NORM_HALF h
    vmovupd V(0), [rdi]
    vcvtpd2ps H(3), V(0)
    vmovups [rsp + F_K + \h * VW / 2], H(3)
    vmulpd V(0), V(0), V(0)
    vmovupd V(1), [rdi + 2 * r13]
    vcvtpd2ps H(3), V(1)
    vmovups [rsp + F_K + VW + \h * VW / 2], H(3)
    vmulpd V(1), V(1), V(1)
    vsubpd V(0), V(0), V(1)
    vmovupd V(1), [r9]
    vcvtpd2ps H(3), V(1)
    vmovups [rsp + F_K + 2 * VW + \h * VW / 2], H(3)
    vmulpd V(1), V(1), V(1)
    vsubpd V(0), V(0), V(1)
    vmovupd V(1), [r9 + 2 * r13]
    vcvtpd2ps H(3), V(1)
    vmovups [rsp + F_K + 3 * VW + \h * VW / 2], H(3)
    vmulpd V(1), V(1), V(1)
    vsubpd V(0), V(0), V(1)
    vdivpd V(0), V(14), V(0)            /* reciprocal_norm */
    vcvtpd2ps H(3), V(0)
    vmovups [rsp + F_N + \h * VW / 2], H(3)
.endm

.macro PROPAGATOR_SETUP
    FIELD_D eax
    mov ecx, eax
    EDGE_PLANE rax, eax
    mov ecx, [r15 + 4 * rcx]
    shr ecx, 15
    and ecx, 0xff                       /* edge_form(D) */
    shl ecx, 3
    imul rcx, r13
    add rcx, [rsp + F_FORMS]            /* the form's component 0 (component j at + 2 j r13; high half + r13) */
    vbroadcastsd V(14), [rip + .LONE64]
    mov rdi, rcx
    lea r9, [rcx + 4 * r13]
    NORM_HALF 0
    add rdi, r13
    add r9, r13
    NORM_HALF 1
    vmovups V(12), [rsp + F_N]          /* n */
    FACTORP
.endm

.macro WEYL_SETUP
    PROPAGATOR_SETUP
    vmulps V(6), V(6), V(12)
    vmulps V(7), V(7), V(12)
    lea rdx, [rax + 2 * r13]
    LOADV V(0), V(1), rax
    LOADV V(2), V(3), rdx
    vbroadcastss V(15), [rip + .LNEG]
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
    vmulps V(10), \zim, \k
    vmulps V(11), \zre, \k
    vsubps \ore, \ore, V(10)
    vaddps \oim, \oim, V(11)
.endm

.Lp_weyl_a:                             /* c0 = (A, B) = (V0, V1), c1 = (C, D) = (V2, V3) */
    WEYL_SETUP
    /* o0 = ((-i c0 k3 - i c1 k1) + c1 k2) + i c0 k0 */
    vmulps V(4), V(1), K3
    vmulps V(5), V(0), K3
    vxorps V(5), V(5), V(15)            /* rneg(rmul_i(c0 k3)) = (B k3, -(A k3)) */
    vmulps V(10), V(3), K1
    vxorps V(10), V(10), V(15)
    vmulps V(11), V(2), K1              /* rmul_i(c1 k1) = (-(D k1), C k1) */
    vsubps V(4), V(4), V(10)
    vsubps V(5), V(5), V(11)
    vmulps V(10), V(2), K2
    vmulps V(11), V(3), K2
    vaddps V(4), V(4), V(10)            /* + c1 k2 */
    vaddps V(5), V(5), V(11)
    ADD_I V(4), V(5), V(0), V(1), K0    /* + i c0 k0 */
    /* o1 = ((-c0 k2 - i c0 k1) + i c1 k0) + i c1 k3 */
    vmulps V(8), V(0), K2
    vxorps V(8), V(8), V(15)
    vmulps V(9), V(1), K2
    vxorps V(9), V(9), V(15)            /* rneg(c0 k2) */
    vmulps V(10), V(1), K1
    vxorps V(10), V(10), V(15)
    vmulps V(11), V(0), K1              /* rmul_i(c0 k1) */
    vsubps V(8), V(8), V(10)
    vsubps V(9), V(9), V(11)
    ADD_I V(8), V(9), V(2), V(3), K0    /* + i c1 k0 */
    ADD_I V(8), V(9), V(2), V(3), K3    /* + i c1 k3 */
    WEYL_STORE

.Lp_weyl_b:
    WEYL_SETUP
    /* o0 = ((-c1 k2 + i c0 k0) + i c0 k3) + i c1 k1 */
    vmulps V(4), V(2), K2
    vxorps V(4), V(4), V(15)
    vmulps V(5), V(3), K2
    vxorps V(5), V(5), V(15)            /* rneg(c1 k2) */
    ADD_I V(4), V(5), V(0), V(1), K0
    ADD_I V(4), V(5), V(0), V(1), K3
    ADD_I V(4), V(5), V(2), V(3), K1
    /* o1 = ((-i c1 k3 + c0 k2) + i c0 k1) + i c1 k0 */
    vmulps V(8), V(3), K3
    vmulps V(9), V(2), K3
    vxorps V(9), V(9), V(15)            /* rneg(rmul_i(c1 k3)) = (D k3, -(C k3)) */
    vmulps V(10), V(0), K2
    vmulps V(11), V(1), K2
    vaddps V(8), V(8), V(10)            /* + c0 k2 */
    vaddps V(9), V(9), V(11)
    ADD_I V(8), V(9), V(0), V(1), K1
    ADD_I V(8), V(9), V(2), V(3), K0
    WEYL_STORE

.Lp_vector:                             /* out_j = rmul(c_j, s), s = rmulr(rmul(f, (0, -1)), n) */
    PROPAGATOR_SETUP
    vmovsldup xmm8, xmm5                /* rmul(f, -i): the scalar VM's CMUL in floats, then broadcast */
    vmovshdup xmm9, xmm5
    vmovsd xmm0, [rip + .LMINUS_I]
    vpermilps xmm1, xmm0, 0xe1
    vmulps xmm2, xmm9, xmm1
    vmulps xmm3, xmm8, xmm0
    vaddsubps xmm3, xmm3, xmm2
    vbroadcastss V(10), xmm3
    vmovshdup xmm2, xmm3
    vbroadcastss V(11), xmm2
    vmulps V(10), V(10), V(12)
    vmulps V(11), V(11), V(12)
    lea rdx, [r13 + r13]
    mov ecx, 4
1:  LOADV V(0), V(1), rax
    CMULP V(2), V(3), V(10), V(11), V(0), V(1), V(4)
    STOREV rax, V(2), V(3)
    add rax, rdx
    dec ecx
    jnz 1b
    jmp .Lnext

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
    .p2align 3
.LONE64:
    .quad 0x3ff0000000000000
.LMINUS_I:                              /* (0, -1) */
    .long 0, 0xbf800000
.LNEG:
    .long 0x80000000
.LONE:
    .long 0x3f800000
.LMINUS_ONE:
    .long 0xbf800000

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
    .rept 12
    .long .Lkernel - .Ltable                /* 19-30: uirvm.c's chain runs them as kernels */
    .endr
    .long .Lend - .Ltable                   /* 31 END */

    .section .note.GNU-stack, "", @progbits
