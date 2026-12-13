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
 * and the frame: the vertex runs' sums of the lanes (acc_cplx[LANES][6], uirvm.c's helpers), then g, a and the
 * tables' pointers (F_*).
 *
 * Complex values are SoA: a component is a pair of vectors (re, im). A product A B is (A.re B.re - A.im B.im,
 * A.re B.im + A.im B.re) (CMULP): the products and sums of the scalar VM's CMUL, so each lane is the scalar
 * VM's bit for bit. A row's constants (factors, couplings, weights) are the same in every lane: the scalar
 * code computes them, broadcast.
 *
 * Steps 2-3: CLEAR, CLEAR_AMPLITUDE, SCALE, COPY, SCATTER, REDUCE, CLOSURE and the propagators packed; the
 * vertices, SOURCE and the kernels call uirvm.c's helpers, which run the C rows on each lane in turn. */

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
    .equ G_FACTORS, 56
    .equ G_LIST_FIRST, 104
    .equ G_LIST_FACTOR, 112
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
    .equ FRAME, ACCB + 72               /* 8 (return) + 48 (6 pushes) + FRAME: rsp is 16-byte aligned */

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

/* ---- the rows that run per lane in C: fn(g, a, w) (a vertex: fn(g, a, w, the lanes' sums)) --------------- */

.macro LANES_ROW fn
    vzeroupper
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    call \fn@PLT
    jmp .Lnext
.endm

.Lvertex:
    vzeroupper
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    mov rcx, rsp
    call uir_asm_lanes_vertex@PLT
    jmp .Lnext

.Lsource:               LANES_ROW uir_asm_lanes_source

.Lkernel:               /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
    vzeroupper
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    call uir_asm_lanes_kernel@PLT
    test eax, eax
    jz .Lnext
    jmp .Lreturn                        /* the kernel's status */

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
    .long .Lvertex - .Ltable                /*  0 V_WEYL_VECTOR_A */
    .long .Lvertex - .Ltable                /*  1 V_WEYL_VECTOR_B */
    .long .Lvertex - .Ltable                /*  2 V_TENSOR_VECTOR */
    .long .Lvertex - .Ltable                /*  3 V_VECTOR_WEDGE */
    .long .Lvertex - .Ltable                /*  4 V_THREE_VECTOR */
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
    .long .Lvertex - .Ltable                /* 18 V_THREE_VECTOR_FULL */
    .rept 12                                /* 19-30: not opcodes (validate refuses them) */
    .long .Lkernel - .Ltable
    .endr
    .long .Lend - .Ltable                   /* 31 END */

    .section .note.GNU-stack, "", @progbits
