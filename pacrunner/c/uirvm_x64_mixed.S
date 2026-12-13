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
 * and the frame: the lanes' vertex sums (96 bytes a lane, uirvm.c's acc_cplx[UIR_MAX_COMPONENTS] each), then
 * g, a and the tables' pointers (F_*). Each lane computes uirvm.c's PAC_MIXED rows bit for bit: the same float
 * operations in the same order (rmul's products and sums, no contraction), the amplitudes' sums in double.
 *
 * Here: the plane rows (CLEAR, SCALE, COPY, SCATTER), CLOSURE, CLEAR_AMPLITUDE, REDUCE and the propagators; the
 * vertices, sources and kernels call uirvm.c's helpers, which run the C rows on each lane in turn. */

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

    /* the frame: the lanes' vertex sums at [rsp] (96 bytes a lane: uirvm.c's run_vertex sums), then these */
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
    .equ F_K, ACCB + 72                 /* a propagator's k rounded to floats: 4 vectors */
    .equ F_N, F_K + 4 * VW              /* and its (float) 1 / (k.k) */
    .equ FRAME, F_N + VW + 64           /* 8 (return) + 48 (6 pushes) + FRAME: 16-byte aligned */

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

.Lvertex:               /* fn(g, a, w, the lanes' sums) */
    vzeroupper
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    mov rcx, rsp
    call uir_asm_lanes_vertex@PLT
    jmp .Lnext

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
    .rept 12
    .long .Lkernel - .Ltable                /* 19-30: uirvm.c's chain runs them as kernels */
    .endr
    .long .Lend - .Ltable                   /* 31 END */

    .section .note.GNU-stack, "", @progbits
