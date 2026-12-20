/* uirvm_a64_mixed.S: EXPERIMENTAL (branch a64, plans/uirvm-asm/AARCH64.md, step 6). The mixed packed VM on
 * AArch64: uir_rows_packed on a block of 4 points (PAC_UIR_PACKED = 4, PAC_MIXED + PAC_MIXED_CPU: SPLIT.md's
 * partition, as uirvm_x64_mixed.S): float planes (the re (im) part of a component for the block's points one
 * float32x4 vector; a component 32 bytes, re at +0, im at +16, as the f64x2 VM's), double forms, amplitudes and
 * outputs (two float64x2 halves each). AAPCS64, ELF or Mach-O.
 *
 * uirvm_a64_packed.S's structure (registers, frame, table, macros); here the current rows in floats as the
 * PAC_MIXED C computes them, unfused (rmul: re = a.re b.re - a.im b.im, im = a.re b.im + a.im b.re; no PAC_FCMLA),
 * their constants from the rounded tables (rscales, rfactors: 2 floats each); 1/(k.k) and the forms in double,
 * rounded (fcvtn, fcvtn2) where the C rounds them; the closures' sums and REDUCE in double (fcvtl, fcvtl2).
 * The vertex runs' sum is float (no PAC_ACC64). SOURCE and the kernels (f64, uir_stub64) per lane in C.
 *
 *     x19 w   x20 the table   x21 g   x22 a   x23 out (output h of the block at out + 32 h: two halves)
 *     x24 a->planes   x25 4 ld = 16   x26 g->edges   x27 g->rfactors (floats)   x28 a->amplitudes (+ 64 k) */

#ifdef __APPLE__
#define SYM(x) _##x
#define HIDDEN(x) .private_extern SYM(x)
#define FUNC_BEGIN(x) .globl SYM(x) %% HIDDEN(x) %% .p2align 4 %% SYM(x):
#define FUNC_END(x)
#else
#define SYM(x) x
#define HIDDEN(x) .hidden x
#define FUNC_BEGIN(x) .globl x ; HIDDEN(x) ; .type x, %function ; .p2align 4 ; x:
#define FUNC_END(x) .size x, . - x
#endif

/* uir_program and uir_arena (uirvm.h; uirvm.c asserts them) */
#define G_ROWS 24
#define G_EDGES 40
#define G_FACTORS 56
#define G_LIST_FIRST 104
#define G_LIST_FACTOR 112
#define G_WEIGHTS 176
#define G_RSCALES 200
#define G_RFACTORS 208
#define G_SCALES 48
#define G_SCALESET_FIRST 152
#define G_SCALESET_SCALE 160
#define G_INSTANCE 168
#define A_FORMS 0
#define A_AMPLITUDES 8
#define A_PLANES 16
#define A_LD 24

#define FORMS_P 192                     /* sp + FORMS_P: a->forms (+ 128 f, component j + 32 j); the sum at sp */
#ifndef UIR_KSTACK_BYTES
#define UIR_KSTACK_BYTES 0              /* the inlined kernels' scratch (uir_stubs.inc; a multiple of 16) */
#endif
#define F_SAVE 208                      /* an inlined kernel's save of the VM's x19, x24 */
#define F_KS 224                        /* its Mem blocks (one a half), then its stack */
#define FRAME (F_KS + UIR_KSTACK_BYTES)

/* ---- constants (one register: re lane 0, im lane 1; floats) ---- */

/* v<d> = v<a> x v<b> as the C's float rmul; d, t1, t2, t3 distinct from a, b and each other */
.macro SCMUL d, a, b, t1, t2, t3
    fmul v\t1\().2s, v\a\().2s, v\b\().s[0]     /* (a.re b.re, a.im b.re) */
    fmul v\t2\().2s, v\a\().2s, v\b\().s[1]     /* (a.re b.im, a.im b.im) */
    mov s\t3, v\t2\().s[1]
    fsub s\d, s\t1, s\t3                       /* a.re b.re - a.im b.im */
    mov s\t3, v\t1\().s[1]
    fadd s\t3, s\t2, s\t3                      /* a.re b.im + a.im b.re */
    mov v\d\().s[1], v\t3\().s[0]
.endm

/* ---- packed complex values: (v<r>, v<i>) ---- */

/* (dr, di) = (nr, ni) x (mr, mi), all vectors, v<t> a scratch; d, t distinct from n and m */
.macro ZMUL dr, di, nr, ni, mr, mi, t
    fmul v\dr\().4s, v\nr\().4s, v\mr\().4s
    fmul v\t\().4s, v\ni\().4s, v\mi\().4s
    fsub v\dr\().4s, v\dr\().4s, v\t\().4s
    fmul v\di\().4s, v\nr\().4s, v\mi\().4s
    fmul v\t\().4s, v\ni\().4s, v\mr\().4s
    fadd v\di\().4s, v\di\().4s, v\t\().4s
.endm

/* (dr, di) = (nr, ni) x c, c a constant (v<c>: re lane 0, im lane 1) */
.macro ZMULVC dr, di, nr, ni, c, t
    fmul v\dr\().4s, v\nr\().4s, v\c\().s[0]
    fmul v\t\().4s, v\ni\().4s, v\c\().s[1]
    fsub v\dr\().4s, v\dr\().4s, v\t\().4s
    fmul v\di\().4s, v\nr\().4s, v\c\().s[1]
    fmul v\t\().4s, v\ni\().4s, v\c\().s[0]
    fadd v\di\().4s, v\di\().4s, v\t\().4s
.endm

/* (dr, di) = c x (mr, mi) */
.macro ZMULCV dr, di, c, mr, mi, t
    fmul v\dr\().4s, v\mr\().4s, v\c\().s[0]
    fmul v\t\().4s, v\mi\().4s, v\c\().s[1]
    fsub v\dr\().4s, v\dr\().4s, v\t\().4s
    fmul v\di\().4s, v\mi\().4s, v\c\().s[0]
    fmul v\t\().4s, v\mr\().4s, v\c\().s[1]
    fadd v\di\().4s, v\di\().4s, v\t\().4s
.endm

.macro ZADD dr, di, ar, ai, br, bi
    fadd v\dr\().4s, v\ar\().4s, v\br\().4s
    fadd v\di\().4s, v\ai\().4s, v\bi\().4s
.endm
.macro ZSUB dr, di, ar, ai, br, bi
    fsub v\dr\().4s, v\ar\().4s, v\br\().4s
    fsub v\di\().4s, v\ai\().4s, v\bi\().4s
.endm

/* x<xd> = the address of edge w<we>'s first component (edge_start = 2 (edges[e] & 0x7fff): 64 bytes per unit) */
.macro EDGE_PLANE xd, we
    ldr w\xd, [x26, \we, uxtw #2]
    and x\xd, x\xd, #0x7fff
    lsl x\xd, x\xd, #2
    madd x\xd, x\xd, x25, x24
.endm

/* x<xd> = the address of the form of edge word x<xw> (bits 15-22): its 4 components 32 bytes apart (two
 * double halves each) */
.macro FORM_ADDR xd, xw
    ubfx x\xd, x\xw, #15, #8
    ldr x17, [sp, #FORMS_P]
    add x\xd, x17, x\xd, lsl #7
.endm

/* v<d> = the double halves v<lo>, v<hi> rounded to floats */
.macro NARROW d, lo, hi
    fcvtn v\d\().2s, v\lo\().2d
    fcvtn2 v\d\().4s, v\hi\().2d
.endm

.macro NEXT
    add x19, x19, #8
    b Lloop
.endm

/* dot_real: (dr, di) = ((a0 b0 - a1 b1) - a2 b2) - a3 b3, a the complex vectors (v<a>, v<a+1>), ..., b real
 * vectors v<b0>..v<b3>; v<t> a scratch register */
.macro DOTR dr, di, a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, b0, b1, b2, b3, t
    fmul v\dr\().4s, v\a0r\().4s, v\b0\().4s
    fmul v\di\().4s, v\a0i\().4s, v\b0\().4s
    fmul v\t\().4s, v\a1r\().4s, v\b1\().4s
    fsub v\dr\().4s, v\dr\().4s, v\t\().4s
    fmul v\t\().4s, v\a1i\().4s, v\b1\().4s
    fsub v\di\().4s, v\di\().4s, v\t\().4s
    fmul v\t\().4s, v\a2r\().4s, v\b2\().4s
    fsub v\dr\().4s, v\dr\().4s, v\t\().4s
    fmul v\t\().4s, v\a2i\().4s, v\b2\().4s
    fsub v\di\().4s, v\di\().4s, v\t\().4s
    fmul v\t\().4s, v\a3r\().4s, v\b3\().4s
    fsub v\dr\().4s, v\dr\().4s, v\t\().4s
    fmul v\t\().4s, v\a3i\().4s, v\b3\().4s
    fsub v\di\().4s, v\di\().4s, v\t\().4s
.endm

/* the vertex tail: values o_j in (v20 + 2j, v21 + 2j), j < n; c_j = o_j x (rscale T x rfactor X); acc_j = c_j
 * (FIRST, SET), plane + c_j (FIRST), acc_j + c_j; at LAST into edge D's components. w0, w1: the row */
.macro VJ_ALL op, n
    \op 0, 20, 21
    \op 1, 22, 23
.if \n > 2
    \op 2, 24, 25
    \op 3, 26, 27
.endif
.if \n > 4
    \op 4, 28, 29
    \op 5, 30, 31
.endif
.endm
.macro VJ_SCALE j, r, i
    ZMULVC 0, 1, \r, \i, 7, 2
    mov v\r\().16b, v0.16b
    mov v\i\().16b, v1.16b
.endm
.macro VJ_PLANE j, r, i
    ldp q0, q1, [x9], #32
    fadd v\r\().4s, v0.4s, v\r\().4s
    fadd v\i\().4s, v1.4s, v\i\().4s
.endm
.macro VJ_ACC j, r, i
    ldp q0, q1, [sp, #(32 * \j)]
    fadd v\r\().4s, v0.4s, v\r\().4s
    fadd v\i\().4s, v1.4s, v\i\().4s
.endm
.macro VJ_SAVE j, r, i
    stp q\r, q\i, [sp, #(32 * \j)]
.endm
.macro VJ_OUT j, r, i
    stp q\r, q\i, [x9], #32
.endm
.macro VTAIL n
    lsr w3, w0, #22
    ldr x12, [x21, #G_RSCALES]
    ldr d2, [x12, x3, lsl #3]
    lsr w4, w1, #26
    ldr d3, [x27, x4, lsl #3]
    SCMUL 7, 2, 3, 4, 5, 6              /* s = rmul(scale T, factor X) */
    VJ_ALL VJ_SCALE, \n
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    tbz w0, #7, 1f                      /* not FIRST: the sum so far */
    tbnz w0, #6, 2f                     /* FIRST, SET: c */
    VJ_ALL VJ_PLANE, \n                 /* FIRST: the plane + c */
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    b 2f
1:  VJ_ALL VJ_ACC, \n
2:  tbnz w0, #8, 3f
    VJ_ALL VJ_SAVE, \n
    NEXT
3:  VJ_ALL VJ_OUT, \n
    NEXT
.endm

/* a vertex row's operands: x10 = l's first component, x11 = r's; w0, w1 the row */
.macro VHEAD
    ldp w0, w1, [x19]
    and w5, w1, #0x1fff
    EDGE_PLANE 10, w5
    ubfx w5, w1, #13, #13
    EDGE_PLANE 11, w5
.endm

/* r's 4 components into v12-v19 */
.macro LOAD_R
    ldp q12, q13, [x11]
    ldp q14, q15, [x11, #32]
    ldp q16, q17, [x11, #64]
    ldp q18, q19, [x11, #96]
.endm

/* (dr, di) = l_a x r_b: l_a from memory (x10 + 32 a) into v0, v1; r_b in (v<12 + 2b>, v<13 + 2b>); v<t> a scratch */
.macro PLR dr, di, a, rr, ri, t
    ldp q0, q1, [x10, #(32 * \a)]
    ZMUL \dr, \di, 0, 1, \rr, \ri, \t
.endm

/* the forms of edges L (into v<u0>..) and R (into v<v0>..): w1 the row's high half */
.macro VFORM1 d, off
    ldp q0, q1, [x12, #\off]
    NARROW \d, 0, 1
.endm
.macro VFORMS u0, u1, u2, u3, v0, v1, v2, v3   /* load_form_r: rounded to floats */
    and w5, w1, #0x1fff
    ldr w12, [x26, w5, uxtw #2]
    FORM_ADDR 12, 12
    VFORM1 \u0, 0
    VFORM1 \u1, 32
    VFORM1 \u2, 64
    VFORM1 \u3, 96
    ubfx w5, w1, #13, #13
    ldr w12, [x26, w5, uxtw #2]
    FORM_ADDR 12, 12
    VFORM1 \v0, 0
    VFORM1 \v1, 32
    VFORM1 \v2, 64
    VFORM1 \v3, 96
.endm

/* a propagator row: x9 = edge D's first component, kr (k rounded to floats) in v4-v7, v16 = (float) 1 / (k.k)
 * (reciprocal_norm in double on the halves: ((k0 k0 - k1 k1) - k2 k2) - k3 k3), v17 = factor X (floats) */
.macro PHEAD
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    FORM_ADDR 10, 9
    ldp q20, q21, [x10]
    ldp q22, q23, [x10, #32]
    ldp q24, q25, [x10, #64]
    ldp q26, q27, [x10, #96]
    and x9, x9, #0x7fff
    lsl x9, x9, #2
    madd x9, x9, x25, x24
    fmul v28.2d, v20.2d, v20.2d
    fmul v30.2d, v22.2d, v22.2d
    fsub v28.2d, v28.2d, v30.2d
    fmul v30.2d, v24.2d, v24.2d
    fsub v28.2d, v28.2d, v30.2d
    fmul v30.2d, v26.2d, v26.2d
    fsub v28.2d, v28.2d, v30.2d
    fmul v29.2d, v21.2d, v21.2d
    fmul v30.2d, v23.2d, v23.2d
    fsub v29.2d, v29.2d, v30.2d
    fmul v30.2d, v25.2d, v25.2d
    fsub v29.2d, v29.2d, v30.2d
    fmul v30.2d, v27.2d, v27.2d
    fsub v29.2d, v29.2d, v30.2d
    fmov v31.2d, #1.0
    fdiv v28.2d, v31.2d, v28.2d
    fdiv v29.2d, v31.2d, v29.2d
    NARROW 16, 28, 29
    NARROW 4, 20, 21
    NARROW 5, 22, 23
    NARROW 6, 24, 25
    NARROW 7, 26, 27
    lsr w4, w1, #26
    ldr d17, [x27, x4, lsl #3]
.endm

/* the Weyl propagators: c0 (v0, v1), c1 (v2, v3); s = factor x n (v18, v19); the output (o0: v20, v21; o1:
 * v22, v23) x s */
.macro WEYL_C
    ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    fmul v18.4s, v16.4s, v17.s[0]
    fmul v19.4s, v16.4s, v17.s[1]
.endm
.macro WEYL_OUT
    ZMUL 24, 25, 20, 21, 18, 19, 28
    ZMUL 26, 27, 22, 23, 18, 19, 28
    stp q24, q25, [x9]
    stp q26, q27, [x9, #32]
    NEXT
.endm

/* SCATTER's loop: x9 the destination, x10 the source, w3 the count, w0 the row (SET: bit 6); \val makes
 * (v0, v1) from the source (v2, v3) and the factor (v6) */
.macro SCATTER_LOOP val
1:  ldp q2, q3, [x10], #32
    \val
    tbnz w0, #6, 2f
    ldp q4, q5, [x9]
    fadd v0.4s, v4.4s, v0.4s            /* old + value */
    fadd v1.4s, v5.4s, v1.4s
2:  stp q0, q1, [x9], #32
    subs w3, w3, #1
    b.ne 1b
    NEXT
.endm
.macro VAL_ONE
    mov v0.16b, v2.16b
    mov v1.16b, v3.16b
.endm
.macro VAL_NEG
    fneg v0.4s, v2.4s
    fneg v1.4s, v3.4s
.endm
.macro VAL_REAL                         /* (v.re f.re, v.im f.re) */
    fmul v0.4s, v2.4s, v6.s[0]
    fmul v1.4s, v3.4s, v6.s[0]
.endm
.macro VAL_IMAG                         /* (-v.im f.im, v.re f.im) */
    fmul v0.4s, v3.4s, v6.s[1]
    fneg v0.4s, v0.4s
    fmul v1.4s, v2.4s, v6.s[1]
.endm
.macro VAL_MUL
    ZMULVC 0, 1, 2, 3, 6, 4
.endm

    .text
FUNC_BEGIN(uir_rows_packed)
    /* x0 = g, x1 = a (ld = 4, i = 0), x2 = out (the block's outputs, h at out + 32 h) */
    stp x29, x30, [sp, #-160]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    sub sp, sp, #(FRAME & 0xfff)
.if (FRAME >> 12)
    sub sp, sp, #(FRAME >> 12), lsl #12
.endif
    mov x21, x0
    mov x22, x1
    mov x23, x2
    ldr x19, [x0, #G_ROWS]
    ldr x26, [x0, #G_EDGES]
    ldr x27, [x0, #G_RFACTORS]
    ldr x25, [x1, #A_LD]
    lsl x25, x25, #2                    /* 4 ld: float planes */
    ldr x24, [x1, #A_PLANES]
    ldr x28, [x1, #A_AMPLITUDES]
    ldr x10, [x1, #A_FORMS]
    str x10, [sp, #FORMS_P]
    adr x20, Ltable

Lloop:
    ldr w9, [x19]
    and w9, w9, #31                     /* UIR_OP */
    ldrsw x10, [x20, x9, lsl #2]
    add x10, x20, x10
    br x10

Lsource:
    mov x0, x21
    mov x1, x22
    mov x2, x19
    bl SYM(uir_asm_lanes_source)
    NEXT

Lkernel:                /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
#ifdef UIR_STUBS
    /* the row's stub (g->instance[2 T]) inlined (uir_stubs.inc, step 7): x9 = its scale set, x10 = g->scales */
    ldr w9, [x19]
    lsr w9, w9, #22                     /* T */
    ldr x10, [x21, #G_INSTANCE]
    add x10, x10, x9, lsl #3
    ldp w11, w12, [x10]                 /* the stub, its scale set */
    movz w13, #(UIR_STUBS_COUNT & 0xffff)
    cmp w11, w13
    b.hs Lkernel_c
    ldr x13, [x21, #G_SCALESET_FIRST]
    ldr w12, [x13, x12, lsl #2]
    ldr x13, [x21, #G_SCALESET_SCALE]
    add x9, x13, x12, lsl #2
    ldr x10, [x21, #G_SCALES]
    adr x13, Lstubs_table
    ldrsw x12, [x13, x11, lsl #2]
    add x13, x13, x12
    br x13
#endif
Lkernel_c:
    mov x0, x21
    mov x1, x22
    mov x2, x19
    bl SYM(uir_asm_lanes_kernel)
    cbnz w0, Lreturn                    /* the kernel's status */
    NEXT

#ifdef UIR_STUBS
#include "uir_stubs.inc"
#endif

Lclear:                 /* N components of edge D: 0 */
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    ands w3, w1, #0xffff
    b.eq 2f
    movi v0.4s, #0
1:  stp q0, q0, [x9], #32
    subs w3, w3, #1
    b.ne 1b
2:  NEXT

Lclear_amplitude:       /* amplitude D: 0 */
    ldr w0, [x19]
    ubfx w2, w0, #9, #13
    add x9, x28, x2, lsl #6
    movi v0.4s, #0
    stp q0, q0, [x9]
    stp q0, q0, [x9, #32]
    NEXT

Lscale:                 /* N (<= 6) components of edge D: factor X x c */
    ldp w0, w1, [x19]
    and w3, w1, #0xffff
    sub w4, w3, #1
    cmp w4, #5
    b.hi 2f
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    lsr w4, w1, #26
    ldr d6, [x27, x4, lsl #3]
1:  ldp q2, q3, [x9]
    ZMULCV 0, 1, 6, 2, 3, 4             /* rmul(f, c) */
    stp q0, q1, [x9], #32
    subs w3, w3, #1
    b.ne 1b
2:  NEXT

Lcopy:                  /* edge D's components (1-6) = edge L's x factor X (0 when the factor is 0) */
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    ubfx w3, w9, #23, #4
    sub w4, w3, #1
    cmp w4, #5
    b.hi 3f
    and x9, x9, #0x7fff
    lsl x9, x9, #2
    madd x9, x9, x25, x24
    and w5, w1, #0x1fff
    EDGE_PLANE 10, w5
    lsr w4, w1, #26
    ldr d6, [x27, x4, lsl #3]
    mov s5, v6.s[1]
    fcmp s6, #0.0
    b.ne 1f
    fcmp s5, #0.0
    b.ne 1f
    movi v0.4s, #0                      /* the factor is 0: zeros */
2:  stp q0, q0, [x9], #32
    subs w3, w3, #1
    b.ne 2b
    NEXT
1:  ldp q2, q3, [x10], #32
    ZMULVC 0, 1, 2, 3, 6, 4             /* rmul(src, f) */
    stp q0, q1, [x9], #32
    subs w3, w3, #1
    b.ne 1b
3:  NEXT

Lscatter:               /* edge D's components (1-6) (=, SET; else +=) scatter_value(edge L's, factor X) */
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    ubfx w3, w9, #23, #4
    sub w4, w3, #1
    cmp w4, #5
    b.hi Lscatter_none
    and x9, x9, #0x7fff
    lsl x9, x9, #2
    madd x9, x9, x25, x24
    and w5, w1, #0x1fff
    EDGE_PLANE 10, w5
    lsr w4, w1, #26
    ldr d6, [x27, x4, lsl #3]
    mov s5, v6.s[1]                     /* f.im */
    fcmp s5, #0.0
    b.ne Lscatter_im
    fmov s7, #1.0
    fcmp s6, s7
    b.eq Lscatter_one
    fmov s7, #-1.0
    fcmp s6, s7
    b.eq Lscatter_neg
    SCATTER_LOOP VAL_REAL
Lscatter_one:
    SCATTER_LOOP VAL_ONE
Lscatter_neg:
    SCATTER_LOOP VAL_NEG
Lscatter_im:
    fcmp s6, #0.0
    b.ne Lscatter_mul
    SCATTER_LOOP VAL_IMAG
Lscatter_mul:
    SCATTER_LOOP VAL_MUL
Lscatter_none:
    NEXT

Lclosure:               /* amplitude D (double) += sum_j rmul(rmul(l_j, r_j), rmul(cf_j, f)) (floats), widened */
    ldp w0, w1, [x19]
    lsr w3, w0, #22
    ldr x10, [x21, #G_LIST_FIRST]
    add x10, x10, x3, lsl #2
    ldp w11, w12, [x10]
    sub w3, w12, w11
    sub w4, w3, #1
    cmp w4, #5
    b.hi 2f
    ldr x13, [x21, #G_LIST_FACTOR]
    add x13, x13, x11, lsl #2
    and w5, w1, #0x1fff
    EDGE_PLANE 10, w5                   /* l */
    ubfx w5, w1, #13, #13
    EDGE_PLANE 11, w5                   /* r */
    ubfx w2, w0, #9, #13
    add x9, x28, x2, lsl #6             /* amplitude D: re halves, im halves */
    lsr w4, w1, #26
    ldr d16, [x27, x4, lsl #3]          /* f */
    ldp q24, q25, [x9]
    ldp q26, q27, [x9, #32]
1:  ldr w14, [x13], #4
    ldr d17, [x27, x14, lsl #3]         /* cf */
    SCMUL 20, 17, 16, 21, 22, 23        /* q = rmul(cf, f) */
    ldp q0, q1, [x10], #32
    ldp q2, q3, [x11], #32
    ZMUL 4, 5, 0, 1, 2, 3, 6            /* p = rmul(l, r) */
    ZMULVC 6, 7, 4, 5, 20, 0            /* t = rmul(p, q) */
    fcvtl v0.2d, v6.2s
    fcvtl2 v1.2d, v6.4s
    fcvtl v2.2d, v7.2s
    fcvtl2 v3.2d, v7.4s
    fadd v24.2d, v24.2d, v0.2d          /* re + (double) t.re */
    fadd v25.2d, v25.2d, v1.2d
    fadd v26.2d, v26.2d, v2.2d
    fadd v27.2d, v27.2d, v3.2d
    subs w3, w3, #1
    b.ne 1b
    stp q24, q25, [x9]
    stp q26, q27, [x9, #32]
2:  NEXT

/* REDUCE's half: a (re v<re>, im v<im>) [x scale (v6, double)]; |a|^2 x weight (v7.d[0]) added to v<o> */
.macro REDUCE_HALF re, im, o, scaled
.if \scaled
    fmul v4.2d, v\re\().2d, v6.d[0]       /* mul(a, s): a.re s.re - a.im s.im, a.re s.im + a.im s.re */
    fmul v5.2d, v\im\().2d, v6.d[1]
    fsub v4.2d, v4.2d, v5.2d
    fmul v5.2d, v\re\().2d, v6.d[1]
    fmul v18.2d, v\im\().2d, v6.d[0]
    fadd v5.2d, v5.2d, v18.2d
.else
    mov v4.16b, v\re\().16b
    mov v5.16b, v\im\().16b
.endif
    fmul v18.2d, v5.2d, v5.2d
    fmla v18.2d, v4.2d, v4.2d           /* fma(re, re, im im) */
    fmul v18.2d, v18.2d, v7.d[0]
    fadd v\o\().2d, v\o\().2d, v18.2d
.endm

Lreduce:                /* out[D] += weight N x |amplitude T (x scale X, unless 0x3f)|^2, in double on the halves */
    ldp w0, w1, [x19]
    lsr w3, w0, #22
    add x9, x28, x3, lsl #6
    ldp q0, q1, [x9]                    /* re halves */
    ldp q20, q21, [x9, #32]             /* im halves */
    ldr x10, [x21, #G_WEIGHTS]
    and w5, w1, #0xffff
    ldr d7, [x10, x5, lsl #3]
    ubfx w2, w0, #9, #13
    add x11, x23, x2, lsl #5
    ldp q16, q17, [x11]
    lsr w4, w1, #26
    cmp w4, #0x3f
    b.eq 1f
    ldr x10, [x21, #G_FACTORS]
    add x10, x10, x4, lsl #4
    ldr q6, [x10]
    REDUCE_HALF 0, 20, 16, 1
    REDUCE_HALF 1, 21, 17, 1
    b 2f
1:  REDUCE_HALF 0, 20, 16, 0
    REDUCE_HALF 1, 21, 17, 0
2:  stp q16, q17, [x11]
    NEXT

/* ---- propagators: out = o x (factor / k.k) ---- */

Lp_weyl_a:              /* o0 = ((-i c0 k3 - i c1 k1) + c1 k2) + i c0 k0; o1 = ((-c0 k2 - i c0 k1) + i c1 k0) + i c1 k3 */
    PHEAD
    WEYL_C
    fmul v20.4s, v1.4s, v7.4s           /* o0.re = ((c0i k3 + c1i k1) + c1r k2) - c0i k0 */
    fmul v24.4s, v3.4s, v5.4s
    fadd v20.4s, v20.4s, v24.4s
    fmul v24.4s, v2.4s, v6.4s
    fadd v20.4s, v20.4s, v24.4s
    fmul v24.4s, v1.4s, v4.4s
    fsub v20.4s, v20.4s, v24.4s
    fmul v21.4s, v0.4s, v7.4s           /* o0.im = ((-(c0r k3) - c1r k1) + c1i k2) + c0r k0 */
    fneg v21.4s, v21.4s
    fmul v24.4s, v2.4s, v5.4s
    fsub v21.4s, v21.4s, v24.4s
    fmul v24.4s, v3.4s, v6.4s
    fadd v21.4s, v21.4s, v24.4s
    fmul v24.4s, v0.4s, v4.4s
    fadd v21.4s, v21.4s, v24.4s
    fmul v22.4s, v1.4s, v5.4s           /* o1.re = ((c0i k1 - c0r k2) - c1i k0) - c1i k3 */
    fmul v24.4s, v0.4s, v6.4s
    fsub v22.4s, v22.4s, v24.4s
    fmul v24.4s, v3.4s, v4.4s
    fsub v22.4s, v22.4s, v24.4s
    fmul v24.4s, v3.4s, v7.4s
    fsub v22.4s, v22.4s, v24.4s
    fmul v23.4s, v1.4s, v6.4s           /* o1.im = ((-(c0i k2) - c0r k1) + c1r k0) + c1r k3 */
    fneg v23.4s, v23.4s
    fmul v24.4s, v0.4s, v5.4s
    fsub v23.4s, v23.4s, v24.4s
    fmul v24.4s, v2.4s, v4.4s
    fadd v23.4s, v23.4s, v24.4s
    fmul v24.4s, v2.4s, v7.4s
    fadd v23.4s, v23.4s, v24.4s
    WEYL_OUT

Lp_weyl_b:              /* o0 = ((-c1 k2 + i c0 k0) + i c0 k3) + i c1 k1; o1 = ((-i c1 k3 + c0 k2) + i c0 k1) + i c1 k0 */
    PHEAD
    WEYL_C
    fmul v20.4s, v2.4s, v6.4s           /* o0.re = ((-(c1r k2) - c0i k0) - c0i k3) - c1i k1 */
    fneg v20.4s, v20.4s
    fmul v24.4s, v1.4s, v4.4s
    fsub v20.4s, v20.4s, v24.4s
    fmul v24.4s, v1.4s, v7.4s
    fsub v20.4s, v20.4s, v24.4s
    fmul v24.4s, v3.4s, v5.4s
    fsub v20.4s, v20.4s, v24.4s
    fmul v21.4s, v0.4s, v4.4s           /* o0.im = ((c0r k0 - c1i k2) + c0r k3) + c1r k1 */
    fmul v24.4s, v3.4s, v6.4s
    fsub v21.4s, v21.4s, v24.4s
    fmul v24.4s, v0.4s, v7.4s
    fadd v21.4s, v21.4s, v24.4s
    fmul v24.4s, v2.4s, v5.4s
    fadd v21.4s, v21.4s, v24.4s
    fmul v22.4s, v3.4s, v7.4s           /* o1.re = ((c1i k3 + c0r k2) - c0i k1) - c1i k0 */
    fmul v24.4s, v0.4s, v6.4s
    fadd v22.4s, v22.4s, v24.4s
    fmul v24.4s, v1.4s, v5.4s
    fsub v22.4s, v22.4s, v24.4s
    fmul v24.4s, v3.4s, v4.4s
    fsub v22.4s, v22.4s, v24.4s
    fmul v23.4s, v1.4s, v6.4s           /* o1.im = ((c0i k2 - c1r k3) + c0r k1) + c1r k0 */
    fmul v24.4s, v2.4s, v7.4s
    fsub v23.4s, v23.4s, v24.4s
    fmul v24.4s, v0.4s, v5.4s
    fadd v23.4s, v23.4s, v24.4s
    fmul v24.4s, v2.4s, v4.4s
    fadd v23.4s, v23.4s, v24.4s
    WEYL_OUT

Lp_vector:              /* out_j = c_j x s, s = rmulr(rmul(factor, (0, -1)), n) */
    PHEAD
    movi v18.4s, #0
    fmov s19, #-1.0
    mov v18.s[1], v19.s[0]              /* (0, -1) */
    SCMUL 20, 17, 18, 21, 22, 23
    fmul v18.4s, v16.4s, v20.s[0]
    fmul v19.4s, v16.4s, v20.s[1]
    mov x10, x9
    mov w3, #4
1:  ldp q0, q1, [x10], #32
    ZMUL 2, 3, 0, 1, 18, 19, 4
    stp q2, q3, [x9], #32
    subs w3, w3, #1
    b.ne 1b
    NEXT

/* ---- vertices: the values o_j into v20.., then VTAIL ---- */

Lv_weyl_vector_a:       /* l Weyl, r vector -> Weyl; p_ab = l_a r_b */
    VHEAD
    LOAD_R
    PLR 2, 3, 0, 18, 19, 6                 /* p03 */
    PLR 4, 5, 1, 14, 15, 6                 /* p11 */
    fadd v20.4s, v3.4s, v5.4s           /* o0.re = ((p03.im + p11.im) + p12.re) - p00.im */
    fneg v21.4s, v2.4s                  /* o0.im = ((-p03.re - p11.re) + p12.im) + p00.re */
    fsub v21.4s, v21.4s, v4.4s
    PLR 2, 3, 1, 16, 17, 6                 /* p12 */
    ZADD 20, 21, 20, 21, 2, 3
    PLR 2, 3, 0, 12, 13, 6                 /* p00 */
    fsub v20.4s, v20.4s, v3.4s
    fadd v21.4s, v21.4s, v2.4s
    PLR 2, 3, 0, 16, 17, 6                 /* p02 */
    PLR 4, 5, 0, 14, 15, 6                 /* p01 */
    fsub v22.4s, v5.4s, v2.4s           /* o1.re = ((p01.im - p02.re) - p10.im) - p13.im */
    fneg v23.4s, v3.4s                  /* o1.im = ((-p02.im - p01.re) + p10.re) + p13.re */
    fsub v23.4s, v23.4s, v4.4s
    PLR 2, 3, 1, 12, 13, 6                 /* p10 */
    fsub v22.4s, v22.4s, v3.4s
    fadd v23.4s, v23.4s, v2.4s
    PLR 2, 3, 1, 18, 19, 6                 /* p13 */
    fsub v22.4s, v22.4s, v3.4s
    fadd v23.4s, v23.4s, v2.4s
    VTAIL 2

Lv_weyl_vector_b:
    VHEAD
    LOAD_R
    PLR 2, 3, 1, 16, 17, 6                 /* p12 */
    PLR 4, 5, 0, 12, 13, 6                 /* p00 */
    fneg v20.4s, v2.4s                  /* o0.re = ((-p12.re - p00.im) - p03.im) - p11.im */
    fsub v20.4s, v20.4s, v5.4s
    fsub v21.4s, v4.4s, v3.4s           /* o0.im = ((p00.re - p12.im) + p03.re) + p11.re */
    PLR 2, 3, 0, 18, 19, 6                 /* p03 */
    fsub v20.4s, v20.4s, v3.4s
    fadd v21.4s, v21.4s, v2.4s
    PLR 2, 3, 1, 14, 15, 6                 /* p11 */
    fsub v20.4s, v20.4s, v3.4s
    fadd v21.4s, v21.4s, v2.4s
    PLR 2, 3, 1, 18, 19, 6                 /* p13 */
    PLR 4, 5, 0, 16, 17, 6                 /* p02 */
    fadd v22.4s, v3.4s, v4.4s           /* o1.re = ((p13.im + p02.re) - p01.im) - p10.im */
    fsub v23.4s, v5.4s, v2.4s           /* o1.im = ((p02.im - p13.re) + p01.re) + p10.re */
    PLR 2, 3, 0, 14, 15, 6                 /* p01 */
    fsub v22.4s, v22.4s, v3.4s
    fadd v23.4s, v23.4s, v2.4s
    PLR 2, 3, 1, 12, 13, 6                 /* p10 */
    fsub v22.4s, v22.4s, v3.4s
    fadd v23.4s, v23.4s, v2.4s
    VTAIL 2

Lv_tensor_vector:       /* l tensor (6), r vector -> vector */
    VHEAD
    LOAD_R
    PLR 20, 21, 0, 14, 15, 4               /* o0 = (l0 r1 + l1 r2) + l2 r3 */
    PLR 2, 3, 1, 16, 17, 4
    ZADD 20, 21, 20, 21, 2, 3
    PLR 2, 3, 2, 18, 19, 4
    ZADD 20, 21, 20, 21, 2, 3
    PLR 22, 23, 0, 12, 13, 4               /* o1 = (l0 r0 + l3 r2) + l4 r3 */
    PLR 2, 3, 3, 16, 17, 4
    ZADD 22, 23, 22, 23, 2, 3
    PLR 2, 3, 4, 18, 19, 4
    ZADD 22, 23, 22, 23, 2, 3
    PLR 24, 25, 1, 12, 13, 4               /* o2 = (l1 r0 - l3 r1) + l5 r3 */
    PLR 2, 3, 3, 14, 15, 4
    ZSUB 24, 25, 24, 25, 2, 3
    PLR 2, 3, 5, 18, 19, 4
    ZADD 24, 25, 24, 25, 2, 3
    PLR 26, 27, 2, 12, 13, 4               /* o3 = (l2 r0 - l4 r1) - l5 r2 */
    PLR 2, 3, 4, 14, 15, 4
    ZSUB 26, 27, 26, 27, 2, 3
    PLR 2, 3, 5, 16, 17, 4
    ZSUB 26, 27, 26, 27, 2, 3
    VTAIL 4

Lv_vector_wedge:        /* l, r vectors -> tensor: l_a r_b - l_b r_a */
    VHEAD
    LOAD_R
    PLR 20, 21, 0, 14, 15, 4
    PLR 2, 3, 1, 12, 13, 4
    ZSUB 20, 21, 20, 21, 2, 3
    PLR 22, 23, 0, 16, 17, 4
    PLR 2, 3, 2, 12, 13, 4
    ZSUB 22, 23, 22, 23, 2, 3
    PLR 24, 25, 0, 18, 19, 4
    PLR 2, 3, 3, 12, 13, 4
    ZSUB 24, 25, 24, 25, 2, 3
    PLR 26, 27, 1, 16, 17, 4
    PLR 2, 3, 2, 14, 15, 4
    ZSUB 26, 27, 26, 27, 2, 3
    PLR 28, 29, 1, 18, 19, 4
    PLR 2, 3, 3, 14, 15, 4
    ZSUB 28, 29, 28, 29, 2, 3
    PLR 30, 31, 2, 18, 19, 4
    PLR 2, 3, 3, 16, 17, 4
    ZSUB 30, 31, 30, 31, 2, 3
    VTAIL 6

/* the three-vector vertices' common part: l.r into (v6, v7), from l (memory) and r (v12-v19) */
.macro DOT_LR
    PLR 6, 7, 0, 12, 13, 4
    PLR 2, 3, 1, 14, 15, 4
    ZSUB 6, 7, 6, 7, 2, 3
    PLR 2, 3, 2, 16, 17, 4
    ZSUB 6, 7, 6, 7, 2, 3
    PLR 2, 3, 3, 18, 19, 4
    ZSUB 6, 7, 6, 7, 2, 3
.endm

/* l's 4 components into v0-v5 would not fit beside the rest: dot_real of l reads them from memory into
 * (v0, v1) one at a time; (dr, di) = l . b (b real: v<b0>..v<b3>) */
.macro DOTR_L dr, di, b0, b1, b2, b3
    ldp q0, q1, [x10]
    fmul v\dr\().4s, v0.4s, v\b0\().4s
    fmul v\di\().4s, v1.4s, v\b0\().4s
    ldp q0, q1, [x10, #32]
    fmul v0.4s, v0.4s, v\b1\().4s
    fmul v1.4s, v1.4s, v\b1\().4s
    fsub v\dr\().4s, v\dr\().4s, v0.4s
    fsub v\di\().4s, v\di\().4s, v1.4s
    ldp q0, q1, [x10, #64]
    fmul v0.4s, v0.4s, v\b2\().4s
    fmul v1.4s, v1.4s, v\b2\().4s
    fsub v\dr\().4s, v\dr\().4s, v0.4s
    fsub v\di\().4s, v\di\().4s, v1.4s
    ldp q0, q1, [x10, #96]
    fmul v0.4s, v0.4s, v\b3\().4s
    fmul v1.4s, v1.4s, v\b3\().4s
    fsub v\dr\().4s, v\dr\().4s, v0.4s
    fsub v\di\().4s, v\di\().4s, v1.4s
.endm

/* output j of a three-vector vertex: (o) = lr (v6, v7) x uv_j (v<uv>) + t, t = rmul(lv, r_j) - rmul(ru, l_j)
 * (lv: v8, v9; ru: v10, v11), doubled when <two> */
.macro THREE_J or, oi, j, rr, ri, uv, two
    fmul v\or\().4s, v6.4s, v\uv\().4s
    fmul v\oi\().4s, v7.4s, v\uv\().4s
    ldp q0, q1, [x10, #(32 * \j)]
    ZMUL 4, 5, 10, 11, 0, 1, 2          /* rmul(ru, l_j) */
    ZMUL 2, 3, 8, 9, \rr, \ri, 0        /* rmul(lv, r_j) */
    ZSUB 2, 3, 2, 3, 4, 5
.if \two
    ZADD 2, 3, 2, 3, 2, 3
.endif
    ZADD \or, \oi, \or, \oi, 2, 3
.endm

Lv_three_vector:        /* o_j = (l.r)(u_j - v_j) + 2 ((l.v) r_j - (r.u) l_j) */
    VHEAD
    LOAD_R
    VFORMS 20, 21, 22, 23, 28, 29, 30, 31   /* u, v */
    DOT_LR
    DOTR_L 8, 9, 28, 29, 30, 31         /* l.v */
    DOTR 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 2   /* r.u */
    fsub v28.4s, v20.4s, v28.4s         /* u - v */
    fsub v29.4s, v21.4s, v29.4s
    fsub v30.4s, v22.4s, v30.4s
    fsub v31.4s, v23.4s, v31.4s
    THREE_J 20, 21, 0, 12, 13, 28, 1
    THREE_J 22, 23, 1, 14, 15, 29, 1
    THREE_J 24, 25, 2, 16, 17, 30, 1
    THREE_J 26, 27, 3, 18, 19, 31, 1
    VTAIL 4

Lv_three_vector_full:   /* o_j = (l.r)(u_j - v_j) + ((l.(u + 2v)) r_j - (r.(2u + v)) l_j) */
    VHEAD
    LOAD_R
    VFORMS 20, 21, 22, 23, 28, 29, 30, 31
    DOT_LR
    fadd v24.4s, v28.4s, v28.4s         /* u + 2v */
    fadd v24.4s, v20.4s, v24.4s
    fadd v25.4s, v29.4s, v29.4s
    fadd v25.4s, v21.4s, v25.4s
    fadd v26.4s, v30.4s, v30.4s
    fadd v26.4s, v22.4s, v26.4s
    fadd v27.4s, v31.4s, v31.4s
    fadd v27.4s, v23.4s, v27.4s
    DOTR_L 8, 9, 24, 25, 26, 27         /* l.(u + 2v) */
    fadd v24.4s, v20.4s, v20.4s         /* 2u + v */
    fadd v24.4s, v24.4s, v28.4s
    fadd v25.4s, v21.4s, v21.4s
    fadd v25.4s, v25.4s, v29.4s
    fadd v26.4s, v22.4s, v22.4s
    fadd v26.4s, v26.4s, v30.4s
    fadd v27.4s, v23.4s, v23.4s
    fadd v27.4s, v27.4s, v31.4s
    DOTR 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26, 27, 2   /* r.(2u + v) */
    fsub v28.4s, v20.4s, v28.4s
    fsub v29.4s, v21.4s, v29.4s
    fsub v30.4s, v22.4s, v30.4s
    fsub v31.4s, v23.4s, v31.4s
    THREE_J 20, 21, 0, 12, 13, 28, 0
    THREE_J 22, 23, 1, 14, 15, 29, 0
    THREE_J 24, 25, 2, 16, 17, 30, 0
    THREE_J 26, 27, 3, 18, 19, 31, 0
    VTAIL 4

Lend:
    mov w0, #0
Lreturn:
.if (FRAME >> 12)
    add sp, sp, #(FRAME >> 12), lsl #12
.endif
    add sp, sp, #(FRAME & 0xfff)
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #160
    ret

    .p2align 2
Ltable:                                 /* by opcode (uirvm.h): the branch's offset from the table */
    .long Lv_weyl_vector_a - Ltable     /*  0 V_WEYL_VECTOR_A */
    .long Lv_weyl_vector_b - Ltable     /*  1 V_WEYL_VECTOR_B */
    .long Lv_tensor_vector - Ltable     /*  2 V_TENSOR_VECTOR */
    .long Lv_vector_wedge - Ltable      /*  3 V_VECTOR_WEDGE */
    .long Lv_three_vector - Ltable      /*  4 V_THREE_VECTOR */
    .long Lp_weyl_a - Ltable            /*  5 P_WEYL_A */
    .long Lp_weyl_b - Ltable            /*  6 P_WEYL_B */
    .long Lp_vector - Ltable            /*  7 P_VECTOR */
    .long Lclosure - Ltable             /*  8 CLOSURE */
    .long Lscale - Ltable               /*  9 SCALE */
    .long Lclear - Ltable               /* 10 CLEAR */
    .long Lkernel - Ltable              /* 11 KERNEL */
    .long Lkernel - Ltable              /* 12 KERNEL_DIRECT */
    .long Lsource - Ltable              /* 13 SOURCE */
    .long Lclear_amplitude - Ltable     /* 14 CLEAR_AMPLITUDE */
    .long Lcopy - Ltable                /* 15 COPY */
    .long Lscatter - Ltable             /* 16 SCATTER */
    .long Lreduce - Ltable              /* 17 REDUCE */
    .long Lv_three_vector_full - Ltable /* 18 V_THREE_VECTOR_FULL */
    .rept 12                            /* 19-30: not opcodes (validate refuses them) */
    .long Lkernel - Ltable
    .endr
    .long Lend - Ltable                 /* 31 END */
FUNC_END(uir_rows_packed)

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack, "", %progbits
#endif
