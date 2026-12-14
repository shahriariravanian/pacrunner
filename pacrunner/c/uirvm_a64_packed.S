/* uirvm_a64_packed.S: EXPERIMENTAL (branch a64, plans/uirvm-asm/AARCH64.md, step 5). uir_rows on a block of 2
 * points at once (uir_rows_packed, called by uirvm.c's uir_run_lanes; PAC_UIR_PACKED = 2): the arena of a block,
 * ld = 2, i = 0, so the re (im) part of a plane component for the block's points is one float64x2 vector, and
 * a component is 32 bytes: re at +0, im at +16 (one ldp/stp). AAPCS64, ELF or Mach-O (as uirvm_a64.S).
 *
 * The scalar VM's structure (uirvm_a64.S): the loop, its branch table, the callee-saved registers
 *
 *     x19 w   x20 the table   x21 g   x22 a   x23 out (output h of the block at out + 16 h)
 *     x24 a->planes   x25 8 ld = 16   x26 g->edges   x27 g->rfactors   x28 a->amplitudes
 *
 * and the frame: the vertex runs' sum at sp (6 components x re, im x 16 bytes), a->forms at sp + FORMS_P;
 * d8-d15 saved (v8-v15 are used).
 *
 * Complex values are SoA: a component is a pair of vectors (re, im). A product n m is FCMLA's, lane by lane:
 * re = fma(-n.im, m.im, fma(n.re, m.re, +0)), im = fma(n.im, m.re, fma(n.re, m.im, +0)) (fmla, fmls on a zeroed
 * register: ZMUL), so each lane is the scalar VM's (and the PAC_FCMLA C VM's) bit for bit. A row's constants
 * (factors, couplings, weights) are the same in every lane: computed once as the scalar VM does (CMUL, one q
 * register), then used by element (ZMULVC, ZMULCV). Sums, differences and negations are the C's, in its order
 * (x - (-y) as x + y and (-x) + y as y - x: the same bits).
 *
 * PAC_FUSED (the fused rows, pacops.h): the sums of products as fmla/fmls chains onto the sum (ZMLA, ZMLS, ZMLAI,
 * ZMLSI; fmla/fmls by the real k or forms), in the C's order: the PAC_FUSED C VM's bits.
 *
 * SOURCE and the kernels call uirvm.c's helpers (uir_asm_lanes_source: the C rows on each lane in turn;
 * uir_asm_lanes_kernel: the program's uir_stub_lanes). */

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

#define FORMS_P 192                     /* sp + FORMS_P: a->forms; the sum at sp .. sp + 191 */
#ifndef UIR_KSTACK_BYTES
#define UIR_KSTACK_BYTES 0              /* the inlined kernels' scratch (uir_stubs.inc; a multiple of 16) */
#endif
#define F_SAVE 208                      /* an inlined kernel's save of the VM's x19, x24 */
#define F_KS 224                        /* its Mem block, then its stack */
#define FRAME (F_KS + UIR_KSTACK_BYTES)

/* ---- constants (one q register: re, im) ---- */

/* v<vd> = v<vn> x v<vm> as FCMLA (uirvm_a64.S's CMUL) */
.macro CMUL vd, vn, vm, vt
    movi v\vd\().2d, #0
#ifdef __ARM_FEATURE_COMPLEX
    fcmla v\vd\().2d, v\vn\().2d, v\vm\().2d, #0
    fcmla v\vd\().2d, v\vn\().2d, v\vm\().2d, #90
#else
    fmla v\vd\().2d, v\vm\().2d, v\vn\().d[0]
    fneg v\vt\().2d, v\vm\().2d
    ext v\vt\().16b, v\vt\().16b, v\vm\().16b, #8
    fmla v\vd\().2d, v\vt\().2d, v\vn\().d[1]
#endif
.endm

/* ---- packed complex values: (v<r>, v<i>) ---- */

/* (dr, di) = (nr, ni) x (mr, mi), all vectors; d distinct from n and m */
.macro ZMUL dr, di, nr, ni, mr, mi
    movi v\dr\().2d, #0
    fmla v\dr\().2d, v\nr\().2d, v\mr\().2d
    fmls v\dr\().2d, v\ni\().2d, v\mi\().2d
    movi v\di\().2d, #0
    fmla v\di\().2d, v\nr\().2d, v\mi\().2d
    fmla v\di\().2d, v\ni\().2d, v\mr\().2d
.endm

/* (dr, di) = (nr, ni) x c, c a constant (v<c>: re lane 0, im lane 1) */
.macro ZMULVC dr, di, nr, ni, c
    movi v\dr\().2d, #0
    fmla v\dr\().2d, v\nr\().2d, v\c\().d[0]
    fmls v\dr\().2d, v\ni\().2d, v\c\().d[1]
    movi v\di\().2d, #0
    fmla v\di\().2d, v\nr\().2d, v\c\().d[1]
    fmla v\di\().2d, v\ni\().2d, v\c\().d[0]
.endm

/* (dr, di) = c x (mr, mi) */
.macro ZMULCV dr, di, c, mr, mi
    movi v\dr\().2d, #0
    fmla v\dr\().2d, v\mr\().2d, v\c\().d[0]
    fmls v\dr\().2d, v\mi\().2d, v\c\().d[1]
    movi v\di\().2d, #0
    fmla v\di\().2d, v\mi\().2d, v\c\().d[0]
    fmla v\di\().2d, v\mr\().2d, v\c\().d[1]
.endm

.macro ZADD dr, di, ar, ai, br, bi
    fadd v\dr\().2d, v\ar\().2d, v\br\().2d
    fadd v\di\().2d, v\ai\().2d, v\bi\().2d
.endm
.macro ZSUB dr, di, ar, ai, br, bi
    fsub v\dr\().2d, v\ar\().2d, v\br\().2d
    fsub v\di\().2d, v\ai\().2d, v\bi\().2d
.endm

/* the fused rows' accumulations (pacops.h's rcmla, rcmls, rcmla_i, rcmls_i): (dr, di) +-= [i] (nr, ni) (mr, mi) */
.macro ZMLA dr, di, nr, ni, mr, mi
    fmla v\dr\().2d, v\nr\().2d, v\mr\().2d
    fmls v\dr\().2d, v\ni\().2d, v\mi\().2d
    fmla v\di\().2d, v\nr\().2d, v\mi\().2d
    fmla v\di\().2d, v\ni\().2d, v\mr\().2d
.endm
.macro ZMLS dr, di, nr, ni, mr, mi
    fmls v\dr\().2d, v\nr\().2d, v\mr\().2d
    fmla v\dr\().2d, v\ni\().2d, v\mi\().2d
    fmls v\di\().2d, v\nr\().2d, v\mi\().2d
    fmls v\di\().2d, v\ni\().2d, v\mr\().2d
.endm
.macro ZMLAI dr, di, nr, ni, mr, mi
    fmls v\dr\().2d, v\nr\().2d, v\mi\().2d
    fmls v\dr\().2d, v\ni\().2d, v\mr\().2d
    fmla v\di\().2d, v\nr\().2d, v\mr\().2d
    fmls v\di\().2d, v\ni\().2d, v\mi\().2d
.endm
.macro ZMLSI dr, di, nr, ni, mr, mi
    fmla v\dr\().2d, v\nr\().2d, v\mi\().2d
    fmla v\dr\().2d, v\ni\().2d, v\mr\().2d
    fmls v\di\().2d, v\nr\().2d, v\mr\().2d
    fmla v\di\().2d, v\ni\().2d, v\mi\().2d
.endm
/* (dr, di) += (nr, ni) x c, c a constant (rcmla(d, n, c)) */
.macro ZMLAVC dr, di, nr, ni, c
    fmla v\dr\().2d, v\nr\().2d, v\c\().d[0]
    fmls v\dr\().2d, v\ni\().2d, v\c\().d[1]
    fmla v\di\().2d, v\nr\().2d, v\c\().d[1]
    fmla v\di\().2d, v\ni\().2d, v\c\().d[0]
.endm
.macro ZZERO r, i
    movi v\r\().2d, #0
    movi v\i\().2d, #0
.endm
/* (dr, di) op= l_a x r_b, l_a from memory into v0, v1 */
.macro FLR op, dr, di, a, rr, ri
    ldp q0, q1, [x10, #(32 * \a)]
    \op \dr, \di, 0, 1, \rr, \ri
.endm

/* x<xd> = the address of edge w<we>'s first component (edge_start = 2 (edges[e] & 0x7fff): 64 bytes per unit) */
.macro EDGE_PLANE xd, we
    ldr w\xd, [x26, \we, uxtw #2]
    and x\xd, x\xd, #0x7fff
    lsl x\xd, x\xd, #2
    madd x\xd, x\xd, x25, x24
.endm

/* x<xd> = the address of the form of edge word x<xw> (bits 15-22): its 4 components 16 bytes apart */
.macro FORM_ADDR xd, xw
    ubfx x\xd, x\xw, #15, #8
    lsl x\xd, x\xd, #2
    ldr x17, [sp, #FORMS_P]
    madd x\xd, x\xd, x25, x17
.endm

.macro NEXT
    add x19, x19, #8
    b Lloop
.endm

/* dot_real: (dr, di) = ((a0 b0 - a1 b1) - a2 b2) - a3 b3, a the complex vectors (v<a>, v<a+1>), ..., b real
 * vectors v<b0>..v<b3>; v<t> a scratch register */
.macro DOTR dr, di, a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, b0, b1, b2, b3, t
#ifdef PAC_FUSED
    fmul v\dr\().2d, v\a0r\().2d, v\b0\().2d
    fmul v\di\().2d, v\a0i\().2d, v\b0\().2d
    fmls v\dr\().2d, v\a1r\().2d, v\b1\().2d
    fmls v\di\().2d, v\a1i\().2d, v\b1\().2d
    fmls v\dr\().2d, v\a2r\().2d, v\b2\().2d
    fmls v\di\().2d, v\a2i\().2d, v\b2\().2d
    fmls v\dr\().2d, v\a3r\().2d, v\b3\().2d
    fmls v\di\().2d, v\a3i\().2d, v\b3\().2d
    .exitm
#endif
    fmul v\dr\().2d, v\a0r\().2d, v\b0\().2d
    fmul v\di\().2d, v\a0i\().2d, v\b0\().2d
    fmul v\t\().2d, v\a1r\().2d, v\b1\().2d
    fsub v\dr\().2d, v\dr\().2d, v\t\().2d
    fmul v\t\().2d, v\a1i\().2d, v\b1\().2d
    fsub v\di\().2d, v\di\().2d, v\t\().2d
    fmul v\t\().2d, v\a2r\().2d, v\b2\().2d
    fsub v\dr\().2d, v\dr\().2d, v\t\().2d
    fmul v\t\().2d, v\a2i\().2d, v\b2\().2d
    fsub v\di\().2d, v\di\().2d, v\t\().2d
    fmul v\t\().2d, v\a3r\().2d, v\b3\().2d
    fsub v\dr\().2d, v\dr\().2d, v\t\().2d
    fmul v\t\().2d, v\a3i\().2d, v\b3\().2d
    fsub v\di\().2d, v\di\().2d, v\t\().2d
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
    ZMULVC 0, 1, \r, \i, 7
    mov v\r\().16b, v0.16b
    mov v\i\().16b, v1.16b
.endm
.macro VJ_PLANE j, r, i
    ldp q0, q1, [x9], #32
    fadd v\r\().2d, v0.2d, v\r\().2d
    fadd v\i\().2d, v1.2d, v\i\().2d
.endm
.macro VJ_ACC j, r, i
    ldp q0, q1, [sp, #(32 * \j)]
    fadd v\r\().2d, v0.2d, v\r\().2d
    fadd v\i\().2d, v1.2d, v\i\().2d
.endm
.macro VJF_PLANE j, r, i               /* rcmla(plane, o, s) */
    ldp q0, q1, [x9], #32
    ZMLAVC 0, 1, \r, \i, 7
    mov v\r\().16b, v0.16b
    mov v\i\().16b, v1.16b
.endm
.macro VJF_ACC j, r, i                 /* rcmla(acc, o, s) */
    ldp q0, q1, [sp, #(32 * \j)]
    ZMLAVC 0, 1, \r, \i, 7
    mov v\r\().16b, v0.16b
    mov v\i\().16b, v1.16b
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
    add x12, x12, x3, lsl #4
    ldr q2, [x12]
    lsr w4, w1, #26
    add x12, x27, x4, lsl #4
    ldr q3, [x12]
    CMUL 7, 2, 3, 4                     /* s = rmul(scale T, factor X) */
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
#ifdef PAC_FUSED
    tbz w0, #7, 1f                      /* not FIRST: the sum so far + o s */
    tbnz w0, #6, 4f                     /* FIRST, SET: o s */
    VJ_ALL VJF_PLANE, \n                /* FIRST: the plane + o s */
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    b 2f
4:  VJ_ALL VJ_SCALE, \n
    b 2f
1:  VJ_ALL VJF_ACC, \n
#else
    VJ_ALL VJ_SCALE, \n
    tbz w0, #7, 1f                      /* not FIRST: the sum so far */
    tbnz w0, #6, 2f                     /* FIRST, SET: c */
    VJ_ALL VJ_PLANE, \n                 /* FIRST: the plane + c */
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    b 2f
1:  VJ_ALL VJ_ACC, \n
#endif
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

/* (dr, di) = l_a x r_b: l_a from memory (x10 + 32 a) into v0, v1; r_b in (v<12 + 2b>, v<13 + 2b>) */
.macro PLR dr, di, a, rr, ri
    ldp q0, q1, [x10, #(32 * \a)]
    ZMUL \dr, \di, 0, 1, \rr, \ri
.endm

/* the forms of edges L (into v<u0>..) and R (into v<v0>..): w1 the row's high half */
.macro VFORMS u0, u1, u2, u3, v0, v1, v2, v3
    and w5, w1, #0x1fff
    ldr w12, [x26, w5, uxtw #2]
    FORM_ADDR 12, 12
    ldp q\u0, q\u1, [x12]
    ldp q\u2, q\u3, [x12, #32]
    ubfx w5, w1, #13, #13
    ldr w12, [x26, w5, uxtw #2]
    FORM_ADDR 12, 12
    ldp q\v0, q\v1, [x12]
    ldp q\v2, q\v3, [x12, #32]
.endm

/* a propagator row: x9 = edge D's first component, k in v4-v7, v16 = 1 / (k.k) (((k0 k0 - k1 k1) - k2 k2) -
 * k3 k3), v17 = factor X (constant) */
.macro PHEAD
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    FORM_ADDR 10, 9
    ldp q4, q5, [x10]
    ldp q6, q7, [x10, #32]
    and x9, x9, #0x7fff
    lsl x9, x9, #2
    madd x9, x9, x25, x24
    fmul v16.2d, v4.2d, v4.2d
#ifdef PAC_FUSED
    fmls v16.2d, v5.2d, v5.2d
    fmls v16.2d, v6.2d, v6.2d
    fmls v16.2d, v7.2d, v7.2d
#else
    fmul v18.2d, v5.2d, v5.2d
    fsub v16.2d, v16.2d, v18.2d
    fmul v18.2d, v6.2d, v6.2d
    fsub v16.2d, v16.2d, v18.2d
    fmul v18.2d, v7.2d, v7.2d
    fsub v16.2d, v16.2d, v18.2d
#endif
    fmov v18.2d, #1.0
    fdiv v16.2d, v18.2d, v16.2d
    lsr w4, w1, #26
    add x12, x27, x4, lsl #4
    ldr q17, [x12]
.endm

/* the Weyl propagators: c0 (v0, v1), c1 (v2, v3); s = factor x n (v18, v19); the output (o0: v20, v21; o1:
 * v22, v23) x s */
.macro WEYL_C
    ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    fmul v18.2d, v16.2d, v17.d[0]
    fmul v19.2d, v16.2d, v17.d[1]
.endm
.macro WEYL_OUT
    ZMUL 24, 25, 20, 21, 18, 19
    ZMUL 26, 27, 22, 23, 18, 19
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
    fadd v0.2d, v4.2d, v0.2d            /* old + value */
    fadd v1.2d, v5.2d, v1.2d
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
    fneg v0.2d, v2.2d
    fneg v1.2d, v3.2d
.endm
.macro VAL_REAL                         /* (v.re f.re, v.im f.re) */
    fmul v0.2d, v2.2d, v6.d[0]
    fmul v1.2d, v3.2d, v6.d[0]
.endm
.macro VAL_IMAG                         /* (-v.im f.im, v.re f.im) */
    fmul v0.2d, v3.2d, v6.d[1]
    fneg v0.2d, v0.2d
    fmul v1.2d, v2.2d, v6.d[1]
.endm
.macro VAL_MUL
    ZMULVC 0, 1, 2, 3, 6
.endm

    .text
FUNC_BEGIN(uir_rows_packed)
    /* x0 = g, x1 = a (ld = 2, i = 0), x2 = out (the block's outputs, h at out + 16 h) */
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
    lsl x25, x25, #3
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
    movi v0.2d, #0
1:  stp q0, q0, [x9], #32
    subs w3, w3, #1
    b.ne 1b
2:  NEXT

Lclear_amplitude:       /* amplitude D: 0 */
    ldr w0, [x19]
    ubfx w2, w0, #9, #13
    lsl x2, x2, #1
    madd x9, x2, x25, x28
    movi v0.2d, #0
    stp q0, q0, [x9]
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
    add x10, x27, x4, lsl #4
    ldr q6, [x10]
1:  ldp q2, q3, [x9]
    ZMULCV 0, 1, 6, 2, 3                /* rmul(f, c) */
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
    add x11, x27, x4, lsl #4
    ldr q6, [x11]
    mov d5, v6.d[1]
    fcmp d6, #0.0
    b.ne 1f
    fcmp d5, #0.0
    b.ne 1f
    movi v0.2d, #0                      /* the factor is 0: zeros */
2:  stp q0, q0, [x9], #32
    subs w3, w3, #1
    b.ne 2b
    NEXT
1:  ldp q2, q3, [x10], #32
    ZMULVC 0, 1, 2, 3, 6                /* rmul(src, f) */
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
    add x11, x27, x4, lsl #4
    ldr q6, [x11]
    mov d5, v6.d[1]                     /* f.im */
    fcmp d5, #0.0
    b.ne Lscatter_im
    fmov d7, #1.0
    fcmp d6, d7
    b.eq Lscatter_one
    fmov d7, #-1.0
    fcmp d6, d7
    b.eq Lscatter_neg
    SCATTER_LOOP VAL_REAL
Lscatter_one:
    SCATTER_LOOP VAL_ONE
Lscatter_neg:
    SCATTER_LOOP VAL_NEG
Lscatter_im:
    fcmp d6, #0.0
    b.ne Lscatter_mul
    SCATTER_LOOP VAL_IMAG
Lscatter_mul:
    SCATTER_LOOP VAL_MUL
Lscatter_none:
    NEXT

Lclosure:               /* amplitude D += sum_j rmul(rmul(l_j, r_j), rmul(cf_j, f)), list T's 0-6 components */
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
    lsl x2, x2, #1
    madd x9, x2, x25, x28               /* amplitude D */
    lsr w4, w1, #26
    add x12, x27, x4, lsl #4
    ldr q16, [x12]                      /* f */
    ldp q18, q19, [x9]
1:  ldr w14, [x13], #4
    add x15, x27, x14, lsl #4
    ldr q17, [x15]                      /* cf */
    CMUL 20, 17, 16, 21                 /* q = rmul(cf, f) */
    ldp q0, q1, [x10], #32
    ldp q2, q3, [x11], #32
    ZMUL 4, 5, 0, 1, 2, 3               /* p = rmul(l, r) */
    ZMULVC 6, 7, 4, 5, 20               /* rmul(p, q) */
    fadd v18.2d, v18.2d, v6.2d
    fadd v19.2d, v19.2d, v7.2d
    subs w3, w3, #1
    b.ne 1b
    stp q18, q19, [x9]
2:  NEXT

Lreduce:                /* out[D] += weight N x |amplitude T (x scale X, unless 0x3f)|^2 */
    ldp w0, w1, [x19]
    lsr w3, w0, #22
    lsl x3, x3, #1
    madd x9, x3, x25, x28
    ldp q0, q1, [x9]
    lsr w4, w1, #26
    cmp w4, #0x3f
    b.eq 1f
    ldr x10, [x21, #G_FACTORS]
    add x10, x10, x4, lsl #4
    ldr q6, [x10]
    ZMULVC 2, 3, 0, 1, 6                /* mul(a, s) */
    mov v0.16b, v2.16b
    mov v1.16b, v3.16b
1:  fmul v2.2d, v1.2d, v1.2d
    fmla v2.2d, v0.2d, v0.2d            /* fma(re, re, im im) */
    ldr x10, [x21, #G_WEIGHTS]
    and w5, w1, #0xffff
    ldr d3, [x10, x5, lsl #3]
    fmul v2.2d, v2.2d, v3.d[0]          /* weight x */
    ubfx w2, w0, #9, #13
    madd x11, x2, x25, x23
    ldr q4, [x11]
    fadd v4.2d, v4.2d, v2.2d
    str q4, [x11]
    NEXT

/* ---- propagators: out = o x (factor / k.k) ---- */

Lp_weyl_a:              /* o0 = ((-i c0 k3 - i c1 k1) + c1 k2) + i c0 k0; o1 = ((-c0 k2 - i c0 k1) + i c1 k0) + i c1 k3 */
    PHEAD
    WEYL_C
#ifdef PAC_FUSED
    fmul v20.2d, v1.2d, v7.2d           /* o0 = -i c0 k3 */
    fmul v21.2d, v0.2d, v7.2d
    fneg v21.2d, v21.2d
    fmla v20.2d, v3.2d, v5.2d           /* - i c1 k1 */
    fmls v21.2d, v2.2d, v5.2d
    fmla v20.2d, v2.2d, v6.2d           /* + c1 k2 */
    fmla v21.2d, v3.2d, v6.2d
    fmls v20.2d, v1.2d, v4.2d           /* + i c0 k0 */
    fmla v21.2d, v0.2d, v4.2d
    fmul v22.2d, v0.2d, v6.2d           /* o1 = -c0 k2 */
    fneg v22.2d, v22.2d
    fmul v23.2d, v1.2d, v6.2d
    fneg v23.2d, v23.2d
    fmla v22.2d, v1.2d, v5.2d           /* - i c0 k1 */
    fmls v23.2d, v0.2d, v5.2d
    fmls v22.2d, v3.2d, v4.2d           /* + i c1 k0 */
    fmla v23.2d, v2.2d, v4.2d
    fmls v22.2d, v3.2d, v7.2d           /* + i c1 k3 */
    fmla v23.2d, v2.2d, v7.2d
    WEYL_OUT
#endif
    fmul v20.2d, v1.2d, v7.2d           /* o0.re = ((c0i k3 + c1i k1) + c1r k2) - c0i k0 */
    fmul v24.2d, v3.2d, v5.2d
    fadd v20.2d, v20.2d, v24.2d
    fmul v24.2d, v2.2d, v6.2d
    fadd v20.2d, v20.2d, v24.2d
    fmul v24.2d, v1.2d, v4.2d
    fsub v20.2d, v20.2d, v24.2d
    fmul v21.2d, v0.2d, v7.2d           /* o0.im = ((-(c0r k3) - c1r k1) + c1i k2) + c0r k0 */
    fneg v21.2d, v21.2d
    fmul v24.2d, v2.2d, v5.2d
    fsub v21.2d, v21.2d, v24.2d
    fmul v24.2d, v3.2d, v6.2d
    fadd v21.2d, v21.2d, v24.2d
    fmul v24.2d, v0.2d, v4.2d
    fadd v21.2d, v21.2d, v24.2d
    fmul v22.2d, v1.2d, v5.2d           /* o1.re = ((c0i k1 - c0r k2) - c1i k0) - c1i k3 */
    fmul v24.2d, v0.2d, v6.2d
    fsub v22.2d, v22.2d, v24.2d
    fmul v24.2d, v3.2d, v4.2d
    fsub v22.2d, v22.2d, v24.2d
    fmul v24.2d, v3.2d, v7.2d
    fsub v22.2d, v22.2d, v24.2d
    fmul v23.2d, v1.2d, v6.2d           /* o1.im = ((-(c0i k2) - c0r k1) + c1r k0) + c1r k3 */
    fneg v23.2d, v23.2d
    fmul v24.2d, v0.2d, v5.2d
    fsub v23.2d, v23.2d, v24.2d
    fmul v24.2d, v2.2d, v4.2d
    fadd v23.2d, v23.2d, v24.2d
    fmul v24.2d, v2.2d, v7.2d
    fadd v23.2d, v23.2d, v24.2d
    WEYL_OUT

Lp_weyl_b:              /* o0 = ((-c1 k2 + i c0 k0) + i c0 k3) + i c1 k1; o1 = ((-i c1 k3 + c0 k2) + i c0 k1) + i c1 k0 */
    PHEAD
    WEYL_C
#ifdef PAC_FUSED
    fmul v20.2d, v2.2d, v6.2d           /* o0 = -c1 k2 */
    fneg v20.2d, v20.2d
    fmul v21.2d, v3.2d, v6.2d
    fneg v21.2d, v21.2d
    fmls v20.2d, v1.2d, v4.2d           /* + i c0 k0 */
    fmla v21.2d, v0.2d, v4.2d
    fmls v20.2d, v1.2d, v7.2d           /* + i c0 k3 */
    fmla v21.2d, v0.2d, v7.2d
    fmls v20.2d, v3.2d, v5.2d           /* + i c1 k1 */
    fmla v21.2d, v2.2d, v5.2d
    fmul v22.2d, v3.2d, v7.2d           /* o1 = -i c1 k3 */
    fmul v23.2d, v2.2d, v7.2d
    fneg v23.2d, v23.2d
    fmla v22.2d, v0.2d, v6.2d           /* + c0 k2 */
    fmla v23.2d, v1.2d, v6.2d
    fmls v22.2d, v1.2d, v5.2d           /* + i c0 k1 */
    fmla v23.2d, v0.2d, v5.2d
    fmls v22.2d, v3.2d, v4.2d           /* + i c1 k0 */
    fmla v23.2d, v2.2d, v4.2d
    WEYL_OUT
#endif
    fmul v20.2d, v2.2d, v6.2d           /* o0.re = ((-(c1r k2) - c0i k0) - c0i k3) - c1i k1 */
    fneg v20.2d, v20.2d
    fmul v24.2d, v1.2d, v4.2d
    fsub v20.2d, v20.2d, v24.2d
    fmul v24.2d, v1.2d, v7.2d
    fsub v20.2d, v20.2d, v24.2d
    fmul v24.2d, v3.2d, v5.2d
    fsub v20.2d, v20.2d, v24.2d
    fmul v21.2d, v0.2d, v4.2d           /* o0.im = ((c0r k0 - c1i k2) + c0r k3) + c1r k1 */
    fmul v24.2d, v3.2d, v6.2d
    fsub v21.2d, v21.2d, v24.2d
    fmul v24.2d, v0.2d, v7.2d
    fadd v21.2d, v21.2d, v24.2d
    fmul v24.2d, v2.2d, v5.2d
    fadd v21.2d, v21.2d, v24.2d
    fmul v22.2d, v3.2d, v7.2d           /* o1.re = ((c1i k3 + c0r k2) - c0i k1) - c1i k0 */
    fmul v24.2d, v0.2d, v6.2d
    fadd v22.2d, v22.2d, v24.2d
    fmul v24.2d, v1.2d, v5.2d
    fsub v22.2d, v22.2d, v24.2d
    fmul v24.2d, v3.2d, v4.2d
    fsub v22.2d, v22.2d, v24.2d
    fmul v23.2d, v1.2d, v6.2d           /* o1.im = ((c0i k2 - c1r k3) + c0r k1) + c1r k0 */
    fmul v24.2d, v2.2d, v7.2d
    fsub v23.2d, v23.2d, v24.2d
    fmul v24.2d, v0.2d, v5.2d
    fadd v23.2d, v23.2d, v24.2d
    fmul v24.2d, v2.2d, v4.2d
    fadd v23.2d, v23.2d, v24.2d
    WEYL_OUT

Lp_vector:              /* out_j = c_j x s, s = rmulr(rmul(factor, (0, -1)), n) */
    PHEAD
    movi v18.2d, #0
    fmov d19, #-1.0
    mov v18.d[1], v19.d[0]              /* (0, -1) */
    CMUL 20, 17, 18, 19
    fmul v18.2d, v16.2d, v20.d[0]
    fmul v19.2d, v16.2d, v20.d[1]
    mov x10, x9
    mov w3, #4
1:  ldp q0, q1, [x10], #32
    ZMUL 2, 3, 0, 1, 18, 19
    stp q2, q3, [x9], #32
    subs w3, w3, #1
    b.ne 1b
    NEXT

/* ---- vertices: the values o_j into v20.., then VTAIL ---- */

/* the fused wedge's component: (dr, di) = l_a r_b - l_b r_a */
.macro WEDGE_F dr, di, a, rbr, rbi, b, rar, rai
    ZZERO \dr, \di
    FLR ZMLA, \dr, \di, \a, \rbr, \rbi
    FLR ZMLS, \dr, \di, \b, \rar, \rai
.endm

Lv_weyl_vector_a:       /* l Weyl, r vector -> Weyl; p_ab = l_a r_b */
    VHEAD
    LOAD_R
#ifdef PAC_FUSED
    ZZERO 20, 21                        /* o0 = ((-i l0 r3 - i l1 r1) + l1 r2) + i l0 r0 */
    FLR ZMLSI, 20, 21, 0, 18, 19
    FLR ZMLSI, 20, 21, 1, 14, 15
    FLR ZMLA, 20, 21, 1, 16, 17
    FLR ZMLAI, 20, 21, 0, 12, 13
    ZZERO 22, 23                        /* o1 = ((-l0 r2 - i l0 r1) + i l1 r0) + i l1 r3 */
    FLR ZMLS, 22, 23, 0, 16, 17
    FLR ZMLSI, 22, 23, 0, 14, 15
    FLR ZMLAI, 22, 23, 1, 12, 13
    FLR ZMLAI, 22, 23, 1, 18, 19
    VTAIL 2
#endif
    PLR 2, 3, 0, 18, 19                 /* p03 */
    PLR 4, 5, 1, 14, 15                 /* p11 */
    fadd v20.2d, v3.2d, v5.2d           /* o0.re = ((p03.im + p11.im) + p12.re) - p00.im */
    fneg v21.2d, v2.2d                  /* o0.im = ((-p03.re - p11.re) + p12.im) + p00.re */
    fsub v21.2d, v21.2d, v4.2d
    PLR 2, 3, 1, 16, 17                 /* p12 */
    ZADD 20, 21, 20, 21, 2, 3
    PLR 2, 3, 0, 12, 13                 /* p00 */
    fsub v20.2d, v20.2d, v3.2d
    fadd v21.2d, v21.2d, v2.2d
    PLR 2, 3, 0, 16, 17                 /* p02 */
    PLR 4, 5, 0, 14, 15                 /* p01 */
    fsub v22.2d, v5.2d, v2.2d           /* o1.re = ((p01.im - p02.re) - p10.im) - p13.im */
    fneg v23.2d, v3.2d                  /* o1.im = ((-p02.im - p01.re) + p10.re) + p13.re */
    fsub v23.2d, v23.2d, v4.2d
    PLR 2, 3, 1, 12, 13                 /* p10 */
    fsub v22.2d, v22.2d, v3.2d
    fadd v23.2d, v23.2d, v2.2d
    PLR 2, 3, 1, 18, 19                 /* p13 */
    fsub v22.2d, v22.2d, v3.2d
    fadd v23.2d, v23.2d, v2.2d
    VTAIL 2

Lv_weyl_vector_b:
    VHEAD
    LOAD_R
#ifdef PAC_FUSED
    ZZERO 20, 21                        /* o0 = ((-l1 r2 + i l0 r0) + i l0 r3) + i l1 r1 */
    FLR ZMLS, 20, 21, 1, 16, 17
    FLR ZMLAI, 20, 21, 0, 12, 13
    FLR ZMLAI, 20, 21, 0, 18, 19
    FLR ZMLAI, 20, 21, 1, 14, 15
    ZZERO 22, 23                        /* o1 = ((-i l1 r3 + l0 r2) + i l0 r1) + i l1 r0 */
    FLR ZMLSI, 22, 23, 1, 18, 19
    FLR ZMLA, 22, 23, 0, 16, 17
    FLR ZMLAI, 22, 23, 0, 14, 15
    FLR ZMLAI, 22, 23, 1, 12, 13
    VTAIL 2
#endif
    PLR 2, 3, 1, 16, 17                 /* p12 */
    PLR 4, 5, 0, 12, 13                 /* p00 */
    fneg v20.2d, v2.2d                  /* o0.re = ((-p12.re - p00.im) - p03.im) - p11.im */
    fsub v20.2d, v20.2d, v5.2d
    fsub v21.2d, v4.2d, v3.2d           /* o0.im = ((p00.re - p12.im) + p03.re) + p11.re */
    PLR 2, 3, 0, 18, 19                 /* p03 */
    fsub v20.2d, v20.2d, v3.2d
    fadd v21.2d, v21.2d, v2.2d
    PLR 2, 3, 1, 14, 15                 /* p11 */
    fsub v20.2d, v20.2d, v3.2d
    fadd v21.2d, v21.2d, v2.2d
    PLR 2, 3, 1, 18, 19                 /* p13 */
    PLR 4, 5, 0, 16, 17                 /* p02 */
    fadd v22.2d, v3.2d, v4.2d           /* o1.re = ((p13.im + p02.re) - p01.im) - p10.im */
    fsub v23.2d, v5.2d, v2.2d           /* o1.im = ((p02.im - p13.re) + p01.re) + p10.re */
    PLR 2, 3, 0, 14, 15                 /* p01 */
    fsub v22.2d, v22.2d, v3.2d
    fadd v23.2d, v23.2d, v2.2d
    PLR 2, 3, 1, 12, 13                 /* p10 */
    fsub v22.2d, v22.2d, v3.2d
    fadd v23.2d, v23.2d, v2.2d
    VTAIL 2

Lv_tensor_vector:       /* l tensor (6), r vector -> vector */
    VHEAD
    LOAD_R
#ifdef PAC_FUSED
    ZZERO 20, 21
    FLR ZMLA, 20, 21, 0, 14, 15
    FLR ZMLA, 20, 21, 1, 16, 17
    FLR ZMLA, 20, 21, 2, 18, 19
    ZZERO 22, 23
    FLR ZMLA, 22, 23, 0, 12, 13
    FLR ZMLA, 22, 23, 3, 16, 17
    FLR ZMLA, 22, 23, 4, 18, 19
    ZZERO 24, 25
    FLR ZMLA, 24, 25, 1, 12, 13
    FLR ZMLS, 24, 25, 3, 14, 15
    FLR ZMLA, 24, 25, 5, 18, 19
    ZZERO 26, 27
    FLR ZMLA, 26, 27, 2, 12, 13
    FLR ZMLS, 26, 27, 4, 14, 15
    FLR ZMLS, 26, 27, 5, 16, 17
    VTAIL 4
#endif
    PLR 20, 21, 0, 14, 15               /* o0 = (l0 r1 + l1 r2) + l2 r3 */
    PLR 2, 3, 1, 16, 17
    ZADD 20, 21, 20, 21, 2, 3
    PLR 2, 3, 2, 18, 19
    ZADD 20, 21, 20, 21, 2, 3
    PLR 22, 23, 0, 12, 13               /* o1 = (l0 r0 + l3 r2) + l4 r3 */
    PLR 2, 3, 3, 16, 17
    ZADD 22, 23, 22, 23, 2, 3
    PLR 2, 3, 4, 18, 19
    ZADD 22, 23, 22, 23, 2, 3
    PLR 24, 25, 1, 12, 13               /* o2 = (l1 r0 - l3 r1) + l5 r3 */
    PLR 2, 3, 3, 14, 15
    ZSUB 24, 25, 24, 25, 2, 3
    PLR 2, 3, 5, 18, 19
    ZADD 24, 25, 24, 25, 2, 3
    PLR 26, 27, 2, 12, 13               /* o3 = (l2 r0 - l4 r1) - l5 r2 */
    PLR 2, 3, 4, 14, 15
    ZSUB 26, 27, 26, 27, 2, 3
    PLR 2, 3, 5, 16, 17
    ZSUB 26, 27, 26, 27, 2, 3
    VTAIL 4

Lv_vector_wedge:        /* l, r vectors -> tensor: l_a r_b - l_b r_a */
    VHEAD
    LOAD_R
#ifdef PAC_FUSED
    WEDGE_F 20, 21, 0, 14, 15, 1, 12, 13
    WEDGE_F 22, 23, 0, 16, 17, 2, 12, 13
    WEDGE_F 24, 25, 0, 18, 19, 3, 12, 13
    WEDGE_F 26, 27, 1, 16, 17, 2, 14, 15
    WEDGE_F 28, 29, 1, 18, 19, 3, 14, 15
    WEDGE_F 30, 31, 2, 18, 19, 3, 16, 17
    VTAIL 6
#endif
    PLR 20, 21, 0, 14, 15
    PLR 2, 3, 1, 12, 13
    ZSUB 20, 21, 20, 21, 2, 3
    PLR 22, 23, 0, 16, 17
    PLR 2, 3, 2, 12, 13
    ZSUB 22, 23, 22, 23, 2, 3
    PLR 24, 25, 0, 18, 19
    PLR 2, 3, 3, 12, 13
    ZSUB 24, 25, 24, 25, 2, 3
    PLR 26, 27, 1, 16, 17
    PLR 2, 3, 2, 14, 15
    ZSUB 26, 27, 26, 27, 2, 3
    PLR 28, 29, 1, 18, 19
    PLR 2, 3, 3, 14, 15
    ZSUB 28, 29, 28, 29, 2, 3
    PLR 30, 31, 2, 18, 19
    PLR 2, 3, 3, 16, 17
    ZSUB 30, 31, 30, 31, 2, 3
    VTAIL 6

/* the three-vector vertices' common part: l.r into (v6, v7), from l (memory) and r (v12-v19) */
.macro DOT_LR
#ifdef PAC_FUSED
    ZZERO 6, 7
    FLR ZMLA, 6, 7, 0, 12, 13
    FLR ZMLS, 6, 7, 1, 14, 15
    FLR ZMLS, 6, 7, 2, 16, 17
    FLR ZMLS, 6, 7, 3, 18, 19
    .exitm
#endif
    PLR 6, 7, 0, 12, 13
    PLR 2, 3, 1, 14, 15
    ZSUB 6, 7, 6, 7, 2, 3
    PLR 2, 3, 2, 16, 17
    ZSUB 6, 7, 6, 7, 2, 3
    PLR 2, 3, 3, 18, 19
    ZSUB 6, 7, 6, 7, 2, 3
.endm

/* l's 4 components into v0-v5 would not fit beside the rest: dot_real of l reads them from memory into
 * (v0, v1) one at a time; (dr, di) = l . b (b real: v<b0>..v<b3>) */
.macro DOTR_L dr, di, b0, b1, b2, b3
#ifdef PAC_FUSED
    ldp q0, q1, [x10]
    fmul v\dr\().2d, v0.2d, v\b0\().2d
    fmul v\di\().2d, v1.2d, v\b0\().2d
    ldp q0, q1, [x10, #32]
    fmls v\dr\().2d, v0.2d, v\b1\().2d
    fmls v\di\().2d, v1.2d, v\b1\().2d
    ldp q0, q1, [x10, #64]
    fmls v\dr\().2d, v0.2d, v\b2\().2d
    fmls v\di\().2d, v1.2d, v\b2\().2d
    ldp q0, q1, [x10, #96]
    fmls v\dr\().2d, v0.2d, v\b3\().2d
    fmls v\di\().2d, v1.2d, v\b3\().2d
    .exitm
#endif
    ldp q0, q1, [x10]
    fmul v\dr\().2d, v0.2d, v\b0\().2d
    fmul v\di\().2d, v1.2d, v\b0\().2d
    ldp q0, q1, [x10, #32]
    fmul v0.2d, v0.2d, v\b1\().2d
    fmul v1.2d, v1.2d, v\b1\().2d
    fsub v\dr\().2d, v\dr\().2d, v0.2d
    fsub v\di\().2d, v\di\().2d, v1.2d
    ldp q0, q1, [x10, #64]
    fmul v0.2d, v0.2d, v\b2\().2d
    fmul v1.2d, v1.2d, v\b2\().2d
    fsub v\dr\().2d, v\dr\().2d, v0.2d
    fsub v\di\().2d, v\di\().2d, v1.2d
    ldp q0, q1, [x10, #96]
    fmul v0.2d, v0.2d, v\b3\().2d
    fmul v1.2d, v1.2d, v\b3\().2d
    fsub v\dr\().2d, v\dr\().2d, v0.2d
    fsub v\di\().2d, v\di\().2d, v1.2d
.endm

/* output j of a three-vector vertex: (o) = lr (v6, v7) x uv_j (v<uv>) + t, t = rmul(lv, r_j) - rmul(ru, l_j)
 * (lv: v8, v9; ru: v10, v11), doubled when <two> */
.macro THREE_J or, oi, j, rr, ri, uv, two
#ifdef PAC_FUSED                        /* t = lv r_j - ru l_j (fused); o = [2] t + lr uv (fused) */
    ZZERO \or, \oi
    ZMLA \or, \oi, 8, 9, \rr, \ri
    ldp q0, q1, [x10, #(32 * \j)]
    ZMLS \or, \oi, 10, 11, 0, 1
.if \two
    ZADD \or, \oi, \or, \oi, \or, \oi
.endif
    fmla v\or\().2d, v6.2d, v\uv\().2d
    fmla v\oi\().2d, v7.2d, v\uv\().2d
    .exitm
#endif
    fmul v\or\().2d, v6.2d, v\uv\().2d
    fmul v\oi\().2d, v7.2d, v\uv\().2d
    ZMUL 2, 3, 8, 9, \rr, \ri
    ldp q0, q1, [x10, #(32 * \j)]
    ZMUL 4, 5, 10, 11, 0, 1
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
    fsub v28.2d, v20.2d, v28.2d         /* u - v */
    fsub v29.2d, v21.2d, v29.2d
    fsub v30.2d, v22.2d, v30.2d
    fsub v31.2d, v23.2d, v31.2d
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
    fadd v24.2d, v28.2d, v28.2d         /* u + 2v */
    fadd v24.2d, v20.2d, v24.2d
    fadd v25.2d, v29.2d, v29.2d
    fadd v25.2d, v21.2d, v25.2d
    fadd v26.2d, v30.2d, v30.2d
    fadd v26.2d, v22.2d, v26.2d
    fadd v27.2d, v31.2d, v31.2d
    fadd v27.2d, v23.2d, v27.2d
    DOTR_L 8, 9, 24, 25, 26, 27         /* l.(u + 2v) */
    fadd v24.2d, v20.2d, v20.2d         /* 2u + v */
    fadd v24.2d, v24.2d, v28.2d
    fadd v25.2d, v21.2d, v21.2d
    fadd v25.2d, v25.2d, v29.2d
    fadd v26.2d, v22.2d, v22.2d
    fadd v26.2d, v26.2d, v30.2d
    fadd v27.2d, v23.2d, v23.2d
    fadd v27.2d, v27.2d, v31.2d
    DOTR 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26, 27, 2   /* r.(2u + v) */
    fsub v28.2d, v20.2d, v28.2d
    fsub v29.2d, v21.2d, v29.2d
    fsub v30.2d, v22.2d, v30.2d
    fsub v31.2d, v23.2d, v31.2d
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
