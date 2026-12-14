/* uirvm_a64.S: EXPERIMENTAL (branch a64, plans/uirvm-asm/AARCH64.md). uir_rows (uirvm.c) in AArch64 assembly:
 * AAPCS64, ELF (Linux) or Mach-O (macOS) from this one source (cpp: SYM, HIDDEN, FUNC_BEGIN/END). Built with
 * -DUIR_ASM and PAC_FCMLA, uirvm.c's uir_rows returns uir_rows_asm(g, a, out).
 *
 * The loop reads each row's low half, takes its opcode (bits 0-4) and branches through a table of offsets
 * from the table, as the x86-64 VM (uirvm_x64.s) does (a copy of the dispatch at each row's end, threaded
 * dispatch, measured no faster on the M4 or the Pi). The program's and the arena's pointers stay in
 * callee-saved registers for the whole run:
 *
 *     x19  w, the current row (uint32_t[2]; g->rows + 2 k)
 *     x20  the branch table
 *     x21  g (uir_program *)
 *     x22  a (uir_arena *)
 *     x23  out (double *)
 *     x24  a->planes + i (bytes: + 8 i)
 *     x25  8 ld: a plane's re to its im; 2 x25 from one component to the next
 *     x26  g->edges
 *     x27  g->rfactors
 *     x28  a->amplitudes + i
 *     sp   the vertex runs' sum (acc: 6 x (re, im) double, 96 bytes); sp + 96: a->forms + i
 *
 * A complex number is one q register (re in lane 0, im in lane 1). Its product is FCMLA's (fcmla #0 then
 * #90 on a zeroed register; uirvm.c's C reference: PAC_FCMLA), or, where the target has no FCMA
 * (__ARM_FEATURE_COMPLEX undefined: the Pi 4), the same bits by fmla by element (test/uirvm/fcmla_probe.c).
 *
 * The rows' code is here twice (the macro BODY): for ld = 1 (the umami libraries' one-point arena: a
 * component's re and im adjacent, one ldr q) and for any ld (re and im ld apart: ldr d + ld1 lane 1).
 *
 * Each row's arithmetic is pacops.c's, operation for operation (the order of the sums, the signs of zeros:
 * a times i is fneg + ext, exact). Steps 2-4: every row here but SOURCE, which calls its C helper
 * (uirvm.c, uir_asm_source); a kernel row calls the program's uir_stub (its kernels: C, runner.c). v8-v15 (callee-saved) are not used. */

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
#define G_SCALESET_FIRST 152
#define G_SCALESET_SCALE 160
#define G_INSTANCE 168
#define G_LIST_FIRST 104
#define G_LIST_FACTOR 112
#define G_WEIGHTS 176
#define G_RSCALES 200
#define G_RFACTORS 208
#define A_AMPLITUDES 8
#define A_PLANES 16
#define A_LD 24
#define A_I 32

#define ACC_BYTES 96
#define FORMS_I 96                      /* sp + FORMS_I: a->forms + i */
#define FRAME 112

/* ---- complex numbers in q registers (register numbers as arguments) ---- */

/* v<vn> = the component at x<xa> (re there, im x25 further) */
.macro LDC vn, xa, contig
.if \contig
    ldr q\vn, [\xa]
.else
    ldr d\vn, [\xa]
    add x17, \xa, x25
    ld1 {v\vn\().d}[1], [x17]
.endif
.endm

.macro STC vn, xa, contig
.if \contig
    str q\vn, [\xa]
.else
    str d\vn, [\xa]
    add x17, \xa, x25
    st1 {v\vn\().d}[1], [x17]
.endif
.endm

/* v<vd> = v<vn> x v<vm> as FCMLA (pacops.h's mul under PAC_FCMLA, n the first operand); vd differs from
 * vn and vm; v<vt> a scratch register for the fallback */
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

/* x<xd> = the address of edge w<we>'s first component (edge_start: (edges[e] & 0x7fff) x 2 planes) */
.macro EDGE_PLANE xd, we
    ldr w\xd, [x26, \we, uxtw #2]
    and x\xd, x\xd, #0x7fff
    lsl x\xd, x\xd, #2
    madd x\xd, x\xd, x25, x24
.endm

/* v<vn> = the component at x<xa>, then x<xa> to the next component (x8 = 2 x25) */
.macro LDCP vn, xa, contig
.if \contig
    ldr q\vn, [\xa], #16
.else
    ldr d\vn, [\xa]
    add x17, \xa, x25
    ld1 {v\vn\().d}[1], [x17]
    add \xa, \xa, x8
.endif
.endm

.macro STCP vn, xa, contig
.if \contig
    str q\vn, [\xa], #16
.else
    str d\vn, [\xa]
    add x17, \xa, x25
    st1 {v\vn\().d}[1], [x17]
    add \xa, \xa, x8
.endif
.endm

/* x<xd> = the address of the momentum form of edge word w<xw> (bits 15-22), its 4 doubles 8 ld apart */
.macro FORM_ADDR xd, xw
    ubfx x\xd, x\xw, #15, #8
    lsl x\xd, x\xd, #2
    ldr x17, [sp, #FORMS_I]
    madd x\xd, x\xd, x25, x17
.endm

/* v<va> = (q0, q1), v<vb> = (q2, q3): the form at x<xa> */
.macro LDFORM va, vb, xa, contig
.if \contig
    ldp q\va, q\vb, [\xa]
.else
    ldr d\va, [\xa]
    add x17, \xa, x25
    ld1 {v\va\().d}[1], [x17]
    add x17, x17, x25
    ldr d\vb, [x17]
    add x17, x17, x25
    ld1 {v\vb\().d}[1], [x17]
.endif
.endm

/* products (CMUL, scratch v17) and times i: P = n m, PI = i (n m), PNI = -(i (n m)), PN = -(n m) */
.macro P vd, vn, vm
    CMUL \vd, \vn, \vm, 17
.endm
.macro PI vd, vn, vm
    CMUL 16, \vn, \vm, 17
    fneg v17.2d, v16.2d
    ext v\vd\().16b, v17.16b, v16.16b, #8   /* (-p.im, p.re) */
.endm
.macro PNI vd, vn, vm
    CMUL 16, \vn, \vm, 17
    fneg v17.2d, v16.2d
    ext v\vd\().16b, v16.16b, v17.16b, #8   /* (p.im, -p.re) */
.endm
.macro PN vd, vn, vm
    CMUL 16, \vn, \vm, 17
    fneg v\vd\().2d, v16.2d
.endm

/* dot_real: v<vd> = ((a0 b0 - a1 b1) - a2 b2) - a3 b3, a complex (v<a0>..v<a3>), b real (v<ba> = b0, b1;
 * v<bb> = b2, b3) */
.macro DOTR vd, a0, a1, a2, a3, ba, bb
    fmul v\vd\().2d, v\a0\().2d, v\ba\().d[0]
    fmul v16.2d, v\a1\().2d, v\ba\().d[1]
    fsub v\vd\().2d, v\vd\().2d, v16.2d
    fmul v16.2d, v\a2\().2d, v\bb\().d[0]
    fsub v\vd\().2d, v\vd\().2d, v16.2d
    fmul v16.2d, v\a3\().2d, v\bb\().d[1]
    fsub v\vd\().2d, v\vd\().2d, v16.2d
.endm

/* a vertex row's values o_j (v24 + j) into the run's sum: c_j = o_j x (scale T x factor X) (v0 + j); acc_j
 * = c_j (FIRST and SET), plane + c_j (FIRST), acc_j + c_j; at LAST into edge D's components */
.macro VJ_ALL op, n, c
    \op 0, 24, \c
    \op 1, 25, \c
.if \n > 2
    \op 2, 26, \c
    \op 3, 27, \c
.endif
.if \n > 4
    \op 4, 28, \c
    \op 5, 29, \c
.endif
.endm
.macro VJ_SCALE j, o, c
    CMUL \j, \o, 30, 17
.endm
.macro VJ_PLANE j, o, c
    LDCP 16, x9, \c
    fadd v\j\().2d, v16.2d, v\j\().2d
.endm
.macro VJ_ACC j, o, c
    ldr q16, [sp, #(16 * \j)]
    fadd v\j\().2d, v16.2d, v\j\().2d
.endm
.macro VJ_SAVE j, o, c
    str q\j, [sp, #(16 * \j)]
.endm
.macro VJ_OUT j, o, c
    STCP \j, x9, \c
.endm

/* w0, w1: the row's halves */
.macro VTAIL s, c, n
    lsr w3, w0, #22
    ldr x12, [x21, #G_RSCALES]
    add x12, x12, x3, lsl #4
    ldr q20, [x12]
    lsr w4, w1, #26
    add x12, x27, x4, lsl #4
    ldr q21, [x12]
    CMUL 30, 20, 21, 17                 /* rmul(scale T, factor X) */
    VJ_ALL VJ_SCALE, \n, \c
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    tbz w0, #7, 1f                      /* not FIRST: the sum so far */
    tbnz w0, #6, 2f                     /* FIRST, SET: c */
    VJ_ALL VJ_PLANE, \n, \c             /* FIRST: the plane + c */
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    b 2f
1:  VJ_ALL VJ_ACC, \n, \c
2:  tbnz w0, #8, 3f
    VJ_ALL VJ_SAVE, \n, \c
    NEXT \s
3:  VJ_ALL VJ_OUT, \n, \c
    NEXT \s
.endm

/* a vertex row's operands: l's nl components (v0..), r's nr (v<rv>...: four registers r0-r3 given) */
.macro VHEAD c, nl, l0, l1, l2, l3, l4, l5, r0, r1, r2, r3
    ldp w0, w1, [x19]
    lsl x8, x25, #1
    and w5, w1, #0x1fff
    EDGE_PLANE 10, w5
    ubfx w5, w1, #13, #13
    EDGE_PLANE 11, w5
    LDCP \l0, x10, \c
    LDCP \l1, x10, \c
.if \nl > 2
    LDCP \l2, x10, \c
    LDCP \l3, x10, \c
.endif
.if \nl > 4
    LDCP \l4, x10, \c
    LDCP \l5, x10, \c
.endif
    LDCP \r0, x11, \c
    LDCP \r1, x11, \c
    LDCP \r2, x11, \c
    LDCP \r3, x11, \c
.endm

/* the forms of edges L (u: v18, v19) and R (v: v20, v21), w1 the row's high half */
.macro VFORMS c
    and w5, w1, #0x1fff
    ldr w12, [x26, w5, uxtw #2]
    FORM_ADDR 12, 12
    LDFORM 18, 19, x12, \c
    ubfx w5, w1, #13, #13
    ldr w12, [x26, w5, uxtw #2]
    FORM_ADDR 12, 12
    LDFORM 20, 21, x12, \c
.endm

/* a propagator row's operands: x9 edge D's first component, v2 = (k0, k1), v3 = (k2, k3), d4 = 1 / (k.k)
 * (reciprocal_norm: ((k0 k0 - k1 k1) - k2 k2) - k3 k3), v6 = factor X */
.macro PHEAD c
    ldp w0, w1, [x19]
    lsl x8, x25, #1
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    FORM_ADDR 10, 9
    LDFORM 2, 3, x10, \c
    and x9, x9, #0x7fff
    lsl x9, x9, #2
    madd x9, x9, x25, x24
    fmul v4.2d, v2.2d, v2.2d
    fmul v5.2d, v3.2d, v3.2d
    mov d6, v4.d[1]
    fsub d4, d4, d6
    fsub d4, d4, d5
    mov d6, v5.d[1]
    fsub d4, d4, d6
    fmov d6, #1.0
    fdiv d4, d6, d4
    lsr w4, w1, #26
    add x12, x27, x4, lsl #4
    ldr q6, [x12]
.endm

/* ---- the rows (BODY s, contig: labels L<s>_..., the loads for ld = 1 or any ld) ---- */

.macro NEXT s
    add x19, x19, #8
    b L\s\()_loop
.endm

/* a row of helper fn(g, a, w) */
.macro ROW s, fn
    mov x0, x21
    mov x1, x22
    mov x2, x19
    bl \fn
    NEXT \s
.endm

/* SCATTER's loop: x9 the destination, x10 the source, w3 the count, w0 the row's low half (SET: bit 6);
 * \val computes v0 (the value) from v2 (the source component) and v1 (the factor) */
.macro SCATTER_LOOP s, c, val
1:  LDC 2, x10, \c
    \val
    tbnz w0, #6, 2f
    LDC 6, x9, \c
    fadd v0.2d, v6.2d, v0.2d            /* old + value */
2:  STC 0, x9, \c
    add x9, x9, x8
    add x10, x10, x8
    subs w3, w3, #1
    b.ne 1b
    NEXT \s
.endm

.macro VAL_ONE
    mov v0.16b, v2.16b
.endm
.macro VAL_NEG
    fneg v0.2d, v2.2d
.endm
.macro VAL_REAL
    fmul v0.2d, v2.2d, v1.d[0]          /* (v.re f.re, v.im f.re) */
.endm
.macro VAL_IMAG                         /* (-v.im f.im, v.re f.im) */
    fmul v4.2d, v2.2d, v1.d[1]
    fneg v3.2d, v4.2d
    ext v0.16b, v3.16b, v4.16b, #8
.endm
.macro VAL_MUL
    CMUL 0, 2, 1, 3
.endm

/* three-vector output j: v<o> = lr (v22) x (u - v)_j (lane <lane> of v<uv>) + t, t = lv r_j - ru l_j (v23, v28;
 * doubled when <two>) */
.macro THREE_J o, uv, lane, rj, lj, two
    fmul v\o\().2d, v22.2d, v\uv\().d[\lane]
    P 16, 23, \rj
    P 20, 28, \lj
    fsub v16.2d, v16.2d, v20.2d
.if \two
    fadd v16.2d, v16.2d, v16.2d
.endif
    fadd v\o\().2d, v\o\().2d, v16.2d
.endm

/* the Weyl propagators' operands: c0 (v0), c1 (v1), -c0 (v7), i c0 (v16), -i c0 (v19), -c1 (v17), i c1 (v18),
 * -i c1 (v23); v6 = factor x 1 / k.k */
.macro WEYL_C c
    mov x10, x9
    LDCP 0, x10, \c
    LDCP 1, x10, \c
    fmul v6.2d, v6.2d, v4.d[0]
    fneg v7.2d, v0.2d
    ext v16.16b, v7.16b, v0.16b, #8
    ext v19.16b, v0.16b, v7.16b, #8
    fneg v17.2d, v1.2d
    ext v18.16b, v17.16b, v1.16b, #8
    ext v23.16b, v1.16b, v17.16b, #8
.endm

/* out0 = o0 (v20) s, out1 = o1 (v22) s */
.macro WEYL_OUT s, c
    P 24, 20, 6
    P 25, 22, 6
    STCP 24, x9, \c
    STCP 25, x9, \c
    NEXT \s
.endm

.macro BODY s, c
L\s\()_loop:
    ldr w9, [x19]
    and w9, w9, #31                     /* UIR_OP */
    ldrsw x10, [x20, x9, lsl #2]
    add x10, x20, x10
    br x10

L\s\()_source:              ROW \s, SYM(uir_asm_source)

L\s\()_v_weyl_vector_a:   /* l Weyl (v0, v1), r vector (v2-v5) -> Weyl */
    VHEAD \c, 2, 0, 1, 0, 0, 0, 0, 2, 3, 4, 5
    PNI 24, 0, 5                        /* o0 = ((-i l0 r3 - i l1 r1) + l1 r2) + i l0 r0 */
    PI 18, 1, 3
    fsub v24.2d, v24.2d, v18.2d
    P 18, 1, 4
    fadd v24.2d, v24.2d, v18.2d
    PI 18, 0, 2
    fadd v24.2d, v24.2d, v18.2d
    PN 25, 0, 4                         /* o1 = ((-l0 r2 - i l0 r1) + i l1 r0) + i l1 r3 */
    PI 18, 0, 3
    fsub v25.2d, v25.2d, v18.2d
    PI 18, 1, 2
    fadd v25.2d, v25.2d, v18.2d
    PI 18, 1, 5
    fadd v25.2d, v25.2d, v18.2d
    VTAIL \s, \c, 2

L\s\()_v_weyl_vector_b:
    VHEAD \c, 2, 0, 1, 0, 0, 0, 0, 2, 3, 4, 5
    PN 24, 1, 4                         /* o0 = ((-l1 r2 + i l0 r0) + i l0 r3) + i l1 r1 */
    PI 18, 0, 2
    fadd v24.2d, v24.2d, v18.2d
    PI 18, 0, 5
    fadd v24.2d, v24.2d, v18.2d
    PI 18, 1, 3
    fadd v24.2d, v24.2d, v18.2d
    PNI 25, 1, 5                        /* o1 = ((-i l1 r3 + l0 r2) + i l0 r1) + i l1 r0 */
    P 18, 0, 4
    fadd v25.2d, v25.2d, v18.2d
    PI 18, 0, 3
    fadd v25.2d, v25.2d, v18.2d
    PI 18, 1, 2
    fadd v25.2d, v25.2d, v18.2d
    VTAIL \s, \c, 2

L\s\()_v_tensor_vector:   /* l tensor (v0-v5), r vector (v6, v7, v18, v19) -> vector */
    VHEAD \c, 6, 0, 1, 2, 3, 4, 5, 6, 7, 18, 19
    P 24, 0, 7                          /* (l0 r1 + l1 r2) + l2 r3 */
    P 20, 1, 18
    fadd v24.2d, v24.2d, v20.2d
    P 20, 2, 19
    fadd v24.2d, v24.2d, v20.2d
    P 25, 0, 6                          /* (l0 r0 + l3 r2) + l4 r3 */
    P 20, 3, 18
    fadd v25.2d, v25.2d, v20.2d
    P 20, 4, 19
    fadd v25.2d, v25.2d, v20.2d
    P 26, 1, 6                          /* (l1 r0 - l3 r1) + l5 r3 */
    P 20, 3, 7
    fsub v26.2d, v26.2d, v20.2d
    P 20, 5, 19
    fadd v26.2d, v26.2d, v20.2d
    P 27, 2, 6                          /* (l2 r0 - l4 r1) - l5 r2 */
    P 20, 4, 7
    fsub v27.2d, v27.2d, v20.2d
    P 20, 5, 18
    fsub v27.2d, v27.2d, v20.2d
    VTAIL \s, \c, 4

L\s\()_v_vector_wedge:    /* l vector (v0-v3), r vector (v4-v7) -> tensor: l_a r_b - l_b r_a */
    VHEAD \c, 4, 0, 1, 2, 3, 0, 0, 4, 5, 6, 7
    P 24, 0, 5
    P 20, 1, 4
    fsub v24.2d, v24.2d, v20.2d
    P 25, 0, 6
    P 20, 2, 4
    fsub v25.2d, v25.2d, v20.2d
    P 26, 0, 7
    P 20, 3, 4
    fsub v26.2d, v26.2d, v20.2d
    P 27, 1, 6
    P 20, 2, 5
    fsub v27.2d, v27.2d, v20.2d
    P 28, 1, 7
    P 20, 3, 5
    fsub v28.2d, v28.2d, v20.2d
    P 29, 2, 7
    P 20, 3, 6
    fsub v29.2d, v29.2d, v20.2d
    VTAIL \s, \c, 6

L\s\()_v_three_vector:    /* o_j = (l.r)(u_j - v_j) + 2 ((l.v) r_j - (r.u) l_j) */
    VHEAD \c, 4, 0, 1, 2, 3, 0, 0, 4, 5, 6, 7
    VFORMS \c
    P 22, 0, 4                          /* l.r */
    P 23, 1, 5
    fsub v22.2d, v22.2d, v23.2d
    P 23, 2, 6
    fsub v22.2d, v22.2d, v23.2d
    P 23, 3, 7
    fsub v22.2d, v22.2d, v23.2d
    DOTR 23, 0, 1, 2, 3, 20, 21         /* l.v */
    DOTR 28, 4, 5, 6, 7, 18, 19         /* r.u */
    fsub v18.2d, v18.2d, v20.2d         /* u - v */
    fsub v19.2d, v19.2d, v21.2d
    THREE_J 24, 18, 0, 4, 0, 1
    THREE_J 25, 18, 1, 5, 1, 1
    THREE_J 26, 19, 0, 6, 2, 1
    THREE_J 27, 19, 1, 7, 3, 1
    VTAIL \s, \c, 4

L\s\()_v_three_vector_full:  /* o_j = (l.r)(u_j - v_j) + ((l.(u + 2v)) r_j - (r.(2u + v)) l_j) */
    VHEAD \c, 4, 0, 1, 2, 3, 0, 0, 4, 5, 6, 7
    VFORMS \c
    fadd v24.2d, v20.2d, v20.2d         /* u + 2v */
    fadd v24.2d, v18.2d, v24.2d
    fadd v25.2d, v21.2d, v21.2d
    fadd v25.2d, v19.2d, v25.2d
    fadd v26.2d, v18.2d, v18.2d         /* 2u + v */
    fadd v26.2d, v26.2d, v20.2d
    fadd v27.2d, v19.2d, v19.2d
    fadd v27.2d, v27.2d, v21.2d
    P 22, 0, 4                          /* l.r */
    P 23, 1, 5
    fsub v22.2d, v22.2d, v23.2d
    P 23, 2, 6
    fsub v22.2d, v22.2d, v23.2d
    P 23, 3, 7
    fsub v22.2d, v22.2d, v23.2d
    DOTR 23, 0, 1, 2, 3, 24, 25         /* l.(u + 2v) */
    DOTR 28, 4, 5, 6, 7, 26, 27         /* r.(2u + v) */
    fsub v18.2d, v18.2d, v20.2d
    fsub v19.2d, v19.2d, v21.2d
    THREE_J 24, 18, 0, 4, 0, 0
    THREE_J 25, 18, 1, 5, 1, 0
    THREE_J 26, 19, 0, 6, 2, 0
    THREE_J 27, 19, 1, 7, 3, 0
    VTAIL \s, \c, 4

L\s\()_p_weyl_a:          /* c Weyl: o0 = ((-i c0 k3 - i c1 k1) + c1 k2) + i c0 k0,
                             * o1 = ((-c0 k2 - i c0 k1) + i c1 k0) + i c1 k3; out = o (factor / k.k) */
    PHEAD \c
    WEYL_C \c
    fmul v20.2d, v19.2d, v3.d[1]
    fmul v21.2d, v18.2d, v2.d[1]
    fsub v20.2d, v20.2d, v21.2d
    fmul v21.2d, v1.2d, v3.d[0]
    fadd v20.2d, v20.2d, v21.2d
    fmul v21.2d, v16.2d, v2.d[0]
    fadd v20.2d, v20.2d, v21.2d
    fmul v22.2d, v7.2d, v3.d[0]
    fmul v21.2d, v16.2d, v2.d[1]
    fsub v22.2d, v22.2d, v21.2d
    fmul v21.2d, v18.2d, v2.d[0]
    fadd v22.2d, v22.2d, v21.2d
    fmul v21.2d, v18.2d, v3.d[1]
    fadd v22.2d, v22.2d, v21.2d
    WEYL_OUT \s, \c

L\s\()_p_weyl_b:          /* o0 = ((-c1 k2 + i c0 k0) + i c0 k3) + i c1 k1,
                             * o1 = ((-i c1 k3 + c0 k2) + i c0 k1) + i c1 k0 */
    PHEAD \c
    WEYL_C \c
    fmul v20.2d, v17.2d, v3.d[0]
    fmul v21.2d, v16.2d, v2.d[0]
    fadd v20.2d, v20.2d, v21.2d
    fmul v21.2d, v16.2d, v3.d[1]
    fadd v20.2d, v20.2d, v21.2d
    fmul v21.2d, v18.2d, v2.d[1]
    fadd v20.2d, v20.2d, v21.2d
    fmul v22.2d, v23.2d, v3.d[1]
    fmul v21.2d, v0.2d, v3.d[0]
    fadd v22.2d, v22.2d, v21.2d
    fmul v21.2d, v16.2d, v2.d[1]
    fadd v22.2d, v22.2d, v21.2d
    fmul v21.2d, v18.2d, v2.d[0]
    fadd v22.2d, v22.2d, v21.2d
    WEYL_OUT \s, \c

L\s\()_p_vector:          /* c vector: out_j = c_j ((factor x -i) / k.k) */
    PHEAD \c
    movi v7.2d, #0
    fmov d16, #-1.0
    mov v7.d[1], v16.d[0]               /* (0, -1) */
    CMUL 20, 6, 7, 17
    fmul v20.2d, v20.2d, v4.d[0]
    mov x10, x9
    LDCP 0, x10, \c
    LDCP 1, x10, \c
    LDCP 2, x10, \c
    LDCP 3, x10, \c
    P 24, 0, 20
    P 25, 1, 20
    P 26, 2, 20
    P 27, 3, 20
    STCP 24, x9, \c
    STCP 25, x9, \c
    STCP 26, x9, \c
    STCP 27, x9, \c
    NEXT \s

L\s\()_kernel:          /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30): the program's
                         * uir_stub(stub, g, a, w, scaleset) of binding instance T (run_kernel) */
    ldr w9, [x19]
    lsr w9, w9, #22
    ldr x10, [x21, #G_INSTANCE]
    add x10, x10, x9, lsl #3
    ldp w0, w11, [x10]                  /* stub, scale set */
    ldr x12, [x21, #G_SCALESET_FIRST]
    ldr w12, [x12, x11, lsl #2]
    ldr x13, [x21, #G_SCALESET_SCALE]
    add x4, x13, x12, lsl #2
    mov x1, x21
    mov x2, x22
    mov x3, x19
    bl SYM(uir_stub)
    cbnz w0, Lreturn                    /* the kernel's status */
    NEXT \s

L\s\()_clear:           /* N components of edge D: 0 */
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    and w3, w1, #0xffff
    lsl x8, x25, #1
    movi v0.2d, #0
    cbz w3, 2f
1:  STC 0, x9, \c
    add x9, x9, x8
    subs w3, w3, #1
    b.ne 1b
2:  NEXT \s

L\s\()_clear_amplitude: /* amplitude D: 0 */
    ldr w0, [x19]
    ubfx w2, w0, #9, #13
    lsl x2, x2, #1
    madd x9, x2, x25, x28
    movi v0.2d, #0
    STC 0, x9, \c
    NEXT \s

L\s\()_scale:           /* N (<= 6) components of edge D: factor X x c */
    ldp w0, w1, [x19]
    and w3, w1, #0xffff
    sub w4, w3, #1
    cmp w4, #5
    b.hi 2f                             /* 0, or more than 6: nothing (as uirvm.c) */
    ubfx w2, w0, #9, #13
    EDGE_PLANE 9, w2
    lsr w4, w1, #26
    add x10, x27, x4, lsl #4
    ldr q1, [x10]
    lsl x8, x25, #1
1:  LDC 2, x9, \c
    CMUL 0, 1, 2, 3                     /* rmul(f, c) */
    STC 0, x9, \c
    add x9, x9, x8
    subs w3, w3, #1
    b.ne 1b
2:  NEXT \s

L\s\()_copy:            /* edge D's components (1-6) = edge L's x factor X (0 when the factor is 0) */
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    ubfx w3, w9, #23, #4                /* edge_components(D) */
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
    ldr q1, [x11]
    lsl x8, x25, #1
    mov d5, v1.d[1]
    fcmp d1, #0.0
    b.ne 1f
    fcmp d5, #0.0
    b.ne 1f
    movi v0.2d, #0                      /* the factor is 0: zeros */
2:  STC 0, x9, \c
    add x9, x9, x8
    subs w3, w3, #1
    b.ne 2b
    NEXT \s
1:  LDC 2, x10, \c
    CMUL 0, 2, 1, 3                     /* rmul(src, f) */
    STC 0, x9, \c
    add x9, x9, x8
    add x10, x10, x8
    subs w3, w3, #1
    b.ne 1b
3:  NEXT \s

L\s\()_scatter:         /* edge D's components (1-6) (=, SET; else +=) scatter_value(edge L's, factor X) */
    ldp w0, w1, [x19]
    ubfx w2, w0, #9, #13
    ldr w9, [x26, w2, uxtw #2]
    ubfx w3, w9, #23, #4
    sub w4, w3, #1
    cmp w4, #5
    b.hi L\s\()_scatter_none
    and x9, x9, #0x7fff
    lsl x9, x9, #2
    madd x9, x9, x25, x24
    and w5, w1, #0x1fff
    EDGE_PLANE 10, w5
    lsr w4, w1, #26
    add x11, x27, x4, lsl #4
    ldr q1, [x11]
    lsl x8, x25, #1
    mov d5, v1.d[1]                     /* f.im */
    fcmp d5, #0.0
    b.ne L\s\()_scatter_im
    fmov d6, #1.0
    fcmp d1, d6
    b.eq L\s\()_scatter_one
    fmov d6, #-1.0
    fcmp d1, d6
    b.eq L\s\()_scatter_neg
    SCATTER_LOOP \s, \c, VAL_REAL
L\s\()_scatter_one:
    SCATTER_LOOP \s, \c, VAL_ONE
L\s\()_scatter_neg:
    SCATTER_LOOP \s, \c, VAL_NEG
L\s\()_scatter_im:
    fcmp d1, #0.0
    b.ne L\s\()_scatter_mul
    SCATTER_LOOP \s, \c, VAL_IMAG
L\s\()_scatter_mul:
    SCATTER_LOOP \s, \c, VAL_MUL
L\s\()_scatter_none:
    NEXT \s

L\s\()_closure:         /* amplitude D += sum_j (l_j r_j) (component factor j x factor X), list T's 0-6 */
    ldp w0, w1, [x19]
    lsr w3, w0, #22                     /* T */
    ldr x10, [x21, #G_LIST_FIRST]
    add x10, x10, x3, lsl #2
    ldp w11, w12, [x10]                 /* list_first[t], list_first[t + 1] */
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
    ldr q1, [x12]                       /* f */
    lsl x8, x25, #1
    LDC 7, x9, \c
1:  ldr w14, [x13], #4
    add x15, x27, x14, lsl #4
    ldr q2, [x15]                       /* the component factor */
    LDC 3, x10, \c
    LDC 4, x11, \c
    CMUL 5, 3, 4, 16                    /* l r */
    CMUL 6, 2, 1, 16                    /* cf f */
    CMUL 0, 5, 6, 16
    fadd v7.2d, v7.2d, v0.2d
    add x10, x10, x8
    add x11, x11, x8
    subs w3, w3, #1
    b.ne 1b
    STC 7, x9, \c
2:  NEXT \s

L\s\()_reduce:          /* out[D] += weight N x |amplitude T (x scale X, unless 0x3f)|^2 */
    ldp w0, w1, [x19]
    lsr w3, w0, #22
    lsl x3, x3, #1
    madd x9, x3, x25, x28
    LDC 0, x9, \c
    lsr w4, w1, #26
    cmp w4, #0x3f
    b.eq 1f
    ldr x10, [x21, #G_FACTORS]
    add x10, x10, x4, lsl #4
    ldr q1, [x10]
    CMUL 2, 0, 1, 3
    mov v0.16b, v2.16b
1:  mov d1, v0.d[1]
    fmul d2, d1, d1
    fmadd d2, d0, d0, d2                /* fma(re, re, im im) */
    ldr x10, [x21, #G_WEIGHTS]
    and w5, w1, #0xffff
    ldr d3, [x10, x5, lsl #3]
    fmul d2, d3, d2
    ubfx w2, w0, #9, #13
    madd x11, x2, x25, x23              /* out + D ld */
    ldr d4, [x11]
    fadd d4, d4, d2
    str d4, [x11]
    NEXT \s

    .p2align 2
L\s\()_table:                           /* by opcode (uirvm.h): the branch's offset from the table */
    .long L\s\()_v_weyl_vector_a - L\s\()_table      /*  0 V_WEYL_VECTOR_A */
    .long L\s\()_v_weyl_vector_b - L\s\()_table      /*  1 V_WEYL_VECTOR_B */
    .long L\s\()_v_tensor_vector - L\s\()_table      /*  2 V_TENSOR_VECTOR */
    .long L\s\()_v_vector_wedge - L\s\()_table       /*  3 V_VECTOR_WEDGE */
    .long L\s\()_v_three_vector - L\s\()_table       /*  4 V_THREE_VECTOR */
    .long L\s\()_p_weyl_a - L\s\()_table             /*  5 P_WEYL_A */
    .long L\s\()_p_weyl_b - L\s\()_table             /*  6 P_WEYL_B */
    .long L\s\()_p_vector - L\s\()_table             /*  7 P_VECTOR */
    .long L\s\()_closure - L\s\()_table              /*  8 CLOSURE */
    .long L\s\()_scale - L\s\()_table                /*  9 SCALE */
    .long L\s\()_clear - L\s\()_table                /* 10 CLEAR */
    .long L\s\()_kernel - L\s\()_table               /* 11 KERNEL */
    .long L\s\()_kernel - L\s\()_table               /* 12 KERNEL_DIRECT */
    .long L\s\()_source - L\s\()_table               /* 13 SOURCE */
    .long L\s\()_clear_amplitude - L\s\()_table      /* 14 CLEAR_AMPLITUDE */
    .long L\s\()_copy - L\s\()_table                 /* 15 COPY */
    .long L\s\()_scatter - L\s\()_table              /* 16 SCATTER */
    .long L\s\()_reduce - L\s\()_table               /* 17 REDUCE */
    .long L\s\()_v_three_vector_full - L\s\()_table  /* 18 V_THREE_VECTOR_FULL */
    .rept 12                                          /* 19-30: not opcodes (validate refuses them) */
    .long L\s\()_kernel - L\s\()_table
    .endr
    .long Lend - L\s\()_table                         /* 31 END */
.endm

    .text
FUNC_BEGIN(uir_rows_asm)
    /* x0 = g, x1 = a, x2 = out */
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    sub sp, sp, #FRAME                  /* sp stays 16-byte aligned */
    mov x21, x0
    mov x22, x1
    mov x23, x2
    ldr x19, [x0, #G_ROWS]
    ldr x26, [x0, #G_EDGES]
    ldr x27, [x0, #G_RFACTORS]
    ldr x25, [x1, #A_LD]
    lsl x25, x25, #3
    ldr x9, [x1, #A_I]
    ldr x24, [x1, #A_PLANES]
    add x24, x24, x9, lsl #3
    ldr x28, [x1, #A_AMPLITUDES]
    add x28, x28, x9, lsl #3
    ldr x10, [x1]                       /* a->forms */
    add x10, x10, x9, lsl #3
    str x10, [sp, #FORMS_I]
    cmp x25, #8
    b.ne 1f
    adr x20, Lc_table                   /* ld = 1 */
    b Lc_loop
1:  adr x20, Lg_table
    b Lg_loop

    BODY c, 1
    BODY g, 0

Lend:
    mov w0, #0
Lreturn:
    add sp, sp, #FRAME
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret
FUNC_END(uir_rows_asm)

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack, "", %progbits
#endif
