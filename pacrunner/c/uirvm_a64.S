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
 *     sp   the vertex runs' sum (acc: 6 x (re, im) double, 96 bytes)
 *
 * A complex number is one q register (re in lane 0, im in lane 1). Its product is FCMLA's (fcmla #0 then
 * #90 on a zeroed register; uirvm.c's C reference: PAC_FCMLA), or, where the target has no FCMA
 * (__ARM_FEATURE_COMPLEX undefined: the Pi 4), the same bits by fmla by element (test/uirvm/fcmla_probe.c).
 *
 * The rows' code is here twice (the macro BODY): for ld = 1 (the umami libraries' one-point arena: a
 * component's re and im adjacent, one ldr q) and for any ld (re and im ld apart: ldr d + ld1 lane 1).
 *
 * Step 2: CLEAR, CLEAR_AMPLITUDE, SCALE, COPY, SCATTER, CLOSURE and REDUCE here; the vertices, propagators,
 * SOURCE and the kernels call their C helpers (uirvm.c, uir_asm_<row>). */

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
#define G_RFACTORS 208
#define A_AMPLITUDES 8
#define A_PLANES 16
#define A_LD 24
#define A_I 32

#define ACC_BYTES 96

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

/* a vertex row: fn(g, a, w, acc) */
.macro VERTEX s, fn
    mov x0, x21
    mov x1, x22
    mov x2, x19
    mov x3, sp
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

.macro BODY s, c
L\s\()_loop:
    ldr w9, [x19]
    and w9, w9, #31                     /* UIR_OP */
    ldrsw x10, [x20, x9, lsl #2]
    add x10, x20, x10
    br x10

L\s\()_v_weyl_vector_a:     VERTEX \s, SYM(uir_asm_vertex_weyl_vector_a)
L\s\()_v_weyl_vector_b:     VERTEX \s, SYM(uir_asm_vertex_weyl_vector_b)
L\s\()_v_tensor_vector:     VERTEX \s, SYM(uir_asm_vertex_tensor_vector)
L\s\()_v_vector_wedge:      VERTEX \s, SYM(uir_asm_vertex_vector_wedge)
L\s\()_v_three_vector:      VERTEX \s, SYM(uir_asm_vertex_three_vector)
L\s\()_v_three_vector_full: VERTEX \s, SYM(uir_asm_vertex_three_vector_full)
L\s\()_p_weyl_a:            ROW \s, SYM(uir_asm_propagator_weyl_a)
L\s\()_p_weyl_b:            ROW \s, SYM(uir_asm_propagator_weyl_b)
L\s\()_p_vector:            ROW \s, SYM(uir_asm_propagator_vector)
L\s\()_source:              ROW \s, SYM(uir_asm_source)

L\s\()_kernel:          /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
    mov x0, x21
    mov x1, x22
    mov x2, x19
    bl SYM(uir_asm_kernel)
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
    sub sp, sp, #ACC_BYTES              /* sp stays 16-byte aligned */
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
    add sp, sp, #ACC_BYTES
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
