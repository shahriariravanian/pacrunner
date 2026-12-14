/* uirvm_a64.S: EXPERIMENTAL (branch a64, plans/uirvm-asm/AARCH64.md). uir_rows (uirvm.c) in AArch64 assembly:
 * AAPCS64, ELF (Linux) or Mach-O (macOS) from this one source (cpp: SYM, HIDDEN, FUNC_BEGIN/END). Built with
 * -DUIR_ASM (and PAC_FCMLA), uirvm.c's uir_rows returns uir_rows_asm(g, a, out).
 *
 * The loop reads each row's low half, takes its opcode (bits 0-4) and branches through a table of offsets
 * from the table, as the x86-64 VM (uirvm_x64.s) does (a copy of the dispatch at each row's end, threaded
 * dispatch, measured no faster on the M4 or the Pi). The program's pointers stay in callee-saved
 * registers for the whole run:
 *
 *     x19  w, the current row (uint32_t[2]; g->rows + 2 k)
 *     x20  the branch table
 *     x21  g (uir_program *)
 *     x22  a (uir_arena *)
 *     x23  out (double *)
 *     sp   the vertex runs' sum (acc: 6 x (re, im) double, 96 bytes)
 *
 * Step 1: every row calls its C helper (uirvm.c, uir_asm_<row>: the row's C code with its shape constant).
 * Later steps move the rows here, with complex numbers in q registers (re, im) and FCMLA products. */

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

/* uir_program (uirvm.h; uirvm.c asserts it) */
#define G_ROWS 24
#define ACC_BYTES 96

    .text
FUNC_BEGIN(uir_rows_asm)
    /* x0 = g, x1 = a, x2 = out */
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]
    sub sp, sp, #ACC_BYTES              /* sp stays 16-byte aligned */
    mov x21, x0
    mov x22, x1
    mov x23, x2
    ldr x19, [x0, #G_ROWS]
    adr x20, Ltable

Lloop:
    ldr w9, [x19]
    and w9, w9, #31                     /* UIR_OP */
    ldrsw x10, [x20, x9, lsl #2]
    add x10, x20, x10
    br x10

/* a row of helper fn(g, a, w) */
.macro ROW fn
    mov x0, x21
    mov x1, x22
    mov x2, x19
    bl \fn
    add x19, x19, #8
    b Lloop
.endm

/* a vertex row: fn(g, a, w, acc) */
.macro VERTEX fn
    mov x0, x21
    mov x1, x22
    mov x2, x19
    mov x3, sp
    bl \fn
    add x19, x19, #8
    b Lloop
.endm

Lv_weyl_vector_a:       VERTEX SYM(uir_asm_vertex_weyl_vector_a)
Lv_weyl_vector_b:       VERTEX SYM(uir_asm_vertex_weyl_vector_b)
Lv_tensor_vector:       VERTEX SYM(uir_asm_vertex_tensor_vector)
Lv_vector_wedge:        VERTEX SYM(uir_asm_vertex_vector_wedge)
Lv_three_vector:        VERTEX SYM(uir_asm_vertex_three_vector)
Lv_three_vector_full:   VERTEX SYM(uir_asm_vertex_three_vector_full)
Lp_weyl_a:              ROW SYM(uir_asm_propagator_weyl_a)
Lp_weyl_b:              ROW SYM(uir_asm_propagator_weyl_b)
Lp_vector:              ROW SYM(uir_asm_propagator_vector)
Lclosure:               ROW SYM(uir_asm_closure)
Lscale:                 ROW SYM(uir_asm_scale)
Lclear:                 ROW SYM(uir_asm_clear)
Lsource:                ROW SYM(uir_asm_source)
Lclear_amplitude:       ROW SYM(uir_asm_clear_amplitude)
Lcopy:                  ROW SYM(uir_asm_copy)
Lscatter:               ROW SYM(uir_asm_scatter)

Lreduce:                /* uir_asm_reduce(g, a, w, out) */
    mov x0, x21
    mov x1, x22
    mov x2, x19
    mov x3, x23
    bl SYM(uir_asm_reduce)
    add x19, x19, #8
    b Lloop

Lkernel:                /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
    mov x0, x21
    mov x1, x22
    mov x2, x19
    bl SYM(uir_asm_kernel)
    cbnz w0, Lreturn                    /* the kernel's status */
    add x19, x19, #8
    b Lloop

Lend:
    mov w0, #0
Lreturn:
    add sp, sp, #ACC_BYTES
    ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

    .p2align 2
Ltable:                                 /* by opcode (uirvm.h): the branch's offset from Ltable */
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
FUNC_END(uir_rows_asm)

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack, "", %progbits
#endif
