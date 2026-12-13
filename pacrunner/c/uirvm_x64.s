/* uirvm_x64.s: EXPERIMENTAL (branch asm). uir_rows (uirvm.c) in x86-64 assembly: System V ABI,
 * ELF (Linux), GNU as. Built with -DUIR_ASM, uirvm.c's uir_rows returns uir_rows_asm(g, a, out).
 *
 * The loop reads each row's low half, takes its opcode (bits 0-4) and jumps through a branch table of
 * relative offsets, as zeno's kernels (github.com/siravan/zeno, kernels/ker_scalar.s) do. The program's
 * pointers stay in callee-saved registers for the whole run:
 *
 *     rbx  w, the current row (uint32_t[2]; g->rows + 2 k)
 *     rbp  the branch table
 *     r12  g (uir_program *)
 *     r13  a (uir_arena *)
 *     r14  out (double *)
 *     rsp  the vertex runs' sum (acc: 6 x (re, im) double, 96 bytes), 16-byte aligned for the calls
 *
 * Step 1: every row calls its C helper (uirvm.c, uir_asm_<row>: the row's C code with its shape
 * constant). Later steps move the rows here, starting with the short ones, then the vertices and
 * propagators, with the arena's pointers (planes + i, ld, the edge table, the factors) in registers too. */

    .intel_syntax noprefix

    /* uir_program and uir_arena (uirvm.h; uirvm.c asserts them) */
    .equ G_ROWS, 24
    .equ A_FORMS, 0
    .equ A_AMPLITUDES, 8
    .equ A_PLANES, 16
    .equ A_LD, 24
    .equ A_I, 32

    .equ ACC_BYTES, 96

    .text
    .globl uir_rows_asm
    .hidden uir_rows_asm
    .type uir_rows_asm, @function
    .p2align 4
uir_rows_asm:
    /* rdi = g, rsi = a, rdx = out */
    endbr64
    push rbp
    push rbx
    push r12
    push r13
    push r14
    sub rsp, ACC_BYTES                  /* 8 (return) + 40 + 96: rsp is 16-byte aligned */
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov rbx, [rdi + G_ROWS]
    lea rbp, [rip + .Ltable]

.Lloop:
    mov eax, [rbx]
    and eax, 31                         /* UIR_OP */
    movsxd rcx, dword ptr [rbp + 4 * rax]
    add rcx, rbp
    notrack jmp rcx

/* a row of helper fn(g, a, w) */
.macro ROW fn
    mov rdi, r12
    mov rsi, r13
    mov rdx, rbx
    call \fn@PLT
    add rbx, 8
    jmp .Lloop
.endm

/* a vertex row: fn(g, a, w, acc) */
.macro VERTEX fn
    mov rdi, r12
    mov rsi, r13
    mov rdx, rbx
    mov rcx, rsp
    call \fn@PLT
    add rbx, 8
    jmp .Lloop
.endm

.Lv_weyl_vector_a:      VERTEX uir_asm_vertex_weyl_vector_a
.Lv_weyl_vector_b:      VERTEX uir_asm_vertex_weyl_vector_b
.Lv_tensor_vector:      VERTEX uir_asm_vertex_tensor_vector
.Lv_vector_wedge:       VERTEX uir_asm_vertex_vector_wedge
.Lv_three_vector:       VERTEX uir_asm_vertex_three_vector
.Lv_three_vector_full:  VERTEX uir_asm_vertex_three_vector_full
.Lp_weyl_a:             ROW uir_asm_propagator_weyl_a
.Lp_weyl_b:             ROW uir_asm_propagator_weyl_b
.Lp_vector:             ROW uir_asm_propagator_vector
.Lclosure:              ROW uir_asm_closure
.Lscale:                ROW uir_asm_scale
.Lclear:                ROW uir_asm_clear
.Lsource:               ROW uir_asm_source
.Lclear_amplitude:      ROW uir_asm_clear_amplitude
.Lcopy:                 ROW uir_asm_copy
.Lscatter:              ROW uir_asm_scatter

.Lreduce:               /* uir_asm_reduce(g, a, w, out) */
    mov rdi, r12
    mov rsi, r13
    mov rdx, rbx
    mov rcx, r14
    call uir_asm_reduce@PLT
    add rbx, 8
    jmp .Lloop

.Lkernel:               /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
    mov rdi, r12
    mov rsi, r13
    mov rdx, rbx
    call uir_asm_kernel@PLT
    test eax, eax
    jnz .Lreturn                        /* the kernel's status */
    add rbx, 8
    jmp .Lloop

.Lend:
    xor eax, eax
.Lreturn:
    add rsp, ACC_BYTES
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    vzeroupper
    ret
    .size uir_rows_asm, . - uir_rows_asm

    .section .rodata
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
