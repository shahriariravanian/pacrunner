/* uirvm_x64.s: EXPERIMENTAL (branch asm). uir_rows (uirvm.c) in x86-64 assembly: System V ABI,
 * ELF (Linux), GNU as, AVX2 + FMA (x86-64-v3). Built with -DUIR_ASM, uirvm.c's uir_rows returns
 * uir_rows_asm(g, a, out).
 *
 * The loop reads each row's low half, takes its opcode (bits 0-4) and jumps through a branch table of
 * relative offsets, as zeno's kernels (github.com/siravan/zeno, kernels/ker_scalar.s) do. The program's
 * and the arena's pointers stay in callee-saved registers for the whole run:
 *
 *     rbx  w, the current row (uint32_t[2]; g->rows + 2 k)
 *     r12  planes + 8 i: plane component k's re at r12 + 16 k ld, its im 8 ld further
 *     r13  8 ld (bytes): from a component's re to its im; 2 r13 from one component to the next
 *     r14  out (the point's first output; output h at r14 + h r13)
 *     r15  g->edges
 *     rbp  g->rfactors ((re, im) pairs: factor x at rbp + 16 x)
 *
 * and the rest in the frame (F_*): g, a, amplitudes + 8 i, the closures' lists, the weights, the double
 * factors, forms + 8 i (component j of form f at + (4 f + j) 8 ld), rscales. A fused vertex run's sum
 * (acc) is in registers, component j in xmm(15 - j): validate allows only vertex rows on one destination
 * (one shape) inside a run, so no other row runs between its rows. [rsp] (96 bytes) is unused since step 4.
 *
 * Steps 2-4: every row but SOURCE and the kernels is here; those two call their C helpers (uirvm.c,
 * uir_asm_<row>).
 *
 * The arithmetic is pacops' bit for bit: a complex product A B is (A.re B.re - A.im B.im, A.re B.im +
 * A.im B.re), pacops' rmul/mul, computed on (re, im) pairs as A.re (B.re, B.im) addsub A.im (B.im, B.re)
 * (CMUL): the same products and the same sums. No contraction, except where pacops calls fma (REDUCE). */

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

    /* the frame: acc at [rsp], then these */
    .equ F_G, 96
    .equ F_A, 104
    .equ F_AMP, 112
    .equ F_LIST_FIRST, 120
    .equ F_LIST_FACTOR, 128
    .equ F_WEIGHTS, 136
    .equ F_FACTORS, 144
    .equ F_FORMS, 152
    .equ F_RSCALES, 160
    .equ FRAME, 168                     /* 8 (return) + 48 (6 pushes) + 168: rsp is 16-byte aligned */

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

/* xmm = the component (re, im) at r; and back */
.macro LOADC xmm, r
    vmovsd \xmm, [\r]
    vmovhpd \xmm, \xmm, [\r + r13]
.endm
.macro STOREC r, xmm
    vmovlpd [\r], \xmm
    vmovhpd [\r + r13], \xmm
.endm

/* dst = A B: are = (A.re, A.re), aim = (A.im, A.im), b = (B.re, B.im), bs = (B.im, B.re); t a scratch */
.macro CMUL dst, are, aim, b, bs, t
    vmulpd \t, \aim, \bs
    vmulpd \dst, \are, \b
    vaddsubpd \dst, \dst, \t
.endm

/* xmm6 = (f.re, f.re), xmm7 = (f.im, f.im), xmm5 = (f.re, f.im), xmm4 = (f.im, f.re): the row's factor X */
.macro FACTOR                          /* scratch: r10 */
    mov r10d, [rbx + 4]
    shr r10d, 26
    shl r10d, 4
    vmovddup xmm6, [rbp + r10]
    vmovddup xmm7, [rbp + r10 + 8]
    vmovupd xmm5, [rbp + r10]
    vpermilpd xmm4, xmm5, 1
.endm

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

/* ---- the rows that call C: fn(g, a, w) ---------------------------------------------------------------- */

.macro ROW fn
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    call \fn@PLT
    jmp .Lnext
.endm

.Lsource:               ROW uir_asm_source

.Lkernel:               /* KERNEL, KERNEL_DIRECT (and, as uirvm.c's chain, opcodes 19-30) */
    mov rdi, [rsp + F_G]
    mov rsi, [rsp + F_A]
    mov rdx, rbx
    call uir_asm_kernel@PLT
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
    vxorpd xmm0, xmm0, xmm0
    lea rdx, [r13 + r13]
1:  vmovsd [rax], xmm0
    vmovsd [rax + r13], xmm0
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
    xor ecx, ecx
    mov [rax], rcx
    mov [rax + r13], rcx
    jmp .Lnext

/* ---- SCALE: N (1-6) components of edge D's current = factor X x each (pacops' scale: rmul(f, c)) ---- */
.Lscale:
    movzx ecx, word ptr [rbx + 4]       /* N */
    lea edx, [rcx - 1]
    cmp edx, 5
    ja .Lnext                           /* 0, or more than 6 (compile refuses them) */
    FIELD_D eax
    EDGE_PLANE rax, eax
    FACTOR
    lea rdx, [r13 + r13]
1:  LOADC xmm0, rax
    vpermilpd xmm1, xmm0, 1
    CMUL xmm2, xmm6, xmm7, xmm0, xmm1, xmm3
    STOREC rax, xmm2
    add rax, rdx
    dec ecx
    jnz 1b
    jmp .Lnext

/* ---- COPY, SCATTER: the components (1-6, edge D's count) of edge L's current into edge D's ---------
 * rax = destination, rdx = source, ecx = n, r8 = the step; when the destination follows the source,
 * from the last component down, so that each source component is read before it is written (the C
 * reads them all first). */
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
    FACTOR
.endm

.Lcopy:                                 /* pacops' copy_row: 0 if the factor is 0, else rmul(s, f) */
    COPY_SETUP
    vxorpd xmm3, xmm3, xmm3
    vcmpeqpd xmm3, xmm5, xmm3           /* ordered: a NaN is not 0 */
    vmovmskpd esi, xmm3
    cmp esi, 3
    je 4f
3:  LOADC xmm0, rdx
    vpermilpd xmm1, xmm0, 1
    CMUL xmm2, xmm6, xmm7, xmm0, xmm1, xmm3
    STOREC rax, xmm2
    add rax, r8
    add rdx, r8
    dec ecx
    jnz 3b
    jmp .Lnext
4:  vxorpd xmm2, xmm2, xmm2
5:  STOREC rax, xmm2
    add rax, r8
    dec ecx
    jnz 5b
    jmp .Lnext

/* SCATTER (pacops' scatter): value = the source component x the factor, with scatter_value's cases
 * (f = 1: v; -1: -v; real: v f.re; imaginary: (-v.im f.im, v.re f.im); else rmul(v, f)); SET (bit 6):
 * the destination = value, else += value */
.macro SCATTER_LOOP case
3:  LOADC xmm0, rdx
    .if \case == 0
    vmovapd xmm2, xmm0
    .elseif \case == 1
    vxorpd xmm2, xmm0, [rip + .LNEG_BOTH]
    .elseif \case == 2
    vmulpd xmm2, xmm0, xmm6
    .elseif \case == 3
    vpermilpd xmm2, xmm0, 1
    vmulpd xmm2, xmm2, xmm7
    vxorpd xmm2, xmm2, [rip + .LNEG_LOW]
    .else
    vpermilpd xmm1, xmm0, 1
    CMUL xmm2, xmm6, xmm7, xmm0, xmm1, xmm3
    .endif
    test esi, esi
    jnz 4f
    LOADC xmm1, rax
    vaddpd xmm2, xmm1, xmm2
4:  STOREC rax, xmm2
    add rax, r8
    add rdx, r8
    dec ecx
    jnz 3b
    jmp .Lnext
.endm

.Lscatter:
    COPY_SETUP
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
    LOADC xmm0, rax                     /* a */
    mov ecx, [rbx + 4]
    shr ecx, 26                         /* X */
    cmp ecx, 0x3f
    je 1f
    shl ecx, 4
    mov rdx, [rsp + F_FACTORS]
    vmovddup xmm6, [rdx + rcx]
    vmovddup xmm7, [rdx + rcx + 8]
    vpermilpd xmm1, xmm0, 1
    CMUL xmm0, xmm6, xmm7, xmm0, xmm1, xmm3   /* mul(a, s) */
1:  vpermilpd xmm1, xmm0, 1
    vmulsd xmm1, xmm1, xmm1             /* a.im a.im */
    vfmadd231sd xmm1, xmm0, xmm0        /* fma(a.re, a.re, a.im a.im) */
    movzx ecx, word ptr [rbx + 4]       /* N */
    mov rdx, [rsp + F_WEIGHTS]
    vmulsd xmm1, xmm1, [rdx + 8 * rcx]  /* weight x */
    FIELD_D eax
    imul rax, r13
    vaddsd xmm1, xmm1, [r14 + rax]      /* acc + */
    vmovsd [r14 + rax], xmm1
    jmp .Lnext

/* ---- CLOSURE: amplitude D += sum_j rmul(rmul(l_j, r_j), rmul(cf_j, f)) over list T (0-6 components;
 * pacops' closure: re, im summed in component order) ----------------------------------------------------- */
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
    FACTOR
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
    LOADC xmm8, r10
    lea r11, [r13 + r13]
1:  vmovddup xmm0, [rdx]                /* l */
    vmovddup xmm1, [rdx + r13]
    LOADC xmm2, rsi                     /* r */
    vpermilpd xmm3, xmm2, 1
    CMUL xmm9, xmm0, xmm1, xmm2, xmm3, xmm10        /* p = rmul(l, r) */
    mov eax, [r9]
    shl eax, 4
    vmovddup xmm0, [rbp + rax]          /* cf */
    vmovddup xmm1, [rbp + rax + 8]
    CMUL xmm11, xmm0, xmm1, xmm5, xmm4, xmm10       /* q = rmul(cf, f) */
    vmovddup xmm0, xmm9
    vpermilpd xmm1, xmm9, 3
    vpermilpd xmm12, xmm11, 1
    CMUL xmm13, xmm0, xmm1, xmm11, xmm12, xmm10     /* t = rmul(p, q) */
    vaddpd xmm8, xmm8, xmm13
    add rdx, r11
    add rsi, r11
    add r9, 4
    dec ecx
    jnz 1b
    STOREC r10, xmm8
    jmp .Lnext

/* ---- the vertices (uirvm.c's vertex_row, pacops' vertex_*): o = the vertex of l (edge L) and r (edge R),
 * acc_j += rmul(o_j, s), s = rmul(rscales[T], rfactors[X]); at FIRST acc_j = SET ? -0 : the destination's
 * component (-0 + c = c bit for bit, so SET is an add too); at LAST acc into the destination.
 * rax = D's component 0, rdx = l_0, rsi = r_0, rdi = 2 r13 (one component), r10 a scratch pointer;
 * xmm8/xmm9 = (s.re, s.re)/(s.im, s.im); xmm0-4 the products' scratch. ---------------------------------- */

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

/* acc_j (xmm(15 - j)): -0, loaded from r, stored to r, += x */
.macro ACC_NEG0 j
    .if \j == 0
    vmovapd xmm15, [rip + .LNEG_BOTH]
    .elseif \j == 1
    vmovapd xmm14, [rip + .LNEG_BOTH]
    .elseif \j == 2
    vmovapd xmm13, [rip + .LNEG_BOTH]
    .elseif \j == 3
    vmovapd xmm12, [rip + .LNEG_BOTH]
    .elseif \j == 4
    vmovapd xmm11, [rip + .LNEG_BOTH]
    .elseif \j == 5
    vmovapd xmm10, [rip + .LNEG_BOTH]
    .endif
.endm

.macro ACC_LOAD j, r
    .if \j == 0
    LOADC xmm15, \r
    .elseif \j == 1
    LOADC xmm14, \r
    .elseif \j == 2
    LOADC xmm13, \r
    .elseif \j == 3
    LOADC xmm12, \r
    .elseif \j == 4
    LOADC xmm11, \r
    .elseif \j == 5
    LOADC xmm10, \r
    .endif
.endm

.macro ACC_STORE j, r
    .if \j == 0
    STOREC \r, xmm15
    .elseif \j == 1
    STOREC \r, xmm14
    .elseif \j == 2
    STOREC \r, xmm13
    .elseif \j == 3
    STOREC \r, xmm12
    .elseif \j == 4
    STOREC \r, xmm11
    .elseif \j == 5
    STOREC \r, xmm10
    .endif
.endm

.macro ACC_ADD j, x
    .if \j == 0
    vaddpd xmm15, xmm15, \x
    .elseif \j == 1
    vaddpd xmm14, xmm14, \x
    .elseif \j == 2
    vaddpd xmm13, xmm13, \x
    .elseif \j == 3
    vaddpd xmm12, xmm12, \x
    .elseif \j == 4
    vaddpd xmm11, xmm11, \x
    .elseif \j == 5
    vaddpd xmm10, xmm10, \x
    .endif
.endm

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
    CMUL xmm4, xmm0, xmm1, xmm2, xmm3, xmm5        /* s = rmul(coupling, factor) */
    vmovddup xmm8, xmm4
    vpermilpd xmm9, xmm4, 3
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

/* dst = rmul(l_a, r_b) (scratch xmm0-4; dst not one of them, or xmm2) */
.macro PROD dst, a, b
    CPTR r10, rdx, \a
    vmovddup xmm0, [r10]
    vmovddup xmm1, [r10 + r13]
    CPTR r10, rsi, \b
    LOADC xmm2, r10
    vpermilpd xmm3, xmm2, 1
    CMUL \dst, xmm0, xmm1, xmm2, xmm3, xmm4
.endm

/* acc_j += rmul(o, s) (scratch xmm2-4) */
.macro OUT j, o
    vpermilpd xmm3, \o, 1
    CMUL xmm2, xmm8, xmm9, \o, xmm3, xmm4
    ACC_ADD \j, xmm2
.endm

/* x (op)= i y, etc.: y in place */
.macro SWAP y
    vpermilpd \y, \y, 1
.endm

.Lv_weyl_vector_a:
    VSETUP 2
    /* o0 = ((-i l0 r3 - i l1 r1) + l1 r2) + i l0 r0 */
    PROD xmm6, 0, 3
    SWAP xmm6
    vxorpd xmm6, xmm6, [rip + .LNEG_HIGH]          /* rneg(rmul_i(P03)) */
    PROD xmm5, 1, 1
    SWAP xmm5
    vxorpd xmm5, xmm5, [rip + .LNEG_LOW]           /* rmul_i(P11) */
    vsubpd xmm6, xmm6, xmm5
    PROD xmm5, 1, 2
    vaddpd xmm6, xmm6, xmm5
    PROD xmm5, 0, 0
    SWAP xmm5
    vaddsubpd xmm6, xmm6, xmm5
    OUT 0, xmm6
    /* o1 = ((-l0 r2 - i l0 r1) + i l1 r0) + i l1 r3 */
    PROD xmm7, 0, 2
    vxorpd xmm7, xmm7, [rip + .LNEG_BOTH]
    PROD xmm5, 0, 1
    SWAP xmm5
    vxorpd xmm5, xmm5, [rip + .LNEG_LOW]
    vsubpd xmm7, xmm7, xmm5
    PROD xmm5, 1, 0
    SWAP xmm5
    vaddsubpd xmm7, xmm7, xmm5
    PROD xmm5, 1, 3
    SWAP xmm5
    vaddsubpd xmm7, xmm7, xmm5
    OUT 1, xmm7
    VEND 2

.Lv_weyl_vector_b:
    VSETUP 2
    /* o0 = ((-l1 r2 + i l0 r0) + i l0 r3) + i l1 r1 */
    PROD xmm6, 1, 2
    vxorpd xmm6, xmm6, [rip + .LNEG_BOTH]
    PROD xmm5, 0, 0
    SWAP xmm5
    vaddsubpd xmm6, xmm6, xmm5
    PROD xmm5, 0, 3
    SWAP xmm5
    vaddsubpd xmm6, xmm6, xmm5
    PROD xmm5, 1, 1
    SWAP xmm5
    vaddsubpd xmm6, xmm6, xmm5
    OUT 0, xmm6
    /* o1 = ((-i l1 r3 + l0 r2) + i l0 r1) + i l1 r0 */
    PROD xmm7, 1, 3
    SWAP xmm7
    vxorpd xmm7, xmm7, [rip + .LNEG_HIGH]
    PROD xmm5, 0, 2
    vaddpd xmm7, xmm7, xmm5
    PROD xmm5, 0, 1
    SWAP xmm5
    vaddsubpd xmm7, xmm7, xmm5
    PROD xmm5, 1, 0
    SWAP xmm5
    vaddsubpd xmm7, xmm7, xmm5
    OUT 1, xmm7
    VEND 2

/* o_j = (P(a0, b0) op1 P(a1, b1)) op2 P(a2, b2) */
.macro TV3 j, a0, b0, op1, a1, b1, op2, a2, b2
    PROD xmm6, \a0, \b0
    PROD xmm5, \a1, \b1
    \op1 xmm6, xmm6, xmm5
    PROD xmm5, \a2, \b2
    \op2 xmm6, xmm6, xmm5
    OUT \j, xmm6
.endm

.Lv_tensor_vector:
    VSETUP 4
    TV3 0, 0, 1, vaddpd, 1, 2, vaddpd, 2, 3
    TV3 1, 0, 0, vaddpd, 3, 2, vaddpd, 4, 3
    TV3 2, 1, 0, vsubpd, 3, 1, vaddpd, 5, 3
    TV3 3, 2, 0, vsubpd, 4, 1, vsubpd, 5, 2
    VEND 4

.macro WEDGE j, a, b
    PROD xmm6, \a, \b
    PROD xmm5, \b, \a
    vsubpd xmm6, xmm6, xmm5
    OUT \j, xmm6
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

/* the three-vector vertices: rcx = u (L's form, component 0), r8 = u + 2 r13 (component 2); r9, r11 = v (R's) */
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

/* the address of a form's component j: [FC base, base2, j] */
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

/* lr = dot(l, r) into xmm5 (((P00 - P11) - P22) - P33) */
.macro DOT_LR
    PROD xmm5, 0, 0
    PROD xmm6, 1, 1
    vsubpd xmm5, xmm5, xmm6
    PROD xmm6, 2, 2
    vsubpd xmm5, xmm5, xmm6
    PROD xmm6, 3, 3
    vsubpd xmm5, xmm5, xmm6
.endm

/* dst = dot_real(x (base pointer xb), w): (((x0 w0 - x1 w1) - x2 w2) - x3 w3), w_j = (w_j, w_j) from `wj` (a
 * macro leaving it in xmm1) */
.macro DOT_REAL dst, xb, wj
    .irp j, 0, 1, 2, 3
    CPTR r10, \xb, \j
    LOADC xmm0, r10
    \wj \j
    .if \j == 0
    vmulpd \dst, xmm0, xmm1
    .else
    vmulpd xmm0, xmm0, xmm1
    vsubpd \dst, \dst, xmm0
    .endif
    .endr
.endm

.macro W_V j                            /* v_j */
    FC r10, r9, r11, \j
    vmovddup xmm1, [r10]
.endm
.macro W_U j                            /* u_j */
    FC r10, rcx, r8, \j
    vmovddup xmm1, [r10]
.endm
.macro W_UV2 j                          /* u_j + 2 v_j */
    FC r10, r9, r11, \j
    vmovsd xmm1, [r10]
    vaddsd xmm1, xmm1, xmm1
    FC r10, rcx, r8, \j
    vaddsd xmm1, xmm1, [r10]
    vmovddup xmm1, xmm1
.endm
.macro W_2UV j                          /* 2 u_j + v_j */
    FC r10, rcx, r8, \j
    vmovsd xmm1, [r10]
    vaddsd xmm1, xmm1, xmm1
    FC r10, r9, r11, \j
    vaddsd xmm1, xmm1, [r10]
    vmovddup xmm1, xmm1
.endm

/* o_j = radd(rmulr(lr, u_j - v_j), m (rmul(a, r_j) - rmul(b, l_j), x 2 if `twice`)); lr = xmm5, a = xmm10/xmm11,
 * b = xmm6/xmm7 (broadcast) */
.macro THREE_OUT j, twice
    FC r10, rcx, r8, \j
    vmovsd xmm0, [r10]
    FC r10, r9, r11, \j
    vsubsd xmm0, xmm0, [r10]
    vmovddup xmm0, xmm0
    vmulpd xmm1, xmm5, xmm0             /* rmulr(lr, u_j - v_j) */
    CPTR r10, rsi, \j
    LOADC xmm2, r10
    vpermilpd xmm3, xmm2, 1
    CMUL xmm2, xmm10, xmm11, xmm2, xmm3, xmm4       /* rmul(a, r_j) */
    CPTR r10, rdx, \j
    LOADC xmm3, r10
    vpermilpd xmm0, xmm3, 1
    CMUL xmm3, xmm6, xmm7, xmm3, xmm0, xmm4         /* rmul(b, l_j) */
    vsubpd xmm2, xmm2, xmm3
    .if \twice
    vaddpd xmm2, xmm2, xmm2             /* rmulr(, 2): exact */
    .endif
    vaddpd xmm1, xmm1, xmm2
    OUT \j, xmm1
.endm

.macro THREE wl, wr, twice
    VSETUP 4
    FORMS_UV
    DOT_LR                              /* xmm5 = l.r */
    DOT_REAL xmm6, rdx, \wl             /* l.v (l.(u + 2 v)) */
    DOT_REAL xmm7, rsi, \wr             /* r.u (r.(2 u + v)) */
    vmovddup xmm10, xmm6
    vpermilpd xmm11, xmm6, 3
    vpermilpd xmm6, xmm7, 0
    vpermilpd xmm7, xmm7, 3
    .irp j, 0, 1, 2, 3
    THREE_OUT \j, \twice
    .endr
    VEND 4
.endm

.Lv_three_vector:
    THREE W_V, W_U, 1

.Lv_three_vector_full:
    THREE W_UV2, W_2UV, 0

/* ---- the propagators (pacops' propagator_*): k = form edge_form(D), n = 1 / (((k0 k0 - k1 k1) - k2 k2) - k3 k3)
 * in double, the numerators o from the current's components c (in the C's order: x k_j is a lane multiply,
 * i z a swap and a sign, x + i y = addsub(x, swap(y))), then out = rmul(o, s), s = f n (vector: rmul(f, -i) n).
 * rax = the current, xmm8-11 = (k_j, k_j), xmm12 = (n, n), xmm6/xmm7 = (s.re, s.re)/(s.im, s.im) ------------ */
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
    vmovddup xmm8, [rcx]
    vmovddup xmm9, [rcx + r13]
    lea rcx, [rcx + 2 * r13]
    vmovddup xmm10, [rcx]
    vmovddup xmm11, [rcx + r13]
    vmulsd xmm0, xmm8, xmm8
    vmulsd xmm1, xmm9, xmm9
    vsubsd xmm0, xmm0, xmm1
    vmulsd xmm1, xmm10, xmm10
    vsubsd xmm0, xmm0, xmm1
    vmulsd xmm1, xmm11, xmm11
    vsubsd xmm0, xmm0, xmm1
    vmovsd xmm1, [rip + .LONE]
    vdivsd xmm0, xmm1, xmm0
    vmovddup xmm12, xmm0
    FACTOR
.endm

/* the two Weyl components c0 (xmm0, swapped xmm2) at rax, c1 (xmm1, swapped xmm3) at rdx; s = f n */
.macro WEYL_SETUP
    PROPAGATOR_SETUP
    vmulpd xmm5, xmm5, xmm12            /* s = rmulr(f, n) */
    vmovddup xmm6, xmm5
    vpermilpd xmm7, xmm5, 3
    lea rdx, [rax + 2 * r13]
    LOADC xmm0, rax
    LOADC xmm1, rdx
    vpermilpd xmm2, xmm0, 1
    vpermilpd xmm3, xmm1, 1
.endm

/* out0 = rmul(o0 (xmm4), s), out1 = rmul(o1 (xmm14), s) */
.macro WEYL_STORE
    vpermilpd xmm13, xmm4, 1
    CMUL xmm0, xmm6, xmm7, xmm4, xmm13, xmm15
    STOREC rax, xmm0
    vpermilpd xmm13, xmm14, 1
    CMUL xmm1, xmm6, xmm7, xmm14, xmm13, xmm15
    STOREC rdx, xmm1
    jmp .Lnext
.endm

.Lp_weyl_a:
    WEYL_SETUP
    /* o0 = ((-i c0 k3 - i c1 k1) + c1 k2) + i c0 k0 */
    vmulpd xmm4, xmm2, xmm11
    vxorpd xmm4, xmm4, [rip + .LNEG_HIGH]          /* rneg(rmul_i(c0 k3)) */
    vmulpd xmm13, xmm3, xmm9
    vxorpd xmm13, xmm13, [rip + .LNEG_LOW]         /* rmul_i(c1 k1) */
    vsubpd xmm4, xmm4, xmm13
    vmulpd xmm13, xmm1, xmm10
    vaddpd xmm4, xmm4, xmm13                       /* + c1 k2 */
    vmulpd xmm13, xmm2, xmm8
    vaddsubpd xmm4, xmm4, xmm13                    /* + i c0 k0 */
    /* o1 = ((-c0 k2 - i c0 k1) + i c1 k0) + i c1 k3 */
    vmulpd xmm14, xmm0, xmm10
    vxorpd xmm14, xmm14, [rip + .LNEG_BOTH]        /* rneg(c0 k2) */
    vmulpd xmm13, xmm2, xmm9
    vxorpd xmm13, xmm13, [rip + .LNEG_LOW]         /* rmul_i(c0 k1) */
    vsubpd xmm14, xmm14, xmm13
    vmulpd xmm13, xmm3, xmm8
    vaddsubpd xmm14, xmm14, xmm13                  /* + i c1 k0 */
    vmulpd xmm13, xmm3, xmm11
    vaddsubpd xmm14, xmm14, xmm13                  /* + i c1 k3 */
    WEYL_STORE

.Lp_weyl_b:
    WEYL_SETUP
    /* o0 = ((-c1 k2 + i c0 k0) + i c0 k3) + i c1 k1 */
    vmulpd xmm4, xmm1, xmm10
    vxorpd xmm4, xmm4, [rip + .LNEG_BOTH]          /* rneg(c1 k2) */
    vmulpd xmm13, xmm2, xmm8
    vaddsubpd xmm4, xmm4, xmm13
    vmulpd xmm13, xmm2, xmm11
    vaddsubpd xmm4, xmm4, xmm13
    vmulpd xmm13, xmm3, xmm9
    vaddsubpd xmm4, xmm4, xmm13
    /* o1 = ((-i c1 k3 + c0 k2) + i c0 k1) + i c1 k0 */
    vmulpd xmm14, xmm3, xmm11
    vxorpd xmm14, xmm14, [rip + .LNEG_HIGH]        /* rneg(rmul_i(c1 k3)) */
    vmulpd xmm13, xmm0, xmm10
    vaddpd xmm14, xmm14, xmm13
    vmulpd xmm13, xmm2, xmm9
    vaddsubpd xmm14, xmm14, xmm13
    vmulpd xmm13, xmm3, xmm8
    vaddsubpd xmm14, xmm14, xmm13
    WEYL_STORE

.Lp_vector:                             /* out_j = rmul(c_j, s), s = rmulr(rmul(f, (0, -1)), n) */
    PROPAGATOR_SETUP
    vmovapd xmm0, [rip + .LMINUS_I]
    vpermilpd xmm1, xmm0, 1
    CMUL xmm5, xmm6, xmm7, xmm0, xmm1, xmm3
    vmulpd xmm5, xmm5, xmm12
    vmovddup xmm6, xmm5
    vpermilpd xmm7, xmm5, 3
    lea rdx, [r13 + r13]
    mov ecx, 4
1:  LOADC xmm0, rax
    vpermilpd xmm1, xmm0, 1
    CMUL xmm2, xmm6, xmm7, xmm0, xmm1, xmm3
    STOREC rax, xmm2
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
    .size uir_rows_asm, . - uir_rows_asm

    .section .rodata
    .p2align 4
.LNEG_BOTH:
    .quad 0x8000000000000000, 0x8000000000000000
.LNEG_LOW:
    .quad 0x8000000000000000, 0
.LNEG_HIGH:
    .quad 0, 0x8000000000000000
.LMINUS_I:                              /* (0, -1) */
    .quad 0, 0xbff0000000000000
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
