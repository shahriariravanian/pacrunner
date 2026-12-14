/* uirvm: the interpreter of UIR v0.9 (uirvm.h). The arithmetic is pacops' (pacops.h), on the
 * operands loaded into local arrays, so the values are the straight-line C's bit for bit; only the
 * storage differs. A row is its word (`w`, uirvm.h), its fields read by the UIR_ macros where used. A program's runner.c includes this file (one translation unit, as nvcc wants it)
 * and defines uir_stub, which uses uir_input and uir_output. */

#include "pacops.h"
#include "uirvm.h"

#define UIR_MAX_COMPONENTS 6

#if defined(PAC_MIXED) && !defined(__CUDACC__) && !defined(PAC_MIXED_CPU)
#error "PAC_MIXED is the GPU's (nvcc): the CPU runner's arena is double (PAC_MIXED_CPU: the mixed CPU VM, SPLIT.md)"
#endif

/* the vertex runs' sum (acc): pac_real (float under PAC_MIXED, unless PAC_ACC64: double); in the
 * double build cplx, so the same bits */
#if defined(PAC_MIXED) && !defined(PAC_ACC64)
typedef rcplx acc_cplx;
#define ACC_OF(z) (z)
#define ACC_ADD(a, b) radd(a, b)
#define ACC_STORE(z) (z)
#else
typedef cplx acc_cplx;
#define ACC_OF(z) dof(z)
#define ACC_ADD(a, b) add(a, b)
#define ACC_STORE(z) rof(z)
#endif

/* inlined at every call: with the component counts constant there, the operand loops unroll and the
 * operand arrays become registers (no local memory on a GPU) */
#if defined(__CUDACC__)
#define UIR_INLINE __forceinline__
#elif defined(__GNUC__)
#define UIR_INLINE inline __attribute__((always_inline))
#else
#define UIR_INLINE inline
#endif

/* an edge-table entry's fields */
PAC_FN static inline uint32_t edge_start(const uir_program *g, uint32_t e) { return (g->edges[e] & 0x7fff) * 2; }
PAC_FN static inline uint32_t edge_form(const uir_program *g, uint32_t e) { return (g->edges[e] >> 15) & 0xff; }
PAC_FN static inline int edge_components(const uir_program *g, uint32_t e) { return (g->edges[e] >> 23) & 0xf; }

/* ---- the arena ------------------------------------------------------------------------------- */

PAC_FN static inline pac_real *plane_re(const uir_arena *a, uint32_t k) { return a->planes + (2 * (size_t)k) * a->ld + a->i; }
PAC_FN static inline pac_real *plane_im(const uir_arena *a, uint32_t k) { return a->planes + (2 * (size_t)k + 1) * a->ld + a->i; }

/* n components from plane `start` into v (re, im each), and back */
PAC_FN static UIR_INLINE void load(const uir_arena *a, uint32_t start, int n, pac_real *v)
{
    for (int j = 0; j < n; j++) {
        v[2 * j] = *plane_re(a, start + j);
        v[2 * j + 1] = *plane_im(a, start + j);
    }
}

PAC_FN static UIR_INLINE void store(const uir_arena *a, uint32_t start, int n, const pac_real *v)
{
    for (int j = 0; j < n; j++) {
        *plane_re(a, start + j) = v[2 * j];
        *plane_im(a, start + j) = v[2 * j + 1];
    }
}

PAC_FN static UIR_INLINE rcplx load1(const uir_arena *a, uint32_t k) { return rx(*plane_re(a, k), *plane_im(a, k)); }
PAC_FN static UIR_INLINE void store1(const uir_arena *a, uint32_t k, rcplx z) { *plane_re(a, k) = z.re; *plane_im(a, k) = z.im; }
/* a component as double, and a double into a component (rounded to pac_real): the kernels' and sources' */
PAC_FN static UIR_INLINE cplx load1d(const uir_arena *a, uint32_t k) { return dof(load1(a, k)); }
PAC_FN static UIR_INLINE void store1d(const uir_arena *a, uint32_t k, cplx z) { store1(a, k, rof(z)); }

/* momentum form f into q[4] */
PAC_FN static UIR_INLINE void load_form(const uir_arena *a, uint32_t f, double *q)
{
    for (int j = 0; j < 4; j++) q[j] = a->forms[(4 * (size_t)f + j) * a->ld + a->i];
}

/* momentum form f as pac_real (the three-vector vertex's) */
PAC_FN static UIR_INLINE void load_form_r(const uir_arena *a, uint32_t f, pac_real *q)
{
    for (int j = 0; j < 4; j++) q[j] = (pac_real)a->forms[(4 * (size_t)f + j) * a->ld + a->i];
}

PAC_FN static inline pac_amp *amplitude_re(const uir_arena *a, uint32_t k) { return a->amplitudes + (2 * (size_t)k) * a->ld + a->i; }
PAC_FN static inline pac_amp *amplitude_im(const uir_arena *a, uint32_t k) { return a->amplitudes + (2 * (size_t)k + 1) * a->ld + a->i; }

/* ---- the rows -------------------------------------------------------------------------------- */

/* A vertex row of opcode `op`: l has nl components, r nr, the vertex writes n (the opcode's shape,
 * which validate checks); its values × (coupling × factor) into the run's sum `acc`, stored at LAST.
 * Called with constant op, nl, nr, n (run_vertex), so every loop has a constant bound. */
PAC_FN static UIR_INLINE void vertex_row(const uir_program *g, const uir_arena *a, const uint32_t *w, acc_cplx *acc,
                                         uint32_t op, int nl, int nr, int n)
{
    pac_real l[2 * UIR_MAX_COMPONENTS], r[2 * UIR_MAX_COMPONENTS], v[2 * UIR_MAX_COMPONENTS];
    load(a, edge_start(g, UIR_L(w)), nl, l);
    load(a, edge_start(g, UIR_R(w)), nr, r);
    switch (op) {
    case UIR_V_WEYL_VECTOR_A: vertex_weyl_vector_a(v, l, r); break;
    case UIR_V_WEYL_VECTOR_B: vertex_weyl_vector_b(v, l, r); break;
    case UIR_V_TENSOR_VECTOR: vertex_tensor_vector(v, l, r); break;
    case UIR_V_VECTOR_WEDGE: vertex_vector_wedge(v, l, r); break;
    default: {
        pac_real u[4], q[4];
        load_form_r(a, edge_form(g, UIR_L(w)), u);
        load_form_r(a, edge_form(g, UIR_R(w)), q);
        if (op == UIR_V_THREE_VECTOR_FULL) vertex_three_vector_full(v, l, r, u, q);
        else vertex_three_vector(v, l, r, u, q);
    }
    }
    uint32_t d = edge_start(g, UIR_D(w));
    rcplx s = rmul(rget(g->rscales, UIR_T(w)), rget(g->rfactors, UIR_X(w)));
    uint32_t first = UIR_FIRST(w), set = UIR_SET(w);
#ifdef PAC_FUSED   /* the fused rows (pacops.h): the sum + v_j s as FCMLA's chain onto it */
    for (int j = 0; j < n; j++) {
        if (!first) acc[j] = dof(rcmla(rof(acc[j]), rget(v, j), s));
        else if (set) acc[j] = dof(rmul(rget(v, j), s));
        else acc[j] = dof(rcmla(load1(a, d + j), rget(v, j), s));
    }
#else
    for (int j = 0; j < n; j++) {
        acc_cplx c = ACC_OF(rmul(rget(v, j), s));
        if (!first) acc[j] = ACC_ADD(acc[j], c);
        else if (set) acc[j] = c;
        else acc[j] = ACC_ADD(ACC_OF(load1(a, d + j)), c);
    }
#endif
    if (UIR_LAST(w))
        for (int j = 0; j < n; j++) store1(a, d + j, ACC_STORE(acc[j]));
}

PAC_FN static UIR_INLINE void run_vertex(const uir_program *g, const uir_arena *a, const uint32_t *w, acc_cplx *acc)
{
    switch (UIR_OP(w)) {
    case UIR_V_WEYL_VECTOR_A: vertex_row(g, a, w, acc, UIR_V_WEYL_VECTOR_A, 2, 4, 2); break;
    case UIR_V_WEYL_VECTOR_B: vertex_row(g, a, w, acc, UIR_V_WEYL_VECTOR_B, 2, 4, 2); break;
    case UIR_V_TENSOR_VECTOR: vertex_row(g, a, w, acc, UIR_V_TENSOR_VECTOR, 6, 4, 4); break;
    case UIR_V_VECTOR_WEDGE: vertex_row(g, a, w, acc, UIR_V_VECTOR_WEDGE, 4, 4, 6); break;
    case UIR_V_THREE_VECTOR_FULL: vertex_row(g, a, w, acc, UIR_V_THREE_VECTOR_FULL, 4, 4, 4); break;
    default: vertex_row(g, a, w, acc, UIR_V_THREE_VECTOR, 4, 4, 4); break;
    }
}

/* a propagator row of type `type` on a current of n components: the current's new values */
PAC_FN static UIR_INLINE void propagator_row(const uir_program *g, const uir_arena *a, const uint32_t *w, int type, int n)
{
    pac_real c[8], v[8];
    double q[4];
    uint32_t d = edge_start(g, UIR_D(w));
    load(a, d, n, c);
    load_form(a, edge_form(g, UIR_D(w)), q);
    propagator(v, type, c, q, g->rfactors + 2 * (size_t)UIR_X(w));
    store(a, d, n, v);
}

PAC_FN static UIR_INLINE void run_propagator(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    switch (UIR_OP(w)) {
    case UIR_P_WEYL_A: propagator_row(g, a, w, PROPAGATOR_WEYL_A, 2); break;
    case UIR_P_WEYL_B: propagator_row(g, a, w, PROPAGATOR_WEYL_B, 2); break;
    default: propagator_row(g, a, w, PROPAGATOR_VECTOR, 4); break;
    }
}

/* a closure row of n components: amplitude += Σ l[j] r[j] × component factor j × factor */
PAC_FN static UIR_INLINE void closure_row(const uir_program *g, const uir_arena *a, const uint32_t *w, uint32_t first, int n)
{
    pac_real l[2 * UIR_MAX_COMPONENTS], r[2 * UIR_MAX_COMPONENTS], cf[2 * UIR_MAX_COMPONENTS];
    pac_amp amp[2];
    for (int j = 0; j < n; j++) {
        uint32_t f = g->list_factor[first + j];
        cf[2 * j] = g->rfactors[2 * (size_t)f];
        cf[2 * j + 1] = g->rfactors[2 * (size_t)f + 1];
    }
    load(a, edge_start(g, UIR_L(w)), n, l);
    load(a, edge_start(g, UIR_R(w)), n, r);
    uint32_t d = UIR_D(w);
    amp[0] = *amplitude_re(a, d);
    amp[1] = *amplitude_im(a, d);
    closure(amp, l, r, cf, n, g->rfactors + 2 * (size_t)UIR_X(w));
    *amplitude_re(a, d) = amp[0];
    *amplitude_im(a, d) = amp[1];
}

PAC_FN static UIR_INLINE void run_closure(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    uint32_t t = UIR_T(w), first = g->list_first[t];
    switch (g->list_first[t + 1] - first) {   /* 0 to 6 (compile refuses more), each a constant count */
    case 0: break;
    case 1: closure_row(g, a, w, first, 1); break;
    case 2: closure_row(g, a, w, first, 2); break;
    case 3: closure_row(g, a, w, first, 3); break;
    case 4: closure_row(g, a, w, first, 4); break;
    case 5: closure_row(g, a, w, first, 5); break;
    case 6: closure_row(g, a, w, first, 6); break;
    default: break;   /* refused by compile (vm_unsupported) */
    }
}

/* a scale row of n components: c[j] = factor × c[j] */
PAC_FN static UIR_INLINE void scale_row(const uir_program *g, const uir_arena *a, const uint32_t *w, int n)
{
    pac_real c[2 * UIR_MAX_COMPONENTS];
    uint32_t d = edge_start(g, UIR_D(w));
    load(a, d, n, c);
    scale(c, n, g->rfactors + 2 * (size_t)UIR_X(w));
    store(a, d, n, c);
}

PAC_FN static UIR_INLINE void run_scale(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    switch (UIR_N(w)) {   /* 0 to 6 (compile refuses more), each a constant count */
    case 0: break;
    case 1: scale_row(g, a, w, 1); break;
    case 2: scale_row(g, a, w, 2); break;
    case 3: scale_row(g, a, w, 3); break;
    case 4: scale_row(g, a, w, 4); break;
    case 5: scale_row(g, a, w, 5); break;
    case 6: scale_row(g, a, w, 6); break;
    default: break;   /* refused by compile (vm_unsupported) */
    }
}

PAC_FN static UIR_INLINE void run_clear(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    uint32_t d = edge_start(g, UIR_D(w)), n = UIR_N(w);
    for (uint32_t j = 0; j < n; j++) store1(a, d + j, RZERO);
}

/* kernel row w's input of code `code` (kind bits 0-2, imaginary part 3, n from 4; uirvm.h) */
PAC_FN static UIR_INLINE double uir_input(const uir_program *g, const uir_arena *a, const uint32_t *w, uint32_t code,
                                          const uint32_t *scaleset)
{
    uint32_t kind = code & 7, im = (code >> 3) & 1, n = code >> 4;
    double q[4];
    switch (kind) {
    case UIR_IN_L: return (double)(im ? *plane_im(a, edge_start(g, UIR_L(w)) + n) : *plane_re(a, edge_start(g, UIR_L(w)) + n));
    case UIR_IN_R: return (double)(im ? *plane_im(a, edge_start(g, UIR_R(w)) + n) : *plane_re(a, edge_start(g, UIR_R(w)) + n));
    case UIR_OUT: return (double)(im ? *plane_im(a, edge_start(g, UIR_D(w)) + n) : *plane_re(a, edge_start(g, UIR_D(w)) + n));
    case UIR_MOMENTUM_U: load_form(a, edge_form(g, UIR_L(w)), q); return q[n];
    case UIR_MOMENTUM_V: load_form(a, edge_form(g, UIR_R(w)), q); return q[n];
    case UIR_IN_SCALE: return g->scales[2 * (size_t)scaleset[n]];
    default: return g->factors[2 * (size_t)UIR_X(w) + im];
    }
}

/* kernel row w's output pair into component `component` of its current, with the row's mode
 * (KERNEL_DIRECT: the pair as it is; else × factor); the pairs in order (in double, as the kernel) */
PAC_FN static UIR_INLINE void uir_output(const uir_program *g, const uir_arena *a, const uint32_t *w, uint32_t component,
                                         cplx pair)
{
    uint32_t j = edge_start(g, UIR_D(w)) + component;
    cplx value = UIR_OP(w) == UIR_KERNEL_DIRECT ? pair : mul(pair, get(g->factors, UIR_X(w)));
    store1d(a, j, combine(load1d(a, j), value, UIR_SET(w) ? MODE_SET : MODE_ADD));
}

#ifdef PAC_MIXED_CPU
/* EXPERIMENTAL (branch asm, plans/uirvm-asm/SPLIT.md): the mixed CPU VM runs the f64 kernels (kernel_c), not
 * runner.c's PAC_MIXED ones: uir_stub64, appended to runner.c by codegen/compile_vm_packed.py */
int uir_stub64(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, const uint32_t *scaleset);
#define UIR_STUB uir_stub64
#else
#define UIR_STUB uir_stub
#endif

/* a kernel row: its binding instance's stub and scale set, run by the program's uir_stub */
PAC_FN static UIR_INLINE int run_kernel(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    uint32_t t = UIR_T(w), s = g->instance[2 * (size_t)t], set = g->instance[2 * (size_t)t + 1];
    return UIR_STUB(s, g, a, w, g->scaleset_scale + g->scaleset_first[set]);
}

/* a source row of family `family` (pacops' number: the physical type's − 1), n components: factor ×
 * the wavefunction at its edge's form, into its edge's current; with an embedding (E), each entry's
 * component = its factor × the wavefunction's component (or zero), the other components unchanged */
PAC_FN static UIR_INLINE void source_row(const uir_program *g, const uir_arena *a, const uint32_t *w, int family, int n)
{
    double q[4], v[8];
    uint32_t t = UIR_N(w), e = UIR_E(w), d = edge_start(g, UIR_D(w));
    int orientation = (t >> 3) & 1 ? ANTIPARTICLE : PARTICLE, h = (int)((t >> 4) & 7) - 2, ch = (int)((t >> 7) & 3) - 1;
    double mass = g->scales[2 * (size_t)UIR_T(w)];
    load_form(a, edge_form(g, UIR_D(w)), q);
    if (e == 0x3ffu) {
        source(v, family, orientation, q, h, ch, mass, g->factors + 2 * (size_t)UIR_X(w));
        for (int j = 0; j < n; j++) store1d(a, d + j, get(v, j));
        return;
    }
    wavefunction(v, family, orientation, q, h, ch, mass);
    for (uint32_t k = g->embedding_first[e]; k < g->embedding_first[e + 1]; k++) {
        int wave = g->embedding_wave[k];
        store1d(a, d + (uint32_t)g->embedding_component[k],
                wave < 0 ? ZERO : mul(get(g->factors, g->embedding_factor[k]), get(v, wave)));
    }
}

/* the template's family (bits 0-2, the physical type's number: SCALAR 1, WEYL 2, DIRAC 3, VECTOR 4) */
PAC_FN static UIR_INLINE void run_source(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    switch (UIR_N(w) & 7) {
    case 1: source_row(g, a, w, FAMILY_SCALAR, 1); break;
    case 2: source_row(g, a, w, FAMILY_WEYL, 2); break;
    case 3: source_row(g, a, w, FAMILY_DIRAC, 4); break;
    case 4: source_row(g, a, w, FAMILY_VECTOR, 4); break;
    default: break;   /* not a source family (validate) */
    }
}

/* a copy (scatter: with the mode) row of n components: the source's components × factor into the
 * destination, as pacops' copy_row (scatter) */
PAC_FN static UIR_INLINE void copy_row_n(const uir_program *g, const uir_arena *a, const uint32_t *w, int scatter_, int n)
{
    pac_real s[2 * UIR_MAX_COMPONENTS], d[2 * UIR_MAX_COMPONENTS];
    uint32_t dst = edge_start(g, UIR_D(w));
    load(a, edge_start(g, UIR_L(w)), n, s);
    if (scatter_) {
        load(a, dst, n, d);
        scatter(d, s, n, UIR_SET(w) ? MODE_SET : MODE_ADD, g->rfactors + 2 * (size_t)UIR_X(w));
    } else {
        copy_row(d, s, n, g->rfactors + 2 * (size_t)UIR_X(w));
    }
    store(a, dst, n, d);
}

PAC_FN static UIR_INLINE void run_copy(const uir_program *g, const uir_arena *a, const uint32_t *w, int scatter_)
{
    switch (edge_components(g, UIR_D(w))) {   /* 1 to 6 (compile refuses more), each a constant count */
    case 1: copy_row_n(g, a, w, scatter_, 1); break;
    case 2: copy_row_n(g, a, w, scatter_, 2); break;
    case 3: copy_row_n(g, a, w, scatter_, 3); break;
    case 4: copy_row_n(g, a, w, scatter_, 4); break;
    case 5: copy_row_n(g, a, w, scatter_, 5); break;
    case 6: copy_row_n(g, a, w, scatter_, 6); break;
    default: break;   /* refused by compile (vm_unsupported) */
    }
}

/* REDUCE: output D += weight N × |amplitude T (× its scale X, unless none)|², as pacops' reduce_term
 * (output h of the point at out[h ld], as momenta and the arena) */
PAC_FN static UIR_INLINE void run_reduce(const uir_program *g, const uir_arena *a, const uint32_t *w, double *out)
{
    uint32_t t = UIR_T(w), x = UIR_X(w);
    size_t d = UIR_D(w) * a->ld;
    pac_amp amp[2] = {*amplitude_re(a, t), *amplitude_im(a, t)};
    out[d] = reduce_term(out[d], amp, x == 0x3fu ? NULL : g->factors + 2 * (size_t)x, g->weights[UIR_N(w)]);
}

#ifdef UIR_STRAIGHT
/* the rows as straight-line code (uirstraight.c; the program's runner.c defines it) */
PAC_FN static int uir_straight_rows(const uir_program *g, const uir_arena *a, double *out);
#endif

#if defined(UIR_ASM) && defined(__aarch64__)
/* EXPERIMENTAL (branch a64, plans/uirvm-asm/AARCH64.md): uir_rows in AArch64 assembly (uirvm_a64.S, Linux and
 * macOS): the row loop, its dispatch through a branch table, and every row but SOURCE, which calls the
 * helper below (a kernel row calls the program's uir_stub) (hidden: global for the assembly, not exported from a library). Built with PAC_FCMLA
 * (pacops.h: the complex product as FCMLA's, the assembly's; the C reference of the same bits). */
#if defined(PAC_MIXED_CPU) && defined(PAC_UIR_PACKED)
#define UIR_ASM_MIXED 1                 /* the mixed packed VM (uirvm_a64_mixed.S, step 6): no PAC_FCMLA */
#endif
#if defined(__CUDACC__) || (defined(PAC_MIXED) && !defined(UIR_ASM_MIXED)) || \
    (!defined(UIR_ASM_MIXED) && !defined(PAC_FCMLA)) || (defined(UIR_ASM_MIXED) && defined(PAC_FCMLA))
#error "UIR_ASM on aarch64: the double build's with PAC_FCMLA (scalar, or packed: PAC_UIR_PACKED = 2), or the mixed packed VM's"
#endif
#include <stddef.h>
/* the layout the assembly reads (uirvm_a64.S) */
_Static_assert(offsetof(uir_program, rows) == 24 && offsetof(uir_program, edges) == 40 &&
               offsetof(uir_program, factors) == 56 && offsetof(uir_program, list_first) == 104 &&
               offsetof(uir_program, list_factor) == 112 && offsetof(uir_program, weights) == 176 &&
               offsetof(uir_program, rscales) == 200 && offsetof(uir_program, rfactors) == 208 &&
               offsetof(uir_program, scaleset_first) == 152 && offsetof(uir_program, scaleset_scale) == 160 &&
               offsetof(uir_program, instance) == 168 && offsetof(uir_program, scales) == 48,
               "uir_program: uirvm_a64.S's and uirvm_a64_packed.S's G_*");
_Static_assert(offsetof(uir_arena, forms) == 0 && offsetof(uir_arena, amplitudes) == 8 && offsetof(uir_arena, planes) == 16 &&
               offsetof(uir_arena, ld) == 24 && offsetof(uir_arena, i) == 32, "uir_arena: uirvm_a64.S's A_*");
#ifndef UIR_ASM_MIXED
_Static_assert(sizeof(pac_real) == 8 && sizeof(pac_amp) == 8, "uirvm_a64.S: double planes and amplitudes");
#endif
#ifndef UIR_ASM_MIXED
_Static_assert(sizeof(acc_cplx) == 16, "the vertex runs' sum: 6 x 16 bytes on uirvm_a64.S's stack");
#endif

#define UIR_ASM_FN __attribute__((visibility("hidden"), noinline, used))
UIR_ASM_FN void uir_asm_source(const uir_program *g, const uir_arena *a, const uint32_t *w) { run_source(g, a, w); }

__attribute__((visibility("hidden"))) int uir_rows_asm(const uir_program *g, const uir_arena *a, double *out);
#if defined(PAC_UIR_PACKED) && !defined(UIR_ASM_MIXED) && PAC_UIR_PACKED != 2
#error "the aarch64 packed VM (uirvm_a64_packed.S): PAC_UIR_PACKED = 2 (float64x2)"
#endif
#if defined(UIR_ASM_MIXED) && PAC_UIR_PACKED != 4
#error "the aarch64 mixed packed VM (uirvm_a64_mixed.S): PAC_UIR_PACKED = 4 (float32x4)"
#endif
#elif defined(UIR_ASM)
/* EXPERIMENTAL (branch asm): uir_rows in x86-64 assembly (uirvm_x64.s, assembled and linked beside
 * runner.c; AVX2 + FMA): the row loop, its dispatch on the opcode through a branch table, the program's
 * and the arena's pointers in registers, and every row but SOURCE and the kernels, which call the helpers
 * below (hidden: global for the assembly, not exported from a library). */
#if defined(PAC_MIXED_CPU) && defined(PAC_UIR_PACKED)
#define UIR_ASM_MIXED 1                 /* the mixed packed VM (uirvm_x64_mixed.S, plans/uirvm-asm/SPLIT.md) */
#endif
#if !defined(__x86_64__) || defined(__CUDACC__) || (defined(PAC_MIXED) && !defined(UIR_ASM_MIXED)) || !defined(__ELF__)
#error "UIR_ASM is the x86-64 ELF (Linux) double build's, or the mixed packed VM's (PAC_MIXED_CPU, PAC_UIR_PACKED)"
#endif
#include <stddef.h>
/* the layout the assembly reads (uirvm_x64.s's .equ) */
_Static_assert(offsetof(uir_program, rows) == 24 && offsetof(uir_program, edges) == 40 &&
               offsetof(uir_program, factors) == 56 && offsetof(uir_program, list_first) == 104 &&
               offsetof(uir_program, list_factor) == 112 && offsetof(uir_program, weights) == 176 &&
               offsetof(uir_program, rscales) == 200 && offsetof(uir_program, rfactors) == 208,
               "uir_program: uirvm_x64.s");
_Static_assert(offsetof(uir_program, scales) == 48 && offsetof(uir_program, scaleset_first) == 152 &&
               offsetof(uir_program, scaleset_scale) == 160 && offsetof(uir_program, instance) == 168,
               "uir_program: uirvm_x64_packed.S's offsets");
_Static_assert(offsetof(uir_arena, forms) == 0 && offsetof(uir_arena, amplitudes) == 8 &&
               offsetof(uir_arena, planes) == 16 && offsetof(uir_arena, ld) == 24 && offsetof(uir_arena, i) == 32,
               "uir_arena: uirvm_x64.s");

#define UIR_ASM_FN __attribute__((visibility("hidden"), noinline, used))
UIR_ASM_FN void uir_asm_source(const uir_program *g, const uir_arena *a, const uint32_t *w) { run_source(g, a, w); }
UIR_ASM_FN int uir_asm_kernel(const uir_program *g, const uir_arena *a, const uint32_t *w) { return run_kernel(g, a, w); }

__attribute__((visibility("hidden"))) int uir_rows_asm(const uir_program *g, const uir_arena *a, double *out);

#endif

#if defined(UIR_ASM) && defined(PAC_UIR_PACKED)
/* the packed VM (uirvm_x64_packed.S, plans/uirvm-asm/PACKED.md; aarch64: uirvm_a64_packed.S, AARCH64.md): a->ld = PAC_UIR_PACKED points, i = 0. SOURCE
 * runs here on each lane in turn; a kernel row through the program's uir_stub_lanes */
#define UIR_LANES_FOR(stmt) \
    for (size_t k = 0; k < a->ld; k++) { uir_arena const lane = {a->forms, a->amplitudes, a->planes, a->ld, k}; stmt; }
UIR_ASM_FN void uir_asm_lanes_source(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    UIR_LANES_FOR(run_source(g, &lane, w))
}
#if defined(UIR_ASM_MIXED) && defined(PAC_ACC64)
#error "the mixed packed VM sums the vertices in floats: no PAC_ACC64"
#endif
/* a packed stub's output pair into component `component` of its current on the block's lanes (o: re, im
 * columns): uir_output's operations, the row decoded once */
PAC_FN static UIR_INLINE void uir_output_lanes(const uir_program *g, const uir_arena *a, const uint32_t *w,
                                               uint32_t component, const double *ore, const double *oim)
{
    uint32_t j = edge_start(g, UIR_D(w)) + component;
    pac_real *dre = plane_re(a, j), *dim = plane_im(a, j);
    double fr = g->factors[2 * (size_t)UIR_X(w)], fi = g->factors[2 * (size_t)UIR_X(w) + 1];
    int direct = UIR_OP(w) == UIR_KERNEL_DIRECT, set = UIR_SET(w) != 0;
    for (int k = 0; k < PAC_UIR_PACKED; k++) {
#ifdef PAC_FCMLA   /* mul(pair, factor) as FCMLA's (pacops.h) */
        double vr = direct ? ore[k] : fma(-oim[k], fi, fma(ore[k], fr, 0.0));
        double vi = direct ? oim[k] : fma(oim[k], fr, fma(ore[k], fi, 0.0));
#else
        double vr = direct ? ore[k] : ore[k] * fr - oim[k] * fi;
        double vi = direct ? oim[k] : ore[k] * fi + oim[k] * fr;
#endif
        dre[k] = (pac_real)(set ? vr : (double)dre[k] + vr);
        dim[k] = (pac_real)(set ? vi : (double)dim[k] + vi);
    }
}

/* the program's packed stubs (runner.c, codegen/compile_vm_packed.py; the testbench's: lane by lane) */
int uir_stub_lanes(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, const uint32_t *scaleset);
UIR_ASM_FN int uir_asm_lanes_kernel(const uir_program *g, const uir_arena *a, const uint32_t *w)
{
    uint32_t t = UIR_T(w), s = g->instance[2 * (size_t)t], set = g->instance[2 * (size_t)t + 1];
    return uir_stub_lanes(s, g, a, w, g->scaleset_scale + g->scaleset_first[set]);
}
__attribute__((visibility("hidden"))) int uir_rows_packed(const uir_program *g, const uir_arena *a, double *out);
#endif

PAC_FN int uir_rows(const uir_program *g, const uir_arena *a, double *out)
{
#ifdef UIR_STRAIGHT
    return uir_straight_rows(g, a, out);
#endif
#if defined(UIR_ASM) && !defined(UIR_ASM_MIXED) && !defined(PAC_FUSED)   /* PAC_FUSED: the packed VM's only */
    return uir_rows_asm(g, a, out);
#endif
    acc_cplx acc[UIR_MAX_COMPONENTS];   /* the fused run's sum (registers: every index is a constant where used) */
    for (uint32_t k = 0;;) {
        const uint32_t *w = g->rows + 2 * (size_t)k++;
        uint32_t op = UIR_OP(w);
        if (op == UIR_END) break;
        if (op <= UIR_V_THREE_VECTOR || op == UIR_V_THREE_VECTOR_FULL) {
            run_vertex(g, a, w, acc);
        } else if (op <= UIR_P_VECTOR) {
            run_propagator(g, a, w);
        } else if (op == UIR_CLOSURE) {
            run_closure(g, a, w);
        } else if (op == UIR_SCALE) {
            run_scale(g, a, w);
        } else if (op == UIR_CLEAR) {
            run_clear(g, a, w);
        } else if (op == UIR_SOURCE) {
            run_source(g, a, w);
        } else if (op == UIR_CLEAR_AMPLITUDE) {
            *amplitude_re(a, UIR_D(w)) = 0.0;
            *amplitude_im(a, UIR_D(w)) = 0.0;
        } else if (op == UIR_COPY || op == UIR_SCATTER) {
            run_copy(g, a, w, op == UIR_SCATTER);
        } else if (op == UIR_REDUCE) {
            run_reduce(g, a, w, out);
        } else {
            int status = run_kernel(g, a, w);
            if (status != 0) return status;
        }
    }
    return 0;
}

/* ---- forms, sources, reduction --------------------------------------------------------------- */

PAC_FN void uir_forms_layout(const uir_program *g, const uir_arena *a, const double *momenta, size_t leg_step,
                             size_t component_step)
{
    for (uint32_t f = 0; f < g->forms; f++)
        for (int j = 0; j < 4; j++) {
            double v = 0.0;
            for (uint32_t t = g->form_first[f]; t < g->form_first[f + 1]; t++) {
                uint32_t leg = g->term_leg[t];
                double x = g->crossing_leg
                    ? g->crossing_sign[leg] * momenta[leg_step * g->crossing_leg[leg] + component_step * j]
                    : momenta[leg_step * leg + component_step * j];
                v = v + g->term_coefficient[t] * x;
            }
            a->forms[(4 * (size_t)f + j) * a->ld + a->i] = v;
        }
}

PAC_FN void uir_forms(const uir_program *g, const uir_arena *a, const double *momenta)
{
    uir_forms_layout(g, a, momenta, 4 * a->ld, a->ld);
}

/* output h × the group factor, as pacops' group */
PAC_FN void uir_group(const uir_program *g, const uir_arena *a, double *out)
{
    if (g->group_numerator == g->group_denominator) return;
    for (uint32_t h = 0; h < g->outputs; h++)
        out[h * a->ld] = group(out[h * a->ld], g->group_numerator, g->group_denominator);
}

PAC_FN int uir_run_layout(const uir_program *g, const uir_arena *a, const double *momenta, size_t leg_step,
                          size_t component_step, double *out)
{
    uir_forms_layout(g, a, momenta, leg_step, component_step);
    for (uint32_t h = 0; h < g->outputs; h++) out[h * a->ld] = 0.0;
    int status = uir_rows(g, a, out);
    if (status != 0) return status;
    uir_group(g, a, out);
    return 0;
}

PAC_FN int uir_run(const uir_program *g, const uir_arena *a, const double *momenta, double *out)
{
    return uir_run_layout(g, a, momenta, 4 * a->ld, a->ld, out);
}

#if defined(PAC_UIR_PACKED) && !defined(__CUDACC__)
/* EXPERIMENTAL (branch asm, plans/uirvm-asm/PACKED.md): a block of a->ld points (lanes) of a SIMD chunk, as
 * umami_pac.c's PAC_SIMD path calls a kernel. The arena holds the block (ld = the lanes, i = 0; zero before
 * the call); component j of leg l of lane k at momenta[(4 l + j) chunk + k], output h of lane k to
 * out[h chunk + k]. With UIR_ASM the rows run packed (uir_rows_packed, the lanes at once); without, the C
 * uir_rows on each lane in turn (the testbench's reference build). Returns 0, or the first failing kernel's
 * status (the outputs are then those so far, as uir_run's). */
PAC_FN int uir_run_lanes(const uir_program *g, const uir_arena *a, const double *momenta, size_t chunk, double *out)
{
    enum { L = PAC_UIR_PACKED };
    size_t const lanes = L;         /* = a->ld */
    double o[g->outputs * lanes];   /* the block's outputs, h at o[h lanes + k] */
    int status = 0;
    /* the forms of the block: uir_forms_layout's terms in its order, each lane's sum v + c x as its own */
    for (uint32_t f = 0; f < g->forms; f++)
        for (int j = 0; j < 4; j++) {
            double v[L];
            for (int k = 0; k < L; k++) v[k] = 0.0;
            for (uint32_t t = g->form_first[f]; t < g->form_first[f + 1]; t++) {
                uint32_t leg = g->term_leg[t];
                double c = g->term_coefficient[t];
                if (g->crossing_leg) {
                    double s = g->crossing_sign[leg];
                    const double *m = momenta + 4 * chunk * g->crossing_leg[leg] + chunk * (size_t)j;
                    for (int k = 0; k < L; k++) v[k] = v[k] + c * (s * m[k]);
                } else {
                    const double *m = momenta + 4 * chunk * leg + chunk * (size_t)j;
                    for (int k = 0; k < L; k++) v[k] = v[k] + c * m[k];
                }
            }
            double *d = a->forms + (4 * (size_t)f + j) * L;
            for (int k = 0; k < L; k++) d[k] = v[k];
        }
    for (size_t e = 0; e < g->outputs * lanes; e++) o[e] = 0.0;
#ifdef UIR_ASM
    status = uir_rows_packed(g, a, o);
#else
    for (size_t k = 0; k < lanes; k++) {   /* every lane up to its failing kernel, as the packed rows */
        uir_arena const lane = {a->forms, a->amplitudes, a->planes, a->ld, k};
        int s = uir_rows(g, &lane, o + k);
        if (status == 0) status = s;
    }
#endif
    if (status == 0 && g->group_numerator != g->group_denominator)   /* uir_group, each lane */
        for (size_t e = 0; e < g->outputs * lanes; e++) o[e] = group(o[e], g->group_numerator, g->group_denominator);
    for (uint32_t h = 0; h < g->outputs; h++)
        for (int k = 0; k < L; k++) out[h * chunk + k] = o[h * lanes + k];
    return status;
}
#endif
