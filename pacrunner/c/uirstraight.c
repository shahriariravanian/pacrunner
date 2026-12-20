/* uirstraight.c: the rows of a program as straight-line code (the "-straight" GPU devices).
 * A runner.c built with UIR_STRAIGHT includes it after uirvm.c and its uir_stub, then defines
 * uir_straight_rows (compile_straight.py): one call per row, its operands constants (plane starts,
 * forms, table indices, flags) instead of a word decoded at run time. uirvm.c's uir_rows calls it in
 * place of its fetch-decode-dispatch loop; everything else (forms, sources' wavefunctions, kernels,
 * reduction, the GPU entries, the tables) is the interpreter's.
 *
 * Each helper is the interpreter's row (uirvm.c) with its fields as arguments: the same pacops calls
 * in the same order, so the values are the interpreter's bit for bit. Kernel rows stay interpreted
 * (run_kernel on the row's word in the table): their stubs are the interpreter's. */

/* the leaf and inner functions of a hierarchical kernel (compile_umami's `hierarchical`): kept out of line,
 * so the compiler sees functions of at most `leaf_rows` rows instead of one of every row */
#if defined(__CUDACC__)
#define UIR_NOINLINE __noinline__
#elif defined(__GNUC__)
#define UIR_NOINLINE __attribute__((noinline))
#else
#define UIR_NOINLINE
#endif

/* a vertex row of opcode `op` (l nl components, r nr, writes n): l0, r0, d0 the plane starts, uf, vf
 * the operands' forms (the three-vector vertices), t its coupling scale, x its factor; vertex_row's sum */
PAC_FN static UIR_INLINE void s_vertex(const uir_program *g, const uir_arena *a, acc_cplx *acc, uint32_t op, int nl,
                                       int nr, int n, uint32_t l0, uint32_t r0, uint32_t d0, uint32_t uf, uint32_t vf,
                                       uint32_t t, uint32_t x, int first, int set, int last)
{
    pac_real l[2 * UIR_MAX_COMPONENTS], r[2 * UIR_MAX_COMPONENTS], v[2 * UIR_MAX_COMPONENTS];
    load(a, l0, nl, l);
    load(a, r0, nr, r);
    switch (op) {
    case UIR_V_WEYL_VECTOR_A: vertex_weyl_vector_a(v, l, r); break;
    case UIR_V_WEYL_VECTOR_B: vertex_weyl_vector_b(v, l, r); break;
    case UIR_V_TENSOR_VECTOR: vertex_tensor_vector(v, l, r); break;
    case UIR_V_VECTOR_WEDGE: vertex_vector_wedge(v, l, r); break;
    default: {
        pac_real u[4], q[4];
        load_form_r(a, uf, u);
        load_form_r(a, vf, q);
        if (op == UIR_V_THREE_VECTOR_FULL) vertex_three_vector_full(v, l, r, u, q);
        else vertex_three_vector(v, l, r, u, q);
    }
    }
    rcplx s = rmul(rget(g->rscales, t), rget(g->rfactors, x));
    for (int j = 0; j < n; j++) {
        acc_cplx c = ACC_OF(rmul(rget(v, j), s));
        if (!first) acc[j] = ACC_ADD(acc[j], c);
        else if (set) acc[j] = c;
        else acc[j] = ACC_ADD(ACC_OF(load1(a, d0 + j)), c);
    }
    if (last)
        for (int j = 0; j < n; j++) store1(a, d0 + j, ACC_STORE(acc[j]));
}

/* a propagator row: the current at d0 (n components), its form f, factor x */
PAC_FN static UIR_INLINE void s_propagator(const uir_program *g, const uir_arena *a, int type, int n, uint32_t d0,
                                           uint32_t f, uint32_t x)
{
    pac_real c[8], v[8];
    double q[4];
    load(a, d0, n, c);
    load_form(a, f, q);
    propagator(v, type, c, q, g->rfactors + 2 * (size_t)x);
    store(a, d0, n, v);
}

/* a closure row: amplitude d += Σ l r × component factors (list entries first .., n of them) × x */
PAC_FN static UIR_INLINE void s_closure(const uir_program *g, const uir_arena *a, uint32_t d, uint32_t l0, uint32_t r0,
                                        uint32_t first, int n, uint32_t x)
{
    pac_real l[2 * UIR_MAX_COMPONENTS], r[2 * UIR_MAX_COMPONENTS], cf[2 * UIR_MAX_COMPONENTS];
    pac_amp amp[2];
    for (int j = 0; j < n; j++) {
        uint32_t f = g->list_factor[first + j];
        cf[2 * j] = g->rfactors[2 * (size_t)f];
        cf[2 * j + 1] = g->rfactors[2 * (size_t)f + 1];
    }
    load(a, l0, n, l);
    load(a, r0, n, r);
    amp[0] = *amplitude_re(a, d);
    amp[1] = *amplitude_im(a, d);
    closure(amp, l, r, cf, n, g->rfactors + 2 * (size_t)x);
    *amplitude_re(a, d) = amp[0];
    *amplitude_im(a, d) = amp[1];
}

PAC_FN static UIR_INLINE void s_scale(const uir_program *g, const uir_arena *a, uint32_t d0, int n, uint32_t x)
{
    pac_real c[2 * UIR_MAX_COMPONENTS];
    load(a, d0, n, c);
    scale(c, n, g->rfactors + 2 * (size_t)x);
    store(a, d0, n, c);
}

PAC_FN static UIR_INLINE void s_clear(const uir_arena *a, uint32_t d0, int n)
{
    for (int j = 0; j < n; j++) store1(a, d0 + j, RZERO);
}

PAC_FN static UIR_INLINE void s_clear_amplitude(const uir_arena *a, uint32_t d)
{
    *amplitude_re(a, d) = 0.0;
    *amplitude_im(a, d) = 0.0;
}

/* a source row: family (pacops' number), n components at d0, its form f, mass scale t, factor x;
 * e its embedding (0x3ff: none) */
PAC_FN static UIR_INLINE void s_source(const uir_program *g, const uir_arena *a, int family, int n, uint32_t d0,
                                       uint32_t f, int orientation, int h, int ch, uint32_t t, uint32_t x, uint32_t e)
{
    double q[4], v[8];
    double mass = g->scales[2 * (size_t)t];
    load_form(a, f, q);
    if (e == 0x3ffu) {
        source(v, family, orientation, q, h, ch, mass, g->factors + 2 * (size_t)x);
        for (int j = 0; j < n; j++) store1d(a, d0 + j, get(v, j));
        return;
    }
    wavefunction(v, family, orientation, q, h, ch, mass);
    for (uint32_t k = g->embedding_first[e]; k < g->embedding_first[e + 1]; k++) {
        int wave = g->embedding_wave[k];
        store1d(a, d0 + (uint32_t)g->embedding_component[k],
                wave < 0 ? ZERO : mul(get(g->factors, g->embedding_factor[k]), get(v, wave)));
    }
}

/* a copy (scatter_: a scatter, with the mode `set`) row of n components from l0 to d0, factor x */
PAC_FN static UIR_INLINE void s_copy(const uir_program *g, const uir_arena *a, int scatter_, int n, uint32_t d0,
                                     uint32_t l0, int set, uint32_t x)
{
    pac_real s[2 * UIR_MAX_COMPONENTS], d[2 * UIR_MAX_COMPONENTS];
    load(a, l0, n, s);
    if (scatter_) {
        load(a, d0, n, d);
        scatter(d, s, n, set ? MODE_SET : MODE_ADD, g->rfactors + 2 * (size_t)x);
    } else {
        copy_row(d, s, n, g->rfactors + 2 * (size_t)x);
    }
    store(a, d0, n, d);
}

/* REDUCE: output h += weight w × |amplitude t (× factor x, unless 0x3f)|² */
PAC_FN static UIR_INLINE void s_reduce(const uir_program *g, const uir_arena *a, double *out, uint32_t h, uint32_t t,
                                       uint32_t x, uint32_t w)
{
    size_t d = h * a->ld;
    pac_amp amp[2] = {*amplitude_re(a, t), *amplitude_im(a, t)};
    out[d] = reduce_term(out[d], amp, x == 0x3fu ? NULL : g->factors + 2 * (size_t)x, g->weights[w]);
}
