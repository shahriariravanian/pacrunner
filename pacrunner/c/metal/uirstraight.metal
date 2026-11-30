/* uirstraight.metal: the rows of a program as straight-line code on Metal (device metal-straight, branch
 * ics27); c/uirstraight.c's Metal twin. A runner.metal with UIR_STRAIGHT has this file after
 * uirvm.metal and its uir_stub, then uir_straight_rows (compile_straight.py), which uirvm.metal's
 * uir_rows calls in place of its fetch-decode-dispatch loop. Each helper is uirvm.metal's row with its
 * fields as arguments (the same calls in the same order: the interpreter's bits); kernel rows stay
 * interpreted (run_kernel on the row's word in the program's table). */

static inline void s_vertex(thread const uir_program &g, thread const uir_arena &a, thread rcplx *acc, uint op, int nl,
                            int nr, int n, uint l0, uint r0, uint d0, uint uf, uint vf, uint t, uint x, int first, int set,
                            int last)
{
    float l[2 * UIR_MAX_COMPONENTS], r[2 * UIR_MAX_COMPONENTS], v[2 * UIR_MAX_COMPONENTS];
    load(a, l0, nl, l);
    load(a, r0, nr, r);
    switch (op) {
    case UIR_V_WEYL_VECTOR_A: vertex_weyl_vector_a(v, l, r); break;
    case UIR_V_WEYL_VECTOR_B: vertex_weyl_vector_b(v, l, r); break;
    case UIR_V_TENSOR_VECTOR: vertex_tensor_vector(v, l, r); break;
    case UIR_V_VECTOR_WEDGE: vertex_vector_wedge(v, l, r); break;
    default: {
        float u[4], q[4];
        load_form_r(a, uf, u);
        load_form_r(a, vf, q);
        vertex_three_vector(v, l, r, u, q);
    }
    }
    rcplx s = rmul(rgetd(g.rscales, t), rgetd(g.rfactors, x));
    for (int j = 0; j < n; j++) {
        rcplx c = rmul(rget(v, j), s);
        if (!first) acc[j] = radd(acc[j], c);
        else if (set) acc[j] = c;
        else acc[j] = radd(load1(a, d0 + j), c);
    }
    if (last)
        for (int j = 0; j < n; j++) store1(a, d0 + j, acc[j]);
}

static inline void s_propagator(thread const uir_program &g, thread const uir_arena &a, int type, int n, uint d0, uint f,
                                uint x)
{
    float c[8], v[8];
    df64 q[4];
    load(a, d0, n, c);
    load_form(a, f, q);
    propagator(v, type, c, q, rgetd(g.rfactors, x));
    store(a, d0, n, v);
}

static inline void s_closure(thread const uir_program &g, thread const uir_arena &a, uint d, uint l0, uint r0, uint first,
                             int n, uint x)
{
    float l[2 * UIR_MAX_COMPONENTS], r[2 * UIR_MAX_COMPONENTS], cf[2 * UIR_MAX_COMPONENTS];
    for (int j = 0; j < n; j++) {
        uint f = g.list_factor[first + j];
        cf[2 * j] = g.rfactors[2 * f];
        cf[2 * j + 1] = g.rfactors[2 * f + 1];
    }
    load(a, l0, n, l);
    load(a, r0, n, r);
    cdf64 amp = cdd(dd_load(*amplitude_re(a, d)), dd_load(*amplitude_im(a, d)));
    closure(amp, l, r, cf, n, rgetd(g.rfactors, x));
    *amplitude_re(a, d) = dd_store(amp.re);
    *amplitude_im(a, d) = dd_store(amp.im);
}

static inline void s_scale(thread const uir_program &g, thread const uir_arena &a, uint d0, int n, uint x)
{
    float c[2 * UIR_MAX_COMPONENTS];
    load(a, d0, n, c);
    scale(c, n, rgetd(g.rfactors, x));
    store(a, d0, n, c);
}

static inline void s_clear(thread const uir_arena &a, uint d0, int n)
{
    for (int j = 0; j < n; j++) store1(a, d0 + j, RZERO);
}

static inline void s_clear_amplitude(thread const uir_arena &a, uint d)
{
    *amplitude_re(a, d) = float2(0.0f, 0.0f);
    *amplitude_im(a, d) = float2(0.0f, 0.0f);
}

static inline void s_source(thread const uir_program &g, thread const uir_arena &a, int family, int n, uint d0, uint f,
                            int orientation, int h, int ch, uint t, uint x, uint e)
{
    df64 q[4];
    cdf64 v[4];
    df64 mass = dd_load(g.scales[2 * t]);
    load_form(a, f, q);
    if (e == 0x3ffu) {
        source(v, family, orientation, q, h, ch, mass, cgetd(g.factors, x));
        for (int j = 0; j < n; j++) store1d(a, d0 + j, v[j]);
        return;
    }
    wavefunction(v, family, orientation, q, h, ch, mass);
    for (uint k = g.embedding_first[e]; k < g.embedding_first[e + 1]; k++) {
        int wave = g.embedding_wave[k];
        store1d(a, d0 + (uint)g.embedding_component[k], wave < 0 ? CZERO : cdd_mul(cgetd(g.factors, g.embedding_factor[k]), v[wave]));
    }
}

static inline void s_copy(thread const uir_program &g, thread const uir_arena &a, int scatter_, int n, uint d0, uint l0,
                          int set, uint x)
{
    float s[2 * UIR_MAX_COMPONENTS], d[2 * UIR_MAX_COMPONENTS];
    load(a, l0, n, s);
    if (scatter_) {
        load(a, d0, n, d);
        scatter(d, s, n, set ? MODE_SET : MODE_ADD, rgetd(g.rfactors, x));
    } else {
        copy_row(d, s, n, rgetd(g.rfactors, x));
    }
    store(a, d0, n, d);
}

static inline void s_reduce(thread const uir_program &g, thread const uir_arena &a, device float2 *out, uint out_step,
                            uint h, uint t, uint x, uint w)
{
    uint d = h * out_step;
    cdf64 amp = cdd(dd_load(*amplitude_re(a, t)), dd_load(*amplitude_im(a, t)));
    bool scaled = x != 0x3fu;
    cdf64 s = scaled ? cgetd(g.factors, x) : CZERO;
    out[d] = dd_store(reduce_term(dd_load(out[d]), amp, scaled, s, dd_load(g.weights[w])));
}
