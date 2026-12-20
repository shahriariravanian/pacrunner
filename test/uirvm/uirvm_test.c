/* uirvm_test: a testbench of the UIR interpreter (pacrunner/c/uirvm.c), independent of the rest of
 * pacrunner. Each case is a small program (mostly one row + END, or a vertex run of a few rows, or a
 * random mix) over random tables, a random arena and random momenta; uir_run's arena and outputs are
 * compared bit for bit with a reference that executes the same rows from their fields (not their
 * encoding) on a copy, with pacops' functions on the gathered operands. The whole arena is compared
 * (every point of a strided arena), so a row that writes what it should not fails too.
 *
 *   uirvm_test [--cases N] [--seed S] [--only NAME] [--save FILE | --compare FILE] [--lanes] [-v]
 *   uirvm_test --bench [ROWS] [--lanes]
 *
 * --save writes each test's hash of the VM's results; --compare checks them against such a file:
 * that catches a change of the values when pacops itself changes (the reference uses pacops too).
 * --bench times uir_rows on programs of ROWS rows of one kind (ld = 1), ns per row.
 *
 * --lanes (a build with PAC_UIR_PACKED = 4 or 8: make PACKED=4 the C, make ASM=avx2|avx512 the packed VM):
 * every case runs a block of PAC_UIR_PACKED points (ld = the lanes, i = 0) through uir_run_lanes, each lane
 * checked against the reference on that lane; --bench --lanes times the block's rows, ns per row and point.
 *
 * MIXED=1 (PAC_MIXED, the GPU's mixed precision on the CPU: plans/uirvm-asm/SPLIT.md): the planes are floats
 * (pac_real), the current rows take the rounded tables (rscales, rfactors), the vertex sums are floats unless
 * PAC_ACC64; the forms, the sources, the kernels' inputs and outputs, the amplitudes (pac_amp) and the outputs
 * stay double. The reference follows the same rules with pacops' functions. */

#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pacops.h"
#include "uirvm.h"
#include "tb.h"

/* ---- random numbers (xorshift64*) ---------------------------------------------------------------- */

static uint64_t rng = 88172645463325252ull;
static uint64_t rnd(void)
{
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return rng * 2685821657736338717ull;
}
static double urand(void) { return (double)(rnd() >> 11) * 0x1p-53; }
static double srand1(void) { return 2 * urand() - 1; }
static int irand(int n) { return (int)(rnd() % (uint64_t)n); }

/* ---- the tables ---------------------------------------------------------------------------------- */

enum {
    LEGS = 6, FORMS = 14, AMPS = 8, OUTS = 4, NSCALES = 16, NFACTORS = 63, NLISTS = 8, NSETS = 4, SETSIZE = 4,
    NINST = 8, NSTUBS = 4, NWEIGHTS = 8, EDGES_PER = 8, NEDGES = 6 * EDGES_PER, MAXROWS = 1 << 16,
    MAXEMB = 256, MAXTERMS = 64
};

static uint32_t edges[NEDGES];
static int edge_n[NEDGES], edge_st[NEDGES], edge_fm[NEDGES], nplanes;
static double scales[2 * NSCALES], factors[2 * (NFACTORS + 1)], weights[NWEIGHTS];
#ifdef PAC_MIXED
static pac_real rscales_tab[2 * NSCALES], rfactors_tab[2 * (NFACTORS + 1)];   /* the rounded copies (PAC_MIXED) */
#else
#define rscales_tab scales
#define rfactors_tab factors
#endif
static uint32_t form_first[FORMS + 1], term_leg[MAXTERMS];
static double term_coef[MAXTERMS];
static uint32_t crossing_leg[LEGS];
static double crossing_sign[LEGS];
static uint32_t list_first[NLISTS + 1], list_factor[NLISTS * 6];
static uint32_t emb_first[MAXEMB + 1];
static int32_t emb_comp[MAXEMB * 6], emb_wave[MAXEMB * 6];
static uint32_t emb_factor[MAXEMB * 6];
static int nemb;
static uint32_t set_first[NSETS + 1], set_scale[NSETS * SETSIZE], instance[2 * NINST];
static uint32_t words[2 * (MAXROWS + 1)];
static uir_program G;

/* the edge of `count` components, number k (0-7) */
static int edge_of(int count, int k) { return (count - 1) * EDGES_PER + k; }
static int pick_edge(int count) { return edge_of(count, irand(EDGES_PER)); }

static void layout_edges(void)
{
    int start = 0;
    for (int c = 1; c <= 6; c++)
        for (int k = 0; k < EDGES_PER; k++) {
            int e = edge_of(c, k);
            edge_n[e] = c;
            edge_st[e] = start;
            start += (c + 1) & ~1;   /* the encoding stores start / 2 */
        }
    nplanes = start;
}

/* factor values the rows treat specially first (copy: 0; scatter: ±1, real, imaginary) */
static const double special_factors[][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {2, 0}, {0, 0.5}, {-0.75, 0}};

static void make_tables(void)
{
    for (int e = 0; e < NEDGES; e++) {
        edge_fm[e] = irand(FORMS);
        edges[e] = (uint32_t)(edge_st[e] / 2) | (uint32_t)edge_fm[e] << 15 | (uint32_t)edge_n[e] << 23 |
                   (uint32_t)irand(16) << 27;
    }
    /* scale 0 is (0, 0): a massless source's mass; the others' real parts are masses > 0 */
    scales[0] = scales[1] = 0;
    for (int s = 1; s < NSCALES; s++) { scales[2 * s] = 0.1 + 2 * urand(); scales[2 * s + 1] = srand1(); }
    int ns = (int)(sizeof special_factors / sizeof special_factors[0]);
    for (int f = 0; f <= NFACTORS; f++) {
        if (f < ns) { factors[2 * f] = special_factors[f][0]; factors[2 * f + 1] = special_factors[f][1]; }
        else { factors[2 * f] = srand1(); factors[2 * f + 1] = srand1(); }
    }
    for (int w = 0; w < NWEIGHTS; w++) weights[w] = 2 * urand();
    /* forms: f < LEGS is leg f; the others 2-4 terms */
    static const double coef[] = {1, -1, 0.5, 2, -0.25};
    int t = 0;
    for (int f = 0; f < FORMS; f++) {
        form_first[f] = (uint32_t)t;
        if (f < LEGS) { term_leg[t] = (uint32_t)f; term_coef[t++] = 1.0; continue; }
        int n = 2 + irand(3);
        for (int k = 0; k < n; k++) { term_leg[t] = (uint32_t)irand(LEGS); term_coef[t++] = coef[irand(5)]; }
    }
    form_first[FORMS] = (uint32_t)t;
    for (int l = 0; l < LEGS; l++) crossing_leg[l] = (uint32_t)l;
    for (int l = LEGS - 1; l > 0; l--) { int k = irand(l + 1); uint32_t x = crossing_leg[l]; crossing_leg[l] = crossing_leg[k]; crossing_leg[k] = x; }
    for (int l = 0; l < LEGS; l++) crossing_sign[l] = irand(2) ? 1.0 : -1.0;
    /* lists: list t has t % 7 entries (0-6) */
    int n = 0;
    for (int l = 0; l < NLISTS; l++) {
        list_first[l] = (uint32_t)n;
        for (int k = 0; k < l % 7; k++) list_factor[n++] = (uint32_t)irand(NFACTORS);
    }
    list_first[NLISTS] = (uint32_t)n;
    for (int s = 0; s < NSETS; s++) {
        set_first[s] = (uint32_t)(SETSIZE * s);
        for (int k = 0; k < SETSIZE; k++) set_scale[SETSIZE * s + k] = (uint32_t)irand(NSCALES);
    }
    set_first[NSETS] = NSETS * SETSIZE;
    for (int k = 0; k < NINST; k++) { instance[2 * k] = (uint32_t)irand(NSTUBS); instance[2 * k + 1] = (uint32_t)irand(NSETS); }
#ifdef PAC_MIXED
    for (int k = 0; k < 2 * NSCALES; k++) rscales_tab[k] = (pac_real)scales[k];
    for (int k = 0; k < 2 * (NFACTORS + 1); k++) rfactors_tab[k] = (pac_real)factors[k];
#endif
    /* the stubs: inputs from 4-component L, R, D currents (kernel rows use those) */
    for (int s = 0; s < TB_MAX_STUBS; s++) {
        tb_stub *b = &tb_stubs[s];
        b->inputs = irand(TB_MAX_IN + 1);
        b->status = 0;
        for (int j = 0; j < b->inputs; j++) {
            uint32_t kind = (uint32_t)irand(7), im = (uint32_t)irand(2), m = (uint32_t)irand(4);
            b->codes[j] = kind | im << 3 | m << 4;
        }
        int perm[4] = {0, 1, 2, 3};
        for (int k = 3; k > 0; k--) { int r = irand(k + 1), x = perm[k]; perm[k] = perm[r]; perm[r] = x; }
        b->outputs = 1 + irand(4);
        for (int k = 0; k < b->outputs; k++) b->components[k] = (uint32_t)perm[k];
    }
    nemb = 0;
    emb_first[0] = 0;
    static const long groups[][2] = {{1, 1}, {1, 4}, {3, 8}, {2, 3}};
    int g = irand(4);
    G.group_numerator = groups[g][0];
    G.group_denominator = groups[g][1];
    G.crossing_leg = irand(2) ? crossing_leg : NULL;
}

static void init_program(void)
{
    layout_edges();
    memset(&G, 0, sizeof G);
    G.version = UIR_VERSION;
    G.legs = LEGS; G.forms = FORMS; G.planes = (uint32_t)nplanes; G.amplitudes = AMPS; G.outputs = OUTS;
    G.rows = words; G.edges = edges; G.scales = scales; G.factors = factors;
    G.form_first = form_first; G.term_leg = term_leg; G.term_coefficient = term_coef;
    G.crossing_sign = crossing_sign;
    G.list_first = list_first; G.list_factor = list_factor;
    G.embedding_first = emb_first; G.embedding_component = emb_comp; G.embedding_wave = emb_wave;
    G.embedding_factor = emb_factor;
    G.scaleset_first = set_first; G.scaleset_scale = set_scale; G.instance = instance;
    G.weights = weights; G.rscales = rscales_tab; G.rfactors = rfactors_tab;
}

/* ---- rows: their fields, and their encoding (uirvm.h) -------------------------------------------- */

typedef struct {
    uint32_t op, set, first, last, d, t, l, r, n, x, e;
    int wide;   /* the high half holds N (and E) instead of L, R */
} row;

static void encode(const row *rows, int nrows)
{
    for (int k = 0; k < nrows; k++) {
        const row *w = &rows[k];
        words[2 * k] = w->op | w->set << 6 | w->first << 7 | w->last << 8 | w->d << 9 | w->t << 22;
        words[2 * k + 1] = (w->wide ? (w->n | w->e << 16) : (w->l | w->r << 13)) | w->x << 26;
    }
    words[2 * nrows] = UIR_END;
    words[2 * nrows + 1] = 0;
    G.words = (uint32_t)nrows + 1;
}

static const char *op_name(uint32_t op)
{
    static const char *names[] = {"V_WEYL_VECTOR_A", "V_WEYL_VECTOR_B", "V_TENSOR_VECTOR", "V_VECTOR_WEDGE",
                                  "V_THREE_VECTOR", "P_WEYL_A", "P_WEYL_B", "P_VECTOR", "CLOSURE", "SCALE",
                                  "CLEAR", "KERNEL", "KERNEL_DIRECT", "SOURCE", "CLEAR_AMPLITUDE", "COPY",
                                  "SCATTER", "REDUCE", "V_THREE_VECTOR_FULL"};
    return op < sizeof names / sizeof names[0] ? names[op] : op == UIR_END ? "END" : "?";
}

static void print_row(const row *w)
{
    fprintf(stderr, "    %-16s set %u first %u last %u D %u T %u", op_name(w->op), w->set, w->first, w->last, w->d, w->t);
    if (w->wide) fprintf(stderr, " N %u E %u X %u\n", w->n, w->e, w->x);
    else fprintf(stderr, " L %u R %u X %u\n", w->l, w->r, w->x);
}

/* the vertex opcodes' shapes: l, r, out components (by opcode: V_THREE_VECTOR_FULL is 18) */
static const int vshape[UIR_V_THREE_VECTOR_FULL + 1][3] = {
    [UIR_V_WEYL_VECTOR_A] = {2, 4, 2}, [UIR_V_WEYL_VECTOR_B] = {2, 4, 2}, [UIR_V_TENSOR_VECTOR] = {6, 4, 4},
    [UIR_V_VECTOR_WEDGE] = {4, 4, 6}, [UIR_V_THREE_VECTOR] = {4, 4, 4}, [UIR_V_THREE_VECTOR_FULL] = {4, 4, 4}};

/* the vertex opcodes; a random one */
static const int vops[] = {UIR_V_WEYL_VECTOR_A, UIR_V_WEYL_VECTOR_B, UIR_V_TENSOR_VECTOR, UIR_V_VECTOR_WEDGE,
                           UIR_V_THREE_VECTOR, UIR_V_THREE_VECTOR_FULL};
#define NVOPS ((int)(sizeof vops / sizeof vops[0]))
static int random_vop(void) { return vops[irand(NVOPS)]; }

static row vertex_row_of(uint32_t op, uint32_t d, int first, int last, int set)
{
    row w = {0};
    w.op = op; w.d = d; w.first = (uint32_t)first; w.last = (uint32_t)last; w.set = (uint32_t)set;
    do w.l = (uint32_t)pick_edge(vshape[op][0]); while (w.l == d);
    do w.r = (uint32_t)pick_edge(vshape[op][1]); while (w.r == d);
    w.t = (uint32_t)irand(NSCALES); w.x = (uint32_t)irand(NFACTORS);
    return w;
}

/* a vertex run: 1 to len rows into one current, opcodes of one output shape */
static int gen_vertex_run(row *rows, int op, int len)
{
    /* the opcodes of op's output shape */
    static const int same[UIR_V_THREE_VECTOR_FULL + 1][3] = {
        [UIR_V_WEYL_VECTOR_A] = {0, 1, 0}, [UIR_V_WEYL_VECTOR_B] = {0, 1, 1},
        [UIR_V_TENSOR_VECTOR] = {2, 4, UIR_V_THREE_VECTOR_FULL}, [UIR_V_VECTOR_WEDGE] = {3, 3, 3},
        [UIR_V_THREE_VECTOR] = {2, 4, UIR_V_THREE_VECTOR_FULL}, [UIR_V_THREE_VECTOR_FULL] = {2, 4, UIR_V_THREE_VECTOR_FULL}};
    uint32_t d = (uint32_t)pick_edge(vshape[op][2]);
    int set = irand(2);
    for (int k = 0; k < len; k++) {
        uint32_t o = k == 0 ? (uint32_t)op : (uint32_t)same[op][irand(3)];
        rows[k] = vertex_row_of(o, d, k == 0, k == len - 1, set);
    }
    return len;
}

static row gen_propagator(uint32_t op)
{
    row w = {0};
    w.op = op; w.d = (uint32_t)pick_edge(op == UIR_P_VECTOR ? 4 : 2); w.x = (uint32_t)irand(NFACTORS);
    return w;
}

static row gen_closure(void)
{
    row w = {0};
    w.op = UIR_CLOSURE; w.t = (uint32_t)irand(NLISTS); w.d = (uint32_t)irand(AMPS); w.x = (uint32_t)irand(NFACTORS);
    int m = (int)(list_first[w.t + 1] - list_first[w.t]), c = m ? m : 1 + irand(6);
    w.l = (uint32_t)pick_edge(c); w.r = (uint32_t)pick_edge(c);
    return w;
}

static row gen_scale_clear(uint32_t op)
{
    row w = {0};
    w.op = op; w.wide = 1;
    int c = 1 + irand(6);
    w.d = (uint32_t)pick_edge(c); w.n = (uint32_t)irand(c + 1); w.x = (uint32_t)irand(NFACTORS);
    return w;
}

static row gen_source(int embedded)
{
    static const int fam_n[5] = {0, 1, 2, 4, 4};
    row w = {0};
    w.op = UIR_SOURCE; w.wide = 1;
    int f = 1 + irand(4), anti = irand(2), h = irand(2) ? 1 : -1, ch = irand(2) ? 1 : -1;
    if (f == 1) h = 0;
    w.t = (uint32_t)(irand(3) == 0 ? 0 : irand(NSCALES));   /* the mass: scale 0 is massless */
    if (f == 4 && w.t != 0 && irand(3) == 0) h = 0;          /* a massive vector's longitudinal */
    w.n = (uint32_t)f | (uint32_t)anti << 3 | (uint32_t)(h + 2) << 4 | (uint32_t)(ch + 1) << 7;
    w.x = (uint32_t)irand(NFACTORS);
    int n = fam_n[f];
    if (!embedded || nemb >= MAXEMB) {
        w.d = (uint32_t)pick_edge(n); w.e = 0x3ff;
        return w;
    }
    int c = n + irand(7 - n);   /* the current: n to 6 components */
    if (c > 6) c = 6;
    w.d = (uint32_t)pick_edge(c);
    int perm[6] = {0, 1, 2, 3, 4, 5};
    for (int k = c - 1; k > 0; k--) { int r = irand(k + 1), x = perm[k]; perm[k] = perm[r]; perm[r] = x; }
    int m = 1 + irand(c), base = (int)emb_first[nemb];
    for (int k = 0; k < m; k++) {
        emb_comp[base + k] = perm[k];
        emb_wave[base + k] = irand(n + 1) - 1;
        emb_factor[base + k] = (uint32_t)irand(NFACTORS);
    }
    w.e = (uint32_t)nemb++;
    emb_first[nemb] = (uint32_t)(base + m);
    return w;
}

static row gen_copy(uint32_t op)
{
    row w = {0};
    w.op = op; w.set = (uint32_t)irand(2);
    int c = 1 + irand(6);
    w.d = (uint32_t)pick_edge(c); w.l = (uint32_t)pick_edge(c);   /* L = D: in place */
    w.x = (uint32_t)(irand(2) ? irand(8) : irand(NFACTORS));     /* the special factors often */
    return w;
}

static row gen_reduce(void)
{
    row w = {0};
    w.op = UIR_REDUCE; w.wide = 1;
    w.d = (uint32_t)irand(OUTS); w.t = (uint32_t)irand(AMPS); w.n = (uint32_t)irand(NWEIGHTS);
    w.x = irand(3) == 0 ? 0x3fu : (uint32_t)irand(NFACTORS);
    return w;
}

static row gen_kernel(uint32_t op)
{
    row w = {0};
    w.op = op; w.set = (uint32_t)irand(2); w.t = (uint32_t)irand(NINST);
    w.d = (uint32_t)pick_edge(4); w.l = (uint32_t)pick_edge(4); w.r = (uint32_t)pick_edge(4);
    w.x = (uint32_t)irand(NFACTORS);
    return w;
}

static row gen_clear_amplitude(void)
{
    row w = {0};
    w.op = UIR_CLEAR_AMPLITUDE; w.d = (uint32_t)irand(AMPS);
    return w;
}

/* a random mix of rows (vertex runs whole) */
static int gen_mix(row *rows, int target)
{
    int n = 0;
    while (n < target) {
        switch (irand(12)) {
        case 0: case 1: case 2: n += gen_vertex_run(rows + n, random_vop(), 1 + irand(4)); break;
        case 3: rows[n++] = gen_propagator((uint32_t)(UIR_P_WEYL_A + irand(3))); break;
        case 4: rows[n++] = gen_closure(); break;
        case 5: rows[n++] = gen_scale_clear(irand(2) ? UIR_SCALE : UIR_CLEAR); break;
        case 6: rows[n++] = gen_source(irand(2)); break;
        case 7: rows[n++] = gen_copy(irand(2) ? UIR_COPY : UIR_SCATTER); break;
        case 8: rows[n++] = gen_reduce(); break;
        case 9: rows[n++] = gen_kernel(irand(2) ? UIR_KERNEL : UIR_KERNEL_DIRECT); break;
        case 10: rows[n++] = gen_clear_amplitude(); break;
        default: n += gen_vertex_run(rows + n, 4, 1 + irand(3)); break;
        }
    }
    return n;
}

/* ---- the arena ----------------------------------------------------------------------------------- */

typedef struct {
    double *forms, *out;
    pac_amp *amps;
    pac_real *planes;
    size_t ld, i;
} arena;

static size_t n_forms(size_t ld) { return 4 * FORMS * ld; }
static size_t n_amps(size_t ld) { return 2 * AMPS * ld; }
static size_t n_planes(size_t ld) { return 2 * (size_t)nplanes * ld; }
static size_t n_out(size_t ld) { return OUTS * ld; }

static void arena_alloc(arena *a, size_t ld)
{
    a->forms = malloc(n_forms(ld) * sizeof(double));
    a->amps = malloc(n_amps(ld) * sizeof(pac_amp));
    a->planes = malloc(n_planes(ld) * sizeof(pac_real));
    a->out = malloc(n_out(ld) * sizeof(double));
    a->ld = ld;
}

static void arena_free(arena *a)
{
    free(a->forms); free(a->amps); free(a->planes); free(a->out);
}

static void arena_copy(arena *to, const arena *from)
{
    memcpy(to->forms, from->forms, n_forms(from->ld) * sizeof(double));
    memcpy(to->amps, from->amps, n_amps(from->ld) * sizeof(pac_amp));
    memcpy(to->planes, from->planes, n_planes(from->ld) * sizeof(pac_real));
    memcpy(to->out, from->out, n_out(from->ld) * sizeof(double));
    to->ld = from->ld; to->i = from->i;
}

static double fill1(void)
{
    int c = irand(64);
    return c == 0 ? 0.0 : c == 1 ? -0.0 : c == 2 ? 1.0 : srand1();
}

/* fills of each element type (doubles; pac_real and pac_amp, rounded under PAC_MIXED) */
#define FILL(name, T) static void name(T *p, size_t n) { for (size_t k = 0; k < n; k++) p[k] = (T)fill1(); }
FILL(fill, double)
FILL(fill_r, pac_real)
FILL(fill_a, pac_amp)

static void arena_random(arena *a)
{
    fill(a->forms, n_forms(a->ld)); fill_a(a->amps, n_amps(a->ld));
    fill_r(a->planes, n_planes(a->ld)); fill(a->out, n_out(a->ld));
}

/* a leg's momentum: massless or massive, outgoing (E > 0) or crossed (E < 0), sometimes along z */
static void random_leg(double *k)
{
    double p[3], m = irand(4) == 0 ? 0.1 + urand() : 0.0, size = 0.1 + 10 * urand();
    if (irand(8) == 0) { p[0] = p[1] = 0; p[2] = irand(2) ? size : -size; }
    else {
        double s;
        do { p[0] = srand1(); p[1] = srand1(); p[2] = srand1(); s = p[0] * p[0] + p[1] * p[1] + p[2] * p[2]; } while (s > 1 || s < 1e-3);
        s = size / sqrt(s);
        for (int j = 0; j < 3; j++) p[j] *= s;
    }
    double E = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + m * m);
    if (irand(3) == 0) { E = -E; for (int j = 0; j < 3; j++) p[j] = -p[j]; }
    k[0] = E; k[1] = p[0]; k[2] = p[1]; k[3] = p[2];
}

/* momenta[leg_step l + component_step j + point] for every point of ld */
static void random_momenta(double *m, size_t ld, size_t leg_step, size_t component_step)
{
    for (size_t i = 0; i < ld; i++)
        for (int l = 0; l < LEGS; l++) {
            double k[4];
            random_leg(k);
            for (int j = 0; j < 4; j++) m[leg_step * l + component_step * j + i] = k[j];
        }
}

/* ---- the reference ------------------------------------------------------------------------------- */

#define RE(a, k) ((a)->planes[(2 * (size_t)(k)) * (a)->ld + (a)->i])
#define IM(a, k) ((a)->planes[(2 * (size_t)(k) + 1) * (a)->ld + (a)->i])
#define ARE(a, k) ((a)->amps[(2 * (size_t)(k)) * (a)->ld + (a)->i])
#define AIM(a, k) ((a)->amps[(2 * (size_t)(k) + 1) * (a)->ld + (a)->i])
#define OUT(a, h) ((a)->out[(size_t)(h) * (a)->ld + (a)->i])

static void ref_load(const arena *a, int start, int n, pac_real *v)
{
    for (int j = 0; j < n; j++) { v[2 * j] = RE(a, start + j); v[2 * j + 1] = IM(a, start + j); }
}

static void ref_store(arena *a, int start, int n, const pac_real *v)
{
    for (int j = 0; j < n; j++) { RE(a, start + j) = v[2 * j]; IM(a, start + j) = v[2 * j + 1]; }
}

static void ref_form(const arena *a, int f, double *q)
{
    for (int j = 0; j < 4; j++) q[j] = a->forms[(4 * (size_t)f + j) * a->ld + a->i];
}

/* a form rounded to pac_real (the three-vector vertices') */
static void ref_form_r(const arena *a, int f, pac_real *q)
{
    for (int j = 0; j < 4; j++) q[j] = (pac_real)a->forms[(4 * (size_t)f + j) * a->ld + a->i];
}

/* a double pair into a component, rounded to pac_real (sources, kernel outputs) */
static void ref_put_d(arena *a, int k, cplx z) { RE(a, k) = (pac_real)z.re; IM(a, k) = (pac_real)z.im; }

/* the vertex runs' sum: pac_real under PAC_MIXED (unless PAC_ACC64), as uirvm.c's */
#if defined(PAC_MIXED) && !defined(PAC_ACC64)
typedef rcplx ref_acc;
#define RACC_OF(z) (z)
#define RACC_ADD(a, b) radd(a, b)
#define RACC_STORE(z) (z)
#define RACC_ZERO RZERO
#else
typedef cplx ref_acc;
#define RACC_OF(z) dof(z)
#define RACC_ADD(a, b) add(a, b)
#define RACC_STORE(z) rof(z)
#define RACC_ZERO ZERO
#endif

static void ref_forms(arena *a, const double *momenta, size_t leg_step, size_t component_step)
{
    for (int f = 0; f < FORMS; f++)
        for (int j = 0; j < 4; j++) {
            double v = 0.0;
            for (uint32_t t = form_first[f]; t < form_first[f + 1]; t++) {
                uint32_t leg = term_leg[t];
                double x = G.crossing_leg ? crossing_sign[leg] * momenta[leg_step * crossing_leg[leg] + component_step * j]
                                          : momenta[leg_step * leg + component_step * j];
                v = v + term_coef[t] * x;
            }
            a->forms[(4 * (size_t)f + j) * a->ld + a->i] = v;
        }
}

static double ref_input(const arena *a, const row *w, uint32_t code, const uint32_t *scaleset)
{
    uint32_t kind = code & 7, im = (code >> 3) & 1, n = code >> 4;
    double q[4];
    switch (kind) {
    case UIR_IN_L: return (double)(im ? IM(a, edge_st[w->l] + (int)n) : RE(a, edge_st[w->l] + (int)n));
    case UIR_IN_R: return (double)(im ? IM(a, edge_st[w->r] + (int)n) : RE(a, edge_st[w->r] + (int)n));
    case UIR_OUT: return (double)(im ? IM(a, edge_st[w->d] + (int)n) : RE(a, edge_st[w->d] + (int)n));
    case UIR_MOMENTUM_U: ref_form(a, edge_fm[w->l], q); return q[n];
    case UIR_MOMENTUM_V: ref_form(a, edge_fm[w->r], q); return q[n];
    case UIR_IN_SCALE: return scales[2 * scaleset[n]];
    default: return factors[2 * w->x + im];
    }
}

/* one row; returns a kernel's status */
static int ref_row(arena *a, const row *w, ref_acc *acc)
{
    pac_real l[12], r[12], v[12], c[12], qr[4], ur[4];
    double q[4], dv[12];
    int d = edge_st[w->d];
    switch (w->op) {
    case UIR_V_WEYL_VECTOR_A: case UIR_V_WEYL_VECTOR_B: case UIR_V_TENSOR_VECTOR: case UIR_V_VECTOR_WEDGE:
    case UIR_V_THREE_VECTOR: case UIR_V_THREE_VECTOR_FULL: {
        const int *sh = vshape[w->op];
        ref_load(a, edge_st[w->l], sh[0], l);
        ref_load(a, edge_st[w->r], sh[1], r);
        switch (w->op) {
        case UIR_V_WEYL_VECTOR_A: vertex_weyl_vector_a(v, l, r); break;
        case UIR_V_WEYL_VECTOR_B: vertex_weyl_vector_b(v, l, r); break;
        case UIR_V_TENSOR_VECTOR: vertex_tensor_vector(v, l, r); break;
        case UIR_V_VECTOR_WEDGE: vertex_vector_wedge(v, l, r); break;
        case UIR_V_THREE_VECTOR_FULL:
            ref_form_r(a, edge_fm[w->l], ur); ref_form_r(a, edge_fm[w->r], qr); vertex_three_vector_full(v, l, r, ur, qr); break;
        default: ref_form_r(a, edge_fm[w->l], ur); ref_form_r(a, edge_fm[w->r], qr); vertex_three_vector(v, l, r, ur, qr);
        }
        rcplx s = rmul(rget(rscales_tab, (int)w->t), rget(rfactors_tab, (int)w->x));
#ifdef PAC_FUSED   /* the fused rows (pacops.h): the sum + v_j s as FCMLA's chain onto it */
        for (int j = 0; j < sh[2]; j++) {
            if (!w->first) acc[j] = dof(rcmla(rof(acc[j]), rget(v, j), s));
            else if (w->set) acc[j] = dof(rmul(rget(v, j), s));
            else acc[j] = dof(rcmla(rx(RE(a, d + j), IM(a, d + j)), rget(v, j), s));
        }
#else
        for (int j = 0; j < sh[2]; j++) {
            ref_acc t = RACC_OF(rmul(rget(v, j), s));
            if (!w->first) acc[j] = RACC_ADD(acc[j], t);
            else if (w->set) acc[j] = t;
            else acc[j] = RACC_ADD(RACC_OF(rx(RE(a, d + j), IM(a, d + j))), t);
        }
#endif
        if (w->last)
            for (int j = 0; j < sh[2]; j++) { rcplx z = RACC_STORE(acc[j]); RE(a, d + j) = z.re; IM(a, d + j) = z.im; }
        return 0;
    }
    case UIR_P_WEYL_A: case UIR_P_WEYL_B: case UIR_P_VECTOR: {
        int n = w->op == UIR_P_VECTOR ? 4 : 2;
        int type = w->op == UIR_P_WEYL_A ? PROPAGATOR_WEYL_A : w->op == UIR_P_WEYL_B ? PROPAGATOR_WEYL_B : PROPAGATOR_VECTOR;
        ref_load(a, d, n, c);
        ref_form(a, edge_fm[w->d], q);
        propagator(v, type, c, q, rfactors_tab + 2 * w->x);
        ref_store(a, d, n, v);
        return 0;
    }
    case UIR_CLOSURE: {
        int first = (int)list_first[w->t], n = (int)list_first[w->t + 1] - first;
        if (n == 0) return 0;
        pac_real cf[12];
        pac_amp amp[2] = {ARE(a, w->d), AIM(a, w->d)};
        for (int j = 0; j < n; j++) { cf[2 * j] = rfactors_tab[2 * list_factor[first + j]]; cf[2 * j + 1] = rfactors_tab[2 * list_factor[first + j] + 1]; }
        ref_load(a, edge_st[w->l], n, l);
        ref_load(a, edge_st[w->r], n, r);
        closure(amp, l, r, cf, n, rfactors_tab + 2 * w->x);
        ARE(a, w->d) = amp[0]; AIM(a, w->d) = amp[1];
        return 0;
    }
    case UIR_SCALE:
        ref_load(a, d, (int)w->n, c);
        scale(c, (int)w->n, rfactors_tab + 2 * w->x);
        ref_store(a, d, (int)w->n, c);
        return 0;
    case UIR_CLEAR:
        for (uint32_t j = 0; j < w->n; j++) { RE(a, d + (int)j) = 0.0; IM(a, d + (int)j) = 0.0; }
        return 0;
    case UIR_SOURCE: {
        static const int fam[5] = {-1, FAMILY_SCALAR, FAMILY_WEYL, FAMILY_DIRAC, FAMILY_VECTOR}, fam_n[5] = {0, 1, 2, 4, 4};
        uint32_t t = w->n;
        int f = (int)(t & 7);
        int orient = (t >> 3) & 1 ? ANTIPARTICLE : PARTICLE, h = (int)((t >> 4) & 7) - 2, ch = (int)((t >> 7) & 3) - 1;
        double mass = scales[2 * w->t];
        ref_form(a, edge_fm[w->d], q);
        if (w->e == 0x3ff) {
            source(dv, fam[f], orient, q, h, ch, mass, factors + 2 * w->x);
            for (int j = 0; j < fam_n[f]; j++) ref_put_d(a, d + j, get(dv, j));
        } else {
            wavefunction(dv, fam[f], orient, q, h, ch, mass);
            for (uint32_t k = emb_first[w->e]; k < emb_first[w->e + 1]; k++)
                ref_put_d(a, d + emb_comp[k], emb_wave[k] < 0 ? ZERO : mul(get(factors, (int)emb_factor[k]), get(dv, emb_wave[k])));
        }
        return 0;
    }
    case UIR_CLEAR_AMPLITUDE:
        ARE(a, w->d) = 0.0; AIM(a, w->d) = 0.0;
        return 0;
    case UIR_COPY: case UIR_SCATTER: {
        int n = edge_n[w->d];
        ref_load(a, edge_st[w->l], n, l);
        if (w->op == UIR_SCATTER) { ref_load(a, d, n, c); scatter(c, l, n, w->set ? MODE_SET : MODE_ADD, rfactors_tab + 2 * w->x); }
        else copy_row(c, l, n, rfactors_tab + 2 * w->x);
        ref_store(a, d, n, c);
        return 0;
    }
    case UIR_REDUCE: {
        pac_amp amp[2] = {ARE(a, w->t), AIM(a, w->t)};
        OUT(a, w->d) = reduce_term(OUT(a, w->d), amp, w->x == 0x3f ? NULL : factors + 2 * w->x, weights[w->n]);
        return 0;
    }
    case UIR_KERNEL: case UIR_KERNEL_DIRECT: {
        uint32_t s = instance[2 * w->t], set = instance[2 * w->t + 1];
        const tb_stub *b = &tb_stubs[s];
        const uint32_t *ss = set_scale + set_first[set];
        double mem[TB_MAX_IN + 2 * TB_MAX_OUT];
        for (int j = 0; j < b->inputs; j++) mem[j] = ref_input(a, w, b->codes[j], ss);
        if (b->status) return b->status;
        tb_kernel(b, mem);
        for (int n = 0; n < b->outputs; n++) {
            int j = d + (int)b->components[n];
            cplx pair = cx(mem[b->inputs + 2 * n], mem[b->inputs + 2 * n + 1]);
            cplx value = w->op == UIR_KERNEL_DIRECT ? pair : mul(pair, get(factors, (int)w->x));
            ref_put_d(a, j, combine(cx((double)RE(a, j), (double)IM(a, j)), value, w->set ? MODE_SET : MODE_ADD));
        }
        return 0;
    }
    }
    return -2;
}

static int ref_run(arena *a, const row *rows, int nrows, const double *momenta, size_t leg_step, size_t component_step)
{
    ref_acc acc[6] = {RACC_ZERO, RACC_ZERO, RACC_ZERO, RACC_ZERO, RACC_ZERO, RACC_ZERO};
    ref_forms(a, momenta, leg_step, component_step);
    for (int h = 0; h < OUTS; h++) OUT(a, h) = 0.0;
    for (int k = 0; k < nrows; k++) {
        int status = ref_row(a, &rows[k], acc);
        if (status) return status;
    }
    for (int h = 0; h < OUTS; h++) OUT(a, h) = group(OUT(a, h), G.group_numerator, G.group_denominator);
    return 0;
}

/* ---- the cases ----------------------------------------------------------------------------------- */

static int verbose, lanes;   /* lanes: --lanes, PAC_UIR_PACKED */
static uint64_t hash;

#ifdef PAC_UIR_PACKED
PAC_FN int uir_run_lanes(const uir_program *g, const uir_arena *a, const double *momenta, size_t chunk, double *out);
#if defined(UIR_ASM)
int uir_rows_packed(const uir_program *g, const uir_arena *a, double *out);
#endif
#endif

/* a block's rows (bench --lanes): the packed VM, or the C rows on each lane */
static void rows_block(const uir_arena *a, double *out)
{
#if defined(PAC_UIR_PACKED) && defined(UIR_ASM)
    uir_rows_packed(&G, a, out);
#else
    for (size_t k = 0; k < a->ld; k++) {
        uir_arena lane = *a;
        lane.i = k;
        uir_rows(&G, &lane, out + k);
    }
#endif
}

static void hash_bytes(const void *p, size_t n)
{
    const unsigned char *b = p;
    for (size_t k = 0; k < n; k++) { hash ^= b[k]; hash *= 1099511628211ull; }
}

/* values of each element type (double; pac_real, pac_amp), every NaN hashed as one: a NaN's sign and
 * payload depend on the compiler's operand order; and the first difference of two arrays (by bits, any
 * two NaNs equal, as above), or -1 */
#define HASH_DIFF(hname, dname, T)                                                                   \
    static void hname(const T *x, size_t n)                                                          \
    {                                                                                                \
        static const T canonical = NAN;                                                              \
        for (size_t k = 0; k < n; k++) hash_bytes(isnan(x[k]) ? &canonical : &x[k], sizeof(T));     \
    }                                                                                                \
    static long dname(const T *x, const T *y, size_t n)                                              \
    {                                                                                                \
        for (size_t k = 0; k < n; k++)                                                               \
            if (memcmp(&x[k], &y[k], sizeof(T)) != 0 && !(isnan(x[k]) && isnan(y[k]))) return (long)k; \
        return -1;                                                                                   \
    }
HASH_DIFF(hash_doubles, diff, double)
HASH_DIFF(hash_reals, diff_r, pac_real)
HASH_DIFF(hash_amps, diff_a, pac_amp)

/* FNV-1a of a test's name: its random stream depends on its name, not on its place in the list */
static uint64_t name_hash(const char *name)
{
    uint64_t h = 14695981039346656037ull;
    for (; *name; name++) { h ^= (unsigned char)*name; h *= 1099511628211ull; }
    return h;
}

typedef struct { long cases, failures, changed, nonfinite; } tally;

/* one program over a fresh random arena of ld points at point i: the VM against the reference.
 * layout: 0 uir_run (momenta strided as the arena), 1 uir_run_layout with MadSpace's layout */
static void run_case(const char *name, tally *t, const row *rows, int nrows, int layout)
{
    size_t ld = irand(3) == 0 ? 1 + (size_t)irand(5) : 1, i = (size_t)irand((int)ld);
    if (lanes) { ld = (size_t)lanes; i = 0; layout = 0; }
    static arena A, B, C;
    static size_t cap;
    static double *mom;
    if (ld > cap) {
        if (cap) { free(A.forms); free(A.amps); free(A.planes); free(A.out); free(B.forms); free(B.amps); free(B.planes);
                   free(B.out); free(C.forms); free(C.amps); free(C.planes); free(C.out); free(mom); }
        arena_alloc(&A, ld); arena_alloc(&B, ld); arena_alloc(&C, ld);
        mom = malloc(4 * LEGS * ld * sizeof(double));
        cap = ld;
    }
    A.ld = ld; A.i = i;
    arena_random(&A);
    arena_copy(&B, &A);
    arena_copy(&C, &A);
    encode(rows, nrows);

    size_t leg_step = 4 * ld, component_step = ld;
    if (layout) { leg_step = ld; component_step = LEGS * ld; }   /* [stride (n k + particle) + event] */
    random_momenta(mom, ld, leg_step, component_step);

    uir_arena a = {A.forms, A.amps, A.planes, ld, i};
    int status, rstatus = 0;
    if (lanes) {
#ifdef PAC_UIR_PACKED
        status = uir_run_lanes(&G, &a, mom, ld, A.out);
#else
        status = -1;
#endif
        for (size_t k = 0; k < ld; k++) {   /* each lane up to its failing kernel; the first status */
            B.i = k;
            int s = ref_run(&B, rows, nrows, mom + k, leg_step, component_step);
            if (rstatus == 0) rstatus = s;
        }
        B.i = 0;
    } else {
        status = layout ? uir_run_layout(&G, &a, mom + i, leg_step, component_step, A.out + i)
                        : uir_run(&G, &a, mom + i, A.out + i);
        rstatus = ref_run(&B, rows, nrows, mom + i, leg_step, component_step);
    }

    t->cases++;
    const char *what = NULL;
    long k = -1;
    double xv = 0, yv = 0;
    if (status != rstatus) what = "status";
    else if ((k = diff_r(A.planes, B.planes, n_planes(ld))) >= 0) { what = "planes"; xv = A.planes[k]; yv = B.planes[k]; }
    else if ((k = diff_a(A.amps, B.amps, n_amps(ld))) >= 0) { what = "amplitudes"; xv = A.amps[k]; yv = B.amps[k]; }
    else if ((k = diff(A.forms, B.forms, n_forms(ld))) >= 0) { what = "forms"; xv = A.forms[k]; yv = B.forms[k]; }
    else if ((k = diff(A.out, B.out, n_out(ld))) >= 0) { what = "outputs"; xv = A.out[k]; yv = B.out[k]; }
    if (what) {
        if (t->failures++ < 3 || verbose) {
            fprintf(stderr, "FAIL %s case %ld: %s differ", name, t->cases, what);
            if (k >= 0) {
                size_t comp = (size_t)k / ld, pt = (size_t)k % ld;
                fprintf(stderr, " at element %ld (row %zu of the array, point %zu of %zu, run at point %zu): vm %a, ref %a\n",
                        k, comp, pt, ld, i, xv, yv);
            } else {
                fprintf(stderr, ": vm %d, ref %d\n", status, rstatus);
            }
            for (int r = 0; r < nrows; r++) print_row(&rows[r]);
        }
    }
    /* the rows did something: a current or an amplitude changed, or an output is not zero (uir_run
       zeroes them; the forms are recomputed by every case) */
    int nonzero_out = 0;
    for (int h = 0; h < OUTS; h++) for (size_t k = 0; k < (lanes ? ld : 1); k++) nonzero_out |= A.out[(size_t)h * ld + (lanes ? k : i)] != 0.0;
    if (diff_r(A.planes, C.planes, n_planes(ld)) >= 0 || diff_a(A.amps, C.amps, n_amps(ld)) >= 0 || nonzero_out)
        t->changed++;
    for (size_t e = 0; e < n_planes(ld); e++) if (!isfinite(A.planes[e])) { t->nonfinite++; break; }
    hash_bytes(&status, sizeof status);
    hash_reals(A.planes, n_planes(ld));
    hash_amps(A.amps, n_amps(ld));
    hash_doubles(A.forms, n_forms(ld));
    hash_doubles(A.out, n_out(ld));
}

/* ---- the tests ----------------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    int (*gen)(row *rows, int variant);   /* the rows of one case; -layout - 1 for uir_run_layout (forms) */
    int variant;
} test;

static int t_forms(row *rows, int v) { (void)rows; (void)v; return 0; }
static int t_vertex(row *rows, int op) { return gen_vertex_run(rows, op, 1); }
static int t_vertex_run(row *rows, int v) { (void)v; return gen_vertex_run(rows, random_vop(), 2 + irand(3)); }
static int t_propagator(row *rows, int op) { rows[0] = gen_propagator((uint32_t)op); return 1; }
static int t_closure(row *rows, int v) { (void)v; rows[0] = gen_closure(); return 1; }
static int t_scale_clear(row *rows, int op) { rows[0] = gen_scale_clear((uint32_t)op); return 1; }
static int t_source(row *rows, int embedded) { rows[0] = gen_source(embedded); return 1; }
static int t_clear_amplitude(row *rows, int v) { (void)v; rows[0] = gen_clear_amplitude(); return 1; }
static int t_copy(row *rows, int op) { rows[0] = gen_copy((uint32_t)op); return 1; }
static int t_reduce(row *rows, int v) { (void)v; int n = 1 + irand(4); for (int k = 0; k < n; k++) rows[k] = gen_reduce(); return n; }
static int t_kernel(row *rows, int op) { rows[0] = gen_kernel((uint32_t)op); return 1; }
/* a failing kernel among other rows: uir_run returns its status, the rows after it do not run */
static int t_kernel_status(row *rows, int v)
{
    (void)v;
    int n = gen_mix(rows, 1 + irand(6));
    row k = gen_kernel(irand(2) ? UIR_KERNEL : UIR_KERNEL_DIRECT);
    tb_stubs[instance[2 * k.t]].status = 1 + irand(9);
    rows[n++] = k;
    n += gen_mix(rows + n, 1 + irand(6));
    return n;
}
static int t_mix(row *rows, int v) { return gen_mix(rows, 2 + irand(v)); }

static const test tests[] = {
    {"forms", t_forms, 0},
    {"forms_layout", t_forms, -1},
    {"vertex_weyl_vector_a", t_vertex, UIR_V_WEYL_VECTOR_A},
    {"vertex_weyl_vector_b", t_vertex, UIR_V_WEYL_VECTOR_B},
    {"vertex_tensor_vector", t_vertex, UIR_V_TENSOR_VECTOR},
    {"vertex_vector_wedge", t_vertex, UIR_V_VECTOR_WEDGE},
    {"vertex_three_vector", t_vertex, UIR_V_THREE_VECTOR},
    {"vertex_three_vector_full", t_vertex, UIR_V_THREE_VECTOR_FULL},
    {"vertex_run", t_vertex_run, 0},
    {"propagator_weyl_a", t_propagator, UIR_P_WEYL_A},
    {"propagator_weyl_b", t_propagator, UIR_P_WEYL_B},
    {"propagator_vector", t_propagator, UIR_P_VECTOR},
    {"closure", t_closure, 0},
    {"scale", t_scale_clear, UIR_SCALE},
    {"clear", t_scale_clear, UIR_CLEAR},
    {"source", t_source, 0},
    {"source_embedded", t_source, 1},
    {"clear_amplitude", t_clear_amplitude, 0},
    {"copy", t_copy, UIR_COPY},
    {"scatter", t_copy, UIR_SCATTER},
    {"reduce", t_reduce, 0},
    {"kernel", t_kernel, UIR_KERNEL},
    {"kernel_direct", t_kernel, UIR_KERNEL_DIRECT},
    {"kernel_status", t_kernel_status, 0},
    {"mix_short", t_mix, 8},
    {"mix_long", t_mix, 60},
};

/* ---- the benchmark ------------------------------------------------------------------------------- */

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct { const char *name; int kind; } bench_kind;

static int bench_rows(row *rows, int kind, int target)
{
    int n = 0;
    while (n < target) {
        if (kind < 5) n += gen_vertex_run(rows + n, kind, 1);
        else switch (kind) {
        case 5: n += gen_vertex_run(rows + n, random_vop(), 3); break;
        case 6: case 7: case 8: rows[n++] = gen_propagator((uint32_t)(UIR_P_WEYL_A + kind - 6)); break;
        case 9: rows[n++] = gen_closure(); break;
        case 10: rows[n++] = gen_scale_clear(UIR_SCALE); break;
        case 11: rows[n++] = gen_source(0); break;
        case 12: rows[n++] = gen_copy(UIR_COPY); break;
        case 13: rows[n++] = gen_copy(UIR_SCATTER); break;
        case 14: rows[n++] = gen_reduce(); break;
        case 15: rows[n++] = gen_kernel(UIR_KERNEL); break;
        case 17: n += gen_vertex_run(rows + n, UIR_V_THREE_VECTOR_FULL, 1); break;
        default: n += gen_mix(rows + n, 1); break;
        }
    }
    return n;
}

static void bench(int target)
{
    static const bench_kind kinds[] = {
        {"vertex_weyl_vector_a", 0}, {"vertex_weyl_vector_b", 1}, {"vertex_tensor_vector", 2},
        {"vertex_vector_wedge", 3}, {"vertex_three_vector", 4}, {"vertex_three_vector_full", 17},
        {"vertex runs of 3", 5}, {"propagator_weyl_a", 6}, {"propagator_weyl_b", 7}, {"propagator_vector", 8},
        {"closure", 9}, {"scale", 10}, {"source", 11}, {"copy", 12}, {"scatter", 13}, {"reduce", 14},
        {"kernel", 15}, {"mix", 16},
    };
    static row rows[MAXROWS];
    arena A, S;
    size_t const ld = lanes ? (size_t)lanes : 1;   /* --lanes: a block, ns per row and point */
    arena_alloc(&A, ld); arena_alloc(&S, ld);
    A.i = S.i = 0;
    double mom[4 * LEGS * 8];
    printf("%-24s %8s %10s %10s\n", "rows", "count", lanes ? "ns/row/pt" : "ns/row", "Mrows/s");
    for (size_t b = 0; b < sizeof kinds / sizeof kinds[0]; b++) {
        make_tables();
        G.crossing_leg = NULL;
        int n = bench_rows(rows, kinds[b].kind, target);
        encode(rows, n);
        arena_random(&S);
        random_momenta(mom, ld, 4 * ld, ld);
        uir_arena a = {S.forms, S.amps, S.planes, ld, 0};
        for (size_t k = 0; k < ld; k++) {                    /* the forms once */
            a.i = k;
            uir_forms_layout(&G, &a, mom + k, 4 * ld, ld);
        }
        a.i = 0;
        a.forms = A.forms; a.amplitudes = A.amps; a.planes = A.planes;
        long reps = 0;
        double t0 = now(), t = 0, sink = 0;
        do {
            for (int k = 0; k < 16; k++) {
                arena_copy(&A, &S);                          /* the same values each time */
                if (lanes) rows_block(&a, A.out);
                else uir_rows(&G, &a, A.out);
                sink += A.out[0];
            }
            reps += 16;
            t = now() - t0;
        } while (t < 0.3);
        /* the copies' share, to subtract */
        double c0 = now();
        for (long k = 0; k < reps; k++) arena_copy(&A, &S);
        double tc = now() - c0;
        double per = (t - tc) / ((double)reps * n * (double)ld) * 1e9;
        printf("%-24s %8d %10.2f %10.1f%s\n", kinds[b].name, n, per, 1e3 / per, sink == 12345.678 ? " " : "");
    }
    arena_free(&A); arena_free(&S);
}

/* ---- main ---------------------------------------------------------------------------------------- */

static int compare_hash(FILE *f, const char *name, uint64_t h)
{
    char line[256];
    rewind(f);
    while (fgets(line, sizeof line, f)) {
        char n[128];
        unsigned long long v;
        if (sscanf(line, "%127s %llx", n, &v) == 2 && strcmp(n, name) == 0) return v == h ? 0 : 1;
    }
    return 2;
}

int main(int argc, char **argv)
{
    long cases = 2000;
    uint64_t seed = 1;
    const char *only = NULL, *save = NULL, *against = NULL;
    int bench_target = 0;
    for (int k = 1; k < argc; k++) {
        if (!strcmp(argv[k], "--cases") && k + 1 < argc) cases = atol(argv[++k]);
        else if (!strcmp(argv[k], "--seed") && k + 1 < argc) seed = strtoull(argv[++k], NULL, 0);
        else if (!strcmp(argv[k], "--only") && k + 1 < argc) only = argv[++k];
        else if (!strcmp(argv[k], "--save") && k + 1 < argc) save = argv[++k];
        else if (!strcmp(argv[k], "--compare") && k + 1 < argc) against = argv[++k];
        else if (!strcmp(argv[k], "--bench")) bench_target = k + 1 < argc && argv[k + 1][0] != '-' ? atoi(argv[++k]) : 4096;
        else if (!strcmp(argv[k], "-v")) verbose = 1;
        else if (!strcmp(argv[k], "--lanes")) {
#ifdef PAC_UIR_PACKED
            lanes = PAC_UIR_PACKED;
#else
            fprintf(stderr, "--lanes needs a build with PAC_UIR_PACKED (make PACKED=4|8 or ASM=avx2|avx512)\n");
            return 2;
#endif
        }
        else { fprintf(stderr, "usage: %s [--cases N] [--seed S] [--only NAME] [--save F | --compare F] [-v] | --bench [ROWS]\n", argv[0]); return 2; }
    }
    init_program();
    if (bench_target) {
        rng = seed * 0x9e3779b97f4a7c15ull | 1;
        if (bench_target > MAXROWS - 8) bench_target = MAXROWS - 8;
        bench(bench_target);
        return 0;
    }
    FILE *sf = save ? fopen(save, "w") : NULL, *cf = against ? fopen(against, "r") : NULL;
    if ((save && !sf) || (against && !cf)) { fprintf(stderr, "cannot open %s\n", save ? save : against); return 2; }
    static row rows[MAXROWS];
    int failed = 0, hash_failed = 0;
    printf("%-24s %7s %7s %8s %9s  %s\n", "test", "cases", "fail", "changed", "nonfinite", "hash");
    for (size_t k = 0; k < sizeof tests / sizeof tests[0]; k++) {
        const test *T = &tests[k];
        if (only && !strstr(T->name, only)) continue;
        /* each test its own stream, from its name: --only gives the same cases, and adding a test changes no other */
        rng = (seed + 0x9e3779b97f4a7c15ull * name_hash(T->name)) | 1;
        hash = 14695981039346656037ull;
        tally t = {0};
        for (long c = 0; c < cases; c++) {
            make_tables();
            int n = T->gen(rows, T->variant);
            run_case(T->name, &t, rows, n, T->gen == t_forms ? T->variant == -1 : irand(8) == 0);
        }
        const char *mark = "";
        if (cf) {
            int r = compare_hash(cf, T->name, hash);
            mark = r == 0 ? "  same" : r == 1 ? "  CHANGED" : "  (not in file)";
            if (r == 1) hash_failed = 1;
        }
        printf("%-24s %7ld %7ld %8ld %9ld  %016llx%s\n", T->name, t.cases, t.failures, t.changed, t.nonfinite,
               (unsigned long long)hash, mark);
        if (sf) fprintf(sf, "%s %016llx\n", T->name, (unsigned long long)hash);
        if (t.failures) failed = 1;
    }
    if (sf) fclose(sf);
    if (cf) fclose(cf);
    printf(failed ? "FAILED\n" : hash_failed ? "ok against the reference; hashes CHANGED\n" : "ok\n");
    return failed || hash_failed;
}
