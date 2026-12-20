/* fcmla_probe.c: EXPERIMENTAL (branch a64, plans/uirvm-asm/AARCH64.md). On aarch64: pacops.h's PAC_FCMLA
 * product (the C model) against the machine, bit for bit:
 *   fcmla     movi d, #0; fcmla d, n, m, #0; fcmla d, n, m, #90           (CPUs with FCMA: the M4)
 *   fallback  movi d, #0; fmla d, m, n[0]; fneg t, m; ext t, t, m, #8; fmla d, t, n[1]   (every CPU: the Pi)
 * over random operands of every magnitude and the special values (±0, ±inf, NaN, subnormals, products that
 * underflow). NaNs compare equal whatever their sign and payload (as the testbench's).
 *
 *   make fcmla_probe && ./fcmla_probe [cases]      (exit status 1 on a difference) */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#ifndef HWCAP_FCMA
#define HWCAP_FCMA (1 << 14)
#endif
#endif

#define PAC_FCMLA 1
#include "pacops.h"

static int have_fcma(void)
{
#ifdef __APPLE__
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_FCMA", &v, &n, NULL, 0) == 0 && v;
#else
    return (getauxval(AT_HWCAP) & HWCAP_FCMA) != 0;
#endif
}

__attribute__((noinline)) static float64x2_t by_fcmla(float64x2_t n, float64x2_t m)
{
    float64x2_t d;
    __asm__("movi %0.2d, #0\n\t"
            "fcmla %0.2d, %1.2d, %2.2d, #0\n\t"
            "fcmla %0.2d, %1.2d, %2.2d, #90"
            : "=&w"(d) : "w"(n), "w"(m));
    return d;
}

__attribute__((noinline)) static float64x2_t by_fallback(float64x2_t n, float64x2_t m)
{
    float64x2_t d, t;
    __asm__("movi %0.2d, #0\n\t"
            "fmla %0.2d, %3.2d, %2.d[0]\n\t"
            "fneg %1.2d, %3.2d\n\t"
            "ext %1.16b, %1.16b, %3.16b, #8\n\t"
            "fmla %0.2d, %1.2d, %2.d[1]"
            : "=&w"(d), "=&w"(t) : "w"(n), "w"(m));
    return d;
}

static uint64_t bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static int same(double x, double y) { return (isnan(x) && isnan(y)) || bits(x) == bits(y); }

static uint64_t state = 0x9e3779b97f4a7c15u;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }

static double value(void)
{
    static const double special[] = {0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN, 5e-324, -5e-324, 2.2250738585072014e-308,
                                     1e-200, -1e-200, 1e200, -1e200, 0.5, 3.0};
    uint64_t r = next();
    if (r % 4 == 0) return special[(r >> 8) % (sizeof special / sizeof special[0])];
    double m = (double)(next() >> 11) / 9007199254740992.0 * 2.0 - 1.0;   /* [-1, 1) */
    int e = (int)((r >> 8) % 1200) - 600;                                 /* 2^-600 .. 2^600 */
    return ldexp(m, (r >> 20) % 3 == 0 ? e : e / 20);
}

int main(int argc, char **argv)
{
    long cases = argc > 1 ? atol(argv[1]) : 10000000;
    int fcma = have_fcma();
    long bad_fcmla = 0, bad_fallback = 0, shown = 0;
    for (long k = 0; k < cases; k++) {
        cplx a = cx(value(), value()), b = cx(value(), value());
        cplx c = mul(a, b);
        float64x2_t n = {a.re, a.im}, m = {b.re, b.im};
        float64x2_t f = by_fallback(n, m);
        int bad = !same(c.re, f[0]) || !same(c.im, f[1]);
        bad_fallback += bad;
        if (fcma) {
            float64x2_t g = by_fcmla(n, m);
            int badg = !same(c.re, g[0]) || !same(c.im, g[1]);
            bad_fcmla += badg;
            bad |= badg;
        }
        if (bad && shown++ < 10)
            printf("(%a, %a) x (%a, %a): C (%a, %a)\n", a.re, a.im, b.re, b.im, c.re, c.im);
    }
    printf("%ld cases: fallback %ld differ; fcmla %s\n", cases, bad_fallback,
           fcma ? (bad_fcmla ? "differs" : "0 differ") : "not run (no FCMA)");
    if (fcma) printf("fcmla differences: %ld\n", bad_fcmla);
    return bad_fallback || bad_fcmla;
}
