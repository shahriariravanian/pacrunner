/* The VM under test: uirvm.c in one translation unit with its uir_stub, as a program's runner.c has
 * it (uir_input and uir_output are uirvm.c's statics). The stubs are tb.h's data-driven ones. Build
 * with UIRVM_DIR pointing at the uirvm.c to test (the Makefile's). */

#include "uirvm.c"
#include "tb.h"

tb_stub tb_stubs[TB_MAX_STUBS];

PAC_FN int uir_stub(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, const uint32_t *scaleset)
{
    if (stub >= TB_MAX_STUBS) return -1;
    const tb_stub *s = &tb_stubs[stub];
    double mem[TB_MAX_IN + 2 * TB_MAX_OUT];
    for (int j = 0; j < s->inputs; j++) mem[j] = uir_input(g, a, w, s->codes[j], scaleset);
    if (s->status != 0) return s->status;
    tb_kernel(s, mem);
    for (int n = 0; n < s->outputs; n++)
        uir_output(g, a, w, s->components[n], cx(mem[s->inputs + 2 * n], mem[s->inputs + 2 * n + 1]));
    return 0;
}

#ifdef PAC_MIXED_CPU
/* the mixed CPU VM's f64 stubs (a program's: its kernel_c copies): here the same data-driven stub */
int uir_stub64(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, const uint32_t *scaleset)
{
    return uir_stub(stub, g, a, w, scaleset);
}
#endif

#if defined(PAC_UIR_PACKED) && defined(UIR_ASM)
/* the packed VM's stubs: here the data-driven stub lane by lane (a program's are symjit's SIMD kernels) */
int uir_stub_lanes(uint32_t stub, const uir_program *g, const uir_arena *a, const uint32_t *w, const uint32_t *scaleset)
{
    for (size_t k = 0; k < a->ld; k++) {
        uir_arena const lane = {a->forms, a->amplitudes, a->planes, a->ld, k};
        int status = uir_stub(stub, g, &lane, w, scaleset);
        if (status != 0) return status;
    }
    return 0;
}
#endif
