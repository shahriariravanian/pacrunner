/* The testbench's kernel stubs, shared by vm_unit.c (the VM's uir_stub) and uirvm_test.c (the
 * reference). A stub here is data (its input codes, output components and status) instead of the
 * generated constant code of compile_vm.py; tb_kernel is its "kernel": a fixed function of the
 * inputs, so the reference computes the same pairs. */

#ifndef TB_H
#define TB_H

#include <stdint.h>

#define TB_MAX_STUBS 8
#define TB_MAX_IN 16
#define TB_MAX_OUT 6

typedef struct {
    int inputs, outputs, status;      /* status: what the stub returns (0: ok; else before any output) */
    uint32_t codes[TB_MAX_IN];        /* uirvm.h's input codes: kind | im << 3 | n << 4 */
    uint32_t components[TB_MAX_OUT];  /* the output pairs' components of the row's current (distinct) */
} tb_stub;

extern tb_stub tb_stubs[TB_MAX_STUBS];

/* the pairs from the inputs: mem[inputs + 2n], mem[inputs + 2n + 1] */
static inline void tb_kernel(const tb_stub *s, double *mem)
{
    int m = s->inputs;
    for (int n = 0; n < s->outputs; n++) {
        double a = m ? mem[n % m] : 1.0, b = m ? mem[(n + 1) % m] : 2.0, c = m ? mem[(2 * n + 1) % m] : 3.0;
        mem[m + 2 * n] = a * (n + 1.5) + b;
        mem[m + 2 * n + 1] = c - 0.25 * n * a;
    }
}

#endif
