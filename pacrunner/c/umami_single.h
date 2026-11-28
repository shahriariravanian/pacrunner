/* PacRunner's single provider library (umami_libraries(..., single = True)): every program of a UMAMI
 * provider in one shared library, libumami.so. Each program is umami_pac.c (and its runner.c, or its
 * kernel objects) compiled as one translation unit with its own names (umami_program_single.c); its
 * functions are reached through its PacProgram. The dispatcher (umami_single.c) is the library's UMAMI
 * interface: like pyAmpliCol's stock library, it takes every channel and flavour of the provider and
 * calls each event's program. */
#ifndef UMAMI_SINGLE_H
#define UMAMI_SINGLE_H

#include "umami.h"

typedef struct {
    char const *process, *colour;
    UmamiStatus (*get_meta)(UmamiMetaKey key, void *result);
    UmamiStatus (*initialize)(UmamiHandle *handle, char const *param_card_path);
    /* umami_set_parameter's check and umami_get_parameter, without an instance */
    UmamiStatus (*check_parameter)(char const *name, double real, double imaginary);
    UmamiStatus (*get_parameter)(char const *name, double *real, double *imaginary);
    UmamiStatus (*matrix_element)(UmamiHandle handle, size_t count, size_t stride, size_t offset,
                                  size_t input_count, UmamiInputKey const *input_keys, void const *const *inputs,
                                  size_t output_count, UmamiOutputKey const *output_keys, void *const *outputs);
    UmamiStatus (*free)(UmamiHandle handle);
} PacProgram;

#endif
