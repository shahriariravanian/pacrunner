/* One program of PacRunner's single provider library (umami_single.h): umami_pac.c, with the program's
 * runner.c on the CPU (on a SIMD device or cpu-jit its kernel objects are linked beside it), as one
 * translation unit whose global names are the program's own. single_names.h, written per program by
 * umami_libraries, renames them (pac_p<k>_<name>): runner.c's functions and tables, umami_pac.c's UMAMI
 * functions and the kernels' symbols (the objects define the renamed symbols), and names the program's
 * table, PAC_PROGRAM_TABLE. Compiled with -fvisibility=hidden: the dispatcher reaches the program
 * through its table only; nothing of it is exported from the library. The code is the per-program
 * library's (same sources, same flags): the same bits. */
#if defined(PAC_SIMD) && defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE   /* umami_pac.c's pthread_getattr_np */
#endif
/* the system headers before the renames, so that the renames reach only the program's code */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef PAC_SIMD
#include <pthread.h>
#endif
#include "umami_single.h"   /* umami.h: the UMAMI declarations, under their own names */
#include "single_names.h"   /* from here on: the program's names */

#define PAC_EXPORT
#ifndef PAC_SIMD
#include "runner.c"
#endif
#include "umami_pac.c"

PacProgram const PAC_PROGRAM_TABLE = {
    RUNNER_PROCESS, RUNNER_COLOUR, umami_get_meta, umami_initialize, check_parameter, lookup_parameter,
    umami_matrix_element, umami_free,
};
