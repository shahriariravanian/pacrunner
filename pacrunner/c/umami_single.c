/* The UMAMI interface of PacRunner's single provider library (umami_single.h): one library for every
 * channel and flavour of a pyAmpliCol UMAMI provider, as the stock library (API/umami/umami.c), so that it
 * can stand in its place. single_table.h (written by umami_libraries) lists the programs
 * (pac_programs: their PacProgram) and, per channel, each flavour's program (pac_channels).
 *
 * Per call, each event's program comes from its channel (UMAMI_IN_CHANNEL_INDEX, unsigned int; 0
 * without it) and flavour (UMAMI_IN_FLAVOR_INDEX; 0 without it): a channel or flavour the provider does
 * not have is UMAMI_ERROR, as the stock library. A program is called with the event's own inputs and no
 * flavour or channel (each program is one flavour: flavour 0). When every event of the call is one
 * program's, the call goes to it as it is (the same arrays, stride and offset); otherwise each program's
 * events are gathered into the instance's buffers (momenta, alpha_s, random number, helicity index),
 * the program called on them, and its outputs scattered back to the events' places. An event's outputs
 * depend on the event alone (its own random number draws its helicity), so they are those of the
 * program's own library, bit for bit, however the events are grouped.
 *
 * The parameters are the programs' (the export's): umami_set_parameter accepts a parameter every program
 * that knows it accepts (UMAMI_ERROR_UNKNOWN_PARAMETER when none knows it); the metadata (device,
 * particles, helicities, colours, masses) are the provider's, the first program's. A program's instance
 * is made when an event first needs it (the first program's at umami_initialize: a device this CPU cannot
 * run is refused there). */
#include "umami_single.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "single_table.h"

#define PAC_EXPORT __attribute__((visibility("default")))

typedef struct {
    UmamiHandle handles[PAC_PROGRAM_COUNT];   /* each program's instance, made on first use */
    char *path;                               /* umami_initialize's argument, passed on */
    size_t capacity;                          /* the events the buffers hold */
    int *program;                             /* each event's program */
    size_t *order;                            /* the call's events, by program */
    size_t start[PAC_PROGRAM_COUNT + 1];      /* program k's events: order[start[k] .. start[k + 1]) */
    double *momenta, *alpha_s, *random, *me;  /* a program's events, gathered */
    int *helicity, *label, *colour;
} Instance;

static bool const supported_inputs[UMAMI_INPUT_KEY_COUNT] = {
    [UMAMI_IN_MOMENTA] = true,
    [UMAMI_IN_ALPHA_S] = true,
    [UMAMI_IN_FLAVOR_INDEX] = true,
    [UMAMI_IN_RANDOM_HELICITY] = true,
    [UMAMI_IN_HELICITY_INDEX] = true,
    [UMAMI_IN_CHANNEL_INDEX] = true,
};
static bool const required_inputs[UMAMI_INPUT_KEY_COUNT] = {
    [UMAMI_IN_MOMENTA] = true,
};
static bool const supported_outputs[UMAMI_OUTPUT_KEY_COUNT] = {
    [UMAMI_OUT_MATRIX_ELEMENT] = true,
    [UMAMI_OUT_COLOR_INDEX] = true,
    [UMAMI_OUT_HELICITY_INDEX] = true,
};

PAC_EXPORT UmamiStatus umami_get_meta(UmamiMetaKey key, void *result) {
    return pac_programs[0]->get_meta(key, result);
}

PAC_EXPORT UmamiStatus umami_supported_inputs(bool const **supported, int *count) {
    if (supported == NULL || count == NULL) return UMAMI_ERROR;
    *supported = supported_inputs; *count = UMAMI_INPUT_KEY_COUNT;
    return UMAMI_SUCCESS;
}

PAC_EXPORT UmamiStatus umami_required_inputs(bool const **required, int *count) {
    if (required == NULL || count == NULL) return UMAMI_ERROR;
    *required = required_inputs; *count = UMAMI_INPUT_KEY_COUNT;
    return UMAMI_SUCCESS;
}

PAC_EXPORT UmamiStatus umami_supported_outputs(bool const **supported, int *count) {
    if (supported == NULL || count == NULL) return UMAMI_ERROR;
    *supported = supported_outputs; *count = UMAMI_OUTPUT_KEY_COUNT;
    return UMAMI_SUCCESS;
}

static void release(Instance *instance) {
    for (size_t k = 0; k < PAC_PROGRAM_COUNT; ++k)
        if (instance->handles[k] != NULL) pac_programs[k]->free(instance->handles[k]);
    free(instance->path);
    free(instance->program);
    free(instance->order);
    free(instance->momenta);
    free(instance->alpha_s);
    free(instance->random);
    free(instance->me);
    free(instance->helicity);
    free(instance->label);
    free(instance->colour);
    free(instance);
}

/* program k's instance, made on first use */
static UmamiStatus program_handle(Instance *instance, size_t k, UmamiHandle *handle) {
    if (instance->handles[k] == NULL) {
        UmamiStatus status = pac_programs[k]->initialize(&instance->handles[k], instance->path);
        if (status != UMAMI_SUCCESS) { instance->handles[k] = NULL; return status; }
    }
    *handle = instance->handles[k];
    return UMAMI_SUCCESS;
}

PAC_EXPORT UmamiStatus umami_initialize(UmamiHandle *handle, char const *param_card_path) {
    if (handle == NULL) return UMAMI_ERROR;
    *handle = NULL;
    Instance *instance = calloc(1, sizeof(*instance));
    if (instance == NULL) return UMAMI_ERROR;
    if (param_card_path != NULL) {
        size_t length = strlen(param_card_path) + 1;
        instance->path = malloc(length);
        if (instance->path == NULL) { release(instance); return UMAMI_ERROR; }
        memcpy(instance->path, param_card_path, length);
    }
    UmamiHandle first;
    UmamiStatus status = program_handle(instance, 0, &first);   /* a device this CPU cannot run: here */
    if (status != UMAMI_SUCCESS) { release(instance); return status; }
    *handle = instance;
    return UMAMI_SUCCESS;
}

PAC_EXPORT UmamiStatus umami_set_parameter(UmamiHandle handle, char const *name, double real, double imaginary) {
    if (handle == NULL || name == NULL) return UMAMI_ERROR;
    bool known = false;
    for (size_t k = 0; k < PAC_PROGRAM_COUNT; ++k) {
        UmamiStatus status = pac_programs[k]->check_parameter(name, real, imaginary);
        if (status == UMAMI_SUCCESS) known = true;
        else if (status != UMAMI_ERROR_UNKNOWN_PARAMETER) return status;   /* refused (the program says why) */
    }
    return known ? UMAMI_SUCCESS : UMAMI_ERROR_UNKNOWN_PARAMETER;
}

PAC_EXPORT UmamiStatus umami_get_parameter(UmamiHandle handle, char const *name, double *real, double *imaginary) {
    if (handle == NULL || name == NULL || real == NULL) return UMAMI_ERROR;
    for (size_t k = 0; k < PAC_PROGRAM_COUNT; ++k) {
        UmamiStatus status = pac_programs[k]->get_parameter(name, real, imaginary);
        if (status != UMAMI_ERROR_UNKNOWN_PARAMETER) return status;
    }
    return UMAMI_ERROR_UNKNOWN_PARAMETER;
}

/* the buffers for `count` events */
static bool reserve(Instance *instance, size_t count) {
    if (count <= instance->capacity) return true;
    size_t n = count > 2 * instance->capacity ? count : 2 * instance->capacity;
    size_t rows = 4 * (size_t)PAC_PARTICLES;
    void *p;
#define GROW(field, size) \
    if ((p = realloc(instance->field, (size) * sizeof(*instance->field))) == NULL) return false; \
    instance->field = p;
    GROW(program, n)
    GROW(order, n)
    GROW(momenta, rows * n)
    GROW(alpha_s, n)
    GROW(random, n)
    GROW(me, n)
    GROW(helicity, n)
    GROW(label, n)
    GROW(colour, n)
#undef GROW
    instance->capacity = n;
    return true;
}

PAC_EXPORT UmamiStatus umami_matrix_element(UmamiHandle handle, size_t count, size_t stride, size_t offset,
    size_t input_count, UmamiInputKey const *input_keys, void const *const *inputs,
    size_t output_count, UmamiOutputKey const *output_keys, void *const *outputs) {
    if (handle == NULL || offset > stride || count > stride - offset ||
        (input_count && (input_keys == NULL || inputs == NULL)) ||
        (output_count && (output_keys == NULL || outputs == NULL))) return UMAMI_ERROR;
    void const *in[UMAMI_INPUT_KEY_COUNT] = {0};
    void *out[UMAMI_OUTPUT_KEY_COUNT] = {0};
    for (size_t i = 0; i < input_count; ++i) {
        int key = input_keys[i];
        if (key < 0 || key >= UMAMI_INPUT_KEY_COUNT || !supported_inputs[key])
            return UMAMI_ERROR_UNSUPPORTED_INPUT;
        if (inputs[i] == NULL || in[key] != NULL) return UMAMI_ERROR;
        in[key] = inputs[i];
    }
    for (size_t i = 0; i < output_count; ++i) {
        int key = output_keys[i];
        if (key < 0 || key >= UMAMI_OUTPUT_KEY_COUNT || !supported_outputs[key])
            return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
        if (outputs[i] == NULL || out[key] != NULL) return UMAMI_ERROR;
        out[key] = outputs[i];
    }
    if (count == 0) return UMAMI_SUCCESS;
    if (in[UMAMI_IN_MOMENTA] == NULL) return UMAMI_ERROR_MISSING_INPUT;
    Instance *instance = handle;
    if (!reserve(instance, count)) return UMAMI_ERROR;

    /* each event's program; the count of each */
    unsigned int const *channels = in[UMAMI_IN_CHANNEL_INDEX];
    int const *flavours = in[UMAMI_IN_FLAVOR_INDEX];
    size_t *start = instance->start;
    memset(start, 0, sizeof(instance->start));
    for (size_t e = 0; e < count; ++e) {
        size_t channel = channels ? channels[offset + e] : 0;
        int flavour = flavours ? flavours[offset + e] : 0;
        if (channel >= PAC_CHANNEL_COUNT || flavour < 0 || (size_t)flavour >= pac_channels[channel].flavours)
            return UMAMI_ERROR;
        int k = pac_channels[channel].programs[flavour];
        instance->program[e] = k;
        ++start[k + 1];
    }

    /* the inputs a program gets: the caller's but the flavour and the channel */
    UmamiInputKey keys[UMAMI_INPUT_KEY_COUNT];
    void const *values[UMAMI_INPUT_KEY_COUNT];
    size_t n_in = 0;
    for (int key = 0; key < UMAMI_INPUT_KEY_COUNT; ++key)
        if (in[key] != NULL && key != UMAMI_IN_FLAVOR_INDEX && key != UMAMI_IN_CHANNEL_INDEX) {
            keys[n_in] = (UmamiInputKey)key;
            values[n_in++] = in[key];
        }
    UmamiOutputKey okeys[UMAMI_OUTPUT_KEY_COUNT];
    void *ovalues[UMAMI_OUTPUT_KEY_COUNT];
    size_t n_out = 0;
    for (int key = 0; key < UMAMI_OUTPUT_KEY_COUNT; ++key)
        if (out[key] != NULL) {
            okeys[n_out] = (UmamiOutputKey)key;
            ovalues[n_out++] = out[key];
        }

    /* one program: the call as it is */
    int first = instance->program[0];
    if (start[first + 1] == count) {
        UmamiHandle h;
        UmamiStatus status = program_handle(instance, (size_t)first, &h);
        if (status != UMAMI_SUCCESS) return status;
        return pac_programs[first]->matrix_element(h, count, stride, offset, n_in, keys, values, n_out, okeys,
                                                   ovalues);
    }

    /* several: the events by program (a counting sort, in order within a program) */
    for (size_t k = 0; k < PAC_PROGRAM_COUNT; ++k) start[k + 1] += start[k];
    size_t fill[PAC_PROGRAM_COUNT];
    memcpy(fill, start, sizeof(fill));
    for (size_t e = 0; e < count; ++e) instance->order[fill[instance->program[e]]++] = e;

    /* each program's events: gathered, the program on them, the outputs scattered back */
    size_t const rows = 4 * (size_t)PAC_PARTICLES;
    double const *momenta = in[UMAMI_IN_MOMENTA];
    for (size_t k = 0; k < PAC_PROGRAM_COUNT; ++k) {
        size_t m = start[k + 1] - start[k];
        if (m == 0) continue;
        size_t const *events = instance->order + start[k];
        /* momentum row r of event e: momenta[offset + e + stride * r] */
        for (size_t r = 0; r < rows; ++r)
            for (size_t i = 0; i < m; ++i)
                instance->momenta[i + m * r] = momenta[offset + events[i] + stride * r];
        for (size_t j = 0; j < n_in; ++j) {
            switch (keys[j]) {
            case UMAMI_IN_MOMENTA: values[j] = instance->momenta; break;
            case UMAMI_IN_ALPHA_S:
                for (size_t i = 0; i < m; ++i)
                    instance->alpha_s[i] = ((double const *)in[UMAMI_IN_ALPHA_S])[offset + events[i]];
                values[j] = instance->alpha_s;
                break;
            case UMAMI_IN_RANDOM_HELICITY:
                for (size_t i = 0; i < m; ++i)
                    instance->random[i] = ((double const *)in[UMAMI_IN_RANDOM_HELICITY])[offset + events[i]];
                values[j] = instance->random;
                break;
            case UMAMI_IN_HELICITY_INDEX:
                for (size_t i = 0; i < m; ++i)
                    instance->helicity[i] = ((int const *)in[UMAMI_IN_HELICITY_INDEX])[offset + events[i]];
                values[j] = instance->helicity;
                break;
            default: return UMAMI_ERROR;   /* not an input passed on */
            }
        }
        for (size_t j = 0; j < n_out; ++j) {
            switch (okeys[j]) {
            case UMAMI_OUT_MATRIX_ELEMENT: ovalues[j] = instance->me; break;
            case UMAMI_OUT_HELICITY_INDEX: ovalues[j] = instance->label; break;
            case UMAMI_OUT_COLOR_INDEX: ovalues[j] = instance->colour; break;
            default: return UMAMI_ERROR;
            }
        }
        UmamiHandle h;
        UmamiStatus status = program_handle(instance, k, &h);
        if (status != UMAMI_SUCCESS) return status;
        status = pac_programs[k]->matrix_element(h, m, m, 0, n_in, keys, values, n_out, okeys, ovalues);
        if (status != UMAMI_SUCCESS) return status;
        for (size_t i = 0; i < m; ++i) {
            size_t e = offset + events[i];
            if (out[UMAMI_OUT_MATRIX_ELEMENT]) ((double *)out[UMAMI_OUT_MATRIX_ELEMENT])[e] = instance->me[i];
            if (out[UMAMI_OUT_HELICITY_INDEX]) ((int *)out[UMAMI_OUT_HELICITY_INDEX])[e] = instance->label[i];
            if (out[UMAMI_OUT_COLOR_INDEX]) ((int *)out[UMAMI_OUT_COLOR_INDEX])[e] = instance->colour[i];
        }
    }
    return UMAMI_SUCCESS;
}

PAC_EXPORT UmamiStatus umami_free(UmamiHandle handle) {
    if (handle == NULL) return UMAMI_SUCCESS;
    release(handle);
    return UMAMI_SUCCESS;
}
