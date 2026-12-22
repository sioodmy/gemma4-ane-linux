#define _GNU_SOURCE
#include "litert/coreai_runtime_wrapper.h"
#include "gemma4_ane.h"
#include "ane_h13.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/*
 * Linux Apple Neural Engine implementation of Google LiteRT's
 * `coreai_runtime_wrapper.h` C ABI (replacing macOS-only
 * `coreai_runtime_wrapper.swift` + closed-source `CoreAI.framework`).
 *
 * Links cleanly with LiteRT's portable C++ `dispatch_api_cc` target to form
 * a native Linux `libLiteRtDispatch_AppleCoreAI.so` backed by `/dev/accel/accel0`.
 */

static void clear_err(const char **error_msg) {
    if (error_msg) *error_msg = NULL;
}

static void set_err(const char **error_msg, const char *msg) {
    if (error_msg) *error_msg = strdup(msg ? msg : "unknown error");
}

/* ---- Refcounted 64-byte aligned owned buffer storage ---- */

typedef struct {
    void           *ptr;
    size_t          capacity;
    atomic_int      refcount;
    pthread_mutex_t mu;
    int             cpu_lock_count;
    int             in_flight;
} owned_storage_t;

typedef struct {
    int              is_owned;
    owned_storage_t *storage;    /* non-NULL when is_owned == 1 */
    void            *data_ptr;   /* base pointer (storage->ptr + byte_offset for views) */
    size_t           byte_offset;
    size_t           capacity;
    int              rank;
    int              shape[8];
    char             dtype[32];
} coreai_buffer_t;

static size_t dtype_elem_size(const char *dtype) {
    if (!dtype) return 0;
    if (strcmp(dtype, "float32") == 0 || strcmp(dtype, "int32") == 0 || strcmp(dtype, "uint32") == 0) return 4;
    if (strcmp(dtype, "float16") == 0 || strcmp(dtype, "bfloat16") == 0 || strcmp(dtype, "int16") == 0) return 2;
    if (strcmp(dtype, "int8") == 0 || strcmp(dtype, "uint8") == 0 || strcmp(dtype, "bool") == 0) return 1;
    if (strcmp(dtype, "int64") == 0 || strcmp(dtype, "uint64") == 0 || strcmp(dtype, "float64") == 0) return 8;
    return 0;
}

static owned_storage_t *storage_create(size_t capacity) {
    owned_storage_t *st = (owned_storage_t *)calloc(1, sizeof(*st));
    if (!st) return NULL;
    size_t alloc_sz = capacity ? ((capacity + 63u) & ~63u) : 64u;
    if (posix_memalign(&st->ptr, 64, alloc_sz) != 0) {
        free(st);
        return NULL;
    }
    memset(st->ptr, 0, alloc_sz);
    st->capacity = capacity;
    atomic_init(&st->refcount, 1);
    pthread_mutex_init(&st->mu, NULL);
    return st;
}

static void storage_retain(owned_storage_t *st) {
    if (st) atomic_fetch_add(&st->refcount, 1);
}

static void storage_release(owned_storage_t *st) {
    if (!st) return;
    if (atomic_fetch_sub(&st->refcount, 1) == 1) {
        pthread_mutex_destroy(&st->mu);
        free(st->ptr);
        free(st);
    }
}

CoreAiBufferHandle CoreAiBufferCreate(const int *shape, int rank,
                                      const char *dtype, void *data_ptr,
                                      size_t capacity, const char **error_msg) {
    clear_err(error_msg);
    if (rank < 0 || rank > 8 || !dtype || dtype_elem_size(dtype) == 0) {
        set_err(error_msg, "CoreAiBufferCreate: invalid rank or dtype");
        return NULL;
    }
    if (capacity > 0 && !data_ptr) {
        set_err(error_msg, "CoreAiBufferCreate: null data_ptr with non-zero capacity");
        return NULL;
    }
    coreai_buffer_t *b = (coreai_buffer_t *)calloc(1, sizeof(*b));
    if (!b) { set_err(error_msg, "OOM"); return NULL; }
    b->is_owned = 0;
    b->data_ptr = data_ptr;
    b->capacity = capacity;
    b->rank = rank;
    for (int i = 0; i < rank; i++) b->shape[i] = shape[i];
    snprintf(b->dtype, sizeof(b->dtype), "%s", dtype);
    return (CoreAiBufferHandle)b;
}

void CoreAiBufferDestroy(CoreAiBufferHandle buffer) {
    if (!buffer) return;
    coreai_buffer_t *b = (coreai_buffer_t *)buffer;
    if (b->is_owned) storage_release(b->storage);
    free(b);
}

CoreAiBufferHandle CoreAiOwnedBufferCreate(const int *shape, int rank,
                                           const char *dtype, size_t capacity,
                                           const char **error_msg) {
    clear_err(error_msg);
    if (rank < 0 || rank > 8 || !dtype || dtype_elem_size(dtype) == 0) {
        set_err(error_msg, "CoreAiOwnedBufferCreate: invalid rank or dtype");
        return NULL;
    }
    owned_storage_t *st = storage_create(capacity);
    if (!st) { set_err(error_msg, "OOM allocating 64-byte aligned buffer"); return NULL; }

    coreai_buffer_t *b = (coreai_buffer_t *)calloc(1, sizeof(*b));
    if (!b) { storage_release(st); set_err(error_msg, "OOM"); return NULL; }
    b->is_owned = 1;
    b->storage = st;
    b->data_ptr = st->ptr;
    b->byte_offset = 0;
    b->capacity = capacity;
    b->rank = rank;
    for (int i = 0; i < rank; i++) b->shape[i] = shape[i];
    snprintf(b->dtype, sizeof(b->dtype), "%s", dtype);
    return (CoreAiBufferHandle)b;
}

CoreAiBufferHandle CoreAiOwnedBufferView(CoreAiBufferHandle buffer,
                                         const int *shape, int rank,
                                         const char *dtype, size_t byte_offset,
                                         size_t capacity,
                                         const char **error_msg) {
    clear_err(error_msg);
    coreai_buffer_t *src = (coreai_buffer_t *)buffer;
    if (!src || !src->is_owned || !src->storage) {
        set_err(error_msg, "CoreAiOwnedBufferView: source is not an owned buffer");
        return NULL;
    }
    if (rank < 0 || rank > 8 || !dtype || dtype_elem_size(dtype) == 0) {
        set_err(error_msg, "CoreAiOwnedBufferView: invalid rank or dtype");
        return NULL;
    }
    size_t abs_off = src->byte_offset + byte_offset;
    if (abs_off > src->storage->capacity || capacity > src->storage->capacity - abs_off) {
        set_err(error_msg, "CoreAiOwnedBufferView: view exceeds underlying storage");
        return NULL;
    }
    coreai_buffer_t *v = (coreai_buffer_t *)calloc(1, sizeof(*v));
    if (!v) { set_err(error_msg, "OOM"); return NULL; }
    storage_retain(src->storage);
    v->is_owned = 1;
    v->storage = src->storage;
    v->byte_offset = abs_off;
    v->data_ptr = (uint8_t *)src->storage->ptr + abs_off;
    v->capacity = capacity;
    v->rank = rank;
    for (int i = 0; i < rank; i++) v->shape[i] = shape[i];
    snprintf(v->dtype, sizeof(v->dtype), "%s", dtype);
    return (CoreAiBufferHandle)v;
}

int CoreAiOwnedBufferLock(CoreAiBufferHandle buffer, int mode, void **pointer,
                          const char **error_msg) {
    (void)mode;
    clear_err(error_msg);
    coreai_buffer_t *b = (coreai_buffer_t *)buffer;
    if (!b || !b->is_owned || !b->storage || !pointer) {
        set_err(error_msg, "CoreAiOwnedBufferLock: invalid buffer or pointer");
        return -1;
    }
    pthread_mutex_lock(&b->storage->mu);
    if (b->storage->in_flight > 0) {
        pthread_mutex_unlock(&b->storage->mu);
        set_err(error_msg, "CoreAiOwnedBufferLock: storage is in use by ANE inference");
        return -1;
    }
    b->storage->cpu_lock_count++;
    *pointer = b->data_ptr;
    pthread_mutex_unlock(&b->storage->mu);
    return 0;
}

int CoreAiOwnedBufferUnlock(CoreAiBufferHandle buffer, const char **error_msg) {
    clear_err(error_msg);
    coreai_buffer_t *b = (coreai_buffer_t *)buffer;
    if (!b || !b->is_owned || !b->storage) {
        set_err(error_msg, "CoreAiOwnedBufferUnlock: invalid buffer");
        return -1;
    }
    pthread_mutex_lock(&b->storage->mu);
    if (b->storage->cpu_lock_count <= 0) {
        pthread_mutex_unlock(&b->storage->mu);
        set_err(error_msg, "CoreAiOwnedBufferUnlock: buffer is not locked");
        return -1;
    }
    b->storage->cpu_lock_count--;
    pthread_mutex_unlock(&b->storage->mu);
    return 0;
}

int CoreAiOwnedBufferClear(CoreAiBufferHandle buffer, const char **error_msg) {
    clear_err(error_msg);
    coreai_buffer_t *b = (coreai_buffer_t *)buffer;
    if (!b || !b->is_owned || !b->storage) {
        set_err(error_msg, "CoreAiOwnedBufferClear: invalid buffer");
        return -1;
    }
    pthread_mutex_lock(&b->storage->mu);
    if (b->storage->cpu_lock_count > 0 || b->storage->in_flight > 0) {
        pthread_mutex_unlock(&b->storage->mu);
        set_err(error_msg, "CoreAiOwnedBufferClear: buffer is locked or in flight");
        return -1;
    }
    memset(b->data_ptr, 0, b->capacity);
    pthread_mutex_unlock(&b->storage->mu);
    return 0;
}

int CoreAiOwnedBufferStorageKind(CoreAiBufferHandle buffer) {
    coreai_buffer_t *b = (coreai_buffer_t *)buffer;
    if (!b || !b->is_owned) return -1;
    return 0; /* 64-byte aligned host storage (Linux equivalent of IOSurface fallback) */
}

/* ---- Model & Function Handles ---- */

typedef struct {
    gemma4_model_t *gemma;       /* NULL for standalone ane://gemm model */
    ane_h13_ctx_t  *standalone_ane;
    int             compute_unit;
    pthread_mutex_t mu;
} coreai_model_t;

typedef enum {
    FN_DECODE = 0,
    FN_DECODE_TOKEN = 1,
    FN_PREFILL = 2,
    FN_MATMUL = 3,
} fn_kind_t;

typedef struct {
    coreai_model_t *model;
    fn_kind_t       kind;
    int             n_inputs;
    const char     *in_names[8];
    int             n_outputs;
    const char     *out_names[4];
} coreai_function_t;

/* Resolve an .aimodel directory (or direct .gguf file) to a GGUF path */
static int resolve_gguf_path(const char *path_utf8, char *out, size_t out_cap) {
    struct stat st;
    if (stat(path_utf8, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) {
        snprintf(out, out_cap, "%s", path_utf8);
        return 0;
    }
    /* Inside an extracted .aimodel bundle, check model.gguf or metadata.json ("gguf_path": "...") */
    char cand[1024];
    snprintf(cand, sizeof(cand), "%s/model.gguf", path_utf8);
    if (stat(cand, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(out, out_cap, "%s", cand);
        return 0;
    }
    snprintf(cand, sizeof(cand), "%s/metadata.json", path_utf8);
    FILE *fp = fopen(cand, "rb");
    if (fp) {
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
        fclose(fp);
        buf[n] = '\0';
        const char *k = strstr(buf, "\"gguf_path\"");
        if (k) {
            const char *colon = strchr(k + 11, ':');
            const char *q1 = colon ? strchr(colon, '"') : NULL;
            const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
            if (q1 && q2 && (size_t)(q2 - q1 - 1) < out_cap) {
                memcpy(out, q1 + 1, (size_t)(q2 - q1 - 1));
                out[q2 - q1 - 1] = '\0';
                return 0;
            }
        }
    }
    return -1;
}

CoreAiModelHandle CoreAiModelLoad(const char *path_utf8, int compute_unit,
                                  int keep_model_cache, const char **error_msg) {
    (void)keep_model_cache;
    clear_err(error_msg);
    if (!path_utf8 || !*path_utf8) {
        set_err(error_msg, "CoreAiModelLoad: empty path");
        return NULL;
    }

    coreai_model_t *cm = (coreai_model_t *)calloc(1, sizeof(*cm));
    if (!cm) { set_err(error_msg, "OOM"); return NULL; }
    cm->compute_unit = compute_unit;
    pthread_mutex_init(&cm->mu, NULL);

    if (strcmp(path_utf8, "ane://gemm") == 0) {
        cm->standalone_ane = ane_h13_create("/dev/accel/accel0", 12, 4);
        if (!cm->standalone_ane) {
            pthread_mutex_destroy(&cm->mu);
            free(cm);
            set_err(error_msg, "CoreAiModelLoad: failed to open /dev/accel/accel0");
            return NULL;
        }
        return (CoreAiModelHandle)cm;
    }

    char gguf_path[1024];
    if (resolve_gguf_path(path_utf8, gguf_path, sizeof(gguf_path)) != 0) {
        pthread_mutex_destroy(&cm->mu);
        free(cm);
        set_err(error_msg, "CoreAiModelLoad: path is neither a GGUF file nor an .aimodel with model.gguf/metadata.json");
        return NULL;
    }

    gemma4_config_t cfg = {
        .backend     = (compute_unit == 1) ? GEMMA4_BACKEND_CPU_REF : GEMMA4_BACKEND_ANE,
        .ane_device  = "/dev/accel/accel0",
        .max_ctx     = 2048,
        .ane_batch   = 12,
        .num_threads = 4,
    };
    cm->gemma = gemma4_load(gguf_path, &cfg);
    if (!cm->gemma) {
        pthread_mutex_destroy(&cm->mu);
        free(cm);
        set_err(error_msg, "CoreAiModelLoad: gemma4_load failed");
        return NULL;
    }
    return (CoreAiModelHandle)cm;
}

void CoreAiModelDestroy(CoreAiModelHandle model) {
    if (!model) return;
    coreai_model_t *cm = (coreai_model_t *)model;
    if (cm->gemma) gemma4_free(cm->gemma);
    if (cm->standalone_ane) ane_h13_destroy(cm->standalone_ane);
    pthread_mutex_destroy(&cm->mu);
    free(cm);
}

CoreAiFunctionHandle CoreAiModelLoadFunction(CoreAiModelHandle model,
                                             const char *function_name,
                                             const char **error_msg) {
    clear_err(error_msg);
    coreai_model_t *cm = (coreai_model_t *)model;
    if (!cm || !function_name) {
        set_err(error_msg, "CoreAiModelLoadFunction: invalid arguments");
        return NULL;
    }
    coreai_function_t *fn = (coreai_function_t *)calloc(1, sizeof(*fn));
    if (!fn) { set_err(error_msg, "OOM"); return NULL; }
    fn->model = cm;

    if (strcmp(function_name, "decode") == 0 || strcmp(function_name, "main") == 0) {
        if (!cm->gemma) { free(fn); set_err(error_msg, "decode requires a loaded Gemma 4 model"); return NULL; }
        fn->kind = FN_DECODE;
        fn->n_inputs = 3;
        fn->in_names[0] = "embeddings";
        fn->in_names[1] = "per_layer_embeddings";
        fn->in_names[2] = "pos";
        fn->n_outputs = 1;
        fn->out_names[0] = "logits";
    } else if (strcmp(function_name, "decode_token") == 0) {
        if (!cm->gemma) { free(fn); set_err(error_msg, "decode_token requires a loaded Gemma 4 model"); return NULL; }
        fn->kind = FN_DECODE_TOKEN;
        fn->n_inputs = 2;
        fn->in_names[0] = "token_id";
        fn->in_names[1] = "pos";
        fn->n_outputs = 1;
        fn->out_names[0] = "logits";
    } else if (strcmp(function_name, "prefill") == 0 || strcmp(function_name, "prefill_128") == 0) {
        if (!cm->gemma) { free(fn); set_err(error_msg, "prefill requires a loaded Gemma 4 model"); return NULL; }
        fn->kind = FN_PREFILL;
        fn->n_inputs = 2;
        fn->in_names[0] = "token_ids";
        fn->in_names[1] = "start_pos";
        fn->n_outputs = 1;
        fn->out_names[0] = "logits";
    } else if (strcmp(function_name, "matmul") == 0) {
        fn->kind = FN_MATMUL;
        fn->n_inputs = 2;
        fn->in_names[0] = "weights";
        fn->in_names[1] = "activation";
        fn->n_outputs = 1;
        fn->out_names[0] = "output";
    } else {
        free(fn);
        set_err(error_msg, "CoreAiModelLoadFunction: unknown function name");
        return NULL;
    }
    return (CoreAiFunctionHandle)fn;
}

void CoreAiFunctionDestroy(CoreAiFunctionHandle function) {
    free(function);
}

int CoreAiFunctionGetNumInputs(CoreAiFunctionHandle function) {
    coreai_function_t *fn = (coreai_function_t *)function;
    return fn ? fn->n_inputs : -1;
}

int CoreAiFunctionGetInputName(CoreAiFunctionHandle function, int index,
                               char *name_buf, int max_len) {
    coreai_function_t *fn = (coreai_function_t *)function;
    if (!fn || index < 0 || index >= fn->n_inputs || !name_buf || max_len <= 0) return -1;
    snprintf(name_buf, (size_t)max_len, "%s", fn->in_names[index]);
    return 0;
}

int CoreAiFunctionGetNumOutputs(CoreAiFunctionHandle function) {
    coreai_function_t *fn = (coreai_function_t *)function;
    return fn ? fn->n_outputs : -1;
}

int CoreAiFunctionGetOutputName(CoreAiFunctionHandle function, int index,
                                char *name_buf, int max_len) {
    coreai_function_t *fn = (coreai_function_t *)function;
    if (!fn || index < 0 || index >= fn->n_outputs || !name_buf || max_len <= 0) return -1;
    snprintf(name_buf, (size_t)max_len, "%s", fn->out_names[index]);
    return 0;
}

static coreai_buffer_t *find_port(const char *const *names, const CoreAiBufferHandle *bufs,
                                  int count, const char *target) {
    for (int i = 0; i < count; i++) {
        if (names[i] && strcmp(names[i], target) == 0) return (coreai_buffer_t *)bufs[i];
    }
    return NULL;
}

static int mark_inflight(const CoreAiBufferHandle *bufs, int n, int delta, const char **error_msg) {
    for (int i = 0; i < n; i++) {
        coreai_buffer_t *b = (coreai_buffer_t *)bufs[i];
        if (!b || !b->is_owned || !b->storage) continue;
        pthread_mutex_lock(&b->storage->mu);
        if (delta > 0 && b->storage->cpu_lock_count > 0) {
            pthread_mutex_unlock(&b->storage->mu);
            /* rollback previous marks */
            for (int j = 0; j < i; j++) {
                coreai_buffer_t *p = (coreai_buffer_t *)bufs[j];
                if (p && p->is_owned && p->storage) {
                    pthread_mutex_lock(&p->storage->mu);
                    p->storage->in_flight--;
                    pthread_mutex_unlock(&p->storage->mu);
                }
            }
            set_err(error_msg, "CoreAiFunctionRunBuffers: owned buffer is CPU-locked during inference");
            return -1;
        }
        b->storage->in_flight += delta;
        pthread_mutex_unlock(&b->storage->mu);
    }
    return 0;
}

int CoreAiFunctionRunBuffers(CoreAiFunctionHandle function,
                             const char *const *input_names,
                             const CoreAiBufferHandle *inputs, int num_inputs,
                             const char *const *output_names,
                             const CoreAiBufferHandle *outputs, int num_outputs,
                             int use_borrowed_io, const char **error_msg) {
    (void)use_borrowed_io;
    clear_err(error_msg);
    coreai_function_t *fn = (coreai_function_t *)function;
    if (!fn || !fn->model) {
        set_err(error_msg, "CoreAiFunctionRunBuffers: invalid function handle");
        return -1;
    }

    if (mark_inflight(inputs, num_inputs, +1, error_msg) != 0) return -1;
    if (mark_inflight(outputs, num_outputs, +1, error_msg) != 0) {
        mark_inflight(inputs, num_inputs, -1, NULL);
        return -1;
    }

    int rc = 0;
    pthread_mutex_lock(&fn->model->mu);

    if (fn->kind == FN_DECODE) {
        coreai_buffer_t *b_emb = find_port(input_names, inputs, num_inputs, "embeddings");
        coreai_buffer_t *b_ple = find_port(input_names, inputs, num_inputs, "per_layer_embeddings");
        coreai_buffer_t *b_pos = find_port(input_names, inputs, num_inputs, "pos");
        coreai_buffer_t *b_out = find_port(output_names, outputs, num_outputs, "logits");
        if (!b_emb || !b_pos || !b_out) {
            set_err(error_msg, "decode: missing required port (embeddings, pos, logits)");
            rc = -1;
        } else {
            int pos = *(const int32_t *)b_pos->data_ptr;
            const float *ple = (b_ple && b_ple->capacity > 0) ? (const float *)b_ple->data_ptr : NULL;
            rc = gemma4_forward_embeddings(fn->model->gemma,
                                           (const float *)b_emb->data_ptr,
                                           ple, pos, 0,
                                           (float *)b_out->data_ptr);
            if (rc != 0) set_err(error_msg, "decode: ANE forward failed");
        }
    } else if (fn->kind == FN_DECODE_TOKEN) {
        coreai_buffer_t *b_tok = find_port(input_names, inputs, num_inputs, "token_id");
        coreai_buffer_t *b_pos = find_port(input_names, inputs, num_inputs, "pos");
        coreai_buffer_t *b_out = find_port(output_names, outputs, num_outputs, "logits");
        if (!b_tok || !b_pos || !b_out) {
            set_err(error_msg, "decode_token: missing required port (token_id, pos, logits)");
            rc = -1;
        } else {
            int32_t tok = *(const int32_t *)b_tok->data_ptr;
            int32_t pos = *(const int32_t *)b_pos->data_ptr;
            rc = gemma4_forward_token(fn->model->gemma, tok, pos, 0, (float *)b_out->data_ptr);
            if (rc != 0) set_err(error_msg, "decode_token: ANE forward failed");
        }
    } else if (fn->kind == FN_PREFILL) {
        coreai_buffer_t *b_toks = find_port(input_names, inputs, num_inputs, "token_ids");
        coreai_buffer_t *b_pos  = find_port(input_names, inputs, num_inputs, "start_pos");
        coreai_buffer_t *b_out  = find_port(output_names, outputs, num_outputs, "logits");
        if (!b_toks || !b_pos || !b_out || b_toks->rank < 1) {
            set_err(error_msg, "prefill: missing required port (token_ids, start_pos, logits)");
            rc = -1;
        } else {
            int n_tok = b_toks->shape[b_toks->rank - 1];
            int32_t start_pos = *(const int32_t *)b_pos->data_ptr;
            const int32_t *ids = (const int32_t *)b_toks->data_ptr;
            rc = gemma4_prefill_tokens(fn->model->gemma, ids, n_tok, start_pos,
                                       (float *)b_out->data_ptr);
            if (rc != 0) set_err(error_msg, "prefill: ANE forward failed");
        }
    } else if (fn->kind == FN_MATMUL) {
        coreai_buffer_t *b_w = find_port(input_names, inputs, num_inputs, "weights");
        coreai_buffer_t *b_x = find_port(input_names, inputs, num_inputs, "activation");
        coreai_buffer_t *b_y = find_port(output_names, outputs, num_outputs, "output");
        ane_h13_ctx_t *ane = fn->model->standalone_ane ? fn->model->standalone_ane
                                                       : gemma4_ane_ctx(fn->model->gemma);
        if (!ane || !b_w || !b_x || !b_y || b_w->rank != 2) {
            set_err(error_msg, "matmul: missing ANE context or invalid [M, K] weights/activation/output");
            rc = -1;
        } else {
            int M = b_w->shape[0];
            int K = b_w->shape[1];
            ane_weight_type_t wt = (strcmp(b_w->dtype, "float16") == 0) ? ANE_WT_F16 : ANE_WT_F32;
            rc = ane_h13_matvec(ane, b_w->data_ptr, wt, M, K,
                                (const float *)b_x->data_ptr,
                                (float *)b_y->data_ptr);
            if (rc != 0) set_err(error_msg, "matmul: ane_h13_matvec failed");
        }
    }

    pthread_mutex_unlock(&fn->model->mu);
    mark_inflight(outputs, num_outputs, -1, NULL);
    mark_inflight(inputs, num_inputs, -1, NULL);
    return rc;
}
