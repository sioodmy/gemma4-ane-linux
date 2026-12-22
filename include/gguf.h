#ifndef GGUF_H
#define GGUF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard GGML tensor types we care about */
typedef enum {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,
} ggml_type_t;

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
} gguf_val_type_t;

typedef struct {
    char           *key;
    gguf_val_type_t type;
    union {
        uint64_t u64;
        int64_t  i64;
        double   f64;
        struct {
            const char *data;
            uint64_t    len;
        } str;
        struct {
            gguf_val_type_t elem_type;
            uint64_t        len;
            const uint8_t  *raw; /* pointer into mmap'd file right after array header */
        } arr;
    } v;
} gguf_kv_t;

typedef struct {
    char       *name;
    uint32_t    n_dims;
    uint64_t    ne[4];    /* ne[0] = innermost (cols K), ne[1] = rows M, etc. */
    ggml_type_t type;
    uint64_t    offset;   /* byte offset relative to tensor data start */
    const void *data;     /* direct pointer inside mmap'd file */
} gguf_tensor_t;

typedef struct {
    int            fd;
    uint8_t       *map;
    size_t         file_size;
    uint32_t       version;
    uint64_t       n_tensors;
    uint64_t       n_kv;
    uint64_t       alignment;
    uint64_t       data_offset;
    gguf_kv_t     *kvs;
    gguf_tensor_t *tensors;
} gguf_file_t;

gguf_file_t *gguf_open(const char *path);
void gguf_close(gguf_file_t *f);

const gguf_kv_t *gguf_find_kv(const gguf_file_t *f, const char *key);
const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *f, const char *name);

uint64_t gguf_kv_u64(const gguf_file_t *f, const char *key, uint64_t def);
double   gguf_kv_f64(const gguf_file_t *f, const char *key, double def);
const char *ggml_type_name(ggml_type_t t);

/* Dequantize a single row (length K) of a GGML tensor into FP32 */
int ggml_dequant_row_f32(const void *src, ggml_type_t type, int K, float *dst);
/* Byte size of one row of length K for a GGML tensor */
size_t ggml_row_bytes(ggml_type_t type, int K);

#ifdef __cplusplus
}
#endif

#endif /* GGUF_H */
