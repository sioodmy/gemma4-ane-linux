#define _GNU_SOURCE
#include "gguf.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} cursor_t;

static int read_bytes(cursor_t *c, void *dst, size_t n) {
    if ((size_t)(c->end - c->p) < n) return -1;
    memcpy(dst, c->p, n);
    c->p += n;
    return 0;
}

static int read_u8(cursor_t *c, uint8_t *v)   { return read_bytes(c, v, 1); }
static int read_i8(cursor_t *c, int8_t *v)    { return read_bytes(c, v, 1); }
static int read_u16(cursor_t *c, uint16_t *v) { return read_bytes(c, v, 2); }
static int read_i16(cursor_t *c, int16_t *v)  { return read_bytes(c, v, 2); }
static int read_u32(cursor_t *c, uint32_t *v) { return read_bytes(c, v, 4); }
static int read_i32(cursor_t *c, int32_t *v)  { return read_bytes(c, v, 4); }
static int read_u64(cursor_t *c, uint64_t *v) { return read_bytes(c, v, 8); }
static int read_i64(cursor_t *c, int64_t *v)  { return read_bytes(c, v, 8); }
static int read_f32(cursor_t *c, float *v)    { return read_bytes(c, v, 4); }
static int read_f64(cursor_t *c, double *v)   { return read_bytes(c, v, 8); }

static int read_str_dup(cursor_t *c, char **out) {
    uint64_t len = 0;
    if (read_u64(c, &len) < 0) return -1;
    if ((size_t)(c->end - c->p) < len) return -1;
    char *s = (char *)malloc(len + 1);
    if (!s) return -1;
    memcpy(s, c->p, len);
    s[len] = '\0';
    c->p += len;
    *out = s;
    return 0;
}

static int skip_value(cursor_t *c, gguf_val_type_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            if (c->end - c->p < 1) return -1;
            c->p += 1; return 0;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            if (c->end - c->p < 2) return -1;
            c->p += 2; return 0;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            if (c->end - c->p < 4) return -1;
            c->p += 4; return 0;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            if (c->end - c->p < 8) return -1;
            c->p += 8; return 0;
        case GGUF_TYPE_STRING: {
            uint64_t len = 0;
            if (read_u64(c, &len) < 0) return -1;
            if ((size_t)(c->end - c->p) < len) return -1;
            c->p += len; return 0;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t et = 0;
            uint64_t n = 0;
            if (read_u32(c, &et) < 0 || read_u64(c, &n) < 0) return -1;
            for (uint64_t i = 0; i < n; i++) {
                if (skip_value(c, (gguf_val_type_t)et) < 0) return -1;
            }
            return 0;
        }
    }
    return -1;
}

static int parse_kv(cursor_t *c, gguf_kv_t *kv) {
    memset(kv, 0, sizeof(*kv));
    if (read_str_dup(c, &kv->key) < 0) return -1;
    uint32_t vt = 0;
    if (read_u32(c, &vt) < 0) return -1;
    kv->type = (gguf_val_type_t)vt;

    switch (kv->type) {
        case GGUF_TYPE_UINT8:  { uint8_t  x; if (read_u8(c, &x)  < 0) return -1; kv->v.u64 = x; break; }
        case GGUF_TYPE_INT8:   { int8_t   x; if (read_i8(c, &x)  < 0) return -1; kv->v.i64 = x; break; }
        case GGUF_TYPE_UINT16: { uint16_t x; if (read_u16(c, &x) < 0) return -1; kv->v.u64 = x; break; }
        case GGUF_TYPE_INT16:  { int16_t  x; if (read_i16(c, &x) < 0) return -1; kv->v.i64 = x; break; }
        case GGUF_TYPE_UINT32: { uint32_t x; if (read_u32(c, &x) < 0) return -1; kv->v.u64 = x; break; }
        case GGUF_TYPE_INT32:  { int32_t  x; if (read_i32(c, &x) < 0) return -1; kv->v.i64 = x; break; }
        case GGUF_TYPE_UINT64: { uint64_t x; if (read_u64(c, &x) < 0) return -1; kv->v.u64 = x; break; }
        case GGUF_TYPE_INT64:  { int64_t  x; if (read_i64(c, &x) < 0) return -1; kv->v.i64 = x; break; }
        case GGUF_TYPE_FLOAT32:{ float    x; if (read_f32(c, &x) < 0) return -1; kv->v.f64 = x; break; }
        case GGUF_TYPE_FLOAT64:{ double   x; if (read_f64(c, &x) < 0) return -1; kv->v.f64 = x; break; }
        case GGUF_TYPE_BOOL:   { uint8_t  x; if (read_u8(c, &x)  < 0) return -1; kv->v.u64 = x ? 1 : 0; break; }
        case GGUF_TYPE_STRING: {
            uint64_t len = 0;
            if (read_u64(c, &len) < 0) return -1;
            if ((size_t)(c->end - c->p) < len) return -1;
            kv->v.str.data = (const char *)c->p;
            kv->v.str.len  = len;
            c->p += len;
            break;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t et = 0;
            uint64_t n = 0;
            if (read_u32(c, &et) < 0 || read_u64(c, &n) < 0) return -1;
            kv->v.arr.elem_type = (gguf_val_type_t)et;
            kv->v.arr.len = n;
            kv->v.arr.raw = c->p;
            for (uint64_t i = 0; i < n; i++) {
                if (skip_value(c, (gguf_val_type_t)et) < 0) return -1;
            }
            break;
        }
        default:
            return -1;
    }
    return 0;
}

gguf_file_t *gguf_open(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { perror("gguf_open"); return NULL; }

    struct stat st;
    if (fstat(fd, &st) < 0) { perror("fstat"); close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;

    uint8_t *map = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); close(fd); return NULL; }
    madvise(map, sz, MADV_NORMAL);

    gguf_file_t *f = (gguf_file_t *)calloc(1, sizeof(*f));
    f->fd = fd;
    f->map = map;
    f->file_size = sz;
    f->alignment = 32;

    cursor_t c = { .p = map, .end = map + sz };
    char magic[4];
    if (read_bytes(&c, magic, 4) < 0 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "gguf_open: bad magic\n");
        gguf_close(f);
        return NULL;
    }
    if (read_u32(&c, &f->version) < 0 ||
        read_u64(&c, &f->n_tensors) < 0 ||
        read_u64(&c, &f->n_kv) < 0) {
        fprintf(stderr, "gguf_open: truncated header\n");
        gguf_close(f);
        return NULL;
    }

    f->kvs = (gguf_kv_t *)calloc(f->n_kv, sizeof(gguf_kv_t));
    for (uint64_t i = 0; i < f->n_kv; i++) {
        if (parse_kv(&c, &f->kvs[i]) < 0) {
            fprintf(stderr, "gguf_open: failed parsing KV %llu\n", (unsigned long long)i);
            gguf_close(f);
            return NULL;
        }
        if (strcmp(f->kvs[i].key, "general.alignment") == 0 && f->kvs[i].v.u64 > 0) {
            f->alignment = f->kvs[i].v.u64;
        }
    }

    f->tensors = (gguf_tensor_t *)calloc(f->n_tensors, sizeof(gguf_tensor_t));
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gguf_tensor_t *t = &f->tensors[i];
        if (read_str_dup(&c, &t->name) < 0 || read_u32(&c, &t->n_dims) < 0 || t->n_dims > 4) {
            fprintf(stderr, "gguf_open: failed parsing tensor %llu\n", (unsigned long long)i);
            gguf_close(f);
            return NULL;
        }
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (read_u64(&c, &t->ne[d]) < 0) { gguf_close(f); return NULL; }
        }
        for (uint32_t d = t->n_dims; d < 4; d++) t->ne[d] = 1;
        uint32_t tt = 0;
        if (read_u32(&c, &tt) < 0 || read_u64(&c, &t->offset) < 0) {
            gguf_close(f);
            return NULL;
        }
        t->type = (ggml_type_t)tt;
    }

    uint64_t pos = (uint64_t)(c.p - map);
    f->data_offset = (pos + f->alignment - 1u) & ~(f->alignment - 1u);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        f->tensors[i].data = map + f->data_offset + f->tensors[i].offset;
    }
    return f;
}

void gguf_close(gguf_file_t *f) {
    if (!f) return;
    if (f->kvs) {
        for (uint64_t i = 0; i < f->n_kv; i++) free(f->kvs[i].key);
        free(f->kvs);
    }
    if (f->tensors) {
        for (uint64_t i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
        free(f->tensors);
    }
    if (f->map && f->map != MAP_FAILED) munmap(f->map, f->file_size);
    if (f->fd >= 0) close(f->fd);
    free(f);
}

const gguf_kv_t *gguf_find_kv(const gguf_file_t *f, const char *key) {
    for (uint64_t i = 0; i < f->n_kv; i++) {
        if (strcmp(f->kvs[i].key, key) == 0) return &f->kvs[i];
    }
    return NULL;
}

const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *f, const char *name) {
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    }
    return NULL;
}

uint64_t gguf_kv_u64(const gguf_file_t *f, const char *key, uint64_t def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv) return def;
    switch (kv->type) {
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_INT16:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_INT64:   return (uint64_t)kv->v.i64;
        case GGUF_TYPE_FLOAT32:
        case GGUF_TYPE_FLOAT64: return (uint64_t)kv->v.f64;
        default:                return kv->v.u64;
    }
}

double gguf_kv_f64(const gguf_file_t *f, const char *key, double def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv) return def;
    switch (kv->type) {
        case GGUF_TYPE_FLOAT32:
        case GGUF_TYPE_FLOAT64: return kv->v.f64;
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_INT16:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_INT64:   return (double)kv->v.i64;
        default:                return (double)kv->v.u64;
    }
}

const char *ggml_type_name(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F32:   return "F32";
        case GGML_TYPE_F16:   return "F16";
        case GGML_TYPE_BF16:  return "BF16";
        case GGML_TYPE_Q4_0:  return "Q4_0";
        case GGML_TYPE_Q4_1:  return "Q4_1";
        case GGML_TYPE_Q5_0:  return "Q5_0";
        case GGML_TYPE_Q5_1:  return "Q5_1";
        case GGML_TYPE_Q8_0:  return "Q8_0";
        case GGML_TYPE_Q4_K:  return "Q4_K";
        case GGML_TYPE_Q5_K:  return "Q5_K";
        case GGML_TYPE_Q6_K:  return "Q6_K";
        case GGML_TYPE_Q8_K:  return "Q8_K";
        case GGML_TYPE_IQ4_NL:return "IQ4_NL";
        case GGML_TYPE_IQ4_XS:return "IQ4_XS";
        default:              return "OTHER";
    }
}

size_t ggml_row_bytes(ggml_type_t type, int K) {
    switch (type) {
        case GGML_TYPE_F32:  return (size_t)K * 4u;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: return (size_t)K * 2u;
        case GGML_TYPE_Q4_0: return (size_t)(K / 32) * 18u;
        case GGML_TYPE_Q8_0: return (size_t)(K / 32) * 34u;
        case GGML_TYPE_Q6_K: return (size_t)(K / 256) * 210u;
        default: return 0;
    }
}

static inline float fp16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

int ggml_dequant_row_f32(const void *src, ggml_type_t type, int K, float *dst) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t)K * sizeof(float));
        return 0;
    }
    if (type == GGML_TYPE_F16) {
        const uint16_t *p = (const uint16_t *)src;
        for (int i = 0; i < K; i++) dst[i] = fp16_to_f32(p[i]);
        return 0;
    }
    if (type == GGML_TYPE_BF16) {
        const uint16_t *p = (const uint16_t *)src;
        for (int i = 0; i < K; i++) dst[i] = bf16_to_f32(p[i]);
        return 0;
    }
    if (type == GGML_TYPE_Q4_0) {
        const uint8_t *p = (const uint8_t *)src;
        int nb = K / 32;
        for (int b = 0; b < nb; b++, p += 18) {
            uint16_t d16;
            memcpy(&d16, p, 2);
            float d = fp16_to_f32(d16);
            const uint8_t *qs = p + 2;
            float *out = dst + b * 32;
            for (int i = 0; i < 16; i++) {
                out[i]      = (float)((int)(qs[i] & 0x0F) - 8) * d;
                out[i + 16] = (float)((int)(qs[i] >> 4)   - 8) * d;
            }
        }
        return 0;
    }
    if (type == GGML_TYPE_Q8_0) {
        const uint8_t *p = (const uint8_t *)src;
        int nb = K / 32;
        for (int b = 0; b < nb; b++, p += 34) {
            uint16_t d16;
            memcpy(&d16, p, 2);
            float d = fp16_to_f32(d16);
            const int8_t *qs = (const int8_t *)(p + 2);
            float *out = dst + b * 32;
            for (int i = 0; i < 32; i++) out[i] = (float)qs[i] * d;
        }
        return 0;
    }
    if (type == GGML_TYPE_Q6_K) {
        const uint8_t *p = (const uint8_t *)src;
        int nb = K / 256;
        for (int b = 0; b < nb; b++, p += 210) {
            const uint8_t *ql = p;
            const uint8_t *qh = p + 128;
            const int8_t  *sc = (const int8_t *)(p + 192);
            uint16_t d16;
            memcpy(&d16, p + 208, 2);
            float d = fp16_to_f32(d16);
            float *y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y  += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return 0;
    }
    return -1;
}
