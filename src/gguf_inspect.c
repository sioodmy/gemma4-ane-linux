#include "gguf.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 1; }
    gguf_file_t *f = gguf_open(argv[1]);
    if (!f) return 1;

    printf("GGUF v%u: %llu KVs, %llu tensors, align=%llu, data_off=%llu\n",
           f->version, (unsigned long long)f->n_kv, (unsigned long long)f->n_tensors,
           (unsigned long long)f->alignment, (unsigned long long)f->data_offset);

    printf("\n=== Metadata KVs ===\n");
    for (uint64_t i = 0; i < f->n_kv; i++) {
        gguf_kv_t *kv = &f->kvs[i];
        if (kv->type == GGUF_TYPE_STRING) {
            if (kv->v.str.len < 120)
                printf("  %s = \"%.*s\"\n", kv->key, (int)kv->v.str.len, kv->v.str.data);
            else
                printf("  %s = <string len=%llu>\n", kv->key, (unsigned long long)kv->v.str.len);
        } else if (kv->type == GGUF_TYPE_ARRAY) {
            printf("  %s = <array type=%d len=%llu>\n", kv->key, kv->v.arr.elem_type, (unsigned long long)kv->v.arr.len);
        } else if (kv->type == GGUF_TYPE_FLOAT32 || kv->type == GGUF_TYPE_FLOAT64) {
            printf("  %s = %g\n", kv->key, kv->v.f64);
        } else {
            printf("  %s = %llu\n", kv->key, (unsigned long long)kv->v.u64);
        }
    }

    printf("\n=== Tensor types summary ===\n");
    int type_counts[64] = {0};
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if ((int)f->tensors[i].type < 64) type_counts[f->tensors[i].type]++;
    }
    for (int t = 0; t < 64; t++) {
        if (type_counts[t]) printf("  type %2d (%6s): %d tensors\n", t, ggml_type_name((ggml_type_t)t), type_counts[t]);
    }

    printf("\n=== Sample tensors (non-blk + blk.0 + blk.4 + blk.15) ===\n");
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gguf_tensor_t *t = &f->tensors[i];
        if (strncmp(t->name, "blk.", 4) != 0 ||
            strncmp(t->name, "blk.0.", 6) == 0 ||
            strncmp(t->name, "blk.4.", 6) == 0 ||
            strncmp(t->name, "blk.15.", 7) == 0) {
            printf("  %-44s %-6s [%llu, %llu, %llu]\n",
                   t->name, ggml_type_name(t->type),
                   (unsigned long long)t->ne[0], (unsigned long long)t->ne[1], (unsigned long long)t->ne[2]);
        }
    }

    const gguf_tensor_t *an = gguf_find_tensor(f, "blk.0.attn_norm.weight");
    if (an) {
        const float *p = (const float *)an->data;
        printf("\nblk.0.attn_norm[0..7]: ");
        for (int i = 0; i < 8; i++) printf("%.4f ", p[i]);
        printf("\n");
    }
    const gguf_tensor_t *rf = gguf_find_tensor(f, "rope_freqs.weight");
    if (rf) {
        const float *p = (const float *)rf->data;
        printf("rope_freqs[0..7]: ");
        for (int i = 0; i < 8; i++) printf("%g ", p[i]);
        printf("\nrope_freqs[60..70]: ");
        for (int i = 60; i < 70; i++) printf("%g ", p[i]);
        printf("\n");
    }
    const gguf_tensor_t *ls = gguf_find_tensor(f, "blk.0.layer_output_scale.weight");
    if (ls) {
        printf("blk.0.layer_output_scale = %.6f\n", *(const float *)ls->data);
    }
    const gguf_kv_t *toks = gguf_find_kv(f, "tokenizer.ggml.tokens");
    if (toks && toks->type == GGUF_TYPE_ARRAY) {
        const uint8_t *p = toks->v.arr.raw;
        printf("First 15 tokens + tokens 100..112:\n");
        for (uint64_t i = 0; i < 115 && i < toks->v.arr.len; i++) {
            uint64_t l; memcpy(&l, p, 8); p += 8;
            if (i < 15 || (i >= 100 && i <= 112)) {
                printf("  [%3llu] = \"%.*s\"\n", (unsigned long long)i, (int)l, (const char *)p);
            }
            p += l;
        }
    }

    gguf_close(f);
    return 0;
}
