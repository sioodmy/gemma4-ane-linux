#ifndef GEMMA4_ANE_H
#define GEMMA4_ANE_H

#include "ane_h13.h"
#include "gguf.h"
#include "tokenizer.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GEMMA4_BACKEND_ANE = 0,     /* All linear layers + lm_head on Apple M1 ANE */
    GEMMA4_BACKEND_ANE_HYBRID,  /* All 35 transformer layers on ANE, lm_head on NEON CPU */
    GEMMA4_BACKEND_CPU_REF,     /* Pure ARM64 NEON FP32 reference (for verification) */
} gemma4_backend_t;

typedef struct {
    gemma4_backend_t backend;
    const char      *ane_device;    /* default "/dev/accel/accel0" */
    int              max_ctx;       /* max context length (default 2048) */
    int              ane_batch;     /* ANE SUBMIT_BATCH size (default 12) */
    int              num_threads;   /* NEON packing/CPU threads (default 4) */
} gemma4_config_t;

typedef struct gemma4_model gemma4_model_t;

typedef struct {
    int    prefill_tokens;
    double prefill_ms;
    int    decode_tokens;
    double decode_ms;
    double ane_submit_ms;
    double ane_pack_ms;
    uint64_t ane_submits;
    uint64_t ane_tiles;
} gemma4_perf_t;

gemma4_model_t *gemma4_load(const char *gguf_path, const gemma4_config_t *cfg);
void gemma4_free(gemma4_model_t *m);

void gemma4_reset_kv(gemma4_model_t *m);
const tokenizer_t *gemma4_tokenizer(const gemma4_model_t *m);
int gemma4_vocab_size(const gemma4_model_t *m);
int gemma4_hidden_size(const gemma4_model_t *m);
int gemma4_num_layers(const gemma4_model_t *m);

/*
 * Forward one token at sequence position `pos`.
 * Writes final soft-capped logits (length vocab_size) into `logits_out`
 * (or pass NULL if only updating KV cache during prefill).
 * If `kv_only_prune` is non-zero (used for prompt tokens before the last one),
 * layers 15..34 (KV-shared) and lm_head are skipped for ~2.5x faster prefill!
 */
int gemma4_forward_token(gemma4_model_t *m, int32_t token_id, int pos,
                         int kv_only_prune, float *logits_out);

/*
 * Batched prefill for `n_tokens` prompt tokens starting at `start_pos`.
 * Packs each layer's weight matrices ONCE across all `n_tokens` on ANE
 * via `ane_h13_matmul`, and prunes layers 15..34 (KV-shared) to only the
 * final token! Writes final logits for the last token into `logits_out`.
 */
int gemma4_prefill_tokens(gemma4_model_t *m, const int32_t *token_ids,
                          int n_tokens, int start_pos, float *logits_out);

/*
 * Forward pre-computed embeddings (for LiteRT CoreAI dispatch shim!).
 * embd_in: [hidden_size] FP32 (already scaled by sqrt(hidden_size))
 * ple_in:  [n_layers * 256] FP32 (or NULL to skip PLE lookup/use zeros)
 */
int gemma4_forward_embeddings(gemma4_model_t *m,
                              const float *embd_in,
                              const float *ple_in,
                              int pos, int kv_only_prune,
                              float *logits_out);

/* Greedy / top-p sampling */
int32_t gemma4_sample(const float *logits, int vocab_size,
                      float temperature, float top_p, uint64_t *rng_state);

gemma4_perf_t gemma4_get_perf(const gemma4_model_t *m);
void gemma4_reset_perf(gemma4_model_t *m);

/* Access underlying ANE context (used by LiteRT shim for general matmul dispatch) */
ane_h13_ctx_t *gemma4_ane_ctx(gemma4_model_t *m);

#ifdef __cplusplus
}
#endif

#endif /* GEMMA4_ANE_H */
