#ifndef LFM3_ANE_H
#define LFM3_ANE_H

#include "ane_h13.h"
#include "ane_hwx_replay.h"
#include "gguf.h"
#include "tokenizer.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LFM3_MAX_LAYERS     32
#define LFM3_MAX_DRAFT_L    8
#define LFM3_MAX_TAPS       8
#define LFM3_CONV_STATE_LEN 6
#define LFM3_BLOCK_SIZE     16
#define LFM3_MAX_TOP_K      32

typedef enum {
    LFM3_BACKEND_CPU = 0, /* Fast persistent-pool ARM64 NEON reference */
    LFM3_BACKEND_ANE = 1, /* Tiled H13 512x512 FP16 GEMM on /dev/accel/accel0 */
    LFM3_BACKEND_HWX = 2, /* Fused H13G .hwx template kit replay (experimental) */
} lfm3_backend_t;

typedef struct {
    int   n_layers;
    int   hidden;
    int   intermediate;
    int   n_heads;
    int   n_kv_heads;
    int   head_dim;
    int   vocab_size;
    int   sliding_window;
    int   conv_width;
    int   is_attn[LFM3_MAX_LAYERS];
    int   is_swa[LFM3_MAX_LAYERS];
    float norm_eps;
    float rope_theta_full;
    float rope_theta_swa;
    int   bos_id;
    int   eos_id;
    int   pad_id;
} lfm3_config_t;

typedef struct {
    int   n_layers;
    int   hidden;
    int   intermediate;
    int   n_heads;
    int   n_kv_heads;
    int   head_dim;
    int   block_size;
    int   conv_taps;
    int   conv_group;
    int   selector_rank;
    int   selector_top_k;
    int   mask_token_id;
    int   n_taps;
    int   tap_layers[LFM3_MAX_TAPS]; /* 0-indexed target layer indices */
    float norm_eps;
    float rope_theta;
} lfm3_draft_config_t;

typedef struct {
    double prefill_ms;
    double decode_ms;
    double draft_ms;
    double verify_ms;
    int    prompt_tokens;
    int    gen_tokens;
    int    spec_steps;
    int    draft_proposed;
    int    draft_accepted;
} lfm3_stats_t;

typedef struct lfm3_model lfm3_model_t;

lfm3_model_t *lfm3_load(const char *target_gguf_path,
                        const char *draft_gguf_path, /* optional, NULL for AR-only */
                        lfm3_backend_t backend,
                        const char *hwx_programs_dir, /* optional, for LFM3_BACKEND_HWX */
                        int max_seq,
                        int num_threads);

void lfm3_free(lfm3_model_t *m);
void lfm3_reset_state(lfm3_model_t *m);

const lfm3_config_t       *lfm3_config(const lfm3_model_t *m);
const lfm3_draft_config_t *lfm3_draft_config(const lfm3_model_t *m);
const tokenizer_t         *lfm3_tokenizer(const lfm3_model_t *m);
int                        lfm3_has_draft(const lfm3_model_t *m);
lfm3_backend_t             lfm3_backend(const lfm3_model_t *m);
void                       lfm3_reset_stats(lfm3_model_t *m);
lfm3_stats_t               lfm3_get_stats(const lfm3_model_t *m);

/* Forward a single token at position `pos` (advances KV & conv states).
 * If `logits_out` is non-NULL, writes `vocab_size` logits. */
int lfm3_forward_token(lfm3_model_t *m, int32_t token_id, int pos, float *logits_out);

/* Snapshot & restore full ShortConv state (624 KB) for speculative rollback. */
void lfm3_snapshot_conv(const lfm3_model_t *m, float *dst);
void lfm3_restore_conv(lfm3_model_t *m, const float *src);

/* Run DFlash2 draft model starting from verified anchor at `anchor_pos`.
 * Writes up to `n_draft` (<= block_size-1) candidate tokens to `out_tokens`. */
int lfm3_draft_block(lfm3_model_t *m,
                     int32_t anchor_id,
                     int anchor_pos,
                     int n_draft,
                     int32_t *out_tokens);

/* Verify draft candidate sequence using target model with exact greedy match + rollback.
 * `anchor_logits` holds the target logits already computed at `anchor_pos`.
 * Returns number of newly committed tokens (1..n_draft+1) written to `accepted_tokens`,
 * and populates `next_logits` with the target logits at the last accepted position. */
int lfm3_verify_draft(lfm3_model_t *m,
                      int anchor_pos,
                      const float *anchor_logits,
                      const int32_t *draft_tokens,
                      int n_draft,
                      int32_t *accepted_tokens,
                      float *next_logits);

/* Feed already-computed target taps at `pos` into the draft KV cache. */
void lfm3_draft_sync_pos(lfm3_model_t *m, int pos);

/* Helper: argmax over `n` floats */
int32_t lfm3_argmax(const float *x, int n);

/* Helper: cosine similarity between two FP32 vectors */
float lfm3_cosine(const float *a, const float *b, int n);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_ANE_H */
