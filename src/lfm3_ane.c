#define _GNU_SOURCE
#include "lfm3_ane.h"

#include <arm_neon.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float fp16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline ane_weight_type_t ggml_to_ane_type(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F16:  return ANE_WT_F16;
        case GGML_TYPE_F32:  return ANE_WT_F32;
        case GGML_TYPE_BF16: return ANE_WT_BF16;
        case GGML_TYPE_Q4_0: return ANE_WT_Q4_0;
        case GGML_TYPE_Q8_0: return ANE_WT_Q8_0;
        case GGML_TYPE_Q6_K: return ANE_WT_Q6_K;
        default:             return ANE_WT_F32;
    }
}

/* ---- Persistent ARM64 NEON Thread Pool ---- */

#define LFM3_MAX_THREADS 8

typedef struct {
    const void   *W;
    ggml_type_t   type;
    int           M;
    int           K;
    const float  *x;
    const float  *x_scales;
    const int8_t *x_qs;
    float        *y;
} mv_job_t;

typedef struct {
    pthread_t       threads[LFM3_MAX_THREADS];
    int             n_threads; /* total including main thread */
    int             n_workers;
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    int             shutdown;
    int             epoch;
    int             active;
    mv_job_t        job;
} mv_pool_t;

typedef struct {
    mv_pool_t *pool;
    int        tid;
} mv_warg_t;

static float dot_q4_0_f32(const ane_q4_0_block_t *row, const float *x, int K) {
    int nb = K >> 5;
    float total = 0.0f;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);

    for (int b = 0; b < nb; b++) {
        float d = fp16_to_f32(row[b].d);
        uint8x16_t q = vld1q_u8(row[b].qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), eight);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
        const float *xp = x + b * 32;

        int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
        int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
        int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
        int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));

        float32x4_t acc = vdupq_n_f32(0.0f);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vld1q_f32(xp + 0));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xp + 4));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vld1q_f32(xp + 8));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xp + 12));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vld1q_f32(xp + 16));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xp + 20));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vld1q_f32(xp + 24));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xp + 28));
        total += d * vaddvq_f32(acc);
    }
    return total;
}

static void quantize_x_q8_0(const float *x, int K, float *scales, int8_t *qs) {
    int nb = K >> 5;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xp[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
        scales[b] = d;
        int8_t *qp = qs + b * 32;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xp[i] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qp[i] = (int8_t)v;
        }
    }
}

static float dot_q8_0_q8_sdot(const ane_q8_0_block_t *row,
                              const float *x_scales, const int8_t *x_qs, int K) {
    int nb = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        const int8_t *w = row[b].qs;
        const int8_t *x = x_qs + b * 32;
        acc0 = vdotq_s32(acc0, vld1q_s8(w),      vld1q_s8(x));
        acc1 = vdotq_s32(acc1, vld1q_s8(w + 16), vld1q_s8(x + 16));
        total += fp16_to_f32(row[b].d) * x_scales[b] * (float)vaddvq_s32(vaddq_s32(acc0, acc1));
    }
    return total;
}

static float dot_q6_k_f32(const ane_q6_k_block_t *row, const float *x, int K) {
    int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        const ane_q6_k_block_t *blk = &row[b];
        float d = fp16_to_f32(blk->d);
        const uint8_t *ql = blk->ql;
        const uint8_t *qh = blk->qh;
        const int8_t  *sc = blk->scales;
        const float   *xp = x + b * 256;
        float bsum = 0.0f;
        for (int n = 0; n < 256; n += 128) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int l = 0; l < 16; l++) {
                int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s0 += (float)q1 * xp[l +  0];
                s2 += (float)q2 * xp[l + 32];
                s4 += (float)q3 * xp[l + 64];
                s6 += (float)q4 * xp[l + 96];
            }
            for (int l = 16; l < 32; l++) {
                int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s1 += (float)q1 * xp[l +  0];
                s3 += (float)q2 * xp[l + 32];
                s5 += (float)q3 * xp[l + 64];
                s7 += (float)q4 * xp[l + 96];
            }
            bsum += (float)sc[0] * s0 + (float)sc[1] * s1
                  + (float)sc[2] * s2 + (float)sc[3] * s3
                  + (float)sc[4] * s4 + (float)sc[5] * s5
                  + (float)sc[6] * s6 + (float)sc[7] * s7;
            xp += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        total += d * bsum;
    }
    return total;
}

static void run_mv_slice(const mv_job_t *j, int tid, int n_threads) {
    int rows_per = (j->M + n_threads - 1) / n_threads;
    int r0 = tid * rows_per;
    int r1 = r0 + rows_per;
    if (r1 > j->M) r1 = j->M;
    if (r0 >= r1) return;

    int K = j->K;
    if (j->type == GGML_TYPE_Q4_0) {
        const ane_q4_0_block_t *W = (const ane_q4_0_block_t *)j->W;
        int nb = K >> 5;
        for (int r = r0; r < r1; r++) {
            j->y[r] = dot_q4_0_f32(W + (size_t)r * nb, j->x, K);
        }
    } else if (j->type == GGML_TYPE_Q8_0) {
        const ane_q8_0_block_t *W = (const ane_q8_0_block_t *)j->W;
        int nb = K >> 5;
        for (int r = r0; r < r1; r++) {
            j->y[r] = dot_q8_0_q8_sdot(W + (size_t)r * nb, j->x_scales, j->x_qs, K);
        }
    } else if (j->type == GGML_TYPE_Q6_K) {
        const ane_q6_k_block_t *W = (const ane_q6_k_block_t *)j->W;
        int nb = K >> 8;
        for (int r = r0; r < r1; r++) {
            j->y[r] = dot_q6_k_f32(W + (size_t)r * nb, j->x, K);
        }
    } else if (j->type == GGML_TYPE_F32) {
        const float *W = (const float *)j->W;
        for (int r = r0; r < r1; r++) {
            const float *wr = W + (size_t)r * K;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) acc = vfmaq_f32(acc, vld1q_f32(wr + k), vld1q_f32(j->x + k));
            float sum = vaddvq_f32(acc);
            for (; k < K; k++) sum += wr[k] * j->x[k];
            j->y[r] = sum;
        }
    }
}

static void *mv_worker_main(void *arg) {
    mv_warg_t wa = *(mv_warg_t *)arg;
    free(arg);
    mv_pool_t *p = wa.pool;
    int tid = wa.tid;
    int seen = 0;

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(4 + (tid & 3), &set);
    sched_setaffinity(0, sizeof(set), &set);

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->epoch == seen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen = p->epoch;
        mv_job_t job = p->job;
        pthread_mutex_unlock(&p->mu);

        run_mv_slice(&job, tid, p->n_threads);

        pthread_mutex_lock(&p->mu);
        p->active--;
        if (p->active == 0) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void mv_pool_init(mv_pool_t *p, int num_threads) {
    memset(p, 0, sizeof(*p));
    if (num_threads <= 0) num_threads = 4;
    if (num_threads > LFM3_MAX_THREADS) num_threads = LFM3_MAX_THREADS;
    p->n_threads = num_threads;
    p->n_workers = num_threads - 1;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int i = 0; i < p->n_workers; i++) {
        mv_warg_t *wa = (mv_warg_t *)malloc(sizeof(*wa));
        wa->pool = p;
        wa->tid = i + 1;
        pthread_create(&p->threads[i], NULL, mv_worker_main, wa);
    }
}

static void mv_pool_destroy(mv_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_workers; i++) pthread_join(p->threads[i], NULL);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
    pthread_mutex_destroy(&p->mu);
}

static void cpu_matvec(mv_pool_t *p, const gguf_tensor_t *t, const float *x, float *y) {
    int K = (int)t->ne[0];
    int M = (int)t->ne[1];
    float *xs = NULL;
    int8_t *xq = NULL;
    if (t->type == GGML_TYPE_Q8_0) {
        int nb = K >> 5;
        xs = (float *)alloca((size_t)nb * sizeof(float));
        xq = (int8_t *)alloca((size_t)K * sizeof(int8_t));
        quantize_x_q8_0(x, K, xs, xq);
    }
    mv_job_t job = {
        .W = t->data, .type = t->type, .M = M, .K = K,
        .x = x, .x_scales = xs, .x_qs = xq, .y = y,
    };
    if (p->n_workers == 0 || M < 128) {
        run_mv_slice(&job, 0, 1);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->job = job;
    p->active = p->n_workers;
    p->epoch++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    run_mv_slice(&job, 0, p->n_threads);

    pthread_mutex_lock(&p->mu);
    while (p->active > 0) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

/* ---- NEON Vector Ops ---- */

static void rms_norm(const float *x, const float *w, int n, float eps, float *out) {
    float32x4_t vsum = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vsum = vfmaq_f32(vsum, vx, vx);
    }
    float ss = vaddvq_f32(vsum);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void vec_add_inplace(float *dst, const float *b, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(b + i)));
    for (; i < n; i++) dst[i] += b[i];
}

static void swiglu_inplace(float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

static void apply_rope_neox(float *vec, int n_heads, int head_dim, int pos,
                            const float *inv_freq) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; i++) {
            float angle = (float)pos * inv_freq[i];
            float c = cosf(angle);
            float s = sinf(angle);
            float x0 = v[i];
            float x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

static void apply_rope_interleaved(float *vec, int n_heads, int head_dim, int pos,
                                   const float *inv_freq) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; i++) {
            float angle = (float)pos * inv_freq[i];
            float c = cosf(angle);
            float s = sinf(angle);
            float x0 = v[2 * i];
            float x1 = v[2 * i + 1];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

static float dot_f32_f16(const float *a, const uint16_t *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t hb = vld1q_f16((const float16_t *)(b + i));
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vcvt_f32_f16(vget_low_f16(hb)));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vcvt_f32_f16(vget_high_f16(hb)));
    }
    float r = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) r += a[i] * fp16_to_f32(b[i]);
    return r;
}

static void axpy_f16(float *dst, float w, const uint16_t *src, int n) {
    float32x4_t vw = vdupq_n_f32(w);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t hs = vld1q_f16((const float16_t *)(src + i));
        float32x4_t d0 = vfmaq_f32(vld1q_f32(dst + i),     vw, vcvt_f32_f16(vget_low_f16(hs)));
        float32x4_t d1 = vfmaq_f32(vld1q_f32(dst + i + 4), vw, vcvt_f32_f16(vget_high_f16(hs)));
        vst1q_f32(dst + i,     d0);
        vst1q_f32(dst + i + 4, d1);
    }
    for (; i < n; i++) dst[i] += w * fp16_to_f32(src[i]);
}

/* ---- Weights & Model Struct ---- */

typedef struct {
    const gguf_tensor_t *attn_norm;
    const gguf_tensor_t *post_attn_norm;
    const gguf_tensor_t *ffn_norm;
    const gguf_tensor_t *post_ffw_norm;
    const gguf_tensor_t *ffn_gate;
    const gguf_tensor_t *ffn_up;
    const gguf_tensor_t *ffn_down;
    /* Attention layers */
    const gguf_tensor_t *attn_q;
    const gguf_tensor_t *attn_k;
    const gguf_tensor_t *attn_v;
    const gguf_tensor_t *attn_o;
    const gguf_tensor_t *attn_gate;
    const gguf_tensor_t *attn_q_norm;
    const gguf_tensor_t *attn_k_norm;
    /* ShortConv layers */
    const gguf_tensor_t *conv_in;
    const gguf_tensor_t *conv_w;
    const gguf_tensor_t *conv_out;
    /* Per-layer state indices */
    int conv_idx;
    int attn_idx;
} lfm3_layer_w_t;

typedef struct {
    const gguf_tensor_t *attn_norm;
    const gguf_tensor_t *ffn_norm;
    const gguf_tensor_t *attn_q;
    const gguf_tensor_t *attn_k;
    const gguf_tensor_t *attn_v;
    const gguf_tensor_t *attn_o;
    const gguf_tensor_t *attn_q_norm;
    const gguf_tensor_t *attn_k_norm;
    const gguf_tensor_t *ffn_gate;
    const gguf_tensor_t *ffn_up;
    const gguf_tensor_t *ffn_down;
    const gguf_tensor_t *attn_conv_base;
    const gguf_tensor_t *attn_conv_proj;
    const gguf_tensor_t *ffn_conv_base;
    const gguf_tensor_t *ffn_conv_proj;
} draft_layer_w_t;

struct lfm3_model {
    gguf_file_t         *gguf;
    gguf_file_t         *draft_gguf;
    tokenizer_t         *tok;
    lfm3_config_t        cfg;
    lfm3_draft_config_t  dcfg;
    int                  has_draft;
    lfm3_backend_t       backend;
    ane_h13_ctx_t       *ane;
    mv_pool_t            pool;
    int                  max_seq;
    lfm3_stats_t         stats;

    /* Target weights */
    const gguf_tensor_t *token_embd;
    const gguf_tensor_t *output_norm;
    const gguf_tensor_t *rope_freqs;
    lfm3_layer_w_t       layers[LFM3_MAX_LAYERS];
    int                  n_conv_layers;
    int                  n_attn_layers;

    /* Precomputed RoPE inv_freq */
    float *inv_freq_full;
    float *inv_freq_swa;
    float *inv_freq_draft;

    /* Target states */
    uint16_t *k_cache;    /* [n_attn, max_seq, kv_dim] FP16 */
    uint16_t *v_cache;
    float    *conv_state; /* [n_conv, hidden * 6] FP32 */
    float    *taps_hist;  /* [max_seq, n_taps * hidden] FP32 (for DFlash2) */

    /* Target scratch */
    float *h, *xn, *op_out, *tmp;
    float *q, *k, *v, *gate, *bcx, *attn_out, *attn_scores;
    float *ffn_g, *ffn_u;

    /* Draft weights */
    const gguf_tensor_t *d_fc;
    const gguf_tensor_t *d_enc_norm;
    const gguf_tensor_t *d_out_norm;
    const gguf_tensor_t *d_sel_h;
    const gguf_tensor_t *d_sel_pred;
    const gguf_tensor_t *d_sel_succ;
    draft_layer_w_t      dlayers[LFM3_MAX_DRAFT_L];

    /* Draft KV cache (context positions synced from target taps) */
    uint16_t *dk_cache; /* [d_layers, max_seq, kv_dim] FP16 */
    uint16_t *dv_cache;
    int       d_synced_len;
    float    *d_ctx_feat; /* [hidden] */
    float    *d_h;        /* [block_size * hidden] */
    float    *d_x;        /* [block_size * hidden] */
    float    *d_c;        /* [block_size * 2 * 2 * num_groups] */
    float    *d_q;        /* [block_size * q_dim] */
    float    *d_kb;       /* [block_size * kv_dim] */
    float    *d_vb;       /* [block_size * kv_dim] */
    float    *d_aout;     /* [block_size * hidden] */
    float    *d_fg, *d_fu, *d_fo;
    float    *d_scores;   /* [max_seq + block_size] */
    float    *d_logits;   /* [vocab_size] */
    float    *d_hp, *d_pred, *d_succ;

    /* Fused H13G .hwx runtime state (LFM3_BACKEND_HWX) */
    struct {
        ane_hwx_program_t *target[LFM3_MAX_LAYERS];
        int                t_start[LFM3_MAX_LAYERS];
        int                t_end[LFM3_MAX_LAYERS];
        int                n_target;
        ane_hwx_program_t *draft;
        ane_hwx_program_t *head;
        int                batch_size;
        int                ctx_len;
    } hwx;
};

static const gguf_tensor_t *req_tensor(gguf_file_t *f, const char *name) {
    const gguf_tensor_t *t = gguf_find_tensor(f, name);
    if (!t) fprintf(stderr, "lfm3_load: missing tensor '%s'\n", name);
    return t;
}

static void proj_matvec(lfm3_model_t *m, const gguf_tensor_t *t, const float *x, float *y) {
    int K = (int)t->ne[0];
    int M = (int)t->ne[1];
    if (m->backend == LFM3_BACKEND_ANE && m->ane && M >= 256 && K >= 256) {
        ane_weight_type_t wt = ggml_to_ane_type(t->type);
        if (ane_h13_matvec(m->ane, t->data, wt, M, K, x, y) == 0) {
            return;
        }
    }
    cpu_matvec(&m->pool, t, x, y);
}

static void proj_matvec_cpu(lfm3_model_t *m, const gguf_tensor_t *t, const float *x, float *y) {
    cpu_matvec(&m->pool, t, x, y);
}

static int parse_hwx_str(const char *obj, const char *end, const char *key,
                         char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= end) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p || p >= end) return -1;
    p++;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    if (p >= end || *p != '"') return -1;
    p++;
    const char *q = strchr(p, '"');
    if (!q || q > end) return -1;
    size_t len = (size_t)(q - p);
    if (len >= cap) len = cap - 1u;
    memcpy(out, p, len);
    out[len] = '\0';
    return 0;
}

static int parse_hwx_int(const char *obj, const char *end, const char *key, int *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= end) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p || p >= end) return -1;
    p++;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    char *ep = NULL;
    long v = strtol(p, &ep, 10);
    if (ep == p || ep > end) return -1;
    *out = (int)v;
    return 0;
}

static int load_hwx_programs_dir(lfm3_model_t *m, const char *dir) {
    if (!dir || !dir[0]) return -EINVAL;
    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/index.json", dir);
    FILE *fp = fopen(idx_path, "rb");
    if (!fp) return -ENOENT;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return -EINVAL; }
    char *json = (char *)malloc((size_t)sz + 1u);
    if (!json) { fclose(fp); return -ENOMEM; }
    size_t nr = fread(json, 1, (size_t)sz, fp);
    fclose(fp);
    json[nr] = '\0';

    m->hwx.batch_size = 16;
    m->hwx.ctx_len = 512;
    parse_hwx_int(json, json + nr, "batch_size", &m->hwx.batch_size);
    parse_hwx_int(json, json + nr, "ctx_len", &m->hwx.ctx_len);

    const char *progs = strstr(json, "\"programs\"");
    if (!progs) { free(json); return -EINVAL; }
    const char *p = strchr(progs, '{');
    if (!p) { free(json); return -EINVAL; }
    p++;

    while (*p) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) p++;
        if (*p == '}') break;
        if (*p != '"') { p++; continue; }
        const char *kq = strchr(p + 1, '"');
        if (!kq) break;
        char entry_name[128] = {0};
        size_t kl = (size_t)(kq - (p + 1));
        if (kl >= sizeof(entry_name)) kl = sizeof(entry_name) - 1u;
        memcpy(entry_name, p + 1, kl);

        const char *obj = strchr(kq + 1, '{');
        if (!obj) break;
        const char *q = obj + 1;
        int depth = 1;
        while (*q && depth > 0) {
            if (*q == '{') depth++;
            else if (*q == '}') depth--;
            q++;
        }
        const char *end = q;
        p = q;

        char kind[32] = {0}, hwx_path[512] = {0}, status_path[512] = {0};
        if (parse_hwx_str(obj, end, "kind", kind, sizeof(kind)) < 0) continue;
        if (parse_hwx_str(obj, end, "hwx", hwx_path, sizeof(hwx_path)) < 0) continue;
        parse_hwx_str(obj, end, "status", status_path, sizeof(status_path));

        ane_hwx_program_t *prog = ane_hwx_load_with_status(
            hwx_path, status_path[0] ? status_path : NULL, "/dev/accel/accel0");
        if (!prog) {
            fprintf(stderr, "lfm3_hwx: failed to load '%s' (%s)\n", entry_name, hwx_path);
            free(json);
            return -EIO;
        }
        if (strcmp(kind, "target") == 0 && m->hwx.n_target < LFM3_MAX_LAYERS) {
            int s = 0, e = 0;
            parse_hwx_int(obj, end, "start", &s);
            parse_hwx_int(obj, end, "end", &e);
            int idx = m->hwx.n_target++;
            m->hwx.target[idx] = prog;
            m->hwx.t_start[idx] = s;
            m->hwx.t_end[idx] = e;
            fprintf(stderr, "[lfm3-hwx] loaded target chunk %s (L%d..%d, %u TDs, %d tensors)\n",
                    entry_name, s, e - 1, ane_hwx_td_count(prog), ane_hwx_num_tensors(prog));
        } else if (strcmp(kind, "draft") == 0) {
            m->hwx.draft = prog;
            fprintf(stderr, "[lfm3-hwx] loaded draft %s (%u TDs, %d tensors)\n",
                    entry_name, ane_hwx_td_count(prog), ane_hwx_num_tensors(prog));
        } else if (strcmp(kind, "head") == 0) {
            m->hwx.head = prog;
            fprintf(stderr, "[lfm3-hwx] loaded head %s (%u TDs, %d tensors)\n",
                    entry_name, ane_hwx_td_count(prog), ane_hwx_num_tensors(prog));
        } else {
            ane_hwx_free(prog);
        }
    }
    free(json);
    return (m->hwx.n_target > 0) ? 0 : -ENOENT;
}

lfm3_model_t *lfm3_load(const char *target_gguf_path,
                        const char *draft_gguf_path,
                        lfm3_backend_t backend,
                        const char *hwx_programs_dir,
                        int max_seq,
                        int num_threads) {
    gguf_file_t *f = gguf_open(target_gguf_path);
    if (!f) return NULL;

    lfm3_model_t *m = (lfm3_model_t *)calloc(1, sizeof(*m));
    m->gguf = f;
    m->backend = backend;
    m->max_seq = (max_seq > 0) ? max_seq : 1024;
    m->tok = tokenizer_create(f);
    if (!m->tok) { lfm3_free(m); return NULL; }

    lfm3_config_t *c = &m->cfg;
    c->n_layers       = (int)gguf_kv_u64(f, "lfm3.block_count", 24);
    c->hidden         = (int)gguf_kv_u64(f, "lfm3.embedding_length", 2048);
    c->intermediate   = (int)gguf_kv_u64(f, "lfm3.feed_forward_length", 7680);
    c->n_heads        = (int)gguf_kv_u64(f, "lfm3.attention.head_count", 16);
    c->head_dim       = (int)gguf_kv_u64(f, "lfm3.attention.key_length", 128);
    c->vocab_size     = tokenizer_vocab_size(m->tok);
    c->sliding_window = (int)gguf_kv_u64(f, "lfm3.attention.sliding_window", 256);
    c->conv_width     = (int)gguf_kv_u64(f, "lfm3.shortconv.l_cache", 7);
    c->norm_eps       = (float)gguf_kv_f64(f, "lfm3.attention.layer_norm_rms_epsilon", 1e-5);
    c->rope_theta_full = (float)gguf_kv_f64(f, "lfm3.rope.freq_base", 1000000.0);
    c->rope_theta_swa  = (float)gguf_kv_f64(f, "lfm3.rope.freq_base_swa", 10000.0);
    c->bos_id         = (int)gguf_kv_u64(f, "tokenizer.ggml.bos_token_id", 124894);
    c->eos_id         = (int)gguf_kv_u64(f, "tokenizer.ggml.eos_token_id", 124900);
    c->pad_id         = (int)gguf_kv_u64(f, "tokenizer.ggml.padding_token_id", 124893);

    const gguf_kv_t *kv_hkv = gguf_find_kv(f, "lfm3.attention.head_count_kv");
    const gguf_kv_t *kv_swa = gguf_find_kv(f, "lfm3.attention.sliding_window_pattern");
    c->n_kv_heads = 4;
    for (int l = 0; l < c->n_layers; l++) {
        int hkv = 0;
        if (kv_hkv && kv_hkv->type == GGUF_TYPE_ARRAY && l < (int)kv_hkv->v.arr.len) {
            memcpy(&hkv, kv_hkv->v.arr.raw + l * 4, 4);
        }
        c->is_attn[l] = (hkv > 0);
        if (hkv > 0) c->n_kv_heads = hkv;
        int swa = 0;
        if (kv_swa && kv_swa->type == GGUF_TYPE_ARRAY && l < (int)kv_swa->v.arr.len) {
            swa = kv_swa->v.arr.raw[l] ? 1 : 0;
        }
        c->is_swa[l] = swa;
    }

    /* Bind target tensors */
    m->token_embd  = req_tensor(f, "token_embd.weight");
    m->output_norm = req_tensor(f, "output_norm.weight");
    m->rope_freqs  = gguf_find_tensor(f, "rope_freqs.weight");
    if (!m->token_embd || !m->output_norm) { lfm3_free(m); return NULL; }

    char nm[128];
    for (int l = 0; l < c->n_layers; l++) {
        lfm3_layer_w_t *lw = &m->layers[l];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);           lw->attn_norm = req_tensor(f, nm);
        snprintf(nm, sizeof(nm), "blk.%d.post_attention_norm.weight", l); lw->post_attn_norm = req_tensor(f, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);            lw->ffn_norm = req_tensor(f, nm);
        snprintf(nm, sizeof(nm), "blk.%d.post_ffw_norm.weight", l);       lw->post_ffw_norm = req_tensor(f, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);            lw->ffn_gate = req_tensor(f, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);              lw->ffn_up = req_tensor(f, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);            lw->ffn_down = req_tensor(f, nm);
        if (!lw->attn_norm || !lw->post_attn_norm || !lw->ffn_norm || !lw->post_ffw_norm ||
            !lw->ffn_gate || !lw->ffn_up || !lw->ffn_down) { lfm3_free(m); return NULL; }

        if (c->is_attn[l]) {
            lw->attn_idx = m->n_attn_layers++;
            lw->conv_idx = -1;
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);      lw->attn_q = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);      lw->attn_k = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);      lw->attn_v = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l); lw->attn_o = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight", l);   lw->attn_gate = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l); lw->attn_q_norm = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l); lw->attn_k_norm = req_tensor(f, nm);
            if (!lw->attn_q || !lw->attn_k || !lw->attn_v || !lw->attn_o ||
                !lw->attn_gate || !lw->attn_q_norm || !lw->attn_k_norm) { lfm3_free(m); return NULL; }
        } else {
            lw->conv_idx = m->n_conv_layers++;
            lw->attn_idx = -1;
            snprintf(nm, sizeof(nm), "blk.%d.shortconv.in_proj.weight", l);  lw->conv_in = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.shortconv.conv.weight", l);     lw->conv_w = req_tensor(f, nm);
            snprintf(nm, sizeof(nm), "blk.%d.shortconv.out_proj.weight", l); lw->conv_out = req_tensor(f, nm);
            if (!lw->conv_in || !lw->conv_w || !lw->conv_out) { lfm3_free(m); return NULL; }
        }
    }

    /* Precompute RoPE frequencies */
    int half = c->head_dim / 2;
    m->inv_freq_full = (float *)malloc((size_t)half * sizeof(float));
    m->inv_freq_swa  = (float *)malloc((size_t)half * sizeof(float));
    const float *rf = m->rope_freqs ? (const float *)m->rope_freqs->data : NULL;
    for (int i = 0; i < half; i++) {
        float base_full = 1.0f / powf(c->rope_theta_full, (float)(2 * i) / (float)c->head_dim);
        m->inv_freq_full[i] = rf ? (base_full / rf[i]) : (i < half / 2 ? base_full : 0.0f);
        m->inv_freq_swa[i]  = 1.0f / powf(c->rope_theta_swa,  (float)(2 * i) / (float)c->head_dim);
    }

    /* Allocate target state & scratch */
    int kv_dim = c->n_kv_heads * c->head_dim;
    int q_dim  = c->n_heads * c->head_dim;
    m->k_cache    = (uint16_t *)calloc((size_t)m->n_attn_layers * m->max_seq * kv_dim, sizeof(uint16_t));
    m->v_cache    = (uint16_t *)calloc((size_t)m->n_attn_layers * m->max_seq * kv_dim, sizeof(uint16_t));
    m->conv_state = (float *)calloc((size_t)m->n_conv_layers * c->hidden * LFM3_CONV_STATE_LEN, sizeof(float));
    m->h          = (float *)malloc((size_t)c->hidden * sizeof(float));
    m->xn         = (float *)malloc((size_t)c->hidden * sizeof(float));
    m->op_out     = (float *)malloc((size_t)c->hidden * sizeof(float));
    m->tmp        = (float *)malloc((size_t)c->hidden * sizeof(float));
    m->q          = (float *)malloc((size_t)q_dim * sizeof(float));
    m->k          = (float *)malloc((size_t)kv_dim * sizeof(float));
    m->v          = (float *)malloc((size_t)kv_dim * sizeof(float));
    m->gate       = (float *)malloc((size_t)c->n_heads * sizeof(float));
    m->bcx        = (float *)malloc((size_t)c->hidden * 3 * sizeof(float));
    m->attn_out   = (float *)malloc((size_t)q_dim * sizeof(float));
    m->attn_scores = (float *)malloc((size_t)m->max_seq * sizeof(float));
    m->ffn_g      = (float *)malloc((size_t)c->intermediate * sizeof(float));
    m->ffn_u      = (float *)malloc((size_t)c->intermediate * sizeof(float));

    /* Optional DFlash2 draft model */
    if (draft_gguf_path && draft_gguf_path[0]) {
        gguf_file_t *df = gguf_open(draft_gguf_path);
        if (!df) { lfm3_free(m); return NULL; }
        m->draft_gguf = df;
        lfm3_draft_config_t *dc = &m->dcfg;
        dc->n_layers       = (int)gguf_kv_u64(df, "dflash.block_count", 5);
        dc->hidden         = (int)gguf_kv_u64(df, "dflash.embedding_length", 2048);
        dc->intermediate   = (int)gguf_kv_u64(df, "dflash.feed_forward_length", 6144);
        dc->n_heads        = (int)gguf_kv_u64(df, "dflash.attention.head_count", 16);
        dc->n_kv_heads     = (int)gguf_kv_u64(df, "dflash.attention.head_count_kv", 4);
        dc->head_dim       = (int)gguf_kv_u64(df, "dflash.attention.key_length", 128);
        dc->block_size     = (int)gguf_kv_u64(df, "dflash.block_size", 16);
        dc->conv_taps      = (int)gguf_kv_u64(df, "dflash.conv_kernel_size", 2);
        dc->conv_group     = (int)gguf_kv_u64(df, "dflash.conv_group_size", 16);
        dc->selector_rank  = (int)gguf_kv_u64(df, "dflash.selector_rank", 256);
        dc->selector_top_k = (int)gguf_kv_u64(df, "dflash.selector_top_k", 16);
        dc->mask_token_id  = (int)gguf_kv_u64(df, "tokenizer.ggml.mask_token_id", c->pad_id);
        dc->norm_eps       = (float)gguf_kv_f64(df, "dflash.attention.layer_norm_rms_epsilon", 1e-5);
        dc->rope_theta     = (float)gguf_kv_f64(df, "dflash.rope.freq_base", 1000000.0);

        const gguf_kv_t *kv_tl = gguf_find_kv(df, "dflash.target_layers");
        if (kv_tl && kv_tl->type == GGUF_TYPE_ARRAY) {
            dc->n_taps = (int)kv_tl->v.arr.len;
            if (dc->n_taps > LFM3_MAX_TAPS) dc->n_taps = LFM3_MAX_TAPS;
            for (int i = 0; i < dc->n_taps; i++) {
                int32_t v = 0;
                memcpy(&v, kv_tl->v.arr.raw + i * 4, 4);
                /* GGUF stores 1-indexed hidden state indices (0 = embd, l+1 = after blk.l) */
                dc->tap_layers[i] = (v > 0) ? (v - 1) : 0;
            }
        }

        m->d_fc       = req_tensor(df, "fc.weight");
        m->d_enc_norm = req_tensor(df, "enc.output_norm.weight");
        m->d_out_norm = req_tensor(df, "output_norm.weight");
        m->d_sel_h    = req_tensor(df, "selector_hidden.weight");
        m->d_sel_pred = req_tensor(df, "selector_predecessor.weight");
        m->d_sel_succ = req_tensor(df, "selector_successor.weight");
        if (!m->d_fc || !m->d_enc_norm || !m->d_out_norm ||
            !m->d_sel_h || !m->d_sel_pred || !m->d_sel_succ) { lfm3_free(m); return NULL; }

        for (int i = 0; i < dc->n_layers; i++) {
            draft_layer_w_t *dl = &m->dlayers[i];
            snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", i);      dl->attn_norm = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", i);       dl->ffn_norm = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", i);         dl->attn_q = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", i);         dl->attn_k = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", i);         dl->attn_v = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", i);    dl->attn_o = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", i);    dl->attn_q_norm = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", i);    dl->attn_k_norm = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", i);       dl->ffn_gate = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", i);         dl->ffn_up = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", i);       dl->ffn_down = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_conv_base", i);        dl->attn_conv_base = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_conv_proj.weight", i); dl->attn_conv_proj = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_conv_base", i);         dl->ffn_conv_base = req_tensor(df, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_conv_proj.weight", i);  dl->ffn_conv_proj = req_tensor(df, nm);
            if (!dl->attn_norm || !dl->ffn_norm || !dl->attn_q || !dl->attn_k || !dl->attn_v ||
                !dl->attn_o || !dl->attn_q_norm || !dl->attn_k_norm || !dl->ffn_gate ||
                !dl->ffn_up || !dl->ffn_down || !dl->attn_conv_base || !dl->attn_conv_proj ||
                !dl->ffn_conv_base || !dl->ffn_conv_proj) { lfm3_free(m); return NULL; }
        }

        int d_half = dc->head_dim / 2;
        m->inv_freq_draft = (float *)malloc((size_t)d_half * sizeof(float));
        for (int i = 0; i < d_half; i++) {
            m->inv_freq_draft[i] = 1.0f / powf(dc->rope_theta, (float)(2 * i) / (float)dc->head_dim);
        }

        int d_ng = dc->hidden / dc->conv_group;
        int d_kv = dc->n_kv_heads * dc->head_dim;
        int B = dc->block_size;
        m->taps_hist  = (float *)calloc((size_t)m->max_seq * dc->n_taps * c->hidden, sizeof(float));
        m->dk_cache   = (uint16_t *)calloc((size_t)dc->n_layers * m->max_seq * d_kv, sizeof(uint16_t));
        m->dv_cache   = (uint16_t *)calloc((size_t)dc->n_layers * m->max_seq * d_kv, sizeof(uint16_t));
        m->d_ctx_feat = (float *)malloc((size_t)dc->hidden * sizeof(float));
        m->d_h        = (float *)malloc((size_t)B * dc->hidden * sizeof(float));
        m->d_x        = (float *)malloc((size_t)B * dc->hidden * sizeof(float));
        m->d_c        = (float *)malloc((size_t)B * 2 * dc->conv_taps * d_ng * sizeof(float));
        m->d_q        = (float *)malloc((size_t)B * dc->n_heads * dc->head_dim * sizeof(float));
        m->d_kb       = (float *)malloc((size_t)B * d_kv * sizeof(float));
        m->d_vb       = (float *)malloc((size_t)B * d_kv * sizeof(float));
        m->d_aout     = (float *)malloc((size_t)B * dc->hidden * sizeof(float));
        m->d_fg       = (float *)malloc((size_t)dc->intermediate * sizeof(float));
        m->d_fu       = (float *)malloc((size_t)dc->intermediate * sizeof(float));
        m->d_fo       = (float *)malloc((size_t)dc->hidden * sizeof(float));
        m->d_scores   = (float *)malloc((size_t)(m->max_seq + B) * sizeof(float));
        m->d_logits   = (float *)malloc((size_t)c->vocab_size * sizeof(float));
        m->d_hp       = (float *)malloc((size_t)dc->selector_rank * sizeof(float));
        m->d_pred     = (float *)malloc((size_t)dc->selector_rank * sizeof(float));
        m->d_succ     = (float *)malloc((size_t)dc->selector_rank * sizeof(float));
        m->has_draft  = 1;
    }

    mv_pool_init(&m->pool, num_threads);
    if (backend == LFM3_BACKEND_ANE) {
        m->ane = ane_h13_create("/dev/accel/accel0", 36, num_threads);
        if (!m->ane) {
            fprintf(stderr, "lfm3_load: failed to open /dev/accel/accel0\n");
            lfm3_free(m);
            return NULL;
        }
    } else if (backend == LFM3_BACKEND_HWX) {
        const char *pdir = hwx_programs_dir ? hwx_programs_dir : "build/lfm3_programs";
        int rc = load_hwx_programs_dir(m, pdir);
        if (rc < 0) {
            fprintf(stderr,
                    "lfm3_load: could not load H13G .hwx programs from '%s' (err=%d).\n"
                    "  Compile the weight-free template kit once on macOS (see hwx-kit/MACOS_BUILD_LFM3.md):\n"
                    "    python3 hwx-kit/macos_compile_lfm3_dflash2.py --low-disk --out ./lfm3_h13_kit\n"
                    "    python3 hwx-kit/reconstruct_lfm3_kit.py ./lfm3_h13_kit/kit --out %s\n",
                    pdir, rc, pdir);
            lfm3_free(m);
            return NULL;
        }
    }
    return m;
}

void lfm3_free(lfm3_model_t *m) {
    if (!m) return;
    for (int i = 0; i < m->hwx.n_target; i++) {
        if (m->hwx.target[i]) ane_hwx_free(m->hwx.target[i]);
    }
    if (m->hwx.draft) ane_hwx_free(m->hwx.draft);
    if (m->hwx.head)  ane_hwx_free(m->hwx.head);
    if (m->ane) ane_h13_destroy(m->ane);
    if (m->pool.n_threads > 0) mv_pool_destroy(&m->pool);
    free(m->inv_freq_full);
    free(m->inv_freq_swa);
    free(m->inv_freq_draft);
    free(m->k_cache);
    free(m->v_cache);
    free(m->conv_state);
    free(m->taps_hist);
    free(m->h); free(m->xn); free(m->op_out); free(m->tmp);
    free(m->q); free(m->k); free(m->v); free(m->gate); free(m->bcx);
    free(m->attn_out); free(m->attn_scores); free(m->ffn_g); free(m->ffn_u);
    free(m->dk_cache); free(m->dv_cache);
    free(m->d_ctx_feat); free(m->d_h); free(m->d_x); free(m->d_c);
    free(m->d_q); free(m->d_kb); free(m->d_vb); free(m->d_aout);
    free(m->d_fg); free(m->d_fu); free(m->d_fo); free(m->d_scores);
    free(m->d_logits); free(m->d_hp); free(m->d_pred); free(m->d_succ);
    if (m->tok) tokenizer_destroy(m->tok);
    if (m->draft_gguf) gguf_close(m->draft_gguf);
    if (m->gguf) gguf_close(m->gguf);
    free(m);
}

void lfm3_reset_state(lfm3_model_t *m) {
    if (!m) return;
    size_t kv_dim = (size_t)m->cfg.n_kv_heads * m->cfg.head_dim;
    memset(m->k_cache, 0, (size_t)m->n_attn_layers * m->max_seq * kv_dim * sizeof(uint16_t));
    memset(m->v_cache, 0, (size_t)m->n_attn_layers * m->max_seq * kv_dim * sizeof(uint16_t));
    memset(m->conv_state, 0, (size_t)m->n_conv_layers * m->cfg.hidden * LFM3_CONV_STATE_LEN * sizeof(float));
    m->d_synced_len = 0;
    if (m->has_draft) {
        size_t d_kv = (size_t)m->dcfg.n_kv_heads * m->dcfg.head_dim;
        memset(m->dk_cache, 0, (size_t)m->dcfg.n_layers * m->max_seq * d_kv * sizeof(uint16_t));
        memset(m->dv_cache, 0, (size_t)m->dcfg.n_layers * m->max_seq * d_kv * sizeof(uint16_t));
    }
}

const lfm3_config_t       *lfm3_config(const lfm3_model_t *m)       { return &m->cfg; }
const lfm3_draft_config_t *lfm3_draft_config(const lfm3_model_t *m) { return &m->dcfg; }
const tokenizer_t         *lfm3_tokenizer(const lfm3_model_t *m)    { return m->tok; }
int                        lfm3_has_draft(const lfm3_model_t *m)    { return m ? m->has_draft : 0; }
lfm3_backend_t             lfm3_backend(const lfm3_model_t *m)      { return m->backend; }
void                       lfm3_reset_stats(lfm3_model_t *m)        { memset(&m->stats, 0, sizeof(m->stats)); }
lfm3_stats_t               lfm3_get_stats(const lfm3_model_t *m)    { return m->stats; }

void lfm3_snapshot_conv(const lfm3_model_t *m, float *dst) {
    memcpy(dst, m->conv_state,
           (size_t)m->n_conv_layers * m->cfg.hidden * LFM3_CONV_STATE_LEN * sizeof(float));
}

void lfm3_restore_conv(lfm3_model_t *m, const float *src) {
    memcpy(m->conv_state, src,
           (size_t)m->n_conv_layers * m->cfg.hidden * LFM3_CONV_STATE_LEN * sizeof(float));
}

static void embed_token(const lfm3_model_t *m, int32_t token_id, float *dst) {
    int H = m->cfg.hidden;
    if (token_id < 0 || token_id >= m->cfg.vocab_size) token_id = 0;
    size_t rb = ggml_row_bytes(m->token_embd->type, H);
    ggml_dequant_row_f32((const uint8_t *)m->token_embd->data + (size_t)token_id * rb,
                         m->token_embd->type, H, dst);
}

int lfm3_forward_token(lfm3_model_t *m, int32_t token_id, int pos, float *logits_out) {
    if (!m || pos < 0 || pos >= m->max_seq) return -EINVAL;
    const lfm3_config_t *c = &m->cfg;
    const int H = c->hidden;
    const int HD = c->head_dim;
    const int HQ = c->n_heads;
    const int HKV = c->n_kv_heads;
    const int kv_dim = HKV * HD;
    const int rep = HQ / HKV;
    const float scale = 1.0f / sqrtf((float)HD);

    embed_token(m, token_id, m->h);

    for (int l = 0; l < c->n_layers; l++) {
        const lfm3_layer_w_t *lw = &m->layers[l];
        rms_norm(m->h, (const float *)lw->attn_norm->data, H, c->norm_eps, m->xn);

        if (c->is_attn[l]) {
            proj_matvec(m, lw->attn_q, m->xn, m->q);
            proj_matvec(m, lw->attn_k, m->xn, m->k);
            proj_matvec(m, lw->attn_v, m->xn, m->v);
            proj_matvec_cpu(m, lw->attn_gate, m->xn, m->gate); /* M=16 tiny */

            const float *qn = (const float *)lw->attn_q_norm->data;
            const float *kn = (const float *)lw->attn_k_norm->data;
            for (int h = 0; h < HQ; h++)  rms_norm(m->q + h * HD, qn, HD, c->norm_eps, m->q + h * HD);
            for (int h = 0; h < HKV; h++) rms_norm(m->k + h * HD, kn, HD, c->norm_eps, m->k + h * HD);

            const float *ifreq = c->is_swa[l] ? m->inv_freq_swa : m->inv_freq_full;
            apply_rope_neox(m->q, HQ, HD, pos, ifreq);
            apply_rope_neox(m->k, HKV, HD, pos, ifreq);

            /* Store K, V in FP16 cache */
            uint16_t *kc = m->k_cache + (size_t)lw->attn_idx * m->max_seq * kv_dim;
            uint16_t *vc = m->v_cache + (size_t)lw->attn_idx * m->max_seq * kv_dim;
            uint16_t *kp = kc + (size_t)pos * kv_dim;
            uint16_t *vp = vc + (size_t)pos * kv_dim;
            for (int i = 0; i < kv_dim; i++) {
                kp[i] = f32_to_fp16(m->k[i]);
                vp[i] = f32_to_fp16(m->v[i]);
            }

            int start = 0;
            if (c->is_swa[l] && pos + 1 > c->sliding_window) {
                start = pos + 1 - c->sliding_window;
            }
            for (int h = 0; h < HQ; h++) {
                int kh = h / rep;
                const float *qh = m->q + h * HD;
                float max_s = -1e30f;
                for (int p = start; p <= pos; p++) {
                    float s = dot_f32_f16(qh, kc + (size_t)p * kv_dim + kh * HD, HD) * scale;
                    m->attn_scores[p - start] = s;
                    if (s > max_s) max_s = s;
                }
                int len = pos - start + 1;
                float sum = 0.0f;
                for (int i = 0; i < len; i++) {
                    float e = expf(m->attn_scores[i] - max_s);
                    m->attn_scores[i] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                float *oh = m->attn_out + h * HD;
                memset(oh, 0, (size_t)HD * sizeof(float));
                for (int i = 0; i < len; i++) {
                    axpy_f16(oh, m->attn_scores[i] * inv, vc + (size_t)(start + i) * kv_dim + kh * HD, HD);
                }
                /* Per-head sigmoid output gate */
                float g = 1.0f / (1.0f + expf(-m->gate[h]));
                for (int d = 0; d < HD; d++) oh[d] *= g;
            }
            proj_matvec(m, lw->attn_o, m->attn_out, m->op_out);
        } else {
            /* ShortConv L=7: in_proj -> (B, C, x), gated = B*x, causal depthwise conv, y = C*conv_out, out_proj */
            proj_matvec(m, lw->conv_in, m->xn, m->bcx);
            const float *B = m->bcx;
            const float *C = m->bcx + H;
            const float *X = m->bcx + 2 * H;
            const float *cw = (const float *)lw->conv_w->data;
            float *st = m->conv_state + (size_t)lw->conv_idx * H * LFM3_CONV_STATE_LEN;
            float *y  = m->tmp;
            for (int ch = 0; ch < H; ch++) {
                float gated = B[ch] * X[ch];
                const float *w = cw + ch * 7;
                float *s = st + ch * 6;
                float acc = s[0] * w[0] + s[1] * w[1] + s[2] * w[2]
                          + s[3] * w[3] + s[4] * w[4] + s[5] * w[5] + gated * w[6];
                s[0] = s[1]; s[1] = s[2]; s[2] = s[3];
                s[3] = s[4]; s[4] = s[5]; s[5] = gated;
                y[ch] = C[ch] * acc;
            }
            proj_matvec(m, lw->conv_out, y, m->op_out);
        }

        /* Sandwich post-operator norm + residual */
        rms_norm(m->op_out, (const float *)lw->post_attn_norm->data, H, c->norm_eps, m->tmp);
        vec_add_inplace(m->h, m->tmp, H);

        /* SwiGLU FFN + sandwich post-ffn norm + residual */
        rms_norm(m->h, (const float *)lw->ffn_norm->data, H, c->norm_eps, m->xn);
        proj_matvec(m, lw->ffn_gate, m->xn, m->ffn_g);
        proj_matvec(m, lw->ffn_up,   m->xn, m->ffn_u);
        swiglu_inplace(m->ffn_g, m->ffn_u, c->intermediate);
        proj_matvec(m, lw->ffn_down, m->ffn_g, m->op_out);
        rms_norm(m->op_out, (const float *)lw->post_ffw_norm->data, H, c->norm_eps, m->tmp);
        vec_add_inplace(m->h, m->tmp, H);

        /* Capture DFlash2 target hidden state taps */
        if (m->has_draft) {
            for (int ti = 0; ti < m->dcfg.n_taps; ti++) {
                if (m->dcfg.tap_layers[ti] == l) {
                    float *dst = m->taps_hist + ((size_t)pos * m->dcfg.n_taps + ti) * H;
                    memcpy(dst, m->h, (size_t)H * sizeof(float));
                }
            }
        }
    }

    if (logits_out) {
        rms_norm(m->h, (const float *)m->output_norm->data, H, c->norm_eps, m->xn);
        proj_matvec(m, m->token_embd, m->xn, logits_out);
    }
    return 0;
}

/* ---- DFlash2 Drafter ---- */

static void dflash_grouped_conv(const float *x, int B, int H, int taps, int group_size,
                                const float *base_kernel, const float *delta,
                                int side, float *out) {
    /* base_kernel: [2, taps, H], delta: [B, 2, taps, NG] */
    int NG = H / group_size;
    const float *bk0 = base_kernel + (size_t)side * taps * H;
    const float *bk1 = bk0 + H;
    for (int t = 0; t < B; t++) {
        const float *dt = delta + ((size_t)t * 2 + side) * taps * NG;
        const float *d0 = dt;
        const float *d1 = dt + NG;
        const float *xt = x + (size_t)t * H;
        const float *xp = (t > 0) ? (x + (size_t)(t - 1) * H) : NULL;
        float *ot = out + (size_t)t * H;
        for (int g = 0; g < NG; g++) {
            float dv0 = d0[g];
            float dv1 = d1[g];
            int base_c = g * group_size;
            for (int k = 0; k < group_size; k++) {
                int c = base_c + k;
                float val = (bk0[c] + dv0) * xt[c];
                if (xp) val += (bk1[c] + dv1) * xp[c];
                ot[c] = val;
            }
        }
    }
}

void lfm3_draft_sync_pos(lfm3_model_t *m, int pos) {
    if (!m->has_draft || pos < 0 || pos >= m->max_seq) return;
    const lfm3_draft_config_t *dc = &m->dcfg;
    const int H = dc->hidden;
    const int HD = dc->head_dim;
    const int HKV = dc->n_kv_heads;
    const int d_kv = HKV * HD;

    const float *taps_row = m->taps_hist + (size_t)pos * dc->n_taps * H;
    cpu_matvec(&m->pool, m->d_fc, taps_row, m->d_aout);
    rms_norm(m->d_aout, (const float *)m->d_enc_norm->data, H, dc->norm_eps, m->d_ctx_feat);

    for (int l = 0; l < dc->n_layers; l++) {
        const draft_layer_w_t *dl = &m->dlayers[l];
        cpu_matvec(&m->pool, dl->attn_k, m->d_ctx_feat, m->d_kb);
        cpu_matvec(&m->pool, dl->attn_v, m->d_ctx_feat, m->d_vb);
        const float *kn = (const float *)dl->attn_k_norm->data;
        for (int h = 0; h < HKV; h++) rms_norm(m->d_kb + h * HD, kn, HD, dc->norm_eps, m->d_kb + h * HD);
        apply_rope_interleaved(m->d_kb, HKV, HD, pos, m->inv_freq_draft);

        uint16_t *kp = m->dk_cache + ((size_t)l * m->max_seq + pos) * d_kv;
        uint16_t *vp = m->dv_cache + ((size_t)l * m->max_seq + pos) * d_kv;
        for (int i = 0; i < d_kv; i++) {
            kp[i] = f32_to_fp16(m->d_kb[i]);
            vp[i] = f32_to_fp16(m->d_vb[i]);
        }
    }
    if (pos + 1 > m->d_synced_len) m->d_synced_len = pos + 1;
}

int lfm3_draft_block(lfm3_model_t *m,
                     int32_t anchor_id,
                     int anchor_pos,
                     int n_draft,
                     int32_t *out_tokens) {
    if (!m->has_draft || anchor_pos < 0) return -EINVAL;
    const lfm3_draft_config_t *dc = &m->dcfg;
    const int B = dc->block_size;
    if (n_draft > B - 1) n_draft = B - 1;
    if (n_draft <= 0) return 0;

    /* Ensure all context positions 0..anchor_pos are cached in draft KV */
    for (int p = m->d_synced_len; p <= anchor_pos; p++) {
        lfm3_draft_sync_pos(m, p);
    }

    const int H = dc->hidden;
    const int HD = dc->head_dim;
    const int HQ = dc->n_heads;
    const int HKV = dc->n_kv_heads;
    const int d_kv = HKV * HD;
    const int rep = HQ / HKV;
    const int NG = H / dc->conv_group;
    const float scale = 1.0f / sqrtf((float)HD);
    const int ctx_len = anchor_pos + 1;

    /* Initialize block: pos 0 = anchor token, pos 1..B-1 = mask token */
    embed_token(m, anchor_id, m->d_h);
    embed_token(m, dc->mask_token_id, m->d_x);
    for (int b = 1; b < B; b++) {
        memcpy(m->d_h + (size_t)b * H, m->d_x, (size_t)H * sizeof(float));
    }

    for (int l = 0; l < dc->n_layers; l++) {
        const draft_layer_w_t *dl = &m->dlayers[l];
        for (int b = 0; b < B; b++) {
            rms_norm(m->d_h + (size_t)b * H, (const float *)dl->attn_norm->data, H, dc->norm_eps,
                     m->d_x + (size_t)b * H);
            cpu_matvec(&m->pool, dl->attn_conv_proj, m->d_x + (size_t)b * H,
                       m->d_c + (size_t)b * 2 * dc->conv_taps * NG);
        }
        dflash_grouped_conv(m->d_x, B, H, dc->conv_taps, dc->conv_group,
                            (const float *)dl->attn_conv_base->data, m->d_c, 0, m->d_aout);

        const float *qn = (const float *)dl->attn_q_norm->data;
        const float *kn = (const float *)dl->attn_k_norm->data;
        for (int b = 0; b < B; b++) {
            float *ab = m->d_aout + (size_t)b * H;
            float *qb = m->d_q + (size_t)b * HQ * HD;
            float *kb = m->d_kb + (size_t)b * d_kv;
            float *vb = m->d_vb + (size_t)b * d_kv;
            cpu_matvec(&m->pool, dl->attn_q, ab, qb);
            cpu_matvec(&m->pool, dl->attn_k, ab, kb);
            cpu_matvec(&m->pool, dl->attn_v, ab, vb);
            for (int h = 0; h < HQ; h++)  rms_norm(qb + h * HD, qn, HD, dc->norm_eps, qb + h * HD);
            for (int h = 0; h < HKV; h++) rms_norm(kb + h * HD, kn, HD, dc->norm_eps, kb + h * HD);
            apply_rope_interleaved(qb, HQ, HD, anchor_pos + b, m->inv_freq_draft);
            apply_rope_interleaved(kb, HKV, HD, anchor_pos + b, m->inv_freq_draft);
        }

        const uint16_t *dkc = m->dk_cache + (size_t)l * m->max_seq * d_kv;
        const uint16_t *dvc = m->dv_cache + (size_t)l * m->max_seq * d_kv;
        int total_k = ctx_len + B;
        for (int b = 0; b < B; b++) {
            float *qb = m->d_q + (size_t)b * HQ * HD;
            float *ob = m->d_x + (size_t)b * H;
            for (int h = 0; h < HQ; h++) {
                int kh = h / rep;
                const float *qh = qb + h * HD;
                float max_s = -1e30f;
                for (int p = 0; p < ctx_len; p++) {
                    float s = dot_f32_f16(qh, dkc + (size_t)p * d_kv + kh * HD, HD) * scale;
                    m->d_scores[p] = s;
                    if (s > max_s) max_s = s;
                }
                for (int jb = 0; jb < B; jb++) {
                    const float *kb = m->d_kb + (size_t)jb * d_kv + kh * HD;
                    float s = 0.0f;
                    for (int d = 0; d < HD; d++) s += qh[d] * kb[d];
                    s *= scale;
                    m->d_scores[ctx_len + jb] = s;
                    if (s > max_s) max_s = s;
                }
                float sum = 0.0f;
                for (int i = 0; i < total_k; i++) {
                    float e = expf(m->d_scores[i] - max_s);
                    m->d_scores[i] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                float *oh = ob + h * HD;
                memset(oh, 0, (size_t)HD * sizeof(float));
                for (int p = 0; p < ctx_len; p++) {
                    axpy_f16(oh, m->d_scores[p] * inv, dvc + (size_t)p * d_kv + kh * HD, HD);
                }
                for (int jb = 0; jb < B; jb++) {
                    const float *vb = m->d_vb + (size_t)jb * d_kv + kh * HD;
                    float w = m->d_scores[ctx_len + jb] * inv;
                    for (int d = 0; d < HD; d++) oh[d] += w * vb[d];
                }
            }
            cpu_matvec(&m->pool, dl->attn_o, ob, m->d_aout + (size_t)b * H);
        }
        dflash_grouped_conv(m->d_aout, B, H, dc->conv_taps, dc->conv_group,
                            (const float *)dl->attn_conv_base->data, m->d_c, 1, m->d_x);
        vec_add_inplace(m->d_h, m->d_x, B * H);

        /* MLP with grouped conv */
        for (int b = 0; b < B; b++) {
            rms_norm(m->d_h + (size_t)b * H, (const float *)dl->ffn_norm->data, H, dc->norm_eps,
                     m->d_x + (size_t)b * H);
            cpu_matvec(&m->pool, dl->ffn_conv_proj, m->d_x + (size_t)b * H,
                       m->d_c + (size_t)b * 2 * dc->conv_taps * NG);
        }
        dflash_grouped_conv(m->d_x, B, H, dc->conv_taps, dc->conv_group,
                            (const float *)dl->ffn_conv_base->data, m->d_c, 0, m->d_aout);
        for (int b = 0; b < B; b++) {
            float *ab = m->d_aout + (size_t)b * H;
            cpu_matvec(&m->pool, dl->ffn_gate, ab, m->d_fg);
            cpu_matvec(&m->pool, dl->ffn_up,   ab, m->d_fu);
            swiglu_inplace(m->d_fg, m->d_fu, dc->intermediate);
            cpu_matvec(&m->pool, dl->ffn_down, m->d_fg, m->d_x + (size_t)b * H);
        }
        dflash_grouped_conv(m->d_x, B, H, dc->conv_taps, dc->conv_group,
                            (const float *)dl->ffn_conv_base->data, m->d_c, 1, m->d_aout);
        vec_add_inplace(m->d_h, m->d_aout, B * H);
    }

    /* CandidateSelector greedy chain over draft positions 1..n_draft */
    int32_t prev_id = anchor_id;
    int R = dc->selector_rank;
    int K = dc->selector_top_k;
    if (K > LFM3_MAX_TOP_K) K = LFM3_MAX_TOP_K;
    size_t sel_rb = ggml_row_bytes(m->d_sel_pred->type, R);

    for (int step = 0; step < n_draft; step++) {
        rms_norm(m->d_h + (size_t)(step + 1) * H, (const float *)m->d_out_norm->data,
                 H, dc->norm_eps, m->d_x);
        /* Unary logits via tied Q6_K lm_head */
        cpu_matvec(&m->pool, m->token_embd, m->d_x, m->d_logits);

        /* Find top-K candidates by unary logit */
        int32_t top_ids[LFM3_MAX_TOP_K];
        float   top_vals[LFM3_MAX_TOP_K];
        for (int k = 0; k < K; k++) { top_ids[k] = 0; top_vals[k] = -1e30f; }
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float val = m->d_logits[v];
            if (val > top_vals[K - 1]) {
                int pos_i = K - 1;
                while (pos_i > 0 && val > top_vals[pos_i - 1]) {
                    top_vals[pos_i] = top_vals[pos_i - 1];
                    top_ids[pos_i]  = top_ids[pos_i - 1];
                    pos_i--;
                }
                top_vals[pos_i] = val;
                top_ids[pos_i]  = v;
            }
        }

        /* Rank-256 bilinear transition bonus */
        cpu_matvec(&m->pool, m->d_sel_h, m->d_x, m->d_hp);
        ggml_dequant_row_f32((const uint8_t *)m->d_sel_pred->data + (size_t)prev_id * sel_rb,
                             m->d_sel_pred->type, R, m->d_pred);
        for (int r = 0; r < R; r++) m->d_pred[r] *= m->d_hp[r];

        int32_t best_id = top_ids[0];
        float best_score = -1e30f;
        for (int k = 0; k < K; k++) {
            int32_t cid = top_ids[k];
            ggml_dequant_row_f32((const uint8_t *)m->d_sel_succ->data + (size_t)cid * sel_rb,
                                 m->d_sel_succ->type, R, m->d_succ);
            float bonus = 0.0f;
            for (int r = 0; r < R; r++) bonus += m->d_pred[r] * m->d_succ[r];
            float score = top_vals[k] + bonus;
            if (score > best_score) {
                best_score = score;
                best_id = cid;
            }
        }
        out_tokens[step] = best_id;
        prev_id = best_id;
    }
    return n_draft;
}

int lfm3_verify_draft(lfm3_model_t *m,
                      int anchor_pos,
                      const float *anchor_logits,
                      const int32_t *draft_tokens,
                      int n_draft,
                      int32_t *accepted_tokens,
                      float *next_logits) {
    /* Exact lossless greedy speculative verification (sequential path matches AR bit-for-bit;
     * lfm3_snapshot_conv / lfm3_restore_conv are ready for batched tree-verify on HWX). */
    int32_t target_next = lfm3_argmax(anchor_logits, m->cfg.vocab_size);
    int n_acc = 0;

    for (int i = 0; i < n_draft; i++) {
        accepted_tokens[n_acc++] = target_next;
        if (target_next != draft_tokens[i] || target_next == m->cfg.eos_id) {
            lfm3_forward_token(m, target_next, anchor_pos + n_acc, next_logits);
            lfm3_draft_sync_pos(m, anchor_pos + n_acc);
            return n_acc;
        }
        lfm3_forward_token(m, draft_tokens[i], anchor_pos + 1 + i, next_logits);
        lfm3_draft_sync_pos(m, anchor_pos + 1 + i);
        target_next = lfm3_argmax(next_logits, m->cfg.vocab_size);
    }

    /* All n_draft tokens accepted! Commit bonus target token too. */
    accepted_tokens[n_acc++] = target_next;
    lfm3_forward_token(m, target_next, anchor_pos + n_acc, next_logits);
    lfm3_draft_sync_pos(m, anchor_pos + n_acc);
    return n_acc;
}

int32_t lfm3_argmax(const float *x, int n) {
    int32_t best = 0;
    float bv = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

float lfm3_cosine(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    double den = sqrt(na * nb);
    return den > 0.0 ? (float)(dot / den) : 0.0f;
}
