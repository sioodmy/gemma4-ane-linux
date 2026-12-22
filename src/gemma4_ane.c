#define _GNU_SOURCE
#include "gemma4_ane.h"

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

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static ane_weight_type_t ggml_to_ane_type(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F16:  return ANE_WT_F16;
        case GGML_TYPE_F32:  return ANE_WT_F32;
        case GGML_TYPE_BF16: return ANE_WT_BF16;
        case GGML_TYPE_Q4_0: return ANE_WT_Q4_0;
        case GGML_TYPE_Q8_0: return ANE_WT_Q8_0;
        default:             return ANE_WT_F32;
    }
}

/* ---- NEON-vectorized CPU Math Kernels ---- */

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
    if (w) {
        for (; i + 4 <= n; i += 4) {
            float32x4_t vx = vld1q_f32(x + i);
            float32x4_t vw = vld1q_f32(w + i);
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
        }
        for (; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (; i + 4 <= n; i += 4) {
            float32x4_t vx = vld1q_f32(x + i);
            vst1q_f32(out + i, vmulq_f32(vx, vinv));
        }
        for (; i < n; i++) out[i] = x[i] * inv;
    }
}

static inline float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f; /* sqrt(2 / pi) */
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x3)));
}

static void geglu_inplace(float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) {
        gate[i] = gelu_tanh_scalar(gate[i]) * up[i];
    }
}

static void vec_add(float *dst, const float *a, const float *b, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; i++) dst[i] = a[i] + b[i];
}

static void vec_scale(float *x, float s, int n) {
    float32x4_t vs = vdupq_n_f32(s);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
    }
    for (; i < n; i++) x[i] *= s;
}

static float dot_f32_f16(const float *a, const uint16_t *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t hb = vld1q_f16((const float16_t *)(b + i));
        float32x4_t fb0 = vcvt_f32_f16(vget_low_f16(hb));
        float32x4_t fb1 = vcvt_f32_f16(vget_high_f16(hb));
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     fb0);
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), fb1);
    }
    float res = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) res += a[i] * fp16_to_f32(b[i]);
    return res;
}

static void axpy_f16(float *dst, float w, const uint16_t *src, int n) {
    float32x4_t vw = vdupq_n_f32(w);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t hs = vld1q_f16((const float16_t *)(src + i));
        float32x4_t d0 = vld1q_f32(dst + i);
        float32x4_t d1 = vld1q_f32(dst + i + 4);
        d0 = vfmaq_f32(d0, vw, vcvt_f32_f16(vget_low_f16(hs)));
        d1 = vfmaq_f32(d1, vw, vcvt_f32_f16(vget_high_f16(hs)));
        vst1q_f32(dst + i,     d0);
        vst1q_f32(dst + i + 4, d1);
    }
    for (; i < n; i++) dst[i] += w * fp16_to_f32(src[i]);
}

/* ---- Fast Multi-Threaded NEON CPU Matvec (for CPU ref & optional hybrid lm_head) ---- */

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

/* Fast quantized Q8_0 x Q8_0 dot product using ARMv8.2 SDOT (vdotq_s32)! */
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
        int32_t isum = vaddvq_s32(vaddq_s32(acc0, acc1));
        total += fp16_to_f32(row[b].d) * x_scales[b] * (float)isum;
    }
    return total;
}

typedef struct {
    const void  *W;
    ggml_type_t  type;
    int          M;
    int          K;
    const float *x;
    const float *x_scales;
    const int8_t *x_qs;
    float       *y;
} cpu_mv_job_t;

typedef struct {
    const cpu_mv_job_t *job;
    int r0, r1;
} cpu_mv_slice_t;

static void *cpu_mv_worker(void *arg) {
    cpu_mv_slice_t *s = (cpu_mv_slice_t *)arg;
    const cpu_mv_job_t *j = s->job;
    int K = j->K;
    if (j->type == GGML_TYPE_Q4_0) {
        const ane_q4_0_block_t *W = (const ane_q4_0_block_t *)j->W;
        int nb = K >> 5;
        for (int r = s->r0; r < s->r1; r++) {
            j->y[r] = dot_q4_0_f32(W + (size_t)r * nb, j->x, K);
        }
    } else if (j->type == GGML_TYPE_Q8_0) {
        const ane_q8_0_block_t *W = (const ane_q8_0_block_t *)j->W;
        int nb = K >> 5;
        for (int r = s->r0; r < s->r1; r++) {
            j->y[r] = dot_q8_0_q8_sdot(W + (size_t)r * nb, j->x_scales, j->x_qs, K);
        }
    } else if (j->type == GGML_TYPE_BF16) {
        const uint16_t *W = (const uint16_t *)j->W;
        for (int r = s->r0; r < s->r1; r++) {
            const uint16_t *row = W + (size_t)r * K;
            float sum = 0.0f;
            for (int c = 0; c < K; c++) sum += bf16_to_f32(row[c]) * j->x[c];
            j->y[r] = sum;
        }
    } else if (j->type == GGML_TYPE_F16) {
        const uint16_t *W = (const uint16_t *)j->W;
        for (int r = s->r0; r < s->r1; r++) {
            j->y[r] = dot_f32_f16(j->x, W + (size_t)r * K, K);
        }
    } else if (j->type == GGML_TYPE_F32) {
        const float *W = (const float *)j->W;
        for (int r = s->r0; r < s->r1; r++) {
            const float *row = W + (size_t)r * K;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int c = 0;
            for (; c + 4 <= K; c += 4) acc = vfmaq_f32(acc, vld1q_f32(row + c), vld1q_f32(j->x + c));
            float sum = vaddvq_f32(acc);
            for (; c < K; c++) sum += row[c] * j->x[c];
            j->y[r] = sum;
        }
    }
    return NULL;
}

static void cpu_matvec(const void *W, ggml_type_t type, int M, int K,
                       const float *x, float *y, int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 8) n_threads = 8;
    if (M < 512) n_threads = 1;

    float  x_scales[512];
    int8_t x_qs[16384];
    if (type == GGML_TYPE_Q8_0) {
        quantize_x_q8_0(x, K, x_scales, x_qs);
    }

    cpu_mv_job_t job = {
        .W = W, .type = type, .M = M, .K = K,
        .x = x, .x_scales = x_scales, .x_qs = x_qs, .y = y,
    };

    if (n_threads == 1) {
        cpu_mv_slice_t sl = { &job, 0, M };
        cpu_mv_worker(&sl);
        return;
    }

    pthread_t th[8];
    cpu_mv_slice_t sl[8];
    int chunk = (M + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; t++) {
        int r0 = t * chunk;
        int r1 = r0 + chunk;
        if (r0 >= M) break;
        if (r1 > M) r1 = M;
        sl[t].job = &job;
        sl[t].r0 = r0;
        sl[t].r1 = r1;
        if (t > 0) {
            pthread_create(&th[t], NULL, cpu_mv_worker, &sl[t]);
            launched++;
        }
    }
    cpu_mv_worker(&sl[0]);
    for (int t = 1; t <= launched; t++) pthread_join(th[t], NULL);
}

/* ---- NEOX RoPE (pairs (i, i + d/2)) ---- */

static void apply_rope_neox(float *x, int n_heads, int head_dim, int pos,
                            float freq_base, const float *rope_freqs) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float rf = rope_freqs ? rope_freqs[i] : 1.0f;
        if (rf > 1e20f) continue; /* proportional RoPE: unrotated tail */
        double inv_freq = pow((double)freq_base, -2.0 * (double)i / (double)head_dim) / (double)rf;
        double angle = (double)pos * inv_freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        for (int h = 0; h < n_heads; h++) {
            float *hp = x + (size_t)h * head_dim;
            float x0 = hp[i];
            float x1 = hp[i + half];
            hp[i]        = x0 * c - x1 * s;
            hp[i + half] = x0 * s + x1 * c;
        }
    }
}

/* ---- Gemma 4 Layer & Model Structures ---- */

#define MAX_LAYERS 64

typedef struct {
    int is_swa;
    int has_kv;
    int kv_source;
    int head_dim;
    int n_ff;

    const float         *attn_norm;
    const gguf_tensor_t *wq;
    const gguf_tensor_t *wk;
    const gguf_tensor_t *wv;
    const gguf_tensor_t *wo;
    const float         *attn_q_norm;
    const float         *attn_k_norm;
    const float         *attn_post_norm;

    const float         *ffn_norm;
    const gguf_tensor_t *ffn_gate;
    const gguf_tensor_t *ffn_up;
    const gguf_tensor_t *ffn_down;
    const float         *ffn_post_norm;

    const gguf_tensor_t *ple_gate;
    const gguf_tensor_t *ple_proj;
    const float         *ple_post_norm;
    float                out_scale;

    /* FP16 KV cache for layers with own KV (n_kv_heads=1): [max_ctx, head_dim] */
    uint16_t            *k_cache;
    uint16_t            *v_cache;
} gemma4_layer_t;

struct gemma4_model {
    gguf_file_t     *gguf;
    tokenizer_t     *tok;
    ane_h13_ctx_t   *ane;
    gemma4_config_t  cfg;

    int   n_layers;
    int   n_kv_shared;
    int   n_kv_own;
    int   hidden_size;
    int   vocab_size;
    int   n_heads;
    int   n_kv_heads;
    int   head_dim_swa;
    int   head_dim_full;
    int   sliding_window;
    int   ple_dim;
    float rms_eps;
    float rope_base_full;
    float rope_base_swa;
    float final_softcap;

    const gguf_tensor_t *tok_embd;
    const gguf_tensor_t *ple_tok_embd;
    const gguf_tensor_t *ple_model_proj;
    const float         *ple_proj_norm;
    const float         *rope_freqs;
    const float         *output_norm;

    gemma4_layer_t layers[MAX_LAYERS];

    /* Pre-allocated scratch buffers (zero malloc in decode loop!) */
    float *h;            /* [hidden_size] */
    float *cur;          /* [hidden_size] */
    float *attn_res;     /* [hidden_size] */
    float *q_buf;        /* [n_heads * max_head_dim] */
    float *k_buf;        /* [n_kv_heads * max_head_dim] */
    float *v_buf;        /* [n_kv_heads * max_head_dim] */
    float *attn_ctx;     /* [n_heads * max_head_dim] */
    float *attn_scores;  /* [max_ctx] */
    float *ffn_gate;     /* [max_n_ff] */
    float *ffn_up;       /* [max_n_ff] */
    float *ple_all;      /* [n_layers * ple_dim] */
    float *ple_proj_buf; /* [n_layers * ple_dim] */
    float *ple_raw_tmp;  /* [n_layers * ple_dim] */
    float *ple_tmp;      /* [ple_dim] */
    float *ple_out;      /* [hidden_size] */

    gemma4_perf_t perf;
};

static const gguf_tensor_t *req_tensor(const gguf_file_t *g, const char *name) {
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) fprintf(stderr, "gemma4_load: missing tensor '%s'\n", name);
    return t;
}

static const float *req_f32(const gguf_file_t *g, const char *name) {
    const gguf_tensor_t *t = req_tensor(g, name);
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "gemma4_load: tensor '%s' not F32\n", name);
        return NULL;
    }
    return (const float *)t->data;
}

static int run_linear(gemma4_model_t *m, const gguf_tensor_t *W,
                      const float *x, float *y, int force_cpu) {
    int K = (int)W->ne[0];
    int M = (int)W->ne[1];
    if (force_cpu || m->cfg.backend == GEMMA4_BACKEND_CPU_REF || !m->ane) {
        cpu_matvec(W->data, W->type, M, K, x, y, m->cfg.num_threads);
        return 0;
    }
    return ane_h13_matvec(m->ane, W->data, ggml_to_ane_type(W->type), M, K, x, y);
}

gemma4_model_t *gemma4_load(const char *gguf_path, const gemma4_config_t *cfg_in) {
    gguf_file_t *g = gguf_open(gguf_path);
    if (!g) return NULL;

    gemma4_model_t *m = (gemma4_model_t *)calloc(1, sizeof(*m));
    m->gguf = g;
    if (cfg_in) {
        m->cfg = *cfg_in;
    } else {
        m->cfg.backend = GEMMA4_BACKEND_ANE;
        m->cfg.ane_device = "/dev/accel/accel0";
        m->cfg.max_ctx = 2048;
        m->cfg.ane_batch = 12;
        m->cfg.num_threads = 4;
    }
    if (m->cfg.max_ctx <= 0) m->cfg.max_ctx = 2048;
    if (m->cfg.ane_batch <= 0) m->cfg.ane_batch = 12;
    if (m->cfg.num_threads <= 0) m->cfg.num_threads = 4;

    m->tok = tokenizer_create(g);
    if (!m->tok) { gemma4_free(m); return NULL; }

    m->n_layers       = (int)gguf_kv_u64(g, "gemma4.block_count", 35);
    m->n_kv_shared    = (int)gguf_kv_u64(g, "gemma4.attention.shared_kv_layers", 20);
    m->n_kv_own       = m->n_layers - m->n_kv_shared;
    m->hidden_size    = (int)gguf_kv_u64(g, "gemma4.embedding_length", 1536);
    m->n_heads        = (int)gguf_kv_u64(g, "gemma4.attention.head_count", 8);
    m->n_kv_heads     = (int)gguf_kv_u64(g, "gemma4.attention.head_count_kv", 1);
    m->head_dim_full  = (int)gguf_kv_u64(g, "gemma4.attention.key_length", 512);
    m->head_dim_swa   = (int)gguf_kv_u64(g, "gemma4.attention.key_length_swa", 256);
    m->sliding_window = (int)gguf_kv_u64(g, "gemma4.attention.sliding_window", 512);
    m->ple_dim        = (int)gguf_kv_u64(g, "gemma4.embedding_length_per_layer_input", 256);
    m->rms_eps        = (float)gguf_kv_f64(g, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    m->rope_base_full = (float)gguf_kv_f64(g, "gemma4.rope.freq_base", 1000000.0);
    m->rope_base_swa  = (float)gguf_kv_f64(g, "gemma4.rope.freq_base_swa", 10000.0);
    m->final_softcap  = (float)gguf_kv_f64(g, "gemma4.final_logit_softcapping", 30.0);

    m->tok_embd       = req_tensor(g, "token_embd.weight");
    m->ple_tok_embd   = gguf_find_tensor(g, "per_layer_token_embd.weight");
    m->ple_model_proj = gguf_find_tensor(g, "per_layer_model_proj.weight");
    m->ple_proj_norm  = m->ple_tok_embd ? req_f32(g, "per_layer_proj_norm.weight") : NULL;
    m->rope_freqs     = req_f32(g, "rope_freqs.weight");
    m->output_norm    = req_f32(g, "output_norm.weight");
    if (!m->tok_embd || !m->output_norm) { gemma4_free(m); return NULL; }
    m->vocab_size = (int)m->tok_embd->ne[1];

    /* Read sliding_window_pattern array (bool per layer) */
    const gguf_kv_t *kv_swa = gguf_find_kv(g, "gemma4.attention.sliding_window_pattern");
    const gguf_kv_t *kv_ff  = gguf_find_kv(g, "gemma4.feed_forward_length");

    int max_ff = 0;
    for (int i = 0; i < m->n_layers; i++) {
        gemma4_layer_t *L = &m->layers[i];
        if (kv_swa && kv_swa->type == GGUF_TYPE_ARRAY && (int)kv_swa->v.arr.len == m->n_layers) {
            L->is_swa = kv_swa->v.arr.raw[i] ? 1 : 0;
        } else {
            L->is_swa = ((i + 1) % 5 != 0) ? 1 : 0;
        }
        L->has_kv    = (i < m->n_kv_own) ? 1 : 0;
        L->kv_source = L->has_kv ? i : (m->n_kv_own - (L->is_swa ? 2 : 1));
        L->head_dim  = L->is_swa ? m->head_dim_swa : m->head_dim_full;

        if (kv_ff && kv_ff->type == GGUF_TYPE_ARRAY && (int)kv_ff->v.arr.len == m->n_layers) {
            int32_t v;
            memcpy(&v, kv_ff->v.arr.raw + (size_t)i * 4u, 4);
            L->n_ff = (int)v;
        } else {
            L->n_ff = L->has_kv ? 6144 : 12288;
        }
        if (L->n_ff > max_ff) max_ff = L->n_ff;

        char nm[128];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", i);          L->attn_norm = req_f32(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", i);             L->wq = req_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", i);        L->wo = req_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", i);        L->attn_q_norm = req_f32(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.post_attention_norm.weight", i);L->attn_post_norm = req_f32(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", i);           L->ffn_norm = req_f32(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", i);           L->ffn_gate = req_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", i);             L->ffn_up = req_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", i);           L->ffn_down = req_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.post_ffw_norm.weight", i);      L->ffn_post_norm = req_f32(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.inp_gate.weight", i);           L->ple_gate = gguf_find_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.proj.weight", i);               L->ple_proj = gguf_find_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.post_norm.weight", i);          L->ple_post_norm = m->ple_tok_embd ? req_f32(g, nm) : NULL;

        snprintf(nm, sizeof(nm), "blk.%d.layer_output_scale.weight", i);
        const gguf_tensor_t *sc = gguf_find_tensor(g, nm);
        L->out_scale = sc ? *(const float *)sc->data : 1.0f;

        if (L->has_kv) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", i);      L->wk = req_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", i);      L->wv = req_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", i); L->attn_k_norm = req_f32(g, nm);
            size_t kv_elems = (size_t)m->cfg.max_ctx * (size_t)m->n_kv_heads * (size_t)L->head_dim;
            L->k_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            L->v_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        }

        if (!L->attn_norm || !L->wq || !L->wo || !L->ffn_gate || !L->ffn_up || !L->ffn_down) {
            gemma4_free(m);
            return NULL;
        }
    }

    int max_hd = (m->head_dim_full > m->head_dim_swa) ? m->head_dim_full : m->head_dim_swa;
    m->h            = (float *)calloc((size_t)m->hidden_size, sizeof(float));
    m->cur          = (float *)calloc((size_t)m->hidden_size, sizeof(float));
    m->attn_res     = (float *)calloc((size_t)m->hidden_size, sizeof(float));
    m->q_buf        = (float *)calloc((size_t)m->n_heads * (size_t)max_hd, sizeof(float));
    m->k_buf        = (float *)calloc((size_t)m->n_kv_heads * (size_t)max_hd, sizeof(float));
    m->v_buf        = (float *)calloc((size_t)m->n_kv_heads * (size_t)max_hd, sizeof(float));
    m->attn_ctx     = (float *)calloc((size_t)m->n_heads * (size_t)max_hd, sizeof(float));
    m->attn_scores  = (float *)calloc((size_t)m->cfg.max_ctx, sizeof(float));
    m->ffn_gate     = (float *)calloc((size_t)max_ff, sizeof(float));
    m->ffn_up       = (float *)calloc((size_t)max_ff, sizeof(float));
    m->ple_all      = (float *)calloc((size_t)m->n_layers * (size_t)m->ple_dim, sizeof(float));
    m->ple_proj_buf = (float *)calloc((size_t)m->n_layers * (size_t)m->ple_dim, sizeof(float));
    m->ple_raw_tmp  = (float *)calloc((size_t)m->n_layers * (size_t)m->ple_dim, sizeof(float));
    m->ple_tmp      = (float *)calloc((size_t)m->ple_dim, sizeof(float));
    m->ple_out      = (float *)calloc((size_t)m->hidden_size, sizeof(float));

    if (m->cfg.backend != GEMMA4_BACKEND_CPU_REF) {
        m->ane = ane_h13_create(m->cfg.ane_device, m->cfg.ane_batch, m->cfg.num_threads);
        if (!m->ane) {
            fprintf(stderr, "gemma4_load: failed to initialize H13 ANE engine\n");
            gemma4_free(m);
            return NULL;
        }
    }

    return m;
}

void gemma4_free(gemma4_model_t *m) {
    if (!m) return;
    if (m->ane) ane_h13_destroy(m->ane);
    for (int i = 0; i < m->n_layers; i++) {
        free(m->layers[i].k_cache);
        free(m->layers[i].v_cache);
    }
    free(m->h); free(m->cur); free(m->attn_res);
    free(m->q_buf); free(m->k_buf); free(m->v_buf);
    free(m->attn_ctx); free(m->attn_scores);
    free(m->ffn_gate); free(m->ffn_up);
    free(m->ple_all); free(m->ple_proj_buf); free(m->ple_raw_tmp);
    free(m->ple_tmp); free(m->ple_out);
    if (m->tok) tokenizer_destroy(m->tok);
    if (m->gguf) gguf_close(m->gguf);
    free(m);
}

void gemma4_reset_kv(gemma4_model_t *m) {
    if (!m) return;
    for (int i = 0; i < m->n_layers; i++) {
        if (m->layers[i].k_cache) {
            size_t sz = (size_t)m->cfg.max_ctx * (size_t)m->n_kv_heads * (size_t)m->layers[i].head_dim * sizeof(uint16_t);
            memset(m->layers[i].k_cache, 0, sz);
            memset(m->layers[i].v_cache, 0, sz);
        }
    }
}

const tokenizer_t *gemma4_tokenizer(const gemma4_model_t *m) { return m ? m->tok : NULL; }
int gemma4_vocab_size(const gemma4_model_t *m)  { return m ? m->vocab_size : 0; }
int gemma4_hidden_size(const gemma4_model_t *m) { return m ? m->hidden_size : 0; }
int gemma4_num_layers(const gemma4_model_t *m)  { return m ? m->n_layers : 0; }
ane_h13_ctx_t *gemma4_ane_ctx(gemma4_model_t *m){ return m ? m->ane : NULL; }

void gemma4_reset_perf(gemma4_model_t *m) {
    if (!m) return;
    memset(&m->perf, 0, sizeof(m->perf));
    if (m->ane) ane_h13_reset_stats(m->ane);
}

gemma4_perf_t gemma4_get_perf(const gemma4_model_t *m) {
    gemma4_perf_t p = {0};
    if (!m) return p;
    p = m->perf;
    if (m->ane) {
        ane_h13_stats_t s = ane_h13_get_stats(m->ane);
        p.ane_submit_ms = s.ane_submit_ms;
        p.ane_pack_ms   = s.pack_ms;
        p.ane_submits   = s.submits;
        p.ane_tiles     = s.tiles;
    }
    return p;
}

int gemma4_forward_embeddings(gemma4_model_t *m,
                              const float *embd_in,
                              const float *ple_in,
                              int pos, int kv_only_prune,
                              float *logits_out) {
    if (!m || !embd_in || pos < 0 || pos >= m->cfg.max_ctx) return -EINVAL;
    double t_start = now_ms();

    const int D = m->hidden_size;
    memcpy(m->h, embd_in, (size_t)D * sizeof(float));

    /* Project Per-Layer Embeddings: ple_proj = per_layer_model_proj @ h,
     * scaled RMSNorm per layer + ple_raw (matches llama.cpp project_per_layer_inputs) */
    int use_ple = (m->ple_model_proj && m->ple_proj_norm && ple_in != NULL);
    if (use_ple) {
        if (run_linear(m, m->ple_model_proj, m->h, m->ple_proj_buf, 0) < 0) return -EIO;
        const float inv_sqrt2 = 0.7071067811865475f;
        const float proj_eps  = m->rms_eps * (float)D;
        for (int il = 0; il < m->n_layers; il++) {
            float *dst = m->ple_all + (size_t)il * m->ple_dim;
            const float *src = m->ple_proj_buf + (size_t)il * m->ple_dim;
            const float *raw = ple_in + (size_t)il * m->ple_dim;
            rms_norm(src, m->ple_proj_norm, m->ple_dim, proj_eps, dst);
            for (int j = 0; j < m->ple_dim; j++) {
                dst[j] = dst[j] * inv_sqrt2 + raw[j];
            }
        }
    }

    int stop_layer = kv_only_prune ? m->n_kv_own : m->n_layers;

    for (int il = 0; il < stop_layer; il++) {
        gemma4_layer_t *L = &m->layers[il];
        const int hd = L->head_dim;

        /* 1. Pre-attention RMSNorm */
        rms_norm(m->h, L->attn_norm, D, m->rms_eps, m->cur);

        /* 2. Q projection -> per-head RMSNorm -> NEOX RoPE */
        if (run_linear(m, L->wq, m->cur, m->q_buf, 0) < 0) return -EIO;
        for (int h = 0; h < m->n_heads; h++) {
            rms_norm(m->q_buf + (size_t)h * hd, L->attn_q_norm, hd, m->rms_eps,
                     m->q_buf + (size_t)h * hd);
        }
        apply_rope_neox(m->q_buf, m->n_heads, hd, pos,
                        L->is_swa ? m->rope_base_swa : m->rope_base_full,
                        L->is_swa ? NULL : m->rope_freqs);

        /* 3. K, V projections (only on layers 0..14 that own KV cache) */
        if (L->has_kv) {
            if (run_linear(m, L->wk, m->cur, m->k_buf, 0) < 0) return -EIO;
            if (run_linear(m, L->wv, m->cur, m->v_buf, 0) < 0) return -EIO;

            for (int kv = 0; kv < m->n_kv_heads; kv++) {
                float *kp = m->k_buf + (size_t)kv * hd;
                float *vp = m->v_buf + (size_t)kv * hd;
                rms_norm(kp, L->attn_k_norm, hd, m->rms_eps, kp);
                rms_norm(vp, NULL,           hd, m->rms_eps, vp); /* weightless V norm! */
            }
            apply_rope_neox(m->k_buf, m->n_kv_heads, hd, pos,
                            L->is_swa ? m->rope_base_swa : m->rope_base_full,
                            L->is_swa ? NULL : m->rope_freqs);

            /* Store K, V at [pos] in FP16 */
            uint16_t *kc = L->k_cache + (size_t)pos * (size_t)m->n_kv_heads * (size_t)hd;
            uint16_t *vc = L->v_cache + (size_t)pos * (size_t)m->n_kv_heads * (size_t)hd;
            int n_el = m->n_kv_heads * hd;
            for (int j = 0; j < n_el; j++) {
                kc[j] = f32_to_fp16(m->k_buf[j]);
                vc[j] = f32_to_fp16(m->v_buf[j]);
            }
        }

        /* 4. GQA Self-Attention (scale = 1.0f in Gemma 4!) */
        gemma4_layer_t *KV = &m->layers[L->kv_source];
        int t_start = 0;
        if (L->is_swa && pos >= m->sliding_window) {
            t_start = pos - m->sliding_window + 1;
        }
        int seq_len = pos - t_start + 1;
        int heads_per_kv = m->n_heads / m->n_kv_heads;

        for (int h = 0; h < m->n_heads; h++) {
            int kv_h = h / heads_per_kv;
            const float *qh = m->q_buf + (size_t)h * hd;
            float max_sc = -1e30f;

            for (int t = 0; t < seq_len; t++) {
                int tp = t_start + t;
                const uint16_t *kt = KV->k_cache + ((size_t)tp * m->n_kv_heads + kv_h) * hd;
                float sc = dot_f32_f16(qh, kt, hd); /* Gemma 4 attention_scale = 1.0 */
                m->attn_scores[t] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            float sum_exp = 0.0f;
            for (int t = 0; t < seq_len; t++) {
                float e = expf(m->attn_scores[t] - max_sc);
                m->attn_scores[t] = e;
                sum_exp += e;
            }
            float inv_sum = 1.0f / sum_exp;
            float *out_h = m->attn_ctx + (size_t)h * hd;
            memset(out_h, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t < seq_len; t++) {
                float w = m->attn_scores[t] * inv_sum;
                int tp = t_start + t;
                const uint16_t *vt = KV->v_cache + ((size_t)tp * m->n_kv_heads + kv_h) * hd;
                axpy_f16(out_h, w, vt, hd);
            }
        }

        /* 5. Output projection + post_attention_norm + residual */
        if (run_linear(m, L->wo, m->attn_ctx, m->cur, 0) < 0) return -EIO;
        rms_norm(m->cur, L->attn_post_norm, D, m->rms_eps, m->cur);
        vec_add(m->attn_res, m->h, m->cur, D);

        /* 6. FFN (GeGLU): ffn_norm -> gate, up -> gelu_tanh(gate)*up -> down -> post_ffw_norm + residual */
        rms_norm(m->attn_res, L->ffn_norm, D, m->rms_eps, m->cur);
        if (run_linear(m, L->ffn_gate, m->cur, m->ffn_gate, 0) < 0) return -EIO;
        if (run_linear(m, L->ffn_up,   m->cur, m->ffn_up,   0) < 0) return -EIO;
        geglu_inplace(m->ffn_gate, m->ffn_up, L->n_ff);
        if (run_linear(m, L->ffn_down, m->ffn_gate, m->cur, 0) < 0) return -EIO;
        rms_norm(m->cur, L->ffn_post_norm, D, m->rms_eps, m->cur);
        vec_add(m->h, m->attn_res, m->cur, D);

        /* 7. Per-Layer Embedding injection */
        if (use_ple && L->ple_gate && L->ple_proj && L->ple_post_norm) {
            if (run_linear(m, L->ple_gate, m->h, m->ple_tmp, 0) < 0) return -EIO;
            const float *ple_l = m->ple_all + (size_t)il * m->ple_dim;
            geglu_inplace(m->ple_tmp, ple_l, m->ple_dim);
            if (run_linear(m, L->ple_proj, m->ple_tmp, m->ple_out, 0) < 0) return -EIO;
            rms_norm(m->ple_out, L->ple_post_norm, D, m->rms_eps, m->ple_out);
            vec_add(m->h, m->h, m->ple_out, D);
        }

        /* 8. Layer scalar */
        if (L->out_scale != 1.0f) {
            vec_scale(m->h, L->out_scale, D);
        }
    }

    if (!kv_only_prune && logits_out) {
        rms_norm(m->h, m->output_norm, D, m->rms_eps, m->cur);
        int force_cpu_head = (m->cfg.backend == GEMMA4_BACKEND_ANE_HYBRID);
        if (run_linear(m, m->tok_embd, m->cur, logits_out, force_cpu_head) < 0) return -EIO;
        if (m->final_softcap > 0.0f) {
            float cap = m->final_softcap;
            float inv_cap = 1.0f / cap;
            for (int i = 0; i < m->vocab_size; i++) {
                logits_out[i] = cap * tanhf(logits_out[i] * inv_cap);
            }
        }
    }

    double elapsed = now_ms() - t_start;
    if (kv_only_prune) {
        m->perf.prefill_tokens++;
        m->perf.prefill_ms += elapsed;
    } else {
        m->perf.decode_tokens++;
        m->perf.decode_ms += elapsed;
    }
    return 0;
}

int gemma4_forward_token(gemma4_model_t *m, int32_t token_id, int pos,
                         int kv_only_prune, float *logits_out) {
    if (!m || token_id < 0 || token_id >= m->vocab_size) return -EINVAL;

    float embd[4096];
    const int D = m->hidden_size;
    size_t emb_row_bytes = ggml_row_bytes(m->tok_embd->type, D);
    const uint8_t *emb_ptr = (const uint8_t *)m->tok_embd->data + (size_t)token_id * emb_row_bytes;
    ggml_dequant_row_f32(emb_ptr, m->tok_embd->type, D, embd);
    vec_scale(embd, sqrtf((float)D), D);

    if (m->ple_tok_embd) {
        int total_ple = m->n_layers * m->ple_dim;
        size_t ple_row_bytes = ggml_row_bytes(m->ple_tok_embd->type, total_ple);
        const uint8_t *ple_ptr = (const uint8_t *)m->ple_tok_embd->data + (size_t)token_id * ple_row_bytes;
        ggml_dequant_row_f32(ple_ptr, m->ple_tok_embd->type, total_ple, m->ple_raw_tmp);
        float tok_ple_scale = sqrtf((float)m->ple_dim) * 0.7071067811865475f;
        vec_scale(m->ple_raw_tmp, tok_ple_scale, total_ple);
        return gemma4_forward_embeddings(m, embd, m->ple_raw_tmp, pos, kv_only_prune, logits_out);
    }

    return gemma4_forward_embeddings(m, embd, NULL, pos, kv_only_prune, logits_out);
}

static int run_linear_batch(gemma4_model_t *m, const gguf_tensor_t *W,
                            const float *X, float *Y, int B, int force_cpu) {
    int K = (int)W->ne[0];
    int M = (int)W->ne[1];
    if (force_cpu || m->cfg.backend == GEMMA4_BACKEND_CPU_REF || !m->ane) {
        for (int b = 0; b < B; b++) {
            cpu_matvec(W->data, W->type, M, K, X + (size_t)b * K, Y + (size_t)b * M, m->cfg.num_threads);
        }
        return 0;
    }
    return ane_h13_matmul(m->ane, W->data, ggml_to_ane_type(W->type), M, K, B, X, Y);
}

int gemma4_prefill_tokens(gemma4_model_t *m, const int32_t *token_ids,
                          int n_tokens, int start_pos, float *logits_out) {
    if (!m || !token_ids || n_tokens <= 0 || start_pos < 0 || start_pos + n_tokens > m->cfg.max_ctx)
        return -EINVAL;
    if (n_tokens == 1) {
        return gemma4_forward_token(m, token_ids[0], start_pos, 0, logits_out);
    }

    double t_start = now_ms();
    const int D = m->hidden_size;
    const int B = n_tokens;
    const int total_ple = m->n_layers * m->ple_dim;
    const int max_hd = (m->head_dim_full > m->head_dim_swa) ? m->head_dim_full : m->head_dim_swa;
    int max_ff_kv = 0;
    for (int il = 0; il < m->n_kv_own; il++) {
        if (m->layers[il].n_ff > max_ff_kv) max_ff_kv = m->layers[il].n_ff;
    }

    float *H         = (float *)malloc((size_t)B * D * sizeof(float));
    float *Cur       = (float *)malloc((size_t)B * D * sizeof(float));
    float *AttnRes   = (float *)malloc((size_t)B * D * sizeof(float));
    float *Q         = (float *)malloc((size_t)B * m->n_heads * max_hd * sizeof(float));
    float *K_b       = (float *)malloc((size_t)B * m->n_kv_heads * max_hd * sizeof(float));
    float *V_b       = (float *)malloc((size_t)B * m->n_kv_heads * max_hd * sizeof(float));
    float *AttnCtx   = (float *)malloc((size_t)B * m->n_heads * max_hd * sizeof(float));
    float *FfnGate   = (float *)malloc((size_t)B * max_ff_kv * sizeof(float));
    float *FfnUp     = (float *)malloc((size_t)B * max_ff_kv * sizeof(float));
    float *PleAll    = (float *)malloc((size_t)B * total_ple * sizeof(float));
    float *PleProj   = (float *)malloc((size_t)B * total_ple * sizeof(float));
    float *PleTmp    = (float *)malloc((size_t)B * m->ple_dim * sizeof(float));
    float *PleOut    = (float *)malloc((size_t)B * D * sizeof(float));

    /* 1. Gather scaled embeddings & PLE raw table for all B tokens */
    size_t emb_rb = ggml_row_bytes(m->tok_embd->type, D);
    float emb_scale = sqrtf((float)D);
    for (int b = 0; b < B; b++) {
        const uint8_t *ep = (const uint8_t *)m->tok_embd->data + (size_t)token_ids[b] * emb_rb;
        ggml_dequant_row_f32(ep, m->tok_embd->type, D, H + (size_t)b * D);
        vec_scale(H + (size_t)b * D, emb_scale, D);
    }

    int use_ple = (m->ple_tok_embd && m->ple_model_proj && m->ple_proj_norm);
    if (use_ple) {
        size_t ple_rb = ggml_row_bytes(m->ple_tok_embd->type, total_ple);
        float tok_ple_scale = sqrtf((float)m->ple_dim) * 0.7071067811865475f;
        for (int b = 0; b < B; b++) {
            const uint8_t *pp = (const uint8_t *)m->ple_tok_embd->data + (size_t)token_ids[b] * ple_rb;
            ggml_dequant_row_f32(pp, m->ple_tok_embd->type, total_ple, PleAll + (size_t)b * total_ple);
            vec_scale(PleAll + (size_t)b * total_ple, tok_ple_scale, total_ple);
        }
        /* Pack per_layer_model_proj ONCE across all B tokens! */
        if (run_linear_batch(m, m->ple_model_proj, H, PleProj, B, 0) < 0) goto fail;
        const float inv_sqrt2 = 0.7071067811865475f;
        const float proj_eps  = m->rms_eps * (float)D;
        for (int b = 0; b < B; b++) {
            for (int il = 0; il < m->n_layers; il++) {
                float *dst = PleAll + (size_t)b * total_ple + (size_t)il * m->ple_dim;
                const float *src = PleProj + (size_t)b * total_ple + (size_t)il * m->ple_dim;
                float norm_tmp[512];
                rms_norm(src, m->ple_proj_norm, m->ple_dim, proj_eps, norm_tmp);
                for (int j = 0; j < m->ple_dim; j++) dst[j] += norm_tmp[j] * inv_sqrt2;
            }
        }
    }

    /* 2. Layers 0..14 (own KV): process all B tokens together, packing each weight matrix ONCE! */
    for (int il = 0; il < m->n_kv_own; il++) {
        gemma4_layer_t *L = &m->layers[il];
        const int hd = L->head_dim;
        const int q_dim = m->n_heads * hd;
        const int kv_dim = m->n_kv_heads * hd;

        for (int b = 0; b < B; b++) {
            rms_norm(H + (size_t)b * D, L->attn_norm, D, m->rms_eps, Cur + (size_t)b * D);
        }
        if (run_linear_batch(m, L->wq, Cur, Q, B, 0) < 0) goto fail;
        if (run_linear_batch(m, L->wk, Cur, K_b, B, 0) < 0) goto fail;
        if (run_linear_batch(m, L->wv, Cur, V_b, B, 0) < 0) goto fail;

        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            float *qb = Q + (size_t)b * q_dim;
            float *kb = K_b + (size_t)b * kv_dim;
            float *vb = V_b + (size_t)b * kv_dim;
            for (int h = 0; h < m->n_heads; h++) {
                rms_norm(qb + (size_t)h * hd, L->attn_q_norm, hd, m->rms_eps, qb + (size_t)h * hd);
            }
            apply_rope_neox(qb, m->n_heads, hd, pos,
                            L->is_swa ? m->rope_base_swa : m->rope_base_full,
                            L->is_swa ? NULL : m->rope_freqs);
            for (int kv = 0; kv < m->n_kv_heads; kv++) {
                rms_norm(kb + (size_t)kv * hd, L->attn_k_norm, hd, m->rms_eps, kb + (size_t)kv * hd);
                rms_norm(vb + (size_t)kv * hd, NULL,           hd, m->rms_eps, vb + (size_t)kv * hd);
            }
            apply_rope_neox(kb, m->n_kv_heads, hd, pos,
                            L->is_swa ? m->rope_base_swa : m->rope_base_full,
                            L->is_swa ? NULL : m->rope_freqs);

            uint16_t *kc = L->k_cache + (size_t)pos * kv_dim;
            uint16_t *vc = L->v_cache + (size_t)pos * kv_dim;
            for (int j = 0; j < kv_dim; j++) {
                kc[j] = f32_to_fp16(kb[j]);
                vc[j] = f32_to_fp16(vb[j]);
            }

            /* Causal attention for token b */
            int t_start = (L->is_swa && pos >= m->sliding_window) ? (pos - m->sliding_window + 1) : 0;
            int seq_len = pos - t_start + 1;
            int heads_per_kv = m->n_heads / m->n_kv_heads;
            float *ctx_b = AttnCtx + (size_t)b * q_dim;
            for (int h = 0; h < m->n_heads; h++) {
                int kv_h = h / heads_per_kv;
                const float *qh = qb + (size_t)h * hd;
                float max_sc = -1e30f;
                for (int t = 0; t < seq_len; t++) {
                    const uint16_t *kt = L->k_cache + ((size_t)(t_start + t) * m->n_kv_heads + kv_h) * hd;
                    float sc = dot_f32_f16(qh, kt, hd);
                    m->attn_scores[t] = sc;
                    if (sc > max_sc) max_sc = sc;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < seq_len; t++) {
                    m->attn_scores[t] = expf(m->attn_scores[t] - max_sc);
                    sum_e += m->attn_scores[t];
                }
                float inv_s = 1.0f / sum_e;
                float *oh = ctx_b + (size_t)h * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                for (int t = 0; t < seq_len; t++) {
                    const uint16_t *vt = L->v_cache + ((size_t)(t_start + t) * m->n_kv_heads + kv_h) * hd;
                    axpy_f16(oh, m->attn_scores[t] * inv_s, vt, hd);
                }
            }
        }

        if (run_linear_batch(m, L->wo, AttnCtx, Cur, B, 0) < 0) goto fail;
        for (int b = 0; b < B; b++) {
            rms_norm(Cur + (size_t)b * D, L->attn_post_norm, D, m->rms_eps, Cur + (size_t)b * D);
            vec_add(AttnRes + (size_t)b * D, H + (size_t)b * D, Cur + (size_t)b * D, D);
            rms_norm(AttnRes + (size_t)b * D, L->ffn_norm, D, m->rms_eps, Cur + (size_t)b * D);
        }

        if (run_linear_batch(m, L->ffn_gate, Cur, FfnGate, B, 0) < 0) goto fail;
        if (run_linear_batch(m, L->ffn_up,   Cur, FfnUp,   B, 0) < 0) goto fail;
        geglu_inplace(FfnGate, FfnUp, B * L->n_ff);
        if (run_linear_batch(m, L->ffn_down, FfnGate, Cur, B, 0) < 0) goto fail;
        for (int b = 0; b < B; b++) {
            rms_norm(Cur + (size_t)b * D, L->ffn_post_norm, D, m->rms_eps, Cur + (size_t)b * D);
            vec_add(H + (size_t)b * D, AttnRes + (size_t)b * D, Cur + (size_t)b * D, D);
        }

        if (use_ple && L->ple_gate && L->ple_proj && L->ple_post_norm) {
            if (run_linear_batch(m, L->ple_gate, H, PleTmp, B, 0) < 0) goto fail;
            for (int b = 0; b < B; b++) {
                const float *ple_l = PleAll + (size_t)b * total_ple + (size_t)il * m->ple_dim;
                geglu_inplace(PleTmp + (size_t)b * m->ple_dim, ple_l, m->ple_dim);
            }
            if (run_linear_batch(m, L->ple_proj, PleTmp, PleOut, B, 0) < 0) goto fail;
            for (int b = 0; b < B; b++) {
                rms_norm(PleOut + (size_t)b * D, L->ple_post_norm, D, m->rms_eps, PleOut + (size_t)b * D);
                vec_add(H + (size_t)b * D, H + (size_t)b * D, PleOut + (size_t)b * D, D);
            }
        }
        if (L->out_scale != 1.0f) {
            vec_scale(H, L->out_scale, B * D);
        }
    }

    /* 3. Layers 15..34 (KV-shared): prune to ONLY the final token (b = B - 1)! */
    memcpy(m->h, H + (size_t)(B - 1) * D, (size_t)D * sizeof(float));
    if (use_ple) {
        memcpy(m->ple_all, PleAll + (size_t)(B - 1) * total_ple, (size_t)total_ple * sizeof(float));
    }
    int last_pos = start_pos + B - 1;
    for (int il = m->n_kv_own; il < m->n_layers; il++) {
        gemma4_layer_t *L = &m->layers[il];
        const int hd = L->head_dim;

        rms_norm(m->h, L->attn_norm, D, m->rms_eps, m->cur);
        if (run_linear(m, L->wq, m->cur, m->q_buf, 0) < 0) goto fail;
        for (int h = 0; h < m->n_heads; h++) {
            rms_norm(m->q_buf + (size_t)h * hd, L->attn_q_norm, hd, m->rms_eps, m->q_buf + (size_t)h * hd);
        }
        apply_rope_neox(m->q_buf, m->n_heads, hd, last_pos,
                        L->is_swa ? m->rope_base_swa : m->rope_base_full,
                        L->is_swa ? NULL : m->rope_freqs);

        gemma4_layer_t *KV = &m->layers[L->kv_source];
        int t_start = (L->is_swa && last_pos >= m->sliding_window) ? (last_pos - m->sliding_window + 1) : 0;
        int seq_len = last_pos - t_start + 1;
        int heads_per_kv = m->n_heads / m->n_kv_heads;
        for (int h = 0; h < m->n_heads; h++) {
            int kv_h = h / heads_per_kv;
            const float *qh = m->q_buf + (size_t)h * hd;
            float max_sc = -1e30f;
            for (int t = 0; t < seq_len; t++) {
                const uint16_t *kt = KV->k_cache + ((size_t)(t_start + t) * m->n_kv_heads + kv_h) * hd;
                float sc = dot_f32_f16(qh, kt, hd);
                m->attn_scores[t] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            float sum_e = 0.0f;
            for (int t = 0; t < seq_len; t++) {
                m->attn_scores[t] = expf(m->attn_scores[t] - max_sc);
                sum_e += m->attn_scores[t];
            }
            float inv_s = 1.0f / sum_e;
            float *oh = m->attn_ctx + (size_t)h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t < seq_len; t++) {
                const uint16_t *vt = KV->v_cache + ((size_t)(t_start + t) * m->n_kv_heads + kv_h) * hd;
                axpy_f16(oh, m->attn_scores[t] * inv_s, vt, hd);
            }
        }

        if (run_linear(m, L->wo, m->attn_ctx, m->cur, 0) < 0) goto fail;
        rms_norm(m->cur, L->attn_post_norm, D, m->rms_eps, m->cur);
        vec_add(m->attn_res, m->h, m->cur, D);

        rms_norm(m->attn_res, L->ffn_norm, D, m->rms_eps, m->cur);
        if (run_linear(m, L->ffn_gate, m->cur, m->ffn_gate, 0) < 0) goto fail;
        if (run_linear(m, L->ffn_up,   m->cur, m->ffn_up,   0) < 0) goto fail;
        geglu_inplace(m->ffn_gate, m->ffn_up, L->n_ff);
        if (run_linear(m, L->ffn_down, m->ffn_gate, m->cur, 0) < 0) goto fail;
        rms_norm(m->cur, L->ffn_post_norm, D, m->rms_eps, m->cur);
        vec_add(m->h, m->attn_res, m->cur, D);

        if (use_ple && L->ple_gate && L->ple_proj && L->ple_post_norm) {
            if (run_linear(m, L->ple_gate, m->h, m->ple_tmp, 0) < 0) goto fail;
            geglu_inplace(m->ple_tmp, m->ple_all + (size_t)il * m->ple_dim, m->ple_dim);
            if (run_linear(m, L->ple_proj, m->ple_tmp, m->ple_out, 0) < 0) goto fail;
            rms_norm(m->ple_out, L->ple_post_norm, D, m->rms_eps, m->ple_out);
            vec_add(m->h, m->h, m->ple_out, D);
        }
        if (L->out_scale != 1.0f) vec_scale(m->h, L->out_scale, D);
    }

    if (logits_out) {
        rms_norm(m->h, m->output_norm, D, m->rms_eps, m->cur);
        int force_cpu_head = (m->cfg.backend == GEMMA4_BACKEND_ANE_HYBRID);
        if (run_linear(m, m->tok_embd, m->cur, logits_out, force_cpu_head) < 0) goto fail;
        if (m->final_softcap > 0.0f) {
            float cap = m->final_softcap, inv_cap = 1.0f / cap;
            for (int i = 0; i < m->vocab_size; i++) logits_out[i] = cap * tanhf(logits_out[i] * inv_cap);
        }
    }

    m->perf.prefill_tokens += B;
    m->perf.prefill_ms += now_ms() - t_start;

    free(H); free(Cur); free(AttnRes); free(Q); free(K_b); free(V_b);
    free(AttnCtx); free(FfnGate); free(FfnUp);
    free(PleAll); free(PleProj); free(PleTmp); free(PleOut);
    return 0;

fail:
    free(H); free(Cur); free(AttnRes); free(Q); free(K_b); free(V_b);
    free(AttnCtx); free(FfnGate); free(FfnUp);
    free(PleAll); free(PleProj); free(PleTmp); free(PleOut);
    return -EIO;
}

int32_t gemma4_sample(const float *logits, int vocab_size,
                      float temperature, float top_p, uint64_t *rng_state) {
    if (temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    /* Top-K=64 + Top-P sampling */
    const int K = 64;
    int   idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (n < K) {
            idx[n] = i; val[n] = v; n++;
            if (n == K) {
                /* bubble min to slot 0 */
                for (int a = 0; a < K; a++)
                    for (int b = a + 1; b < K; b++)
                        if (val[b] > val[a]) {
                            float tv = val[a]; val[a] = val[b]; val[b] = tv;
                            int   ti = idx[a]; idx[a] = idx[b]; idx[b] = ti;
                        }
            }
        } else if (v > val[K - 1]) {
            int p = K - 1;
            while (p > 0 && v > val[p - 1]) {
                val[p] = val[p - 1];
                idx[p] = idx[p - 1];
                p--;
            }
            val[p] = v;
            idx[p] = i;
        }
    }

    float max_v = val[0];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        val[i] = expf((val[i] - max_v) / temperature);
        sum += val[i];
    }
    float cum = 0.0f;
    int cutoff = n;
    for (int i = 0; i < n; i++) {
        val[i] /= sum;
        cum += val[i];
        if (cum >= top_p && i > 0) { cutoff = i + 1; break; }
    }
    float r_norm = 0.0f;
    for (int i = 0; i < cutoff; i++) r_norm += val[i];

    *rng_state = (*rng_state) * 6364136223846793005ULL + 1442695040888963407ULL;
    float r = ((float)((*rng_state) >> 40) / 16777216.0f) * r_norm;
    float acc = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        acc += val[i];
        if (r <= acc) return idx[i];
    }
    return idx[0];
}
