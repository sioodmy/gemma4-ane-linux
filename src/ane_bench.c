#include "ane_h13.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static uint32_t rng_state = 0x12345678u;
static float randf(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((float)(rng_state >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

/* Quantize float array W[M, K] into GGML Q4_0 and return reference dequantized float array */
static ane_q4_0_block_t *make_q4_0_matrix(int M, int K, float **ref_out) {
    int nb = (M * K) / 32;
    ane_q4_0_block_t *blocks = (ane_q4_0_block_t *)calloc((size_t)nb, sizeof(ane_q4_0_block_t));
    float *ref = (float *)malloc((size_t)M * (size_t)K * sizeof(float));

    for (int b = 0; b < nb; b++) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            vals[i] = randf() * 0.05f;
            float a = fabsf(vals[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 7.0f;
        uint16_t d16 = f32_to_f16(d);
        float d_exact = f16_to_f32(d16);
        float inv_d = (d_exact != 0.0f) ? (1.0f / d_exact) : 0.0f;
        blocks[b].d = d16;
        for (int i = 0; i < 16; i++) {
            int q0 = (int)lrintf(vals[i] * inv_d) + 8;
            int q1 = (int)lrintf(vals[i + 16] * inv_d) + 8;
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            blocks[b].qs[i] = (uint8_t)(q0 | (q1 << 4));
            ref[b * 32 + i]      = (float)(q0 - 8) * d_exact;
            ref[b * 32 + i + 16] = (float)(q1 - 8) * d_exact;
        }
    }
    *ref_out = ref;
    return blocks;
}

static int test_shape(ane_h13_ctx_t *ctx, int M, int K, int iters) {
    float *W_ref = NULL;
    ane_q4_0_block_t *W_q4 = make_q4_0_matrix(M, K, &W_ref);
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *y_ane = (float *)malloc((size_t)M * sizeof(float));
    float *y_ref = (float *)calloc((size_t)M, sizeof(float));
    for (int i = 0; i < K; i++) x[i] = f16_to_f32(f32_to_f16(randf() * 0.3f));

    for (int r = 0; r < M; r++) {
        double acc = 0.0;
        for (int c = 0; c < K; c++) acc += (double)W_ref[(size_t)r * K + c] * (double)x[c];
        y_ref[r] = (float)acc;
    }

    int err = ane_h13_matvec(ctx, W_q4, ANE_WT_Q4_0, M, K, x, y_ane);
    if (err < 0) {
        fprintf(stderr, "FAIL (%d x %d): ane_h13_matvec returned %d\n", M, K, err);
        free(W_q4); free(W_ref); free(x); free(y_ane); free(y_ref);
        return -1;
    }

    float max_err = 0.0f, max_ref = 1e-9f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < M; r++) {
        float e = fabsf(y_ane[r] - y_ref[r]);
        if (e > max_err) max_err = e;
        if (fabsf(y_ref[r]) > max_ref) max_ref = fabsf(y_ref[r]);
        dot += (double)y_ane[r] * (double)y_ref[r];
        na  += (double)y_ane[r] * (double)y_ane[r];
        nb  += (double)y_ref[r] * (double)y_ref[r];
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);

    ane_h13_reset_stats(ctx);
    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        err = ane_h13_matvec(ctx, W_q4, ANE_WT_Q4_0, M, K, x, y_ane);
        if (err < 0) return err;
    }
    double wall = (now_ms() - t0) / iters;
    ane_h13_stats_t st = ane_h13_get_stats(ctx);
    int tiles = ((M + 511) / 512) * ((K + 511) / 512);
    double gflops = (2.0 * (double)M * (double)K) / (wall * 1e6);

    printf("(%5d x %5d) tiles=%3d submits=%2llu | cos=%.6f max_err=%.5f | wall=%6.2f ms (ane=%6.2f pack=%6.2f red=%4.2f) | %.2f ms/tile | %.1f GFLOP/s\n",
           M, K, tiles, (unsigned long long)(st.submits / (uint64_t)iters),
           cos_sim, max_err, wall,
           st.ane_submit_ms / iters, st.pack_ms / iters, st.reduce_ms / iters,
           wall / tiles, gflops);

    free(W_q4); free(W_ref); free(x); free(y_ane); free(y_ref);
    return (cos_sim > 0.999) ? 0 : -1;
}

int main(int argc, char **argv) {
    int chain = (argc > 1) ? atoi(argv[1]) : 36;
    int threads = (argc > 2) ? atoi(argv[2]) : 4;
    printf("Testing H13 ANE GEMM engine (max_chain_tds=%d, threads=%d)...\n", chain, threads);

    ane_h13_ctx_t *ctx = ane_h13_create("/dev/accel/accel0", chain, threads);
    if (!ctx) return 1;

    /* Test Gemma 4 E2B exact projection shapes! */
    int ok = 0;
    ok |= test_shape(ctx,  512,  512, 20);   /* 1 tile */
    ok |= test_shape(ctx,  512, 1536, 20);   /* K/V global (3 tiles) */
    ok |= test_shape(ctx, 2048, 1536, 20);   /* Q sliding (12 tiles) */
    ok |= test_shape(ctx, 4096, 1536, 10);   /* Q global (24 tiles) */
    ok |= test_shape(ctx, 6144, 1536, 10);   /* FFN gate/up standard (36 tiles) */
    ok |= test_shape(ctx, 12288, 1536, 5);   /* FFN gate/up double-wide (72 tiles) */

    ane_h13_destroy(ctx);
    printf("%s\n", ok == 0 ? "ALL_GEMM_TESTS_PASS" : "SOME_TESTS_FAILED");
    return ok ? 1 : 0;
}
