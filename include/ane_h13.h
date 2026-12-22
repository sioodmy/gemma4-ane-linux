#ifndef ANE_H13_H
#define ANE_H13_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * High-performance Linux M1 (H13 / T8103) Apple Neural Engine GEMM engine.
 *
 * Uses the Aurora/omarchy-ane DRM ABI-1 ioctl interface on /dev/accel/accel0
 * with multi-TD chaining (multiple 512x512 FP16 tiles executed in a single
 * DRM_IOCTL_ANE_SUBMIT), shared input activation slicing across row tiles,
 * and double-buffered ping-pong command BOs so ARM64 NEON weight dequant+pack
 * overlaps with ANE hardware execution.
 */

#define ANE_TILE_M          512
#define ANE_TILE_K          512
#define ANE_TILE_K256       256
#define ANE_STRIDE_FP16     32       /* 64-byte channel stride (32 x fp16) */
#define ANE_TD_SIZE         0x274
#define ANE_TD_STRIDE       0x300
#define ANE_WEIGHT_BLOB_512 0x80000  /* 512 x 512 x 2 = 512 KB exact! */
#define ANE_SRC_TILE_BYTES  0x8000   /* 512 ch x 32 fp16 x 2 = 32 KB */
#define ANE_DST_TILE_BYTES  0x8000   /* 512 ch x 32 fp16 x 2 = 32 KB */
#define ANE_MAX_CHAIN_TDS   64       /* 64 x 512 KB = 32 MB per ping-pong BO */

/* Q4_0 block (matches GGML_TYPE_Q4_0 exactly: 18 bytes for 32 elements) */
typedef struct __attribute__((packed)) {
    uint16_t d;      /* fp16 scale */
    uint8_t  qs[16]; /* 32 x 4-bit unsigned nibbles (offset by -8) */
} ane_q4_0_block_t;

/* Q8_0 block (matches GGML_TYPE_Q8_0 exactly: 34 bytes for 32 elements) */
typedef struct __attribute__((packed)) {
    uint16_t d;      /* fp16 scale */
    int8_t   qs[32]; /* 32 x int8 */
} ane_q8_0_block_t;

/* Q6_K block (matches GGML_TYPE_Q6_K exactly: 210 bytes for 256 elements) */
typedef struct __attribute__((packed)) {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} ane_q6_k_block_t;

typedef enum {
    ANE_WT_F16  = 0,
    ANE_WT_F32  = 1,
    ANE_WT_BF16 = 2,
    ANE_WT_Q4_0 = 3,
    ANE_WT_Q8_0 = 4,
    ANE_WT_Q6_K = 5,
} ane_weight_type_t;

typedef struct ane_h13_ctx ane_h13_ctx_t;

typedef struct {
    uint64_t submits;
    uint64_t tiles;
    double   ane_submit_ms;
    double   pack_ms;
    double   reduce_ms;
} ane_h13_stats_t;

/* Open /dev/accel/accel0 and allocate persistent ping-pong workspaces.
 * max_chain_tds: max 512x512 tiles per submit (1..ANE_MAX_CHAIN_TDS, default 36).
 * num_threads: worker threads for NEON dequant+pack (0 = auto, e.g. 4 P-cores). */
ane_h13_ctx_t *ane_h13_create(const char *dev_path, int max_chain_tds, int num_threads);
void ane_h13_destroy(ane_h13_ctx_t *ctx);

/* Reset / read performance telemetry */
void ane_h13_reset_stats(ane_h13_ctx_t *ctx);
ane_h13_stats_t ane_h13_get_stats(const ane_h13_ctx_t *ctx);

/*
 * Pack a single (<=512, <=512) tile starting at (row0, col0) of weight matrix
 * W[M, K] (row-major, stored in wtype) directly into an ANE 512 KB FP16 DMA blob.
 *
 * Output layout: 16 tiles x 16384 fp16. Tile t feeds output channels 32*t..32*t+31.
 * Inside tile t, offset i*32 + (o%32) holds W[row0+o, col0+i] for 0 <= i < 512.
 */
void ane_h13_pack_tile_512(uint16_t *dst_blob_fp16,
                           const void *W, ane_weight_type_t wtype,
                           int M, int K, int row0, int col0);

/*
 * Compute y[M] = W[M, K] @ x[K] on the Apple Neural Engine using chained
 * 512x512 FP16 tiles + double-buffered NEON weight packing.
 *
 * x: FP32 input vector of length K
 * y: FP32 output vector of length M
 * Returns 0 on success, negative errno on failure.
 */
int ane_h13_matvec(ane_h13_ctx_t *ctx,
                   const void *W, ane_weight_type_t wtype,
                   int M, int K,
                   const float *x, float *y);

/*
 * Batched version: compute Y[B, M] = X[B, K] @ W^T for B tokens.
 * Packs each weight tile ONCE and runs B evaluations (or spatial batching).
 * X: [B, K] row-major FP32, Y: [B, M] row-major FP32.
 */
int ane_h13_matmul(ane_h13_ctx_t *ctx,
                   const void *W, ane_weight_type_t wtype,
                   int M, int K, int B,
                   const float *X, float *Y);

/*
 * Dual-projection fused helper: computes y1 = W1 @ x and y2 = W2 @ x
 * sharing the exact same input x (e.g., FFN gate & up projections).
 */
int ane_h13_matvec_dual(ane_h13_ctx_t *ctx,
                        const void *W1, ane_weight_type_t t1, int M1,
                        const void *W2, ane_weight_type_t t2, int M2,
                        int K, const float *x, float *y1, float *y2);

#ifdef __cplusplus
}
#endif

#endif /* ANE_H13_H */
