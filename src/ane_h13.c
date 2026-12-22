#define _GNU_SOURCE
#include "ane_h13.h"

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* ---- Aurora / omarchy-ane DRM ABI-1 UAPI ---- */

#define ANE_TILE_COUNT_UAPI 0x20
#define DRM_COMMAND_BASE    0x40
#define DRM_ANE_BO_INIT      0x01
#define DRM_ANE_BO_FREE      0x02
#define DRM_ANE_SUBMIT       0x03
#define DRM_ANE_SUBMIT_BATCH 0x0c

struct drm_ane_bo_init {
    uint32_t handle;
    uint32_t pad;
    uint64_t size;
    uint64_t offset;
};

struct drm_ane_bo_free {
    uint32_t handle;
    uint32_t pad;
};

struct drm_ane_submit {
    uint64_t tsk_size;
    uint32_t td_count;
    uint32_t td_size;
    uint32_t handles[ANE_TILE_COUNT_UAPI];
    uint32_t btsp_handle;
    uint32_t pad;
};

struct drm_ane_submit_batch {
    uint64_t submits_ptr;
    uint32_t count;
    uint32_t flags;
};

#define ANE_IOWR(nr, type)      _IOWR('d', (DRM_COMMAND_BASE + (nr)), type)
#define IOCTL_ANE_BO_INIT       ANE_IOWR(DRM_ANE_BO_INIT, struct drm_ane_bo_init)
#define IOCTL_ANE_BO_FREE       ANE_IOWR(DRM_ANE_BO_FREE, struct drm_ane_bo_free)
#define IOCTL_ANE_SUBMIT        ANE_IOWR(DRM_ANE_SUBMIT,  struct drm_ane_submit)
#define IOCTL_ANE_SUBMIT_BATCH  ANE_IOWR(DRM_ANE_SUBMIT_BATCH, struct drm_ane_submit_batch)

/* ---- H13 Register offsets & constants (verified from ane-network.py / ane-gemm-fast.py) ---- */

#define DMA_EOL            0x80000000u
#define DMA_ACTIVE         0x40000000u
#define KERNEL_WEIGHT_ADDR 0x81000000u
#define HALF_ONE           0x3C00u

static inline uint32_t bswap32(uint32_t v) {
    return __builtin_bswap32(v);
}

static inline void put_le32(uint8_t *p, uint32_t off, uint32_t v) {
    memcpy(p + off, &v, 4);
}

static inline void put_be32(uint8_t *p, uint32_t off, uint32_t v) {
    uint32_t bv = bswap32(v);
    memcpy(p + off, &bv, 4);
}

static inline uint32_t stream_header(uint32_t hw_addr, uint32_t num_words) {
    return ((num_words - 1u) << 26) | hw_addr;
}

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Build canonical H13 512x512 GEMM task descriptor (0x274 bytes). */
static void build_gemm512_td(uint8_t td[ANE_TD_SIZE],
                             uint32_t krn_offset_bytes,
                             uint32_t src_base_addr,
                             uint32_t dst_base_addr) {
    memset(td, 0, ANE_TD_SIZE);

    /* Header words W0..W9 + KernelDMA stream header */
    put_le32(td, 0x00, (0u << 0) | (0x40u << 16) | (1u << 25));
    put_le32(td, 0x04, 0);
    put_le32(td, 0x08, 1058);
    put_le32(td, 0x0C, 0);
    put_le32(td, 0x10, 0xFFF86Au);
    put_le32(td, 0x14, 0);
    put_le32(td, 0x18, (38u << 10) | (3u << 28));
    put_le32(td, 0x1C, 0);
    put_le32(td, 0x20, 5u | (1u << 5) | (36u << 12) | (1u << 24) | (1u << 26));
    put_le32(td, 0x24, 0x21u);
    put_le32(td, 0x28, stream_header(0x1F800u, 62u));

    /* KernelDMA descriptor: 62 big-endian words starting at 0x2C */
    uint32_t kdma[62];
    memset(kdma, 0, sizeof(kdma));
    kdma[0] = DMA_ACTIVE;
    kdma[1] = 0;
    for (int i = 0; i < 16; i++) {
        /* Note: in ane-network.py, addr is stored as be32(addr) into pack(">I") -> raw LE in memory!
         * Wait: let's match ane-gemm-fast.py patch_td AND ane-network.py EXACTLY!
         * In ane-network.py:
         *   pack(">I", KERNEL_WEIGHT_ADDR) -> bytes 81 00 00 00 (big-endian) for i=0..15
         *   pack(">I", _be32(i * 0x8000)) -> raw LE bytes of i * 0x8000!
         *   pack(">I", _be32(0x8000)) -> raw LE bytes of 0x8000!
         * In ane-gemm-fast.py patch_td:
         *   addr = KERNEL_FIELD_BASE + k * 0x80000 + i * 0x8000
         *   pack_into(">I", buf, 0x2C + 8 + 4*i, _be32(addr)) -> raw LE bytes of addr!
         * Wait: in ane-network.py for single TD:
         *   words[2..17] = big-endian 0x81000000 (bytes 81 00 00 00),
         *   words[18..33] = little-endian (i * 0x8000)!
         * Let's inspect this carefully:
         *   0x81000000 in big-endian is bytes [0x81, 0x00, 0x00, 0x00], which as LE u32 is 0x00000081!
         *   NO! Wait: in ane-network.py line 154:
         *     struct.pack(">" + "I"*62, *([DMA_ACTIVE, 0] + [KERNEL_WEIGHT_ADDR]*16 + [_be32(i*0x8000) for i in range(16)] + [_be32(0x8000)]*16 + [DMA_EOL]*4 + [0]*8))
         *   Here words[2..17] are 16 big-endian 0x81000000, AND words[18..33] are the 16 offsets (i * 0x8000) in LE!
         *   While in ane-batch.py:
         *     rebase_kdma adds delta to big-endian words[2..17]! Wait: (0x81000000 + delta) packed big-endian!
         *   Let's keep words[2..17] as big-endian 0x81000000 (which has high byte 0x81 = KRN BAR selector)
         *   and add krn_offset_bytes to the offset words[18..33] (LE: krn_offset_bytes + i * 0x8000)!
         */
        kdma[2 + i]      = KERNEL_WEIGHT_ADDR;
        kdma[18 + i]     = bswap32(krn_offset_bytes + (uint32_t)i * 0x8000u);
        kdma[34 + i]     = bswap32(0x8000u);
    }
    kdma[50] = DMA_EOL;
    kdma[51] = DMA_EOL;
    kdma[52] = DMA_EOL;
    kdma[53] = DMA_EOL;
    for (int i = 0; i < 62; i++) {
        put_be32(td, 0x2Cu + (uint32_t)i * 4u, kdma[i]);
    }

    /* CommonStream (0x124..0x164) */
    put_le32(td, 0x124, stream_header(0x00000u, 16u));
    put_le32(td, 0x128, (1u << 16) | 1u);           /* InDim: H=1, W=1 */
    put_le32(td, 0x12C, 1u);                        /* pad0 (Depth=1) */
    put_le32(td, 0x130, 2u | (2u << 4));            /* ChCfg */
    put_le32(td, 0x134, ANE_TILE_K);                /* Cin = 512 */
    put_le32(td, 0x138, ANE_TILE_M);                /* Cout = 512 */
    put_le32(td, 0x13C, (1u << 16) | 1u);           /* OutDim: H=1, W=1 */
    put_le32(td, 0x140, 1u);                        /* pad1 */
    put_le32(td, 0x144, 0x5000B421u);               /* ConvCfg */
    put_le32(td, 0x148, 0x2041u);                   /* pad2 */
    put_le32(td, 0x14C, 0x00010001u);               /* GroupConvCfg */
    put_le32(td, 0x150, 1u);                        /* TileCfg */
    put_le32(td, 0x15C, 0x00244405u);               /* Cfg */
    put_le32(td, 0x160, 1u << 20);                  /* TaskInfo */
    put_le32(td, 0x164, 0u);                        /* DPE */

    /* SrcStream (0x168..0x1AC) */
    put_le32(td, 0x168, stream_header(0x13800u, 28u));
    put_le32(td, 0x16C, 1u | (8u << 4) | (8u << 8) | (3u << 12) | (3u << 16));
    put_le32(td, 0x170, 0x8880u);
    put_le32(td, 0x174, src_base_addr);             /* SrcBaseAddr */
    put_le32(td, 0x178, 0x40u);                     /* SrcRowStride */
    put_le32(td, 0x17C, 0x40u);                     /* SrcPlaneStride */
    put_le32(td, 0x180, 0x8000u);                   /* SrcDepthStride */
    put_le32(td, 0x184, 0u);                        /* SrcGroupStride */
    put_le32(td, 0x1A4, 1u | (3u << 4) | (2u << 12) | (1u << 24));
    put_le32(td, 0x1AC, 0x00000100u);

    /* L2Stream (0x1DC..0x224) */
    put_le32(td, 0x1DC, stream_header(0x04800u, 18u));
    put_le32(td, 0x1E0, 0u);
    put_le32(td, 0x1E4, 0x00500172u);
    put_le32(td, 0x1E8, 0u);
    put_le32(td, 0x1EC, 0x10u);
    put_le32(td, 0x1F0, 0x2030u);
    put_le32(td, 0x1F4, 0x2000u);
    put_le32(td, 0x1F8, 0x2000u);
    put_le32(td, 0x210, 0x00500172u);
    put_le32(td, 0x214, 0x2030u);
    put_le32(td, 0x218, 0x10u);
    put_le32(td, 0x21C, 0x2020u);
    put_le32(td, 0x220, 0x2000u);
    put_le32(td, 0x224, 0x2000u);

    /* PEStream + NEStream (0x228..0x250) */
    put_le32(td, 0x228, stream_header(0x08800u, 4u));
    put_le32(td, 0x22C, 0u);
    put_le32(td, 0x230, 0u);
    put_le32(td, 0x234, 0u);
    put_le32(td, 0x238, 0u);
    put_le32(td, 0x23C, stream_header(0x0C800u, 5u));
    put_le32(td, 0x240, 0x82u);
    put_le32(td, 0x244, 0x00101C00u);
    put_le32(td, 0x248, 0u);
    put_le32(td, 0x24C, 0u);
    put_le32(td, 0x250, HALF_ONE);

    /* DstStream (0x254..0x270) */
    put_le32(td, 0x254, stream_header(0x17800u, 7u));
    put_le32(td, 0x258, 1u | (12u << 4));
    put_le32(td, 0x25C, dst_base_addr);             /* DstBaseAddr */
    put_le32(td, 0x260, 0x40u);                     /* DstRowStride */
    put_le32(td, 0x264, 0x40u);                     /* DstPlaneStride */
    put_le32(td, 0x268, 0x8000u);                   /* DstDepthStride */
    put_le32(td, 0x26C, 0u);                        /* DstGroupStride */
    put_le32(td, 0x270, 1u | (3u << 4) | (2u << 12) | (3u << 20) | (1u << 24));
}

/* ---- DRM BO Management ---- */

typedef struct {
    uint32_t handle;
    size_t   size;
    uint8_t *ptr;
} ane_bo_t;

static int ane_bo_alloc(int fd, size_t size, ane_bo_t *bo) {
    size = (size + 16383u) & ~16383u; /* 16 KB Apple Silicon page alignment */
    struct drm_ane_bo_init req = {0};
    req.size = size;
    if (ioctl(fd, IOCTL_ANE_BO_INIT, &req) < 0) {
        return -errno;
    }
    void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)req.offset);
    if (ptr == MAP_FAILED) {
        int err = -errno;
        struct drm_ane_bo_free f = { .handle = req.handle };
        ioctl(fd, IOCTL_ANE_BO_FREE, &f);
        return err;
    }
    bo->handle = req.handle;
    bo->size = size;
    bo->ptr = (uint8_t *)ptr;
    return 0;
}

static void ane_bo_free(int fd, ane_bo_t *bo) {
    if (bo->ptr && bo->ptr != MAP_FAILED) {
        munmap(bo->ptr, bo->size);
        bo->ptr = NULL;
    }
    if (bo->handle) {
        struct drm_ane_bo_free f = { .handle = bo->handle };
        ioctl(fd, IOCTL_ANE_BO_FREE, &f);
        bo->handle = 0;
    }
    bo->size = 0;
}

/* ---- Fast ARM64 NEON Weight Packing directly into ANE 512 KB DMA blob ---- */

static inline uint16_t fp32_to_fp16_scalar(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float fp16_to_fp32_scalar(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static inline float bf16_to_fp32_scalar(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/*
 * Fast 32x32 FP16 block transpose helper using ARM64 NEON.
 * Reads 32 rows (each 32 fp16 elements, stride 32) from src[32][32]
 * and writes transposed 32x32 fp16 block to dst[32][32] where dst[i][o] = src[o][i].
 */
static inline void transpose_8x8_u16(const uint16_t *src, int src_stride,
                                     uint16_t *dst, int dst_stride) {
    uint16x8_t r0 = vld1q_u16(src + 0 * src_stride);
    uint16x8_t r1 = vld1q_u16(src + 1 * src_stride);
    uint16x8_t r2 = vld1q_u16(src + 2 * src_stride);
    uint16x8_t r3 = vld1q_u16(src + 3 * src_stride);
    uint16x8_t r4 = vld1q_u16(src + 4 * src_stride);
    uint16x8_t r5 = vld1q_u16(src + 5 * src_stride);
    uint16x8_t r6 = vld1q_u16(src + 6 * src_stride);
    uint16x8_t r7 = vld1q_u16(src + 7 * src_stride);

    uint16x8_t t0 = vtrn1q_u16(r0, r1);
    uint16x8_t t1 = vtrn2q_u16(r0, r1);
    uint16x8_t t2 = vtrn1q_u16(r2, r3);
    uint16x8_t t3 = vtrn2q_u16(r2, r3);
    uint16x8_t t4 = vtrn1q_u16(r4, r5);
    uint16x8_t t5 = vtrn2q_u16(r4, r5);
    uint16x8_t t6 = vtrn1q_u16(r6, r7);
    uint16x8_t t7 = vtrn2q_u16(r6, r7);

    uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
    uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

    uint64x2_t v0 = vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4));
    uint64x2_t v1 = vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5));
    uint64x2_t v2 = vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6));
    uint64x2_t v3 = vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7));
    uint64x2_t v4 = vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4));
    uint64x2_t v5 = vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5));
    uint64x2_t v6 = vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6));
    uint64x2_t v7 = vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7));

    vst1q_u16(dst + 0 * dst_stride, vreinterpretq_u16_u64(v0));
    vst1q_u16(dst + 1 * dst_stride, vreinterpretq_u16_u64(v1));
    vst1q_u16(dst + 2 * dst_stride, vreinterpretq_u16_u64(v2));
    vst1q_u16(dst + 3 * dst_stride, vreinterpretq_u16_u64(v3));
    vst1q_u16(dst + 4 * dst_stride, vreinterpretq_u16_u64(v4));
    vst1q_u16(dst + 5 * dst_stride, vreinterpretq_u16_u64(v5));
    vst1q_u16(dst + 6 * dst_stride, vreinterpretq_u16_u64(v6));
    vst1q_u16(dst + 7 * dst_stride, vreinterpretq_u16_u64(v7));
}

/* Dequantize one Q4_0 block (32 elements) directly to 32 FP16 values using NEON FP16! */
static inline void dequant_q4_0_to_f16(const ane_q4_0_block_t *blk, uint16_t out[32]) {
    float16_t d;
    memcpy(&d, &blk->d, sizeof(d));
    const float16x8_t vd = vdupq_n_f16(d);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);

    uint8x16_t q = vld1q_u8(blk->qs);
    /* GGML Q4_0 layout: low nibbles are elements 0..15, high nibbles are elements 16..31 */
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), eight);
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);

    int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
    int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
    int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
    int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));

    float16x8_t f0 = vmulq_f16(vcvtq_f16_s16(lo0), vd);
    float16x8_t f1 = vmulq_f16(vcvtq_f16_s16(lo1), vd);
    float16x8_t f2 = vmulq_f16(vcvtq_f16_s16(hi0), vd);
    float16x8_t f3 = vmulq_f16(vcvtq_f16_s16(hi1), vd);

    vst1q_u16(out + 0,  vreinterpretq_u16_f16(f0));
    vst1q_u16(out + 8,  vreinterpretq_u16_f16(f1));
    vst1q_u16(out + 16, vreinterpretq_u16_f16(f2));
    vst1q_u16(out + 24, vreinterpretq_u16_f16(f3));
}

/* Dequantize one Q8_0 block (32 elements) directly to 32 FP16 values using NEON FP16! */
static inline void dequant_q8_0_to_f16(const ane_q8_0_block_t *blk, uint16_t out[32]) {
    float16_t d;
    memcpy(&d, &blk->d, sizeof(d));
    const float16x8_t vd = vdupq_n_f16(d);

    int8x16_t q0 = vld1q_s8(blk->qs);
    int8x16_t q1 = vld1q_s8(blk->qs + 16);

    float16x8_t f0 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))),  vd);
    float16x8_t f1 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q0))), vd);
    float16x8_t f2 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q1))),  vd);
    float16x8_t f3 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q1))), vd);

    vst1q_u16(out + 0,  vreinterpretq_u16_f16(f0));
    vst1q_u16(out + 8,  vreinterpretq_u16_f16(f1));
    vst1q_u16(out + 16, vreinterpretq_u16_f16(f2));
    vst1q_u16(out + 24, vreinterpretq_u16_f16(f3));
}

/* Convert 32 BF16 values to 32 FP16 values using NEON */
static inline void convert_bf16_to_f16_32(const uint16_t *src, uint16_t out[32]) {
    for (int i = 0; i < 32; i += 8) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t lo32 = vshll_n_u16(vget_low_u16(b), 16);
        uint32x4_t hi32 = vshll_n_u16(vget_high_u16(b), 16);
        float16x4_t lo16 = vcvt_f16_f32(vreinterpretq_f32_u32(lo32));
        float16x4_t hi16 = vcvt_f16_f32(vreinterpretq_f32_u32(hi32));
        vst1q_u16(out + i, vreinterpretq_u16_f16(vcombine_f16(lo16, hi16)));
    }
}

/* Convert 32 F32 values to 32 FP16 values using NEON */
static inline void convert_f32_to_f16_32(const float *src, uint16_t out[32]) {
    for (int i = 0; i < 32; i += 8) {
        float16x4_t lo16 = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi16 = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(out + i, vreinterpretq_u16_f16(vcombine_f16(lo16, hi16)));
    }
}

/* Dequantize 32 elements at offset `sub` (0..7) inside a 256-elem Q6_K block to FP16 */
static inline void dequant_q6_k_slice32_to_f16(const ane_q6_k_block_t *blk, int sub, uint16_t out[32]) {
    float d = fp16_to_fp32_scalar(blk->d);
    int half = sub >> 2;          /* 0 or 1 */
    int qseg = sub & 3;           /* 0..3 -> y+0, y+32, y+64, y+96 */
    const uint8_t *ql = blk->ql + half * 64 + ((qseg & 1) ? 32 : 0);
    const uint8_t *qh = blk->qh + half * 32;
    const int8_t  *sc = blk->scales + half * 8 + qseg * 2;
    int qh_shift = qseg * 2;
    int ql_shift = (qseg >= 2) ? 4 : 0;
    float ds0 = d * (float)sc[0];
    float ds1 = d * (float)sc[1];
    for (int l = 0; l < 16; l++) {
        int q0 = (int)(((ql[l] >> ql_shift) & 0x0Fu) | (((qh[l] >> qh_shift) & 3u) << 4)) - 32;
        out[l] = fp32_to_fp16_scalar(ds0 * (float)q0);
    }
    for (int l = 16; l < 32; l++) {
        int q1 = (int)(((ql[l] >> ql_shift) & 0x0Fu) | (((qh[l] >> qh_shift) & 3u) << 4)) - 32;
        out[l] = fp32_to_fp16_scalar(ds1 * (float)q1);
    }
}

/*
 * Pack a single (<=512, <=512) tile starting at (row0, col0) of weight matrix
 * W[M, K] into an ANE 512 KB FP16 DMA blob.
 *
 * CRITICAL WC-MMAP OPTIMIZATION:
 * The destination `dst_blob_fp16` lives in a DRM GEM Write-Combining (WC) mmap!
 * Strided writes directly into WC memory shatter ARM64 write-combining buffers.
 * We dequantize + transpose each 32 KB output-channel group (32x512) inside an
 * L1-cached 32 KB stack buffer `staged[16384]`, then flush with ONE contiguous
 * 32 KB `memcpy` into WC memory at full memory bus line rate!
 */
void ane_h13_pack_tile_512(uint16_t *dst_blob_fp16,
                           const void *W, ane_weight_type_t wtype,
                           int M, int K, int row0, int col0) {
    const int rows_avail = (row0 < M) ? ((M - row0 < 512) ? (M - row0) : 512) : 0;
    const int cols_avail = (col0 < K) ? ((K - col0 < 512) ? (K - col0) : 512) : 0;
    const int n_cb = (cols_avail + 31) >> 5;

    uint16_t tmp[32 * 32]   __attribute__((aligned(64)));
    uint16_t staged[16384]  __attribute__((aligned(64))); /* 32 KB L1-resident staging buffer */

    /* Fast path: full aligned Q4_0 tile (99% of Gemma 4 E2B weights!) */
    if (wtype == ANE_WT_Q4_0 && (col0 & 31) == 0 && (K & 31) == 0) {
        const ane_q4_0_block_t *blocks = (const ane_q4_0_block_t *)W;
        const int blocks_per_row = K >> 5;
        const int cb0 = col0 >> 5;

        for (int t = 0; t < 16; t++) {
            uint16_t *tile_dst = dst_blob_fp16 + (size_t)t * 16384u;
            const int r_base = t * 32;
            if (r_base >= rows_avail) {
                memset(tile_dst, 0, 16384u * sizeof(uint16_t));
                continue;
            }
            const int r_cnt = (rows_avail - r_base < 32) ? (rows_avail - r_base) : 32;

            for (int cb = 0; cb < n_cb; cb++) {
                const int col_rem = cols_avail - cb * 32;
                const int full_cb = (col_rem >= 32);
                for (int r = 0; r < r_cnt; r++) {
                    const ane_q4_0_block_t *b = &blocks[(size_t)(row0 + r_base + r) * blocks_per_row + (cb0 + cb)];
                    dequant_q4_0_to_f16(b, &tmp[r * 32]);
                    if (!full_cb) {
                        memset(&tmp[r * 32 + col_rem], 0, (size_t)(32 - col_rem) * sizeof(uint16_t));
                    }
                }
                if (r_cnt < 32) {
                    memset(&tmp[r_cnt * 32], 0, (size_t)(32 - r_cnt) * 32 * sizeof(uint16_t));
                }
                uint16_t *out_blk = staged + (size_t)cb * 1024u;
                for (int br = 0; br < 32; br += 8) {
                    for (int bc = 0; bc < 32; bc += 8) {
                        transpose_8x8_u16(&tmp[br * 32 + bc], 32, &out_blk[bc * 32 + br], 32);
                    }
                }
            }
            if (n_cb < 16) {
                memset(staged + (size_t)n_cb * 1024u, 0, (size_t)(16 - n_cb) * 1024u * sizeof(uint16_t));
            }
            memcpy(tile_dst, staged, sizeof(staged));
        }
        return;
    }

    /* Fast path: Q8_0 tile (tied token_embd / lm_head!) */
    if (wtype == ANE_WT_Q8_0 && (col0 & 31) == 0 && (K & 31) == 0) {
        const ane_q8_0_block_t *blocks = (const ane_q8_0_block_t *)W;
        const int blocks_per_row = K >> 5;
        const int cb0 = col0 >> 5;

        for (int t = 0; t < 16; t++) {
            uint16_t *tile_dst = dst_blob_fp16 + (size_t)t * 16384u;
            const int r_base = t * 32;
            if (r_base >= rows_avail) {
                memset(tile_dst, 0, 16384u * sizeof(uint16_t));
                continue;
            }
            const int r_cnt = (rows_avail - r_base < 32) ? (rows_avail - r_base) : 32;

            for (int cb = 0; cb < n_cb; cb++) {
                const int col_rem = cols_avail - cb * 32;
                const int full_cb = (col_rem >= 32);
                for (int r = 0; r < r_cnt; r++) {
                    const ane_q8_0_block_t *b = &blocks[(size_t)(row0 + r_base + r) * blocks_per_row + (cb0 + cb)];
                    dequant_q8_0_to_f16(b, &tmp[r * 32]);
                    if (!full_cb) {
                        memset(&tmp[r * 32 + col_rem], 0, (size_t)(32 - col_rem) * sizeof(uint16_t));
                    }
                }
                if (r_cnt < 32) {
                    memset(&tmp[r_cnt * 32], 0, (size_t)(32 - r_cnt) * 32 * sizeof(uint16_t));
                }
                uint16_t *out_blk = staged + (size_t)cb * 1024u;
                for (int br = 0; br < 32; br += 8) {
                    for (int bc = 0; bc < 32; bc += 8) {
                        transpose_8x8_u16(&tmp[br * 32 + bc], 32, &out_blk[bc * 32 + br], 32);
                    }
                }
            }
            if (n_cb < 16) {
                memset(staged + (size_t)n_cb * 1024u, 0, (size_t)(16 - n_cb) * 1024u * sizeof(uint16_t));
            }
            memcpy(tile_dst, staged, sizeof(staged));
        }
        return;
    }

    /* Fast path: BF16 tile (per_layer_model_proj!) */
    if (wtype == ANE_WT_BF16) {
        const uint16_t *src = (const uint16_t *)W;
        for (int t = 0; t < 16; t++) {
            uint16_t *tile_dst = dst_blob_fp16 + (size_t)t * 16384u;
            const int r_base = t * 32;
            if (r_base >= rows_avail) {
                memset(tile_dst, 0, 16384u * sizeof(uint16_t));
                continue;
            }
            const int r_cnt = (rows_avail - r_base < 32) ? (rows_avail - r_base) : 32;
            for (int cb = 0; cb < n_cb; cb++) {
                const int col_rem = cols_avail - cb * 32;
                const int c_cnt = (col_rem < 32) ? col_rem : 32;
                for (int r = 0; r < r_cnt; r++) {
                    const uint16_t *rp = &src[(size_t)(row0 + r_base + r) * K + (col0 + cb * 32)];
                    if (c_cnt == 32) {
                        convert_bf16_to_f16_32(rp, &tmp[r * 32]);
                    } else {
                        for (int c = 0; c < c_cnt; c++) tmp[r * 32 + c] = fp32_to_fp16_scalar(bf16_to_fp32_scalar(rp[c]));
                        memset(&tmp[r * 32 + c_cnt], 0, (size_t)(32 - c_cnt) * sizeof(uint16_t));
                    }
                }
                if (r_cnt < 32) memset(&tmp[r_cnt * 32], 0, (size_t)(32 - r_cnt) * 32 * sizeof(uint16_t));
                uint16_t *out_blk = staged + (size_t)cb * 1024u;
                for (int br = 0; br < 32; br += 8)
                    for (int bc = 0; bc < 32; bc += 8)
                        transpose_8x8_u16(&tmp[br * 32 + bc], 32, &out_blk[bc * 32 + br], 32);
            }
            if (n_cb < 16) memset(staged + (size_t)n_cb * 1024u, 0, (size_t)(16 - n_cb) * 1024u * sizeof(uint16_t));
            memcpy(tile_dst, staged, sizeof(staged));
        }
        return;
    }

    /* Fast path: F16 tile */
    if (wtype == ANE_WT_F16) {
        const uint16_t *src = (const uint16_t *)W;
        for (int t = 0; t < 16; t++) {
            uint16_t *tile_dst = dst_blob_fp16 + (size_t)t * 16384u;
            const int r_base = t * 32;
            if (r_base >= rows_avail) {
                memset(tile_dst, 0, 16384u * sizeof(uint16_t));
                continue;
            }
            const int r_cnt = (rows_avail - r_base < 32) ? (rows_avail - r_base) : 32;
            for (int cb = 0; cb < n_cb; cb++) {
                const int col_rem = cols_avail - cb * 32;
                const int c_cnt = (col_rem < 32) ? col_rem : 32;
                for (int r = 0; r < r_cnt; r++) {
                    memcpy(&tmp[r * 32], &src[(size_t)(row0 + r_base + r) * K + (col0 + cb * 32)],
                           (size_t)c_cnt * sizeof(uint16_t));
                    if (c_cnt < 32) memset(&tmp[r * 32 + c_cnt], 0, (size_t)(32 - c_cnt) * sizeof(uint16_t));
                }
                if (r_cnt < 32) memset(&tmp[r_cnt * 32], 0, (size_t)(32 - r_cnt) * 32 * sizeof(uint16_t));
                uint16_t *out_blk = staged + (size_t)cb * 1024u;
                for (int br = 0; br < 32; br += 8)
                    for (int bc = 0; bc < 32; bc += 8)
                        transpose_8x8_u16(&tmp[br * 32 + bc], 32, &out_blk[bc * 32 + br], 32);
            }
            if (n_cb < 16) memset(staged + (size_t)n_cb * 1024u, 0, (size_t)(16 - n_cb) * 1024u * sizeof(uint16_t));
            memcpy(tile_dst, staged, sizeof(staged));
        }
        return;
    }

    /* Fast path: Q6_K tile (LFM3 tied token_embd / lm_head!) */
    if (wtype == ANE_WT_Q6_K && (col0 & 31) == 0 && (K & 255) == 0) {
        const ane_q6_k_block_t *blocks = (const ane_q6_k_block_t *)W;
        const int blocks_per_row = K >> 8;
        const int cb0 = col0 >> 5;

        for (int t = 0; t < 16; t++) {
            uint16_t *tile_dst = dst_blob_fp16 + (size_t)t * 16384u;
            const int r_base = t * 32;
            if (r_base >= rows_avail) {
                memset(tile_dst, 0, 16384u * sizeof(uint16_t));
                continue;
            }
            const int r_cnt = (rows_avail - r_base < 32) ? (rows_avail - r_base) : 32;

            for (int cb = 0; cb < n_cb; cb++) {
                const int col_rem = cols_avail - cb * 32;
                const int full_cb = (col_rem >= 32);
                const int gcb = cb0 + cb;
                const int blk_idx = gcb >> 3;
                const int sub_idx = gcb & 7;
                for (int r = 0; r < r_cnt; r++) {
                    const ane_q6_k_block_t *b = &blocks[(size_t)(row0 + r_base + r) * blocks_per_row + blk_idx];
                    dequant_q6_k_slice32_to_f16(b, sub_idx, &tmp[r * 32]);
                    if (!full_cb) {
                        memset(&tmp[r * 32 + col_rem], 0, (size_t)(32 - col_rem) * sizeof(uint16_t));
                    }
                }
                if (r_cnt < 32) {
                    memset(&tmp[r_cnt * 32], 0, (size_t)(32 - r_cnt) * 32 * sizeof(uint16_t));
                }
                uint16_t *out_blk = staged + (size_t)cb * 1024u;
                for (int br = 0; br < 32; br += 8) {
                    for (int bc = 0; bc < 32; bc += 8) {
                        transpose_8x8_u16(&tmp[br * 32 + bc], 32, &out_blk[bc * 32 + br], 32);
                    }
                }
            }
            if (n_cb < 16) {
                memset(staged + (size_t)n_cb * 1024u, 0, (size_t)(16 - n_cb) * 1024u * sizeof(uint16_t));
            }
            memcpy(tile_dst, staged, sizeof(staged));
        }
        return;
    }

    /* Fast path: F32 tile */
    if (wtype == ANE_WT_F32) {
        const float *src = (const float *)W;
        for (int t = 0; t < 16; t++) {
            uint16_t *tile_dst = dst_blob_fp16 + (size_t)t * 16384u;
            const int r_base = t * 32;
            if (r_base >= rows_avail) {
                memset(tile_dst, 0, 16384u * sizeof(uint16_t));
                continue;
            }
            const int r_cnt = (rows_avail - r_base < 32) ? (rows_avail - r_base) : 32;
            for (int cb = 0; cb < n_cb; cb++) {
                const int col_rem = cols_avail - cb * 32;
                const int c_cnt = (col_rem < 32) ? col_rem : 32;
                for (int r = 0; r < r_cnt; r++) {
                    const float *rp = &src[(size_t)(row0 + r_base + r) * K + (col0 + cb * 32)];
                    if (c_cnt == 32) {
                        convert_f32_to_f16_32(rp, &tmp[r * 32]);
                    } else {
                        for (int c = 0; c < c_cnt; c++) tmp[r * 32 + c] = fp32_to_fp16_scalar(rp[c]);
                        memset(&tmp[r * 32 + c_cnt], 0, (size_t)(32 - c_cnt) * sizeof(uint16_t));
                    }
                }
                if (r_cnt < 32) memset(&tmp[r_cnt * 32], 0, (size_t)(32 - r_cnt) * 32 * sizeof(uint16_t));
                uint16_t *out_blk = staged + (size_t)cb * 1024u;
                for (int br = 0; br < 32; br += 8)
                    for (int bc = 0; bc < 32; bc += 8)
                        transpose_8x8_u16(&tmp[br * 32 + bc], 32, &out_blk[bc * 32 + br], 32);
            }
            if (n_cb < 16) memset(staged + (size_t)n_cb * 1024u, 0, (size_t)(16 - n_cb) * 1024u * sizeof(uint16_t));
            memcpy(tile_dst, staged, sizeof(staged));
        }
        return;
    }
}

/* ---- Thread Pool for Parallel NEON Packing ---- */

typedef struct {
    const void        *W;
    ane_weight_type_t  wtype;
    int                M;
    int                K;
    int                n_col_tiles;
    int                tile_start;
    int                tile_count;
    uint8_t           *krn_base;
} pack_job_t;

#define MAX_WORKERS 8

typedef struct {
    pthread_t       threads[MAX_WORKERS];
    int             n_workers;
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    int             shutdown;
    int             epoch;
    int             active;
    pack_job_t      job;
} pack_pool_t;

typedef struct {
    pack_pool_t *pool;
    int          tid;
} worker_arg_t;

static void run_pack_slice(const pack_job_t *job, int tid, int n_threads) {
    for (int idx = tid; idx < job->tile_count; idx += n_threads) {
        int g = job->tile_start + idx;
        int r_tile = g / job->n_col_tiles;
        int c_tile = g % job->n_col_tiles;
        uint16_t *dst = (uint16_t *)(job->krn_base + (size_t)idx * ANE_WEIGHT_BLOB_512);
        ane_h13_pack_tile_512(dst, job->W, job->wtype, job->M, job->K,
                              r_tile * ANE_TILE_M, c_tile * ANE_TILE_K);
    }
}

static void *pack_worker_main(void *arg) {
    worker_arg_t wa = *(worker_arg_t *)arg;
    free(arg);
    pack_pool_t *p = wa.pool;
    int tid = wa.tid;
    int seen_epoch = 0;

    /* Pin worker to Firestorm P-cores (4, 5, 6, 7 on M1) if possible */
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(4 + (tid & 3), &set);
    sched_setaffinity(0, sizeof(set), &set);

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->epoch == seen_epoch) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_epoch = p->epoch;
        pack_job_t job = p->job;
        pthread_mutex_unlock(&p->mu);

        run_pack_slice(&job, tid, p->n_workers + 1);

        pthread_mutex_lock(&p->mu);
        p->active--;
        if (p->active == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void pack_pool_init(pack_pool_t *p, int num_threads) {
    memset(p, 0, sizeof(*p));
    if (num_threads <= 0) num_threads = 4;
    if (num_threads > MAX_WORKERS) num_threads = MAX_WORKERS;
    p->n_workers = num_threads - 1;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);

    for (int i = 0; i < p->n_workers; i++) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(*wa));
        wa->pool = p;
        wa->tid = i + 1;
        pthread_create(&p->threads[i], NULL, pack_worker_main, wa);
    }
}

static void pack_pool_destroy(pack_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_workers; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
    pthread_mutex_destroy(&p->mu);
}

static void pack_pool_run(pack_pool_t *p, const pack_job_t *job) {
    if (p->n_workers == 0 || job->tile_count <= 1) {
        run_pack_slice(job, 0, 1);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->job = *job;
    p->active = p->n_workers;
    p->epoch++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    run_pack_slice(job, 0, p->n_workers + 1);

    pthread_mutex_lock(&p->mu);
    while (p->active > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

/* ---- Double-Buffered ANE Workspace & Async Batch Submitter ---- */

typedef struct {
    ane_bo_t cmd;
    ane_bo_t out;
    ane_bo_t btsp[ANE_MAX_CHAIN_TDS];
    int      btsp_cached_col[ANE_MAX_CHAIN_TDS];
    struct drm_ane_submit reqs[ANE_MAX_CHAIN_TDS];
} ane_slot_t;

typedef struct {
    pthread_t       thread;
    pthread_mutex_t mu;
    pthread_cond_t  cv_req;
    pthread_cond_t  cv_done;
    int             shutdown;
    int             busy;
    int             fd;
    int             use_batch_ioctl;
    const struct drm_ane_submit *reqs;
    int             count;
    int             last_err;
    double          last_ms;
} ane_submitter_t;

static int execute_batch_sync(int fd, int *use_batch_ioctl,
                              const struct drm_ane_submit *reqs, int count) {
    if (count == 1) {
        return (ioctl(fd, IOCTL_ANE_SUBMIT, &reqs[0]) < 0) ? -errno : 0;
    }
    if (*use_batch_ioctl) {
        struct drm_ane_submit_batch batch = {
            .submits_ptr = (uint64_t)(uintptr_t)reqs,
            .count       = (uint32_t)count,
            .flags       = 0,
        };
        if (ioctl(fd, IOCTL_ANE_SUBMIT_BATCH, &batch) == 0) {
            return 0;
        }
        int err = errno;
        if (err == EINVAL || err == ENOTTY || err == EOPNOTSUPP) {
            *use_batch_ioctl = 0; /* kernel lacks SUBMIT_BATCH, fall back cleanly */
        } else {
            return -err;
        }
    }
    for (int i = 0; i < count; i++) {
        if (ioctl(fd, IOCTL_ANE_SUBMIT, &reqs[i]) < 0) {
            return -errno;
        }
    }
    return 0;
}

static void *ane_submitter_main(void *arg) {
    ane_submitter_t *s = (ane_submitter_t *)arg;
    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (!s->shutdown && !s->busy) {
            pthread_cond_wait(&s->cv_req, &s->mu);
        }
        if (s->shutdown) {
            pthread_mutex_unlock(&s->mu);
            break;
        }
        const struct drm_ane_submit *reqs = s->reqs;
        int count = s->count;
        pthread_mutex_unlock(&s->mu);

        double t0 = now_ms();
        int err = execute_batch_sync(s->fd, &s->use_batch_ioctl, reqs, count);
        double dt = now_ms() - t0;

        pthread_mutex_lock(&s->mu);
        s->last_err = err;
        s->last_ms = dt;
        s->busy = 0;
        pthread_cond_signal(&s->cv_done);
        pthread_mutex_unlock(&s->mu);
    }
    return NULL;
}

static void ane_submitter_init(ane_submitter_t *s, int fd) {
    memset(s, 0, sizeof(*s));
    s->fd = fd;
    s->use_batch_ioctl = 1;
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv_req, NULL);
    pthread_cond_init(&s->cv_done, NULL);
    pthread_create(&s->thread, NULL, ane_submitter_main, s);
}

static void ane_submitter_destroy(ane_submitter_t *s) {
    pthread_mutex_lock(&s->mu);
    s->shutdown = 1;
    pthread_cond_broadcast(&s->cv_req);
    pthread_mutex_unlock(&s->mu);
    pthread_join(s->thread, NULL);
    pthread_cond_destroy(&s->cv_req);
    pthread_cond_destroy(&s->cv_done);
    pthread_mutex_destroy(&s->mu);
}

static void ane_submitter_launch(ane_submitter_t *s,
                                 const struct drm_ane_submit *reqs, int count) {
    pthread_mutex_lock(&s->mu);
    s->reqs = reqs;
    s->count = count;
    s->busy = 1;
    pthread_cond_signal(&s->cv_req);
    pthread_mutex_unlock(&s->mu);
}

static int ane_submitter_wait(ane_submitter_t *s, double *elapsed_ms) {
    pthread_mutex_lock(&s->mu);
    while (s->busy) {
        pthread_cond_wait(&s->cv_done, &s->mu);
    }
    int err = s->last_err;
    if (elapsed_ms) *elapsed_ms = s->last_ms;
    pthread_mutex_unlock(&s->mu);
    return err;
}

/* ---- Main Context ---- */

#define MAX_SRC_COL_TILES 32 /* up to K = 16384 (Gemma 4 E2B max K = 12288 = 24 tiles) */
#define KRN_BASE_OFF      0x280u /* 16-byte aligned after single TD (0x274) */

struct ane_h13_ctx {
    int             fd;
    int             max_chain_tds;
    ane_slot_t      slots[2];
    ane_bo_t        src_bo;
    pack_pool_t     pool;
    ane_submitter_t submitter;
    ane_h13_stats_t stats;
};

ane_h13_ctx_t *ane_h13_create(const char *dev_path, int max_chain_tds, int num_threads) {
    if (!dev_path) dev_path = "/dev/accel/accel0";
    if (max_chain_tds <= 0) max_chain_tds = 36;
    if (max_chain_tds > ANE_MAX_CHAIN_TDS) max_chain_tds = ANE_MAX_CHAIN_TDS;

    int fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        perror("ane_h13_create: open");
        return NULL;
    }

    ane_h13_ctx_t *ctx = (ane_h13_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        close(fd);
        return NULL;
    }
    ctx->fd = fd;
    ctx->max_chain_tds = max_chain_tds;

    size_t cmd_bytes = KRN_BASE_OFF + (size_t)max_chain_tds * ANE_WEIGHT_BLOB_512;
    size_t out_bytes = (size_t)max_chain_tds * ANE_DST_TILE_BYTES;

    for (int s = 0; s < 2; s++) {
        if (ane_bo_alloc(fd, cmd_bytes, &ctx->slots[s].cmd) < 0 ||
            ane_bo_alloc(fd, out_bytes, &ctx->slots[s].out) < 0) {
            fprintf(stderr, "ane_h13_create: failed to allocate slot %d BOs (cmd=%zu MB)\n",
                    s, cmd_bytes >> 20);
            ane_h13_destroy(ctx);
            return NULL;
        }
        for (int k = 0; k < max_chain_tds; k++) {
            if (ane_bo_alloc(fd, 0x4000u, &ctx->slots[s].btsp[k]) < 0) {
                fprintf(stderr, "ane_h13_create: failed to allocate btsp[%d][%d]\n", s, k);
                ane_h13_destroy(ctx);
                return NULL;
            }
            ctx->slots[s].btsp_cached_col[k] = -1;
            struct drm_ane_submit *req = &ctx->slots[s].reqs[k];
            memset(req, 0, sizeof(*req));
            req->tsk_size    = (uint64_t)KRN_BASE_OFF + (uint64_t)k * ANE_WEIGHT_BLOB_512;
            req->td_count    = 1u;
            req->td_size     = ANE_TD_SIZE;
            req->handles[0]  = ctx->slots[s].cmd.handle;
            req->handles[4]  = ctx->slots[s].out.handle;
            req->handles[5]  = 0; /* filled once src_bo is allocated */
            req->btsp_handle = ctx->slots[s].btsp[k].handle;
            req->pad         = 0;
        }
    }

    if (ane_bo_alloc(fd, (size_t)MAX_SRC_COL_TILES * ANE_SRC_TILE_BYTES, &ctx->src_bo) < 0) {
        fprintf(stderr, "ane_h13_create: failed to allocate src BO\n");
        ane_h13_destroy(ctx);
        return NULL;
    }
    for (int s = 0; s < 2; s++) {
        for (int k = 0; k < max_chain_tds; k++) {
            ctx->slots[s].reqs[k].handles[5] = ctx->src_bo.handle;
        }
    }

    pack_pool_init(&ctx->pool, num_threads);
    ane_submitter_init(&ctx->submitter, fd);
    return ctx;
}

void ane_h13_destroy(ane_h13_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->submitter.fd) {
        ane_submitter_destroy(&ctx->submitter);
    }
    if (ctx->pool.n_workers >= 0) {
        pack_pool_destroy(&ctx->pool);
    }
    for (int s = 0; s < 2; s++) {
        ane_bo_free(ctx->fd, &ctx->slots[s].cmd);
        ane_bo_free(ctx->fd, &ctx->slots[s].out);
        for (int k = 0; k < ctx->max_chain_tds; k++) {
            ane_bo_free(ctx->fd, &ctx->slots[s].btsp[k]);
        }
    }
    ane_bo_free(ctx->fd, &ctx->src_bo);
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

void ane_h13_reset_stats(ane_h13_ctx_t *ctx) {
    if (ctx) memset(&ctx->stats, 0, sizeof(ctx->stats));
}

ane_h13_stats_t ane_h13_get_stats(const ane_h13_ctx_t *ctx) {
    if (!ctx) {
        ane_h13_stats_t z = {0};
        return z;
    }
    return ctx->stats;
}

/* Write input vector x[K] into strided FP16 ANE src BO (32 fp16 stride per channel). */
static void write_src_vector(ane_h13_ctx_t *ctx, const float *x, int K, int n_col_tiles) {
    uint16_t *src = (uint16_t *)ctx->src_bo.ptr;
    for (int ct = 0; ct < n_col_tiles; ct++) {
        uint16_t *tile_src = src + (size_t)ct * (ANE_SRC_TILE_BYTES / 2u);
        int col0 = ct * ANE_TILE_K;
        int cols = (K - col0 < ANE_TILE_K) ? (K - col0) : ANE_TILE_K;
        for (int c = 0; c < cols; c++) {
            tile_src[(size_t)c * ANE_STRIDE_FP16] = fp32_to_fp16_scalar(x[col0 + c]);
        }
        for (int c = cols; c < ANE_TILE_K; c++) {
            tile_src[(size_t)c * ANE_STRIDE_FP16] = 0;
        }
    }
}

/* Prepare a batch of `count` verified td_count=1 GEMM512 submits in slot `s`.
 * All weight blobs live contiguously inside slot->cmd starting at KRN_BASE_OFF;
 * submit k uses tsk_size = KRN_BASE_OFF + k * 0x80000 so the kernel sets
 * bar[KRN] = cmd_iova + KRN_BASE_OFF + k * 0x80000! */
static void prepare_chunk(ane_h13_ctx_t *ctx, int s,
                          const void *W, ane_weight_type_t wtype,
                          int M, int K, int n_col_tiles,
                          int tile_start, int count) {
    ane_slot_t *slot = &ctx->slots[s];

    uint8_t td[ANE_TD_SIZE];
    for (int k = 0; k < count; k++) {
        int g = tile_start + k;
        int c_tile = g % n_col_tiles;
        if (slot->btsp_cached_col[k] != c_tile) {
            uint32_t src_addr = (uint32_t)c_tile * ANE_SRC_TILE_BYTES;
            uint32_t dst_addr = (uint32_t)k * ANE_DST_TILE_BYTES;
            build_gemm512_td(td, 0u, src_addr, dst_addr);
            memcpy(slot->btsp[k].ptr, td, ANE_TD_SIZE);
            slot->btsp_cached_col[k] = c_tile;
        }
    }

    /* Parallel NEON dequant + transpose + pack directly into cmd BO KRN region */
    double t0 = now_ms();
    pack_job_t job = {
        .W = W,
        .wtype = wtype,
        .M = M,
        .K = K,
        .n_col_tiles = n_col_tiles,
        .tile_start = tile_start,
        .tile_count = count,
        .krn_base = slot->cmd.ptr + KRN_BASE_OFF,
    };
    pack_pool_run(&ctx->pool, &job);
    ctx->stats.pack_ms += now_ms() - t0;
}

/* Accumulate chunk outputs from slot `s` into y[M]. */
static void reduce_chunk(ane_h13_ctx_t *ctx, int s,
                         int M, int n_col_tiles,
                         int tile_start, int count,
                         float *y) {
    double t0 = now_ms();
    const uint16_t *out_base = (const uint16_t *)ctx->slots[s].out.ptr;
    for (int k = 0; k < count; k++) {
        int g = tile_start + k;
        int r_tile = g / n_col_tiles;
        int row0 = r_tile * ANE_TILE_M;
        int rows = (M - row0 < ANE_TILE_M) ? (M - row0) : ANE_TILE_M;
        const uint16_t *tile_out = out_base + (size_t)k * (ANE_DST_TILE_BYTES / 2u);
        float *yp = y + row0;
        for (int r = 0; r < rows; r++) {
            yp[r] += fp16_to_fp32_scalar(tile_out[(size_t)r * ANE_STRIDE_FP16]);
        }
    }
    ctx->stats.reduce_ms += now_ms() - t0;
}

int ane_h13_matvec(ane_h13_ctx_t *ctx,
                   const void *W, ane_weight_type_t wtype,
                   int M, int K,
                   const float *x, float *y) {
    if (!ctx || !W || !x || !y || M <= 0 || K <= 0) return -EINVAL;
    int n_row_tiles = (M + ANE_TILE_M - 1) / ANE_TILE_M;
    int n_col_tiles = (K + ANE_TILE_K - 1) / ANE_TILE_K;
    if (n_col_tiles > MAX_SRC_COL_TILES) return -E2BIG;
    int total_tiles = n_row_tiles * n_col_tiles;

    memset(y, 0, (size_t)M * sizeof(float));
    write_src_vector(ctx, x, K, n_col_tiles);

    int chunk_sz = ctx->max_chain_tds;
    int prev_slot = -1;
    int prev_start = 0, prev_count = 0;
    int cur_slot = 0;

    for (int start = 0; start < total_tiles; start += chunk_sz) {
        int count = total_tiles - start;
        if (count > chunk_sz) count = chunk_sz;

        /* Pack chunk `start` into `cur_slot` WHILE ANE runs `prev_slot`! */
        prepare_chunk(ctx, cur_slot, W, wtype, M, K, n_col_tiles, start, count);

        /* Wait for previous ANE batch (if any) and accumulate its outputs */
        if (prev_slot >= 0) {
            double dt = 0.0;
            int err = ane_submitter_wait(&ctx->submitter, &dt);
            ctx->stats.ane_submit_ms += dt;
            if (err < 0) return err;
            reduce_chunk(ctx, prev_slot, M, n_col_tiles, prev_start, prev_count, y);
        }

        /* Launch current batch on ANE asynchronously */
        ane_submitter_launch(&ctx->submitter, ctx->slots[cur_slot].reqs, count);
        ctx->stats.submits++;
        ctx->stats.tiles += (uint64_t)count;

        prev_slot = cur_slot;
        prev_start = start;
        prev_count = count;
        cur_slot ^= 1;
    }

    if (prev_slot >= 0) {
        double dt = 0.0;
        int err = ane_submitter_wait(&ctx->submitter, &dt);
        ctx->stats.ane_submit_ms += dt;
        if (err < 0) return err;
        reduce_chunk(ctx, prev_slot, M, n_col_tiles, prev_start, prev_count, y);
    }
    return 0;
}

int ane_h13_matmul(ane_h13_ctx_t *ctx,
                   const void *W, ane_weight_type_t wtype,
                   int M, int K, int B,
                   const float *X, float *Y) {
    if (!ctx || !W || !X || !Y || M <= 0 || K <= 0 || B <= 0) return -EINVAL;
    if (B == 1) return ane_h13_matvec(ctx, W, wtype, M, K, X, Y);

    /* Pack each weight chunk ONCE, then submit across all B tokens reusing the packed weights! */
    int n_row_tiles = (M + ANE_TILE_M - 1) / ANE_TILE_M;
    int n_col_tiles = (K + ANE_TILE_K - 1) / ANE_TILE_K;
    if (n_col_tiles > MAX_SRC_COL_TILES) return -E2BIG;
    int total_tiles = n_row_tiles * n_col_tiles;

    memset(Y, 0, (size_t)B * (size_t)M * sizeof(float));

    int chunk_sz = ctx->max_chain_tds;
    for (int start = 0; start < total_tiles; start += chunk_sz) {
        int count = total_tiles - start;
        if (count > chunk_sz) count = chunk_sz;

        prepare_chunk(ctx, 0, W, wtype, M, K, n_col_tiles, start, count);

        for (int b = 0; b < B; b++) {
            write_src_vector(ctx, X + (size_t)b * K, K, n_col_tiles);
            double t0 = now_ms();
            int err = execute_batch_sync(ctx->fd, &ctx->submitter.use_batch_ioctl,
                                         ctx->slots[0].reqs, count);
            ctx->stats.ane_submit_ms += now_ms() - t0;
            if (err < 0) return err;
            ctx->stats.submits++;
            ctx->stats.tiles += (uint64_t)count;
            reduce_chunk(ctx, 0, M, n_col_tiles, start, count, Y + (size_t)b * M);
        }
    }
    return 0;
}

int ane_h13_matvec_dual(ane_h13_ctx_t *ctx,
                        const void *W1, ane_weight_type_t t1, int M1,
                        const void *W2, ane_weight_type_t t2, int M2,
                        int K, const float *x, float *y1, float *y2) {
    int err = ane_h13_matvec(ctx, W1, t1, M1, K, x, y1);
    if (err < 0) return err;
    return ane_h13_matvec(ctx, W2, t2, M2, K, x, y2);
}
