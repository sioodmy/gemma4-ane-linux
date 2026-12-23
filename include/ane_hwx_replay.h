#ifndef ANE_HWX_REPLAY_H
#define ANE_HWX_REPLAY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native Linux C H13G (Apple M1) fused `.hwx` Mach-O loader and resident
 * `/dev/accel/accel0` executor with `status.json` surface-geometry transport.
 *
 * Parses an Apple H13G HWX container (magic 0xBEEFFACE, cputype=128,
 * cpusubtype=4), allocates persistent resident DRM GEM BOs for `__TEXT`,
 * coefficients, scratch, and all I/O tensor surfaces, patches the bootstrap
 * task descriptor's network ID to ANE_FIFO_NID (0x40), and executes the
 * entire fused multi-layer program in ONE `DRM_IOCTL_ANE_SUBMIT` call.
 *
 * Optionally parses `coremlcompiler`'s `status.json` to expose exact compiler
 * tensor shapes (B, C, D, H, W) and byte strides (Batch, Plane, Depth, Row, 2)
 * for zero-guesswork resident FP16 I/O and prefix-only KV cache updates.
 */

#define ANE_HWX_MAX_BARS    32
#define ANE_HWX_MAX_SYMBOLS 64

typedef struct {
    int      valid;
    int      direction;   /* 0 = input, 1 = output, -1 = unknown */
    int      shape[5];    /* [Batches, Channels, Depth, Height, Width] */
    size_t   strides[5];  /* byte strides [Batch, Plane, Depth, Row, 2] */
    size_t   surface_bytes;
} ane_hwx_geom_t;

typedef struct {
    char           name[128];
    int            bank;        /* BAR index 2..31 */
    size_t         bytes;       /* allocated BO size */
    int            is_surface;  /* 1 = external I/O surface (filesize == 0) */
    ane_hwx_geom_t geom;
} ane_hwx_tensor_t;

typedef struct ane_hwx_program ane_hwx_program_t;

/* Load an H13G `.hwx` binary from disk onto `/dev/accel/accel0`. */
ane_hwx_program_t *ane_hwx_load(const char *hwx_path, const char *dev_path);

/* Load an H13G `.hwx` binary + parse `status.json` surface geometries.
 * `status_json_path` may be NULL (falls back to Mach-O symbol names only). */
ane_hwx_program_t *ane_hwx_load_with_status(const char *hwx_path,
                                            const char *status_json_path,
                                            const char *dev_path);

void ane_hwx_free(ane_hwx_program_t *prog);

/* Introspection */
uint32_t ane_hwx_td_count(const ane_hwx_program_t *prog);
uint32_t ane_hwx_td_size(const ane_hwx_program_t *prog);
uint64_t ane_hwx_tsk_size(const ane_hwx_program_t *prog);
int      ane_hwx_num_tensors(const ane_hwx_program_t *prog);
const ane_hwx_tensor_t *ane_hwx_get_tensor(const ane_hwx_program_t *prog, int idx);
const ane_hwx_tensor_t *ane_hwx_find_tensor(const ane_hwx_program_t *prog, const char *name);

/* Direct zero-copy pointer to a resident surface BO by symbol name or BAR bank */
void  *ane_hwx_surface_by_name(ane_hwx_program_t *prog, const char *name, size_t *out_bytes);
void  *ane_hwx_surface_by_bank(ane_hwx_program_t *prog, int bank, size_t *out_bytes);

/* Resident FP16 surface transport honoring exact `status.json` strides.
 * All functions return 0 on success or negative errno. */
int ane_hwx_zero_surface(ane_hwx_program_t *prog, const char *name);
int ane_hwx_write_input_f16(ane_hwx_program_t *prog, const char *name, const uint16_t *src);
int ane_hwx_write_input_f32(ane_hwx_program_t *prog, const char *name, const float *src);
int ane_hwx_read_output_f16(const ane_hwx_program_t *prog, const char *name, uint16_t *dst);
int ane_hwx_read_output_f32(const ane_hwx_program_t *prog, const char *name, float *dst);

/* Resident KV-cache helpers: write/read only Height rows [offset .. offset+count-1]
 * across all (B, C, D) planes directly in the hardware surface BO. */
int ane_hwx_write_cache_rows_f16(ane_hwx_program_t *prog, const char *name,
                                 const uint16_t *src, int offset, int count);
int ane_hwx_read_cache_prefix_f16(const ane_hwx_program_t *prog, const char *name,
                                  uint16_t *dst, int count);

/* Direct zero-copy FP16 argmax over one Height row of a mapped output surface. */
int ane_hwx_argmax_row_f16(const ane_hwx_program_t *prog, const char *name,
                           int row, int *out_idx, float *out_val);

/* Execute the entire fused HWX program synchronously on M1 ANE in 1 ioctl.
 * Zeroes scratch BOs if `clear_scratch` is non-zero. Returns 0 or -errno. */
int ane_hwx_submit(ane_hwx_program_t *prog, int clear_scratch);

#ifdef __cplusplus
}
#endif

#endif /* ANE_HWX_REPLAY_H */
