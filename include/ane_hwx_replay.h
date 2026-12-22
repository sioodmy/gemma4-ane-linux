#ifndef ANE_HWX_REPLAY_H
#define ANE_HWX_REPLAY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native Linux C H13G (Apple M1) fused `.hwx` Mach-O loader and resident
 * `/dev/accel/accel0` executor.
 *
 * Parses an Apple H13G HWX container (magic 0xBEEFFACE, cputype=128,
 * cpusubtype=4), allocates persistent resident DRM GEM BOs for `__TEXT`,
 * coefficients, scratch, and all I/O tensor surfaces, patches the bootstrap
 * task descriptor's network ID to ANE_FIFO_NID (0x40), and executes the
 * entire fused multi-layer program in ONE `DRM_IOCTL_ANE_SUBMIT` call.
 *
 * End users on Linux NEVER need macOS or dual-boot once a compact weight-free
 * `.hwx` template kit is reconstructed with public HuggingFace weights.
 */

#define ANE_HWX_MAX_BARS    32
#define ANE_HWX_MAX_SYMBOLS 64

typedef struct {
    char     name[128];
    int      bank;        /* BAR index 2..31 */
    size_t   bytes;       /* allocated BO size */
    int      is_surface;  /* 1 = external I/O surface (filesize == 0) */
} ane_hwx_tensor_t;

typedef struct ane_hwx_program ane_hwx_program_t;

/* Load an H13G `.hwx` binary from disk onto `/dev/accel/accel0`. */
ane_hwx_program_t *ane_hwx_load(const char *hwx_path, const char *dev_path);
void ane_hwx_free(ane_hwx_program_t *prog);

/* Introspection */
uint32_t ane_hwx_td_count(const ane_hwx_program_t *prog);
uint32_t ane_hwx_td_size(const ane_hwx_program_t *prog);
uint64_t ane_hwx_tsk_size(const ane_hwx_program_t *prog);
int      ane_hwx_num_tensors(const ane_hwx_program_t *prog);
const ane_hwx_tensor_t *ane_hwx_get_tensor(const ane_hwx_program_t *prog, int idx);

/* Direct zero-copy pointer to a resident surface BO by symbol name or BAR bank */
void  *ane_hwx_surface_by_name(ane_hwx_program_t *prog, const char *name, size_t *out_bytes);
void  *ane_hwx_surface_by_bank(ane_hwx_program_t *prog, int bank, size_t *out_bytes);

/* Execute the entire fused HWX program synchronously on M1 ANE in 1 ioctl.
 * Zeroes scratch BOs if `clear_scratch` is non-zero. Returns 0 or -errno. */
int ane_hwx_submit(ane_hwx_program_t *prog, int clear_scratch);

#ifdef __cplusplus
}
#endif

#endif /* ANE_HWX_REPLAY_H */
