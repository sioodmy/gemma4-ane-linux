#define _GNU_SOURCE
#include "ane_hwx_replay.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define ANE_TILE_COUNT_UAPI 0x20
#define DRM_COMMAND_BASE    0x40
#define DRM_ANE_BO_INIT     0x01
#define DRM_ANE_BO_FREE     0x02
#define DRM_ANE_SUBMIT      0x03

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

#define ANE_IOWR(nr, type) _IOWR('d', (DRM_COMMAND_BASE + (nr)), type)
#define IOCTL_ANE_BO_INIT  ANE_IOWR(DRM_ANE_BO_INIT, struct drm_ane_bo_init)
#define IOCTL_ANE_BO_FREE  ANE_IOWR(DRM_ANE_BO_FREE, struct drm_ane_bo_free)
#define IOCTL_ANE_SUBMIT   ANE_IOWR(DRM_ANE_SUBMIT,  struct drm_ane_submit)

typedef struct {
    uint32_t handle;
    size_t   size;
    uint8_t *ptr;
    int      is_scratch;
} hwx_bo_t;

typedef struct {
    char     name[17];
    uint64_t vmaddr;
    uint64_t vmsize;
    uint64_t fileoff;
    uint64_t filesize;
} macho_seg_t;

struct ane_hwx_program {
    int              fd;
    uint64_t         tsk_size;
    uint32_t         td_count;
    uint32_t         td_size;
    hwx_bo_t         bars[ANE_HWX_MAX_BARS];
    hwx_bo_t         btsp;
    ane_hwx_tensor_t tensors[ANE_HWX_MAX_SYMBOLS];
    int              n_tensors;
    struct drm_ane_submit submit_req;
};

static inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static int bo_alloc(int fd, size_t size, hwx_bo_t *bo) {
    size_t aligned = (size + 16383u) & ~16383u;
    if (aligned == 0) aligned = 16384u;
    struct drm_ane_bo_init req = {0};
    req.size = aligned;
    if (ioctl(fd, IOCTL_ANE_BO_INIT, &req) < 0) return -errno;
    void *ptr = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)req.offset);
    if (ptr == MAP_FAILED) {
        int e = -errno;
        struct drm_ane_bo_free f = { .handle = req.handle };
        ioctl(fd, IOCTL_ANE_BO_FREE, &f);
        return e;
    }
    bo->handle = req.handle;
    bo->size   = aligned;
    bo->ptr    = (uint8_t *)ptr;
    return 0;
}

static void bo_free(int fd, hwx_bo_t *bo) {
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

static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

/* ---- Minimal `status.json` parser for LiveInputList / LiveOutputList ---- */

static char *read_text_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    return buf;
}

static int json_find_int(const char *obj, const char *end, const char *key, long long *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= end) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p || p >= end) return -1;
    p++;
    while (p < end && isspace((unsigned char)*p)) p++;
    char *ep = NULL;
    long long v = strtoll(p, &ep, 10);
    if (ep == p || ep > end) return -1;
    *out = v;
    return 0;
}

static int json_find_str(const char *obj, const char *end, const char *key,
                         char *out, size_t out_cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= end) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p || p >= end) return -1;
    p++;
    while (p < end && isspace((unsigned char)*p)) p++;
    if (p >= end || *p != '"') return -1;
    p++;
    const char *q = strchr(p, '"');
    if (!q || q > end) return -1;
    size_t len = (size_t)(q - p);
    if (len >= out_cap) len = out_cap - 1u;
    memcpy(out, p, len);
    out[len] = '\0';
    return 0;
}

static void parse_status_list(ane_hwx_program_t *prog, const char *json,
                              const char *list_key, int direction) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", list_key);
    const char *p = strstr(json, pat);
    if (!p) return;
    p = strchr(p, '[');
    if (!p) return;
    p++;

    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == ']') break;
        if (*p != '{') { p++; continue; }
        const char *obj = p;
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '{') depth++;
            else if (*p == '}') depth--;
            p++;
        }
        const char *end = p;

        char name[128] = {0}, dtype[32] = {0};
        long long batches = 0, channels = 0, depth_d = 0, height = 0, width = 0;
        long long bstr = 0, pstr = 0, dstr = 0, rstr = 0, interleave = 0;
        if (json_find_str(obj, end, "Name", name, sizeof(name)) < 0) continue;
        if (json_find_str(obj, end, "Type", dtype, sizeof(dtype)) < 0) continue;
        if (strcmp(dtype, "Float16") != 0) continue;
        if (json_find_int(obj, end, "Interleave", &interleave) < 0 || interleave != 1) continue;
        if (json_find_int(obj, end, "Batches", &batches) < 0 ||
            json_find_int(obj, end, "Channels", &channels) < 0 ||
            json_find_int(obj, end, "Depth", &depth_d) < 0 ||
            json_find_int(obj, end, "Height", &height) < 0 ||
            json_find_int(obj, end, "Width", &width) < 0 ||
            json_find_int(obj, end, "BatchStride", &bstr) < 0 ||
            json_find_int(obj, end, "PlaneStride", &pstr) < 0 ||
            json_find_int(obj, end, "DepthStride", &dstr) < 0 ||
            json_find_int(obj, end, "RowStride", &rstr) < 0) {
            continue;
        }

        /* Strip trailing "@output" suffix used by coremlcompiler */
        size_t nl = strlen(name);
        if (nl > 7 && strcmp(name + nl - 7, "@output") == 0) {
            name[nl - 7] = '\0';
        }

        for (int i = 0; i < prog->n_tensors; i++) {
            ane_hwx_tensor_t *t = &prog->tensors[i];
            if (strcmp(t->name, name) != 0) continue;
            size_t surf_bytes = (size_t)bstr * (size_t)batches;
            if (batches <= 0 || channels <= 0 || depth_d <= 0 || height <= 0 || width <= 0) break;
            if (surf_bytes > t->bytes) break;
            t->geom.valid = 1;
            t->geom.direction = direction;
            t->geom.shape[0] = (int)batches;
            t->geom.shape[1] = (int)channels;
            t->geom.shape[2] = (int)depth_d;
            t->geom.shape[3] = (int)height;
            t->geom.shape[4] = (int)width;
            t->geom.strides[0] = (size_t)bstr;
            t->geom.strides[1] = (size_t)pstr;
            t->geom.strides[2] = (size_t)dstr;
            t->geom.strides[3] = (size_t)rstr;
            t->geom.strides[4] = 2u;
            t->geom.surface_bytes = surf_bytes;
            break;
        }
    }
}

static void load_status_geometries(ane_hwx_program_t *prog, const char *status_path) {
    char *json = read_text_file(status_path);
    if (!json) return;
    parse_status_list(prog, json, "LiveInputList", 0);
    parse_status_list(prog, json, "LiveOutputList", 1);
    free(json);
}

ane_hwx_program_t *ane_hwx_load(const char *hwx_path, const char *dev_path) {
    return ane_hwx_load_with_status(hwx_path, NULL, dev_path);
}

ane_hwx_program_t *ane_hwx_load_with_status(const char *hwx_path,
                                            const char *status_json_path,
                                            const char *dev_path) {
    if (!hwx_path) return NULL;
    if (!dev_path) dev_path = "/dev/accel/accel0";

    int hfd = open(hwx_path, O_RDONLY | O_CLOEXEC);
    if (hfd < 0) { perror("ane_hwx_load: open hwx"); return NULL; }
    struct stat st;
    if (fstat(hfd, &st) < 0 || st.st_size < 64) { close(hfd); return NULL; }
    size_t fsz = (size_t)st.st_size;
    uint8_t *data = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, hfd, 0);
    close(hfd);
    if (data == MAP_FAILED) { perror("ane_hwx_load: mmap hwx"); return NULL; }

    /* Verify H13G Mach-O header: magic=0xBEEFFACE, cputype=128, cpusubtype=4 */
    uint32_t magic      = rd_u32(data + 0);
    uint32_t cputype    = rd_u32(data + 4);
    uint32_t cpusubtype = rd_u32(data + 8);
    uint32_t ncmds      = rd_u32(data + 16);
    uint32_t sizeofcmds = rd_u32(data + 20);
    if (magic != 0xBEEFFACEu || cputype != 128u || cpusubtype != 4u) {
        fprintf(stderr, "ane_hwx_load: expected H13G HWX (0xBEEFFACE, 128, 4), got (0x%x, %u, %u)\n",
                magic, cputype, cpusubtype);
        munmap(data, fsz);
        return NULL;
    }
    if (32u + sizeofcmds > fsz) {
        fprintf(stderr, "ane_hwx_load: truncated load commands\n");
        munmap(data, fsz);
        return NULL;
    }

    macho_seg_t segs[64];
    int n_segs = 0;
    uint64_t bar_vm[ANE_HWX_MAX_BARS];
    memset(bar_vm, 0, sizeof(bar_vm));
    uint64_t entry = 0;
    uint32_t td_size = 0, td_count = 0;
    int has_thread = 0;
    uint32_t symoff = 0, nsyms = 0, stroff = 0, strsize = 0;

    size_t cur = 32;
    for (uint32_t i = 0; i < ncmds; i++) {
        uint32_t cmd  = rd_u32(data + cur);
        uint32_t csz  = rd_u32(data + cur + 4);
        if (csz < 8 || cur + csz > 32u + sizeofcmds) { munmap(data, fsz); return NULL; }

        if (cmd == 0x19u && csz >= 72 && n_segs < 64) { /* LC_SEGMENT_64 */
            macho_seg_t *s = &segs[n_segs++];
            memset(s, 0, sizeof(*s));
            memcpy(s->name, data + cur + 8, 16);
            s->vmaddr   = rd_u64(data + cur + 24);
            s->vmsize   = rd_u64(data + cur + 32);
            s->fileoff  = rd_u64(data + cur + 40);
            s->filesize = rd_u64(data + cur + 48);
        } else if (cmd == 0x04u && csz >= 0x820u) { /* LC_UNIXTHREAD (H13G flavor 1) */
            uint32_t flavor = rd_u32(data + cur + 8);
            if (flavor == 1u) {
                for (int b = 0; b < ANE_HWX_MAX_BARS; b++) {
                    bar_vm[b] = rd_u64(data + cur + 16 + (size_t)b * 8u);
                }
                entry = rd_u64(data + cur + 0x810u);
                uint32_t first_w_m1 = rd_u32(data + cur + 0x818u);
                td_size  = (first_w_m1 + 1u) * 4u;
                td_count = rd_u32(data + cur + 0x81Cu);
                has_thread = 1;
            }
        } else if (cmd == 0x02u && csz >= 24) { /* LC_SYMTAB */
            symoff  = rd_u32(data + cur + 8);
            nsyms   = rd_u32(data + cur + 12);
            stroff  = rd_u32(data + cur + 16);
            strsize = rd_u32(data + cur + 20);
        }
        cur += csz;
    }

    const macho_seg_t *text_seg = NULL;
    for (int i = 0; i < n_segs; i++) {
        if (strcmp(segs[i].name, "__TEXT") == 0) { text_seg = &segs[i]; break; }
    }
    if (!has_thread || !text_seg || entry != text_seg->vmaddr || bar_vm[0] != text_seg->vmaddr) {
        fprintf(stderr, "ane_hwx_load: missing LC_UNIXTHREAD or __TEXT mismatch\n");
        munmap(data, fsz);
        return NULL;
    }

    int dev_fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (dev_fd < 0) {
        perror("ane_hwx_load: open /dev/accel/accel0");
        munmap(data, fsz);
        return NULL;
    }

    ane_hwx_program_t *prog = (ane_hwx_program_t *)calloc(1, sizeof(*prog));
    prog->fd       = dev_fd;
    prog->tsk_size = bar_vm[1] - bar_vm[0];
    prog->td_count = td_count;
    prog->td_size  = td_size;

    if (bo_alloc(dev_fd, (size_t)text_seg->filesize + 1u, &prog->bars[0]) < 0) {
        fprintf(stderr, "ane_hwx_load: failed to allocate BAR0 (%llu bytes)\n",
                (unsigned long long)text_seg->filesize);
        ane_hwx_free(prog);
        munmap(data, fsz);
        return NULL;
    }
    memcpy(prog->bars[0].ptr, data + text_seg->fileoff, (size_t)text_seg->filesize);

    if (bo_alloc(dev_fd, td_size, &prog->btsp) < 0) {
        ane_hwx_free(prog);
        munmap(data, fsz);
        return NULL;
    }
    memcpy(prog->btsp.ptr, data + text_seg->fileoff, td_size);
    uint32_t w0 = rd_u32(prog->btsp.ptr);
    w0 = (w0 & ~(0xFFu << 16)) | (64u << 16); /* ANE_FIFO_NID = 0x40 */
    memcpy(prog->btsp.ptr, &w0, 4);

    for (int b = 2; b < ANE_HWX_MAX_BARS; b++) {
        if (bar_vm[b] == 0) continue;
        const macho_seg_t *owner = NULL;
        for (int i = 0; i < n_segs; i++) {
            if (segs[i].vmaddr == bar_vm[b] && segs[i].vmsize > 0) {
                owner = &segs[i];
                break;
            }
        }
        if (!owner) {
            fprintf(stderr, "ane_hwx_load: BAR %d vmaddr 0x%llx has no owning segment\n",
                    b, (unsigned long long)bar_vm[b]);
            ane_hwx_free(prog);
            munmap(data, fsz);
            return NULL;
        }
        if (bo_alloc(dev_fd, (size_t)owner->vmsize, &prog->bars[b]) < 0) {
            fprintf(stderr, "ane_hwx_load: failed to allocate BAR %d (%llu bytes)\n",
                    b, (unsigned long long)owner->vmsize);
            ane_hwx_free(prog);
            munmap(data, fsz);
            return NULL;
        }
        prog->bars[b].is_scratch = (strcmp(owner->name, "__DATA") == 0) ? 1 : 0;
        if (owner->filesize > 0) {
            memcpy(prog->bars[b].ptr, data + owner->fileoff, (size_t)owner->filesize);
        } else {
            memset(prog->bars[b].ptr, 0, prog->bars[b].size);
        }
    }

    if (nsyms > 0 && (size_t)symoff + (size_t)nsyms * 16u <= fsz &&
        (size_t)stroff + (size_t)strsize <= fsz) {
        const char *strtab = (const char *)(data + stroff);
        for (uint32_t i = 0; i < nsyms && prog->n_tensors < ANE_HWX_MAX_SYMBOLS; i++) {
            const uint8_t *sp = data + symoff + (size_t)i * 16u;
            uint32_t n_strx = rd_u32(sp + 0);
            uint8_t  n_type = sp[4];
            uint64_t n_val  = rd_u64(sp + 8);
            if (n_type != 15u || n_strx >= strsize) continue;
            for (int b = 2; b < ANE_HWX_MAX_BARS; b++) {
                if (bar_vm[b] == n_val && prog->bars[b].handle) {
                    ane_hwx_tensor_t *t = &prog->tensors[prog->n_tensors++];
                    memset(t, 0, sizeof(*t));
                    snprintf(t->name, sizeof(t->name), "%s", strtab + n_strx);
                    t->bank = b;
                    t->bytes = prog->bars[b].size;
                    t->is_surface = !prog->bars[b].is_scratch;
                    t->geom.direction = -1;
                    break;
                }
            }
        }
    }

    if (status_json_path && status_json_path[0]) {
        load_status_geometries(prog, status_json_path);
    }

    memset(&prog->submit_req, 0, sizeof(prog->submit_req));
    prog->submit_req.tsk_size    = prog->tsk_size;
    prog->submit_req.td_count    = prog->td_count;
    prog->submit_req.td_size     = prog->td_size;
    prog->submit_req.btsp_handle = prog->btsp.handle;
    for (int b = 0; b < ANE_HWX_MAX_BARS; b++) {
        if (b == 1) continue;
        prog->submit_req.handles[b] = prog->bars[b].handle;
    }

    munmap(data, fsz);
    return prog;
}

void ane_hwx_free(ane_hwx_program_t *prog) {
    if (!prog) return;
    for (int b = 0; b < ANE_HWX_MAX_BARS; b++) bo_free(prog->fd, &prog->bars[b]);
    bo_free(prog->fd, &prog->btsp);
    if (prog->fd >= 0) close(prog->fd);
    free(prog);
}

uint32_t ane_hwx_td_count(const ane_hwx_program_t *prog) { return prog ? prog->td_count : 0; }
uint32_t ane_hwx_td_size(const ane_hwx_program_t *prog)  { return prog ? prog->td_size  : 0; }
uint64_t ane_hwx_tsk_size(const ane_hwx_program_t *prog) { return prog ? prog->tsk_size : 0; }
int ane_hwx_num_tensors(const ane_hwx_program_t *prog)   { return prog ? prog->n_tensors : 0; }

const ane_hwx_tensor_t *ane_hwx_get_tensor(const ane_hwx_program_t *prog, int idx) {
    if (!prog || idx < 0 || idx >= prog->n_tensors) return NULL;
    return &prog->tensors[idx];
}

const ane_hwx_tensor_t *ane_hwx_find_tensor(const ane_hwx_program_t *prog, const char *name) {
    if (!prog || !name) return NULL;
    for (int i = 0; i < prog->n_tensors; i++) {
        if (strcmp(prog->tensors[i].name, name) == 0) return &prog->tensors[i];
    }
    return NULL;
}

void *ane_hwx_surface_by_bank(ane_hwx_program_t *prog, int bank, size_t *out_bytes) {
    if (!prog || bank < 2 || bank >= ANE_HWX_MAX_BARS || !prog->bars[bank].ptr) return NULL;
    if (out_bytes) *out_bytes = prog->bars[bank].size;
    return prog->bars[bank].ptr;
}

void *ane_hwx_surface_by_name(ane_hwx_program_t *prog, const char *name, size_t *out_bytes) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t) return NULL;
    return ane_hwx_surface_by_bank(prog, t->bank, out_bytes);
}

int ane_hwx_zero_surface(ane_hwx_program_t *prog, const char *name) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t) return -ENOENT;
    uint8_t *dst = prog->bars[t->bank].ptr;
    size_t sz = t->geom.valid ? t->geom.surface_bytes : t->bytes;
    memset(dst, 0, sz);
    return 0;
}

int ane_hwx_write_input_f16(ane_hwx_program_t *prog, const char *name, const uint16_t *src) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || !src) return -EINVAL;
    const ane_hwx_geom_t *g = &t->geom;
    uint8_t *dst = prog->bars[t->bank].ptr;
    const int B = g->shape[0], C = g->shape[1], D = g->shape[2], H = g->shape[3], W = g->shape[4];
    const size_t row_bytes = (size_t)W * 2u;
    size_t idx = 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                uint8_t *base = dst + (size_t)b * g->strides[0]
                                    + (size_t)c * g->strides[1]
                                    + (size_t)d * g->strides[2];
                for (int h = 0; h < H; h++) {
                    memcpy(base + (size_t)h * g->strides[3], src + idx, row_bytes);
                    idx += (size_t)W;
                }
            }
        }
    }
    return 0;
}

int ane_hwx_write_input_f32(ane_hwx_program_t *prog, const char *name, const float *src) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || !src) return -EINVAL;
    const ane_hwx_geom_t *g = &t->geom;
    uint8_t *dst = prog->bars[t->bank].ptr;
    const int B = g->shape[0], C = g->shape[1], D = g->shape[2], H = g->shape[3], W = g->shape[4];
    uint16_t row_buf[16384];
    if (W > 16384) return -E2BIG;
    size_t idx = 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                uint8_t *base = dst + (size_t)b * g->strides[0]
                                    + (size_t)c * g->strides[1]
                                    + (size_t)d * g->strides[2];
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) row_buf[w] = f32_to_f16(src[idx + w]);
                    memcpy(base + (size_t)h * g->strides[3], row_buf, (size_t)W * 2u);
                    idx += (size_t)W;
                }
            }
        }
    }
    return 0;
}

int ane_hwx_read_output_f16(const ane_hwx_program_t *prog, const char *name, uint16_t *dst) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || !dst) return -EINVAL;
    const ane_hwx_geom_t *g = &t->geom;
    const uint8_t *src = prog->bars[t->bank].ptr;
    const int B = g->shape[0], C = g->shape[1], D = g->shape[2], H = g->shape[3], W = g->shape[4];
    const size_t row_bytes = (size_t)W * 2u;
    size_t idx = 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                const uint8_t *base = src + (size_t)b * g->strides[0]
                                          + (size_t)c * g->strides[1]
                                          + (size_t)d * g->strides[2];
                for (int h = 0; h < H; h++) {
                    memcpy(dst + idx, base + (size_t)h * g->strides[3], row_bytes);
                    idx += (size_t)W;
                }
            }
        }
    }
    return 0;
}

int ane_hwx_read_output_f32(const ane_hwx_program_t *prog, const char *name, float *dst) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || !dst) return -EINVAL;
    const ane_hwx_geom_t *g = &t->geom;
    const uint8_t *src = prog->bars[t->bank].ptr;
    const int B = g->shape[0], C = g->shape[1], D = g->shape[2], H = g->shape[3], W = g->shape[4];
    size_t idx = 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                const uint8_t *base = src + (size_t)b * g->strides[0]
                                          + (size_t)c * g->strides[1]
                                          + (size_t)d * g->strides[2];
                for (int h = 0; h < H; h++) {
                    const uint16_t *rp = (const uint16_t *)(base + (size_t)h * g->strides[3]);
                    for (int w = 0; w < W; w++) dst[idx + w] = f16_to_f32(rp[w]);
                    idx += (size_t)W;
                }
            }
        }
    }
    return 0;
}

int ane_hwx_write_cache_rows_f16(ane_hwx_program_t *prog, const char *name,
                                 const uint16_t *src, int offset, int count) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || !src) return -EINVAL;
    const ane_hwx_geom_t *g = &t->geom;
    const int B = g->shape[0], C = g->shape[1], D = g->shape[2], H = g->shape[3], W = g->shape[4];
    if (offset < 0 || count <= 0 || offset + count > H) return -EINVAL;
    uint8_t *dst = prog->bars[t->bank].ptr;
    const size_t row_bytes = (size_t)W * 2u;
    size_t idx = 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                uint8_t *base = dst + (size_t)b * g->strides[0]
                                    + (size_t)c * g->strides[1]
                                    + (size_t)d * g->strides[2];
                for (int r = 0; r < count; r++) {
                    memcpy(base + (size_t)(offset + r) * g->strides[3], src + idx, row_bytes);
                    idx += (size_t)W;
                }
            }
        }
    }
    return 0;
}

int ane_hwx_read_cache_prefix_f16(const ane_hwx_program_t *prog, const char *name,
                                  uint16_t *dst, int count) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || !dst) return -EINVAL;
    const ane_hwx_geom_t *g = &t->geom;
    const int B = g->shape[0], C = g->shape[1], D = g->shape[2], H = g->shape[3], W = g->shape[4];
    if (count <= 0 || count > H) return -EINVAL;
    const uint8_t *src = prog->bars[t->bank].ptr;
    const size_t row_bytes = (size_t)W * 2u;
    size_t idx = 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                const uint8_t *base = src + (size_t)b * g->strides[0]
                                          + (size_t)c * g->strides[1]
                                          + (size_t)d * g->strides[2];
                for (int r = 0; r < count; r++) {
                    memcpy(dst + idx, base + (size_t)r * g->strides[3], row_bytes);
                    idx += (size_t)W;
                }
            }
        }
    }
    return 0;
}

int ane_hwx_submit(ane_hwx_program_t *prog, int clear_scratch) {
    if (!prog) return -EINVAL;
    if (clear_scratch) {
        for (int b = 2; b < ANE_HWX_MAX_BARS; b++) {
            if (prog->bars[b].is_scratch && prog->bars[b].ptr) {
                memset(prog->bars[b].ptr, 0, prog->bars[b].size);
            }
        }
    }
    if (ioctl(prog->fd, IOCTL_ANE_SUBMIT, &prog->submit_req) < 0) {
        return -errno;
    }
    return 0;
}

int ane_hwx_argmax_row_f16(const ane_hwx_program_t *prog, const char *name,
                           int row, int *out_idx, float *out_val) {
    const ane_hwx_tensor_t *t = ane_hwx_find_tensor(prog, name);
    if (!t || !t->geom.valid || row < 0 || row >= t->geom.shape[3]) return -EINVAL;
    const uint8_t *base = prog->bars[t->bank].ptr;
    const uint16_t *rp = (const uint16_t *)(base + (size_t)row * t->geom.strides[3]);
    int W = t->geom.shape[4];
    int best_i = 0;
    float best_v = f16_to_f32(rp[0]);
    for (int w = 1; w < W; w++) {
        float v = f16_to_f32(rp[w]);
        if (v > best_v) { best_v = v; best_i = w; }
    }
    if (out_idx) *out_idx = best_i;
    if (out_val) *out_val = best_v;
    return 0;
}
