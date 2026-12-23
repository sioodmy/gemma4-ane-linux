#include "ane_hwx_replay.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.hwx> [iters=20] [status.json]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int iters = (argc > 2) ? atoi(argv[2]) : 20;
    const char *status_path = (argc > 3) ? argv[3] : NULL;

    double t0 = now_ms();
    ane_hwx_program_t *prog = ane_hwx_load_with_status(path, status_path, "/dev/accel/accel0");
    if (!prog) return 1;
    printf("Loaded H13G HWX '%s' in %.2f ms\n", path, now_ms() - t0);
    printf("  td_count=%u  td_size=0x%x  tsk_size=0x%llx  tensors=%d\n",
           ane_hwx_td_count(prog), ane_hwx_td_size(prog),
           (unsigned long long)ane_hwx_tsk_size(prog),
           ane_hwx_num_tensors(prog));
    for (int i = 0; i < ane_hwx_num_tensors(prog); i++) {
        const ane_hwx_tensor_t *t = ane_hwx_get_tensor(prog, i);
        if (t->geom.valid) {
            printf("  tensor[%2d] BAR=%2d  %-3s  shape=[%d,%d,%d,%d,%d]  rstr=%zu  bytes=%8zu  name=%s\n",
                   i, t->bank, t->geom.direction == 0 ? "IN" : "OUT",
                   t->geom.shape[0], t->geom.shape[1], t->geom.shape[2],
                   t->geom.shape[3], t->geom.shape[4],
                   t->geom.strides[3], t->bytes, t->name);
        } else {
            printf("  tensor[%2d] BAR=%2d  bytes=%8zu  name=%s\n",
                   i, t->bank, t->bytes, t->name);
        }
    }

    /* Warmup */
    int rc = ane_hwx_submit(prog, 1);
    if (rc < 0) {
        fprintf(stderr, "Warmup submit failed: %d\n", rc);
        ane_hwx_free(prog);
        return 1;
    }

    double ts = now_ms();
    for (int i = 0; i < iters; i++) {
        rc = ane_hwx_submit(prog, 1);
        if (rc < 0) {
            fprintf(stderr, "Submit %d failed: %d\n", i, rc);
            ane_hwx_free(prog);
            return 1;
        }
    }
    double avg = (now_ms() - ts) / (double)iters;
    printf("Executed %d fused H13G ANE submits cleanly: %.3f ms/call (%.1f calls/s)\n",
           iters, avg, 1000.0 / avg);

    ane_hwx_free(prog);
    return 0;
}
