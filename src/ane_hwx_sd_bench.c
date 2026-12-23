#define _GNU_SOURCE
#include "ane_hwx_replay.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/*
 * Live hardware benchmark for the full 5-program fused H13G `.hwx` + DFlash
 * speculative-decoding cycle on `/dev/accel/accel0`:
 *   target_0 -> target_14 -> head (verify B=8) + projector + draft (propose 7)
 *
 * Uses exact `status.json` tensor geometry transport from `ane_hwx_replay.c`.
 */
static int load_prog(const char *root, const char *name, ane_hwx_program_t **out) {
    char hwx[1024], st[1024];
    snprintf(hwx, sizeof(hwx), "%s/programs/%s/hwx/model.hwx", root, name);
    snprintf(st,  sizeof(st),  "%s/programs/%s/status.json",   root, name);
    double t0 = now_ms();
    ane_hwx_program_t *p = ane_hwx_load_with_status(hwx, st, "/dev/accel/accel0");
    if (!p) return -1;
    printf("Loaded %-10s (%4u TDs, %2d tensors) in %5.1f ms\n",
           name, ane_hwx_td_count(p), ane_hwx_num_tensors(p), now_ms() - t0);
    *out = p;
    return 0;
}

int main(int argc, char **argv) {
    const char *root = (argc > 1)
        ? argv[1]
        : "/home/sioodmy/.local/share/qwen-ane/qwen3-runtime/.asahi/m1-full-ane-cache";
    int cycles = (argc > 2) ? atoi(argv[2]) : 20;

    ane_hwx_program_t *t0 = NULL, *t14 = NULL, *proj = NULL, *draft = NULL, *head = NULL;
    if (load_prog(root, "target_0",  &t0)   < 0 ||
        load_prog(root, "target_14", &t14)  < 0 ||
        load_prog(root, "projector", &proj) < 0 ||
        load_prog(root, "draft",     &draft)< 0 ||
        load_prog(root, "head",      &head) < 0) {
        fprintf(stderr, "Failed to load H13G stack from %s\n", root);
        return 1;
    }

    /* Zero resident KV caches once */
    ane_hwx_zero_surface(t0,    "cache_k");
    ane_hwx_zero_surface(t0,    "cache_v");
    ane_hwx_zero_surface(t14,   "cache_k");
    ane_hwx_zero_surface(t14,   "cache_v");
    ane_hwx_zero_surface(draft, "cache_k");
    ane_hwx_zero_surface(draft, "cache_v");

    /* Allocate small host buffers for real hidden/cos/sin/mask surface transport */
    uint16_t hidden[8 * 1024];
    uint16_t cos_b[8 * 128], sin_b[8 * 128];
    uint16_t mask_b[8 * 264];
    uint16_t feat_b[8 * 3072];
    memset(hidden, 0, sizeof(hidden));
    memset(sin_b,  0, sizeof(sin_b));
    memset(feat_b, 0, sizeof(feat_b));
    for (int i = 0; i < 8 * 128; i++) cos_b[i] = 0x3C00u; /* fp16 1.0 */
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 264; c++) {
            mask_b[r * 264 + c] = (c < 16 || (c >= 256 && c - 256 <= r)) ? 0x0000u : 0xF0E2u; /* -10000 fp16 */
        }
    }

    /* Warmup */
    ane_hwx_write_input_f16(t0, "hidden", hidden);
    ane_hwx_write_input_f16(t0, "cos", cos_b);
    ane_hwx_write_input_f16(t0, "sin", sin_b);
    ane_hwx_write_input_f16(t0, "mask", mask_b);
    ane_hwx_submit(t0, 1);
    ane_hwx_read_output_f16(t0, "hidden_out", hidden);

    ane_hwx_write_input_f16(t14, "hidden", hidden);
    ane_hwx_write_input_f16(t14, "cos", cos_b);
    ane_hwx_write_input_f16(t14, "sin", sin_b);
    ane_hwx_write_input_f16(t14, "mask", mask_b);
    ane_hwx_submit(t14, 1);
    ane_hwx_read_output_f16(t14, "hidden_out", hidden);

    ane_hwx_write_input_f16(head, "hidden", hidden);
    ane_hwx_submit(head, 1);

    ane_hwx_write_input_f16(proj, "features", feat_b);
    ane_hwx_write_input_f16(proj, "cos", cos_b);
    ane_hwx_write_input_f16(proj, "sin", sin_b);
    ane_hwx_submit(proj, 1);

    ane_hwx_write_input_f16(draft, "hidden", hidden);
    ane_hwx_write_input_f16(draft, "cos", cos_b);
    ane_hwx_write_input_f16(draft, "sin", sin_b);
    ane_hwx_write_input_f16(draft, "mask", mask_b);
    ane_hwx_submit(draft, 1);

    /* Timed full speculative-decode cycles (verify B=8 + head + proj + draft B=8) */
    double ms_t0 = 0, ms_t14 = 0, ms_head = 0, ms_proj = 0, ms_draft = 0, ms_arg = 0;
    double wall0 = now_ms();
    for (int i = 0; i < cycles; i++) {
        double a = now_ms();
        ane_hwx_write_input_f16(t0, "hidden", hidden);
        ane_hwx_write_input_f16(t0, "cos", cos_b);
        ane_hwx_write_input_f16(t0, "sin", sin_b);
        ane_hwx_write_input_f16(t0, "mask", mask_b);
        ane_hwx_submit(t0, 1);
        ane_hwx_read_output_f16(t0, "hidden_out", hidden);
        double b = now_ms(); ms_t0 += b - a;

        ane_hwx_write_input_f16(t14, "hidden", hidden);
        ane_hwx_write_input_f16(t14, "cos", cos_b);
        ane_hwx_write_input_f16(t14, "sin", sin_b);
        ane_hwx_write_input_f16(t14, "mask", mask_b);
        ane_hwx_submit(t14, 1);
        ane_hwx_read_output_f16(t14, "hidden_out", hidden);
        double c = now_ms(); ms_t14 += c - b;

        ane_hwx_write_input_f16(head, "hidden", hidden);
        ane_hwx_submit(head, 1);
        double d = now_ms(); ms_head += d - c;

        /* Mapped FP16 argmax over row 0 across logits0..logits18 (151936 vocab) */
        int best_id = 0;
        float best_v = -1e30f;
        char lname[32];
        for (int k = 0; k < 19; k++) {
            snprintf(lname, sizeof(lname), "logits%d", k);
            int idx = 0; float val = 0.0f;
            if (ane_hwx_argmax_row_f16(head, lname, 0, &idx, &val) == 0 && val > best_v) {
                best_v = val; best_id = k * 8192 + idx;
            }
        }
        (void)best_id;
        double e = now_ms(); ms_arg += e - d;

        ane_hwx_write_input_f16(proj, "features", feat_b);
        ane_hwx_write_input_f16(proj, "cos", cos_b);
        ane_hwx_write_input_f16(proj, "sin", sin_b);
        ane_hwx_submit(proj, 1);
        double f = now_ms(); ms_proj += f - e;

        ane_hwx_write_input_f16(draft, "hidden", hidden);
        ane_hwx_write_input_f16(draft, "cos", cos_b);
        ane_hwx_write_input_f16(draft, "sin", sin_b);
        ane_hwx_write_input_f16(draft, "mask", mask_b);
        ane_hwx_submit(draft, 1);
        double g = now_ms(); ms_draft += g - f;
    }
    double cycle_ms = (now_ms() - wall0) / (double)cycles;
    printf("\n=== Full C-native fused H13G .hwx + DFlash cycle (%d iters, resident BOs) ===\n", cycles);
    printf("  target_0  (14L, B=8):  %6.3f ms\n", ms_t0 / cycles);
    printf("  target_14 (14L, B=8):  %6.3f ms\n", ms_t14 / cycles);
    printf("  head      (152k, B=8): %6.3f ms\n", ms_head / cycles);
    printf("  argmax    (152k FP16): %6.3f ms\n", ms_arg / cycles);
    printf("  projector (3L taps):   %6.3f ms\n", ms_proj / cycles);
    printf("  draft     (3L, B=8):   %6.3f ms\n", ms_draft / cycles);
    printf("  TOTAL cycle:           %6.3f ms (%.1f cycles/s)\n", cycle_ms, 1000.0 / cycle_ms);
    printf("  Projected tok/s at avg acceptance:\n");
    printf("    2.0 tok/cycle: %.1f tok/s\n", 2.0 * 1000.0 / cycle_ms);
    printf("    3.0 tok/cycle: %.1f tok/s\n", 3.0 * 1000.0 / cycle_ms);
    printf("    4.0 tok/cycle: %.1f tok/s\n", 4.0 * 1000.0 / cycle_ms);
    printf("    5.0 tok/cycle: %.1f tok/s\n", 5.0 * 1000.0 / cycle_ms);
    printf("    6.0 tok/cycle: %.1f tok/s\n", 6.0 * 1000.0 / cycle_ms);

    ane_hwx_free(draft);
    ane_hwx_free(proj);
    ane_hwx_free(head);
    ane_hwx_free(t14);
    ane_hwx_free(t0);
    return 0;
}
