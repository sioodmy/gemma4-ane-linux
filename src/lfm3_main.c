#define _GNU_SOURCE
#include "lfm3_ane.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -m <path>         Target GGUF (default: models/LFM3-1.7B-QAD-Q4_0.gguf)\n"
        "  --draft <path>    DFlash2 draft GGUF (default: models/LFM3-1.7B-DFlash2-Q4_0.gguf)\n"
        "  --backend <mode>  cpu | ane | hwx (default: cpu)\n"
        "  --programs <dir>  H13G programs dir (for --backend hwx)\n"
        "  --spec            Enable DFlash2 speculative decoding\n"
        "  --draft-len <n>   Draft tokens per step (1..15, default: 7)\n"
        "  --think           Allow <think> block instead of prefilling empty <think></think>\n"
        "  --raw             Pass prompt directly without chat template\n"
        "  --verify          Verify ANE vs CPU cosine similarity (and AR vs DFlash2 match)\n"
        "  -p <text>         User prompt\n"
        "  -n <tokens>       Max generated tokens (default: 48)\n"
        "  -t <threads>      NEON worker threads (default: 4)\n",
        prog);
}

static int run_ar(lfm3_model_t *m, const int32_t *prompt_ids, int n_prompt,
                  int max_gen, int print_out, int32_t *out_ids,
                  double *prefill_ms, double *decode_ms) {
    const lfm3_config_t *c = lfm3_config(m);
    const tokenizer_t *tok = lfm3_tokenizer(m);
    float *logits = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    lfm3_reset_state(m);

    double t0 = now_ms();
    int pos = 0;
    for (int i = 0; i < n_prompt; i++) {
        lfm3_forward_token(m, prompt_ids[i], pos, (i == n_prompt - 1) ? logits : NULL);
        pos++;
    }
    *prefill_ms = now_ms() - t0;

    double t1 = now_ms();
    int gen = 0;
    char buf[256];
    for (int i = 0; i < max_gen; i++) {
        int32_t next = lfm3_argmax(logits, c->vocab_size);
        if (out_ids) out_ids[gen] = next;
        gen++;
        if (print_out && next != c->eos_id) {
            tokenizer_decode_token(tok, next, buf, sizeof(buf));
            fputs(buf, stdout);
            fflush(stdout);
        }
        if (next == c->eos_id) break;
        if (i + 1 < max_gen) {
            lfm3_forward_token(m, next, pos++, logits);
        }
    }
    *decode_ms = now_ms() - t1;
    free(logits);
    return gen;
}

static int run_spec(lfm3_model_t *m, const int32_t *prompt_ids, int n_prompt,
                    int max_gen, int draft_len, int print_out, int32_t *out_ids,
                    double *prefill_ms, double *decode_ms,
                    int *out_steps, int *out_proposed, int *out_accepted) {
    const lfm3_config_t *c = lfm3_config(m);
    const tokenizer_t *tok = lfm3_tokenizer(m);
    float *logits = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    float *next_logits = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    int32_t draft[LFM3_BLOCK_SIZE];
    int32_t accepted[LFM3_BLOCK_SIZE];
    lfm3_reset_state(m);

    double t0 = now_ms();
    int pos = 0;
    for (int i = 0; i < n_prompt; i++) {
        lfm3_forward_token(m, prompt_ids[i], pos, (i == n_prompt - 1) ? logits : NULL);
        lfm3_draft_sync_pos(m, pos);
        pos++;
    }
    *prefill_ms = now_ms() - t0;

    int32_t anchor_id = prompt_ids[n_prompt - 1];
    int anchor_pos = pos - 1;
    int gen = 0, steps = 0, proposed = 0, total_acc = 0;
    char buf[256];

    double t1 = now_ms();
    while (gen < max_gen) {
        int want = draft_len;
        if (gen + want + 1 > max_gen) want = max_gen - gen - 1;
        if (want <= 0) {
            int32_t next = lfm3_argmax(logits, c->vocab_size);
            if (out_ids) out_ids[gen] = next;
            gen++;
            if (print_out && next != c->eos_id) {
                tokenizer_decode_token(tok, next, buf, sizeof(buf));
                fputs(buf, stdout);
                fflush(stdout);
            }
            break;
        }

        int nd = lfm3_draft_block(m, anchor_id, anchor_pos, want, draft);
        int na = lfm3_verify_draft(m, anchor_pos, logits, draft, nd, accepted, next_logits);
        steps++;
        proposed += nd;
        total_acc += (na - 1); /* tokens beyond the guaranteed 1 correction/bonus token */

        int hit_eos = 0;
        for (int i = 0; i < na && gen < max_gen; i++) {
            int32_t t = accepted[i];
            if (out_ids) out_ids[gen] = t;
            gen++;
            if (print_out && t != c->eos_id) {
                tokenizer_decode_token(tok, t, buf, sizeof(buf));
                fputs(buf, stdout);
                fflush(stdout);
            }
            if (t == c->eos_id) { hit_eos = 1; break; }
        }
        if (hit_eos) break;

        anchor_pos += na;
        anchor_id = accepted[na - 1];
        memcpy(logits, next_logits, (size_t)c->vocab_size * sizeof(float));
    }
    *decode_ms = now_ms() - t1;
    *out_steps = steps;
    *out_proposed = proposed;
    *out_accepted = total_acc;
    free(logits);
    free(next_logits);
    return gen;
}

int main(int argc, char **argv) {
    const char *model_path = "models/LFM3-1.7B-QAD-Q4_0.gguf";
    const char *draft_path = "models/LFM3-1.7B-DFlash2-Q4_0.gguf";
    const char *backend_str = "cpu";
    const char *programs_dir = NULL;
    const char *prompt = "What is the capital of France? Answer in one short sentence.";
    int max_gen = 48;
    int draft_len = 7;
    int threads = 4;
    int use_spec = 0;
    int use_think = 0;
    int raw = 0;
    int verify = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) draft_path = argv[++i];
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend_str = argv[++i];
        else if (!strcmp(argv[i], "--programs") && i + 1 < argc) programs_dir = argv[++i];
        else if (!strcmp(argv[i], "--spec")) use_spec = 1;
        else if (!strcmp(argv[i], "--draft-len") && i + 1 < argc) draft_len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--think")) use_think = 1;
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--verify")) verify = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); usage(argv[0]); return 1; }
    }

    lfm3_backend_t backend = LFM3_BACKEND_CPU;
    if (!strcmp(backend_str, "ane")) backend = LFM3_BACKEND_ANE;
    else if (!strcmp(backend_str, "hwx")) backend = LFM3_BACKEND_HWX;
    else if (strcmp(backend_str, "cpu") != 0) {
        fprintf(stderr, "Invalid backend: %s\n", backend_str);
        return 1;
    }

    const char *load_draft = (use_spec || verify) ? draft_path : NULL;
    lfm3_model_t *m = lfm3_load(model_path, load_draft, backend, programs_dir, 1024, threads);
    if (!m) return 1;

    char formatted[4096];
    if (raw) {
        snprintf(formatted, sizeof(formatted), "%s", prompt);
    } else {
        snprintf(formatted, sizeof(formatted),
                 "<|startoftext|><|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 prompt, use_think ? "<think>" : "<think></think>");
    }

    int32_t prompt_ids[1024];
    int n_prompt = tokenizer_encode(lfm3_tokenizer(m), formatted, prompt_ids, 1024);
    if (n_prompt <= 0) {
        fprintf(stderr, "Failed to tokenize prompt\n");
        lfm3_free(m);
        return 1;
    }

    const lfm3_config_t *c = lfm3_config(m);
    fprintf(stderr, "[lfm3-ane] Loaded LFM3-1.7B (%dL, H=%d, V=%d, backend=%s, draft=%s, prompt=%d toks)\n",
            c->n_layers, c->hidden, c->vocab_size, backend_str,
            lfm3_has_draft(m) ? "DFlash2" : "off", n_prompt);

    if (verify) {
        /* 1. If backend == ANE, compare target logits vs CPU reference */
        if (backend == LFM3_BACKEND_ANE) {
            lfm3_model_t *ref = lfm3_load(model_path, NULL, LFM3_BACKEND_CPU, NULL, 1024, threads);
            if (!ref) { lfm3_free(m); return 1; }
            float *l_ane = (float *)malloc((size_t)c->vocab_size * sizeof(float));
            float *l_cpu = (float *)malloc((size_t)c->vocab_size * sizeof(float));
            for (int i = 0; i < n_prompt; i++) {
                lfm3_forward_token(m,   prompt_ids[i], i, (i == n_prompt - 1) ? l_ane : NULL);
                lfm3_forward_token(ref, prompt_ids[i], i, (i == n_prompt - 1) ? l_cpu : NULL);
            }
            float cos = lfm3_cosine(l_ane, l_cpu, c->vocab_size);
            int32_t t_ane = lfm3_argmax(l_ane, c->vocab_size);
            int32_t t_cpu = lfm3_argmax(l_cpu, c->vocab_size);
            fprintf(stderr, "[verify] ANE vs CPU logits: cos=%.6f, top1 ane=%d cpu=%d (%s)\n",
                    cos, t_ane, t_cpu, (t_ane == t_cpu) ? "MATCH" : "DIFF");
            free(l_ane); free(l_cpu);
            lfm3_free(ref);
        }

        /* 2. Compare plain AR vs DFlash2 speculative decoding exact greedy match */
        if (lfm3_has_draft(m)) {
            int check_n = (max_gen < 32) ? max_gen : 32;
            int32_t ar_ids[128], sp_ids[128];
            double p_ar = 0, d_ar = 0, p_sp = 0, d_sp = 0;
            int steps = 0, prop = 0, acc = 0;
            int n_ar = run_ar(m, prompt_ids, n_prompt, check_n, 0, ar_ids, &p_ar, &d_ar);
            int n_sp = run_spec(m, prompt_ids, n_prompt, check_n, draft_len, 0, sp_ids,
                                &p_sp, &d_sp, &steps, &prop, &acc);
            int exact = (n_ar == n_sp);
            int match_cnt = 0;
            for (int i = 0; i < (n_ar < n_sp ? n_ar : n_sp); i++) {
                if (ar_ids[i] == sp_ids[i]) match_cnt++;
                else exact = 0;
            }
            fprintf(stderr, "[verify] AR vs DFlash2: %d/%d exact greedy (%s) | steps=%d proposed=%d accepted=%d (%.1f%%)\n",
                    match_cnt, n_ar, exact ? "BIT-EXACT" : "DIFF",
                    steps, prop, acc, prop > 0 ? (100.0 * acc / prop) : 0.0);
            fprintf(stderr, "[timing] AR: prefill=%.1f ms, decode=%.1f ms (%.2f tok/s) | DFlash2: decode=%.1f ms (%.2f tok/s)\n",
                    p_ar, d_ar, d_ar > 0 ? 1000.0 * n_ar / d_ar : 0.0,
                    d_sp, d_sp > 0 ? 1000.0 * n_sp / d_sp : 0.0);
        }
        lfm3_free(m);
        return 0;
    }

    double prefill_ms = 0, decode_ms = 0;
    int gen = 0, steps = 0, prop = 0, acc = 0;
    if (use_spec && lfm3_has_draft(m)) {
        gen = run_spec(m, prompt_ids, n_prompt, max_gen, draft_len, 1, NULL,
                       &prefill_ms, &decode_ms, &steps, &prop, &acc);
        fputs("\n", stdout);
        fprintf(stderr, "[stats] prefill=%d toks in %.1f ms (%.2f tok/s) | spec decode=%d toks in %.1f ms (%.2f tok/s) | steps=%d acc=%d/%d (%.1f%%)\n",
                n_prompt, prefill_ms, prefill_ms > 0 ? 1000.0 * n_prompt / prefill_ms : 0.0,
                gen, decode_ms, decode_ms > 0 ? 1000.0 * gen / decode_ms : 0.0,
                steps, acc, prop, prop > 0 ? 100.0 * acc / prop : 0.0);
    } else {
        gen = run_ar(m, prompt_ids, n_prompt, max_gen, 1, NULL, &prefill_ms, &decode_ms);
        fputs("\n", stdout);
        fprintf(stderr, "[stats] prefill=%d toks in %.1f ms (%.2f tok/s) | decode=%d toks in %.1f ms (%.2f tok/s)\n",
                n_prompt, prefill_ms, prefill_ms > 0 ? 1000.0 * n_prompt / prefill_ms : 0.0,
                gen, decode_ms, decode_ms > 0 ? 1000.0 * gen / decode_ms : 0.0);
    }

    lfm3_free(m);
    return 0;
}
