#include "gemma4_ane.h"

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

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  -m <path>       GGUF model path (default: models/gemma-4-E2B-it-Q4_0.gguf)\n"
            "  -p <prompt>     User prompt text\n"
            "  -n <tokens>     Max new tokens (default: 64)\n"
            "  -t <temp>       Temperature (0 = greedy, default: 0)\n"
            "  --backend <m>   ane (default) | hybrid (ANE body + NEON head) | cpu\n"
            "  --batch <N>     ANE SUBMIT_BATCH size (default: 12)\n"
            "  --threads <N>   NEON pack/CPU threads (default: 4)\n"
            "  --raw           Do not wrap prompt in Gemma 4 chat template\n"
            "  --think         Allow Gemma 4 thought channel\n"
            "  --verify        Compare ANE vs CPU FP32 reference logits on first token\n",
            prog);
}

int main(int argc, char **argv) {
    const char *model_path = "models/gemma-4-E2B-it-Q4_0.gguf";
    const char *prompt     = "What is the capital of France? Answer in one short sentence.";
    int   max_new   = 64;
    float temp      = 0.0f;
    int   raw       = 0;
    int   think     = 0;
    int   verify    = 0;

    gemma4_config_t cfg = {
        .backend     = GEMMA4_BACKEND_ANE,
        .ane_device  = "/dev/accel/accel0",
        .max_ctx     = 2048,
        .ane_batch   = 12,
        .num_threads = 4,
    };

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) cfg.ane_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.num_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--raw") == 0) raw = 1;
        else if (strcmp(argv[i], "--think") == 0) think = 1;
        else if (strcmp(argv[i], "--verify") == 0) verify = 1;
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            if (strcmp(b, "ane") == 0) cfg.backend = GEMMA4_BACKEND_ANE;
            else if (strcmp(b, "hybrid") == 0) cfg.backend = GEMMA4_BACKEND_ANE_HYBRID;
            else if (strcmp(b, "cpu") == 0) cfg.backend = GEMMA4_BACKEND_CPU_REF;
            else { fprintf(stderr, "Unknown backend: %s\n", b); return 1; }
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    const char *bname = (cfg.backend == GEMMA4_BACKEND_ANE) ? "ANE (100% H13)" :
                        (cfg.backend == GEMMA4_BACKEND_ANE_HYBRID) ? "ANE-Hybrid (35L ANE + NEON head)" :
                        "CPU Reference (NEON)";
    fprintf(stderr, "[gemma4-ane] Loading %s | backend=%s | batch=%d threads=%d\n",
            model_path, bname, cfg.ane_batch, cfg.num_threads);

    double t_load = now_ms();
    gemma4_model_t *m = gemma4_load(model_path, &cfg);
    if (!m) return 1;
    fprintf(stderr, "[gemma4-ane] Loaded in %.1f ms (layers=%d, hidden=%d, vocab=%d)\n",
            now_ms() - t_load, gemma4_num_layers(m), gemma4_hidden_size(m), gemma4_vocab_size(m));

    /* Build prompt string using Gemma 4 canonical chat template */
    char formatted[8192];
    if (raw) {
        snprintf(formatted, sizeof(formatted), "%s", prompt);
    } else if (think) {
        snprintf(formatted, sizeof(formatted),
                 "<bos><|turn>system\n<|think|><turn|>\n<|turn>user\n%s<turn|>\n<|turn>model\n<|channel>thought\n",
                 prompt);
    } else {
        snprintf(formatted, sizeof(formatted),
                 "<bos><|turn>user\n%s<turn|>\n<|turn>model\n", prompt);
    }

    int32_t prompt_ids[2048];
    const tokenizer_t *tok = gemma4_tokenizer(m);
    int n_prompt = tokenizer_encode(tok, formatted, prompt_ids, 2048);
    if (n_prompt <= 0) {
        fprintf(stderr, "Failed to tokenize prompt\n");
        gemma4_free(m);
        return 1;
    }
    if (raw && prompt_ids[0] != tokenizer_bos_id(tok)) {
        memmove(&prompt_ids[1], &prompt_ids[0], (size_t)n_prompt * sizeof(int32_t));
        prompt_ids[0] = tokenizer_bos_id(tok);
        n_prompt++;
    }

    fprintf(stderr, "[gemma4-ane] Prompt tokens (%d):", n_prompt);
    for (int i = 0; i < n_prompt && i < 24; i++) fprintf(stderr, " %d", prompt_ids[i]);
    if (n_prompt > 24) fprintf(stderr, " ...");
    fprintf(stderr, "\n");

    int V = gemma4_vocab_size(m);
    float *logits = (float *)malloc((size_t)V * sizeof(float));

    if (verify) {
        /* Run identical prompt on CPU reference and compare cosine similarity & top-1 token */
        gemma4_config_t cpu_cfg = cfg;
        cpu_cfg.backend = GEMMA4_BACKEND_CPU_REF;
        gemma4_model_t *m_cpu = gemma4_load(model_path, &cpu_cfg);
        float *logits_cpu = (float *)malloc((size_t)V * sizeof(float));

        for (int i = 0; i < n_prompt; i++) {
            int last = (i == n_prompt - 1);
            if (gemma4_forward_token(m, prompt_ids[i], i, !last, last ? logits : NULL) < 0) return 1;
            if (gemma4_forward_token(m_cpu, prompt_ids[i], i, !last, last ? logits_cpu : NULL) < 0) return 1;
        }

        double dot = 0, na = 0, nb = 0;
        float max_diff = 0;
        int top_ane = 0, top_cpu = 0;
        for (int i = 0; i < V; i++) {
            dot += (double)logits[i] * (double)logits_cpu[i];
            na  += (double)logits[i] * (double)logits[i];
            nb  += (double)logits_cpu[i] * (double)logits_cpu[i];
            float d = fabsf(logits[i] - logits_cpu[i]);
            if (d > max_diff) max_diff = d;
            if (logits[i] > logits[top_ane]) top_ane = i;
            if (logits_cpu[i] > logits_cpu[top_cpu]) top_cpu = i;
        }
        double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        char sa[128], sc[128];
        tokenizer_decode_token(tok, top_ane, sa, sizeof(sa));
        tokenizer_decode_token(tok, top_cpu, sc, sizeof(sc));
        printf("VERIFY: cosine=%.6f max_diff=%.4f top1_ane=%d(\"%s\" %.3f) top1_cpu=%d(\"%s\" %.3f) %s\n",
               cos_sim, max_diff,
               top_ane, sa, logits[top_ane],
               top_cpu, sc, logits_cpu[top_cpu],
               (top_ane == top_cpu && cos_sim > 0.995) ? "PASS" : "CHECK");

        free(logits_cpu);
        gemma4_free(m_cpu);
        free(logits);
        gemma4_free(m);
        return (top_ane == top_cpu && cos_sim > 0.995) ? 0 : 1;
    }

    /* Prefill prompt tokens (batched weight-reuse prefill on ANE!) */
    gemma4_reset_perf(m);
    double t_pf0 = now_ms();
    if (gemma4_prefill_tokens(m, prompt_ids, n_prompt, 0, logits) < 0) {
        fprintf(stderr, "Prefill failed\n");
        return 1;
    }
    double pf_wall = now_ms() - t_pf0;

    /* Decode loop */
    uint64_t rng = 0xCAFEBABE12345678ULL;
    int pos = n_prompt;
    int generated = 0;
    int eos_id = tokenizer_eos_id(tok);
    int eot_id = tokenizer_eot_id(tok);
    char piece[256];

    double t_dec0 = now_ms();
    for (int step = 0; step < max_new; step++) {
        int32_t next = gemma4_sample(logits, V, temp, 0.95f, &rng);
        if (next == eos_id || next == eot_id) break;
        tokenizer_decode_token(tok, next, piece, sizeof(piece));
        fputs(piece, stdout);
        fflush(stdout);
        generated++;

        if (step + 1 < max_new) {
            if (gemma4_forward_token(m, next, pos, 0, logits) < 0) {
                fprintf(stderr, "\nDecode failed at pos %d\n", pos);
                break;
            }
            pos++;
        }
    }
    double dec_wall = now_ms() - t_dec0;
    printf("\n");

    gemma4_perf_t pf = gemma4_get_perf(m);
    fprintf(stderr,
            "\n[gemma4-ane] Prefill: %d tok in %.1f ms (%.2f tok/s) | "
            "Decode: %d tok in %.1f ms (%.2f tok/s)\n"
            "[gemma4-ane] ANE stats: %llu submits, %llu tiles | ane_submit=%.1f ms, pack=%.1f ms\n",
            n_prompt, pf_wall, (double)n_prompt * 1000.0 / pf_wall,
            generated, dec_wall, generated > 0 ? ((double)generated * 1000.0 / dec_wall) : 0.0,
            (unsigned long long)pf.ane_submits, (unsigned long long)pf.ane_tiles,
            pf.ane_submit_ms, pf.ane_pack_ms);

    free(logits);
    gemma4_free(m);
    return 0;
}
