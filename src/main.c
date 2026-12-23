#include "gemma4_ane.h"

#include <ctype.h>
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

static const char *backend_short_name(gemma4_backend_t b) {
    switch (b) {
        case GEMMA4_BACKEND_ANE:        return "ane";
        case GEMMA4_BACKEND_ANE_HYBRID: return "hybrid";
        case GEMMA4_BACKEND_CPU_REF:    return "cpu";
        default:                        return "unknown";
    }
}

static const char *backend_label(gemma4_backend_t b) {
    switch (b) {
        case GEMMA4_BACKEND_ANE:        return "ANE (100% H13)";
        case GEMMA4_BACKEND_ANE_HYBRID: return "ANE-Hybrid (35L ANE + NEON head)";
        case GEMMA4_BACKEND_CPU_REF:    return "CPU Reference (NEON)";
        default:                        return "Unknown";
    }
}

static int parse_backend(const char *s, gemma4_backend_t *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "ane") == 0) {
        *out = GEMMA4_BACKEND_ANE;
        return 0;
    }
    if (strcmp(s, "hybrid") == 0) {
        *out = GEMMA4_BACKEND_ANE_HYBRID;
        return 0;
    }
    if (strcmp(s, "cpu") == 0) {
        *out = GEMMA4_BACKEND_CPU_REF;
        return 0;
    }
    return -1;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  -m <path>       GGUF model path (default: models/gemma-4-E2B-it-Q4_0.gguf)\n"
            "  -p <prompt>     User prompt text (single-shot mode)\n"
            "  -n <tokens>     Max new tokens (default: 64, chat: 256)\n"
            "  -t <temp>       Temperature (0 = greedy, default: 0)\n"
            "  --backend <m>   ane (default single-shot) | hybrid | cpu (default chat)\n"
            "  --batch <N>     ANE SUBMIT_BATCH size (default: 12)\n"
            "  --threads <N>   NEON pack/CPU threads (default: 4)\n"
            "  --ctx <N>       Max context length (default: 2048)\n"
            "  --raw           Do not wrap prompt in Gemma 4 chat template\n"
            "  --think         Allow Gemma 4 thought channel\n"
            "  --chat          Interactive multi-turn streaming terminal chat\n"
            "  --stdio         JSON-lines streaming server mode on stdin/stdout\n"
            "  --verify        Compare ANE vs CPU FP32 reference logits on first token\n",
            prog);
}

/* ---- UTF-8 holdback buffer so multi-byte Polish/emoji tokens never split ---- */
typedef struct {
    unsigned char buf[16];
    int len;
} utf8_buf_t;

static int utf8_expected_len(unsigned char c) {
    if ((c & 0x80u) == 0x00u) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

static int utf8_push(utf8_buf_t *u, const char *piece, int plen, char *out, int out_cap) {
    int olen = 0;
    for (int i = 0; i < plen; i++) {
        if (u->len < (int)sizeof(u->buf)) {
            u->buf[u->len++] = (unsigned char)piece[i];
        }
        while (u->len > 0) {
            int need = utf8_expected_len(u->buf[0]);
            if (u->len < need) break;
            if (olen + need < out_cap) {
                memcpy(out + olen, u->buf, (size_t)need);
                olen += need;
            }
            u->len -= need;
            if (u->len > 0) memmove(u->buf, u->buf + need, (size_t)u->len);
        }
    }
    if (olen < out_cap) out[olen] = '\0';
    return olen;
}

static int utf8_flush(utf8_buf_t *u, char *out, int out_cap) {
    int olen = (u->len < out_cap) ? u->len : (out_cap - 1);
    if (olen > 0) memcpy(out, u->buf, (size_t)olen);
    u->len = 0;
    if (out_cap > 0) out[olen] = '\0';
    return olen;
}

/* ---- Minimal JSON helpers for --stdio mode ---- */
static void json_write_escaped(FILE *fp, const char *s, int len) {
    fputc('"', fp);
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp); break;
            case '\f': fputs("\\f", fp); break;
            case '\n': fputs("\\n", fp); break;
            case '\r': fputs("\\r", fp); break;
            case '\t': fputs("\\t", fp); break;
            default:
                if (c < 0x20u) fprintf(fp, "\\u%04x", (unsigned)c);
                else fputc((int)c, fp);
                break;
        }
    }
    fputc('"', fp);
}

static const char *json_find_key(const char *json, const char *key) {
    char pat[128];
    int klen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (klen <= 0 || klen >= (int)sizeof(pat)) return NULL;

    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        /* Make sure we didn't match inside a string value by checking ':' right after */
        const char *q = p + klen;
        while (*q && isspace((unsigned char)*q)) q++;
        if (*q == ':') {
            q++;
            while (*q && isspace((unsigned char)*q)) q++;
            return q;
        }
        p += klen;
    }
    return NULL;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int json_parse_hex4(const char *p, unsigned int *out) {
    unsigned int v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(p[i]);
        if (h < 0) return -1;
        v = (v << 4) | (unsigned int)h;
    }
    *out = v;
    return 0;
}

static int emit_utf8_cp(unsigned int cp, char *out, int cap) {
    if (cp < 0x80u && cap >= 1) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800u && cap >= 2) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u && cap >= 3) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu && cap >= 4) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0;
}

static int json_get_string(const char *json, const char *key, char *out, int cap) {
    const char *p = json_find_key(json, key);
    if (!p || *p != '"') return -1;
    p++;
    int n = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case '"':  if (n + 1 < cap) out[n++] = '"'; p++; break;
                case '\\': if (n + 1 < cap) out[n++] = '\\'; p++; break;
                case '/':  if (n + 1 < cap) out[n++] = '/'; p++; break;
                case 'b':  if (n + 1 < cap) out[n++] = '\b'; p++; break;
                case 'f':  if (n + 1 < cap) out[n++] = '\f'; p++; break;
                case 'n':  if (n + 1 < cap) out[n++] = '\n'; p++; break;
                case 'r':  if (n + 1 < cap) out[n++] = '\r'; p++; break;
                case 't':  if (n + 1 < cap) out[n++] = '\t'; p++; break;
                case 'u': {
                    unsigned int cp = 0;
                    if (json_parse_hex4(p + 1, &cp) == 0) {
                        p += 5;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p[0] == '\\' && p[1] == 'u') {
                            unsigned int lo = 0;
                            if (json_parse_hex4(p + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                p += 6;
                            }
                        }
                        n += emit_utf8_cp(cp, out + n, cap - n - 1);
                    } else {
                        p++;
                    }
                    break;
                }
                default:
                    if (n + 1 < cap) out[n++] = *p;
                    p++;
                    break;
            }
        } else {
            if (n + 1 < cap) out[n++] = *p;
            p++;
        }
    }
    if (cap > 0) out[n] = '\0';
    return n;
}

static int json_get_int(const char *json, const char *key, int def_val) {
    const char *p = json_find_key(json, key);
    if (!p || (*p != '-' && !isdigit((unsigned char)*p))) return def_val;
    return atoi(p);
}

static float json_get_float(const char *json, const char *key, float def_val) {
    const char *p = json_find_key(json, key);
    if (!p || (*p != '-' && !isdigit((unsigned char)*p))) return def_val;
    return (float)atof(p);
}

static int json_get_bool(const char *json, const char *key, int def_val) {
    const char *p = json_find_key(json, key);
    if (!p) return def_val;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

/* ---- Multi-turn conversation state ---- */
typedef struct {
    int kv_pos;
    int last_unforwarded; /* token emitted at max_new break, not yet in KV cache */
    int needs_eot;        /* whether previous model turn needs <turn|>\n before next user turn */
    int turn_count;
    int ctx_reset_happened;
    uint64_t rng;
} chat_state_t;

typedef struct {
    int n_prompt;
    int generated;
    double pf_wall;
    double dec_wall;
    gemma4_perf_t perf;
} turn_stats_t;

static void chat_state_reset(chat_state_t *st, gemma4_model_t *m) {
    if (m) gemma4_reset_kv(m);
    st->kv_pos = 0;
    st->last_unforwarded = -1;
    st->needs_eot = 0;
    st->turn_count = 0;
    st->ctx_reset_happened = 0;
}

typedef void (*token_cb_t)(void *ctx, const char *utf8_chunk, int len);

static int run_chat_turn(gemma4_model_t *m, const gemma4_config_t *cfg,
                         chat_state_t *st, float *logits,
                         const char *user_text, int max_new, float temp, int think,
                         token_cb_t cb, void *cb_ctx, turn_stats_t *out_stats) {
    const tokenizer_t *tok = gemma4_tokenizer(m);
    const int V = gemma4_vocab_size(m);
    const int eos_id = tokenizer_eos_id(tok);
    const int eot_id = tokenizer_eot_id(tok);

    int32_t *delta_ids = (int32_t *)malloc((size_t)cfg->max_ctx * sizeof(int32_t));
    if (!delta_ids) return -1;

    char *formatted = (char *)malloc(32768);
    if (!formatted) { free(delta_ids); return -1; }

    st->ctx_reset_happened = 0;
    int n_delta = 0;

    for (int attempt = 0; attempt < 2; attempt++) {
        n_delta = 0;
        if (st->kv_pos == 0) {
            if (think) {
                snprintf(formatted, 32768,
                         "<bos><|turn>system\n<|think|><turn|>\n<|turn>user\n%s<turn|>\n<|turn>model\n<|channel>thought\n",
                         user_text);
            } else {
                snprintf(formatted, 32768,
                         "<bos><|turn>user\n%s<turn|>\n<|turn>model\n",
                         user_text);
            }
        } else {
            if (st->last_unforwarded >= 0) {
                delta_ids[n_delta++] = st->last_unforwarded;
            }
            if (st->needs_eot) {
                snprintf(formatted, 32768,
                         "<turn|>\n<|turn>user\n%s<turn|>\n<|turn>model\n",
                         user_text);
            } else {
                snprintf(formatted, 32768,
                         "<|turn>user\n%s<turn|>\n<|turn>model\n",
                         user_text);
            }
        }

        int n_tok = tokenizer_encode(tok, formatted, delta_ids + n_delta, cfg->max_ctx - n_delta);
        if (n_tok <= 0) {
            free(formatted);
            free(delta_ids);
            return -1;
        }
        n_delta += n_tok;

        /* Ensure there is room for prompt + response; reset KV once if conversation overflowed */
        if (st->kv_pos + n_delta + 16 > cfg->max_ctx) {
            if (attempt == 0 && st->kv_pos > 0) {
                chat_state_reset(st, m);
                st->ctx_reset_happened = 1;
                continue;
            }
            free(formatted);
            free(delta_ids);
            return -2; /* prompt alone exceeds max_ctx */
        }
        break;
    }

    int avail = cfg->max_ctx - (st->kv_pos + n_delta);
    int limit = (max_new < avail) ? max_new : avail;
    if (limit < 1) limit = 1;

    gemma4_reset_perf(m);
    double t_pf0 = now_ms();
    if (gemma4_prefill_tokens(m, delta_ids, n_delta, st->kv_pos, logits) < 0) {
        free(formatted);
        free(delta_ids);
        return -1;
    }
    double pf_wall = now_ms() - t_pf0;
    st->kv_pos += n_delta;
    st->last_unforwarded = -1;
    st->needs_eot = 1;

    utf8_buf_t ubuf = { .len = 0 };
    char piece[256];
    char clean[512];
    int generated = 0;

    double t_dec0 = now_ms();
    for (int step = 0; step < limit; step++) {
        int32_t next = gemma4_sample(logits, V, temp, 0.95f, &st->rng);
        if (next == eos_id || next == eot_id) {
            st->last_unforwarded = -1;
            break;
        }
        int plen = tokenizer_decode_token(tok, next, piece, sizeof(piece));
        int clen = utf8_push(&ubuf, piece, plen, clean, sizeof(clean));
        if (clen > 0 && cb) cb(cb_ctx, clean, clen);
        generated++;

        if (step + 1 < limit) {
            if (gemma4_forward_token(m, next, st->kv_pos, 0, logits) < 0) {
                st->last_unforwarded = -1;
                break;
            }
            st->kv_pos++;
        } else {
            st->last_unforwarded = next;
        }
    }
    int tail = utf8_flush(&ubuf, clean, sizeof(clean));
    if (tail > 0 && cb) cb(cb_ctx, clean, tail);
    double dec_wall = now_ms() - t_dec0;

    st->turn_count++;
    if (out_stats) {
        out_stats->n_prompt = n_delta;
        out_stats->generated = generated;
        out_stats->pf_wall = pf_wall;
        out_stats->dec_wall = dec_wall;
        out_stats->perf = gemma4_get_perf(m);
    }

    free(formatted);
    free(delta_ids);
    return 0;
}

static void cli_token_cb(void *ctx, const char *utf8_chunk, int len) {
    (void)ctx;
    fwrite(utf8_chunk, 1, (size_t)len, stdout);
    fflush(stdout);
}

static void stdio_token_cb(void *ctx, const char *utf8_chunk, int len) {
    (void)ctx;
    fputs("{\"event\":\"token\",\"text\":", stdout);
    json_write_escaped(stdout, utf8_chunk, len);
    fputs("}\n", stdout);
    fflush(stdout);
}

static void print_chat_help(void) {
    fprintf(stderr,
            "Komendy czatu:\n"
            "  /reset                 - wyczyść historię i KV cache\n"
            "  /backend cpu|hybrid|ane - przełącz backend (przeładowuje model)\n"
            "  /think on|off          - włącz/wyłącz kanał myślenia (resetuje historię)\n"
            "  /temp <liczba>         - temperatura (0 = greedy)\n"
            "  /max <liczba>          - limit nowych tokenów na odpowiedź\n"
            "  /stats                 - statystyki ostatniej tury\n"
            "  /help                  - ta pomoc\n"
            "  /quit                  - wyjście\n");
}

static int run_cli_chat(const char *model_path, gemma4_config_t *cfg,
                        gemma4_model_t **pm, float **plogits,
                        int max_new, float temp, int think) {
    chat_state_t st = { .rng = 0xCAFEBABE12345678ULL };
    chat_state_reset(&st, *pm);
    turn_stats_t last_stats = {0};
    int has_stats = 0;

    fprintf(stderr,
            "\n=== Gemma 4 E2B Interactive Chat ===\n"
            "Backend: %s | max_new=%d temp=%.2f think=%s | ctx=%d\n"
            "Uwaga: cpu (NEON) jest obecnie najszybszym dzialajacym backendem (~13.7 tok/s warm).\n"
            "Wpisz /help po liste komend, /quit aby wyjsc.\n\n",
            backend_label(cfg->backend), max_new, temp, think ? "on" : "off", cfg->max_ctx);

    char *line = NULL;
    size_t lcap = 0;
    for (;;) {
        fprintf(stderr, "ty> ");
        fflush(stderr);
        ssize_t nread = getline(&line, &lcap, stdin);
        if (nread < 0) {
            fprintf(stderr, "\n");
            break;
        }
        while (nread > 0 && (line[nread - 1] == '\n' || line[nread - 1] == '\r')) {
            line[--nread] = '\0';
        }
        char *cmd = line;
        while (*cmd && isspace((unsigned char)*cmd)) cmd++;
        if (*cmd == '\0') continue;

        if (strcmp(cmd, "/quit") == 0 || strcmp(cmd, "/exit") == 0 || strcmp(cmd, "exit") == 0) {
            break;
        }
        if (strcmp(cmd, "/help") == 0) {
            print_chat_help();
            continue;
        }
        if (strcmp(cmd, "/reset") == 0) {
            chat_state_reset(&st, *pm);
            fprintf(stderr, "[chat] Historia i KV cache wyczyszczone.\n");
            continue;
        }
        if (strcmp(cmd, "/stats") == 0) {
            if (!has_stats) {
                fprintf(stderr, "[chat] Brak jeszcze statystyk.\n");
            } else {
                double pf_tps = last_stats.pf_wall > 0 ? (double)last_stats.n_prompt * 1000.0 / last_stats.pf_wall : 0.0;
                double dec_tps = last_stats.dec_wall > 0 ? (double)last_stats.generated * 1000.0 / last_stats.dec_wall : 0.0;
                fprintf(stderr,
                        "[stats] prefill=%d tok / %.1f ms (%.2f tok/s) | decode=%d tok / %.1f ms (%.2f tok/s) | kv=%d/%d | ANE=%llu submits (%.1f ms)\n",
                        last_stats.n_prompt, last_stats.pf_wall, pf_tps,
                        last_stats.generated, last_stats.dec_wall, dec_tps,
                        st.kv_pos, cfg->max_ctx,
                        (unsigned long long)last_stats.perf.ane_submits,
                        last_stats.perf.ane_submit_ms);
            }
            continue;
        }
        if (strncmp(cmd, "/temp ", 6) == 0) {
            temp = (float)atof(cmd + 6);
            if (temp < 0.0f) temp = 0.0f;
            fprintf(stderr, "[chat] temp = %.2f\n", temp);
            continue;
        }
        if (strncmp(cmd, "/max ", 5) == 0) {
            int nm = atoi(cmd + 5);
            if (nm >= 1 && nm <= cfg->max_ctx) max_new = nm;
            fprintf(stderr, "[chat] max_new = %d\n", max_new);
            continue;
        }
        if (strncmp(cmd, "/think ", 7) == 0) {
            const char *arg = cmd + 7;
            while (*arg && isspace((unsigned char)*arg)) arg++;
            think = (strcmp(arg, "on") == 0 || strcmp(arg, "1") == 0 || strcmp(arg, "true") == 0);
            chat_state_reset(&st, *pm);
            fprintf(stderr, "[chat] think = %s (historia wyczyszczona)\n", think ? "on" : "off");
            continue;
        }
        if (strncmp(cmd, "/backend ", 9) == 0) {
            const char *b = cmd + 9;
            while (*b && isspace((unsigned char)*b)) b++;
            gemma4_backend_t nb;
            if (parse_backend(b, &nb) < 0) {
                fprintf(stderr, "[chat] Nieznany backend: %s (uzyj: cpu | hybrid | ane)\n", b);
                continue;
            }
            if (nb != cfg->backend) {
                gemma4_config_t ncfg = *cfg;
                ncfg.backend = nb;
                double t0 = now_ms();
                gemma4_model_t *nm = gemma4_load(model_path, &ncfg);
                if (!nm) {
                    fprintf(stderr, "[chat] Nie udalo sie zaladowac backendu %s\n", b);
                    continue;
                }
                gemma4_free(*pm);
                *pm = nm;
                *cfg = ncfg;
                free(*plogits);
                *plogits = (float *)malloc((size_t)gemma4_vocab_size(*pm) * sizeof(float));
                chat_state_reset(&st, *pm);
                fprintf(stderr, "[chat] Przelaczono na %s w %.1f ms (historia wyczyszczona)\n",
                        backend_label(cfg->backend), now_ms() - t0);
            } else {
                fprintf(stderr, "[chat] Backend juz ustawiony na %s\n", backend_short_name(nb));
            }
            continue;
        }

        fprintf(stderr, "gemma> ");
        fflush(stderr);
        int rc = run_chat_turn(*pm, cfg, &st, *plogits, cmd, max_new, temp, think,
                               cli_token_cb, NULL, &last_stats);
        printf("\n");
        fflush(stdout);
        if (rc == -2) {
            fprintf(stderr, "[chat] Prompt przekracza limit kontekstu (%d).\n", cfg->max_ctx);
            continue;
        }
        if (rc < 0) {
            fprintf(stderr, "[chat] Blad generowania odpowiedzi.\n");
            continue;
        }
        has_stats = 1;
        double pf_tps = last_stats.pf_wall > 0 ? (double)last_stats.n_prompt * 1000.0 / last_stats.pf_wall : 0.0;
        double dec_tps = last_stats.dec_wall > 0 ? (double)last_stats.generated * 1000.0 / last_stats.dec_wall : 0.0;
        fprintf(stderr, "[%.1f tok/s decode | %.1f tok/s prefill | %d tok | kv %d/%d%s]\n\n",
                dec_tps, pf_tps, last_stats.generated, st.kv_pos, cfg->max_ctx,
                st.ctx_reset_happened ? " | auto-reset" : "");
    }

    free(line);
    return 0;
}

static void emit_ready_event(const gemma4_model_t *m, const gemma4_config_t *cfg,
                             double load_ms, int kv_pos) {
    fprintf(stdout,
            "{\"event\":\"ready\",\"backend\":\"%s\",\"backend_label\":\"%s\","
            "\"load_ms\":%.1f,\"max_ctx\":%d,\"kv_pos\":%d,"
            "\"layers\":%d,\"hidden\":%d,\"vocab\":%d,\"threads\":%d,\"batch\":%d}\n",
            backend_short_name(cfg->backend), backend_label(cfg->backend),
            load_ms, cfg->max_ctx, kv_pos,
            gemma4_num_layers(m), gemma4_hidden_size(m), gemma4_vocab_size(m),
            cfg->num_threads, cfg->ane_batch);
    fflush(stdout);
}

static int run_stdio_server(const char *model_path, gemma4_config_t *cfg,
                            gemma4_model_t **pm, float **plogits,
                            double initial_load_ms, int default_max_new,
                            float default_temp, int default_think) {
    chat_state_t st = { .rng = 0xCAFEBABE12345678ULL };
    chat_state_reset(&st, *pm);
    emit_ready_event(*pm, cfg, initial_load_ms, st.kv_pos);

    char *line = NULL;
    size_t lcap = 0;
    char *cmd = (char *)malloc(64);
    char *text = (char *)malloc(32768);
    if (!cmd || !text) {
        free(cmd);
        free(text);
        return 1;
    }

    while (getline(&line, &lcap, stdin) >= 0) {
        if (json_get_string(line, "cmd", cmd, 64) < 0) {
            fputs("{\"event\":\"error\",\"error\":\"Missing cmd field\"}\n", stdout);
            fflush(stdout);
            continue;
        }
        if (strcmp(cmd, "quit") == 0) {
            break;
        }
        if (strcmp(cmd, "ping") == 0) {
            fprintf(stdout,
                    "{\"event\":\"pong\",\"backend\":\"%s\",\"kv_pos\":%d,\"max_ctx\":%d}\n",
                    backend_short_name(cfg->backend), st.kv_pos, cfg->max_ctx);
            fflush(stdout);
            continue;
        }
        if (strcmp(cmd, "reset") == 0) {
            chat_state_reset(&st, *pm);
            fputs("{\"event\":\"reset\",\"kv_pos\":0}\n", stdout);
            fflush(stdout);
            continue;
        }
        if (strcmp(cmd, "backend") == 0) {
            char bname[32];
            gemma4_backend_t nb;
            if (json_get_string(line, "backend", bname, sizeof(bname)) < 0 ||
                parse_backend(bname, &nb) < 0) {
                fputs("{\"event\":\"error\",\"error\":\"Invalid backend (use cpu|hybrid|ane)\"}\n", stdout);
                fflush(stdout);
                continue;
            }
            if (nb == cfg->backend) {
                emit_ready_event(*pm, cfg, 0.0, st.kv_pos);
                continue;
            }
            gemma4_config_t ncfg = *cfg;
            ncfg.backend = nb;
            double t0 = now_ms();
            gemma4_model_t *nm = gemma4_load(model_path, &ncfg);
            if (!nm) {
                fputs("{\"event\":\"error\",\"error\":\"Failed to load requested backend\"}\n", stdout);
                fflush(stdout);
                continue;
            }
            gemma4_free(*pm);
            *pm = nm;
            *cfg = ncfg;
            free(*plogits);
            *plogits = (float *)malloc((size_t)gemma4_vocab_size(*pm) * sizeof(float));
            chat_state_reset(&st, *pm);
            emit_ready_event(*pm, cfg, now_ms() - t0, st.kv_pos);
            continue;
        }
        if (strcmp(cmd, "chat") == 0) {
            if (json_get_string(line, "text", text, 32768) <= 0) {
                fputs("{\"event\":\"error\",\"error\":\"Empty message\"}\n", stdout);
                fflush(stdout);
                continue;
            }
            int max_new = json_get_int(line, "max_new", default_max_new);
            if (max_new < 1) max_new = 1;
            if (max_new > cfg->max_ctx) max_new = cfg->max_ctx;
            float temp = json_get_float(line, "temp", default_temp);
            if (temp < 0.0f) temp = 0.0f;
            int think = json_get_bool(line, "think", default_think);

            turn_stats_t stats = {0};
            int rc = run_chat_turn(*pm, cfg, &st, *plogits, text, max_new, temp, think,
                                   stdio_token_cb, NULL, &stats);
            if (rc == -2) {
                fputs("{\"event\":\"error\",\"error\":\"Prompt exceeds context window\"}\n", stdout);
                fflush(stdout);
                continue;
            }
            if (rc < 0) {
                fputs("{\"event\":\"error\",\"error\":\"Generation failed\"}\n", stdout);
                fflush(stdout);
                continue;
            }
            double pf_tps = stats.pf_wall > 0 ? (double)stats.n_prompt * 1000.0 / stats.pf_wall : 0.0;
            double dec_tps = stats.dec_wall > 0 ? (double)stats.generated * 1000.0 / stats.dec_wall : 0.0;
            fprintf(stdout,
                    "{\"event\":\"done\",\"backend\":\"%s\",\"prefill_tokens\":%d,\"prefill_ms\":%.1f,"
                    "\"prefill_tps\":%.2f,\"decode_tokens\":%d,\"decode_ms\":%.1f,\"decode_tps\":%.2f,"
                    "\"kv_pos\":%d,\"max_ctx\":%d,\"ctx_reset\":%s,"
                    "\"ane_submits\":%llu,\"ane_tiles\":%llu,\"ane_submit_ms\":%.1f,\"pack_ms\":%.1f}\n",
                    backend_short_name(cfg->backend),
                    stats.n_prompt, stats.pf_wall, pf_tps,
                    stats.generated, stats.dec_wall, dec_tps,
                    st.kv_pos, cfg->max_ctx, st.ctx_reset_happened ? "true" : "false",
                    (unsigned long long)stats.perf.ane_submits,
                    (unsigned long long)stats.perf.ane_tiles,
                    stats.perf.ane_submit_ms, stats.perf.ane_pack_ms);
            fflush(stdout);
            continue;
        }
        fputs("{\"event\":\"error\",\"error\":\"Unknown command\"}\n", stdout);
        fflush(stdout);
    }

    free(cmd);
    free(text);
    free(line);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = "models/gemma-4-E2B-it-Q4_0.gguf";
    const char *prompt     = "What is the capital of France? Answer in one short sentence.";
    int   max_new          = -1;
    float temp             = 0.0f;
    int   raw              = 0;
    int   think            = 0;
    int   verify           = 0;
    int   chat_mode        = 0;
    int   stdio_mode       = 0;
    int   backend_explicit = 0;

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
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--raw") == 0) raw = 1;
        else if (strcmp(argv[i], "--think") == 0) think = 1;
        else if (strcmp(argv[i], "--verify") == 0) verify = 1;
        else if (strcmp(argv[i], "--chat") == 0) chat_mode = 1;
        else if (strcmp(argv[i], "--stdio") == 0) stdio_mode = 1;
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            if (parse_backend(argv[++i], &cfg.backend) < 0) {
                fprintf(stderr, "Unknown backend: %s\n", argv[i]);
                return 1;
            }
            backend_explicit = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    if ((chat_mode || stdio_mode) && !backend_explicit) {
        /* Fastest live-answering backend right now (CPU NEON warm ~13.7 tok/s). */
        cfg.backend = GEMMA4_BACKEND_CPU_REF;
    }
    if (max_new < 0) max_new = (chat_mode || stdio_mode) ? 256 : 64;

    fprintf(stderr, "[gemma4-ane] Loading %s | backend=%s | batch=%d threads=%d ctx=%d\n",
            model_path, backend_label(cfg.backend), cfg.ane_batch, cfg.num_threads, cfg.max_ctx);

    double t_load = now_ms();
    gemma4_model_t *m = gemma4_load(model_path, &cfg);
    if (!m) return 1;
    double load_ms = now_ms() - t_load;
    fprintf(stderr, "[gemma4-ane] Loaded in %.1f ms (layers=%d, hidden=%d, vocab=%d)\n",
            load_ms, gemma4_num_layers(m), gemma4_hidden_size(m), gemma4_vocab_size(m));

    int V = gemma4_vocab_size(m);
    float *logits = (float *)malloc((size_t)V * sizeof(float));

    if (stdio_mode) {
        int rc = run_stdio_server(model_path, &cfg, &m, &logits, load_ms, max_new, temp, think);
        free(logits);
        gemma4_free(m);
        return rc;
    }

    if (chat_mode) {
        int rc = run_cli_chat(model_path, &cfg, &m, &logits, max_new, temp, think);
        free(logits);
        gemma4_free(m);
        return rc;
    }

    /* Single-shot mode */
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
        free(logits);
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

    if (verify) {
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

    gemma4_reset_perf(m);
    double t_pf0 = now_ms();
    if (gemma4_prefill_tokens(m, prompt_ids, n_prompt, 0, logits) < 0) {
        fprintf(stderr, "Prefill failed\n");
        free(logits);
        gemma4_free(m);
        return 1;
    }
    double pf_wall = now_ms() - t_pf0;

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
