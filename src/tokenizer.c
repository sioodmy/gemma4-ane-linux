#include "tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SentencePiece space marker U+2581 = 0xE2 0x96 0x81 */
static const char SP_SPACE[3] = { (char)0xE2, (char)0x96, (char)0x81 };

typedef struct {
    const char *str;
    uint32_t    len;
    float       score;
    int32_t     type;
} tok_entry_t;

typedef struct {
    uint64_t hash;
    int32_t  id;    /* -1 = empty */
} ht_slot_t;

typedef struct {
    uint64_t key;   /* ((uint64_t)left << 32) | right */
    int32_t  rank;  /* lower = higher priority; -1 = empty */
} merge_slot_t;

struct tokenizer {
    int           vocab_size;
    int           bos_id;
    int           eos_id;
    int           eot_id;
    int           is_gpt2;
    tok_entry_t  *entries;
    ht_slot_t    *tok_ht;
    uint32_t      tok_ht_mask;
    merge_slot_t *merge_ht;
    uint32_t      merge_ht_mask;
    int           has_merges;
    int32_t       byte_tokens[256];
    uint16_t      b2u[256];
    int16_t       u2b[512];
};

static void init_gpt2_byte_maps(uint16_t b2u[256], int16_t u2b[512]) {
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    uint8_t used[256] = {0};
    for (int b = 0x21; b <= 0x7E; b++) { b2u[b] = (uint16_t)b; u2b[b] = (int16_t)b; used[b] = 1; }
    for (int b = 0xA1; b <= 0xAC; b++) { b2u[b] = (uint16_t)b; u2b[b] = (int16_t)b; used[b] = 1; }
    for (int b = 0xAE; b <= 0xFF; b++) { b2u[b] = (uint16_t)b; u2b[b] = (int16_t)b; used[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!used[b]) {
            uint16_t cp = (uint16_t)(256 + n++);
            b2u[b] = cp;
            u2b[cp] = (int16_t)b;
        }
    }
}

static int encode_utf8_cp(uint32_t cp, char *out) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    return 0;
}

static uint32_t decode_utf8_cp(const char *s, size_t rem, size_t *consumed) {
    unsigned char c0 = (unsigned char)s[0];
    if (c0 < 0x80u) { *consumed = 1; return c0; }
    if ((c0 & 0xE0u) == 0xC0u && rem >= 2) {
        *consumed = 2;
        return ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint32_t)(unsigned char)s[1] & 0x3Fu);
    }
    if ((c0 & 0xF0u) == 0xE0u && rem >= 3) {
        *consumed = 3;
        return ((uint32_t)(c0 & 0x0Fu) << 12) |
               (((uint32_t)(unsigned char)s[1] & 0x3Fu) << 6) |
               ((uint32_t)(unsigned char)s[2] & 0x3Fu);
    }
    if ((c0 & 0xF8u) == 0xF0u && rem >= 4) {
        *consumed = 4;
        return ((uint32_t)(c0 & 0x07u) << 18) |
               (((uint32_t)(unsigned char)s[1] & 0x3Fu) << 12) |
               (((uint32_t)(unsigned char)s[2] & 0x3Fu) << 6) |
               ((uint32_t)(unsigned char)s[3] & 0x3Fu);
    }
    *consumed = 1;
    return c0;
}

static uint64_t fnv1a(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x ? x : 1ULL;
}

static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

int tokenizer_find_token(const tokenizer_t *tok, const char *s, size_t len) {
    uint64_t h = fnv1a(s, len);
    uint32_t idx = (uint32_t)h & tok->tok_ht_mask;
    for (;;) {
        int32_t id = tok->tok_ht[idx].id;
        if (id < 0) return -1;
        if (tok->tok_ht[idx].hash == h &&
            tok->entries[id].len == len &&
            memcmp(tok->entries[id].str, s, len) == 0) {
            return id;
        }
        idx = (idx + 1u) & tok->tok_ht_mask;
    }
}

static int find_merge_rank(const tokenizer_t *tok, int32_t left, int32_t right) {
    if (!tok->has_merges) return -1;
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t idx = (uint32_t)mix64(key) & tok->merge_ht_mask;
    for (;;) {
        int32_t r = tok->merge_ht[idx].rank;
        if (r < 0) return -1;
        if (tok->merge_ht[idx].key == key) return r;
        idx = (idx + 1u) & tok->merge_ht_mask;
    }
}

tokenizer_t *tokenizer_create(const gguf_file_t *gguf) {
    const gguf_kv_t *kv_toks = gguf_find_kv(gguf, "tokenizer.ggml.tokens");
    if (!kv_toks || kv_toks->type != GGUF_TYPE_ARRAY) {
        fprintf(stderr, "tokenizer_create: missing tokenizer.ggml.tokens\n");
        return NULL;
    }
    int n = (int)kv_toks->v.arr.len;

    tokenizer_t *tok = (tokenizer_t *)calloc(1, sizeof(*tok));
    tok->vocab_size = n;
    tok->bos_id = (int)gguf_kv_u64(gguf, "tokenizer.ggml.bos_token_id", 2);
    tok->eos_id = (int)gguf_kv_u64(gguf, "tokenizer.ggml.eos_token_id", 1);
    tok->eot_id = 106;
    init_gpt2_byte_maps(tok->b2u, tok->u2b);
    const gguf_kv_t *kv_model = gguf_find_kv(gguf, "tokenizer.ggml.model");
    if (kv_model && kv_model->type == GGUF_TYPE_STRING &&
        kv_model->v.str.len == 4 && memcmp(kv_model->v.str.data, "gpt2", 4) == 0) {
        tok->is_gpt2 = 1;
    }
    tok->entries = (tok_entry_t *)calloc((size_t)n, sizeof(tok_entry_t));
    for (int i = 0; i < 256; i++) tok->byte_tokens[i] = -1;

    uint32_t ht_sz = next_pow2((uint32_t)n * 2u);
    tok->tok_ht = (ht_slot_t *)malloc((size_t)ht_sz * sizeof(ht_slot_t));
    tok->tok_ht_mask = ht_sz - 1u;
    for (uint32_t i = 0; i < ht_sz; i++) tok->tok_ht[i].id = -1;

    const uint8_t *p = kv_toks->v.arr.raw;
    for (int i = 0; i < n; i++) {
        uint64_t len = 0;
        memcpy(&len, p, 8);
        p += 8;
        tok->entries[i].str = (const char *)p;
        tok->entries[i].len = (uint32_t)len;
        p += len;

        uint64_t h = fnv1a(tok->entries[i].str, len);
        uint32_t idx = (uint32_t)h & tok->tok_ht_mask;
        while (tok->tok_ht[idx].id >= 0) idx = (idx + 1u) & tok->tok_ht_mask;
        tok->tok_ht[idx].hash = h;
        tok->tok_ht[idx].id = i;

        /* Detect <0xXX> byte tokens */
        if (len == 6 && tok->entries[i].str[0] == '<' &&
            tok->entries[i].str[1] == '0' && tok->entries[i].str[2] == 'x' &&
            tok->entries[i].str[5] == '>') {
            char hex[3] = { tok->entries[i].str[3], tok->entries[i].str[4], '\0' };
            unsigned int bval = 0;
            if (sscanf(hex, "%x", &bval) == 1 && bval < 256) {
                tok->byte_tokens[bval] = i;
            }
        }
    }

    const gguf_kv_t *kv_scores = gguf_find_kv(gguf, "tokenizer.ggml.scores");
    if (kv_scores && kv_scores->type == GGUF_TYPE_ARRAY && (int)kv_scores->v.arr.len == n) {
        const float *sc = (const float *)kv_scores->v.arr.raw;
        for (int i = 0; i < n; i++) tok->entries[i].score = sc[i];
    }

    const gguf_kv_t *kv_types = gguf_find_kv(gguf, "tokenizer.ggml.token_type");
    if (kv_types && kv_types->type == GGUF_TYPE_ARRAY && (int)kv_types->v.arr.len == n) {
        const int32_t *tt = (const int32_t *)kv_types->v.arr.raw;
        for (int i = 0; i < n; i++) tok->entries[i].type = tt[i];
    }

    int im_end = tokenizer_find_token(tok, "<|im_end|>", 10);
    int turn_end = tokenizer_find_token(tok, "<turn|>", 7);
    if (im_end >= 0) tok->eot_id = im_end;
    else if (turn_end >= 0) tok->eot_id = turn_end;

    /* Load BPE merges if present */
    const gguf_kv_t *kv_merges = gguf_find_kv(gguf, "tokenizer.ggml.merges");
    if (kv_merges && kv_merges->type == GGUF_TYPE_ARRAY && kv_merges->v.arr.len > 0) {
        uint64_t nm = kv_merges->v.arr.len;
        uint32_t msz = next_pow2((uint32_t)nm * 2u);
        tok->merge_ht = (merge_slot_t *)malloc((size_t)msz * sizeof(merge_slot_t));
        tok->merge_ht_mask = msz - 1u;
        for (uint32_t i = 0; i < msz; i++) tok->merge_ht[i].rank = -1;

        const uint8_t *mp = kv_merges->v.arr.raw;
        for (uint64_t i = 0; i < nm; i++) {
            uint64_t len = 0;
            memcpy(&len, mp, 8);
            mp += 8;
            const char *s = (const char *)mp;
            mp += len;
            const char *sp = (const char *)memchr(s, ' ', len);
            if (!sp) continue;
            size_t l1 = (size_t)(sp - s);
            size_t l2 = len - l1 - 1;
            int id1 = tokenizer_find_token(tok, s, l1);
            int id2 = tokenizer_find_token(tok, sp + 1, l2);
            if (id1 < 0 || id2 < 0) continue;
            uint64_t key = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
            uint32_t idx = (uint32_t)mix64(key) & tok->merge_ht_mask;
            while (tok->merge_ht[idx].rank >= 0 && tok->merge_ht[idx].key != key) {
                idx = (idx + 1u) & tok->merge_ht_mask;
            }
            if (tok->merge_ht[idx].rank < 0) {
                tok->merge_ht[idx].key = key;
                tok->merge_ht[idx].rank = (int32_t)i;
            }
        }
        tok->has_merges = 1;
    }

    return tok;
}

void tokenizer_destroy(tokenizer_t *tok) {
    if (!tok) return;
    free(tok->entries);
    free(tok->tok_ht);
    free(tok->merge_ht);
    free(tok);
}

int tokenizer_vocab_size(const tokenizer_t *tok) { return tok ? tok->vocab_size : 0; }
int tokenizer_bos_id(const tokenizer_t *tok)     { return tok ? tok->bos_id : 2; }
int tokenizer_eos_id(const tokenizer_t *tok)     { return tok ? tok->eos_id : 1; }
int tokenizer_eot_id(const tokenizer_t *tok)     { return tok ? tok->eot_id : 106; }

static size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0)    return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

/* Encode a plain text chunk (no special tokens) using either GPT-2 byte-level BPE
 * or Gemma 4 SentencePiece-BPE. */
static int encode_plain(const tokenizer_t *tok, const char *s, size_t len,
                        int32_t *out, int max_out) {
    if (len == 0) return 0;

    char *norm = NULL;
    size_t nlen = 0;
    int32_t *syms = NULL;
    int nsyms = 0;

    if (tok->is_gpt2) {
        /* GPT-2 byte-level BPE: map every raw byte -> Unicode char token */
        syms = (int32_t *)malloc((len + 4) * sizeof(int32_t));
        for (size_t i = 0; i < len; i++) {
            uint16_t cp = tok->b2u[(unsigned char)s[i]];
            char u[4];
            int ul = encode_utf8_cp(cp, u);
            int id = tokenizer_find_token(tok, u, (size_t)ul);
            if (id >= 0) syms[nsyms++] = id;
        }
    } else {
        /* Replace ASCII ' ' with U+2581 (▁) as Gemma 4 SentencePiece-BPE expects */
        size_t cap = len * 3 + 16;
        norm = (char *)malloc(cap);
        for (size_t i = 0; i < len; i++) {
            if (s[i] == ' ') {
                memcpy(norm + nlen, SP_SPACE, 3);
                nlen += 3;
            } else {
                norm[nlen++] = s[i];
            }
        }

        /* Split into initial UTF-8 character tokens (or byte fallback) */
        syms = (int32_t *)malloc((nlen + 4) * sizeof(int32_t));
        for (size_t i = 0; i < nlen; ) {
            size_t cl = utf8_char_len((unsigned char)norm[i]);
            if (i + cl > nlen) cl = nlen - i;
            int id = tokenizer_find_token(tok, norm + i, cl);
            if (id >= 0) {
                syms[nsyms++] = id;
            } else {
                for (size_t b = 0; b < cl; b++) {
                    int bid = tok->byte_tokens[(unsigned char)norm[i + b]];
                    if (bid >= 0) syms[nsyms++] = bid;
                }
            }
            i += cl;
        }
    }

    /* Iteratively apply highest-priority BPE merge (or highest score merge) */
    char tmp[1024];
    for (;;) {
        int best_pos = -1;
        int best_rank = 0x7FFFFFFF;
        int best_id = -1;

        for (int i = 0; i + 1 < nsyms; i++) {
            const tok_entry_t *e1 = &tok->entries[syms[i]];
            const tok_entry_t *e2 = &tok->entries[syms[i + 1]];
            if (e1->len + e2->len >= sizeof(tmp)) continue;
            if (tok->has_merges) {
                int rank = find_merge_rank(tok, syms[i], syms[i + 1]);
                if (rank >= 0 && rank < best_rank) {
                    memcpy(tmp, e1->str, e1->len);
                    memcpy(tmp + e1->len, e2->str, e2->len);
                    int mid = tokenizer_find_token(tok, tmp, e1->len + e2->len);
                    if (mid >= 0) {
                        best_rank = rank;
                        best_pos = i;
                        best_id = mid;
                    }
                }
            } else {
                memcpy(tmp, e1->str, e1->len);
                memcpy(tmp + e1->len, e2->str, e2->len);
                int mid = tokenizer_find_token(tok, tmp, e1->len + e2->len);
                if (mid >= 0) {
                    int rank = -(int)(tok->entries[mid].score * 1000.0f);
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_pos = i;
                        best_id = mid;
                    }
                }
            }
        }
        if (best_pos < 0) break;
        syms[best_pos] = best_id;
        memmove(&syms[best_pos + 1], &syms[best_pos + 2],
                (size_t)(nsyms - best_pos - 2) * sizeof(int32_t));
        nsyms--;
    }

    int count = (nsyms < max_out) ? nsyms : max_out;
    memcpy(out, syms, (size_t)count * sizeof(int32_t));
    free(syms);
    free(norm);
    return count;
}

/* Recognize common Gemma 4 & LFM3 control tokens inline when encoding chat prompts */
static const char *SPECIAL_TOKS[] = {
    "<bos>", "<eos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>",
    "<|startoftext|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<think>", "</think>", "<|pad|>", "<|fim_pre|>", "<|fim_mid|>", "<|fim_suf|>",
    NULL
};

int tokenizer_encode(const tokenizer_t *tok, const char *text,
                     int32_t *out_ids, int max_out) {
    if (!tok || !text || !out_ids || max_out <= 0) return -1;
    int total = 0;
    const char *p = text;
    const char *chunk_start = p;

    while (*p && total < max_out) {
        int matched_id = -1;
        size_t matched_len = 0;
        if (*p == '<') {
            for (int k = 0; SPECIAL_TOKS[k]; k++) {
                size_t sl = strlen(SPECIAL_TOKS[k]);
                if (strncmp(p, SPECIAL_TOKS[k], sl) == 0) {
                    int id = tokenizer_find_token(tok, SPECIAL_TOKS[k], sl);
                    if (id >= 0) {
                        matched_id = id;
                        matched_len = sl;
                        break;
                    }
                }
            }
        }
        if (matched_id >= 0) {
            if (p > chunk_start) {
                int n = encode_plain(tok, chunk_start, (size_t)(p - chunk_start),
                                     out_ids + total, max_out - total);
                if (n < 0) return -1;
                total += n;
            }
            if (total < max_out) out_ids[total++] = matched_id;
            p += matched_len;
            chunk_start = p;
        } else {
            p++;
        }
    }
    if (p > chunk_start && total < max_out) {
        int n = encode_plain(tok, chunk_start, (size_t)(p - chunk_start),
                             out_ids + total, max_out - total);
        if (n < 0) return -1;
        total += n;
    }
    return total;
}

int tokenizer_decode_token(const tokenizer_t *tok, int32_t id,
                           char *buf, size_t buf_cap) {
    if (!tok || !buf || buf_cap == 0) return 0;
    if (id < 0 || id >= tok->vocab_size) { buf[0] = '\0'; return 0; }
    const tok_entry_t *e = &tok->entries[id];

    /* Byte fallback <0xXX> */
    if (e->len == 6 && e->str[0] == '<' && e->str[1] == '0' &&
        e->str[2] == 'x' && e->str[5] == '>') {
        char hex[3] = { e->str[3], e->str[4], '\0' };
        unsigned int bval = 0;
        if (sscanf(hex, "%x", &bval) == 1 && buf_cap >= 2) {
            buf[0] = (char)(uint8_t)bval;
            buf[1] = '\0';
            return 1;
        }
    }

    size_t out = 0;
    if (tok->is_gpt2) {
        for (uint32_t i = 0; i < e->len && out + 1 < buf_cap; ) {
            size_t consumed = 1;
            uint32_t cp = decode_utf8_cp(e->str + i, e->len - i, &consumed);
            if (cp < 512u && tok->u2b[cp] >= 0) {
                buf[out++] = (char)(uint8_t)tok->u2b[cp];
            } else {
                for (size_t k = 0; k < consumed && out + 1 < buf_cap; k++) {
                    buf[out++] = e->str[i + k];
                }
            }
            i += (uint32_t)consumed;
        }
        buf[out] = '\0';
        return (int)out;
    }

    for (uint32_t i = 0; i < e->len && out + 1 < buf_cap; ) {
        if (i + 3 <= e->len && memcmp(e->str + i, SP_SPACE, 3) == 0) {
            buf[out++] = ' ';
            i += 3;
        } else {
            buf[out++] = e->str[i++];
        }
    }
    buf[out] = '\0';
    return (int)out;
}
