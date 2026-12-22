#ifndef TOKENIZER_H
#define TOKENIZER_H

#include "gguf.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tokenizer tokenizer_t;

tokenizer_t *tokenizer_create(const gguf_file_t *gguf);
void tokenizer_destroy(tokenizer_t *tok);

int tokenizer_vocab_size(const tokenizer_t *tok);
int tokenizer_bos_id(const tokenizer_t *tok);
int tokenizer_eos_id(const tokenizer_t *tok);
int tokenizer_eot_id(const tokenizer_t *tok); /* <turn|> (106) */

/* Look up an exact token string (e.g. "<|turn>", "<bos>"), returns -1 if not found */
int tokenizer_find_token(const tokenizer_t *tok, const char *s, size_t len);

/* Encode UTF-8 text into token IDs (does NOT prepend BOS). Returns count or -1. */
int tokenizer_encode(const tokenizer_t *tok, const char *text,
                     int32_t *out_ids, int max_out);

/* Decode a single token ID into UTF-8 bytes written to buf (NUL-terminated).
 * Returns number of bytes written (excluding NUL). */
int tokenizer_decode_token(const tokenizer_t *tok, int32_t id,
                           char *buf, size_t buf_cap);

#ifdef __cplusplus
}
#endif

#endif /* TOKENIZER_H */
