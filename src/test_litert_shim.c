#include "litert/coreai_runtime_wrapper.h"
#include "gemma4_ane.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * End-to-end test exercising the exact Google LiteRT `coreai_runtime_wrapper.h`
 * C ABI on Linux M1 Apple Neural Engine (/dev/accel/accel0):
 *   1. Standalone ANE matmul via `ane://gemm` + owned buffers + view + lock checks
 *   2. Full Gemma 4 E2B prefill + autoregressive decode via `CoreAiModelLoad`
 */

static void check_err(const char *step, int ok, const char *err) {
    if (!ok) {
        fprintf(stderr, "FAIL [%s]: %s\n", step, err ? err : "(null)");
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "models/gemma-4-E2B-it-Q4_0.gguf";
    const char *err = NULL;

    printf("=== 1. Testing LiteRT CoreAI C ABI buffers & standalone ANE matmul ===\n");
    CoreAiModelHandle m_gemm = CoreAiModelLoad("ane://gemm", 3 /* NEURAL_ENGINE */, 0, &err);
    check_err("CoreAiModelLoad(ane://gemm)", m_gemm != NULL, err);

    CoreAiFunctionHandle fn_mm = CoreAiModelLoadFunction(m_gemm, "matmul", &err);
    check_err("CoreAiModelLoadFunction(matmul)", fn_mm != NULL, err);

    int w_shape[2] = { 512, 1536 };
    int x_shape[1] = { 1536 };
    int y_shape[1] = { 512 };
    CoreAiBufferHandle bw = CoreAiOwnedBufferCreate(w_shape, 2, "float32", 512 * 1536 * sizeof(float), &err);
    CoreAiBufferHandle bx = CoreAiOwnedBufferCreate(x_shape, 1, "float32", 1536 * sizeof(float), &err);
    CoreAiBufferHandle by = CoreAiOwnedBufferCreate(y_shape, 1, "float32", 512 * sizeof(float), &err);
    check_err("OwnedBufferCreate", bw && bx && by, err);
    check_err("StorageKind", CoreAiOwnedBufferStorageKind(bw) == 0, "expected 0");

    void *pw = NULL, *px = NULL, *py = NULL;
    check_err("Lock W", CoreAiOwnedBufferLock(bw, 1, &pw, &err) == 0, err);
    check_err("Lock X", CoreAiOwnedBufferLock(bx, 1, &px, &err) == 0, err);
    float *W = (float *)pw, *X = (float *)px;
    for (int i = 0; i < 512 * 1536; i++) W[i] = ((i % 17) - 8) * 0.005f;
    for (int i = 0; i < 1536; i++) X[i] = ((i % 13) - 6) * 0.05f;
    check_err("Unlock W", CoreAiOwnedBufferUnlock(bw, &err) == 0, err);
    check_err("Unlock X", CoreAiOwnedBufferUnlock(bx, &err) == 0, err);

    /* Verify LiteRT contract: inference rejects CPU-locked owned buffer */
    check_err("Lock Y for negative test", CoreAiOwnedBufferLock(by, 1, &py, &err) == 0, err);
    const char *in_names[2] = { "weights", "activation" };
    CoreAiBufferHandle ins[2] = { bw, bx };
    const char *out_names[1] = { "output" };
    CoreAiBufferHandle outs[1] = { by };
    int locked_rc = CoreAiFunctionRunBuffers(fn_mm, in_names, ins, 2, out_names, outs, 1, 1, &err);
    check_err("Reject CPU-locked buffer during inference", locked_rc != 0, "should have rejected");
    free((void *)err); err = NULL;
    check_err("Unlock Y", CoreAiOwnedBufferUnlock(by, &err) == 0, err);

    check_err("Run matmul on ANE", CoreAiFunctionRunBuffers(fn_mm, in_names, ins, 2, out_names, outs, 1, 1, &err) == 0, err);

    check_err("Lock Y readback", CoreAiOwnedBufferLock(by, 0, &py, &err) == 0, err);
    const float *Y = (const float *)py;
    double dot = 0, na = 0, nb = 0;
    for (int r = 0; r < 512; r++) {
        double ref = 0;
        for (int c = 0; c < 1536; c++) ref += (double)W[r * 1536 + c] * (double)X[c];
        dot += (double)Y[r] * ref;
        na += (double)Y[r] * (double)Y[r];
        nb += ref * ref;
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    printf("LiteRT CoreAI C ABI matmul(512x1536) on M1 ANE: cosine=%.6f\n", cos_sim);
    check_err("Matmul accuracy", cos_sim > 0.9999, "cosine too low");
    CoreAiOwnedBufferUnlock(by, &err);

    CoreAiBufferDestroy(bw); CoreAiBufferDestroy(bx); CoreAiBufferDestroy(by);
    CoreAiFunctionDestroy(fn_mm);
    CoreAiModelDestroy(m_gemm);

    printf("\n=== 2. Testing Gemma 4 E2B via LiteRT CoreAI C ABI (prefill + decode_token) ===\n");
    CoreAiModelHandle m_llm = CoreAiModelLoad(model_path, 3 /* NEURAL_ENGINE */, 0, &err);
    check_err("CoreAiModelLoad(gemma4)", m_llm != NULL, err);

    CoreAiFunctionHandle fn_pf  = CoreAiModelLoadFunction(m_llm, "prefill_128", &err);
    CoreAiFunctionHandle fn_dec = CoreAiModelLoadFunction(m_llm, "decode_token", &err);
    check_err("Load prefill_128 & decode_token", fn_pf && fn_dec, err);

    /* Inspect reflection metadata */
    char pname[64];
    printf("decode_token ports: inputs=%d (", CoreAiFunctionGetNumInputs(fn_dec));
    for (int i = 0; i < CoreAiFunctionGetNumInputs(fn_dec); i++) {
        CoreAiFunctionGetInputName(fn_dec, i, pname, sizeof(pname));
        printf("%s%s", i ? ", " : "", pname);
    }
    printf(") -> outputs=%d (", CoreAiFunctionGetNumOutputs(fn_dec));
    for (int i = 0; i < CoreAiFunctionGetNumOutputs(fn_dec); i++) {
        CoreAiFunctionGetOutputName(fn_dec, i, pname, sizeof(pname));
        printf("%s%s", i ? ", " : "", pname);
    }
    printf(")\n");

    /* Run BOS + "The capital of France is" (via prefill_128) and decode 1 token */
    int32_t prompt[5] = { 2, 818, 5279, 529, 7001 }; /* <bos> + short probe */
    int32_t start_pos = 0;
    const int V = 262144;
    float *logits = (float *)calloc((size_t)V, sizeof(float));

    int pf_shape[1] = { 5 }, s_shape[1] = { 1 }, l_shape[1] = { V };
    CoreAiBufferHandle b_ptoks = CoreAiBufferCreate(pf_shape, 1, "int32", prompt, sizeof(prompt), &err);
    CoreAiBufferHandle b_spos  = CoreAiBufferCreate(s_shape, 1, "int32", &start_pos, sizeof(start_pos), &err);
    CoreAiBufferHandle b_log   = CoreAiBufferCreate(l_shape, 1, "float32", logits, (size_t)V * sizeof(float), &err);
    check_err("Create prefill buffers", b_ptoks && b_spos && b_log, err);

    const char *pf_in[2] = { "token_ids", "start_pos" };
    CoreAiBufferHandle pf_ins[2] = { b_ptoks, b_spos };
    const char *pf_out[1] = { "logits" };
    CoreAiBufferHandle pf_outs[1] = { b_log };

    check_err("Run prefill_128 on ANE",
              CoreAiFunctionRunBuffers(fn_pf, pf_in, pf_ins, 2, pf_out, pf_outs, 1, 1, &err) == 0, err);

    int32_t next_tok = gemma4_sample(logits, V, 0.0f, 1.0f, NULL);
    printf("prefill_128 -> next token id = %d (logit=%.3f)\n", next_tok, logits[next_tok]);

    int32_t dec_pos = 5;
    CoreAiBufferHandle b_dtok = CoreAiBufferCreate(s_shape, 1, "int32", &next_tok, sizeof(next_tok), &err);
    CoreAiBufferHandle b_dpos = CoreAiBufferCreate(s_shape, 1, "int32", &dec_pos, sizeof(dec_pos), &err);
    const char *dec_in[2] = { "token_id", "pos" };
    CoreAiBufferHandle dec_ins[2] = { b_dtok, b_dpos };
    check_err("Run decode_token on ANE",
              CoreAiFunctionRunBuffers(fn_dec, dec_in, dec_ins, 2, pf_out, pf_outs, 1, 1, &err) == 0, err);
    int32_t next_tok2 = gemma4_sample(logits, V, 0.0f, 1.0f, NULL);
    printf("decode_token -> next token id = %d (logit=%.3f)\n", next_tok2, logits[next_tok2]);

    CoreAiBufferDestroy(b_ptoks); CoreAiBufferDestroy(b_spos);
    CoreAiBufferDestroy(b_dtok);  CoreAiBufferDestroy(b_dpos);
    CoreAiBufferDestroy(b_log);
    free(logits);
    CoreAiFunctionDestroy(fn_pf);
    CoreAiFunctionDestroy(fn_dec);
    CoreAiModelDestroy(m_llm);

    printf("LITERT_COREAI_LINUX_SHIM_PASS\n");
    return 0;
}
