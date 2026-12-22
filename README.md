# gemma4-ane-linux — Gemma 4 E2B & LiteRT CoreAI Linux Port for Apple Neural Engine (M1 H13)

Native C + ARM64 NEON + Apple M1 Neural Engine (`/dev/accel/accel0`, Aurora/omarchy-ane DRM ABI-1) runtime for **Gemma 4 E2B**, together with a drop-in Linux implementation of Google LiteRT's **`coreai_runtime_wrapper.h`** C ABI (`libLiteRtCoreAiLinux.so`) and a hardware-verified **fused H13G `.hwx` replay engine** (`ane_hwx_run`).

## Architecture

1. **Zero-macOS H13 ANE GEMM Engine** (`include/ane_h13.h`, `src/ane_h13.c`)
   - Executes arbitrary matrix projections on `/dev/accel/accel0` via `512×512` FP16 tiles (`DRM_IOCTL_ANE_SUBMIT_BATCH`).
   - Double-buffered ping-pong DRM BOs overlap ARM64 NEON (`-march=armv8.5-a+fp16+dotprod -mtune=apple-m1`) Q4_0/Q8_0/BF16 dequant+transpose+pack with ANE execution.
   - L1-cached 32 KB staging buffer + sequential `memcpy` prevents Write-Combining (WC) mmap fragmentation (~4.8× faster weight packing).
   - Measured floor: **0.05–0.08 ms/tile** (`cos = 1.000000` vs FP32 reference).

2. **Full 35-Layer Gemma 4 E2B Runtime** (`include/gemma4_ane.h`, `src/gemma4_ane.c`, `src/gguf.c`, `src/tokenizer.c`, `src/main.c`)
   - Exact Gemma 4 E2B math verified against FP32 CPU reference (`cosine = 0.999768` across all 262,144 logits, bit-identical greedy token generation):
     - Per-Layer Embeddings (PLE: token table + `per_layer_model_proj` + scaled RMSNorm + per-layer GeGLU injection)
     - 4:1 interleaved Sliding Window (`w=512`, `hd=256`, `theta=10k`) and Global (`hd=512`, proportional NEOX RoPE `partial=0.25`, `theta=1M`) attention with `scale=1.0` and weightless V-norm
     - 20 KV-shared layers (`layers 15..34` reuse KV from layers `13`/`14`) with double-wide MLP (`12288`) and `prune_shared` prefill pruning
     - Batched weight-reuse prefill (`gemma4_prefill_tokens`) + tied `Q8_0` `lm_head` + `30.0` logit softcapping.

3. **LiteRT AppleCoreAI C ABI Linux Shim** (`include/litert/coreai_runtime_wrapper.h`, `src/litert_coreai_linux.c`, `build/libLiteRtCoreAiLinux.so`)
   - Implements all 13 symbols of Google LiteRT's `coreai_runtime_wrapper.h` C ABI (`CoreAiModelLoad`, `CoreAiModelLoadFunction`, `CoreAiFunctionRunBuffers`, refcounted 64-byte aligned `CoreAiOwnedBuffer*` + lock/view contracts) backed by `/dev/accel/accel0`.
   - Links directly with LiteRT's portable C++ `//litert/vendors/apple_coreai/dispatch:dispatch_api_cc` on Linux.

4. **Fused H13G `.hwx` Replay Engine & Zero-Dualboot Kit Pipeline** (`include/ane_hwx_replay.h`, `src/ane_hwx_replay.c`, `src/ane_hwx_run.c`, `hwx-kit/macos_compile_gemma4_e2b.py`)
   - Native C Mach-O H13G `.hwx` loader + resident BAR/surface allocator + `ANE_FIFO_NID` bootstrap patcher.
   - Hardware-verified on live M1 `/dev/accel/accel0` against a 162 MB 14-layer fused transformer (`2,492` TDs in **6.495 ms/call**, `154 calls/s`) and 114 MB `lm_head` (**2.669 ms/call**, `374.6 calls/s`).
   - `hwx-kit/macos_compile_gemma4_e2b.py` compiles Gemma 4 E2B **once** on macOS into a ~10–15 MB **weight-free** redistributable template kit so **no Linux end user ever needs macOS or dual-boot**.

## Build & Run

```bash
make
make download-model   # downloads ggml-org/gemma-4-E2B-it-GGUF (Q4_0, 2.84 GB)

# 1. Verify H13 ANE GEMM primitives on /dev/accel/accel0
./build/ane_bench 12 4

# 2. Verify full 35-layer Gemma 4 E2B ANE logits vs FP32 CPU reference
./build/gemma4-ane --verify -p "What is the capital of France?"

# 3. Run Gemma 4 E2B (100% H13 ANE, or ANE-Hybrid with NEON lm_head)
./build/gemma4-ane --backend ane    -p "What is the capital of France? Answer in one short sentence." -n 32
./build/gemma4-ane --backend hybrid -p "Napisz jedno krótkie zdanie o Warszawie." -n 32

# 4. Test the LiteRT AppleCoreAI C ABI Linux shared library
./build/test_litert_shim

# 5. Run any fused H13G .hwx binary directly on /dev/accel/accel0
./build/ane_hwx_run /path/to/model.hwx 20
```

## Measured Results (MacBook Air M1 `t8103`, 8 GB RAM, Linux 7.3.0, `/dev/accel/accel0`)

| Component / Mode | Accuracy vs FP32 CPU | Prefill | Decode / Latency |
|---|---|---|---|
| H13 ANE GEMM `6144×1536` (`Q4_0`, 36 tiles) | `cos = 1.000000` | — | **2.51 ms** (`0.07 ms/tile`) |
| Gemma 4 E2B — **100% H13 ANE** (tiled, zero macOS) | `cos = 0.999768` (bit-exact tokens) | **5.26 tok/s** | **1.24 tok/s** |
| Gemma 4 E2B — **ANE-Hybrid** (35L ANE + NEON head) | `cos = 0.999768` (bit-exact tokens) | **6.55 tok/s** | **1.90 tok/s** |
| Gemma 4 E2B — **CPU NEON Reference** | `1.000000` (baseline) | 26.10 tok/s | 12.16 tok/s |
| LiteRT CoreAI C ABI Shim (`libLiteRtCoreAiLinux.so`) | `cos = 1.000000` (`matmul`), PASS | PASS (`prefill_128`) | PASS (`decode_token`) |
| Fused H13G `.hwx` C Replay (`ane_hwx_run`, 14L 162 MB) | hardware-verified on `/dev/accel/accel0` | — | **6.495 ms/call** (`154 calls/s`) |
| Fused H13G `.hwx` C Replay (`ane_hwx_run`, `lm_head` 114 MB) | hardware-verified on `/dev/accel/accel0` | — | **2.669 ms/call** (`374.6 calls/s`) |
