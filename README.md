# Gemma 4 E2B on the Apple M1 Neural Engine under Linux

**A Native C/NEON Runtime, LiteRT AppleCoreAI C ABI Shim, and H13G Mach-O `.hwx` Execution Engine for `/dev/accel/accel0`**

[![Platform](https://img.shields.io/badge/platform-Apple%20M1%20(t8103)%20%2F%20Asahi%20Linux-111827)](#2-hardware--kernel-environment)
[![Kernel](https://img.shields.io/badge/driver-omarchy--ane%20DRM%20ABI--1-0f766e)](#2-hardware--kernel-environment)
[![Parity](https://img.shields.io/badge/logit%20cosine-0.999878-2563eb)](#6-empirical-evaluation)
[![License](https://img.shields.io/badge/license-MIT-6b7280)](LICENSE)

---

## Abstract

We present **`gemma4-ane-linux`**, a zero-dependency C/ARM64-NEON inference stack that executes the full **35-layer Gemma 4 E2B (`google/gemma-4-E2B-it`)** language model on the **Apple M1 Neural Engine (H13 / `t8103`)** under Asahi/Aurora Linux via the `omarchy-ane` DRM accelerator interface (`/dev/accel/accel0`). The project resolves two complementary deployment paths:

1. **Zero-macOS Tiled Execution Engine (`ane_h13.c`):** Compiles arbitrary `Q4_0`, `Q8_0`, `BF16`, `F16`, and `F32` matrix projections directly into canonical H13 `512×512` FP16 task descriptors dispatched through `DRM_IOCTL_ANE_SUBMIT_BATCH` with double-buffered ping-pong DMA buffers and L1-resident Write-Combining staging. Achieves **`cos = 0.999878`** across all 262,144 output logits against an FP32 CPU reference and bit-identical greedy decoding on live M1 hardware — requiring **no macOS toolchain**.
2. **LiteRT AppleCoreAI Linux C ABI Shim (`libLiteRtCoreAiLinux.so`):** Drop-in Linux implementation of Google LiteRT's `coreai_runtime_wrapper.h` C ABI (13 exported symbols, 64-byte-aligned refcounted buffer contracts) backed by `/dev/accel/accel0`.
3. **Fused H13G `.hwx` Replay Engine & One-Time Template Pipeline (`ane_hwx_replay.c`, `hwx-kit/`):** Native C Mach-O H13G (`0xBEEFFACE`, `cputype=128`, `cpusubtype=4`) loader with resident BAR allocation, `ANE_FIFO_NID` bootstrap patching, and built-in `status.json` surface-stride transport. A checkpointed, low-disk macOS build pipeline (`compile_macos.sh` + `macos_compile_gemma4_e2b.py` + `ane_compile_hwx.mm`) has been verified end-to-end on M1 macOS to emit all **7 fused 5-layer H13G `.hwx` binaries covering all 35 layers of Gemma 4 E2B (1.32 GiB total)**, plus a `__TEXT_CONST_TAIL` stripper for producing weight-free redistributable templates.

---

## 1. Motivation & Problem Statement

On macOS, Google's LiteRT AppleCoreAI vendor backend delegates model execution to Apple's closed-source `CoreML` / `ANECompiler.framework` stack. On Asahi/Aurora Linux, no vendor `CoreML` runtime or open-source H13G graph compiler exists; only the kernel DRM driver (`ane`, exposing `/dev/accel/accel0`) provides DMA buffer allocation (`BO_INIT`/`BO_FREE`) and task-descriptor submission (`SUBMIT`/`SUBMIT_BATCH`).

Bridging this gap for modern edge LLMs such as **Gemma 4 E2B** requires solving four systems-level challenges:
- **No runtime compiler on Linux:** Arbitrary linear layers must be either lowered directly into hardware-valid H13 DMA task descriptors on Linux or replayed from precompiled Mach-O H13G `.hwx` graphs produced once on macOS.
- **Write-Combining (WC) DMA stalls:** DRM GEM `mmap` regions on ARM64 Linux are mapped Write-Combining; strided FP16 matrix transposes written straight into WC memory shatter write-combining buffers and degrade throughput by ~4.8×.
- **Architectural fidelity:** Gemma 4 E2B introduces Per-Layer Embeddings (PLE), 4:1 interleaved Sliding Window / Global attention with `scale = 1.0`, weightless V-RMSNorm, proportional partial RoPE, and 20 KV-shared layers with double-wide MLPs (`12288`).
- **ABI compatibility:** Existing LiteRT dispatch code expects the exact C symbol surface and buffer-locking semantics of `coreai_runtime_wrapper.h`.

---

## 2. Hardware & Kernel Environment

All measurements and hardware validations in this report were collected on a single unmodified laptop:

| Property | Value |
|---|---|
| Device | MacBook Air M1 (`apple,j313`, `apple,t8103`, 8 GB unified LPDDR4X, ~68.25 GB/s peak) |
| Neural Engine | Apple H13G (16 cores, `cputype=128`, `cpusubtype=4`, FP16 native) |
| Operating System | Linux `7.3.0` (`aarch64`, Asahi/Aurora kernel, NixOS) |
| Accelerator Interface | `/dev/accel/accel0` (`omarchy-ane` DRM ABI-1, `SUBMIT` + `SUBMIT_BATCH`) |
| Compiler Toolchain | GCC `16.2.0` (`-O3 -march=armv8.5-a+fp16+dotprod -mtune=apple-m1`) |
| Reference Model | `ggml-org/gemma-4-E2B-it-GGUF` (`gemma-4-E2B-it-Q4_0.gguf`, 2.84 GB, 541 tensors) |

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph App["Application / Dispatch Layer"]
        CLI["build/gemma4-ane (CLI)"]
        LITERT["Google LiteRT Dispatch"]
    end

    subgraph Runtime["gemma4-ane-linux (Native C + ARM64 NEON)"]
        SHIM["libLiteRtCoreAiLinux.so<br/>coreai_runtime_wrapper.h (13 symbols)"]
        CORE["gemma4_ane.c<br/>35L Transformer + PLE + KV-Sharing"]
        GGUF["gguf.c + tokenizer.c<br/>mmap GGUF v3 &amp; BPE"]
        TILED["ane_h13.c<br/>512×512 FP16 Tile Engine<br/>Double-buffered WC Staging"]
        HWX["ane_hwx_replay.c<br/>Mach-O H13G .hwx Loader<br/>status.json Surface Transport"]
    end

    subgraph Kernel["Asahi / Aurora Linux Kernel"]
        DRM["/dev/accel/accel0<br/>DRM_IOCTL_ANE_BO_INIT / SUBMIT_BATCH"]
    end

    HW["Apple M1 H13 ANE (16-core)"]

    LITERT --> SHIM --> CORE
    CLI --> CORE
    CORE --> GGUF
    CORE -->|"--backend ane / hybrid<br/>(Zero macOS)"| TILED
    CORE -.->|"fused replay<br/>(ane_hwx_run)"| HWX
    TILED --> DRM --> HW
    HWX --> DRM
```

### 3.1 H13 `512×512` Tiled GEMM Engine (`src/ane_h13.c`)

To execute arbitrary projections `W ∈ ℝ^{M×K}` without macOS compilation, matrices are partitioned into `512×512` FP16 tiles (`0x80000` bytes each, 16 output-channel groups × 32 channels × 512 input channels). Key implementation decisions:

1. **`DRM_IOCTL_ANE_SUBMIT_BATCH` workaround:** Multi-TD chaining inside a single H13 task buffer returns `-ENOSPC` (`-28`) under the current ABI-1 driver. We pack up to `N` contiguous 512 KB weight blobs into one command BO starting at `KRN_BASE_OFF = 0x280` and issue `N` verified `td_count = 1` descriptors per ioctl with distinct `tsk_size = KRN_BASE_OFF + k · 0x80000`, allowing the kernel to rebase `BAR[KRN]` per tile with zero extra copies.
2. **L1-resident Write-Combining staging:** Each 32 KB output-channel group (`32×512` FP16) is dequantized (`Q4_0`, `Q8_0`, `Q6_K`, `BF16`, `F16`, or `F32`) and transposed via NEON `8×8` `vtrn1q`/`vtrn2q` butterfly kernels inside a 64-byte-aligned 32 KB stack buffer, then flushed to the WC-mapped DRM BO via a single contiguous `memcpy`.
3. **Ping-pong overlap:** A 4-thread Firestorm P-core worker pool (`CPU 4..7`) packs tile chunk `t + 1` into slot `B` while a dedicated submitter thread executes tile chunk `t` on `/dev/accel/accel0` from slot `A`.

### 3.2 Gemma 4 E2B Architectural Fidelity (`src/gemma4_ane.c`)

| Parameter | Specification |
|---|---|
| Layers | `35` total: `15` own-KV (`0..14`) + `20` KV-shared (`15..34`) |
| Attention pattern | `4:1` interleaved Sliding Window (`w = 512`, `d_h = 256`, `θ = 10^4`) & Global (`d_h = 512`, `θ = 10^6`, proportional RoPE `0.25`) |
| Attention heads | `H_q = 8`, `H_kv = 1`, `scale = 1.0`, affine Q/K RMSNorm + weightless V-RMSNorm |
| Hidden / FFN | `d_model = 1536`, `d_ff = 6144` (layers `0..14`), `d_ff = 12288` (layers `15..34`, GeGLU-tanh) |
| Per-Layer Embeddings | `d_ple = 256` token lookup + `per_layer_model_proj` + scaled RMSNorm + per-layer gated injection |
| Output head | Tied `Q8_0` (`262,144 × 1536`), logit softcapping `30.0 · tanh(x / 30.0)` |

### 3.3 LiteRT AppleCoreAI C ABI Shim (`src/litert_coreai_linux.c`)

`build/libLiteRtCoreAiLinux.so` exports all 13 symbols of Google LiteRT's `include/litert/coreai_runtime_wrapper.h`:
- Model lifecycle: `CoreAiModelLoad`, `CoreAiModelLoadFunction`, `CoreAiModelRelease`, `CoreAiFunctionRelease`, `CoreAiFunctionGet*`, `CoreAiFunctionRunBuffers`
- Buffer contract: refcounted, 64-byte-aligned `CoreAiOwnedBuffer*` creation, lock/unlock, and view inspection backed by host/ANE buffers

This enables linking directly with LiteRT's portable C++ `//litert/vendors/apple_coreai/dispatch:dispatch_api_cc` on Linux.

### 3.4 Fused H13G `.hwx` Replay Engine (`src/ane_hwx_replay.c`)

For maximum throughput, `ane_hwx_replay.c` loads precompiled Apple H13G Mach-O containers (`magic = 0xBEEFFACE`, `cputype = 128`, `cpusubtype = 4`):
1. Validates `LC_SEGMENT_64`, `LC_UNIXTHREAD` (`flavor = 1`), and `LC_SYMTAB`.
2. Allocates persistent resident DRM GEM BOs for `__TEXT` (task descriptors + constants tail), `__DATA` (scratch), and every external I/O surface (`__FVMLIB`).
3. Patches the bootstrap task descriptor's network ID field to `ANE_FIFO_NID = 0x40` (`(w0 & ~(0xFF << 16)) | (64 << 16)`).
4. Parses `coremlcompiler`/`ANECompiler` `status.json` (`LiveInputList` / `LiveOutputList`) to honor exact compiler-allocated byte strides (`BatchStride`, `PlaneStride`, `DepthStride`, `RowStride`, `2`), exposing prefix-only KV cache updates (`ane_hwx_write_cache_rows_f16` / `ane_hwx_read_cache_prefix_f16`) and zero-copy mapped FP16 argmax (`ane_hwx_argmax_row_f16`).

---

## 4. One-Time macOS H13G Compilation Pipeline (`hwx-kit/`)

Apple's H13G binary format is emitted solely by Apple's private `ANECompiler.framework`. To eliminate dual-boot requirements for Linux end users, `hwx-kit/` provides a self-contained, checkpointed, low-disk macOS pipeline (Python 3.9+, Bash 3.2+):

- **`hwx-kit/compile_macos.sh`:** Checks macOS environment, true free APFS space (`df -k`), `xcode-select`, `coremlcompiler`, `clang++`, and Python 3.9+; installs missing Python dependencies with `--no-cache-dir` into an isolated `.venv`; compiles `ane_compile_hwx.mm`; and runs the chunked compiler in `--low-disk` mode.
- **`hwx-kit/ane_compile_hwx.mm`:** Minimal `dlopen`-based wrapper around `ANECompiler.framework`'s `ANECCompile(..., TargetArchitecture="h13")`, avoiding private TBD SDK stub dependencies.
- **`hwx-kit/macos_compile_gemma4_e2b.py`:** Exports Gemma 4 E2B chunks with explicit FP16 outputs, redirects `TMPDIR` into `<out>/tmp/`, cleans `.mlpackage` / `_compiled/` / `_hwx/` / `tmp/` immediately after every chunk (including inside `finally:`), checkpoints progress atomically in `kit/state.json`, tries normalized MIL fallback variants on `InvalidNetworkSyntax`, and always splits cleanly at layer `15` so no chunk mixes own-KV and shared-KV masks.

### Real Mach-O Artifacts Produced on M1 macOS (`ANECCompile`, LUT6, `B=8`, `C=512`)

All **7 fused 5-layer chunks** spanning the entire **35-layer Gemma 4 E2B** architecture compiled cleanly on M1 macOS (5 layers/chunk, LUT6 `per_grouped_channel`, `group_size = 16`):

| Chunk | Layers | KV Mode | FFN Width | Compiled `.hwx` Size | SHA-256 Prefix |
|---|---|---|---|---:|---|
| `chunk_L0_4` | `0..4` | own-KV (4 SWA, 1 full) | `6144` | `143,360,000` B (136.7 MiB) | `3468b8b2…` |
| `chunk_L5_9` | `5..9` | own-KV (4 SWA, 1 full) | `6144` | `143,360,000` B (136.7 MiB) | `0965a1ae…` |
| `chunk_L10_14` | `10..14` | own-KV (4 SWA, 1 full) | `6144` | `143,360,000` B (136.7 MiB) | `f28877c4…` |
| `chunk_L15_19` | `15..19` | KV-shared | `12288` | `247,431,168` B (236.0 MiB) | `89064108…` |
| `chunk_L20_24` | `20..24` | KV-shared | `12288` | `247,431,168` B (236.0 MiB) | `ab7a1293…` |
| `chunk_L25_29` | `25..29` | KV-shared | `12288` | `247,431,168` B (236.0 MiB) | `d22318e6…` |
| `chunk_L30_34` | `30..34` | KV-shared | `12288` | `247,431,168` B (236.0 MiB) | `6c6b55e2…` |
| **Total (35L)** | **`0..34`** | **15 own + 20 shared** | — | **`1,419,804,672` B (1.32 GiB)** | — |

Header inspection of `chunk_L0_4.hwx` confirms exact H13G ABI compliance:
- `magic = 0xBEEFFACE`, `cputype = 128`, `cpusubtype = 4`, `filetype = 2`, `ncmds = 58`
- `765` fused task descriptors (`td_size = 504`, `tsk_size = 0x81a00`, `entry = 0x30b70000`)
- `8,585,216` B (`8.19 MiB`) `__DATA` scratch workspace
- `17` distinct external `__FVMLIB` I/O surfaces (`cache_{k,v}_{swa,full}`, `cos/sin/mask_{swa,full}`, `h`, `ple_chunk`, 5 outputs)
- `6,858` Mach-O symbols (including per-engine LUT6 weight banks `K*_ne_0..15` inside `__TEXT`'s constants tail after `BAR[1]`)

> **Implementation note on template stripping:** Because `ANECCompile` places LUT6 weight banks inside `__TEXT` after `BAR[1]` (`tsk_size`) rather than a separate data segment, `strip_hwx_to_template()` now parses `LC_UNIXTHREAD flavor=1` and zeroes `[__TEXT.fileoff + (BAR1 - BAR0) .. __TEXT.fileoff + __TEXT.filesize]` (`__TEXT_CONST_TAIL`), leaving the task descriptor stream intact while compressing templates from 136–236 MiB down to kilobytes.

---

## 5. Build & Reproducibility

### Linux (Asahi / Aurora on Apple M1)

```bash
make -j4
make download-model   # downloads ggml-org/gemma-4-E2B-it-GGUF (Q4_0, 2.84 GB)

# 1. H13 ANE GEMM microbenchmark & numerical check
./build/ane_bench 12 4

# 2. Full 35-layer logit parity verification (ANE vs FP32 CPU reference)
./build/gemma4-ane --backend ane --verify -p "What is the capital of France?"

# 3. End-to-end generation (100% H13 ANE, ANE-Hybrid, or CPU NEON reference)
./build/gemma4-ane --backend ane    -p "What is the capital of France? Answer in one short sentence." -n 24
./build/gemma4-ane --backend hybrid -p "What is the capital of France? Answer in one short sentence." -n 24
./build/gemma4-ane --backend cpu    -p "What is the capital of France? Answer in one short sentence." -n 24

# 4. LiteRT AppleCoreAI C ABI shim verification
./build/test_litert_shim

# 5. Execute any compiled H13G .hwx binary directly on /dev/accel/accel0
./build/ane_hwx_run /path/to/chunk_L0_4.hwx 20
```

### One-Time macOS H13G Template Build (Optional Maintainer Step)

```bash
bash hwx-kit/compile_macos.sh                  # --low-disk, checkpointed, auto-installs deps
bash hwx-kit/compile_macos.sh --no-palettize   # faster FP16 build
bash hwx-kit/compile_macos.sh --status         # inspect kit/state.json checkpoint
```

---

## 6. Empirical Evaluation

All results below were measured directly on the M1 `t8103` Linux `7.3.0` host described in Section 2.

### 6.1 H13 ANE GEMM Microbenchmark (`./build/ane_bench 12 4`)

| Matrix Shape `(M × K)` | Tiles | Submits | Cosine vs FP32 | Max Abs Err | Wall Time | `ane` | `pack` | `ms/tile` | Effective |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `512 × 512` | 1 | 1 | `1.000000` | `0.00041` | `0.09 ms` | `0.04 ms` | `0.03 ms` | `0.09` | `5.7 GFLOP/s` |
| `512 × 1536` | 3 | 1 | `1.000000` | `0.00052` | `0.29 ms` | `0.17 ms` | `0.10 ms` | `0.10` | `5.4 GFLOP/s` |
| `2048 × 1536` | 12 | 1 | `1.000000` | `0.00068` | `0.99 ms` | `0.74 ms` | `0.20 ms` | `0.08` | `6.4 GFLOP/s` |
| `4096 × 1536` | 24 | 2 | `1.000000` | `0.00077` | `1.99 ms` | `1.64 ms` | `0.50 ms` | `0.08` | `6.3 GFLOP/s` |
| `6144 × 1536` | 36 | 3 | `1.000000` | `0.00071` | `2.63 ms` | `2.26 ms` | `0.77 ms` | `0.07` | `7.2 GFLOP/s` |
| `12288 × 1536` | 72 | 6 | `1.000000` | `0.00083` | `6.65 ms` | `6.00 ms` | `1.73 ms` | `0.09` | `5.7 GFLOP/s` |

### 6.2 End-to-End Gemma 4 E2B Inference (`"What is the capital of France? Answer in one short sentence."`, 22 prompt tokens)

| Backend | Logit Cosine vs CPU | Top-1 Token (`verify`) | Output | Prefill | Decode | ANE Submits / Tiles |
|---|---:|---|---|---:|---:|---|
| **CPU NEON Reference** (`4` threads) | `1.000000` | `818` (`"The"`, `27.110`) | `"The capital of France is Paris."` | **38.12 tok/s** (`577 ms`) | **13.71 tok/s** (`511 ms`) | `0 / 0` |
| **ANE-Hybrid** (35L H13 + NEON head) | `0.999878` | `818` (`"The"`, `27.126`) | `"The capital of France is Paris."` | `5.18 tok/s` (`4249 ms`) | `1.67 tok/s` (`4187 ms`) | `10,428 / 106,422` |
| **100% H13 ANE** (tiled, zero macOS) | `0.999878` | `818` (`"The"`, `27.126`) | `"The capital of France is Paris."` | `7.53 tok/s` (`2922 ms`) | `1.50 tok/s` (`4658 ms`) | `11,452 / 118,710` |
| **LiteRT CoreAI Linux Shim** (`test_litert_shim`) | `1.000000` (matmul) | PASS (`prefill_128`, `decode_token`) | — | PASS | PASS | verified |

### 6.3 Why the CPU NEON Reference Outperforms Tiled ANE (and How Fused `.hwx` Flips the Curve)

In tiled mode (`--backend ane`), the host re-dequantizes, transposes, and streams `~2.0 GB` of `512×512` FP16 weight blobs across WC-mapped DRM BOs on **every token**, issuing `~11,452` ioctl submits for a 22-token prompt + 7-token reply (`ane_submit = 6.33 s`, `pack = 2.26 s`). The M1's four Firestorm P-cores avoid both the FP16 expansion (`4×` larger weight footprint vs `Q4_0`) and the per-submit kernel transition overhead, winning easily for `B = 1` matvec.

Fused H13G `.hwx` execution eliminates both bottlenecks: weights remain permanently resident on the ANE in compressed **LUT6** layout, and all 5 layers execute inside a **single `DRM_IOCTL_ANE_SUBMIT` call** (~100–250× fewer kernel transitions). For reference, on this exact M1 hardware, `ane_hwx_run` executes a 14-layer fused H13G transformer (`162 MB`) in **`6.69 ms/call`** (`149.5 calls/s`) and a `152k` vocabulary `lm_head` (`114 MB`) in **`2.67 ms/call`** (`374.6 calls/s`).

---

## 7. Repository Layout

```text
.
├── Makefile                        # Build rules for runtime, benchmarks, and LiteRT shim
├── include/
│   ├── ane_h13.h                   # H13 512×512 FP16 tiled GEMM engine API
│   ├── ane_hwx_replay.h            # H13G Mach-O .hwx loader & status.json surface transport API
│   ├── gemma4_ane.h                # Gemma 4 E2B runtime API
│   ├── gguf.h                      # mmap GGUF v3 parser API
│   ├── tokenizer.h                 # BPE tokenizer API
│   └── litert/
│       └── coreai_runtime_wrapper.h # Google LiteRT AppleCoreAI C ABI header
├── src/
│   ├── ane_h13.c                   # Double-buffered WC-staged H13 GEMM implementation
│   ├── ane_hwx_replay.c            # Resident BAR allocator, ANE_FIFO_NID patcher, surface I/O
│   ├── ane_hwx_run.c               # Standalone H13G .hwx runner & latency benchmark
│   ├── ane_bench.c                 # GEMM correctness & throughput microbenchmark
│   ├── gemma4_ane.c                # 35-layer Gemma 4 E2B forward pass (ANE / Hybrid / CPU)
│   ├── gguf.c / gguf_inspect.c     # GGUF v3 loader + Q4_0/Q8_0/Q6_K/BF16/F16/F32 dequant
│   ├── tokenizer.c                 # SentencePiece & byte-level BPE tokenizer
│   ├── litert_coreai_linux.c       # 13-symbol LiteRT AppleCoreAI Linux C ABI shim
│   ├── test_litert_shim.c          # End-to-end LiteRT ABI regression test
│   └── main.c                      # gemma4-ane CLI
└── hwx-kit/
    ├── compile_macos.sh            # One-liner macOS setup & low-disk H13G compiler launcher
    ├── macos_compile_gemma4_e2b.py # Checkpointed Gemma 4 E2B exporter & __TEXT_CONST_TAIL stripper
    └── ane_compile_hwx.mm          # dlopen ANECCompile (h13) wrapper
```

---

## 8. Limitations & Roadmap

- **H13G weight injection & live 35-layer `.hwx` replay:** The 7 compiled Gemma 4 E2B `.hwx` binaries on `/mnt/kit/` were exported with randomly initialized graph weights for layout compilation and still contain unstripped `__TEXT` LUT6 banks (fixed in `macos_compile_gemma4_e2b.py` for subsequent runs). Rebuilding `google/gemma-4-E2B-it` LUT6 banks from public `safetensors`/`GGUF` weights and running the 7 chunks sequentially via `ane_hwx_replay.c` is the remaining step for live fused Gemma 4 E2B generation.
- **USB transfer bottleneck during this session:** Live `ane_hwx_run` benchmarking of all 7 `.hwx` chunks from `/mnt/kit/` (1.32 GiB) was deferred because the mounted flash drive (`/dev/sdb3`, exFAT over a USB 2.0 link) sustained only `~270–320 KB/s` read throughput.
- **Hardware scope:** Verified on Apple M1 (`t8103` / H13G). Newer generations (M2/M3/M4, H14/H15/H16/H17) require matching `TargetArchitecture` compilation and container normalization.

---

## License

MIT — see [LICENSE](LICENSE). Model weights (`google/gemma-4-E2B-it`) and compiled `.hwx` binaries containing weights are **not** included in this repository (see `.gitignore`).
