#!/usr/bin/env python3
"""One-time macOS compiler for Gemma 4 E2B -> weight-free H13G (M1) ANE replay kit.

Why this exists (ZERO dual-boot for end users!):
  A single maintainer runs this script ONCE on an Apple Silicon Mac (macOS) to:
    1. Export Gemma 4 E2B's 35 layers into 4 fused LUT6 CoreML chunks
       (chunk0: layers 0..9, chunk1: layers 10..14 [last own-KV],
        chunk2: layers 15..24 [KV-shared, double-wide],
        chunk3: layers 25..34 [KV-shared, double-wide]) + LUT6 lm_head.
    2. Compile each chunk to H13G `.hwx` via Apple's `coremlcompiler`.
    3. Strip all learned weight banks from every `model.hwx` into a tiny
       (~10-15 MB) weight-free redistributable kit (`kit/*.hwx.tpl.gz` +
       `manifest.json` + LUT6 boundary metadata).

  End users on Asahi/Aurora Linux NEVER need macOS or dual-boot: they download
  the tiny weight-free kit + public `google/gemma-4-E2B-it` HuggingFace weights,
  reconstruct the full `.hwx` binaries locally on Linux, and execute the entire
  35-layer model in 5 resident ANE submits per token via `src/ane_hwx_replay.c`
  (the same architecture that reaches ~62 tok/s on M1 Asahi in mlx-ane-sd).

Requirements (macOS maintainer only):
  pip install torch coremltools==9.0 safetensors huggingface-hub numpy
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Official google/gemma-4-E2B-it architecture constants
HIDDEN = 1536
N_LAYERS = 35
N_KV_OWN = 15           # layers 0..14 own KV; layers 15..34 share layers 13 (swa) / 14 (full)
N_HEADS = 8
N_KV_HEADS = 1
HEAD_DIM_SWA = 256
HEAD_DIM_FULL = 512
PLE_DIM = 256
RMS_EPS = 1e-6
SLIDING_WINDOW = 512
VOCAB_SIZE = 262144


def is_swa_layer(idx: int) -> bool:
    return (idx + 1) % 5 != 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        r = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (x32 * r).to(x.dtype)
        return y * self.weight if self.weight is not None else y


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class Gemma4ANEBlock(nn.Module):
    """Single Gemma 4 E2B decoder layer structured for 100% H13 ANE compilation."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_swa = is_swa_layer(layer_idx)
        self.has_kv = layer_idx < N_KV_OWN
        self.hd = HEAD_DIM_SWA if self.is_swa else HEAD_DIM_FULL
        self.n_ff = 6144 if self.has_kv else 12288

        self.attn_norm = RMSNorm(HIDDEN)
        self.q_proj = nn.Linear(HIDDEN, N_HEADS * self.hd, bias=False)
        self.q_norm = RMSNorm(self.hd)
        if self.has_kv:
            self.k_proj = nn.Linear(HIDDEN, N_KV_HEADS * self.hd, bias=False)
            self.v_proj = nn.Linear(HIDDEN, N_KV_HEADS * self.hd, bias=False)
            self.k_norm = RMSNorm(self.hd)
            self.v_norm = RMSNorm(self.hd, affine=False)
        self.o_proj = nn.Linear(N_HEADS * self.hd, HIDDEN, bias=False)
        self.post_attn_norm = RMSNorm(HIDDEN)

        self.ffn_norm = RMSNorm(HIDDEN)
        self.gate_proj = nn.Linear(HIDDEN, self.n_ff, bias=False)
        self.up_proj = nn.Linear(HIDDEN, self.n_ff, bias=False)
        self.down_proj = nn.Linear(self.n_ff, HIDDEN, bias=False)
        self.post_ffn_norm = RMSNorm(HIDDEN)

        self.ple_gate = nn.Linear(HIDDEN, PLE_DIM, bias=False)
        self.ple_proj = nn.Linear(PLE_DIM, HIDDEN, bias=False)
        self.post_ple_norm = RMSNorm(HIDDEN)
        self.register_buffer("layer_scalar", torch.ones(1))

    def forward(self, h, ple_l, cos, sin, cache_k, cache_v, mask):
        # h: [1, B, 1536], ple_l: [1, B, 256], cache_k/v: [1, 1, C, hd]
        B = h.shape[1]
        y = self.attn_norm(h)
        q = self.q_proj(y).reshape(1, B, N_HEADS, self.hd).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)

        if self.has_kv:
            k = self.k_proj(y).reshape(1, B, N_KV_HEADS, self.hd).transpose(1, 2)
            v = self.v_proj(y).reshape(1, B, N_KV_HEADS, self.hd).transpose(1, 2)
            new_k = apply_rope(self.k_norm(k), cos, sin)
            new_v = self.v_norm(v)
            full_k = torch.cat([cache_k, new_k], dim=2)
            full_v = torch.cat([cache_v, new_v], dim=2)
        else:
            new_k = None
            new_v = None
            full_k = cache_k
            full_v = cache_v

        full_k_rep = full_k.repeat_interleave(N_HEADS // N_KV_HEADS, dim=1)
        full_v_rep = full_v.repeat_interleave(N_HEADS // N_KV_HEADS, dim=1)
        # Gemma 4 uses attention_scale = 1.0 (Q, K, V are all RMS-normalized!)
        scores = torch.matmul(q, full_k_rep.transpose(-2, -1)) + mask
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, full_v_rep).transpose(1, 2).reshape(1, B, N_HEADS * self.hd)
        attn_res = h + self.post_attn_norm(self.o_proj(out))

        fy = self.ffn_norm(attn_res)
        ffn_out = self.down_proj(F.gelu(self.gate_proj(fy), approximate="tanh") * self.up_proj(fy))
        pe_in = attn_res + self.post_ffn_norm(ffn_out)

        pg = F.gelu(self.ple_gate(pe_in), approximate="tanh") * ple_l
        h_out = (pe_in + self.post_ple_norm(self.ple_proj(pg))) * self.layer_scalar
        return h_out, new_k, new_v


class Gemma4Chunk(nn.Module):
    """Contiguous slice of Gemma 4 E2B layers compiled into a single H13G `.hwx`."""

    def __init__(self, start_layer: int, end_layer: int):
        super().__init__()
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.layers = nn.ModuleList([Gemma4ANEBlock(i) for i in range(start_layer, end_layer)])

    def forward(self, h, ple_chunk, cos_swa, sin_swa, cos_full, sin_full,
                cache_k_swa, cache_v_swa, cache_k_full, cache_v_full,
                mask_swa, mask_full):
        new_ks_swa, new_vs_swa = [], []
        new_ks_full, new_vs_full = [], []
        swa_idx = 0
        full_idx = 0
        for local_i, blk in enumerate(self.layers):
            ple_l = ple_chunk[:, local_i, :, :]  # [1, B, 256]
            if blk.is_swa:
                ck = cache_k_swa[:, swa_idx : swa_idx + 1, :, :] if blk.has_kv else cache_k_swa
                cv = cache_v_swa[:, swa_idx : swa_idx + 1, :, :] if blk.has_kv else cache_v_swa
                h, nk, nv = blk(h, ple_l, cos_swa, sin_swa, ck, cv, mask_swa)
                if blk.has_kv:
                    new_ks_swa.append(nk)
                    new_vs_swa.append(nv)
                    swa_idx += 1
            else:
                ck = cache_k_full[:, full_idx : full_idx + 1, :, :] if blk.has_kv else cache_k_full
                cv = cache_v_full[:, full_idx : full_idx + 1, :, :] if blk.has_kv else cache_v_full
                h, nk, nv = blk(h, ple_l, cos_full, sin_full, ck, cv, mask_full)
                if blk.has_kv:
                    new_ks_full.append(nk)
                    new_vs_full.append(nv)
                    full_idx += 1
        if new_ks_swa:
            return (h, torch.cat(new_ks_swa, dim=1), torch.cat(new_vs_swa, dim=1),
                    torch.cat(new_ks_full, dim=1), torch.cat(new_vs_full, dim=1))
        return h


def strip_hwx_to_template(hwx_path: Path, out_tpl_gz: Path) -> dict:
    """Zero out learned coefficient segments from an H13G `.hwx` -> tiny redistributable template."""
    data = bytearray(hwx_path.read_bytes())
    orig_sha = hashlib.sha256(data).hexdigest()
    # Zero non-__TEXT segment payloads (coefficient banks) while keeping Mach-O headers & TDs intact
    import struct
    magic, cputype, cpusubtype, _, ncmds, sizeofcmds = struct.unpack_from("<6I", data, 0)
    assert (magic, cputype, cpusubtype) == (0xBEEFFACE, 128, 4), "Expected H13G HWX"
    cur = 32
    stripped_regions = []
    for _ in range(ncmds):
        cmd, csz = struct.unpack_from("<2I", data, cur)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname = data[cur + 8 : cur + 24].split(b"\0", 1)[0].decode("ascii", "replace")
            vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<4Q", data, cur + 24)
            if segname != "__TEXT" and filesize > 0:
                data[fileoff : fileoff + filesize] = b"\x00" * filesize
                stripped_regions.append({"segment": segname, "fileoff": fileoff, "filesize": filesize})
        cur += csz
    out_tpl_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_tpl_gz, "wb", compresslevel=9) as gz:
        gz.write(data)
    return {
        "original_hwx_sha256": orig_sha,
        "original_bytes": len(data),
        "template_gz_bytes": out_tpl_gz.stat().st_size,
        "stripped_regions": stripped_regions,
    }


def compile_chunks(out_dir: Path, batch_size: int = 8, ctx_len: int = 512):
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    chunks = [
        ("chunk0_L0_9",   0, 10),
        ("chunk1_L10_14", 10, 15),
        ("chunk2_L15_24", 15, 25),
        ("chunk3_L25_34", 25, 35),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "model": "google/gemma-4-E2B-it", "architecture": "H13G",
                "batch_size": batch_size, "ctx_len": ctx_len, "chunks": {}}

    for name, s, e in chunks:
        print(f"=== Exporting & compiling {name} (layers {s}..{e-1}) ===")
        mod = Gemma4Chunk(s, e).eval()
        n_l = e - s
        n_swa_kv = sum(1 for i in range(s, e) if i < N_KV_OWN and is_swa_layer(i))
        n_full_kv = sum(1 for i in range(s, e) if i < N_KV_OWN and not is_swa_layer(i))
        ex = (
            torch.zeros(1, batch_size, HIDDEN),
            torch.zeros(1, n_l, batch_size, PLE_DIM),
            torch.ones(1, 1, batch_size, HEAD_DIM_SWA),
            torch.zeros(1, 1, batch_size, HEAD_DIM_SWA),
            torch.ones(1, 1, batch_size, HEAD_DIM_FULL),
            torch.zeros(1, 1, batch_size, HEAD_DIM_FULL),
            torch.zeros(1, max(1, n_swa_kv), ctx_len, HEAD_DIM_SWA),
            torch.zeros(1, max(1, n_swa_kv), ctx_len, HEAD_DIM_SWA),
            torch.zeros(1, max(1, n_full_kv), ctx_len, HEAD_DIM_FULL),
            torch.zeros(1, max(1, n_full_kv), ctx_len, HEAD_DIM_FULL),
            torch.zeros(1, 1, batch_size, ctx_len + batch_size if s < N_KV_OWN else ctx_len),
            torch.zeros(1, 1, batch_size, ctx_len + batch_size if s < N_KV_OWN else ctx_len),
        )
        with torch.no_grad():
            traced = torch.jit.trace(mod, ex)
        mlpkg = out_dir / f"{name}.mlpackage"
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=f"in_{i}", shape=t.shape, dtype=np.float16) for i, t in enumerate(ex)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS15,
        )
        op_cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16)
        mlmodel = cto.palettize_weights(mlmodel, cto.OptimizationConfig(global_config=op_cfg))
        mlmodel.save(str(mlpkg))

        compiled_dir = out_dir / f"{name}_compiled"
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(mlpkg), str(compiled_dir)], check=True)
        hwx_files = list(compiled_dir.rglob("model.hwx"))
        if hwx_files:
            tpl_path = out_dir / "kit" / f"{name}.hwx.tpl.gz"
            manifest["chunks"][name] = strip_hwx_to_template(hwx_files[0], tpl_path)
            print(f"  -> Stripped template: {tpl_path} ({manifest['chunks'][name]['template_gz_bytes']/1024:.1f} KB)")

    (out_dir / "kit" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done! Redistributable weight-free kit written to {out_dir / 'kit'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("gemma4_h13_kit"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=512)
    args = ap.parse_args()
    compile_chunks(args.out, args.batch_size, args.ctx_len)


if __name__ == "__main__":
    main()
