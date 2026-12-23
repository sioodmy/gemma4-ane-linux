#!/usr/bin/env python3
"""Disk-safe, checkpointed one-time macOS compiler:
   LiquidAI/LFM3-1.7B + LiquidAI/LFM3-1.7B-DFlash2 -> weight-free H13G (M1) ANE kit.

Why this script exists:
  - One maintainer runs it ONCE on an Apple Silicon Mac (macOS) to compile the
    static H13G `.hwx` program templates using Apple's `coremlcompiler`.
  - All learned weight banks are stripped out into a tiny (~10-20 MB)
    weight-free kit (`kit/*.hwx.tpl.gz` + `kit/manifest.json`), so NO Linux
    end user ever needs macOS or dual-boot.
  - Also avoids redistributing LFM 1.0 weights.

Designed for tight macOS disk space (< 10 GB free) & safe interruption:
  - Reads weights directly from compact Q4_0 GGUFs (1.05 GB + 0.23 GB = 1.28 GB)
    instead of 4.14 GB BF16 safetensors (saves ~2.9 GB immediately).
  - Redirects TMPDIR into `<out>/tmp/` and wipes `<out>/tmp/`, `.mlpackage`,
    and `_compiled/` right after EACH chunk is stripped (peak temp < 600 MB in
    default mode, < 300 MB in `--low-disk` mode!).
  - Full atomic checkpointing in `<out>/kit/state.json`: if interrupted by
    Ctrl+C, sleep, low disk, or crash, re-running the exact same command
    resumes from the next unfinished chunk.
  - Python 3.9+ compatible (works with stock macOS `/usr/bin/python3`!).

Usage (macOS):
  # Install deps once (preferably in a venv):
  pip3 install torch coremltools numpy huggingface-hub gguf

  # Recommended for <= 10 GB free disk (2 layers/chunk, ~300 MB peak temp):
  python3 macos_compile_lfm3_dflash2.py --low-disk --out ./lfm3_h13_kit

  # Default (4 layers/chunk, 6 target chunks + draft + head):
  python3 macos_compile_lfm3_dflash2.py --out ./lfm3_h13_kit

  # Check progress / resume / clean temp:
  python3 macos_compile_lfm3_dflash2.py --out ./lfm3_h13_kit --status
  python3 macos_compile_lfm3_dflash2.py --out ./lfm3_h13_kit --clean-tmp

Usage (Linux/macOS graph & checkpoint dry-run, no coremltools needed):
  python3 macos_compile_lfm3_dflash2.py --dry-run --out /tmp/lfm3_dry
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Exact LiquidAI/LFM3-1.7B & LFM3-1.7B-DFlash2 architecture constants
# ---------------------------------------------------------------------------
TARGET_REPO_GGUF = "LiquidAI/LFM3-1.7B-GGUF"
TARGET_FILE_GGUF = "LFM3-1.7B-QAD-Q4_0.gguf"
DRAFT_REPO_GGUF = "LiquidAI/LFM3-1.7B-DFlash2-GGUF"
DRAFT_FILE_GGUF = "LFM3-1.7B-DFlash2-Q4_0.gguf"

HIDDEN = 2048
N_LAYERS = 24
N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 128
INTERMEDIATE = 7680
CONV_WIDTH = 7
SLIDING_WINDOW = 256
NORM_EPS = 1e-5
ROPE_THETA_FULL = 1000000.0
ROPE_THETA_SWA = 10000.0
ROPE_PARTIAL_FULL = 0.5
VOCAB_SIZE = 128000

LAYER_TYPES = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
]
TARGET_TAP_IDS = [2, 6, 10, 18, 22]

# DFlash2 drafter constants
DRAFT_LAYERS = 5
DRAFT_INTERMEDIATE = 6144
DRAFT_BLOCK_SIZE = 16
DRAFT_CONV_TAPS = 2
DRAFT_CONV_GROUP = 16
DRAFT_ROPE_THETA = 1000000.0
SELECTOR_RANK = 256
SELECTOR_TOP_K = 16


# ---------------------------------------------------------------------------
# Disk management & atomic checkpoint helpers
# ---------------------------------------------------------------------------
def free_mb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(str(path)).free / (1024.0 * 1024.0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(str(tmp), str(path))


def load_state(state_path: Path) -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text())
        except Exception as exc:
            print(f"[warn] Could not read {state_path} ({exc}); starting fresh state.")
    return {"schema": 1, "chunks": {}, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save_state(state_path: Path, state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(state_path, state)


def setup_managed_tmp(out_dir: Path) -> Path:
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)
    return tmp_dir


def wipe_dir_contents(path: Path) -> None:
    if not path.exists():
        return
    for entry in path.iterdir():
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(str(entry), ignore_errors=True)
            else:
                entry.unlink()
        except OSError:
            pass


def require_disk(path: Path, needed_mb: float, label: str) -> None:
    avail = free_mb(path)
    print(f"[disk] {label}: {avail:.0f} MB free (estimated peak needed: {needed_mb:.0f} MB)")
    if avail < needed_mb:
        raise RuntimeError(
            f"Not enough free disk space for '{label}': have {avail:.0f} MB, need ~{needed_mb:.0f} MB.\n"
            f"Tips:\n"
            f"  1. Re-run with --low-disk (2 layers/chunk, ~350 MB peak)\n"
            f"  2. Pass --no-palettize to skip coremltools' temporary weight copy\n"
            f"  3. Clear macOS swap/caches or pass --out /Volumes/<ext_disk>/lfm3_h13_kit\n"
            f"All finished chunks are checkpointed in state.json — re-running will resume automatically!"
        )


def download_gguf(repo_id: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / filename
    if local.exists() and local.stat().st_size > 1000000:
        print(f"[model] Using cached {local} ({local.stat().st_size / 1e6:.1f} MB)")
        return local
    from huggingface_hub import hf_hub_download
    require_disk(cache_dir, 1400.0 if "DFlash2" not in filename else 400.0, f"download {filename}")
    print(f"[model] Downloading {repo_id}/{filename} ...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(cache_dir),
    )
    return Path(downloaded)


# ---------------------------------------------------------------------------
# PyTorch modules (loaded lazily so --status / --clean-tmp work instantly)
# ---------------------------------------------------------------------------
def build_torch_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Lfm3RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = NORM_EPS):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x32 = x.float()
            r = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
            return (x32 * r).to(x.dtype) * self.weight

    def rotate_half_neox(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return x * cos + rotate_half_neox(x) * sin

    def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # DFlash2 uses rope_is_neox_style=False (adjacent pairs (2i, 2i+1))
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        r_even = x_even * cos - x_odd * sin
        r_odd = x_even * sin + x_odd * cos
        return torch.stack([r_even, r_odd], dim=-1).flatten(-2)

    class Lfm3MLP(nn.Module):
        def __init__(self, hidden: int = HIDDEN, intermediate: int = INTERMEDIATE):
            super().__init__()
            self.w1 = nn.Linear(hidden, intermediate, bias=False)
            self.w3 = nn.Linear(hidden, intermediate, bias=False)
            self.w2 = nn.Linear(intermediate, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class Lfm3ShortConv(nn.Module):
        """Width-7 gated short convolution: y = out_proj(C * depthwise_conv7(B * x))."""

        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
            self.conv = nn.Conv1d(
                HIDDEN, HIDDEN, kernel_size=CONV_WIDTH, groups=HIDDEN, bias=False, padding=0
            )
            self.out_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(
            self, x: torch.Tensor, conv_state: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # x: [1, B, H], conv_state: [1, H, 6]
            B_len = x.shape[1]
            bcx = self.in_proj(x).transpose(1, 2)  # [1, 3H, B]
            b_g, c_g, xv = bcx.chunk(3, dim=1)
            gated = b_g * xv                       # [1, H, B]
            window = torch.cat([conv_state, gated], dim=2)  # [1, H, 6 + B]
            new_state = window[:, :, -6:]          # [1, H, 6] (caller picks branch on tree reject)
            conv_out = self.conv(window)           # [1, H, B] (exact valid conv over 6+B -> B)
            y = (c_g * conv_out).transpose(1, 2)   # [1, B, H]
            return self.out_proj(y), new_state

    class Lfm3Attention(nn.Module):
        """GQA with QK RMSNorm, per-head sigmoid output gate, external KV cache."""

        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(HIDDEN, N_HEADS * HEAD_DIM, bias=False)
            self.k_proj = nn.Linear(HIDDEN, N_KV_HEADS * HEAD_DIM, bias=False)
            self.v_proj = nn.Linear(HIDDEN, N_KV_HEADS * HEAD_DIM, bias=False)
            self.o_proj = nn.Linear(N_HEADS * HEAD_DIM, HIDDEN, bias=False)
            self.gate_proj = nn.Linear(HIDDEN, N_HEADS, bias=False)
            self.q_norm = Lfm3RMSNorm(HEAD_DIM)
            self.k_norm = Lfm3RMSNorm(HEAD_DIM)
            self.scale = HEAD_DIM ** -0.5

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
            mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # x: [1, B, H], cache_k/v: [1, Hkv, C, D], mask: [1, 1, B, C + B]
            B_len = x.shape[1]
            q = self.q_norm(self.q_proj(x).reshape(1, B_len, N_HEADS, HEAD_DIM)).transpose(1, 2)
            k = self.k_norm(self.k_proj(x).reshape(1, B_len, N_KV_HEADS, HEAD_DIM)).transpose(1, 2)
            v = self.v_proj(x).reshape(1, B_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)

            q = apply_rope_neox(q, cos, sin)
            new_k = apply_rope_neox(k, cos, sin)
            new_v = v

            full_k = torch.cat([cache_k, new_k], dim=2)
            full_v = torch.cat([cache_v, new_v], dim=2)
            rep = N_HEADS // N_KV_HEADS
            fk = full_k.repeat_interleave(rep, dim=1)
            fv = full_v.repeat_interleave(rep, dim=1)

            scores = torch.matmul(q, fk.transpose(-2, -1)) * self.scale + mask
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, fv).transpose(1, 2)  # [1, B, Hq, D]
            gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)  # [1, B, Hq, 1]
            out = (out * gate).reshape(1, B_len, N_HEADS * HEAD_DIM)
            return self.o_proj(out), new_k, new_v

    class Lfm3DecoderLayer(nn.Module):
        def __init__(self, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.layer_type = LAYER_TYPES[layer_idx]
            self.is_attn = self.layer_type != "conv"
            self.operator_norm = Lfm3RMSNorm(HIDDEN)
            self.post_operator_norm = Lfm3RMSNorm(HIDDEN)
            if self.is_attn:
                self.self_attn = Lfm3Attention()
            else:
                self.conv = Lfm3ShortConv()
            self.ffn_norm = Lfm3RMSNorm(HIDDEN)
            self.feed_forward = Lfm3MLP(HIDDEN, INTERMEDIATE)
            self.post_ffn_norm = Lfm3RMSNorm(HIDDEN)

    class Lfm3TargetChunk(nn.Module):
        """Contiguous slice of LFM3-1.7B layers compiled into one small H13G `.hwx`."""

        def __init__(self, start: int, end: int):
            super().__init__()
            self.start = start
            self.end = end
            self.layers = nn.ModuleList([Lfm3DecoderLayer(i) for i in range(start, end)])
            self.n_conv = sum(1 for i in range(start, end) if LAYER_TYPES[i] == "conv")
            self.n_attn = (end - start) - self.n_conv
            self.tap_local = [i - start for i in TARGET_TAP_IDS if start <= i < end]

        def forward(
            self,
            h: torch.Tensor,
            conv_states: torch.Tensor,
            cos_full: torch.Tensor,
            sin_full: torch.Tensor,
            cos_swa: torch.Tensor,
            sin_swa: torch.Tensor,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
            mask_full: torch.Tensor,
            mask_swa: torch.Tensor,
        ):
            new_conv_list = []
            new_k_list = []
            new_v_list = []
            tap_list = []
            ci = 0
            ai = 0
            for local_i, layer in enumerate(self.layers):
                res = h
                op_in = layer.operator_norm(h)
                if layer.is_attn:
                    if layer.layer_type == "full_attention":
                        co, si, mk = cos_full, sin_full, mask_full
                    else:
                        co, si, mk = cos_swa, sin_swa, mask_swa
                    op_out, nk, nv = layer.self_attn(
                        op_in, co, si,
                        cache_k[:, ai : ai + 1, :, :],
                        cache_v[:, ai : ai + 1, :, :],
                        mk,
                    )
                    new_k_list.append(nk)
                    new_v_list.append(nv)
                    ai += 1
                else:
                    op_out, nc = layer.conv(op_in, conv_states[ci : ci + 1, :, :])
                    new_conv_list.append(nc)
                    ci += 1
                h = res + layer.post_operator_norm(op_out)
                h = h + layer.post_ffn_norm(layer.feed_forward(layer.ffn_norm(h)))
                if local_i in self.tap_local:
                    tap_list.append(h)

            out = [h]
            if new_conv_list:
                out.append(torch.cat(new_conv_list, dim=0))
            if new_k_list:
                out.append(torch.cat(new_k_list, dim=1))
                out.append(torch.cat(new_v_list, dim=1))
            if tap_list:
                out.append(torch.cat(tap_list, dim=0))
            return tuple(out)

    class DFlashGroupedConv(nn.Module):
        """Exact DFlash2 two-tap grouped dynamic causal conv (from vLLM qwen3_dflash2.py)."""

        def __init__(self):
            super().__init__()
            self.num_groups = HIDDEN // DRAFT_CONV_GROUP
            self.base_kernel = nn.Parameter(
                torch.zeros(2, DRAFT_CONV_TAPS, HIDDEN), requires_grad=False
            )
            self.kernel_projection = nn.Linear(
                HIDDEN, 2 * DRAFT_CONV_TAPS * self.num_groups, bias=False
            )

        def _conv(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
            # x: [1, B, H], delta: [B, taps, NG]
            B_len = x.shape[1]
            blocks = x.reshape(B_len, self.num_groups, DRAFT_CONV_GROUP)
            coeffs = self.base_kernel[side].view(1, DRAFT_CONV_TAPS, self.num_groups, DRAFT_CONV_GROUP)
            coeffs = coeffs + delta.unsqueeze(-1)
            out = coeffs[:, 0] * blocks
            # Tap 1 (shift right by 1 within the block; position 0 gets 0)
            shifted = torch.cat([torch.zeros(1, self.num_groups, DRAFT_CONV_GROUP, dtype=x.dtype), blocks[:-1]], dim=0)
            out = out + coeffs[:, 1] * shifted
            return out.reshape(1, B_len, HIDDEN)

        def prepare(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            B_len = x.shape[1]
            c = self.kernel_projection(x).reshape(B_len, 2, DRAFT_CONV_TAPS, self.num_groups)
            return self._conv(x, c[:, 0], 0), c[:, 1]

        def finish(self, x: torch.Tensor, finish_c: torch.Tensor) -> torch.Tensor:
            return self._conv(x, finish_c, 1)

    class DFlash2DraftLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = Lfm3RMSNorm(HIDDEN)
            self.post_attention_layernorm = Lfm3RMSNorm(HIDDEN)
            self.attention_conv = DFlashGroupedConv()
            self.mlp_conv = DFlashGroupedConv()
            self.q_proj = nn.Linear(HIDDEN, N_HEADS * HEAD_DIM, bias=False)
            self.k_proj = nn.Linear(HIDDEN, N_KV_HEADS * HEAD_DIM, bias=False)
            self.v_proj = nn.Linear(HIDDEN, N_KV_HEADS * HEAD_DIM, bias=False)
            self.out_proj = nn.Linear(N_HEADS * HEAD_DIM, HIDDEN, bias=False)
            self.q_layernorm = Lfm3RMSNorm(HEAD_DIM)
            self.k_layernorm = Lfm3RMSNorm(HEAD_DIM)
            self.mlp = Lfm3MLP(HIDDEN, DRAFT_INTERMEDIATE)
            self.scale = HEAD_DIM ** -0.5

        def forward(
            self,
            h: torch.Tensor,
            ctx_feat: torch.Tensor,
            cos_q: torch.Tensor,
            sin_q: torch.Tensor,
            cos_k: torch.Tensor,
            sin_k: torch.Tensor,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
            mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # h: [1, B, H], ctx_feat: [1, B, H] (already fc+hidden_norm'd context), cache_k/v: [1, Hkv, C, D]
            B_len = h.shape[1]
            res = h
            x = self.input_layernorm(h)
            x, ac = self.attention_conv.prepare(x)

            q = self.q_layernorm(self.q_proj(x).reshape(1, B_len, N_HEADS, HEAD_DIM)).transpose(1, 2)
            # DFlash attends to [cached context K/V, current block K/V] (non-causal within block)
            k_blk = self.k_layernorm(self.k_proj(ctx_feat).reshape(1, B_len, N_KV_HEADS, HEAD_DIM)).transpose(1, 2)
            v_blk = self.v_proj(ctx_feat).reshape(1, B_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
            q = apply_rope_interleaved(q, cos_q, sin_q)
            k_blk = apply_rope_interleaved(k_blk, cos_k, sin_k)

            fk = torch.cat([cache_k, k_blk], dim=2).repeat_interleave(N_HEADS // N_KV_HEADS, dim=1)
            fv = torch.cat([cache_v, v_blk], dim=2).repeat_interleave(N_HEADS // N_KV_HEADS, dim=1)
            attn = F.softmax(torch.matmul(q, fk.transpose(-2, -1)) * self.scale + mask, dim=-1)
            aout = torch.matmul(attn, fv).transpose(1, 2).reshape(1, B_len, N_HEADS * HEAD_DIM)
            aout = self.out_proj(aout)
            aout = self.attention_conv.finish(aout, ac)
            h = res + aout

            res2 = h
            mx = self.post_attention_layernorm(h)
            mx, mc = self.mlp_conv.prepare(mx)
            mout = self.mlp(mx)
            mout = self.mlp_conv.finish(mout, mc)
            return res2 + mout, k_blk, v_blk

    class DFlash2DraftModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(HIDDEN * len(TARGET_TAP_IDS), HIDDEN, bias=False)
            self.hidden_norm = Lfm3RMSNorm(HIDDEN)
            self.layers = nn.ModuleList([DFlash2DraftLayer() for _ in range(DRAFT_LAYERS)])
            self.norm = Lfm3RMSNorm(HIDDEN)

        def forward(
            self,
            h_in: torch.Tensor,
            taps_cat: torch.Tensor,
            cos_q: torch.Tensor,
            sin_q: torch.Tensor,
            cos_k: torch.Tensor,
            sin_k: torch.Tensor,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
            mask: torch.Tensor,
        ):
            ctx_feat = self.hidden_norm(self.fc(taps_cat))
            h = h_in
            new_ks = []
            new_vs = []
            for i, layer in enumerate(self.layers):
                h, nk, nv = layer(
                    h, ctx_feat, cos_q, sin_q, cos_k, sin_k,
                    cache_k[i : i + 1], cache_v[i : i + 1], mask,
                )
                new_ks.append(nk)
                new_vs.append(nv)
            return self.norm(h), torch.cat(new_ks, dim=0), torch.cat(new_vs, dim=0)

    class Lfm3LMHead(nn.Module):
        def __init__(self, vocab: int = VOCAB_SIZE):
            super().__init__()
            self.lm_head = nn.Linear(HIDDEN, vocab, bias=False)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return self.lm_head(h)

    return Lfm3TargetChunk, DFlash2DraftModel, Lfm3LMHead


# ---------------------------------------------------------------------------
# Weight loading from compact GGUF (1.28 GB total!) -> PyTorch modules
# ---------------------------------------------------------------------------
def load_gguf_tensors_dict(gguf_path: Path) -> Dict[str, np.ndarray]:
    from gguf import GGUFReader
    reader = GGUFReader(str(gguf_path))
    out = {}
    for t in reader.tensors:
        out[t.name] = t
    return out


def dequant_gguf_tensor(t):
    """Dequantize a GGUF tensor (F32, F16, BF16, Q4_0, Q8_0, Q6_K) to float32 numpy array."""
    import gguf
    import numpy as np
    shape = tuple(int(x) for x in reversed(t.shape))
    arr = gguf.dequantize(t.data, t.tensor_type)
    return arr.astype(np.float32).reshape(shape)


def populate_target_chunk_from_gguf(chunk, tensors: dict) -> None:
    import torch
    with torch.no_grad():
        for layer in chunk.layers:
            p = f"blk.{layer.layer_idx}."
            layer.operator_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_norm.weight"])))
            layer.post_operator_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "post_attention_norm.weight"])))
            layer.ffn_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "ffn_norm.weight"])))
            layer.post_ffn_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "post_ffw_norm.weight"])))
            layer.feed_forward.w1.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "ffn_gate.weight"])))
            layer.feed_forward.w3.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "ffn_up.weight"])))
            layer.feed_forward.w2.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "ffn_down.weight"])))
            if layer.is_attn:
                layer.self_attn.q_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_q.weight"])))
                layer.self_attn.k_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_k.weight"])))
                layer.self_attn.v_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_v.weight"])))
                layer.self_attn.o_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_output.weight"])))
                layer.self_attn.gate_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_gate.weight"])))
                layer.self_attn.q_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_q_norm.weight"])))
                layer.self_attn.k_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "attn_k_norm.weight"])))
            else:
                layer.conv.in_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "shortconv.in_proj.weight"])))
                layer.conv.out_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[p + "shortconv.out_proj.weight"])))
                cw = dequant_gguf_tensor(tensors[p + "shortconv.conv.weight"]).reshape(HIDDEN, 1, CONV_WIDTH)
                layer.conv.conv.weight.copy_(torch.from_numpy(cw))


def populate_draft_from_gguf(draft, tensors: dict) -> None:
    import torch

    def un_interleave_rows(x):
        D = HEAD_DIM
        return x.reshape(-1, 2, D // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)

    with torch.no_grad():
        draft.fc.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors["fc.weight"])))
        draft.hidden_norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors["enc.output_norm.weight"])))
        draft.norm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors["output_norm.weight"])))
        for i, layer in enumerate(draft.layers):
            g = f"blk.{i}."
            layer.input_layernorm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "attn_norm.weight"])))
            layer.post_attention_layernorm.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "ffn_norm.weight"])))
            layer.q_proj.weight.copy_(torch.from_numpy(un_interleave_rows(dequant_gguf_tensor(tensors[g + "attn_q.weight"]))))
            layer.k_proj.weight.copy_(torch.from_numpy(un_interleave_rows(dequant_gguf_tensor(tensors[g + "attn_k.weight"]))))
            layer.v_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "attn_v.weight"])))
            layer.out_proj.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "attn_output.weight"])))
            layer.q_layernorm.weight.copy_(torch.from_numpy(un_interleave_rows(dequant_gguf_tensor(tensors[g + "attn_q_norm.weight"]))))
            layer.k_layernorm.weight.copy_(torch.from_numpy(un_interleave_rows(dequant_gguf_tensor(tensors[g + "attn_k_norm.weight"]))))
            layer.mlp.w1.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "ffn_gate.weight"])))
            layer.mlp.w3.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "ffn_up.weight"])))
            layer.mlp.w2.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "ffn_down.weight"])))
            layer.attention_conv.kernel_projection.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "attn_conv_proj.weight"])))
            layer.attention_conv.base_kernel.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "attn_conv_base"]).reshape(2, DRAFT_CONV_TAPS, HIDDEN)))
            layer.mlp_conv.kernel_projection.weight.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "ffn_conv_proj.weight"])))
            layer.mlp_conv.base_kernel.copy_(torch.from_numpy(dequant_gguf_tensor(tensors[g + "ffn_conv_base"]).reshape(2, DRAFT_CONV_TAPS, HIDDEN)))


# ---------------------------------------------------------------------------
# H13G `.hwx` stripper (zeroes weight segments, keeps Mach-O headers & TDs)
# ---------------------------------------------------------------------------
def strip_hwx_to_template(hwx_path: Path, out_tpl_gz: Path) -> dict:
    data = bytearray(hwx_path.read_bytes())
    orig_sha = sha256_bytes(bytes(data))
    magic, cputype, cpusubtype, _, ncmds, _ = struct.unpack_from("<6I", data, 0)
    if (magic, cputype, cpusubtype) != (0xBEEFFACE, 128, 4):
        raise ValueError(f"Expected H13G HWX (0xBEEFFACE, 128, 4), got ({hex(magic)}, {cputype}, {cpusubtype})")

    cur = 32
    stripped = []
    for _ in range(ncmds):
        cmd, csz = struct.unpack_from("<2I", data, cur)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname = data[cur + 8 : cur + 24].split(b"\0", 1)[0].decode("ascii", "replace")
            vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<4Q", data, cur + 24)
            if segname != "__TEXT" and filesize > 0:
                data[fileoff : fileoff + filesize] = b"\x00" * filesize
                stripped.append({
                    "segment": segname,
                    "vmaddr": int(vmaddr),
                    "vmsize": int(vmsize),
                    "fileoff": int(fileoff),
                    "filesize": int(filesize),
                })
        cur += csz

    out_tpl_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = out_tpl_gz.with_suffix(out_tpl_gz.suffix + ".tmp")
    with gzip.open(str(tmp_gz), "wb", compresslevel=9) as gz:
        gz.write(data)
    os.replace(str(tmp_gz), str(out_tpl_gz))

    return {
        "original_hwx_sha256": orig_sha,
        "original_bytes": len(data),
        "template_gz_file": out_tpl_gz.name,
        "template_gz_bytes": out_tpl_gz.stat().st_size,
        "stripped_regions": stripped,
    }


def ensure_ane_compile_bin(out_dir: Path) -> Path:
    """Compile the tiny dlopen-based ANECCompile wrapper once on macOS."""
    bin_path = out_dir / "bin" / "ane_compile_hwx"
    if bin_path.exists() and os.access(str(bin_path), os.X_OK):
        return bin_path
    src = Path(__file__).resolve().with_name("ane_compile_hwx.mm")
    if not src.exists():
        raise RuntimeError(f"Missing {src} (needed to compile .mlmodelc -> H13G model.hwx)")
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[tool] Building {bin_path} ...")
    subprocess.run(
        ["clang++", "-O2", "-std=c++17", "-fobjc-arc", str(src),
         "-framework", "Foundation", "-o", str(bin_path)],
        check=True,
    )
    return bin_path


def link_or_clone_weights(src: Path, dst: Path) -> None:
    """Expose weights.bin beside model.mil without duplicating disk usage."""
    if dst.exists():
        return
    try:
        os.link(str(src), str(dst))
        return
    except OSError:
        pass
    try:
        subprocess.run(["cp", "-c", str(src), str(dst)], check=True)
        return
    except (OSError, subprocess.CalledProcessError):
        pass
    shutil.copy2(str(src), str(dst))


def run_anec_with_fallbacks(
    anec_bin: Path,
    mil_candidates: List[Path],
    work_dir: Path,
    hwx_out_dir: Path,
) -> List[Path]:
    """Try ANECCompile on coremlc / mlpackage MIL variants and print MIL diagnostics on failure."""
    import re

    def prepare_dir(mil_src: Path, tag: str, mil_text: Optional[str] = None) -> Path:
        cdir = work_dir / f"anec_{tag}"
        if cdir.exists():
            shutil.rmtree(str(cdir), ignore_errors=True)
        cdir.mkdir(parents=True, exist_ok=True)
        if mil_text is None:
            shutil.copyfile(str(mil_src), str(cdir / "model.mil"))
        else:
            (cdir / "model.mil").write_text(mil_text)
        # Expose weights at BOTH weights.bin and weights/weight.bin (zero-copy link/clone)
        src_root = mil_src.parent
        w_src = None
        for cand in (
            src_root / "weights" / "weight.bin",
            src_root / "weights.bin",
            src_root / "weight.bin",
        ):
            if cand.exists():
                w_src = cand
                break
        if w_src is None:
            found = list(work_dir.rglob("weight.bin")) + list(work_dir.rglob("weights.bin"))
            if found:
                w_src = found[0]
        if w_src is not None:
            link_or_clone_weights(w_src, cdir / "weights.bin")
            (cdir / "weights").mkdir(parents=True, exist_ok=True)
            link_or_clone_weights(w_src, cdir / "weights" / "weight.bin")
        else:
            (cdir / "weights.bin").write_bytes(b"")
        return cdir

    def print_mil_diag(label: str, mil_path: Path) -> None:
        try:
            lines = mil_path.read_text(errors="replace").splitlines()
        except OSError as exc:
            print(f"  [diag] Cannot read {mil_path}: {exc}")
            return
        print(f"  [diag:{label}] {mil_path.name}: {len(lines)} lines")
        for ln in lines[:6]:
            print(f"    | {ln[:160]}")
        for ln in lines[-3:]:
            print(f"    | ... {ln[:160]}")
        blob_lines = [ln for ln in lines if "BLOBFILE" in ln]
        if blob_lines:
            print(f"    | BLOBFILE sample: {blob_lines[0][:160]}")
        ops = sorted(set(re.findall(r"=\s*([a-z][a-z0-9_]*)\s*\(", "\n".join(lines))))
        print(f"    | ops ({len(ops)}): {', '.join(ops[:30])}")

    tried = []
    for idx, mil_src in enumerate(mil_candidates):
        if not mil_src.exists():
            continue
        raw = mil_src.read_text(errors="replace")
        variants = [
            (f"c{idx}_raw", raw),
            (f"c{idx}_flatw", raw.replace("@model_path/weights/weight.bin", "weights.bin")),
            (
                f"c{idx}_nobuildinfo",
                re.sub(r"^\[buildInfo\s*=.*\]\s*\n", "", raw.replace("@model_path/weights/weight.bin", "weights.bin"), flags=re.M),
            ),
            (
                f"c{idx}_ios17",
                re.sub(r"^program\([^)]*\)", "program(1.2)", re.sub(r"func main<[^>]*>", "func main<ios17>", raw.replace("@model_path/weights/weight.bin", "weights.bin"))),
            ),
        ]
        seen_texts = set()
        for tag, txt in variants:
            if txt in seen_texts:
                continue
            seen_texts.add(txt)
            cdir = prepare_dir(mil_src, tag, txt)
            if hwx_out_dir.exists():
                shutil.rmtree(str(hwx_out_dir), ignore_errors=True)
            hwx_out_dir.mkdir(parents=True, exist_ok=True)
            print(f"  -> ANECCompile [{tag}] (h13)...")
            proc = subprocess.run([str(anec_bin), str(cdir), str(hwx_out_dir), "h13"])
            tried.append((tag, mil_src, proc.returncode))
            if proc.returncode == 0:
                hwx_files = list(hwx_out_dir.rglob("model.hwx"))
                if hwx_files:
                    return hwx_files
            shutil.rmtree(str(cdir), ignore_errors=True)

    print("\n[diag] All ANECCompile variants failed:")
    for tag, src, rc in tried:
        print(f"  - {tag} (src={src.name}, rc={rc})")
    for mil_src in mil_candidates:
        if mil_src.exists():
            print_mil_diag(mil_src.parent.name, mil_src)
    # Also print macOS ANECompiler version
    for plist in (
        "/System/Library/PrivateFrameworks/ANECompiler.framework/Resources/version.plist",
        "/System/Library/PrivateFrameworks/ANECompiler.framework/Resources/Info.plist",
    ):
        if Path(plist).exists():
            out = subprocess.run(["plutil", "-p", plist], capture_output=True, text=True)
            for ln in out.stdout.splitlines():
                if any(k in ln for k in ("Version", "BuildVersion", "ProjectName")):
                    print(f"  [ANECompiler] {ln.strip()}")
    return []


def make_chunk_plan(layers_per_chunk: int, include_head: bool) -> List[dict]:
    plan = []
    for s in range(0, N_LAYERS, layers_per_chunk):
        e = min(N_LAYERS, s + layers_per_chunk)
        plan.append({"name": f"target_L{s}_{e - 1}", "kind": "target", "start": s, "end": e})
    plan.append({"name": "draft_dflash2", "kind": "draft"})
    if include_head:
        plan.append({"name": "lm_head", "kind": "head"})
    return plan


def compile_one_chunk(
    spec: dict,
    out_dir: Path,
    tmp_dir: Path,
    batch_size: int,
    ctx_len: int,
    head_vocab: int,
    lut_bits: int,
    target_tensors: Optional[dict],
    draft_tensors: Optional[dict],
    dry_run: bool,
) -> dict:
    import torch

    Lfm3TargetChunk, DFlash2DraftModel, Lfm3LMHead = build_torch_modules()
    name = spec["name"]
    kind = spec["kind"]
    work_dir = out_dir / "work" / name
    if work_dir.exists():
        shutil.rmtree(str(work_dir), ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    wipe_dir_contents(tmp_dir)

    print(f"\n=== [{name}] Building PyTorch graph (kind={kind}, B={batch_size}, C={ctx_len}) ===")
    if kind == "target":
        s, e = spec["start"], spec["end"]
        mod = Lfm3TargetChunk(s, e).eval()
        if target_tensors is not None:
            populate_target_chunk_from_gguf(mod, target_tensors)
        n_c = max(1, mod.n_conv)
        n_a = max(1, mod.n_attn)
        ex = (
            torch.zeros(1, batch_size, HIDDEN),
            torch.zeros(n_c, HIDDEN, 6),
            torch.ones(1, 1, batch_size, HEAD_DIM),
            torch.zeros(1, 1, batch_size, HEAD_DIM),
            torch.ones(1, 1, batch_size, HEAD_DIM),
            torch.zeros(1, 1, batch_size, HEAD_DIM),
            torch.zeros(1, n_a, ctx_len, HEAD_DIM),
            torch.zeros(1, n_a, ctx_len, HEAD_DIM),
            torch.zeros(1, 1, batch_size, ctx_len + batch_size),
            torch.zeros(1, 1, batch_size, ctx_len + batch_size),
        )
        input_names = [
            "h", "conv_states", "cos_full", "sin_full", "cos_swa", "sin_swa",
            "cache_k", "cache_v", "mask_full", "mask_swa",
        ]
        est_mb = (e - s) * 320.0
    elif kind == "draft":
        mod = DFlash2DraftModel().eval()
        if draft_tensors is not None:
            populate_draft_from_gguf(mod, draft_tensors)
        ex = (
            torch.zeros(1, DRAFT_BLOCK_SIZE, HIDDEN),
            torch.zeros(1, DRAFT_BLOCK_SIZE, HIDDEN * len(TARGET_TAP_IDS)),
            torch.ones(1, 1, DRAFT_BLOCK_SIZE, HEAD_DIM // 2),
            torch.zeros(1, 1, DRAFT_BLOCK_SIZE, HEAD_DIM // 2),
            torch.ones(1, 1, DRAFT_BLOCK_SIZE, HEAD_DIM // 2),
            torch.zeros(1, 1, DRAFT_BLOCK_SIZE, HEAD_DIM // 2),
            torch.zeros(DRAFT_LAYERS, N_KV_HEADS, ctx_len, HEAD_DIM),
            torch.zeros(DRAFT_LAYERS, N_KV_HEADS, ctx_len, HEAD_DIM),
            torch.zeros(1, 1, DRAFT_BLOCK_SIZE, ctx_len + DRAFT_BLOCK_SIZE),
        )
        input_names = [
            "h_in", "taps_cat", "cos_q", "sin_q", "cos_k", "sin_k", "cache_k", "cache_v", "mask"
        ]
        est_mb = 1200.0
    else:
        mod = Lfm3LMHead(head_vocab).eval()
        if target_tensors is not None:
            emb = dequant_gguf_tensor(target_tensors["token_embd.weight"])[:head_vocab]
            with torch.no_grad():
                mod.lm_head.weight.copy_(torch.from_numpy(emb))
        ex = (torch.zeros(1, batch_size, HIDDEN),)
        input_names = ["h"]
        est_mb = max(400.0, head_vocab * HIDDEN * 2 / (1024 * 1024) * 3.0)

    if dry_run:
        with torch.no_grad():
            out = mod(*ex)
        shapes = [list(t.shape) for t in (out if isinstance(out, tuple) else (out,))]
        print(f"  [dry-run] Forward OK! Output shapes: {shapes}")
        shutil.rmtree(str(work_dir), ignore_errors=True)
        return {
            "name": name,
            "kind": kind,
            "dry_run": True,
            "output_shapes": shapes,
            "template_gz_file": None,
            "template_gz_bytes": 0,
            "original_hwx_sha256": "dry-run",
            "stripped_regions": [],
        }

    # Real macOS CoreML compilation with disk guard & immediate cleanup
    if lut_bits > 0:
        est_mb *= 1.35
    require_disk(out_dir, est_mb, f"compile {name}")

    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import numpy as np

    # Build explicit FP16 output TensorType list to avoid fp32 outputs / var_XXX renaming
    if kind == "target":
        out_names = ["hidden_out"]
        if mod.n_conv > 0:
            out_names.append("new_conv_states")
        if mod.n_attn > 0:
            out_names.extend(["new_k", "new_v"])
        if mod.tap_local:
            out_names.append("captures")
    elif kind == "draft":
        out_names = ["hidden_out", "new_k", "new_v"]
    else:
        out_names = ["logits"]

    min_target = getattr(ct.target, "macOS15", getattr(ct.target, "macOS14", ct.target.macOS13))
    try:
        with torch.no_grad():
            traced = torch.jit.trace(mod, ex)
        del mod
        gc.collect()

        print(f"  -> ct.convert (FP16, CPU_AND_NE, mlprogram)...")
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=nm, shape=t.shape, dtype=np.float16) for nm, t in zip(input_names, ex)],
            outputs=[ct.TensorType(name=nm, dtype=np.float16) for nm in out_names],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=min_target,
            convert_to="mlprogram",
        )
        del traced
        gc.collect()

        if lut_bits > 0:
            print(f"  -> LUT{lut_bits} palettization (per_grouped_channel, gs=16)...")
            op_cfg = cto.OpPalettizerConfig(
                mode="kmeans", nbits=lut_bits, granularity="per_grouped_channel", group_size=16
            )
            mlmodel = cto.palettize_weights(mlmodel, cto.OptimizationConfig(global_config=op_cfg))
            gc.collect()

        mlpkg = work_dir / f"{name}.mlpackage"
        mlmodel.save(str(mlpkg))
        del mlmodel
        gc.collect()
        wipe_dir_contents(tmp_dir)  # Free coremltools' temp weight copies BEFORE coremlcompiler!

        compiled_dir = work_dir / f"{name}_compiled"
        print(f"  -> xcrun coremlcompiler compile...")
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(mlpkg), str(compiled_dir)], check=True)

        # coremlcompiler emits a portable .mlmodelc (model.mil + weights/weight.bin), NOT model.hwx!
        # Invoke Apple's ANECompiler.framework ANECCompile(..., TargetArchitecture="h13") to produce
        # the real H13G model.hwx + status.json (trying mlpackage MIL & normalized fallbacks if needed).
        hwx_files = list(compiled_dir.rglob("model.hwx"))
        hwx_out_dir = work_dir / f"{name}_hwx"
        if not hwx_files:
            mil_candidates = (
                list(mlpkg.rglob("model.mil")) + list(compiled_dir.rglob("model.mil"))
            )
            if not mil_candidates:
                raise RuntimeError(f"No model.mil found in {mlpkg} or {compiled_dir}")
            anec_bin = ensure_ane_compile_bin(out_dir)
            hwx_files = run_anec_with_fallbacks(anec_bin, mil_candidates, work_dir, hwx_out_dir)
        shutil.rmtree(str(mlpkg), ignore_errors=True)

        if not hwx_files:
            raise RuntimeError(
                f"ANECCompile produced no model.hwx for {name} (see [diag] output above)."
            )

        tpl_path = out_dir / "kit" / f"{name}.hwx.tpl.gz"
        meta = strip_hwx_to_template(hwx_files[0], tpl_path)
        meta["name"] = name
        meta["kind"] = kind
        if kind == "target":
            meta["start"] = spec["start"]
            meta["end"] = spec["end"]
        elif kind == "head":
            meta["vocab"] = head_vocab

        # Save compiled CoreML/ANE status.json (EXACT tensor names, shapes & byte strides!)
        st_files = list(hwx_out_dir.rglob("status.json")) + list(compiled_dir.rglob("status.json"))
        if st_files:
            st_name = f"{name}.status.json"
            shutil.copyfile(str(st_files[0]), str(out_dir / "kit" / st_name))
            meta["status_json_file"] = st_name
        for cdata in compiled_dir.rglob("coremldata.bin"):
            shutil.copyfile(str(cdata), str(out_dir / "kit" / f"{name}.coremldata.bin"))
            break
    finally:
        # Always wipe temp/work artifacts even on interruption or error
        shutil.rmtree(str(work_dir), ignore_errors=True)
        wipe_dir_contents(tmp_dir)
        gc.collect()

    print(
        f"  -> OK! Template: {tpl_path.name} ({meta['template_gz_bytes'] / 1024:.1f} KB, "
        f"orig {meta['original_bytes'] / (1024 * 1024):.1f} MB, free disk: {free_mb(out_dir):.0f} MB)"
    )
    return meta


def print_status(plan: List[dict], state: dict, out_dir: Path) -> None:
    print(f"Kit directory: {out_dir}")
    print(f"Free disk:     {free_mb(out_dir):.0f} MB (macOS Settings may include purgeable APFS space)")
    done = 0
    for spec in plan:
        nm = spec["name"]
        info = state.get("chunks", {}).get(nm)
        if info and info.get("status") == "done":
            done += 1
            print(f"  [DONE]    {nm:<20} ({info.get('template_gz_bytes', 0) / 1024:.1f} KB tpl)")
        else:
            print(f"  [PENDING] {nm:<20}")
    print(f"Progress: {done}/{len(plan)} chunks completed.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("lfm3_h13_kit"))
    ap.add_argument("--layers-per-chunk", type=int, default=4, help="Target layers per .hwx chunk (default 4; 2 for --low-disk)")
    ap.add_argument("--low-disk", action="store_true", help="Ultra-low-disk mode (2 layers/chunk, ~350 MB peak temp)")
    ap.add_argument("--batch-size", type=int, default=16, help="Block verify size (DFlash2 block_size=16)")
    ap.add_argument("--ctx-len", type=int, default=512, help="Static ANE KV-cache window")
    ap.add_argument("--head-vocab", type=int, default=49152, help="LM head vocab (49152 compact draft / 128000 full)")
    ap.add_argument("--no-head", action="store_true", help="Skip compiling lm_head (use CPU NEON head)")
    ap.add_argument("--lut-bits", type=int, default=6, help="LUT palettization bits (6 recommended, 0=FP16 no palettize)")
    ap.add_argument("--no-palettize", action="store_true", help="Disable LUT palettization (saves temp disk during compile)")
    ap.add_argument("--target-gguf", type=Path, default=None, help="Local LFM3-1.7B-QAD-Q4_0.gguf path")
    ap.add_argument("--draft-gguf", type=Path, default=None, help="Local LFM3-1.7B-DFlash2-Q4_0.gguf path")
    ap.add_argument("--dummy-weights", action="store_true", help="Skip downloading weights (compile layout templates only)")
    ap.add_argument("--delete-models-after", action="store_true", help="Delete downloaded GGUFs after kit finishes")
    ap.add_argument("--only", type=str, default=None, help="Compile only the named chunk")
    ap.add_argument("--status", action="store_true", help="Print checkpoint progress and exit")
    ap.add_argument("--clean-tmp", action="store_true", help="Wipe temporary work files and exit")
    ap.add_argument("--dry-run", action="store_true", help="Verify PyTorch graphs & checkpointing without CoreML")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    kit_dir = out_dir / "kit"
    state_path = kit_dir / "state.json"
    tmp_dir = setup_managed_tmp(out_dir)

    lpc = 2 if args.low_disk else max(1, args.layers_per_chunk)
    lut_bits = 0 if args.no_palettize else args.lut_bits
    plan = make_chunk_plan(lpc, include_head=not args.no_head)
    state = load_state(state_path)

    if args.clean_tmp:
        wipe_dir_contents(tmp_dir)
        wipe_dir_contents(out_dir / "work")
        print(f"Cleaned temporary files in {tmp_dir} and {out_dir / 'work'}.")
        return 0

    if args.status:
        print_status(plan, state, out_dir)
        return 0

    print_status(plan, state, out_dir)
    if sys.platform != "darwin" and not args.dry_run:
        print("[warn] Not running on macOS; CoreML compilation requires macOS. Use --dry-run on Linux.")
        return 2

    target_tensors = None
    draft_tensors = None
    models_dir = out_dir / "models"
    need_target = any(
        s["kind"] in ("target", "head") and state.get("chunks", {}).get(s["name"], {}).get("status") != "done"
        for s in plan if not args.only or s["name"] == args.only
    )
    need_draft = any(
        s["kind"] == "draft" and state.get("chunks", {}).get(s["name"], {}).get("status") != "done"
        for s in plan if not args.only or s["name"] == args.only
    )

    if not args.dry_run and not args.dummy_weights:
        if need_target:
            t_path = args.target_gguf or download_gguf(TARGET_REPO_GGUF, TARGET_FILE_GGUF, models_dir)
            print(f"[model] Loading target GGUF index: {t_path}")
            target_tensors = load_gguf_tensors_dict(t_path)
        if need_draft:
            d_path = args.draft_gguf or download_gguf(DRAFT_REPO_GGUF, DRAFT_FILE_GGUF, models_dir)
            print(f"[model] Loading draft GGUF index: {d_path}")
            draft_tensors = load_gguf_tensors_dict(d_path)

    try:
        for spec in plan:
            nm = spec["name"]
            if args.only and nm != args.only:
                continue
            prev = state.get("chunks", {}).get(nm)
            if prev and prev.get("status") == "done":
                tpl = kit_dir / (prev.get("template_gz_file") or "")
                if args.dry_run or (prev.get("template_gz_file") and tpl.exists()):
                    print(f"[skip] {nm} already done (checkpointed).")
                    continue

            meta = compile_one_chunk(
                spec=spec,
                out_dir=out_dir,
                tmp_dir=tmp_dir,
                batch_size=args.batch_size,
                ctx_len=args.ctx_len,
                head_vocab=args.head_vocab,
                lut_bits=lut_bits,
                target_tensors=target_tensors,
                draft_tensors=draft_tensors,
                dry_run=args.dry_run,
            )
            meta["status"] = "done"
            state.setdefault("chunks", {})[nm] = meta
            save_state(state_path, state)
    except KeyboardInterrupt:
        print("\n[interrupted] Progress saved in state.json — re-run the same command to resume!")
        return 130
    except RuntimeError as exc:
        print(f"\n[stopped] {exc}")
        return 1

    # Write final redistributable manifest.json (NO learned weights inside!)
    manifest = {
        "schema": 1,
        "model": "LiquidAI/LFM3-1.7B",
        "draft_model": "LiquidAI/LFM3-1.7B-DFlash2",
        "architecture": "H13G",
        "layers_per_chunk": lpc,
        "batch_size": args.batch_size,
        "ctx_len": args.ctx_len,
        "head_vocab": args.head_vocab,
        "lut_bits": lut_bits,
        "target_tap_ids": TARGET_TAP_IDS,
        "learned_weights_included": False,
        "chunks": state.get("chunks", {}),
    }
    atomic_write_json(kit_dir / "manifest.json", manifest)

    if args.delete_models_after and models_dir.exists():
        shutil.rmtree(str(models_dir), ignore_errors=True)
        print("[cleanup] Deleted cached GGUFs.")

    print(f"\nAll done! Weight-free kit written to: {kit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
