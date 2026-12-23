#!/usr/bin/env python3
"""Disk-safe, checkpointed one-time macOS compiler:
   google/gemma-4-E2B-it -> weight-free H13G (M1) ANE replay kit.

Why this exists (ZERO dual-boot for end users!):
  A single maintainer runs this script ONCE on an Apple Silicon Mac (macOS) to:
    1. Export Gemma 4 E2B's 35 layers into small fused CoreML chunks
       (own-KV layers 0..14 and KV-shared double-wide layers 15..34,
        ALWAYS split cleanly at layer 15 so no chunk mixes own/shared masks).
    2. Run `xcrun coremlcompiler compile` -> `.mlmodelc` (`model.mil` + `weights/weight.bin`).
    3. Run `ane_compile_hwx` (`ANECCompile(..., TargetArchitecture="h13")`) ->
       real H13G `model.hwx` + `status.json`.
    4. Strip all learned weight banks from every `model.hwx` into a tiny
       weight-free redistributable kit (`kit/*.hwx.tpl.gz` + `kit/*.status.json`
       + `kit/manifest.json`).

Designed for tight macOS disk space (<= 10 GB free) & safe interruption:
  - Redirects TMPDIR into `<out>/tmp/` and wipes `<out>/tmp/`, `.mlpackage`,
    `_compiled/`, and `_hwx/` right after EACH chunk (including in `finally:`).
  - `--low-disk` uses 3 layers/chunk (12 small chunks instead of 4 huge ones).
  - Full atomic checkpointing in `<out>/kit/state.json`: if interrupted by
    Ctrl+C, sleep, low disk, or crash, re-running the exact same command
    resumes from the next unfinished chunk.
  - Python 3.9+ compatible (works with stock macOS `/usr/bin/python3`!).

Usage (macOS):
  # Recommended one-liner (checks/installs deps + compiles with --low-disk):
  bash hwx-kit/compile_macos.sh gemma4

  # Or directly:
  python3 hwx-kit/macos_compile_gemma4_e2b.py --low-disk --out ./gemma4_h13_kit
  python3 hwx-kit/macos_compile_gemma4_e2b.py --low-disk --out ./gemma4_h13_kit --status
  python3 hwx-kit/macos_compile_gemma4_e2b.py --low-disk --out ./gemma4_h13_kit --clean-tmp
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
from typing import List, Optional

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
            f"  1. Re-run with --low-disk (3 layers/chunk)\n"
            f"  2. Pass --no-palettize to skip coremltools' temporary weight copies\n"
            f"  3. Free APFS snapshots / caches or pass --out /Volumes/<ext_disk>/gemma4_h13_kit\n"
            f"All finished chunks are checkpointed in state.json — re-running resumes automatically!"
        )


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
                re.sub(
                    r"^\[buildInfo\s*=.*\]\s*\n",
                    "",
                    raw.replace("@model_path/weights/weight.bin", "weights.bin"),
                    flags=re.M,
                ),
            ),
            (
                f"c{idx}_ios17",
                re.sub(
                    r"^program\([^)]*\)",
                    "program(1.2)",
                    re.sub(
                        r"func main<[^>]*>",
                        "func main<ios17>",
                        raw.replace("@model_path/weights/weight.bin", "weights.bin"),
                    ),
                ),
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
    return []


# ---------------------------------------------------------------------------
# Lazy PyTorch modules (so --status / --clean-tmp work with stdlib only)
# ---------------------------------------------------------------------------
def build_torch_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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
        """Contiguous slice of Gemma 4 E2B layers (either all own-KV or all KV-shared)."""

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
                ple_l = ple_chunk[:, local_i, :, :]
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
            out = [h]
            if new_ks_swa:
                out.append(torch.cat(new_ks_swa, dim=1))
                out.append(torch.cat(new_vs_swa, dim=1))
            if new_ks_full:
                out.append(torch.cat(new_ks_full, dim=1))
                out.append(torch.cat(new_vs_full, dim=1))
            return tuple(out) if len(out) > 1 else h

    return Gemma4Chunk


# ---------------------------------------------------------------------------
# H13G `.hwx` stripper
# ---------------------------------------------------------------------------
def strip_hwx_to_template(hwx_path: Path, out_tpl_gz: Path) -> dict:
    """Zero out learned LUT6 coefficient banks (inside __TEXT constants tail after bar_vm[1]
    and any non-__TEXT segment payloads) so the resulting template is tiny & weight-free."""
    data = bytearray(hwx_path.read_bytes())
    orig_sha = sha256_bytes(bytes(data))
    magic, cputype, cpusubtype, _, ncmds, _ = struct.unpack_from("<6I", data, 0)
    if (magic, cputype, cpusubtype) != (0xBEEFFACE, 128, 4):
        raise ValueError(f"Expected H13G HWX (0xBEEFFACE, 128, 4), got ({hex(magic)}, {cputype}, {cpusubtype})")

    cur = 32
    stripped = []
    tsk_size = None
    text_seg = None
    for _ in range(ncmds):
        cmd, csz = struct.unpack_from("<2I", data, cur)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname = data[cur + 8 : cur + 24].split(b"\0", 1)[0].decode("ascii", "replace")
            vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<4Q", data, cur + 24)
            if segname == "__TEXT":
                text_seg = (int(vmaddr), int(vmsize), int(fileoff), int(filesize))
            elif filesize > 0:
                data[fileoff : fileoff + filesize] = b"\x00" * filesize
                stripped.append({
                    "segment": segname,
                    "vmaddr": int(vmaddr),
                    "vmsize": int(vmsize),
                    "fileoff": int(fileoff),
                    "filesize": int(filesize),
                })
        elif cmd == 0x04 and csz >= 0x820:  # LC_UNIXTHREAD flavor=1
            flavor = struct.unpack_from("<I", data, cur + 8)[0]
            if flavor == 1:
                bar0, bar1 = struct.unpack_from("<2Q", data, cur + 16)
                if bar1 > bar0:
                    tsk_size = int(bar1 - bar0)
        cur += csz

    # In ANECCompile H13G outputs, LUT6 weight banks (K*_ne_0..15) sit in __TEXT's constants tail
    # starting right after `tsk_size` (BAR1 - BAR0). Zero that tail while keeping task descriptors intact.
    if text_seg is not None and tsk_size is not None:
        _, _, t_off, t_sz = text_seg
        if 0 < tsk_size < t_sz:
            tail_off = t_off + tsk_size
            tail_len = t_sz - tsk_size
            data[tail_off : tail_off + tail_len] = b"\x00" * tail_len
            stripped.append({
                "segment": "__TEXT_CONST_TAIL",
                "vmaddr": int(text_seg[0] + tsk_size),
                "vmsize": int(tail_len),
                "fileoff": int(tail_off),
                "filesize": int(tail_len),
            })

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


def make_chunk_plan(layers_per_chunk: int) -> List[dict]:
    """Always split cleanly at N_KV_OWN=15 so no chunk mixes own-KV and shared-KV masks."""
    plan = []
    for s in range(0, N_KV_OWN, layers_per_chunk):
        e = min(N_KV_OWN, s + layers_per_chunk)
        plan.append({"name": f"chunk_L{s}_{e - 1}", "start": s, "end": e})
    for s in range(N_KV_OWN, N_LAYERS, layers_per_chunk):
        e = min(N_LAYERS, s + layers_per_chunk)
        plan.append({"name": f"chunk_L{s}_{e - 1}", "start": s, "end": e})
    return plan


def compile_one_chunk(
    spec: dict,
    out_dir: Path,
    tmp_dir: Path,
    batch_size: int,
    ctx_len: int,
    lut_bits: int,
    dry_run: bool,
) -> dict:
    import torch

    Gemma4Chunk = build_torch_modules()
    name, s, e = spec["name"], spec["start"], spec["end"]
    work_dir = out_dir / "work" / name
    if work_dir.exists():
        shutil.rmtree(str(work_dir), ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    wipe_dir_contents(tmp_dir)

    n_l = e - s
    n_swa_kv = sum(1 for i in range(s, e) if i < N_KV_OWN and is_swa_layer(i))
    n_full_kv = sum(1 for i in range(s, e) if i < N_KV_OWN and not is_swa_layer(i))
    mask_len = (ctx_len + batch_size) if s < N_KV_OWN else ctx_len

    print(f"\n=== [{name}] Building PyTorch graph (L{s}..{e - 1}, B={batch_size}, C={ctx_len}) ===")
    mod = Gemma4Chunk(s, e).eval()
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
        torch.zeros(1, 1, batch_size, mask_len),
        torch.zeros(1, 1, batch_size, mask_len),
    )
    input_names = [
        "h", "ple_chunk", "cos_swa", "sin_swa", "cos_full", "sin_full",
        "cache_k_swa", "cache_v_swa", "cache_k_full", "cache_v_full",
        "mask_swa", "mask_full",
    ]

    if dry_run:
        with torch.no_grad():
            out = mod(*ex)
        shapes = [list(t.shape) for t in (out if isinstance(out, tuple) else (out,))]
        print(f"  [dry-run] Forward OK! Output shapes: {shapes}")
        shutil.rmtree(str(work_dir), ignore_errors=True)
        return {
            "name": name,
            "start": s,
            "end": e,
            "dry_run": True,
            "output_shapes": shapes,
            "template_gz_file": None,
            "template_gz_bytes": 0,
            "original_hwx_sha256": "dry-run",
            "stripped_regions": [],
        }

    # Double-wide FFNs on KV-shared layers need more temp headroom per layer
    mb_per_layer = 260.0 if s < N_KV_OWN else 420.0
    est_mb = n_l * mb_per_layer * (1.35 if lut_bits > 0 else 1.0)
    require_disk(out_dir, est_mb, f"compile {name}")

    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import numpy as np

    out_names = ["hidden_out"]
    if n_swa_kv > 0:
        out_names.extend(["new_k_swa", "new_v_swa"])
    if n_full_kv > 0:
        out_names.extend(["new_k_full", "new_v_full"])

    min_target = getattr(ct.target, "macOS15", getattr(ct.target, "macOS14", ct.target.macOS13))
    try:
        with torch.no_grad():
            traced = torch.jit.trace(mod, ex)
        del mod
        gc.collect()

        print("  -> ct.convert (FP16, CPU_AND_NE, mlprogram)...")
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
        print("  -> xcrun coremlcompiler compile...")
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(mlpkg), str(compiled_dir)], check=True)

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
        meta["start"] = s
        meta["end"] = e

        st_files = list(hwx_out_dir.rglob("status.json")) + list(compiled_dir.rglob("status.json"))
        if st_files:
            st_name = f"{name}.status.json"
            shutil.copyfile(str(st_files[0]), str(out_dir / "kit" / st_name))
            meta["status_json_file"] = st_name
        for cdata in compiled_dir.rglob("coremldata.bin"):
            shutil.copyfile(str(cdata), str(out_dir / "kit" / f"{name}.coremldata.bin"))
            break
    finally:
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
    ap.add_argument("--out", type=Path, default=Path("gemma4_h13_kit"))
    ap.add_argument("--layers-per-chunk", type=int, default=5, help="Layers per .hwx chunk (default 5; 3 for --low-disk)")
    ap.add_argument("--low-disk", action="store_true", help="Low-disk mode (3 layers/chunk, clean intermediates immediately)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=512)
    ap.add_argument("--lut-bits", type=int, default=6, help="LUT palettization bits (6 recommended, 0=FP16 no palettize)")
    ap.add_argument("--no-palettize", action="store_true", help="Skip LUT palettization (saves temp disk & time)")
    ap.add_argument("--only", type=str, default=None, help="Compile only the named chunk")
    ap.add_argument("--status", action="store_true", help="Print checkpoint progress and exit")
    ap.add_argument("--clean-tmp", action="store_true", help="Wipe temporary work files and exit")
    ap.add_argument("--dry-run", action="store_true", help="Verify PyTorch graphs & checkpointing without CoreML")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    kit_dir = out_dir / "kit"
    state_path = kit_dir / "state.json"
    tmp_dir = setup_managed_tmp(out_dir)

    lpc = 3 if args.low_disk else max(1, args.layers_per_chunk)
    lut_bits = 0 if args.no_palettize else args.lut_bits
    plan = make_chunk_plan(lpc)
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
        print("[warn] Not running on macOS; CoreML/ANE compilation requires macOS. Use --dry-run on Linux.")
        return 2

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
                lut_bits=lut_bits,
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

    manifest = {
        "schema": 1,
        "model": "google/gemma-4-E2B-it",
        "architecture": "H13G",
        "layers_per_chunk": lpc,
        "batch_size": args.batch_size,
        "ctx_len": args.ctx_len,
        "lut_bits": lut_bits,
        "learned_weights_included": False,
        "chunks": state.get("chunks", {}),
    }
    atomic_write_json(kit_dir / "manifest.json", manifest)
    print(f"\nAll done! Weight-free kit written to: {kit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
