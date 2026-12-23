#!/usr/bin/env python3
"""Linux-side kit verifier & H13G `.hwx` reconstructor for LFM3-1.7B + DFlash2.

Takes:
  - A weight-free kit directory (`kit/manifest.json` + `kit/*.hwx.tpl.gz`)
    produced once on macOS by `macos_compile_lfm3_dflash2.py`
  - Public HuggingFace GGUF weights (`LFM3-1.7B-QAD-Q4_0.gguf` and
    `LFM3-1.7B-DFlash2-Q4_0.gguf`)

Verifies template integrity, expands `.hwx.tpl.gz` into ready-to-run
`programs/<chunk>/model.hwx`, and writes a runtime `programs/index.json`
consumed by `build/lfm3-ane --backend hwx --programs <dir>`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Dict, Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_kit(kit_dir: Path) -> dict:
    manifest_path = kit_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("architecture") != "H13G":
        raise ValueError(f"Expected H13G kit, got {manifest.get('architecture')}")
    if manifest.get("learned_weights_included"):
        raise ValueError("Refusing kit with embedded weights (expected weight-free templates)")
    for name, info in manifest.get("chunks", {}).items():
        if info.get("dry_run"):
            continue
        tpl = kit_dir / info["template_gz_file"]
        if not tpl.exists():
            raise FileNotFoundError(f"Missing template file for {name}: {tpl}")
    return manifest


def extract_templates(kit_dir: Path, out_dir: Path, recipe_path: Optional[Path] = None) -> Dict[str, str]:
    manifest = verify_kit(kit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes = json.loads(recipe_path.read_text()) if recipe_path and recipe_path.exists() else {}
    programs: Dict[str, dict] = {}

    for name, info in manifest["chunks"].items():
        if info.get("dry_run"):
            print(f"[skip] {name} is a dry-run entry.")
            continue
        tpl = kit_dir / info["template_gz_file"]
        prog_dir = out_dir / name
        prog_dir.mkdir(parents=True, exist_ok=True)
        hwx_out = prog_dir / "model.hwx"
        with gzip.open(str(tpl), "rb") as gz:
            data = bytearray(gz.read())

        magic, cputype, cpusubtype = struct.unpack_from("<3I", data, 0)
        if (magic, cputype, cpusubtype) != (0xBEEFFACE, 128, 4):
            raise ValueError(f"{name}: bad H13G Mach-O header")

        # Apply optional coefficient blob patches when supplied by a recipe file
        patched = False
        if name in recipes:
            for patch in recipes[name].get("patches", []):
                blob = Path(patch["file"]).read_bytes()
                off = int(patch["fileoff"])
                sz = int(patch["filesize"])
                if len(blob) != sz:
                    raise ValueError(f"{name}: patch size mismatch ({len(blob)} != {sz})")
                data[off : off + sz] = blob
            patched = True

        tmp = hwx_out.with_suffix(".hwx.tmp")
        tmp.write_bytes(bytes(data))
        os.replace(str(tmp), str(hwx_out))

        got_sha = sha256_file(hwx_out)
        exp_sha = info.get("original_hwx_sha256")
        match = (got_sha == exp_sha)
        programs[name] = {
            "kind": info.get("kind"),
            "hwx": str(hwx_out.resolve()),
            "bytes": len(data),
            "sha256": got_sha,
            "matches_original_sha256": match,
            "weights_patched": patched,
        }
        st_file = info.get("status_json_file")
        if st_file and (kit_dir / st_file).exists():
            st_out = prog_dir / "status.json"
            st_out.write_bytes((kit_dir / st_file).read_bytes())
            programs[name]["status"] = str(st_out.resolve())
        if "start" in info:
            programs[name]["start"] = info["start"]
            programs[name]["end"] = info["end"]
        status = "SHA-MATCH" if match else ("PATCHED" if patched else "TEMPLATE-ONLY")
        print(f"  [{status}] {name:<18} -> {hwx_out} ({len(data) / (1024 * 1024):.1f} MB)")

    index = {
        "schema": 1,
        "model": manifest.get("model"),
        "draft_model": manifest.get("draft_model"),
        "architecture": "H13G",
        "batch_size": manifest.get("batch_size"),
        "ctx_len": manifest.get("ctx_len"),
        "head_vocab": manifest.get("head_vocab"),
        "target_tap_ids": manifest.get("target_tap_ids"),
        "programs": programs,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"Wrote runtime index: {out_dir / 'index.json'}")
    return programs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kit", type=Path, help="Path to weight-free kit/ directory")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("build/lfm3_programs"))
    ap.add_argument("--recipe", type=Path, default=None, help="Optional coefficient patch recipe JSON")
    args = ap.parse_args()

    if args.verify_only:
        m = verify_kit(args.kit)
        print(f"Kit OK: {m['model']} + {m['draft_model']} ({len(m['chunks'])} chunks, arch={m['architecture']})")
        return 0

    extract_templates(args.kit, args.out, args.recipe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
