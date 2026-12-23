#!/bin/bash
# One-liner macOS setup + low-disk checkpointed H13G `.hwx` kit compiler for Gemma 4 E2B.
# Bash 3.2+ compatible (works out of the box with stock macOS /bin/bash).
#
# Usage:
#   bash hwx-kit/compile_macos.sh                  # Gemma 4 E2B (--low-disk)
#   bash hwx-kit/compile_macos.sh --no-palettize   # extra flags passed straight through
#   OUT_DIR=/Volumes/USB bash hwx-kit/compile_macos.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_BASE="${OUT_DIR:-$REPO_DIR}"
VENV_DIR="${VENV_DIR:-$OUT_BASE/.venv}"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  sed -n '2,9p' "$0"
  exit 0
fi

echo "=== [1/5] Checking macOS environment ==="
if [ "$(uname -s)" != "Darwin" ]; then
  echo "[err] This script must be run on Apple Silicon macOS (detected: $(uname -s))." >&2
  exit 2
fi
echo "  OS:   $(sw_vers -productName) $(sw_vers -productVersion) ($(uname -m))"

echo "=== [2/5] Checking real free disk space ==="
mkdir -p "$OUT_BASE"
AVAIL_KB=$(df -k "$OUT_BASE" | awk 'NR==2 {print $4}')
AVAIL_MB=$((AVAIL_KB / 1024))
echo "  Free space at $OUT_BASE: ${AVAIL_MB} MB"

echo "=== [3/5] Checking Xcode tools (coremlcompiler + clang++) ==="
xcode-select -p >/dev/null 2>&1 || { echo "[err] Run: xcode-select --install" >&2; exit 1; }
xcrun --find coremlcompiler >/dev/null 2>&1 || { echo "[err] Install Xcode & run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer" >&2; exit 1; }
command -v clang++ >/dev/null 2>&1 || { echo "[err] clang++ missing" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "[err] python3 missing" >&2; exit 1; }

echo "=== [4/5] Preparing venv & installing missing Python packages (--no-cache-dir) ==="
[ -d "$VENV_DIR" ] || python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1090
. "$VENV_DIR/bin/activate"

MISSING=""
for spec in "torch:torch" "coremltools:coremltools" "numpy:numpy" "huggingface_hub:huggingface-hub"; do
  MOD="${spec%%:*}"
  PKG="${spec#*:}"
  if ! python -c "import $MOD" >/dev/null 2>&1; then
    MISSING="$MISSING $PKG"
  fi
done
if [ -n "$MISSING" ]; then
  TMPDIR="$OUT_BASE/.pip_tmp"
  mkdir -p "$TMPDIR"
  TMPDIR="$TMPDIR" pip install --no-cache-dir --upgrade $MISSING
  rm -rf "$TMPDIR"
fi

ANEC_BIN="$OUT_BASE/bin/ane_compile_hwx"
if [ ! -x "$ANEC_BIN" ]; then
  mkdir -p "$OUT_BASE/bin"
  clang++ -O2 -std=c++17 -fobjc-arc "$SCRIPT_DIR/ane_compile_hwx.mm" \
    -framework Foundation -o "$ANEC_BIN"
fi

echo "=== [5/5] Running checkpointed --low-disk Gemma 4 E2B compiler ==="
OUT="$OUT_BASE/gemma4_h13_kit"
mkdir -p "$OUT/bin"
[ -x "$OUT/bin/ane_compile_hwx" ] || ln -sf "$ANEC_BIN" "$OUT/bin/ane_compile_hwx"
python "$SCRIPT_DIR/macos_compile_gemma4_e2b.py" --low-disk --out "$OUT" "$@"
if [ -f "$OUT/kit/manifest.json" ]; then
  tar -czf "$OUT_BASE/gemma4_h13_kit_weightfree.tar.gz" -C "$OUT" kit
  echo "  [OK] Packed: $OUT_BASE/gemma4_h13_kit_weightfree.tar.gz"
fi
