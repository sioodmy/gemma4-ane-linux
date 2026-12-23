#!/bin/bash
# One-liner macOS setup + low-disk checkpointed H13G `.hwx` kit compiler.
# Bash 3.2+ compatible (works out of the box with stock macOS /bin/bash).
#
# Usage:
#   bash hwx-kit/compile_macos.sh lfm3                  # LFM3-1.7B + DFlash2 (--low-disk)
#   bash hwx-kit/compile_macos.sh gemma4                # Gemma 4 E2B (--low-disk)
#   bash hwx-kit/compile_macos.sh both                  # both kits sequentially
#   bash hwx-kit/compile_macos.sh lfm3 --no-palettize   # extra flags passed straight through
#   OUT_DIR=/Volumes/USB bash hwx-kit/compile_macos.sh gemma4
#
# Remote one-liner (from an empty folder on macOS):
#   git clone https://github.com/sioodmy/gemma4-ane-linux.git && cd gemma4-ane-linux && bash hwx-kit/compile_macos.sh lfm3
set -euo pipefail

TARGET="${1:-lfm3}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_BASE="${OUT_DIR:-$REPO_DIR}"
VENV_DIR="${VENV_DIR:-$OUT_BASE/.venv}"

case "$TARGET" in
  lfm3|gemma4|both) ;;
  -h|--help)
    sed -n '2,13p' "$0"
    exit 0
    ;;
  *)
    echo "[err] Unknown target '$TARGET'. Use: lfm3 | gemma4 | both" >&2
    exit 2
    ;;
esac

echo "=== [1/5] Checking macOS environment ==="
if [ "$(uname -s)" != "Darwin" ]; then
  echo "[err] This script must be run on Apple Silicon macOS (detected: $(uname -s))." >&2
  exit 2
fi
echo "  OS:   $(sw_vers -productName) $(sw_vers -productVersion) ($(uname -m))"
if [ "$(uname -m)" != "arm64" ]; then
  echo "[warn] Expected arm64 Apple Silicon; continuing anyway."
fi

echo "=== [2/5] Checking real free disk space ==="
mkdir -p "$OUT_BASE"
AVAIL_KB=$(df -k "$OUT_BASE" | awk 'NR==2 {print $4}')
AVAIL_MB=$((AVAIL_KB / 1024))
echo "  Free space at $OUT_BASE: ${AVAIL_MB} MB (macOS Settings may show higher due to purgeable APFS)"
if [ "$AVAIL_MB" -lt 3072 ]; then
  echo "[warn] Less than 3 GB truly free! Consider:"
  echo "  - rm -rf ~/Library/Caches/pip ~/Library/Developer/Xcode/DerivedData/*"
  echo "  - sudo tmutil thinlocalsnapshots / 5000000000 4"
  echo "  - OUT_DIR=/Volumes/<EXTERNAL_DISK> bash hwx-kit/compile_macos.sh $TARGET"
fi

echo "=== [3/5] Checking Xcode tools (coremlcompiler + clang++) ==="
if ! xcode-select -p >/dev/null 2>&1; then
  echo "[err] Xcode Command Line Tools missing. Run: xcode-select --install" >&2
  exit 1
fi
if ! xcrun --find coremlcompiler >/dev/null 2>&1; then
  echo "[err] 'coremlcompiler' not found. Install full Xcode and run:" >&2
  echo "      sudo xcode-select -s /Applications/Xcode.app/Contents/Developer" >&2
  exit 1
fi
if ! command -v clang++ >/dev/null 2>&1; then
  echo "[err] 'clang++' not found. Run: xcode-select --install" >&2
  exit 1
fi
echo "  coremlcompiler: $(xcrun --find coremlcompiler)"
echo "  clang++:        $(command -v clang++)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[err] 'python3' not found." >&2
  exit 1
fi
PY_OK=$(python3 -c 'import sys; print(1 if sys.version_info >= (3,9) else 0)')
if [ "$PY_OK" != "1" ]; then
  echo "[err] Python 3.9+ required (found: $(python3 --version))." >&2
  exit 1
fi
echo "  python3:        $(python3 --version)"

echo "=== [4/5] Preparing venv & installing missing Python packages (--no-cache-dir) ==="
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1090
. "$VENV_DIR/bin/activate"

MISSING=""
for spec in "torch:torch" "coremltools:coremltools" "numpy:numpy" "huggingface_hub:huggingface-hub" "gguf:gguf"; do
  MOD="${spec%%:*}"
  PKG="${spec#*:}"
  if ! python -c "import $MOD" >/dev/null 2>&1; then
    MISSING="$MISSING $PKG"
  fi
done

if [ -n "$MISSING" ]; then
  echo "  Installing missing packages:$MISSING"
  TMPDIR="$OUT_BASE/.pip_tmp"
  mkdir -p "$TMPDIR"
  TMPDIR="$TMPDIR" pip install --no-cache-dir --upgrade $MISSING
  rm -rf "$TMPDIR"
else
  echo "  All Python dependencies already installed."
fi

# Pre-build the tiny dlopen-based ANECCompile wrapper once
ANEC_BIN="$OUT_BASE/bin/ane_compile_hwx"
if [ ! -x "$ANEC_BIN" ]; then
  mkdir -p "$OUT_BASE/bin"
  echo "  Building $ANEC_BIN ..."
  clang++ -O2 -std=c++17 -fobjc-arc "$SCRIPT_DIR/ane_compile_hwx.mm" \
    -framework Foundation -o "$ANEC_BIN"
fi

echo "=== [5/5] Running checkpointed --low-disk compiler ($TARGET) ==="
run_lfm3() {
  local out="$OUT_BASE/lfm3_h13_kit"
  mkdir -p "$out/bin"
  [ -x "$out/bin/ane_compile_hwx" ] || ln -sf "$ANEC_BIN" "$out/bin/ane_compile_hwx"
  python "$SCRIPT_DIR/macos_compile_lfm3_dflash2.py" --low-disk --out "$out" "$@"
  if [ -f "$out/kit/manifest.json" ]; then
    tar -czf "$OUT_BASE/lfm3_h13_kit_weightfree.tar.gz" -C "$out" kit
    echo "  [OK] Packed: $OUT_BASE/lfm3_h13_kit_weightfree.tar.gz"
  fi
}

run_gemma4() {
  local out="$OUT_BASE/gemma4_h13_kit"
  mkdir -p "$out/bin"
  [ -x "$out/bin/ane_compile_hwx" ] || ln -sf "$ANEC_BIN" "$out/bin/ane_compile_hwx"
  python "$SCRIPT_DIR/macos_compile_gemma4_e2b.py" --low-disk --out "$out" "$@"
  if [ -f "$out/kit/manifest.json" ]; then
    tar -czf "$OUT_BASE/gemma4_h13_kit_weightfree.tar.gz" -C "$out" kit
    echo "  [OK] Packed: $OUT_BASE/gemma4_h13_kit_weightfree.tar.gz"
  fi
}

case "$TARGET" in
  lfm3)   run_lfm3 "$@" ;;
  gemma4) run_gemma4 "$@" ;;
  both)   run_lfm3 "$@"; run_gemma4 "$@" ;;
esac

echo ""
echo "=== DONE! ==="
echo "Copy the *_weightfree.tar.gz archive(s) back to Linux."
echo "All completed chunks are checkpointed in <kit>/kit/state.json."
