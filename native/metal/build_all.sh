#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Unified parallel native Metal build script for every tinyfused bare-Metal engine.
#
# Zero `xcrun metal` CLI dependency: uses only system `xcrun --sdk macosx clang++`
# with Apple Metal/Foundation/MPS frameworks (macOS 26 SDK or newer; the libraries run from macOS 13 on, M1-M4).
#
# Usage:
#   ./native/metal/build_all.sh                     # Build every dylib in parallel
#   ./native/metal/build_all.sh --only whisper      # Build a single engine
#   ./native/metal/build_all.sh --out-dir /path     # Custom output directory for .dylib files
#   TINYFUSED_METAL_WITHOUT=macos26 accepts an older SDK, for local work only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$NATIVE_DIR/.." && pwd)"
CORE_DIR="$NATIVE_DIR/tf_metal_core"
COMMON_DIR="$NATIVE_DIR/common"
ENGINES_DIR="$SCRIPT_DIR/engines"

ALL_ENGINES=(
  parakeet kokoro cohere2 piper whisper moonshine sam birefnet florence2 vit chronos2 text_enc
  loudkit ts_forecaster idefics3_vlm surya_ocr qwen35_vlm nemotron_parse canary qwen3_asr clap
  pyannote_diar phonon_tts vieneu_tts zonos3 voxcpm2 kitten_tts
  silero_vad deepfilternet3 htdemucs rf_detr super_res gliner seq2seq_mt tabicl vggt acestep
  turn_detect vitpose insightface
  wav2vec2 t5bart asr_ext ts_fm cnn unet_sd llm_tts vocoder
  sam23 detr_ext audio_ext swin_segformer trellis3d
)
OUT_DIR="$REPO_ROOT/packages/tinyfused-metal/src/tinyfused_metal/_libs"
ONLY_ENGINE=""
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      ONLY_ENGINE="${2:?--only requires an engine name}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?--out-dir requires a path}"
      shift 2
      ;;
    --jobs|-j)
      JOBS="${2:?--jobs requires an integer}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# With an older SDK the compiler drops the code for macOS 26 without a word.
WITHOUT="${TINYFUSED_METAL_WITHOUT:-}"
if [[ -n "$WITHOUT" && "$WITHOUT" != macos26 ]]; then
  echo "ERROR: TINYFUSED_METAL_WITHOUT is '$WITHOUT'. Only macos26 can be left out." >&2
  exit 2
fi
SDK="$(xcrun --sdk macosx --show-sdk-version)"
if [[ "${SDK%%.*}" -lt 26 ]]; then
  if [[ -z "$WITHOUT" ]]; then
    echo "ERROR: this build needs the macOS SDK 26 or newer and found $SDK."
    echo "       Install Xcode 26 or its command line tools. For local work,"
    echo "       TINYFUSED_METAL_WITHOUT=macos26 builds without the macOS 26 interface."
    exit 1
  fi >&2
  echo "NOTE: built with the macOS SDK $SDK, without the macOS 26 interface." >&2
fi

mkdir -p "$OUT_DIR"

COMMON_FLAGS=(
  -O3
  -std=c++17
  -fobjc-arc
  -mmacosx-version-min=13.0
  -Wall
  -Wextra
  -Wno-unused-parameter
  -Wno-unused-function
  -I"$CORE_DIR"
  -I"$COMMON_DIR"
)
FRAMEWORKS=(
  -framework Metal
  -framework Foundation
  -framework MetalPerformanceShaders
)

# Precompile the shared tf_metal_core.mm object once so all engines link against it!
OBJ_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tf-metal-build.XXXXXX")"
trap 'rm -rf "$OBJ_DIR"' EXIT

CORE_OBJ="$OBJ_DIR/tf_metal_core.o"
xcrun --sdk macosx clang++ "${COMMON_FLAGS[@]}" -fPIC -c "$CORE_DIR/tf_metal_core.mm" -o "$CORE_OBJ"

build_one() {
  local name="$1"
  local src="$ENGINES_DIR/$name/tf_${name}_engine.mm"
  local out="$OUT_DIR/libtf_${name}_metal.dylib"
  if [[ ! -f "$src" ]]; then
    echo "ERROR: Missing engine source: $src" >&2
    return 1
  fi
  local frameworks=("${FRAMEWORKS[@]}")
  # KittenTTS sums its phase with the same system operation as PyTorch.
  [[ "$name" != kitten_tts ]] || frameworks+=(-framework MetalPerformanceShadersGraph)
  xcrun --sdk macosx clang++ "${COMMON_FLAGS[@]}" -shared \
    -install_name "@rpath/libtf_${name}_metal.dylib" \
    "$CORE_OBJ" "$src" "${frameworks[@]}" \
    -o "$out"
  local sz
  sz="$(stat -f%z "$out")"
  printf "  [OK] %-10s -> %s (%d B)\n" "$name" "$out" "$sz"
}

TARGETS=()
if [[ -n "$ONLY_ENGINE" ]]; then
  found=0
  for e in "${ALL_ENGINES[@]}"; do
    if [[ "$e" == "$ONLY_ENGINE" ]]; then
      found=1
      break
    fi
  done
  if [[ "$found" -eq 0 ]]; then
    echo "ERROR: Unknown engine '$ONLY_ENGINE'. Valid engines: ${ALL_ENGINES[*]}" >&2
    exit 2
  fi
  TARGETS=("$ONLY_ENGINE")
else
  TARGETS=("${ALL_ENGINES[@]}")
fi

echo "Building ${#TARGETS[@]} bare-Metal engine(s) with shared tf_metal_core (jobs=$JOBS)..."
PIDS=()
FAILED=0
for name in "${TARGETS[@]}"; do
  build_one "$name" &
  PIDS+=("$!")
  if [[ "${#PIDS[@]}" -ge "$JOBS" ]]; then
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
      wait "$pid" || FAILED=1
    done
    PIDS=()
  fi
done
for pid in ${PIDS[@]+"${PIDS[@]}"}; do
  wait "$pid" || FAILED=1
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "Build FAILED." >&2
  exit 1
fi
echo "All requested bare-Metal targets built cleanly."
