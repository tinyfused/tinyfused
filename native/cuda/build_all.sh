#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Unified parallel native CUDA build script for all tinyfused Bare-CUDA engines.
#
# ZERO `nvcc` CLI dependency: uses ONLY system `g++` + CUDA 12.x runtime/NVRTC/cuBLASLt headers/libs!
#
# Usage:
#   ./native/cuda/build_all.sh                     # Build all .so engines in parallel
#   ./native/cuda/build_all.sh --only sam          # Build a single engine
#   ./native/cuda/build_all.sh --out-dir /path     # Custom output directory for .so files
#   ./native/cuda/build_all.sh --jobs 4            # Parallelism
#   ./native/cuda/build_all.sh --wheel             # Only $ORIGIN-relative RUNPATHs (no build-host dirs)
#
# requirements.txt lists the NVIDIA packages with the headers. A missing header stops the build.
# TINYFUSED_CUDA_WITHOUT=cudnn builds without Kokoro's KModel, and every library records that.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$NATIVE_DIR/.." && pwd)"
CORE_DIR="$NATIVE_DIR/tf_cuda_core"
ENGINES_DIR="$SCRIPT_DIR/engines"

ALL_ENGINES=(
  parakeet kokoro cohere2 piper whisper moonshine sam birefnet florence2 vit chronos2 text_enc
  loudkit ts_forecaster idefics3_vlm surya_ocr qwen35_vlm nemotron_parse canary qwen3_asr clap
  pyannote_diar phonon_tts vieneu_tts zonos3 voxcpm2 kitten_tts
  silero_vad deepfilternet3 htdemucs rf_detr super_res gliner seq2seq_mt tabicl vggt acestep
  turn_detect vitpose insightface wav2vec2 t5bart asr_ext ts_fm cnn unet_sd llm_tts vocoder sam23 detr_ext audio_ext swin_segformer trellis3d
)
OUT_DIR="$REPO_ROOT/packages/tinyfused-cuda/src/tinyfused_cuda/_libs"
ONLY_ENGINE=""
WHEEL=0
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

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
    --wheel)
      WHEEL=1
      shift
      ;;
    --jobs|-j)
      JOBS="${2:?--jobs requires an integer}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Turn into definitions what the builder leaves out on purpose.
read -ra WITHOUT <<<"${TINYFUSED_CUDA_WITHOUT:-}"
FEATURE_FLAGS=(-DTF_LEFT_OUT="\"${WITHOUT[*]-}\"")
for feature in ${WITHOUT[@]+"${WITHOUT[@]}"}; do
  case "$feature" in
    cudnn) FEATURE_FLAGS+=(-DTF_WITHOUT_CUDNN) ;;
    *)
      echo "ERROR: TINYFUSED_CUDA_WITHOUT names '$feature'. Only cudnn can be left out." >&2
      exit 2
      ;;
  esac
done

mkdir -p "$OUT_DIR"

# Auto-detect NVIDIA pip package root or /usr/local/cuda (supports CUDA 12.x & CUDA 13.x / cu13)
if [[ -z "${CUDA_NV_ROOT:-}" ]]; then
  for cand_py in "${PYTHON:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$HOME/tf_cuda_env/bin/python" "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$cand_py" && -x "$cand_py" ]]; then
      detected="$("$cand_py" -c 'import nvidia, pathlib; print(pathlib.Path(list(nvidia.__path__)[0]))' 2>/dev/null || true)"
      if [[ -n "$detected" && ( \
            ( -f "$detected/cuda_runtime/include/cuda_runtime.h" && \
              -f "$detected/cuda_nvrtc/include/nvrtc.h" && \
              -f "$detected/cublas/include/cublasLt.h" && \
              ( -f "$detected/cuda_nvcc/include/crt/host_config.h" || -f "$detected/cuda_runtime/include/crt/host_config.h" ) ) || \
            ( -f "$detected/cu13/include/cuda_runtime.h" && \
              -f "$detected/cu13/include/nvrtc.h" && \
              -f "$detected/cu13/include/cublasLt.h" ) ) ]]; then
        CUDA_NV_ROOT="$detected"
        break
      fi
    fi
  done
fi

CUDA_MAJOR=12
INC_FLAGS=(-I"$CORE_DIR" -I"$NATIVE_DIR/common")
LIB_FLAGS=(
  '-Wl,-rpath,$ORIGIN/../../nvidia/cuda_runtime/lib'
  '-Wl,-rpath,$ORIGIN/../../nvidia/cuda_nvrtc/lib'
  '-Wl,-rpath,$ORIGIN/../../nvidia/cublas/lib'
  '-Wl,-rpath,$ORIGIN/../../nvidia/cu13/lib'
)
# Dev builds also search the CUDA directories they were linked against; a wheel must
# not bake them in (it finds the nvidia-*-cu12 / cu13 wheels through $ORIGIN instead).
# Only those directories: glibc serves libcudart.so.{12,13} to the whole process from
# whichever copy loads first, so an older /usr/local/cuda ahead of the pip wheels
# breaks a later `import torch`.
host_rpath() {
  [[ "$WHEEL" == 1 ]] || LIB_FLAGS+=("-Wl,-rpath,$1")
}
if [[ -n "${CUDA_NV_ROOT:-}" && -d "$CUDA_NV_ROOT" ]]; then
  if [[ ! -f "$CUDA_NV_ROOT/cuda_runtime/lib/libcudart.so.12" && -f "$CUDA_NV_ROOT/cu13/lib/libcudart.so.13" ]]; then
    CUDA_MAJOR=13
  fi
  for d in \
    "$CUDA_NV_ROOT/cuda_runtime/include" \
    "$CUDA_NV_ROOT/cuda_nvrtc/include" \
    "$CUDA_NV_ROOT/cublas/include" \
    "$CUDA_NV_ROOT/cudnn/include" \
    "$CUDA_NV_ROOT/cuda_nvcc/include" \
    "$CUDA_NV_ROOT/cuda_cccl/include" \
    "$CUDA_NV_ROOT/cu13/include" \
    "$CUDA_NV_ROOT/cu13/include/cccl"; do
    [[ -d "$d" ]] && INC_FLAGS+=("-I$d")
  done
  for d in \
    "$CUDA_NV_ROOT/cuda_runtime/lib" \
    "$CUDA_NV_ROOT/cuda_nvrtc/lib" \
    "$CUDA_NV_ROOT/cublas/lib" \
    "$CUDA_NV_ROOT/cu13/lib"; do
    if [[ -d "$d" ]]; then LIB_FLAGS+=("-L$d"); host_rpath "$d"; fi
  done
elif [[ -d "/usr/local/cuda/include" ]]; then
  if [[ ! -f "/usr/local/cuda/lib64/libcudart.so.12" && -f "/usr/local/cuda/lib64/libcudart.so.13" ]]; then
    CUDA_MAJOR=13
  fi
  INC_FLAGS+=("-I/usr/local/cuda/include")
  [[ -d "/usr/local/cuda/include/cccl" ]] && INC_FLAGS+=("-I/usr/local/cuda/include/cccl")
  LIB_FLAGS+=("-L/usr/local/cuda/lib64")
  host_rpath /usr/local/cuda/lib64
else
  echo "ERROR: Could not locate CUDA headers/libs. Set CUDA_NV_ROOT or install $SCRIPT_DIR/requirements.txt." >&2
  exit 1
fi

if [[ -d "/usr/lib/x86_64-linux-gnu" ]]; then
  LIB_FLAGS+=("-L/usr/lib/x86_64-linux-gnu")
fi

COMMON_FLAGS=(
  -O3
  -std=c++17
  -fPIC
  -Wall
  -Wextra
  -Wno-unused-parameter
  -Wno-unused-function
  "${INC_FLAGS[@]}"
  "${FEATURE_FLAGS[@]}"
)
OBJ_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tf-cuda-build.XXXXXX")"
trap 'rm -rf "$OBJ_DIR"' EXIT

# The driver belongs to the runtime host. Record its SONAME even on a
# driverless build host. This empty link input never ships or defines CUDA
# functions. The loader must resolve those from the real driver at run time.
DRIVER="$OBJ_DIR/driver.so"
g++ -shared -nostdlib -x c++ /dev/null -Wl,-soname,libcuda.so.1 -o "$DRIVER"

LINK_LIBS=(
  "${LIB_FLAGS[@]}"
  "-l:libcudart.so.${CUDA_MAJOR}"
  "-l:libnvrtc.so.${CUDA_MAJOR}"
  "-l:libcublasLt.so.${CUDA_MAJOR}"
  -Wl,--push-state,--no-as-needed "$DRIVER" -Wl,--pop-state
  -ldl
)

# Precompile the single shared tf_cuda_core.cpp object once for all engines!
CORE_OBJ="$OBJ_DIR/tf_cuda_core.o"
g++ "${COMMON_FLAGS[@]}" -c "$CORE_DIR/tf_cuda_core.cpp" -o "$CORE_OBJ"

build_one() {
  local name="$1"
  local src="$ENGINES_DIR/$name/tf_${name}_engine.cpp"
  local out="$OUT_DIR/libtf_${name}_cuda.so"
  if [[ ! -f "$src" ]]; then
    echo "ERROR: Missing engine source: $src" >&2
    return 1
  fi
  g++ "${COMMON_FLAGS[@]}" -shared \
    "$CORE_OBJ" "$src" "${LINK_LIBS[@]}" \
    -o "$out"
  local sz
  sz="$(stat -c%s "$out" 2>/dev/null || stat -f%z "$out")"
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

echo "Building ${#TARGETS[@]} bare-CUDA engine(s) with shared tf_cuda_core (jobs=$JOBS)..."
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
  echo "Build FAILED. A missing header comes from a package in $SCRIPT_DIR/requirements.txt." >&2
  exit 1
fi
echo "All requested bare-CUDA targets built cleanly."
