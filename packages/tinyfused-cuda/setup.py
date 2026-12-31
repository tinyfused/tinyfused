# SPDX-License-Identifier: MIT
"""Custom setuptools build compiling every Bare-CUDA .so engine and bundling .cuh shaders.

- ``sdist`` copies the ``native/`` sources the libraries are built from into
  the archive, so a wheel builds from the sdist outside the repository.
- ``build_py`` compiles and bundles the libraries and shaders on Linux
  x86_64/aarch64 only. On any other host the wheel is pure and carries no
  native code: it still installs, and ``install()`` reports the engines as
  unavailable so callers keep their originals.
- The libraries find the CUDA 12 runtime, NVRTC and cuBLASLt from the
  ``nvidia-*-cu12`` wheels through ``$ORIGIN``-relative RUNPATHs only, and
  the wheel is tagged with the build host's real glibc (no auditwheel step,
  so no older-glibc claim).
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.sdist import sdist as _sdist

PACKAGE_ROOT = Path(__file__).resolve().parent
BACKEND = "cuda"
ENGINES = (
    "parakeet",
    "kokoro",
    "cohere2",
    "piper",
    "whisper",
    "moonshine",
    "sam",
    "birefnet",
    "florence2",
    "vit",
    "chronos2",
    "text_enc",
    "loudkit",
    "ts_forecaster",
    "idefics3_vlm",
    "surya_ocr",
    "qwen35_vlm",
    "nemotron_parse",
    "canary",
    "qwen3_asr",
    "clap",
    "pyannote_diar",
    "phonon_tts",
    "vieneu_tts",
    "zonos3",
    "voxcpm2",
    "kitten_tts",
    "silero_vad",
    "deepfilternet3",
    "htdemucs",
    "rf_detr",
    "super_res",
    "gliner",
    "seq2seq_mt",
    "tabicl",
    "vggt",
    "acestep",
    "turn_detect",
    "vitpose",
    "insightface",
    "wav2vec2",
    "t5bart",
    "asr_ext",
    "ts_fm",
    "cnn",
    "unet_sd",
    "llm_tts",
    "vocoder",
    "sam23",
    "detr_ext",
    "audio_ext",
    "swin_segformer",
    "trellis3d",
)
EMBEDDED_SHADER_ENGINES = frozenset(
    {"kitten_tts", "surya_ocr", "turn_detect", "vitpose", "insightface"}
)
CORE_SHADERS = (
    "tf_cuda_common.cuh",
    "tf_cuda_conv1d.cuh",
    "tf_cuda_winograd.cuh",
    "tf_transformer_dec_cuda.cuh",
    "tf_cuda_wmma.cuh",
    "tf_cuda_lean_gemm.cuh",
    "tf_cnn_core.cuh",
    "tf_causal_lm_core.cuh",
)
EXTRA_ENGINE_SHADERS = (
    ("whisper", "tf_whisper_dec_cuda.cuh"),
    ("voxcpm2", "tf_voxcpm2_audio_cuda.cuh"),
    ("vit", "tf_vit_photo_cuda.cuh"),
    ("cnn", "tf_cnn_mbconv_cuda.cuh"),
    ("t5bart", "tf_t5bart_step.cuh"),
)
# The parts of the repository's native/ tree this distribution is built from.
NATIVE_SUBTREES = ("common", "tf_cuda_core", "cuda")
NATIVE_JUNK = shutil.ignore_patterns(
    "build", "__pycache__", "*.o", "*.so", "*.dylib", "*.cubin"
)
LINUX_ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64"}
LINUX_ARCHES["arm64"] = "aarch64"


def _is_target_host() -> bool:
    return sys.platform.startswith("linux") and (
        platform.machine().lower() in LINUX_ARCHES
    )


def _lib_name(engine: str) -> str:
    return f"libtf_{engine}_cuda.so"


def _locate_native_dir() -> Path:
    candidates = [
        PACKAGE_ROOT.parents[1] / "native",  # repository checkout
        PACKAGE_ROOT / "native",  # unpacked sdist
    ]
    env_dir = os.environ.get("TINYFUSED_NATIVE_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for cand in candidates:
        if (cand / "tf_cuda_core" / "tf_cuda_core.cpp").is_file():
            return cand
    raise RuntimeError(
        "Could not locate native/tf_cuda_core directory. "
        "Set TINYFUSED_NATIVE_DIR or build from the tinyfused repository checkout."
    )


def _provenance() -> ModuleType:
    """Load the package's staleness rules without importing the package."""
    path = PACKAGE_ROOT / "src" / "tinyfused_cuda" / "_provenance.py"
    spec = importlib.util.spec_from_file_location("_tf_provenance", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fresh_prebuilt(native_dir: Path, prebuilt_dir: Path) -> bool:
    """Whether every prebuilt library exists and is newer than its sources."""
    prov = _provenance()
    for eng in ENGINES:
        lib = prebuilt_dir / _lib_name(eng)
        if not lib.is_file():
            return False
        if prov.newer_sources(lib, prov.engine_sources(native_dir, BACKEND, eng)):
            return False
    return True


def _stage_shaders(native_dir: Path, shaders_dir: Path) -> None:
    """Copy the shared core shaders and all external engine .cuh shaders."""
    sources = [native_dir / "tf_cuda_core" / name for name in CORE_SHADERS]
    engines_dir = native_dir / "cuda" / "engines"
    for eng in ENGINES:
        if eng in EMBEDDED_SHADER_ENGINES:
            continue
        cuh = engines_dir / eng / f"tf_{eng}_cuda.cuh"
        cu = engines_dir / eng / f"tf_{eng}.cu"
        sources.append(cuh if cuh.is_file() else cu)
    sources += [engines_dir / eng / name for eng, name in EXTRA_ENGINE_SHADERS]
    for src in sources:
        if not src.is_file():
            raise RuntimeError(f"Missing shader: {src}")
        shutil.copy2(src, shaders_dir / src.name)


def _stage_surya_sources(target_pkg_dir: Path) -> None:
    """Replace checkout adapters with the canonical standalone OCR sources."""
    canonical = PACKAGE_ROOT.parent / "tinyfused-metal" / "src" / "tinyfused_metal"
    for subpackage in ("engines", "packers"):
        relative = Path(subpackage) / "surya_ocr.py"
        target = target_pkg_dir / relative
        if not canonical.is_dir():
            # An unpacked sdist already carries the standalone module; a package staged
            # without tinyfused-metal beside it would ship a broken checkout adapter.
            if "SourceFileLoader" in target.read_text(encoding="utf-8"):
                raise RuntimeError(
                    f"{relative} is a checkout adapter and {canonical} is missing: "
                    "stage the canonical surya_ocr.py sources before building"
                )
            continue
        # Setuptools may have staged the original file using a hard link.
        target.unlink(missing_ok=True)
        shutil.copy2(canonical / relative, target)


def _stage_native_artifacts(target_pkg_dir: Path) -> None:
    if not _is_target_host():
        return
    native_dir = _locate_native_dir()
    libs_dir = target_pkg_dir / "_libs"
    shaders_dir = target_pkg_dir / "_shaders"
    libs_dir.mkdir(parents=True, exist_ok=True)
    shaders_dir.mkdir(parents=True, exist_ok=True)
    _stage_shaders(native_dir, shaders_dir)

    prebuilt_dir = PACKAGE_ROOT / "src" / "tinyfused_cuda" / "_libs"
    skip_build = os.environ.get("TINYFUSED_CUDA_SKIP_BUILD") == "1"
    if skip_build and _fresh_prebuilt(native_dir, prebuilt_dir):
        for eng in ENGINES:
            shutil.copy2(prebuilt_dir / _lib_name(eng), libs_dir / _lib_name(eng))
        return

    build_script = native_dir / "cuda" / "build_all.sh"
    env = os.environ.copy()
    env.setdefault("PYTHON", sys.executable)
    subprocess.run(
        ["bash", str(build_script), "--wheel", "--out-dir", str(libs_dir)],
        check=True,
        env=env,
    )


def _manylinux_tag() -> str:
    """Tag the wheel with the build host's glibc, the oldest it can load on."""
    libc, version = platform.libc_ver()
    if libc != "glibc" or not version:
        raise RuntimeError(f"tinyfused-cuda wheels need a glibc host, found {libc!r}")
    major, minor = version.split(".")[:2]
    return f"manylinux_{major}_{minor}_{LINUX_ARCHES[platform.machine().lower()]}"


class BareCudaDistribution(Distribution):
    """Mark the wheel non-pure on Linux, where it bundles CUDA .so libraries."""

    def has_ext_modules(self) -> bool:
        """Return True on Linux so platform wheel tags are emitted."""
        return _is_target_host()


class BuildPyWithCuda(_build_py):
    """Compile every Bare-CUDA .so engine and bundle .cuh shaders during build_py."""

    def run(self) -> None:
        """Copy Python sources, then compile and stage native CUDA libraries and shaders."""
        super().run()
        target = Path(self.build_lib) / "tinyfused_cuda"
        _stage_surya_sources(target)
        _stage_native_artifacts(target)


class SdistWithNative(_sdist):
    """Ship the native sources so the sdist builds outside the repository."""

    def make_release_tree(self, base_dir: str, files: list[str]) -> None:
        """Copy the native/ subtrees this distribution compiles into the archive."""
        super().make_release_tree(base_dir, files)
        _stage_surya_sources(Path(base_dir) / "src" / "tinyfused_cuda")
        native_dir = _locate_native_dir()
        for sub in NATIVE_SUBTREES:
            shutil.copytree(
                native_dir / sub,
                Path(base_dir) / "native" / sub,
                ignore=NATIVE_JUNK,
                dirs_exist_ok=True,
            )


class BareCudaWheel(_bdist_wheel):
    """Tag py3-none-manylinux_<glibc>_<arch>: the ctypes C ABI is Python-version agnostic."""

    def finalize_options(self) -> None:
        """Mark the wheel non-pure when it bundles native Linux .so engines."""
        super().finalize_options()
        if _is_target_host():
            self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        """Use the build host's real glibc in the platform tag."""
        _py, _abi, plat = super().get_tag()
        if _is_target_host():
            return ("py3", "none", _manylinux_tag())
        return ("py3", "none", plat)


setup(
    distclass=BareCudaDistribution,
    cmdclass={
        "build_py": BuildPyWithCuda,
        "sdist": SdistWithNative,
        "bdist_wheel": BareCudaWheel,
    },
)
