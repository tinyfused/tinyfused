# SPDX-License-Identifier: MIT
"""Custom setuptools build compiling every bare-Metal dylib and bundling .metal shaders.

- ``sdist`` copies the ``native/`` sources the dylibs are built from into the
  archive, so a wheel builds from the sdist outside the repository.
- ``build_py`` compiles and bundles the dylibs and shaders on Apple Silicon
  macOS only. On any other host the wheel is pure and carries no native code:
  it still installs, and ``install()`` reports the engines as unavailable so
  callers keep their originals.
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
BACKEND = "metal"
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
    "tf_metal_common.metal",
    "tf_metal_conv1d.metal",
    "tf_metal_blocks.metal",
    "tf_metal4_gemm.metal",
    "tf_transformer_dec.metal",
    "tf_metal_cnn_core.metal",
    "tf_metal_causal_core.metal",
    "tf_metal_attn.metal",
    "tf_metal_step.metal",
    "tf_metal_relu.metal",
    "tf_metal_query.metal",
)
# The parts of the repository's native/ tree this distribution is built from.
NATIVE_SUBTREES = ("common", "tf_metal_core", "metal")
NATIVE_JUNK = shutil.ignore_patterns(
    "build", "__pycache__", "*.o", "*.so", "*.dylib", "*.metallib"
)


def _is_target_host() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in (
        "arm64",
        "aarch64",
    )


def _lib_name(engine: str) -> str:
    return f"libtf_{engine}_metal.dylib"


def _locate_native_dir() -> Path:
    candidates = [
        PACKAGE_ROOT.parents[1] / "native",  # repository checkout
        PACKAGE_ROOT / "native",  # unpacked sdist
    ]
    env_dir = os.environ.get("TINYFUSED_NATIVE_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for cand in candidates:
        if (cand / "tf_metal_core" / "tf_metal_core.mm").is_file():
            return cand
    raise RuntimeError(
        "Could not locate native/tf_metal_core directory. "
        "Set TINYFUSED_NATIVE_DIR or build from the tinyfused repository checkout."
    )


def _provenance() -> ModuleType:
    """Load the package's staleness rules without importing the package."""
    path = PACKAGE_ROOT / "src" / "tinyfused_metal" / "_provenance.py"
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
    """Copy the shared core shaders and all external engine .metal shaders."""
    sources = [native_dir / "tf_metal_core" / name for name in CORE_SHADERS]
    sources += [
        native_dir / "metal" / "engines" / eng / f"tf_{eng}.metal"
        for eng in ENGINES
        if eng not in EMBEDDED_SHADER_ENGINES
    ]
    for src in sources:
        if not src.is_file():
            raise RuntimeError(f"Missing shader: {src}")
        shutil.copy2(src, shaders_dir / src.name)


def _stage_native_artifacts(target_pkg_dir: Path) -> None:
    if not _is_target_host():
        return
    native_dir = _locate_native_dir()
    libs_dir = target_pkg_dir / "_libs"
    shaders_dir = target_pkg_dir / "_shaders"
    libs_dir.mkdir(parents=True, exist_ok=True)
    shaders_dir.mkdir(parents=True, exist_ok=True)
    _stage_shaders(native_dir, shaders_dir)

    prebuilt_dir = PACKAGE_ROOT / "src" / "tinyfused_metal" / "_libs"
    skip_build = os.environ.get("TINYFUSED_METAL_SKIP_BUILD") == "1"
    if skip_build and _fresh_prebuilt(native_dir, prebuilt_dir):
        for eng in ENGINES:
            shutil.copy2(prebuilt_dir / _lib_name(eng), libs_dir / _lib_name(eng))
        return

    build_script = native_dir / "metal" / "build_all.sh"
    subprocess.run(
        ["bash", str(build_script), "--out-dir", str(libs_dir)],
        check=True,
    )


class BareMetalDistribution(Distribution):
    """Mark the wheel non-pure on Apple Silicon, where it bundles .dylib libraries."""

    def has_ext_modules(self) -> bool:
        """Return True on Apple Silicon so platform wheel tags are emitted."""
        return _is_target_host()


class BuildPyWithMetal(_build_py):
    """Compile every bare-Metal .dylib and bundle .metal shaders during build_py."""

    def run(self) -> None:
        """Copy Python sources, then compile and stage native Metal libraries and shaders."""
        super().run()
        _stage_native_artifacts(Path(self.build_lib) / "tinyfused_metal")


class SdistWithNative(_sdist):
    """Ship the native sources so the sdist builds outside the repository."""

    def make_release_tree(self, base_dir: str, files: list[str]) -> None:
        """Copy the native/ subtrees this distribution compiles into the archive."""
        super().make_release_tree(base_dir, files)
        native_dir = _locate_native_dir()
        for sub in NATIVE_SUBTREES:
            shutil.copytree(
                native_dir / sub,
                Path(base_dir) / "native" / sub,
                ignore=NATIVE_JUNK,
                dirs_exist_ok=True,
            )


class BareMetalWheel(_bdist_wheel):
    """Tag py3-none-macosx_13_0_arm64: the ctypes C ABI is Python-version agnostic."""

    def finalize_options(self) -> None:
        """Mark the wheel non-pure when it bundles native macOS dylibs."""
        super().finalize_options()
        if _is_target_host():
            self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        """Match the dylibs' deployment target (-mmacosx-version-min=13.0)."""
        _py, _abi, plat = super().get_tag()
        if _is_target_host():
            return ("py3", "none", "macosx_13_0_arm64")
        return ("py3", "none", plat)


setup(
    distclass=BareMetalDistribution,
    cmdclass={
        "build_py": BuildPyWithMetal,
        "sdist": SdistWithNative,
        "bdist_wheel": BareMetalWheel,
    },
)
