# SPDX-License-Identifier: MIT
"""Compile a CUDA source file for the current device and keep its kernel.

PyTorch has a compiler for this, but it requires a CUDA toolkit on the
machine. The NVRTC library that PyTorch installs is enough.
"""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import Any

from ._models import UNCOMPARED
from ._native_hooks import distribution_version

# Kernels include this as "bf16.h". Like PyTorch, it rounds with integers on
# GPUs before sm_80, which have no instruction for the conversion.
# round_to_even has the arithmetic of round_to_nearest_even in PyTorch 2.14.1,
# c10/util/BFloat16.h, BSD-3-Clause.
_BF16 = b"""
using U16 = unsigned short;
__device__ inline float unpack(U16 v) { return __uint_as_float(unsigned(v) << 16); }
__device__ inline U16 round_to_even(float v) {
    const unsigned bits = __float_as_uint(v);
    return isnan(v) ? 0x7FC0 : (bits + ((bits >> 16) & 1) + 0x7FFF) >> 16;
}
__device__ inline U16 pack(float v) {
#if __CUDA_ARCH__ >= 800
    U16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    return round_to_even(v);
#endif
}
"""

_logger = logging.getLogger("tinyfused")
# The version that was measured. PyTorch itself accepts a range.
_BINDINGS = "12.9.7"
# A launch has at most this many blocks in Y and in Z.
GRID = 65_535
# Path, name and device of every kernel that could not be built. An entry stays
# until the process ends: a model that switches between the kernel and the
# original during a run is harder to understand than one that stays slow.
_FAILED: set[tuple[Path, str, int]] = set()


@cache
def _report(found: str | None) -> None:
    _logger.warning(
        "Kernels are tested with cuda-bindings %s, found %s. The originals stay in use.",
        _BINDINGS,
        found or "none",
    )


# One card of each generation that we have. The registered comparisons of the blocks
# that name this list have passed on all of them.
COMPARED = "NVIDIA GeForce RTX 3090", "NVIDIA A10G", "Tesla T4"


def report_uncompared(block: str, found: str, compared: tuple[str, ...]) -> None:
    """Note a GPU without a comparison for ``status()``, and log it once."""
    if found in compared or UNCOMPARED.get(block) == found:
        return
    UNCOMPARED[block] = found
    _logger.warning(
        "%s runs on %s, but has been compared with the original only on %s.",
        block,
        found,
        " and ".join(compared),
    )


@cache
def _report_old(block: str, found: str, has: str, needs: str) -> None:
    _logger.warning(
        "%s needs a GPU with compute capability %s or later. %s has %s, so the "
        "original stays in use.",
        block,
        needs,
        found,
        has,
    )


def capable_card(
    block: str,
    cuda: Any,
    device: Any,
    *compared: str,
    least: tuple[int, int] = (7, 5),
) -> bool:
    """Admit a GPU by its compute capability, not by its name.

    ``compared`` names the cards on which the registered comparison of the block has
    passed. On another one the block runs too, but the log and ``status()`` say so.
    This is for kernels whose arithmetic every card of ``least`` or later has. Where
    the driver or a library picks an algorithm by card and the result must have the
    same bits, the block has to compare a first call with the original as well.
    """
    found, capability = cuda.get_device_name(device), cuda.get_device_capability(device)
    if capability < least:
        _report_old(block, found, *(f"{a}.{b}" for a, b in (capability, least)))
        return False
    report_uncompared(block, found, compared)
    return True


@cache
def _report_build(library: str, found: str, tested: tuple[str, ...]) -> None:
    if found == "0.0.0":  # what distribution_version gives for a missing library
        _logger.warning(
            "%s is not installed (tested: %s), so the original stays in use.",
            library,
            ", ".join(tested),
        )
        return
    _logger.warning(
        "untested upstream version: %s %s (tested: %s), so the original stays in use.",
        library,
        found,
        ", ".join(tested),
    )


def is_tested_build(library: str, found: str, *tested: str) -> bool:
    """Check the build of a library, and say once which ones the kernels accept."""
    # The version object of PyTorch parses both sides for every comparison. Blocks ask
    # several times in each call, and plain text is no less strict.
    found = str(found)
    if found not in tested:
        _report_build(library, found, tested)
    return found in tested


def available(torch: Any) -> bool:
    """Check for the tested build without initializing CUDA at import time."""
    if torch is None or not is_tested_build("torch", torch.__version__, "2.14.1+cu126"):
        return False
    found = distribution_version("cuda-bindings")
    if found != _BINDINGS:
        _report(found)
    return found == _BINDINGS


def _check(result: tuple[Any, ...]) -> Any:
    status, *values = result
    if status.value:
        raise RuntimeError(f"NVRTC failed ({status})")
    return values[0] if values else None


def _compile(source: bytes, architecture: str, defines: tuple[str, ...] = ()) -> bytes:
    from cuda.bindings import nvrtc

    headers = [_BF16], [b"bf16.h"]
    program = _check(nvrtc.nvrtcCreateProgram(source, b"kernel.cu", 1, *headers))
    try:
        options = [f"--gpu-architecture={architecture}".encode()]
        options += [f"--define-macro={define}".encode() for define in defines]
        _check(nvrtc.nvrtcCompileProgram(program, len(options), options))
        binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, binary))
        return bytes(binary)
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))


@cache
def _load(path: Path, name: str, device: int, defines: tuple[str, ...]) -> Any:
    # A loaded module belongs to the context of one device.
    import torch
    from torch.cuda._utils import _cuda_load_module

    chip = torch.cuda.get_device_properties(device)
    binary = _compile(path.read_bytes(), f"sm_{chip.major}{chip.minor}", defines)
    return getattr(_cuda_load_module(binary), name)


def kernel(path: Path, name: str, *defines: str) -> Any:
    """Return the kernel for the current device, compiled once for each set of macros.

    ``defines`` are macros for the compiler, such as ``"WIDTH=512"``.

    Load and launch it from the calling thread. CUDA has no current context in
    a new thread until something binds one, and asking PyTorch for the device
    does not. If another library has made its own context current, it is no longer
    current after this call.
    """
    import torch

    device = torch.cuda.current_device()
    torch.cuda.set_device(device)
    return _load(path, name, device, defines)


def failed(path: Path, name: str) -> bool:
    """Tell whether the kernel could not be built for the current device."""
    if not _FAILED:
        return False
    import torch

    return (path, name, torch.cuda.current_device()) in _FAILED


def can_launch(path: Path, name: str) -> bool:
    """Build the kernel before a call commits to it.

    A failure is logged once and remembered until the process ends, and the
    caller then keeps the original function.
    """
    if failed(path, name):
        return False
    try:
        kernel(path, name)
    except Exception as error:  # noqa: BLE001
        import torch

        _FAILED.add((path, name, torch.cuda.current_device()))
        _logger.warning(
            "Could not build %s, this process uses the original: %r", name, error
        )
        return False
    return True
