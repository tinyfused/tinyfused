# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for Bare-CUDA SD UNet (SD1.5/SDXL/ControlNet) & VAE."""

from __future__ import annotations

import ctypes
import pathlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.unet_sd import (
    UNET_SD_METHODS,
    bind_unet_sd_lib,
    check_unet_sd_create,
    init_unet_sd_meta,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import validate_tfw

from .. import _dropin
from .._dropin import torch_module

# The capsule keeps only the address of its name.
_DLPACK = b"dltensor"
_new_capsule = ctypes.pythonapi.PyCapsule_New
_new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_new_capsule.restype = ctypes.py_object

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "unet_sd", lambda lib: bind_unet_sd_lib(lib, cuda=True), lib_path
    )


@attach_methods(UNET_SD_METHODS, destroy_fn="tf_unet_sd_destroy", context_manager=False)
class BareCudaUnetSd(NativeCalls):
    """Unified Bare-CUDA SD 1.5 / SDXL / ControlNet UNet & VAE Decoder engine."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_unet_sd_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_unet_sd_create(
            self._lib, self._lib.tf_unet_sd_create(None, str(path).encode())
        )

    @property
    def has_device_forward(self) -> bool:
        return getattr(self._lib, "tf_unet_sd_forward_device", None) is not None

    @native_call
    def vram_mb(self) -> float:
        fn = getattr(self._lib, "tf_unet_sd_get_vram_bytes", None)
        if fn is None or not getattr(self, "_handle", None):
            return 0.0
        return float(fn(self._handle)) / (1024.0 * 1024.0)

    @native_call
    def weight(self, name: str, shape: Sequence[int]) -> Any | None:
        """FP16 weights of the pack as a PyTorch tensor that reads the memory of the engine."""
        fn = getattr(self._lib, "tf_unet_sd_weight", None)
        offset = self._meta["tensors"].get(name)
        if fn is None or offset is None:
            return None
        tensor = fn(
            self._handle, offset, len(shape), (ctypes.c_int64 * len(shape))(*shape)
        )
        if not tensor:
            return None
        return torch_module().utils.dlpack.from_dlpack(
            _new_capsule(tensor, _DLPACK, None)
        )

    @native_call
    def forward_unet_device(
        self,
        sample_nchw: Any,
        timesteps_f32: Any,
        encoder_hidden_states: Any,
        add_emb: Any | None = None,
        ctrl_down: Sequence[Any] | None = None,
        ctrl_mid: Any | None = None,
        *,
        stream: Any | None = None,
    ) -> Any:
        """Run UNet on contiguous CUDA NCHW FP16/FP32 tensors; returns matching NCHW CUDA tensor."""
        torch = torch_module()
        fwd = getattr(self._lib, "tf_unet_sd_forward_device", None)
        if fwd is None:
            raise RuntimeError("unet_sd library does not support device forward")
        x = sample_nchw.contiguous()
        is_f16 = 1 if x.dtype == torch.float16 else 0
        if (
            x.dtype not in (torch.float16, torch.float32)
            or not x.is_cuda
            or x.ndim != 4
        ):
            raise ValueError("sample_nchw must be CUDA FP16/FP32 [B, C, H, W]")
        B, _, H, W = x.shape
        ts = timesteps_f32.to(device=x.device, dtype=torch.float32).contiguous().view(B)
        ctx = encoder_hidden_states.to(device=x.device, dtype=x.dtype).contiguous()
        S_ctx = int(ctx.shape[1])
        ae = (
            add_emb.to(device=x.device, dtype=x.dtype).contiguous()
            if add_emb is not None
            else None
        )
        cm = (
            ctrl_mid.to(device=x.device, dtype=x.dtype).contiguous()
            if ctrl_mid is not None
            else None
        )
        cd_keep: list[Any] = []
        cd_arr = None
        if ctrl_down:
            cd_keep = [
                t.to(device=x.device, dtype=x.dtype).contiguous() for t in ctrl_down
            ]
            cd_arr = (ctypes.c_size_t * len(cd_keep))(*(t.data_ptr() for t in cd_keep))
        if stream is None:
            stream = torch.cuda.current_stream(x.device)
        with torch.cuda.stream(stream):
            out = torch.empty((B, self.out_c, H, W), device=x.device, dtype=x.dtype)
        ms = ctypes.c_double(0.0)
        rc = fwd(
            self._handle,
            x.data_ptr(),
            is_f16,
            ts.data_ptr(),
            ctx.data_ptr(),
            ae.data_ptr() if ae is not None else 0,
            cd_arr,
            len(cd_keep),
            cm.data_ptr() if cm is not None else 0,
            B,
            H,
            W,
            S_ctx,
            out.data_ptr(),
            stream.cuda_stream,
            ctypes.byref(ms),
        )
        if rc != 0:
            err = self._lib.tf_unet_sd_last_error()
            raise RuntimeError(
                f"tf_unet_sd_forward_device failed: {err.decode() if err else rc}"
            )
        self.last_ms = float(ms.value)
        return out

    @native_call
    def decode_vae_device(self, latents_nchw: Any, *, stream: Any | None = None) -> Any:
        """Decode contiguous CUDA NCHW FP16/FP32 latents; returns matching NCHW CUDA tensor."""
        torch = torch_module()
        fwd = getattr(self._lib, "tf_unet_sd_vae_decode_device", None)
        if fwd is None:
            raise RuntimeError("unet_sd library does not support device VAE decode")
        z = latents_nchw.contiguous()
        is_f16 = 1 if z.dtype == torch.float16 else 0
        if (
            z.dtype not in (torch.float16, torch.float32)
            or not z.is_cuda
            or z.ndim != 4
        ):
            raise ValueError("latents_nchw must be CUDA FP16/FP32 [B, C, H, W]")
        B, _, H, W = z.shape
        ups = sum(int(s.get("has_up", 0)) for s in self.config["stages"])
        scale = 1 << ups
        if stream is None:
            stream = torch.cuda.current_stream(z.device)
        with torch.cuda.stream(stream):
            out = torch.empty(
                (B, self.out_c, H * scale, W * scale), device=z.device, dtype=z.dtype
            )
        ms = ctypes.c_double(0.0)
        rc = fwd(
            self._handle,
            z.data_ptr(),
            is_f16,
            B,
            H,
            W,
            out.data_ptr(),
            stream.cuda_stream,
            ctypes.byref(ms),
        )
        if rc != 0:
            err = self._lib.tf_unet_sd_last_error()
            raise RuntimeError(
                f"tf_unet_sd_vae_decode_device failed: {err.decode() if err else rc}"
            )
        self.last_ms = float(ms.value)
        return out


__all__ = ["BareCudaUnetSd", "install", "uninstall"]

_patches = _dropin.ModelPatches("unet_sd")


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Accelerate diffusers UNet2DConditionModel and AutoencoderKL.decode on CUDA."""
    from tinyfused_runtime._unet_sd import install_unet_sd

    return install_unet_sd(_patches, _dropin, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore upstream diffusers loaders and patched models."""
    _patches.uninstall()
