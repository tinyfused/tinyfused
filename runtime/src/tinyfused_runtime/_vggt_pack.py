# SPDX-License-Identifier: MIT
"""Pack VGGT depth, point and camera weights for the native GPU engines."""

from __future__ import annotations

import argparse
import fcntl
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from ._vggt_layout import (
    DEFAULT_CONFIG,
    SYNTHETIC_CONFIG,
    _config,
    _tensors,
    synthetic_state_dict,
)

MODEL_ID = "facebook/VGGT-1B-Commercial"
PACKER_FORMAT = "tfw_vggt"
VERSION = 1
# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"

# The gated commercial checkpoint is distributed under the VGGT license and
# Acceptable Use Policy, which prohibits military uses. Access is handled by the Hub.
MODEL_ALLOWLIST = {
    MODEL_ID: "https://huggingface.co/facebook/VGGT-1B-Commercial/blob/main/LICENSE",
}

_FILES = ("model.safetensors", "vggt_1B_commercial.pt", "model.pt", "pytorch_model.bin")


def _checkpoint(source: str | Path) -> tuple[Path, str]:
    candidate = Path(source).expanduser()
    if candidate.is_file():
        return candidate, "local"
    if candidate.is_dir():
        for name in _FILES:
            checkpoint = candidate / name
            if checkpoint.is_file():
                return checkpoint, "local"
        raise FileNotFoundError(f"No supported VGGT checkpoint found in {candidate}")
    if str(source) not in MODEL_ALLOWLIST:
        raise FileNotFoundError(f"Expected a local VGGT checkpoint or {MODEL_ID}")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(str(source), "model.safetensors")), str(source)


def _canonical(value: object) -> str:
    """Compare JSON values independently of key order and Python tuple storage."""
    return json.dumps(value, sort_keys=True)


def _metadata(
    config: dict[str, Any], signature: str, model_id: str
) -> dict[str, object]:
    return {
        "format": PACKER_FORMAT,
        "version": VERSION,
        "model_id": model_id,
        "config": config,
        "source_signature": signature,
    }


def _license_fields(model_id: str) -> dict[str, str]:
    if model_id not in MODEL_ALLOWLIST:
        return {}
    return {"license": "vggt-aup-license", "license_url": MODEL_ALLOWLIST[model_id]}


class VggtPacker:
    """Bind the VGGT file format to the installed backend's TFW reader and writer."""

    def __init__(self, tfw: ModuleType) -> None:
        self._tfw = tfw

    def _reusable(
        self, path: Path, config: dict[str, Any], sig: str, model_id: str
    ) -> bool:
        try:
            meta: dict[str, object] = self._tfw.validate_tfw(path)
        except (OSError, ValueError):
            return False
        expected = {**_metadata(config, sig, model_id), **_license_fields(model_id)}
        keys = expected.keys() | {"license", "license_url"}
        actual = {k: meta[k] for k in keys if k in meta}
        # JSON normalizes config tuples to arrays and distinguishes true from 1.
        return _canonical(actual) == _canonical(expected)

    def _write(
        self,
        path: Path,
        c: dict[str, Any],
        take: Callable[[str], Any],
        signature: str,
        model_id: str,
    ) -> Path:
        tensors = {}
        with self._tfw.atomic_tfw_output(path) as output:
            for spec in _tensors(c):
                array = np.ascontiguousarray(spec.convert(take(spec.name)))
                offset = self._tfw.align_up(output.tell(), self._tfw.TFW_TENSOR_ALIGN)
                output.write(bytes(offset - output.tell()))
                output.write(array.data.cast("B"))
                tensors[spec.name] = {
                    "offset": offset,
                    "shape": list(spec.shape),
                    "dtype": spec.dtype,
                    "nbytes": array.nbytes,
                }
            total = self._tfw.align_up(output.tell(), self._tfw.TFW_PAGE_ALIGN)
            output.write(bytes(total - output.tell()))
        manifest = {
            **_metadata(c, signature, model_id),
            **_license_fields(model_id),
            "total_bytes": total,
            "tensors": tensors,
            "offsets": {name: entry["offset"] for name, entry in tensors.items()},
        }
        self._tfw.atomic_write_text(
            self._tfw.tfw_sidecar_path(path), json.dumps(manifest, indent=2)
        )
        return path

    def _read_and_pack(
        self, source: Path, path: Path, c: dict[str, Any], sig: str, model_id: str
    ) -> Path:
        if source.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(source, framework="np") as checkpoint:
                keys = set(checkpoint.keys())

                def take(key: str) -> Any:
                    if key not in keys:
                        raise ValueError(f"Missing VGGT checkpoint tensor {key}")
                    return checkpoint.get_tensor(key)

                return self._write(path, c, take, sig, model_id)
        if source.suffix not in (".pt", ".pth", ".bin"):
            raise ValueError("Expected a VGGT safetensors or PyTorch zip checkpoint")
        with self._tfw.TorchZip(source) as checkpoint:
            state = checkpoint.load()
            if isinstance(state, Mapping):
                state = state.get("state_dict", state)
            if not isinstance(state, Mapping):
                raise ValueError("Expected a VGGT PyTorch state dict")  # noqa: TRY004 - malformed file contents

            def take_torch(key: str) -> Any:
                if key not in state:
                    raise ValueError(f"Missing VGGT checkpoint tensor {key}")
                return checkpoint.array(state[key])

            return self._write(path, c, take_torch, sig, model_id)

    def pack_vggt_weights(
        self,
        source: str | Path = MODEL_ID,
        tfw_path: str | Path | None = None,
        *,
        config: Mapping[str, Any] | None = None,
        force: bool,
    ) -> Path:
        """Convert a local or allowlisted VGGT checkpoint to fp16 matrices and fp32 vectors."""
        src, model_id = _checkpoint(source)
        c = _config(DEFAULT_CONFIG, config)
        path = Path(tfw_path or self._tfw.default_cache_dir("vggt") / "vggt.tfw")
        if src.resolve() in (
            path.resolve(),
            self._tfw.tfw_sidecar_path(path).resolve(),
        ):
            raise ValueError("VGGT checkpoint and output paths must differ")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(path.suffix + ".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stat = src.stat()
            key = (
                PACK_VERSION,
                c,
                model_id,
                stat.st_dev,
                stat.st_ino,
                stat.st_ctime_ns,
            )
            sig = self._tfw.source_signature(src, version=_canonical(key))
            if not force and self._reusable(path, c, sig, model_id):
                return path
            return self._read_and_pack(src, path, c, sig, model_id)

    def pack_synthetic_vggt_weights(
        self,
        tfw_path: str | Path,
        *,
        seed: int,
        config: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write deterministic weights for small multi-view reconstruction tests."""
        c = _config(SYNTHETIC_CONFIG, config)
        path = Path(tfw_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = synthetic_state_dict(seed, config)
        with path.with_suffix(path.suffix + ".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._write(
                path, c, state.__getitem__, f"synthetic:{VERSION}:{seed}", "synthetic"
            )

    def main(self) -> None:
        """Run the standalone VGGT packer."""
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--source", default=MODEL_ID)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--synthetic", action="store_true")
        parser.add_argument("--seed", type=int, default=0)
        args = parser.parse_args()
        path = (
            self.pack_synthetic_vggt_weights(args.output, seed=args.seed)
            if args.synthetic
            else self.pack_vggt_weights(args.source, args.output, force=False)
        )
        print(path)
