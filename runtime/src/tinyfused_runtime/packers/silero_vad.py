# SPDX-License-Identifier: MIT
"""Pack local Silero VAD v5 checkpoints into portable FP32 GPU weights."""

from __future__ import annotations

import argparse
import fcntl
import os
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    source_signature,
    tfw_sidecar_path,
)

from . import _onnx_pb

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "silero-vad-1"

PACKER_FORMAT = "tfw_silero_vad"
MODEL_ID = "silero_vad_v5"
SAMPLE_RATES = (16000, 8000)
_VERSION = 1
_BASIS = "stft.forward_basis_buffer"


def _onnx_state(path: Path) -> dict[str, Any]:
    def tensors(graph: Any) -> Any:
        yield from graph.initializer.items()
        for node in graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == _onnx_pb.TENSOR:
                        yield node.output[0], attr.value
            for attr in node.attribute:
                if attr.type == _onnx_pb.GRAPH:
                    yield from tensors(attr.value)
                elif attr.type == _onnx_pb.GRAPHS:
                    for nested in attr.value:
                        yield from tensors(nested)

    # v5 stores the two banks in If branches, with the original parameter names
    # prefixed by the branch name. Include the branch initializers as well as Constants.
    return dict(tensors(_onnx_pb.load_graph(path)))


def _read_checkpoint(source: Any) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        state = source
    elif hasattr(source, "state_dict"):
        state = source.state_dict()
    else:
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".onnx":
            return _onnx_state(path)
        if suffix == ".safetensors":
            from safetensors.numpy import load_file  # type: ignore[import-not-found]

            return cast(Mapping[str, Any], load_file(os.fspath(path)))
        import torch  # type: ignore[import-not-found]

        scripted = suffix in {".jit", ".torchscript"}
        if not scripted and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                scripted = any(
                    name.endswith("/constants.pkl") for name in archive.namelist()
                )
        # TorchScript is executable. Only use this for a trusted local checkpoint.
        if scripted:
            state = torch.jit.load(os.fspath(path), map_location="cpu").state_dict()
        else:
            state = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            nested = state.get(key)
            if isinstance(nested, Mapping):
                return nested
        return state
    raise ValueError("Expected a Silero VAD state_dict")


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype="<f4")


def _banks(
    state: Mapping[str, Any], sampling_rate: int | None
) -> dict[int, dict[str, Any]]:
    banks = {}
    for key in state:
        if not isinstance(key, str) or not key.endswith(_BASIS):
            continue
        basis = _array(state[key])
        fft = basis.shape[-1] if basis.ndim else 0
        rate = {256: 16000, 128: 8000}.get(fft)
        if rate is None:
            raise ValueError(f"Unsupported STFT basis shape {basis.shape}")
        if sampling_rate is not None and rate != sampling_rate:
            continue
        if rate in banks:
            raise ValueError(f"Multiple Silero VAD weight banks for {rate} Hz")
        prefix = key[: -len(_BASIS)]
        banks[rate] = {
            name[len(prefix) :]: value
            for name, value in state.items()
            if isinstance(name, str) and name.startswith(prefix)
        }
    if not banks:
        raise ValueError("No matching Silero VAD v5 STFT basis in checkpoint")
    return banks


def _pack_bank(
    state: Mapping[str, Any], rate: int
) -> tuple[int, dict[str, np.ndarray]]:
    fft = 256 if rate == 16000 else 128
    bins = fft // 2 + 1
    packed = {}

    def take(names: tuple[str, ...], *shapes: tuple[int, ...]) -> np.ndarray:
        for key in names:
            if key in state:
                arr = _array(state[key])
                if arr.shape not in shapes or not np.isfinite(arr).all():
                    raise ValueError(
                        f"Invalid Silero VAD tensor {key} with shape {arr.shape}"
                    )
                return arr
        raise ValueError(f"Missing Silero VAD tensor {names[0]}")

    basis = take((_BASIS,), (2 * bins, 1, fft), (2 * bins, fft))
    packed["stft"] = basis.reshape(2, bins, fft).transpose(2, 0, 1)
    channels = (bins, 128, 64, 64, 128)
    for layer, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
        prefix = f"encoder.{layer}"
        for part, shape in (("weight", (outputs, inputs, 3)), ("bias", (outputs,))):
            arr = take(
                (
                    f"{prefix}.reparam_conv.{part}",
                    f"{prefix}.conv.{part}",
                    f"{prefix}.{part}",
                ),
                shape,
            )
            packed[f"conv.{layer}.{part}"] = (
                arr.transpose(2, 1, 0) if part == "weight" else arr
            )

    rnn = "decoder.rnn."
    lstm_layers = (
        2
        if any(
            f"{rnn}{part}_l1" in state
            for part in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
        )
        else 1
    )
    if any(
        key.startswith(rnn) and (key.endswith("_reverse") or key.endswith("_l2"))
        for key in state
    ):
        raise ValueError("Silero VAD supports one or two unidirectional LSTM layers")
    for layer in range(lstm_layers):

        def names(part: str) -> tuple[str, ...]:
            indexed = f"{rnn}{part}_l{layer}"
            return (indexed,) if layer else (indexed, rnn + part)

        wi = take(names("weight_ih"), (512, 128))
        wh = take(names("weight_hh"), (512, 128))
        bi = take(names("bias_ih"), (512,))
        bh = take(names("bias_hh"), (512,))
        packed[f"lstm.{layer}.weight"] = np.concatenate((wi, wh), axis=1).T.reshape(
            256, 4, 128
        )
        packed[f"lstm.{layer}.bias"] = (bi + bh).reshape(4, 128)

    for part, shapes in (
        ("weight", ((1, 128, 1), (1, 128), (128,))),
        ("bias", ((1,),)),
    ):
        packed[f"head.{part}"] = take(
            tuple(
                f"{name}.{part}" for name in ("decoder.decoder.2", "decoder.2", "head")
            ),
            *shapes,
        ).reshape(-1)
    return lstm_layers, packed


def _write(
    output: Path, banks: Mapping[int, dict[str, Any]], signature: str | None
) -> Path:
    metadata: dict[str, Any] = {
        "format": PACKER_FORMAT,
        "version": _VERSION,
        "model_id": MODEL_ID,
        "models": {},
        "tensors": {},
    }
    if signature is not None:
        metadata["source_signature"] = signature
    prepared = {rate: _pack_bank(state, rate) for rate, state in sorted(banks.items())}
    writer = TfwWriter(output)
    try:
        for rate, (layers, tensors) in prepared.items():
            metadata["models"][str(rate)] = {"lstm_layers": layers}
            for suffix, value in tensors.items():
                name = f"{rate}.{suffix}"
                arr = np.ascontiguousarray(value, dtype="<f4")
                if not np.isfinite(arr).all():
                    raise ValueError(f"Nonfinite packed Silero VAD tensor {name}")
                metadata["tensors"][name] = {
                    "offset": writer.write_tensor(name, arr),
                    "nbytes": arr.nbytes,
                    "shape": list(arr.shape),
                    "dtype": arr.dtype.str,
                }
    except BaseException as exc:
        writer._out.__exit__(type(exc), exc, exc.__traceback__)
        raise
    return writer.finish(metadata)


def pack_silero_vad_weights(
    checkpoint: Any,
    out_tfw_path: str | Path,
    *,
    sampling_rate: int | None = None,
    force: bool = False,
) -> Path:
    """Pack v5 TorchScript, ONNX, or state_dict weights.

    A state_dict can be a mapping, a saved PyTorch/safetensors file, or an object
    with a state_dict method. A rate selects one bank, with both kept by default.
    The original ONNX export uses PyTorch parameter order (input/forget/cell/output).
    """
    if sampling_rate is not None and sampling_rate not in SAMPLE_RATES:
        raise ValueError("Silero VAD supports 16000 Hz and 8000 Hz")
    output = Path(out_tfw_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        signature = None
        if isinstance(checkpoint, (str, os.PathLike)):
            signature = source_signature(
                checkpoint, version=f"{PACK_VERSION}-{sampling_rate}"
            )
            if not force and cache_is_fresh(
                tfw_sidecar_path(output), signature, output
            ):
                return output
        return _write(
            output, _banks(_read_checkpoint(checkpoint), sampling_rate), signature
        )


def synthetic_state_dict(
    *, seed: int = 0, lstm_layers: int = 1
) -> dict[str, np.ndarray]:
    """Build deterministic v5-shaped, untrained weights for both sample rates."""
    if type(lstm_layers) is not int or lstm_layers not in (1, 2):
        raise ValueError("Silero VAD requires one or two LSTM layers")
    rng = np.random.default_rng(seed)
    state = {}

    def normal(shape: tuple[int, ...], scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype("<f4")

    for rate, prefix in ((16000, "_model."), (8000, "_model_8k.")):
        fft = rate * 16 // 1000
        bins = fft // 2 + 1
        angle = -2 * np.pi * np.arange(bins)[:, None] * np.arange(fft) / fft
        window = np.hanning(fft + 1)[:-1]
        state[prefix + _BASIS] = (
            np.concatenate((np.cos(angle), np.sin(angle)))[:, None, :] * window
        ).astype("<f4")
        channels = (bins, 128, 64, 64, 128)
        for layer, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
            stem = f"{prefix}encoder.{layer}.reparam_conv"
            state[stem + ".weight"] = normal(
                (outputs, inputs, 3), 0.6 / np.sqrt(inputs)
            )
            state[stem + ".bias"] = normal((outputs,), 0.06)
        for layer in range(lstm_layers):
            for part in ("ih", "hh"):
                stem = f"{prefix}decoder.rnn."
                state[f"{stem}weight_{part}_l{layer}"] = normal((512, 128), 0.075)
                state[f"{stem}bias_{part}_l{layer}"] = normal((512,), 0.1)
        state[prefix + "decoder.decoder.2.weight"] = normal((1, 128, 1), 0.35)
        state[prefix + "decoder.decoder.2.bias"] = normal((1,), 0.2)
    return state


def build_synthetic_weights(
    out_tfw_path: str | Path, *, seed: int = 0, lstm_layers: int = 1
) -> Path:
    return pack_silero_vad_weights(
        synthetic_state_dict(seed=seed, lstm_layers=lstm_layers), out_tfw_path
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("-o", "--out", required=True, type=Path)
    parser.add_argument("--sampling-rate", type=int, choices=SAMPLE_RATES)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lstm-layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.synthetic == (args.checkpoint is not None):
        parser.error("Provide a checkpoint or use --synthetic")
    source = (
        synthetic_state_dict(seed=args.seed, lstm_layers=args.lstm_layers)
        if args.synthetic
        else args.checkpoint
    )
    print(
        pack_silero_vad_weights(
            source, args.out, sampling_rate=args.sampling_rate, force=args.force
        )
    )


if __name__ == "__main__":
    main()
