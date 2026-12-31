# SPDX-License-Identifier: MIT
"""Pack the three Apache-2.0 KittenML acoustic checkpoints without PyTorch."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import shutil
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import numpy as np  # type: ignore[import-not-found]

from .phonon_tts import SafetensorsFile
from ._tfw import (
    TfwWriter,
    atomic_output,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tfw_kitten_tts"

FORMAT = "tfw_kitten_tts"
_LAYOUT = "time-major"
SAMPLE_RATE = 24_000
STYLE_WIDTH = 256
VOCAB_SIZE = 178
MAX_TOKENS = 512

# These snapshots are the releases whose model cards declare Apache-2.0.
_REPOSITORIES = {
    "mini": "8e89ae2a718ee4bb893c67d67657e520e6112faf",
    "nano": "0843ae614780b04e4260c91b601e374c4b81250d",
    "pico": "a5632deac7d92f6178db814d933eba746a97f2dc",
}
_MODEL_IDS = {f"KittenML/kitten-tts-2-{family}": family for family in _REPOSITORIES}
_WEIGHT_SHA256 = {
    "mini": {
        "all": "b4cbca44add074c66bf0d36e335c55d0a213cd3e69200856617d0d7ed8e1e23e",
    },
    "nano": {
        "de": "1d428be4048442294dd71e293e866a7f53dbb1c5a97d1bbca20bc72f2767387e",
        "en": "fbc62944a26767ac019fddd5cd1eda54005c6c5c1ab6e6cd7ece61b567d8c0a7",
        "es": "619c7f6f2c99e957954d70d8d2cfa365fed853797c7bbcf118234055b32bb0c3",
        "fr": "222abfd2c8dbdd757c58baf35f2648e36029a47693bf70d3c8d165124d08869b",
        "hi": "67a005eae248fb94fdcb095ed03006da57651de0d40e6b6811549e3f7be7a746",
        "it": "7b0d41f6890c0e5ec35a99cedfee1956cb7d642afebcb1cb8488d11b20d452f5",
        "pt": "21e114b0788d9c4b8640e0f3c1b32f39315c98d2a94247ae5b131750891c8e4c",
        "ru": "75e98004e18cd78c5b6d791dc2e40a8893881e07bc3d622ed2c3d47894b62b79",
    },
    "pico": {
        "de": "f4d760d4a9a419847ef364a8add13b1136fb27cd6183ecf6430e456c8c6de748",
        "en": "b3bf0e1381ad0642fc294ccdd8de13009452695571b648b3d30d265a6bcfd5d5",
        "es": "da50b6a13bdc3180090681eabb3a971887f6158f9207211921cca3be0d0aacdf",
        "fr": "c33ef596048565d58f76e433894967d68d6af8c2c37d5217fdc2dc4f2f140818",
        "hi": "12430055ddb48c754d534075151cda31fbac5cb3c7c3b9887ad51c8d2ef2fadf",
        "it": "0f257bbbd2e9356d119e0a055ccf4db1b072f3ee7e1a91a68368e09971e90574",
        "pt": "d9169249be86ed76474acfc6271faab70de628916138cc5954232c804b753bfe",
        "ru": "6bc45bc826598009bb4e4db772b8e897d12cbfc1d6c5a3373abe1ee722d54c0d",
    },
}
_MINI_LANGUAGES = frozenset("en de es it pt ru hi da fi fr ja ko nl sv sw tr".split())
_ARCHITECTURES = {
    "mini": (512, 3, 768, 2048, 1024, 512),
    "nano": (256, 3, 768, 2048, 192, 192),
    "pico": (192, 2, 384, 1024, 128, 128),
}
_ALBERT_LAYER = "bert.encoder.albert_layer_groups.0.albert_layers.0"


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return cast(dict[str, Any], value)


def _digest(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_file(family: str, language: str) -> str:
    lang = "" if family == "mini" else f"_{language}"
    return f"kitten_tts_2_{family}{lang}.safetensors"


def _download(
    model_id: str, name: str, target: pathlib.Path, *, refresh: bool = False
) -> None:
    if not refresh and target.is_file() and target.stat().st_size:
        return
    revision = _REPOSITORIES[_MODEL_IDS[model_id]]
    url = f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "tinyfused/kitten_tts"}
    )
    with (
        urllib.request.urlopen(request, timeout=120) as response,
        atomic_output(target) as stream,
    ):
        shutil.copyfileobj(response, stream, length=1024 * 1024)


def _language(family: str, language: str) -> None:
    available = _MINI_LANGUAGES if family == "mini" else _WEIGHT_SHA256[family]
    if language not in available:
        raise ValueError(
            f"Unsupported language {language!r} for {family}; choose from {sorted(available)}"
        )


def resolve_model_dir(
    model: str | pathlib.Path, *, language: str = "en"
) -> pathlib.Path:
    """Resolve a local snapshot or download the selected language from an approved model."""
    model_id = str(model)
    family = _MODEL_IDS.get(model_id)
    if family is None:
        local = pathlib.Path(model).expanduser()
        if local.is_dir():
            return local
        raise ValueError(
            f"Expected a local KittenML snapshot or one of {sorted(_MODEL_IDS)}"
        )
    _language(family, language)
    directory = default_cache_dir() / "kitten_tts" / _REPOSITORIES[family]
    weights = _weight_file(family, language)
    for name in ("config.json", "vocab.json", f"voices_{language}.npz", weights):
        _download(model_id, name, directory / name)
    return directory


def resolve_g2p_dir(model_id: str) -> pathlib.Path:
    """Fetch the English phonemizer assets from the pinned Apache-2.0 snapshot."""
    family = _MODEL_IDS.get(model_id)
    if family is None:
        raise ValueError(f"Unsupported KittenML phonemizer source {model_id!r}")
    directory = default_cache_dir() / "kitten_tts" / _REPOSITORIES[family]
    for name in (
        "g2p/cmu_misaki_us.json",
        "g2p/g2p_bart_en_us/config.json",
        "g2p/g2p_bart_en_us/generation_config.json",
        "g2p/g2p_bart_en_us/model.safetensors",
    ):
        _download(model_id, name, directory / name)
    return directory / "g2p"


def _weights(checkpoint: SafetensorsFile) -> Iterator[tuple[str, np.ndarray]]:
    """Fold WeightNorm and prepare matrices for time-major GPU execution."""
    keys = checkpoint.entries
    get = checkpoint.get
    embedding = "bert.embeddings"
    pos = f"{embedding}.position_embeddings.weight"
    token_type = f"{embedding}.token_type_embeddings.weight"
    yield pos, get(pos) + get(token_type)[0]

    merged = {pos, token_type}
    for suffix in ("weight", "bias"):
        qkv = [
            f"{_ALBERT_LAYER}.attention.{part}.{suffix}"
            for part in ("query", "key", "value")
        ]
        yield f"bert.qkv.{suffix}", np.concatenate([get(key) for key in qkv], axis=0)
        merged.update(qkv)

    for key in sorted(keys):
        if key.endswith(".weight_ih_l0"):
            prefix = key.removesuffix(".weight_ih_l0")
            yield (
                f"{prefix}.lstm.input",
                np.concatenate([get(key), get(f"{key}_reverse")], axis=0),
            )
            recurrent = [
                get(f"{prefix}.weight_hh_l0{suffix}").T for suffix in ("", "_reverse")
            ]
            yield f"{prefix}.lstm.recurrent", np.stack(recurrent)
            bias = [
                get(f"{prefix}.bias_ih_l0{suffix}")
                + get(f"{prefix}.bias_hh_l0{suffix}")
                for suffix in ("", "_reverse")
            ]
            yield f"{prefix}.lstm.bias", np.concatenate(bias)
            merged.update(
                f"{prefix}.{kind}_l0{suffix}"
                for kind in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
                for suffix in ("", "_reverse")
            )
    for key in sorted(keys):
        if key in merged or key.endswith(
            (".weight_v", ".bias_hh_l0", ".bias_hh_l0_reverse")
        ):
            continue
        value = get(key)
        if key.endswith(".weight_g"):
            base = key.removesuffix("_g")
            vector = get(f"{base}_v")
            axes = tuple(range(1, vector.ndim))
            norm = np.sqrt(np.sum(vector * vector, axis=axes, keepdims=True))
            if np.any(norm == 0):
                raise ValueError(f"Zero WeightNorm denominator in {base}")
            value = value * (vector / norm)
            key = base
        if ".bias_ih_l0" in key:
            value += get(key.replace(".bias_ih_l0", ".bias_hh_l0"))
        if value.ndim == 3 and key.endswith(".weight"):
            if key.startswith("decoder.generator.ups."):
                value = value.transpose(2, 1, 0).reshape(-1, value.shape[0])
            elif key.endswith(".pool.weight"):
                value = value[:, 0, :]
            else:
                value = value.transpose(0, 2, 1).reshape(value.shape[0], -1)
        yield key, value


@contextmanager
def _output_lock(target: pathlib.Path) -> Iterator[None]:
    """Serialize paired output publication for concurrent packers in this directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _write_pack(
    target: pathlib.Path,
    source: pathlib.Path,
    voices: pathlib.Path,
    metadata: dict[str, Any],
    voice_keys: list[str],
    geometry: tuple[int, ...],
) -> pathlib.Path:
    entries: dict[str, Any] = {}
    with (
        SafetensorsFile(source) as checkpoint,
        np.load(voices, allow_pickle=False) as pack,
    ):
        rows = 510
        if (
            len(voice_keys) != len(set(voice_keys))
            or not voice_keys
            or set(voice_keys) != set(pack.files)
        ):
            raise ValueError(
                "Voice archive keys differ from the selected language configuration"
            )
        writer = TfwWriter(target)

        def write(name: str, value: np.ndarray, dtype: str = "float32") -> None:
            endian = "<f4" if dtype == "float32" else "<i4"
            array = np.ascontiguousarray(value, dtype=endian)
            offset = writer.write_tensor(name, array)
            entries[name] = {
                "offset": offset,
                "shape": list(array.shape),
                "dtype": dtype,
                "nbytes": array.nbytes,
            }

        try:
            write("geometry", np.asarray(geometry), "int32")
            for i, key in enumerate(voice_keys):
                value = pack[key]
                if (
                    value.shape != (rows, STYLE_WIDTH)
                    or value.dtype != np.float32
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"Invalid style pack for voice {key!r}")
                write(f"voice.{i}", value)
            for key, value in _weights(checkpoint):
                write(key, value)
        except BaseException as exc:
            writer._out.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return writer.finish({**metadata, "tensors": entries})


def pack_kitten_tts_weights(
    model: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    language: str = "en",
    force: bool = False,
) -> pathlib.Path:
    """Pack one language and its voice styles from an approved FP32 checkpoint."""
    directory = resolve_model_dir(model, language=language)
    config_path = directory / "config.json"
    config = _read_json(config_path)
    family = config.get("family")
    if (
        family not in _ARCHITECTURES
        or config.get("type") != "KITTEN2_TINY"
        or config.get("sample_rate") != SAMPLE_RATE
    ):
        raise ValueError("Unsupported KittenML snapshot configuration")
    requested_family = _MODEL_IDS.get(str(model))
    if requested_family is not None and requested_family != family:
        raise ValueError("Snapshot configuration disagrees with its repository")
    _language(family, language)
    model_id = f"KittenML/kitten-tts-2-{family}"
    source = directory / _weight_file(family, language)
    weight_hash = _digest(source)
    expected = _WEIGHT_SHA256[family]["all" if family == "mini" else language]
    if weight_hash != expected and requested_family is not None:
        _download(model_id, source.name, source, refresh=True)
        weight_hash = _digest(source)
    if weight_hash != expected:
        raise ValueError(
            f"Safetensors digest differs from the approved release for {family} ({language})"
        )

    vocab_path = directory / "vocab.json"
    voices = directory / f"voices_{language}.npz"
    vocab = _read_json(vocab_path)
    if any(
        len(key) != 1 or type(value) is not int or not 0 <= value < VOCAB_SIZE
        for key, value in vocab.items()
    ):
        raise ValueError("Invalid KittenML phoneme vocabulary")
    voice_keys = [entry["key"] for entry in config["voices"][language]]
    if any(not isinstance(key, str) for key in voice_keys):
        raise ValueError("Invalid voice key in KittenML configuration")
    digest = hashlib.sha256()
    for value in (
        PACK_VERSION,
        _LAYOUT,
        family,
        language,
        weight_hash,
        _digest(config_path),
        _digest(vocab_path),
        _digest(voices),
    ):
        digest.update(value.encode("utf-8"))
    signature = digest.hexdigest()
    metadata = {
        "format": FORMAT,
        "source_signature": signature,
        "model_id": model_id,
        "license": "Apache-2.0",
        "family": family,
        "language": language,
        "sample_rate": SAMPLE_RATE,
        "vocab": vocab,
        "voices": voice_keys,
    }
    geometry = (*_ARCHITECTURES[family], VOCAB_SIZE, MAX_TOKENS, int(family == "mini"))
    target = pathlib.Path(out_path)
    with _output_lock(target):
        if not force and cache_is_fresh(tfw_sidecar_path(target), signature, target):
            return target
        return _write_pack(target, source, voices, metadata, voice_keys, geometry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--language", default="en")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(
        pack_kitten_tts_weights(
            args.model, args.output, language=args.language, force=args.force
        )
    )


if __name__ == "__main__":
    main()
