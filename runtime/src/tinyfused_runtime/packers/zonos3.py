# SPDX-License-Identifier: MIT
"""Pack the ZONOS3 Mini quantized backbone and keep2 decoder without torch."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import os
import re
import shutil
import struct
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    align_up,
    atomic_output,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "zonos3-tfw-split-quant-steering"

MODEL_ID = "Zyphra/ZONOS3-Mini"
FORMAT = "tfw_zonos3"
DEFAULT_VOICE = "English/Savannah_en-American_F_1"
BACKBONE = "gguf/backbone-ptq.gguf"
CODEC = "gguf/zac-keep2.gguf"
STEERING = "gguf/steer.gguf"
SPEAKER = "gguf/spk-encoder.gguf"
_TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34)}
_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
Shape = tuple[int, ...]


@dataclass(frozen=True)
class Tensor:
    shape: Shape
    kind: str
    offset: int
    size: int


class _DirectoryReader:
    def __init__(self, file: IO[bytes]) -> None:
        self.file = file
        self.limit = min(os.fstat(file.fileno()).st_size, 64 << 20)

    def read(self, length: int) -> bytes:
        if length > self.limit - self.file.tell():
            raise ValueError("Truncated or oversized GGUF directory")
        data = self.file.read(length)
        if len(data) != length:
            raise ValueError("Truncated GGUF directory")
        return data

    def number(self, kind: str) -> Any:
        fmt = "<" + kind
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.read(self.number("Q")).decode("utf-8")

    def value(self, kind: int) -> Any:
        if kind in _SCALARS:
            return self.number(_SCALARS[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            element, count = self.number("I"), self.number("Q")
            if element not in _SCALARS and element != 8:
                raise ValueError("Unsupported GGUF array element type")
            if count > 1_000_000:
                raise ValueError("Oversized GGUF metadata array")
            return [self.value(element) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata type {kind}")


def _read_gguf_metadata(
    reader: _DirectoryReader, fields: int
) -> tuple[dict[str, Any], int]:
    meta: dict[str, Any] = {}
    for _ in range(fields):
        name = reader.string()
        if name in meta:
            raise ValueError(f"Duplicate GGUF metadata key {name!r}")
        meta[name] = reader.value(reader.number("I"))
    alignment = meta.get("general.alignment", 32)
    if (
        type(alignment) is not int
        or not 1 <= alignment <= 4096
        or alignment & (alignment - 1)
    ):
        raise ValueError("Invalid GGUF alignment")
    return meta, alignment


def _read_gguf_entries(
    reader: _DirectoryReader, count: int, alignment: int
) -> dict[str, Tensor]:
    entries: dict[str, Tensor] = {}
    for _ in range(count):
        name, rank = reader.string(), reader.number("I")
        if not name or name in entries or not 1 <= rank <= 4:
            raise ValueError(f"Invalid GGUF directory entry {name!r}")
        shape = tuple(reader.number("Q") for _ in range(rank))[::-1]
        layout, offset = _TYPES.get(reader.number("I")), reader.number("Q")
        if layout is None or any(dim == 0 for dim in shape) or offset % alignment:
            raise ValueError(f"Invalid GGUF layout for {name!r}")
        kind, block, stride = layout
        if shape[-1] % block:
            raise ValueError(f"Invalid GGUF quantized row width for {name!r}")
        entries[name] = Tensor(shape, kind, offset, math.prod(shape) // block * stride)
    return entries


def _validate_gguf_spans(
    entries: dict[str, Tensor], start: int, size: int
) -> dict[str, Tensor]:
    end = start
    for name, info in sorted(entries.items(), key=lambda item: item[1].offset):
        offset = start + info.offset
        if offset < end or offset + info.size > size:
            raise ValueError(f"Overlapping or truncated GGUF tensor {name!r}")
        end = offset + info.size
    return {
        name: Tensor(info.shape, info.kind, start + info.offset, info.size)
        for name, info in entries.items()
    }


class Gguf:
    """Validated read-only GGUF directory in GGML's little-endian layout."""

    def __init__(self, file: IO[bytes]) -> None:
        reader = _DirectoryReader(file)
        if reader.read(4) != b"GGUF" or reader.number("I") != 3:
            raise ValueError("Expected little-endian GGUF format revision 3")
        count, fields = reader.number("Q"), reader.number("Q")
        if not 0 < count <= 16384 or fields > 4096:
            raise ValueError("Invalid GGUF directory size")
        self.meta, alignment = _read_gguf_metadata(reader, fields)
        entries = _read_gguf_entries(reader, count, alignment)
        start = align_up(file.tell(), alignment)
        size = os.fstat(file.fileno()).st_size
        self.tensors = _validate_gguf_spans(entries, start, size)
        self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        self.data.close()

    def blocks(self, info: Tensor) -> Any:
        return np.frombuffer(self.data, dtype="u1", count=info.size, offset=info.offset)


@contextmanager
def _open_gguf(path: Path) -> Iterator[Gguf]:
    with path.open("rb") as file:
        gguf = Gguf(file)
        try:
            yield gguf
        finally:
            gguf.close()


def _backbone_schema() -> dict[str, tuple[Shape, str]]:
    specs: dict[str, tuple[Shape, str]] = {
        f"audio_embd.{codebook}.weight": ((4098, 1024), "F16") for codebook in range(10)
    }
    specs.update(
        {
            "text_embd.weight": ((8197, 1024), "F16"),
            "output_norm.weight": ((1024,), "F32"),
            "output.weight": ((40980, 1024), "F16"),
            "attnres_q.weight": ((23, 1024), "F16"),
            "speaker_proj.weight": ((1024, 192), "F16"),
            "speaker_proj.bias": ((1024,), "F32"),
            "cond_embd.0.weight": ((11, 1024), "F16"),
            "cond_embd.1.weight": ((11, 1024), "F16"),
            "cond_embd.2.weight": ((31, 1024), "F16"),
        }
    )
    for layer in range(11):
        block = {
            "attn_norm.weight": ((1024,), "F32"),
            "ffn_norm.weight": ((1024,), "F32"),
            "attn_output.weight": ((1024, 512), "Q8_0"),
        }
        if layer in (3, 7):
            block.update(
                {
                    "attn_q.weight": ((512, 1024), "Q8_0"),
                    "attn_k.weight": ((128, 1024), "Q8_0"),
                    "attn_v.weight": ((128, 1024), "Q8_0"),
                    "attn_gate.weight": ((16, 1024), "Q8_0"),
                    "attn_temp": ((16,), "F32"),
                }
            )
        else:
            block.update(
                {
                    "gdn_in.weight": ((2056, 1024), "Q8_0"),
                    "gdn_conv.weight": ((1536, 4), "F32"),
                    "gdn_norm.weight": ((128,), "F32"),
                    "gdn_A_log": ((4,), "F32"),
                    "gdn_dt_bias": ((4,), "F32"),
                }
            )
        if layer == 0:
            block.update(
                {
                    "ffn_gate.weight": ((2048, 1024), "F16"),
                    "ffn_up.weight": ((2048, 1024), "F16"),
                    "ffn_down.weight": ((1024, 2048), "F16"),
                }
            )
        else:
            block.update(
                {
                    "ffn_gate_exps.weight": ((64, 1536, 256), "Q4_0"),
                    "ffn_up_exps.weight": ((64, 1536, 256), "Q4_0"),
                    "ffn_down_exps.weight": ((64, 256, 1536), "Q4_0"),
                    "ffn_latent_down.weight": ((256, 1024), "F16"),
                    "ffn_latent_up.weight": ((1024, 256), "F16"),
                    "router.weight": ((64, 1024), "F16"),
                    "router_norm.weight": ((1024,), "F32"),
                    "router_bias": ((64,), "F32"),
                }
            )
        specs.update({f"blk.{layer}.{name}": spec for name, spec in block.items()})
    return specs


def _codec_schema() -> dict[str, tuple[Shape, str]]:
    specs: dict[str, tuple[Shape, str]] = {
        "sem.table": ((4096, 768), "F32"),
        "sem.bias": ((768,), "F32"),
        "res.bias": ((1024,), "F32"),
        "sem_head.out.weight": ((1024, 768), "F16"),
        "sem_head.out.bias": ((1024,), "F32"),
        "head.norm.weight": ((768,), "F32"),
        "head.norm.bias": ((768,), "F32"),
        "head.mixer.weight": ((2, 127), "F32"),
        "resample.kernel": ((735, 770), "F32"),
    }
    for codebook in range(9):
        specs[f"res.{codebook}.table"] = ((4096, 1024), "F32")
        specs[f"res.{codebook}.bias"] = ((1024,), "F32")
    for prefix, depth in (("sem_head", 4), ("head", 8)):
        for index in range(depth):
            block = f"{prefix}.{index}."
            for name in ("dw.bias", "norm.weight", "norm.bias", "pw2.bias"):
                specs[block + name] = ((768,), "F32")
            specs[block + "dw.weight"] = ((768, 7), "F32")
            specs[block + "pw1.weight"] = ((2048, 768), "F16")
            specs[block + "pw1.bias"] = ((2048,), "F32")
            specs[block + "pw2.weight"] = ((768, 2048), "F16")
    for stage, (inp, dim, out) in enumerate(
        (
            (1024, 1280, 1280),
            (640, 768, 768),
            (384, 768, 768),
            (384, 768, 768),
            (384, 768, 0),
        )
    ):
        prefix = f"stage.{stage}."
        specs[prefix + "in.weight"] = ((dim, inp), "F16")
        if out:
            specs[prefix + "out.weight"] = ((out, dim), "F16")
        for layer in range(2):
            block = f"{prefix}l{layer}."
            for name in (
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
                "attn_scale",
                "ffn_scale",
            ):
                specs[block + name] = ((dim,), "F32")
            for name, shape in (
                ("qkv.weight", (dim * 3, dim)),
                ("wo.weight", (dim, dim)),
                ("ffn1.weight", (dim * 4, dim)),
                ("ffn2.weight", (dim, dim * 4)),
            ):
                specs[block + name] = (shape, "F16")
    for index, fft in enumerate((736, 2208)):
        specs[f"head.window.{index}"] = ((fft,), "F32")
        specs[f"head.out.{index}.weight"] = ((fft + 2, 768), "F16")
        specs[f"head.out.{index}.bias"] = ((fft + 2,), "F32")
    return specs


def _check(
    gguf: Gguf, arch: str, expected: dict[str, Any], specs: dict[str, tuple[Shape, str]]
) -> None:
    if gguf.meta.get("general.architecture") != arch:
        raise ValueError(f"Expected a {arch} GGUF")
    for name, value in expected.items():
        if gguf.meta.get(f"{arch}.{name}") != value:
            raise ValueError(f"Unsupported {arch} metadata field {name!r}")
    actual = {name: (t.shape, t.kind) for name, t in gguf.tensors.items()}
    if actual != specs:
        mismatch = sorted(
            name
            for name in actual.keys() | specs.keys()
            if actual.get(name) != specs.get(name)
        )
        raise ValueError(
            f"Unexpected {arch} tensor directory: {', '.join(mismatch[:8])}"
        )


def _check_backbone(gguf: Gguf) -> None:
    _check(
        gguf,
        "zonos3",
        {
            "block_count": 11,
            "context_length": 32768,
            "embedding_length": 1024,
            "attention.pattern": "gdn3_global1",
            "residual.type": "full_attnres",
            "head_dim": 32,
            "attention.head_count": 16,
            "attention.head_count_kv": 4,
            "expert_count": 64,
            "expert_used_count_per_layer": [0] + [2] * 10,
            "moe.balancing": "quantile",
            "n_codebooks": 10,
            "codebook_size": 4096,
            "audio_pad_id": 4097,
            "eoa_id": 4096,
            "audio_vocab": 4098,
            "text_vocab": 8196,
            "gdn.head_count": 4,
            "gdn.head_dim": 128,
            "gdn.conv_kernel": 4,
            "speaker.embedding_length": 192,
            "condition.bucket_counts": [10, 10, 30],
            "condition.names": ["loudness", "fmax", "speaking_rate"],
            "tokenizer.offset": 4,
            "tokenizer.bos": 2,
            "tokenizer.eos": 3,
            "logit_softcap": 15.0,
            "rope.freq_base": 10000.0,
        },
        _backbone_schema(),
    )


def _check_codec(gguf: Gguf) -> None:
    _check(
        gguf,
        "mossdual_istft",
        {
            "sample_rate": 44100,
            "internal_sample_rate": 44160,
            "frame_rate": 15,
            "hop": 2940,
            "internal_hop": 2944,
            "n_codebooks": 10,
            "codebook_size": 4096,
            "sem_head.depth": 4,
            "head.depth": 8,
            "head.hop": 184,
            "head.fir_kernel": 127,
            "head.n_fft": [736, 2208],
            "head.variant": "keep2_plain",
            "stage.n_layer": [2] * 5,
            "stage.patch": [2, 2, 2, 2, 1],
            "stage.context": [150, 300, 480, 480, 480],
            "resample.orig": 736,
            "resample.new": 735,
            "resample.width": 17,
        },
        _codec_schema(),
    )


class _Writer:
    def __init__(self, path: Path) -> None:
        self.writer = TfwWriter(path)
        self.tensors: dict[str, dict[str, Any]] = {}

    def put(self, name: str, data: Any, shape: Shape, kind: str) -> None:
        offset = self.writer.write_tensor(name, data)
        self.tensors[name] = {
            "offset": offset,
            "nbytes": int(data.nbytes),
            "shape": shape,
            "dtype": kind,
        }

    def gguf(self, source: Gguf, prefix: str = "") -> None:
        for name, info in sorted(source.tensors.items()):
            data = source.blocks(info)
            key = prefix + name
            if info.kind in ("Q4_0", "Q8_0"):
                lane_bytes = 16 if info.kind == "Q4_0" else 32
                blocks = data.reshape(-1, lane_bytes + 2)
                # Separate FP16 scales from adjacent packed words. This also removes the
                # two-byte misalignment between consecutive GGML payloads.
                self.put(key, blocks[:, 2:], info.shape, info.kind)
                self.put(
                    key + ".scale",
                    blocks[:, :2],
                    (*info.shape[:-1], info.shape[-1] // 32),
                    "F16",
                )
            else:
                self.put(key, data, info.shape, info.kind)


def _voice_path(root: Path, name: str) -> Path:
    relative = Path(name)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in (".", "..") for part in relative.parts)
    ):
        raise ValueError("Expected a relative preset voice name")
    return root / "gguf" / "voices" / relative


def _load_voice(embedding: Path, codes: Path) -> tuple[Any, Any]:
    voice = np.load(embedding, allow_pickle=False)
    audio = np.load(codes, allow_pickle=False)
    if (
        voice.shape not in ((192,), (1, 192), (1, 1, 192))
        or voice.dtype.kind != "f"
        or not np.isfinite(voice).all()
    ):
        raise ValueError("Invalid preset speaker embedding")
    if audio.ndim == 3 and audio.shape[0] == 1:
        audio = audio[0]
    if (
        audio.ndim != 2
        or audio.dtype.kind not in "iu"
        or 10 not in audio.shape
        or not audio.size
        or np.any(audio < 0)
        or np.any(audio >= 4096)
    ):
        raise ValueError("Invalid preset audio codes")
    if audio.shape[0] == 10:
        audio = audio.T
    return voice.reshape(192).astype("<f4"), audio.astype("<i4")


def _signature(files: Sequence[tuple[str, Path]]) -> str:
    digest = hashlib.sha256(PACK_VERSION.encode())
    for name, path in files:
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update(struct.pack("<Q", path.stat().st_size))
        with path.open("rb") as file:
            for block in iter(lambda: file.read(4 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _resolve_model(model: str | Path, names: Sequence[str]) -> Path:
    root = Path(model).expanduser()
    if root.is_dir():
        return root
    if (
        isinstance(model, Path)
        or re.fullmatch(r"[\w.-]+/[\w.-]+", model, flags=re.ASCII) is None
        or any(part in (".", "..") for part in model.split("/"))
    ):
        raise FileNotFoundError(root)
    repo = urllib.parse.quote(model, safe="/")
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}", timeout=60
    ) as response:
        revision = json.load(response)["sha"]
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Invalid Hugging Face model revision")
    root = (
        default_cache_dir("zonos3")
        / "checkpoints"
        / model.replace("/", "--")
        / revision
    )
    for name in names:
        target = root / name
        if target.is_file():
            continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(name)}"
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            atomic_output(target) as output,
        ):
            shutil.copyfileobj(response, output, length=1 << 20)
            content_size = response.headers.get("Content-Length")
            if content_size is not None and output.tell() != int(content_size):
                raise OSError(f"Incomplete GGUF checkpoint download for {name}")
    return root


def _steering_info(gguf: Gguf) -> dict[str, int]:
    fields = gguf.meta
    groups = fields["zonos3_steer.set.names"]
    spaces = fields["zonos3_steer.set.spaces"]
    sources = fields["zonos3_steer.set.sources"]
    direction_ids = fields["zonos3_steer.direction.ids"]
    by_group = dict(zip(groups, zip(spaces, sources)))
    directions = {}
    for index, direction in enumerate(direction_ids):
        space, source = by_group[direction.split(".", 1)[0]]
        if space == "raw" and source == -1:
            width = 192
        elif space == "attnres_source" and type(source) is int and 0 <= source < 23:
            width = 1024
        else:
            raise ValueError(f"Invalid steering space for {direction!r}")
        tensor = gguf.tensors[f"steer.dir.{index}"]
        if tensor.shape != (width,) or tensor.kind != "F32" or direction in directions:
            raise ValueError(f"Invalid steering direction {direction!r}")
        directions[direction] = source
    return directions


def _pack(files: Sequence[tuple[str, Path]], destination: Path, signature: str) -> Path:
    paths = dict(files)
    with ExitStack() as stack:
        backbone = stack.enter_context(_open_gguf(paths[BACKBONE]))
        codec = stack.enter_context(_open_gguf(paths[CODEC]))
        _check_backbone(backbone)
        _check_codec(codec)
        config = {
            name.removeprefix("zonos3."): value
            for name, value in backbone.meta.items()
            if name.startswith("zonos3.")
            and name not in ("zonos3.tokenizer.json", "zonos3.text_tokenizer_spec")
        }
        tokenizer = backbone.meta.get("zonos3.tokenizer.json")
        if (
            not isinstance(tokenizer, str)
            or json.loads(tokenizer).get("model", {}).get("type") != "BPE"
        ):
            raise ValueError(
                "ZONOS3 backbone is missing the embedded SuperBPE tokenizer"
            )
        companions = []
        for name, prefix, arch in (
            (STEERING, "", "zonos3_steer"),
            (SPEAKER, "speaker.", "mect_spk"),
        ):
            if name in paths:
                companion = stack.enter_context(_open_gguf(paths[name]))
                if companion.meta.get("general.architecture") != arch:
                    raise ValueError(f"Expected {arch} in {name}")
                if name == STEERING:
                    config["steering"] = _steering_info(companion)
                companions.append((companion, prefix))
        voice = (
            _load_voice(paths["preset.embedding"], paths["preset.codes"])
            if "preset.embedding" in paths
            else None
        )
        writer = _Writer(destination)
        writer.gguf(backbone)
        writer.gguf(codec, "codec.")
        for companion, prefix in companions:
            writer.gguf(companion, prefix)
        encoded = tokenizer.encode("utf-8")
        writer.put(
            "tokenizer.json", np.frombuffer(encoded, dtype="u1"), (len(encoded),), "U8"
        )
        if voice is not None:
            writer.put("preset.embedding", voice[0], (192,), "F32")
            writer.put("preset.codes", voice[1], tuple(voice[1].shape), "I32")
        return writer.writer.finish(
            {
                "format": FORMAT,
                "source_signature": signature,
                "config": config,
                "tensors": writer.tensors,
            }
        )


def pack_zonos3_codec(source: Path, destination: Path) -> Path:
    """Pack the codec decoder alone, for a language model that stays elsewhere."""
    with _open_gguf(source) as codec:
        _check_codec(codec)
        writer = _Writer(destination)
        writer.gguf(codec, "codec.")
        return writer.writer.finish({"format": FORMAT, "tensors": writer.tensors})


def pack_zonos3_weights(
    model_id_or_dir: str | Path,
    out_tfw_path: str | Path,
    *,
    voice: str | None = DEFAULT_VOICE,
    steering: bool = True,
    speaker_encoder: bool = False,
    force: bool = False,
) -> Path:
    """Pack the compact model and an optional preset, steering, or speaker encoder."""
    names = [BACKBONE, CODEC]
    voice_base = _voice_path(Path(), voice) if voice else None
    if voice_base is not None:
        names.extend(
            f"{voice_base.as_posix()}.{suffix}.npy" for suffix in ("embedding", "codes")
        )
    if steering:
        names.append(STEERING)
    if speaker_encoder:
        names.append(SPEAKER)
    root = _resolve_model(model_id_or_dir, names)
    files = [
        (name, root / name)
        for name in names
        if name != STEERING or (root / name).is_file()
    ]
    if voice_base is not None:
        files = [
            (
                name
                if name in (BACKBONE, CODEC, STEERING, SPEAKER)
                else "preset." + name.split(".")[-2],
                path,
            )
            for name, path in files
        ]
    destination = Path(out_tfw_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        signature = _signature(files)
        if not force and cache_is_fresh(
            tfw_sidecar_path(destination), signature, destination
        ):
            return destination
        return _pack(files, destination, signature)
    finally:
        os.close(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack ZONOS3 Mini GGUF weights")
    parser.add_argument("model", nargs="?", default=MODEL_ID)
    parser.add_argument("-o", "--out", type=Path, default=None)
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help="Preset name or an empty string to omit it",
    )
    parser.add_argument("--no-steering", action="store_true")
    parser.add_argument("--speaker-encoder", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    destination = args.out or default_cache_dir("zonos3") / "zonos3.tfw"
    print(
        pack_zonos3_weights(
            args.model,
            destination,
            voice=args.voice or None,
            steering=not args.no_steering,
            speaker_encoder=args.speaker_encoder,
            force=args.force,
        )
    )


if __name__ == "__main__":
    main()
