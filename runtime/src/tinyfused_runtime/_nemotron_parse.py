# SPDX-License-Identifier: MIT
"""Verified greedy NVIDIA Nemotron Parse 2.0 generation on one normalized page."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from functools import partial, wraps
from inspect import getattr_static
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ._generation_methods import (
    LazyHandle,
    monolith_qualified,
    preserve_methods,
    sdk_method,
)
from ._native_hooks import AUTO_MODEL_MODULE
from ._torch_state import (
    _plain_layers,
    checksums,
    plain_layer,
    runs_now,
    stores_values,
    supports_device,
)

_REVISION = "4e021c03edc92e715d5d788921a927d0cbb4b4d1"
_RADIO = "0d8f4c18c877166eda07ddae1386bcad256b7a6a"
_MANIFEST = "6baf710fdf8c2af38fb74ae6d5f4390807dc5213053815e9c4985cbe62904ab9"
CHECKPOINT = {
    "config.json": "568e28a61bc734468141d469bdbcb62a6dcb443c7448fe762fb95eaa7990d749",
    "generation_config.json": "0ec0669b5d3df6c4f2fcbf41334c3d64f44fdee1d1e5f158a33b112edf1646c3",
    "preprocessor_config.json": "7625a9f653a66e1c60c84abecfd11e53a41afcdfbcf25a47e204361347ccf156",
    "hf_nemotron_parse_config.py": "60dfa11643701f4cadd704984a84dddb3f8a9269d64cb866da1f1608d9e5ae76",
    "hf_nemotron_parse_modeling.py": "339042c1065e168149ace17e8be116fbd5982f26d684c5819232c77083ef95f8",
    "model.safetensors": "8257a724e949ce2609bd36afbc31707a8f36b5e9008b7bc5d26b7d4557afe3ba",
}
_CLASS = "NemotronParseForConditionalGeneration"
_PREFIX = [2, 0, 50004, 50008, 50001, 50010]
_GREEDY = {
    "do_sample": False,
    "num_beams": 1,
    "use_cache": True,
    "decoder_start_token_id": 2,
    "repetition_penalty": 1.1,
    "eos_token_id": 2,
    "forced_eos_token_id": None,
    "forced_bos_token_id": None,
    "return_dict_in_generate": False,
}
_LONGEST = 2048
_INPUTS = _GREEDY.keys() | {"pixel_values", "decoder_input_ids", "max_new_tokens"}


def qualified(hooks: Any, directory: Path) -> bool:
    """Require the single-file release used for both SDK loading and native packing."""
    return monolith_qualified(hooks, directory, CHECKPOINT)


def supported(options: dict[str, Any]) -> bool:
    """Only override plain greedy generation with explicit natural stopping."""
    limit = options.get("max_new_tokens")
    if (
        options.keys() != _INPUTS
        or type(limit) is not int
        or not 1 <= limit <= _LONGEST
    ):
        return False
    return all(
        type(options[k]) is type(v) and options[k] == v for k, v in _GREEDY.items()
    )


def checked_ids(ids: Any, limit: int) -> list[int]:
    """Reject short non-EOS continuations, embedded EOS and out-of-vocabulary IDs."""
    import numpy as np

    if type(ids) is not np.ndarray or ids.dtype != np.int32 or ids.ndim != 1:
        raise RuntimeError("invalid Nemotron Parse native ID buffer")
    tokens: list[int] = ids.tolist()
    if not (0 < len(tokens) <= limit and (len(tokens) == limit or tokens[-1] == 2)):
        raise RuntimeError("invalid Nemotron Parse hypothesis length")
    if 2 in tokens[:-1] or any(not 0 <= t < 72256 for t in tokens):
        raise RuntimeError("invalid Nemotron Parse token")
    return tokens


def _tensor(torch: Any, device: Any, t: Any) -> bool:
    return bool(
        type(t) is torch.Tensor
        and t.device == device
        and t.layout == torch.strided
        and stores_values(t)
    )


def _inputs(torch: Any, device: Any, options: dict[str, Any]) -> bool:
    pixels = options["pixel_values"]
    ids = options["decoder_input_ids"]
    if not all(_tensor(torch, device, t) for t in (pixels, ids)):
        return False
    return bool(
        pixels.dtype == torch.float32
        and pixels.shape == (1, 3, 2048, 1664)
        and ids.dtype == torch.long
        and ids.shape == (1, 6)
        and ids.tolist() == [_PREFIX]
        and torch.isfinite(pixels).all()
    )


def _warm_up(engine: Any) -> None:
    import numpy as np

    engine.encode_pixels(np.zeros((3, 2048, 1664), np.float32), readback=False)
    # Eight steps are the batch that the native decoder captures as one graph.
    engine.decode(
        _PREFIX, max_new_tokens=8, precision="fp16", graph=True, force_eos=False
    )


def _decode(
    torch: Any, engine: Any, options: dict[str, Any], cuda: bool, encoder: Any
) -> Any:
    image = options["pixel_values"]
    data = image[0].detach().cpu().contiguous().numpy()
    limit = options["max_new_tokens"]
    with engine._call_lock:
        if not encoder._input_conditioner_externalized:
            encoder._externalize_input_conditioner()
        engine.encode_pixels(data, readback=False)
        ids = engine.decode(
            _PREFIX,
            max_new_tokens=limit,
            repetition_penalty=1.1,
            precision="fp16",
            graph=cuda,
            force_eos=False,
        )
    return torch.tensor(
        [_PREFIX + checked_ids(ids, limit)], device=image.device, dtype=torch.long
    )


def _blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(
        f"blob {len(data)}\0".encode() + data, usedforsecurity=False
    ).hexdigest()


def _radio(directory: Path, model: Any) -> bool:
    root = directory / "models--nvidia--C-RADIOv2-H"
    if (root / "refs/main").read_text().strip() != _RADIO:
        return False
    files = {p.name: _blob(p) for p in (root / "snapshots" / _RADIO).glob("*.py")}
    if (
        hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != _MANIFEST
    ):
        return False
    source = Path(
        sys.modules[type(model.encoder.model_encoder).__module__].__file__ or ""
    )
    return _RADIO in source.parts and _blob(source) == files.get(source.name)


def _original(model: Any, _ref: Any) -> bool:
    cls = type(model)
    if cls.__name__ != _CLASS or not cls.__module__.endswith(
        ".hf_nemotron_parse_modeling"
    ):
        return False
    module = sys.modules.get(cls.__module__)
    return bool(
        module is not None
        and vars(module).get(_CLASS) is cls
        and all(
            name not in vars(model) and sdk_method(cls, name)
            for name in ("forward", "generate")
        )
    )


def _sources(hooks: Any, model: Any, directory: Path) -> bool:
    from huggingface_hub.constants import HF_HUB_CACHE

    for obj, name in (
        (model, "hf_nemotron_parse_modeling.py"),
        (model.config, "hf_nemotron_parse_config.py"),
    ):
        path = Path(sys.modules[type(obj).__module__].__file__ or "")
        if hooks.content_digest(path) != CHECKPOINT[name]:
            return False
    return (
        _radio(Path(HF_HUB_CACHE), model)
        and _blob(directory / "tokenizer.json")
        == "3214c2f3bb385c69d55c881d87fc8ba2a031d92f"
    )


def _parameters(torch: Any, model: Any, directory: Path) -> bool:
    from safetensors import safe_open

    if model.lm_head.weight is not model.decoder.embed_tokens.weight:
        return False
    count = 0
    with safe_open(
        str(directory / "model.safetensors"), framework="pt", device="cpu"
    ) as saved:
        for name, value in model.named_parameters():
            raw = saved.get_tensor(name)
            if value.dtype != torch.float32 or raw.dtype != torch.float32:
                return False
            if not torch.equal(value.detach().view(torch.int32), raw.view(torch.int32)):
                return False
            count += value.numel()
    return bool(count == 903049216)


def _architecture(model: Any, torch: Any, directory: Path) -> bool:
    # The caller may have changed a model setting without changing weight
    # shapes. Rebuild the config using the verified, already loaded SDK class.
    cfg = model.config
    expected = type(cfg).from_pretrained(directory, local_files_only=True)
    expected.name_or_path = str(directory)
    for part in (expected, expected.encoder, expected.decoder):
        part.torch_dtype = torch.float32
    expected.encoder.args["dtype"] = "float32"
    return bool(
        cfg._attn_implementation == "eager"
        and cfg.decoder._attn_implementation == "sdpa"
        and json.dumps(cfg.to_dict(), sort_keys=True)
        == json.dumps(expected.to_dict(), sort_keys=True)
    )


_CONDITIONER = "encoder.model_encoder.radio_model.input_conditioner"


def _stable_conditioner(torch: Any, model: Any, original: Any) -> bool:
    # With processor_normalizes=True the SDK replaces this unused module with
    # a *new*, training-mode Identity before RADIO sees the very first page.
    current = model.encoder.model_encoder.radio_model.input_conditioner
    if not model.encoder._input_conditioner_externalized:
        return bool(current is original and plain_layer(current))
    return bool(
        type(current) is torch.nn.Identity
        and getattr_static(current, "forward") is torch.nn.Identity.forward
        and torch.nn.Identity.forward.__module__ == "torch.nn.modules.linear"
        and not current._forward_hooks
        and not current._forward_pre_hooks
    )


def _layers(model: Any) -> Any:
    return (
        (name, module) for name, module in model.named_modules() if name != _CONDITIONER
    )


def _configs(model: Any) -> tuple[Any, ...]:
    # The remote RADIO implementation builds a separate configuration for
    # the vision neck and hands a copy to the encoder's AutoModel.
    return (
        model.config,
        model.encoder.config,
        model.encoder.model_encoder.config,
        model.decoder.config,
    )


def _settings(model: Any) -> tuple[Any, ...]:
    methods = tuple(
        getattr_static(model, k, None)
        for k in (
            "get_encoder",
            "get_decoder",
            "prepare_inputs_for_generation",
            "_sample",
            "_get_logits_processor",
            "_get_stopping_criteria",
            "_prepare_generation_config",
            "_prepare_encoder_decoder_kwargs_for_generation",
            "_prepare_decoder_input_ids_for_generation",
            "_prepare_generated_length",
            "_prepare_cache_for_generation",
        )
    )
    fields = (
        "forward",
        "forward_features",  # RADIO binds its CPE implementation on the ViT instance.
        "scaling",
        "eps",
        "stride",
        "padding",
        "embed_scale",
        "processor_normalizes",
        "fused_attn",
        "num_heads",
        "head_dim",
        "_externalize_input_conditioner",
        "make_preprocessor_external",
    )
    layers = tuple(
        (name, id(layer), *(getattr_static(layer, k, None) for k in fields))
        for name, layer in _layers(model)
    )
    return methods, layers


def _state(torch: Any, model: Any) -> tuple[Any, ...]:
    buffers = {
        k: v for k, v in model.named_buffers() if not k.startswith(_CONDITIONER + ".")
    }
    state = {**dict(model.named_parameters()), **buffers}
    dtypes = (torch.float32, torch.int64, torch.int32, torch.bool)
    if not state or any(
        t.device != model.device or t.dtype not in dtypes or not t.is_contiguous()
        for t in state.values()
    ):
        raise ValueError("unsupported Nemotron Parse state")
    layout = tuple((name, t.shape, t.dtype) for name, t in state.items())
    return layout, checksums(torch, state.values())


class _Handle(LazyHandle):
    _close_cuda = True

    def __init__(self, hooks: Any, engine: Any, directory: Path) -> None:
        super().__init__(hooks, engine, directory)
        self.stamp: list[tuple[int, int, int]] | None = None
        self.valid = False
        self.pack: Path | None = None

    def _open(self) -> Any:
        if self.hooks._BACKEND == "cuda" and not supports_device(None, "cuda"):
            raise ValueError("Nemotron Parse requires CUDA device zero")
        return self._open_pack(self._packed())

    def _packed(self) -> Path:
        """Qualify and pack the checkpoint once, not on every retry of a failed open."""
        files = [(self.directory / name).stat() for name in CHECKPOINT]
        stamp = [(f.st_ino, f.st_size, f.st_mtime_ns) for f in files]
        if self.stamp != stamp:
            self.valid = qualified(self.hooks, self.directory)
            self.stamp, self.pack = stamp, None
        if not self.valid:
            raise ValueError("Nemotron Parse checkpoint changed")
        if self.pack is None or not self.pack.is_file():
            self.pack = self.engine.pack(self.directory)
        return self.pack

    def _open_pack(self, pack: Path) -> Any:
        """Do now what could fail later, because an accepted call has no fallback.

        The engine reserves room for the longest accepted request. On CUDA one blank
        page also chooses every matmul algorithm and captures the decoder graph.
        """
        native = self.engine(pack, max_context=len(_PREFIX) + _LONGEST - 1)
        if self.hooks._BACKEND == "cuda":
            try:
                _warm_up(native)
            except Exception:
                native.close()
                raise
        return native


class _Guard:
    def __init__(self, hooks: Any, model: Any, directory: Path) -> None:
        self.model = model
        self.torch = hooks.torch_module()
        self.target = "cuda" if hooks._BACKEND == "cuda" else "mps"
        self.config = deepcopy(_configs(model))
        self.conditioner = model.encoder.model_encoder.radio_model.input_conditioner
        self.layers = SimpleNamespace(named_modules=partial(_layers, model))
        self.generation = type(model.generation_config).from_pretrained(
            directory, local_files_only=True
        )
        self.settings = _settings(model)
        self.state = _state(self.torch, model)

    def _options_ok(self, args: tuple[Any, ...], options: dict[str, Any]) -> bool:
        return (
            not args
            and supported(options)
            and bool(self.generation == self.model.generation_config)
        )

    def reject(
        self, hooks: Any, args: tuple[Any, ...], options: dict[str, Any]
    ) -> str | None:
        if self.torch.compiler.is_compiling() or not runs_now():
            return "the call is being traced, transformed or compiled"
        if not self._options_ok(args, options):
            return "generation options"
        device = self.model.device
        if not supports_device(device, self.target) or not _inputs(
            self.torch, device, options
        ):
            return "unsupported page, device or prompt"
        if (
            hooks.autocast_enabled(self.torch, options["pixel_values"])
            or not self.unchanged()
        ):
            return "model state or context changed"
        return None

    def unchanged(self) -> bool:
        try:
            return bool(
                plain_layer(self.model)
                and _stable_conditioner(self.torch, self.model, self.conditioner)
                and _plain_layers(self.torch, self.layers, None)
                and self.config == _configs(self.model)
                and self.settings == _settings(self.model)
                and self.state == _state(self.torch, self.model)
            )
        except (AttributeError, RuntimeError, ValueError, TypeError):
            return False


def _load_options(hooks: Any, args: tuple[Any, ...], options: dict[str, Any]) -> None:
    hooks.load_options(
        args,
        options,
        "trust_remote_code",
        "local_files_only",
        "config",
        "torch_dtype",
        "use_safetensors",
    )
    if any(
        options.get(k) is not True
        for k in ("trust_remote_code", "local_files_only", "use_safetensors")
    ):
        raise ValueError("requires an explicit local Parse 2.0 SDK load")


def _attach(
    hooks: Any,
    engine: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    _load_options(hooks, args, options)
    directory = Path(ref)
    torch = hooks.torch_module()
    if not (
        plain_layer(model)
        and model.device.type == "cpu"
        and qualified(hooks, directory)
    ):
        raise ValueError("unqualified Nemotron Parse checkpoint")
    if not (
        _sources(hooks, model, directory)
        and _architecture(model, torch, directory)
        and _parameters(torch, model, directory)
    ):
        raise ValueError("modified Nemotron Parse SDK or model")
    guard = _Guard(hooks, model, directory)
    original = model.generate
    native = _Handle(hooks, engine, directory)
    record.update(revision=_REVISION, decoder_precision="fp16")

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        reason = guard.reject(hooks, args, kwargs)
        if reason:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        try:
            handle = native.get()
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            return hooks.delegate(record, original, str(exc), **kwargs)
        return hooks.run_accelerated(
            record,
            "Nemotron Parse generate",
            _decode,
            torch,
            handle,
            kwargs,
            guard.target == "cuda",
            model.encoder,
        )

    return native, {"generate": preserve_methods(hooks, model, record, generate)}


def install(hooks: Any, patches: Any, engine: Any) -> bool:
    """Observe successful loads on the pinned AutoModel class only."""
    from ._native_hooks import distribution_version

    if distribution_version("transformers") != "5.6.1":
        return False
    factory = patches.loader(partial(_attach, hooks, engine), matches=_original)
    return bool(
        patches.install((AUTO_MODEL_MODULE, "AutoModel", "from_pretrained", factory))
    )
