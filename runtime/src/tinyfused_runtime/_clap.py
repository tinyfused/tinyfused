# SPDX-License-Identifier: MIT
"""LAION CLAP dispatch for the two native embedding engines."""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import cache, partial, wraps
from inspect import signature
from typing import Any
from weakref import WeakSet, WeakValueDictionary

from . import _sound_files
from ._torch_state import refused_context, supports_device
from ._vision import PackedModel, SwinWindows


def _tokenizer(model: Any) -> str:
    """Serialize the SDK vocabulary without resolving another Hub checkpoint."""
    backend = getattr(model.tokenize, "backend_tokenizer", None)
    if backend is None:
        convert = importlib.import_module("transformers.convert_slow_tokenizer")
        backend = convert.convert_slow_tokenizer(model.tokenize)
    return str(backend.to_str())


def _state(torch: Any, model: Any, device: Any) -> tuple[Any, Any]:
    # Include nonpersistent buffers such as RoBERTa position IDs. Comparing values
    # rather than tensor version counters also catches writes through .data aliases.
    layout = []
    values = []
    for key, tensor in (*model.named_parameters(), *model.named_buffers()):
        if tensor.device != device or tensor.dtype not in (
            torch.float32,
            torch.int64,
            torch.bool,
        ):
            raise ValueError("CLAP requires FP32 weights and colocated buffers")
        layout.append((key, tensor.shape, tensor.dtype))
        values.append(tensor.detach())
    return layout, values


class _Checkpoint:
    def __init__(
        self, hooks: Any, model: Any, target: str, *, implicit: bool = False
    ) -> None:
        self.hooks = hooks
        self.torch = hooks.torch_module()
        self.device = hooks.model_device(model)
        # LAION defaults to CPU on macOS. NumPy results can use Metal while the
        # upstream model and all tensor-producing methods stay on the CPU.
        default_cpu = implicit and target == "mps" and self.device.type == "cpu"
        if not default_cpu and (
            self.device.type != target or not self._active_device()
        ):
            raise ValueError(f"CLAP requires {target} placement")
        self.layers = list(model.named_modules())
        self.layout, values = _state(self.torch, model, self.device)
        self.saved = [value.clone() for value in values]

    def _active_device(self) -> bool:
        return bool(
            self.device.type in ("mps", "cpu")
            or self.device.index == self.torch.cuda.current_device()
        )

    def _unhooked(self, model: Any) -> bool:
        registry = self.torch.nn.modules.module
        if registry._global_forward_hooks or registry._global_forward_pre_hooks:
            return False
        if self.layers != list(model.named_modules()):
            return False
        if any(
            layer._forward_hooks or layer._forward_pre_hooks or "forward" in vars(layer)
            for _, layer in self.layers
        ):
            return False
        methods = (
            "get_audio_embedding",
            "get_text_embedding",
            "encode_audio",
            "encode_text",
        )
        return not any(name in vars(model) for name in methods)

    def matches(self, model: Any) -> bool:
        if not self._active_device() or self.hooks.device_autocast_enabled(
            self.torch, self.device
        ):
            return False
        if not self._unhooked(model):
            return False
        try:
            layout, current = _state(self.torch, model, self.device)
            return layout == self.layout and all(
                self.torch.equal(x, y) for x, y in zip(self.saved, current, strict=True)
            )
        except (ValueError, RuntimeError):
            # Reject the packed route before reading inputs if comparison fails.
            return False


def load(
    model: Any,
    hooks: Any,
    target: str,
    pack: Callable[..., Any],
    engine: Callable[..., Any],
    *,
    version: str,
    implicit: bool = False,
) -> tuple[Any, Callable[[Any], bool]]:
    if not model.enable_fusion or model.model_cfg["audio_cfg"]["model_name"] != "tiny":
        raise ValueError("LAION CLAP requires fused HTSAT-tiny")
    checkpoint = _Checkpoint(hooks, model.model, target, implicit=implicit)
    tokenizer = _tokenizer(model)
    path = hooks.cached_state_pack(
        "clap",
        model.model.state_dict(),
        "laion-fused:" + tokenizer,
        lambda state, output: pack(state, output, tokenizer.encode("utf-8")),
        version=version,
    )
    return engine(path, device_id=checkpoint.device.index or 0), checkpoint.matches


def _laion_audio_inputs(model: Any, waveforms: Any, hooks: Any) -> tuple[Any, Any]:
    data = importlib.import_module("laion_clap.training.data")

    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    features = [
        data.get_audio_features(
            {},
            torch.from_numpy(data.int16_to_float32(data.float32_to_int16(row))).float(),
            480000,
            data_truncating="fusion",
            data_filling="repeatpad",
            audio_cfg=model.model_cfg["audio_cfg"],
            require_grad=False,
        )
        for row in waveforms
    ]
    mel = np.stack([hooks.as_array(item["mel_fusion"]) for item in features])
    longer = np.asarray([bool(item["longer"]) for item in features])
    return mel, longer


def _audio_routes(
    model: Any,
    original: Any,
    native: Any,
    record: dict[str, Any],
    hooks: Any,
    eligible: Callable[[], bool],
) -> dict[str, Any]:
    upstream_audio = model.get_audio_embedding_from_data
    upstream_files = model.get_audio_embedding_from_filelist

    def embed(name: str, rows: Any) -> Any:
        original.eval()
        mel, longer = _laion_audio_inputs(model, rows, hooks)
        return hooks.run_accelerated(
            record, name, native.encode_audio_features, mel, longer
        )

    @wraps(upstream_audio)
    def audio(x: Any, use_tensor: bool = False) -> Any:
        if use_tensor or not eligible():
            return hooks.delegate(
                record,
                upstream_audio,
                "gradient-preserving audio embeddings or changed CLAP model",
                x,
                use_tensor=use_tensor,
            )
        return embed("clap.get_audio_embedding_from_data", x)

    @wraps(upstream_files)
    def filelist(x: Any, use_tensor: bool = False) -> Any:
        if use_tensor or not eligible():
            return hooks.delegate(
                record,
                upstream_files,
                "tensor output for audio files or changed CLAP model",
                x,
                use_tensor=use_tensor,
            )
        librosa = importlib.import_module("librosa")
        return embed(
            "clap.get_audio_embedding_from_filelist",
            (librosa.load(path, sr=48000)[0] for path in x),
        )

    return {
        "get_audio_embedding_from_data": audio,
        "get_audio_embedding_from_filelist": filelist,
    }


def _setup(
    model: Any, record: dict[str, Any], hooks: Any, loader: Callable[..., Any]
) -> Any:
    upstream_text = model.get_text_embedding
    original = model.model
    native, matches = loader(model)
    record.update(precision="fp16", effective_precision="fp16")

    def eligible() -> bool:
        return bool(
            model.enable_fusion and model.model is original and matches(original)
        )

    @wraps(upstream_text)
    def text(x: Any, tokenizer: Any = None, use_tensor: bool = False) -> Any:
        if use_tensor or tokenizer is not None or not eligible():
            return hooks.delegate(
                record,
                upstream_text,
                "custom tokenizer, tensor output or changed CLAP model",
                x,
                tokenizer=tokenizer,
                use_tensor=use_tensor,
            )
        original.eval()
        tokens = model.tokenizer(x)
        return hooks.run_accelerated(
            record,
            "clap.get_text_embedding",
            native.encode_tokens,
            hooks.as_array(tokens["input_ids"]),
            hooks.as_array(tokens.get("attention_mask")),
        )

    routes = _audio_routes(model, original, native, record, hooks, eligible)
    routes["get_text_embedding"] = text
    return native, routes


def _check_attrs(obj: Any, prefix: str, checks: tuple[tuple[str, Any], ...]) -> str | None:
    for attr, expected in checks:
        val = getattr(obj, attr, None)
        if val != expected:
            return f"{prefix}.{attr}={val} != {expected}"
    return None


def _hf_config_mismatch(config: Any) -> str | None:
    audio = getattr(config, "audio_config", None)
    text = getattr(config, "text_config", None)
    if audio is None or text is None:
        return "missing audio_config or text_config"
    if not getattr(audio, "enable_fusion", False):
        return "audio enable_fusion must be True"
    audio_checks = (
        ("patch_embeds_hidden_size", 96),
        ("hidden_size", 768),
        ("spec_size", 256),
        ("num_mel_bins", 64),
    )
    if err := _check_attrs(audio, "audio", audio_checks):
        return err
    if list(getattr(audio, "depths", ())) != [2, 2, 6, 2]:
        return "unsupported audio depths"
    if list(getattr(audio, "num_attention_heads", ())) != [4, 8, 16, 32]:
        return "unsupported audio num_attention_heads"
    if getattr(audio, "fusion_type", None) not in (None, "aff_2d"):
        return f"unsupported audio fusion_type={getattr(audio, 'fusion_type', None)}"
    text_checks = (
        ("hidden_size", 768),
        ("num_hidden_layers", 12),
        ("num_attention_heads", 12),
        ("intermediate_size", 3072),
        ("vocab_size", 50265),
        ("max_position_embeddings", 514),
        ("pad_token_id", 1),
        ("type_vocab_size", 1),
    )
    if err := _check_attrs(text, "text", text_checks):
        return err
    if getattr(config, "projection_dim", 512) != 512:
        return "unsupported projection_dim"
    return None


def _bind_args(
    sig: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any], allowed: frozenset[str]
) -> dict[str, Any] | str:
    try:
        bound = sig.bind(*args, **kwargs)
    except TypeError as exc:
        return f"argument binding failed: {exc}"
    bound.apply_defaults()
    result = dict(bound.arguments)
    extra = result.pop("kwargs", None)
    if isinstance(extra, Mapping):
        for k, v in extra.items():
            if k not in allowed:
                return f"unsupported kwarg {k!r}"
            result[k] = v
    for k in result:
        if k not in allowed:
            return f"unsupported argument {k!r}"
    return result


def _reshape_audio_hidden(state: Any) -> Any:
    b = int(state.shape[0])
    return (
        state.view(b, 4, 2, 8, 768)
        .permute(0, 4, 2, 1, 3)
        .contiguous()
        .reshape(b, 768, 2, 32)
    )


def _hf_common_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    first_param: Any,
    target: str,
    output_attentions: Any,
    output_hidden_states: Any,
    position_ids: Any,
    return_loss: Any,
) -> tuple[Any, Any] | str:
    if (output_attentions if output_attentions is not None else getattr(config, "output_attentions", False)):
        return "output_attentions=True"
    if (output_hidden_states if output_hidden_states is not None else getattr(config, "output_hidden_states", False)):
        return "output_hidden_states=True"
    if position_ids is not None:
        return "position_ids requires original"
    if return_loss:
        return "return_loss requires original"
    if getattr(model, "training", False) or torch.is_grad_enabled():
        return refused_context(model, "training or autograd enabled")
    dev = first_param.device
    if not supports_device(dev, target) or hooks.device_autocast_enabled(torch, dev):
        return f"requires {target.upper()} device 0 without autocast"
    dtype = first_param.dtype
    if dtype not in (torch.float16, torch.float32):
        return "unsupported model dtype"
    return dev, dtype


class _AudioLayers(PackedModel):
    """The audio part. The original fits its windows to the input, which always has the same size."""

    def __init__(self, torch: Any, holder: Any, config: Any) -> None:
        super().__init__(torch, holder, ignored=SwinWindows.NAMES)
        self._windows, self._side = SwinWindows(holder, config.depths), config.spec_size // config.patch_size

    def unchanged(self, model: Any) -> bool:
        return self._windows.as_loaded(self._side, self._side) and super().unchanged(model)


def _check_branch_watch(
    model: Any,
    orig_config: Any,
    backbone_attr: str,
    orig_backbone: Any,
    proj_attr: str,
    orig_proj: Any,
    branch_holder: Any,
    packed_branch: PackedModel,
) -> bool:
    return (
        getattr(model, "config", None) is orig_config
        and getattr(model, backbone_attr, None) is orig_backbone
        and getattr(model, proj_attr, None) is orig_proj
        and packed_branch.unchanged(branch_holder)
    )


def _check_audio_tensor(mel: Any, is_longer: Any, dev: Any, dtype: Any) -> str | None:
    if mel is None:
        return "input_features is None"
    if mel.device != dev or mel.dtype != dtype:
        return "input_features device or dtype mismatch"
    if mel.ndim != 4 or mel.shape[1] not in (1, 4) or mel.shape[2:] != (1001, 64):
        return f"unsupported input_features shape {tuple(mel.shape)}"
    if int(mel.shape[0]) < 1:
        return "empty audio batch"
    if is_longer is not None and (is_longer.device != dev or is_longer.numel() != int(mel.shape[0])):
        return "is_longer device or shape mismatch"
    return None


def _check_text_tensor(ids: Any, mask: Any, dev: Any, torch: Any) -> str | None:
    if ids is None:
        return "input_ids is None"
    if ids.device != dev or ids.dtype not in (torch.int32, torch.int64):
        return "input_ids device or dtype mismatch"
    if ids.ndim != 2 or int(ids.shape[0]) < 1 or not 1 <= int(ids.shape[1]) <= 512:
        return f"unsupported input_ids shape {tuple(ids.shape)}"
    if mask is not None and (mask.device != dev or tuple(mask.shape) != tuple(ids.shape)):
        return "attention_mask device or shape mismatch"
    return None


def _hf_audio_route(
    model: Any,
    config: Any,
    native: Any,
    audio_holder: Any,
    packed_audio: PackedModel,
    record: dict[str, Any],
    hooks: Any,
    torch: Any,
    target: str,
) -> Any:
    orig = model.get_audio_features
    orig_backbone, orig_proj = model.audio_model, model.audio_projection
    first_param = next(orig_backbone.parameters())
    ret_pooling = "BaseModelOutputWithPooling" in str(signature(orig).return_annotation)
    has_hidden = getattr(native, "supports_hidden", True)

    def _run(mel: Any, is_longer: Any, dtype: Any, return_dict: Any) -> Any:
        ret_dict = bool(config.use_return_dict if return_dict is None else return_dict)
        if not ret_pooling:
            return native.encode_audio_device(mel, is_longer, return_hidden=False, out_dtype=dtype)
        embeds, state = native.encode_audio_device(mel, is_longer, return_hidden=True, out_dtype=dtype)
        hidden = _reshape_audio_hidden(state)
        if not ret_dict:
            return (hidden, embeds)
        outputs = importlib.import_module("transformers.modeling_outputs")
        return outputs.BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=embeds)

    @wraps(orig)
    def get_audio_features(
        input_features: Any = None,
        is_longer: Any = None,
        attention_mask: Any = None,
        output_attentions: Any = None,
        output_hidden_states: Any = None,
        return_dict: Any = None,
        **extra: Any,
    ) -> Any:
        if extra or attention_mask is not None or (ret_pooling and not has_hidden):
            reason = (
                "audio attention_mask requires original"
                if attention_mask is not None
                else ("pooling output hidden_state requires original" if (ret_pooling and not has_hidden) else f"unsupported kwargs {sorted(extra)}")
            )
            return hooks.delegate(
                record, orig, reason, input_features=input_features, is_longer=is_longer,
                attention_mask=attention_mask, output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=return_dict, **extra,
            )
        common = _hf_common_gate(
            hooks, torch, model, config, first_param, target, output_attentions, output_hidden_states, None, None
        )
        if isinstance(common, str):
            return hooks.delegate(
                record, orig, common, input_features=input_features, is_longer=is_longer,
                attention_mask=attention_mask, output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=return_dict,
            )
        dev, dtype = common
        if err := _check_audio_tensor(input_features, is_longer, dev, dtype):
            return hooks.delegate(
                record, orig, err, input_features=input_features, is_longer=is_longer,
                attention_mask=attention_mask, output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=return_dict,
            )
        if not _check_branch_watch(
            model, config, "audio_model", orig_backbone, "audio_projection", orig_proj, audio_holder, packed_audio
        ):
            return hooks.delegate(
                record, orig, "layers, config, or weights changed after loading",
                input_features=input_features, is_longer=is_longer, attention_mask=attention_mask,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        return hooks.run_accelerated(record, "clap.get_audio_features", _run, input_features, is_longer, dtype, return_dict)

    return get_audio_features


def _hf_text_route(
    model: Any,
    config: Any,
    native: Any,
    text_holder: Any,
    packed_text: PackedModel,
    record: dict[str, Any],
    hooks: Any,
    torch: Any,
    target: str,
) -> Any:
    orig = model.get_text_features
    orig_backbone, orig_proj = model.text_model, model.text_projection
    first_param = next(orig_backbone.parameters())
    ret_pooling = "BaseModelOutputWithPooling" in str(signature(orig).return_annotation)
    has_hidden = getattr(native, "supports_hidden", True)

    def _run(ids: Any, mask: Any, dtype: Any, return_dict: Any) -> Any:
        ret_dict = bool(config.use_return_dict if return_dict is None else return_dict)
        if not ret_pooling:
            return native.encode_text_device(ids, mask, return_hidden=False, out_dtype=dtype)
        embeds, state = native.encode_text_device(ids, mask, return_hidden=True, out_dtype=dtype)
        if not ret_dict:
            return (state, embeds)
        outputs = importlib.import_module("transformers.modeling_outputs")
        return outputs.BaseModelOutputWithPooling(last_hidden_state=state, pooler_output=embeds)

    @wraps(orig)
    def get_text_features(
        input_ids: Any = None,
        attention_mask: Any = None,
        position_ids: Any = None,
        output_attentions: Any = None,
        output_hidden_states: Any = None,
        return_dict: Any = None,
        **extra: Any,
    ) -> Any:
        if extra or (ret_pooling and not has_hidden):
            reason = "pooling output hidden_state requires original" if (ret_pooling and not has_hidden) else f"unsupported kwargs {sorted(extra)}"
            return hooks.delegate(
                record, orig, reason,
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                return_dict=return_dict, **extra,
            )
        common = _hf_common_gate(
            hooks, torch, model, config, first_param, target, output_attentions, output_hidden_states, position_ids, None
        )
        if isinstance(common, str):
            return hooks.delegate(
                record, orig, common,
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        dev, dtype = common
        if err := _check_text_tensor(input_ids, attention_mask, dev, torch):
            return hooks.delegate(
                record, orig, err,
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        if not _check_branch_watch(
            model, config, "text_model", orig_backbone, "text_projection", orig_proj, text_holder, packed_text
        ):
            return hooks.delegate(
                record, orig, "layers, config, or weights changed after loading",
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        return hooks.run_accelerated(record, "clap.get_text_features", _run, input_ids, attention_mask, dtype, return_dict)

    return get_text_features


def _scores(model: Any, native: Any, torch: Any, ids: Any, mask: Any, mel: Any, is_longer: Any) -> Any:
    """Return the unrounded logits, without the hidden states."""
    wide = torch.float32
    audio = native.encode_audio_device(mel, is_longer, return_hidden=False, out_dtype=wide)
    # The few texts meet every clip, so a backend may compute them more exactly than the clips.
    options = getattr(native, "text_options", {})
    text = native.encode_text_device(ids, mask, return_hidden=False, out_dtype=wide, **options)
    logits = torch.matmul(audio, text.t()) * model.logit_scale_a.to(wide).exp()
    clap_mod = importlib.import_module("transformers.models.clap.modeling_clap")
    return clap_mod.ClapOutput(logits_per_audio=logits, text_embeds=text, audio_embeds=audio)


def _joint_output(
    model: Any,
    native: Any,
    torch: Any,
    ids: Any,
    mask: Any,
    mel: Any,
    is_longer: Any,
    dtype: Any,
    ret_dict: bool,
) -> Any:
    """Return what the forward of transformers returns for sounds and texts together."""
    if ret_dict and _scores_only.get() is model:
        return _scores(model, native, torch, ids, mask, mel, is_longer)
    audio_embeds, a_state = native.encode_audio_device(mel, is_longer, return_hidden=True, out_dtype=dtype)
    text_embeds, t_state = native.encode_text_device(ids, mask, return_hidden=True, out_dtype=dtype)
    a_hidden = _reshape_audio_hidden(a_state)
    a_pool = a_hidden.flatten(2).mean(-1)
    t_pool = model.text_model.pooler(t_state)
    logit_scale_t = model.logit_scale_t.exp()
    logit_scale_a = model.logit_scale_a.exp()
    logits_per_text = torch.matmul(text_embeds, audio_embeds.t()) * logit_scale_t
    logits_per_audio = torch.matmul(audio_embeds, text_embeds.t()) * logit_scale_a
    outputs = importlib.import_module("transformers.modeling_outputs")
    clap_mod = importlib.import_module("transformers.models.clap.modeling_clap")
    a_out = (
        outputs.BaseModelOutputWithPooling(last_hidden_state=a_hidden, pooler_output=a_pool)
        if ret_dict
        else (a_hidden, a_pool)
    )
    t_out = (
        outputs.BaseModelOutputWithPooling(last_hidden_state=t_state, pooler_output=t_pool)
        if ret_dict
        else (t_state, t_pool)
    )
    if not ret_dict:
        return (logits_per_audio, logits_per_text, text_embeds, audio_embeds, t_out, a_out)
    return clap_mod.ClapOutput(
        loss=None,
        logits_per_audio=logits_per_audio,
        logits_per_text=logits_per_text,
        text_embeds=text_embeds,
        audio_embeds=audio_embeds,
        text_model_output=t_out,
        audio_model_output=a_out,
    )


def _hf_forward_route(
    model: Any,
    config: Any,
    native: Any,
    audio_holder: Any,
    packed_audio: PackedModel,
    text_holder: Any,
    packed_text: PackedModel,
    record: dict[str, Any],
    hooks: Any,
    torch: Any,
    target: str,
) -> Any:
    orig = model.forward
    sig = signature(orig)
    orig_a, orig_ap = model.audio_model, model.audio_projection
    orig_t, orig_tp = model.text_model, model.text_projection
    first_param = next(orig_a.parameters())
    allowed = frozenset(
        {
            "input_ids",
            "input_features",
            "is_longer",
            "attention_mask",
            "position_ids",
            "return_loss",
            "output_attentions",
            "output_hidden_states",
            "return_dict",
        }
    )

    _run = partial(_joint_output, model, native, torch)

    @wraps(orig)
    def forward(*args: Any, **kwargs: Any) -> Any:
        bound = _bind_args(sig, args, kwargs, allowed)
        if isinstance(bound, str):
            return hooks.delegate(record, orig, bound, *args, **kwargs)
        common = _hf_common_gate(
            hooks, torch, model, config, first_param, target,
            bound.get("output_attentions"), bound.get("output_hidden_states"),
            bound.get("position_ids"), bound.get("return_loss"),
        )
        if isinstance(common, str):
            return hooks.delegate(record, orig, common, *args, **kwargs)
        dev, dtype = common
        mel, is_longer = bound.get("input_features"), bound.get("is_longer")
        ids, mask = bound.get("input_ids"), bound.get("attention_mask")
        if err := _check_audio_tensor(mel, is_longer, dev, dtype):
            return hooks.delegate(record, orig, err, *args, **kwargs)
        if err := _check_text_tensor(ids, mask, dev, torch):
            return hooks.delegate(record, orig, err, *args, **kwargs)
        if not (
            _check_branch_watch(model, config, "audio_model", orig_a, "audio_projection", orig_ap, audio_holder, packed_audio)
            and _check_branch_watch(model, config, "text_model", orig_t, "text_projection", orig_tp, text_holder, packed_text)
        ):
            return hooks.delegate(record, orig, "layers, config, or weights changed after loading", *args, **kwargs)
        ret_dict = hooks.return_model_output(config, bound)
        return hooks.run_accelerated(record, "clap.forward", _run, ids, mask, mel, is_longer, dtype, ret_dict)

    return forward


# The models with kernels. The feature extractor knows no model, so this tells it which card is in use.
_attached: WeakSet[Any] = WeakSet()
# The model whose call comes from the zero-shot pipeline, which reads nothing but `logits_per_audio`.
_scores_only: ContextVar[Any] = ContextVar("tinyfused_clap_scores_only", default=None)


def _pipeline_forward(original: Callable[..., Any]) -> Callable[..., Any]:
    """Tell the model that only its logits are wanted.

    The pipeline makes probabilities of them at once. Logits in FP16 are up to 1/64 apart, which alone moves a
    probability by 1%, so they stay in FP32. The hidden states, which nobody reads, are not copied.
    """

    @wraps(original)
    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        model = self.model
        stock = type(self).__module__ == "transformers.pipelines.zero_shot_audio_classification"
        if not stock or model not in _attached or model._forward_hooks:
            return original(self, *args, **kwargs)
        token = _scores_only.set(model)
        try:
            return original(self, *args, **kwargs)
        finally:
            _scores_only.reset(token)

    return forward


@cache
def _workers(_process: int) -> ThreadPoolExecutor:  # one pool per process: threads do not survive a fork
    return ThreadPoolExecutor(min(4, os.cpu_count() or 1), thread_name_prefix="tinyfused-clap")


def log_mel_on_host(_device: Any, wave: Any, size: int, hop: int, filters: Any) -> Any:
    """Return `[frames, bands]` in decibels, equal to the library bit for bit, or None where it has to do it itself.

    The steps, their precision and the FFT are those of the library. It takes the frames one at a time in Python;
    here a block of them goes through NumPy at once, and four threads share the blocks.
    """
    import numpy as np

    half, block = size // 2, 128
    if (
        not isinstance(wave, np.ndarray)
        or wave.ndim != 1
        or wave.dtype not in (np.float32, np.float64)
        or wave.size <= half
        or not isinstance(filters, np.ndarray)
        or filters.shape[0] != half + 1
    ):
        return None
    padded = np.pad(wave.astype(np.float64), half, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    window = np.hanning(size + 1)[:-1]
    out = np.empty((len(frames), filters.shape[1]), np.float32)

    def fill(start: int) -> None:
        spectrum = np.fft.rfft(frames[start : start + block] * window).astype(np.complex64)
        parts = spectrum.view(np.float32).reshape(*spectrum.shape, 2).astype(np.float64)
        np.square(parts, out=parts)
        mel = (parts[..., 0] + parts[..., 1]) @ filters
        out[start : start + block] = 10.0 * np.log10(np.maximum(1e-10, mel))

    for _ in _workers(os.getpid()).map(fill, range(0, len(frames), block)):
        pass
    return out


def _features(log_mel: Callable[..., Any]) -> Callable[[Callable[..., Any]], Any]:
    """Compute the spectrogram of the feature extractor with `log_mel` while a model is attached.

    The library walks over the frames in Python, which on a graphics card takes ten times as long as the whole network.
    """

    def make(original: Callable[..., Any]) -> Any:
        @wraps(original)
        def extract(self: Any, waveform: Any, mel_filters: Any = None) -> Any:
            for model in list(_attached):
                if type(self).__name__ != "ClapFeatureExtractor":
                    break
                device = next(model.parameters()).device
                values = log_mel(device, waveform, self.fft_window_size, self.hop_length, mel_filters)
                if values is not None:
                    return values
            return original(self, waveform, mel_filters)

        return extract

    return make


def _hf_setup(
    hooks: Any,
    hf_loader: Callable[..., Any],
    target: str,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("ClapModel has no config")
    if mismatch := _hf_config_mismatch(config):
        raise ValueError(f"unsupported ClapModel config: {mismatch}")
    native = hf_loader(model, ref, options)
    torch = hooks.torch_module()
    _attached.add(model)
    audio_holder = torch.nn.ModuleDict({"b": model.audio_model, "p": model.audio_projection})
    text_holder = torch.nn.ModuleDict({"b": model.text_model, "p": model.text_projection})
    packed_audio = _AudioLayers(torch, audio_holder, config.audio_config)
    packed_text = PackedModel(torch, text_holder)
    record.update(arch="clap_htsat_fused", model_class=type(model).__name__, precision="fp16", effective_precision="fp16")
    routes: dict[str, Any] = {
        "get_audio_features": _hf_audio_route(model, config, native, audio_holder, packed_audio, record, hooks, torch, target),
        "get_text_features": _hf_text_route(model, config, native, text_holder, packed_text, record, hooks, torch, target),
    }
    if getattr(native, "supports_hidden", True):
        routes["forward"] = _hf_forward_route(
            model, config, native, audio_holder, packed_audio, text_holder, packed_text, record, hooks, torch, target
        )
    return native, routes


def install(
    patches: Any,
    hooks: Any,
    loader: Callable[..., Any],
    *,
    hf_loader: Callable[..., Any] | None = None,
    log_mel: Callable[..., Any] | None = None,
    target: str = "cuda",
) -> bool:
    implicit: WeakValueDictionary[int, Any] = WeakValueDictionary()

    def constructor(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def initialize(model: Any, *args: Any, **kwargs: Any) -> None:
            original(model, *args, **kwargs)
            device = args[1] if len(args) > 1 else kwargs.get("device")
            if device is None:
                implicit[id(model)] = model
            else:
                implicit.pop(id(model), None)

        return initialize

    def checkpoint(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def load_checkpoint(model: Any, *args: Any, **kwargs: Any) -> Any:
            patches.detach(model)
            result = original(model, *args, **kwargs)

            def prepare(obj: Any) -> Any:
                return loader(obj, implicit=implicit.get(id(obj)) is obj)

            patches.load(model, lambda record: _setup(model, record, hooks, prepare))
            return result

        return load_checkpoint

    targets: list[tuple[str, str, str, Any]] = [
        ("laion_clap", "CLAP_Module", "load_ckpt", checkpoint),
        ("laion_clap", "CLAP_Module", "__init__", constructor),
    ]
    if hf_loader is not None:
        hf_patch = patches.loader(
            lambda model, ref, args, options, record: _hf_setup(
                hooks, hf_loader, target, model, ref, args, options, record
            ),
            matches=lambda model, _ref: type(model).__name__ == "ClapModel",
        )
        targets.extend(
            (
                ("transformers", "ClapModel", "from_pretrained", hf_patch),
                ("transformers", "AutoModel", "from_pretrained", hf_patch),
                ("transformers", "ZeroShotAudioClassificationPipeline", "_forward", _pipeline_forward),
                *_sound_files.targets("ZeroShotAudioClassificationPipeline"),
            )
        )
        if log_mel is not None:
            targets.append(("transformers", "ClapFeatureExtractor", "_np_extract_fbank_features", _features(log_mel)))
    return bool(patches.install(*targets))
