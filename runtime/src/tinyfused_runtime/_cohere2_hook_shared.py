# SPDX-License-Identifier: MIT
"""Shared implementation of the transformers Cohere ASR v2 drop-in hook.

Each backend package's ``_cohere2_hook`` owns its isolated state (``_AUTO``,
``_PATCH``, ``_ACTIVATION``) and passes itself as ``mod`` so monkeypatches and
per-backend ``_dropin`` state stay isolated.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from tinyfused_runtime._hook_pipeline import run_guarded_native
from tinyfused_runtime._model_watch import LoadedWeights
from tinyfused_runtime._protocols import Cohere2HookModule


def generation_supported(
    mod: Cohere2HookModule, model_config: Any, config: Any, options: dict[str, Any]
) -> bool:
    forced_tokens = (
        getattr(config, "forced_bos_token_id", None),
        getattr(config, "forced_eos_token_id", None),
    )
    return (
        mod.generation_options_supported(
            # The processor returns audio_chunk_index; upstream generate
            # absorbs it unused (prepare_inputs_for_generation).
            options,
            "decoder_input_ids",
            "max_length",
            "audio_chunk_index",
        )
        and mod.generation_settings_supported(config)
        and not mod.generation_setting(config, options, "do_sample", False)
        and mod.generation_setting(config, options, "num_beams", 1) == 1
        and mod.generation_setting(config, options, "num_return_sequences", 1) == 1
        and getattr(config, "min_new_tokens", None) in (None, 0)
        and forced_tokens == (None, None)
        and all(
            getattr(config, name, None) == getattr(model_config, name, None)
            for name in ("pad_token_id", "eos_token_id", "decoder_start_token_id")
        )
    )


def stock_placement(torch: Any, config: Any, options: dict[str, Any]) -> Any:
    """Device and dtype ``from_pretrained(**options)`` gives before any move."""
    device_map = options.get("device_map")
    device = torch.device(
        str(device_map)
        if device_map is not None
        and not isinstance(device_map, dict)
        and str(device_map) != "auto"
        else "cpu"
    )
    requested = options.get("dtype", options.get("torch_dtype", "auto"))
    if requested in (None, "auto"):
        requested = getattr(config, "dtype", None) or getattr(
            config, "torch_dtype", None
        )
    if isinstance(requested, str):
        requested = getattr(torch, requested, None)
    return device, requested if requested is not None else torch.float32


def checkpoint_dir(path: pathlib.Path) -> bool:
    return (path / "model.safetensors").exists() and (path / "config.json").exists()


def resolve_model_dir(
    mod: Cohere2HookModule, hf_id_or_path: Any, options: dict[str, Any]
) -> pathlib.Path:
    """Return the checkpoint stock ``from_pretrained`` loads, honoring its options."""
    path = pathlib.Path(mod.snapshot_path(hf_id_or_path, None, options))
    if not mod._checkpoint_dir(path):
        raise FileNotFoundError(f"{path} has no model.safetensors and config.json")
    return path


class LazyCohereAsrV2:
    """Methods of the drop-in model; ``install`` mixes them over the upstream class.

    The subclass carries ``_tf_hook``, ``_tf_torch``, ``_tf_base``,
    ``_tf_original`` (the stock ``from_pretrained`` function) and ``_tf_active``
    as class attributes, so this module imports neither torch nor transformers.
    """

    _tf_hook: Cohere2HookModule
    _tf_torch: Any
    _tf_base: Any
    _tf_original: Callable[..., Any]
    _tf_active: Callable[[], bool]

    def __init__(
        self,
        cfg_obj: Any,
        native: Any,
        status: dict[str, Any],
        hf_id: str | pathlib.Path,
        orig_args: tuple[Any, ...],
        orig_kwargs: dict[str, Any],
        gen_cfg: Any,
    ) -> None:
        torch = self._tf_torch
        torch.nn.Module.__init__(self)
        self.config = cfg_obj
        self.generation_config = gen_cfg
        self.tinyfused = status
        self._tf_bm = native
        self._tf_hf_id = hf_id
        self._tf_orig_args = orig_args
        self._tf_orig_kwargs = orig_kwargs
        self._tf_torch_fallback: Any = None
        self._tf_loaded: Any = None
        # Report the placement stock would have, and replay every move on
        # the original when a fallback first builds it.
        self._tf_device, self._tf_dtype = stock_placement(torch, cfg_obj, orig_kwargs)
        self._tf_moves: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    @property
    def device(self) -> Any:
        return self._tf_device

    @property
    def dtype(self) -> Any:
        return self._tf_dtype

    def _tf_move(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self._tf_moves.append((name, args, kwargs))
        if self._tf_torch_fallback is not None:
            getattr(self._tf_torch_fallback, name)(*args, **kwargs)
        return self

    def to(self, *args: Any, **kwargs: Any) -> Any:
        torch = self._tf_torch
        for a in (*args, kwargs.get("device"), kwargs.get("dtype")):
            if isinstance(a, (str, torch.device)):
                self._tf_device = torch.device(a)
            elif isinstance(a, torch.dtype):
                self._tf_dtype = a
        return self._tf_move("to", *args, **kwargs)

    def half(self) -> Any:
        self._tf_dtype = self._tf_torch.float16
        return self._tf_move("half")

    def float(self) -> Any:
        self._tf_dtype = self._tf_torch.float32
        return self._tf_move("float")

    def train(self, mode: bool = True) -> Any:
        object.__setattr__(self, "training", mode)
        return self._tf_move("train", mode)

    def eval(self) -> Any:
        return self.train(False)

    def _ensure_torch(self) -> Any:
        if self._tf_torch_fallback is None:
            m = self._tf_original(
                self._tf_base,
                self._tf_hf_id,
                *self._tf_orig_args,
                **self._tf_orig_kwargs,
            )
            for name, args, kwargs in self._tf_moves:
                getattr(m, name)(*args, **kwargs)
            self._tf_loaded = LoadedWeights(m)
            self._tf_torch_fallback = m
        return self._tf_torch_fallback

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self._tf_hook.note_delegation(
            self.tinyfused, "forward() runs the original", engine="cohere2"
        )
        return self._ensure_torch()(*args, **kwargs)

    def _stock_generate(
        self, input_features: Any, attention_mask: Any, kwargs: dict[str, Any]
    ) -> Any:
        live = self._tf_active()
        self._tf_hook.note_delegation(
            self.tinyfused,
            "generate options or inputs" if live else "inactive",
            warn=live,
            engine="cohere2",
        )
        return self._uncounted_generate(input_features, attention_mask, kwargs)

    def _uncounted_generate(self, input_features: Any, attention_mask: Any, kwargs: dict[str, Any]) -> Any:
        fb = self._ensure_torch()
        if input_features is not None:
            input_features = input_features.to(fb.device, dtype=fb.dtype)
        if attention_mask is not None:
            attention_mask = attention_mask.to(fb.device)
        if kwargs.get("decoder_input_ids") is not None:
            kwargs["decoder_input_ids"] = kwargs["decoder_input_ids"].to(fb.device)
        if kwargs.get("generation_config") is None:
            kwargs["generation_config"] = self.generation_config
        return fb.generate(
            input_features=input_features, attention_mask=attention_mask, **kwargs
        )

    def _native_generate(
        self,
        input_features: Any,
        attention_mask: Any,
        kwargs: dict[str, Any],
        limit: int,
    ) -> Any:
        mod = self._tf_hook
        torch = self._tf_torch
        prompts = kwargs["decoder_input_ids"]
        features = input_features.detach().cpu().to(dtype=torch.float32)
        mask = attention_mask
        pad_id = int(self.config.pad_token_id)
        try:
            seqs, tot_enc, tot_dec, tot_toks = mod._decode_batch(
                self._tf_bm,
                np.ascontiguousarray(features.numpy()),
                None if mask is None else mask.detach().to(device="cpu").numpy(),
                prompts.detach().to(device="cpu").numpy(),
                pad_id,
                int(self.config.eos_token_id),
                limit,
            )
        except Exception as exc:
            mod.accelerator_failed(self.tinyfused, exc, "cohere2 generate")
        out = torch.full(
            (len(seqs), max(len(s) for s in seqs)),
            pad_id,
            dtype=torch.long,
            device=prompts.device,
        )
        for b, s in enumerate(seqs):
            out[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=prompts.device)
        mod.count_accelerated(self.tinyfused)
        self.tinyfused["last_ms_enc"] = tot_enc
        self.tinyfused["last_ms_dec"] = tot_dec
        self.tinyfused["last_tok_s"] = (
            (tot_toks / (tot_dec / 1000.0)) if tot_dec > 0 else 0.0
        )
        return out

    def _can_run_native(
        self, input_features: Any, attention_mask: Any, kwargs: dict[str, Any]
    ) -> bool:
        mod = self._tf_hook
        cohere2 = mod._cohere2
        if not self._tf_active():
            return False
        stock = self._tf_torch_fallback  # the program can reach it as a layer of this model
        if stock is not None and not self._tf_loaded.same(stock):
            return False
        if mod._dropin._BACKEND == "cuda" and not cohere2.supports_device(None, "cuda"):
            return False
        if not mod._generation_supported(self.config, self.generation_config, kwargs):
            return False
        return bool(
            cohere2.valid_inputs(
                self._tf_torch,
                self.config,
                input_features,
                kwargs.get("decoder_input_ids"),
                attention_mask,
            )
        )

    def generate(
        self, input_features: Any = None, attention_mask: Any = None, **kwargs: Any
    ) -> Any:
        def prepare() -> int | None:
            if not self._can_run_native(input_features, attention_mask, kwargs):
                return None
            return self._tf_hook._cohere2.token_budget(
                self.generation_config, kwargs, kwargs["decoder_input_ids"].shape[1]
            )

        with self._tf_torch.no_grad():
            return run_guarded_native(
                lambda: self._stock_generate(input_features, attention_mask, kwargs),
                prepare,
                lambda limit: self._tf_hook._dropin.or_original(
                    self.tinyfused,
                    lambda: self._native_generate(input_features, attention_mask, kwargs, limit),
                    lambda: self._uncounted_generate(input_features, attention_mask, kwargs),
                ),
            )


def open_checkpoint(
    mod: Cohere2HookModule,
    open_handle: Callable[[pathlib.Path], Any],
    hf_id: Any,
    options: dict[str, Any],
) -> tuple[Any, pathlib.Path | None, str | None]:
    """Return ``(native, model_dir, None)``, or ``(None, None, reason)`` to stay stock."""
    try:
        mdir = mod._resolve_model_dir(hf_id, options)
    except Exception as exc:  # the reason keeps the cause: auth, network, missing files
        return (
            None,
            None,
            f"could not locate the checkpoint: {type(exc).__name__}: {exc}",
        )
    cfg_dict = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    ok, reason = mod._config_is_compatible(cfg_dict)
    if not ok:
        return None, None, reason
    try:
        if mod._dropin._BACKEND == "cuda" and not mod._cohere2.supports_device(
            None, "cuda"
        ):
            return None, None, "Cohere requires the default GPU"
        if not mod._cohere2.qualified_snapshot(mod._dropin, mdir):
            return None, None, "unqualified Cohere Nano checkpoint"
        return open_handle(mdir), mdir, None
    except Exception as exc:
        return None, None, f"native init failed: {exc}"


def load(
    mod: Cohere2HookModule,
    model_class: Any,
    open_handle: Callable[[pathlib.Path], Any],
    status: dict[str, Any],
    lazy_torch: bool,
    call: tuple[Any, Any, tuple[Any, ...], dict[str, Any]],
) -> Any:
    """Build the drop-in model for one ``from_pretrained`` call, or the original."""
    from transformers import (  # type: ignore[import-not-found]
        CohereAsrV2Config,
        GenerationConfig,
    )

    cls, hf_id, model_args, kwargs = call
    native, mdir, reason = mod._open_checkpoint(open_handle, hf_id, kwargs)
    if native is None or mdir is None:
        m = model_class._tf_original(cls, hf_id, *model_args, **kwargs)
        status["reason"] = mod.warn_load_fallback("cohere2", reason)
        m.tinyfused = status
        return m

    cfg_obj = CohereAsrV2Config.from_pretrained(mdir, local_files_only=True)
    try:
        gen_cfg = GenerationConfig.from_pretrained(mdir, local_files_only=True)
    except Exception:
        gen_cfg = GenerationConfig.from_model_config(cfg_obj)

    status.update(accelerated=True, path="tinyfused", device=native.device_name)
    model = model_class(cfg_obj, native, status, hf_id, model_args, kwargs, gen_cfg)
    if not lazy_torch:
        model._ensure_torch()
    return model


def publish(mod: Cohere2HookModule, patch: Any, activation: Any) -> bool | None:
    with mod.commit_install("cohere2") as allowed:
        if not allowed or activation is not mod._ACTIVATION:
            return False
        if mod._PATCH is None:
            mod._PATCH = patch
            try:
                patch.apply()
            except Exception:
                patch.restore()
                mod._PATCH = None
                raise
    return None


def install(
    mod: Cohere2HookModule,
    open_handle: Callable[[pathlib.Path], Any],
    *,
    record: dict[str, Any],
    lazy_torch: bool,
) -> bool | None:
    """Patch ``CohereAsrV2ForConditionalGeneration.from_pretrained`` (idempotent)."""
    if mod._PATCH is not None:
        return None
    if mod._dropin._AUTO_UPSTREAM.get() is not None:
        setup = mod._cohere2.setup(mod._dropin, mod._generation_supported, open_handle)
        return mod._AUTO.install(
            (
                "transformers",
                "CohereAsrV2ForConditionalGeneration",
                "from_pretrained",
                mod._AUTO.loader(setup, matches=mod._cohere2.original_model),
            )
        )
    import torch  # type: ignore[import-not-found]
    from transformers import CohereAsrV2ForConditionalGeneration

    base = CohereAsrV2ForConditionalGeneration
    if not mod.ordinary_attribute(base, "from_pretrained"):
        return False
    original_from_pretrained = base.from_pretrained.__func__
    activation = mod._ACTIVATION

    def active() -> bool:
        return activation.active and mod._eligible(("cohere2",), "transformers")

    model_class = type(
        "TinyfusedCohereAsrV2",
        (mod._LazyCohereAsrV2, base),
        {
            "__doc__": "Zero-PyTorch-RAM drop-in subclass of "
            "CohereAsrV2ForConditionalGeneration.",
            "_tf_hook": mod,
            "_tf_torch": torch,
            "_tf_base": base,
            "_tf_original": staticmethod(original_from_pretrained),
            "_tf_active": staticmethod(active),
        },
    )

    def patched_from_pretrained(
        cls: Any, pretrained_model_name_or_path: Any, *model_args: Any, **kwargs: Any
    ) -> Any:
        if not active():
            # not a gate: the hook is inactive or disabled; load the original.
            return original_from_pretrained(
                cls, pretrained_model_name_or_path, *model_args, **kwargs
            )
        status: dict[str, Any] = {
            "accelerated": False,
            "path": "original",
            **record,
            "lazy_torch": lazy_torch,
            "reason": None,
            "calls": {"accelerated": 0, "original": 0},
        }
        call = (cls, pretrained_model_name_or_path, model_args, kwargs)
        return mod._load(model_class, open_handle, status, lazy_torch, call)

    patch = mod.prepare_attr_patch(
        base, "from_pretrained", classmethod(patched_from_pretrained)
    )
    return mod._publish(patch, activation)


def uninstall(mod: Cohere2HookModule) -> None:
    """Restore the original attribute exactly; idempotent."""
    mod._ACTIVATION.invalidate()
    mod._ACTIVATION = mod.Activation()
    if mod._PATCH is not None:
        mod._PATCH.restore()
        mod._PATCH = None
    mod._AUTO.uninstall()
