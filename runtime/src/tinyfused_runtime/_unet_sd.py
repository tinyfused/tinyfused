# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for diffusers UNet2DConditionModel (SD1.5/SDXL/ControlNet).

SD VAE decoding (AutoencoderKL) intentionally delegates to original PyTorch:
on idle RTX 3090, even with tiled Winograd F(2x2, 3x3) and blocked 1024px
mid-attention, native VAE decode reaches 1.08x at 512px and 0.97x at 1024px
(below the 1.2x keep threshold).

One step of UNet2DConditionModel in FP16, one picture with guidance (B=2), here
against torch.compile (reduce-overhead) in channels_last:

- SD 1.5 at 512px: T4 73 against 104 ms, L4 40 against 46 ms, A10G 31 against
  38 ms, A100 16 against 15 ms.
- SDXL at 1024px: T4 580 against 708 ms, L4 265 against 350 ms, A100 86 against
  86 ms.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Iterator, Mapping
from functools import wraps
from pathlib import Path
from typing import Any

from ._vision import PackedModel

_UNET_ALLOWED_KWARGS = frozenset(
    {
        "sample",
        "timestep",
        "encoder_hidden_states",
        "class_labels",
        "timestep_cond",
        "attention_mask",
        "cross_attention_kwargs",
        "added_cond_kwargs",
        "down_block_additional_residuals",
        "mid_block_additional_residual",
        "down_intrablock_additional_residuals",
        "encoder_attention_mask",
        "return_dict",
    }
)

_UNET_FORBIDDEN_NON_NONE = (
    "class_labels",
    "timestep_cond",
    "attention_mask",
    "cross_attention_kwargs",
    "down_intrablock_additional_residuals",
    "encoder_attention_mask",
)

_STANDARD_ATTN_PROCS = frozenset(
    {
        "AttnProcessor",
        "AttnProcessor2_0",
        "XFormersAttnProcessor",
        "SlicedAttnProcessor",
    }
)


def _has_custom_adapters(model: Any) -> bool:
    if getattr(model, "_hf_peft_config_loaded", False) or getattr(
        model, "peft_config", None
    ):
        return True
    procs = getattr(model, "attn_processors", None)
    if isinstance(procs, Mapping):
        for proc in procs.values():
            if type(proc).__name__ not in _STANDARD_ATTN_PROCS:
                return True
    return any(
        getattr(mod, "lora_layer", None) is not None for mod in model.modules()
    )


def _prepare_timestep(torch: Any, timestep: Any, batch: int, device: Any) -> Any | None:
    if isinstance(timestep, (int, float)):
        return torch.full((batch,), float(timestep), device=device, dtype=torch.float32)
    if not isinstance(timestep, torch.Tensor):
        return None
    ts = timestep.to(device=device, dtype=torch.float32)
    if ts.ndim == 0:
        return ts.expand(batch).contiguous()
    if ts.ndim == 1 and ts.shape[0] == 1:
        return ts.expand(batch).contiguous()
    if ts.ndim == 1 and ts.shape[0] == batch:
        return ts.contiguous()
    return None


def _prepare_sdxl_add_emb(
    torch: Any, model: Any, added_cond_kwargs: Any, dtype: Any, device: Any, batch: int
) -> tuple[str | None, Any | None]:
    if not isinstance(added_cond_kwargs, Mapping):
        return "SDXL requires added_cond_kwargs", None
    if added_cond_kwargs.keys() - {"text_embeds", "time_ids"}:
        return f"unsupported added_cond_kwargs {sorted(added_cond_kwargs)}", None
    text_embeds = added_cond_kwargs.get("text_embeds")
    time_ids = added_cond_kwargs.get("time_ids")
    if not (isinstance(text_embeds, torch.Tensor) and isinstance(time_ids, torch.Tensor)):
        return "missing text_embeds or time_ids", None
    if text_embeds.shape[0] != batch or time_ids.shape[0] != batch:
        return "added_cond_kwargs batch mismatch", None
    time_embeds = model.add_time_proj(time_ids.flatten())
    time_embeds = time_embeds.reshape((batch, -1)).to(device=device, dtype=dtype)
    emb = torch.concat([text_embeds.to(device=device, dtype=dtype), time_embeds], dim=-1)
    return None, emb


def _check_ctrl_residuals(
    torch: Any,
    down_res: Any,
    mid_res: Any,
    batch: int,
    device: Any,
) -> str | None:
    if down_res is not None and mid_res is None:
        return "down-only additional residuals use diffusers T2I-Adapter intrablock semantics"
    if mid_res is not None and (
        not isinstance(mid_res, torch.Tensor)
        or mid_res.ndim != 4
        or mid_res.shape[0] != batch
        or mid_res.device != device
    ):
        return "invalid mid_block_additional_residual"
    if down_res is not None and (
        not isinstance(down_res, (tuple, list))
        or not all(
            isinstance(t, torch.Tensor)
            and t.ndim == 4
            and t.shape[0] == batch
            and t.device == device
            for t in down_res
        )
    ):
        return "invalid down_block_additional_residuals"
    return None


def _unet_inputs_err(
    torch: Any,
    backend: Any,
    model: Any,
    native: Any,
    sample: Any,
    ctx: Any,
    call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[str | None, Any]:
    if call_args or (kwargs.keys() - _UNET_ALLOWED_KWARGS):
        return f"unsupported kwargs {sorted(kwargs)}", None
    if any(kwargs.get(k) is not None for k in _UNET_FORBIDDEN_NON_NONE):
        return "unsupported conditioning/mask kwarg", None
    if _has_custom_adapters(model):
        return "custom attention processor or LoRA adapter active", None
    dtype = backend.inference_dtype(torch, model, sample)
    if dtype not in (torch.float16, torch.float32) or not sample.is_cuda:
        return "sample must be CUDA FP16/FP32 in inference mode", None
    if sample.ndim != 4 or sample.shape[1] != native.in_c or not all(sample.shape):
        return f"invalid sample shape {tuple(sample.shape)}", None
    if sample.device != backend.model_device(model):
        return "sample device differs from model", None
    if (
        not isinstance(ctx, torch.Tensor)
        or ctx.ndim != 3
        or ctx.shape[0] != sample.shape[0]
        or ctx.shape[2] != native.ctx_dim
        or ctx.device != sample.device
    ):
        return "invalid encoder_hidden_states", None
    return None, dtype


def _unet_s1_reason(model: Any, sample: Any, fused_convs: bool = False) -> str | None:
    """Gate compact UNets (all B), UNets at B >= 4, and full-res SDXL (>=128x128) per Spec S1.

    ``fused_convs``: the 3x3 convolutions run in one kernel each. With them the last two sizes stay here.
    """
    batch = int(sample.shape[0])
    cfg = getattr(model, "config", None)
    if (
        not fused_convs
        and getattr(cfg, "addition_embed_type", None) == "text_time"
        and int(sample.shape[2]) * int(sample.shape[3]) >= 128 * 128
    ):
        return f"SDXL high-res B={batch} delegates to stock (S1)"
    if getattr(cfg, "layers_per_block", 2) == 1:
        return (
            f"compact UNet (layers_per_block=1) B={batch} delegates to stock "
            "(S1 torch.compile faster)"
        )
    if batch >= 4 and not fused_convs:
        return f"UNet B={batch} delegates to stock (S1 torch.compile faster)"
    return None


def _has_fused_convs(torch: Any, model: Any, sample: Any, dtype: Any) -> bool:
    """Whether the engine runs the 3x3 convolutions of the large levels in one kernel each.

    It needs tensor cores with 16-bit products, FP16 weights, the widths of SD and SDXL, and levels that are a
    multiple of 16: the two largest of SD, all three of SDXL, which has most of its work in the smallest.
    """
    cfg = getattr(model, "config", None)
    step = 64 if getattr(cfg, "addition_embed_type", None) == "text_time" else 32
    return (
        dtype == torch.float16
        and tuple(getattr(cfg, "block_out_channels", None) or ())[:3] == (320, 640, 1280)
        and int(sample.shape[2]) % step == 0
        and int(sample.shape[3]) % step == 0
        and torch.cuda.get_device_capability(sample.device) >= (7, 5)
    )


# The matrices of a transformer block: their names in the pack and in the model.
_MATRICES = {
    "sa.q": "attn1.to_q",
    "sa.k": "attn1.to_k",
    "sa.v": "attn1.to_v",
    "sa.o": "attn1.to_out.0",
    "xa.q": "attn2.to_q",
    "xa.k": "attn2.to_k",
    "xa.v": "attn2.to_v",
    "xa.o": "attn2.to_out.0",
    "ff1.w": "ff.net.0.proj",
    "ff2.w": "ff.net.2",
}


def _matrices(model: Any) -> Iterator[tuple[str, Any]]:
    """The layers whose weights the pack holds as the model does, each with its name there."""
    times = {"te": "time_embedding", "ae": "add_embedding"}
    for name, embedding in times.items():
        if (layers := getattr(model, embedding, None)) is not None:
            yield f"{name}1.w", layers.linear_1
            yield f"{name}2.w", layers.linear_2
    places = [(f"D{s}", block) for s, block in enumerate(model.down_blocks)]
    places += [("M", model.mid_block)] if model.mid_block is not None else []
    places += [(f"U{s}", block) for s, block in enumerate(model.up_blocks)]
    for place, block in places:
        for r, resnet in enumerate(block.resnets):
            yield f"{place}.R{r}.t.w", resnet.time_emb_proj
            if resnet.conv_shortcut is not None:
                yield f"{place}.R{r}.sk.w", resnet.conv_shortcut
        for r, tf in enumerate(getattr(block, "attentions", None) or ()):
            yield f"{place}.A{r}.pin.w", tf.proj_in
            yield f"{place}.A{r}.pout.w", tf.proj_out
            for i, layers in enumerate(tf.transformer_blocks):
                for name, path in _MATRICES.items():
                    yield f"{place}.A{r}.B{i}.{name}", layers.get_submodule(path)


class _OneCopy:
    """Let the layers of the model read their matrices from the memory of the engine.

    These are 4.5 of the 5.1 GB of SDXL. With two copies of them the pipe does not fit on a card with 16 GB. The 3x3
    convolutions stay double, because the pack has their numbers in another order. A layer changes over only if the
    engine has exactly its values, so the original still computes the same. A model that goes to another place or type
    has memory of its own again, and changes over once it is back.
    """

    def __init__(self, torch: Any, model: Any, native: Any) -> None:
        self._torch = torch
        self._native = native
        self._layers = list(_matrices(model))
        self._seen = 0

    def _own(self, weight: Any) -> bool:
        """Whether these are plain FP16 numbers on the card. Quantized and offloaded weights stay as they are."""
        torch = self._torch
        plain = type(weight) is torch.nn.Parameter and weight.is_cuda
        return plain and weight.dtype == torch.float16 and not weight.is_inference()

    def take(self) -> str | None:
        """Change over, or return why the engine cannot run. After that a call costs one look at an address."""
        if getattr(self._native, "_handle", True) is None:
            return "the engine is closed"
        first = self._layers[0][1].weight
        if not self._own(first) or first.data_ptr() == self._seen:
            return None
        torch = self._torch
        # Tensors made in inference mode have no version counter, and the check of the weights needs it.
        with torch.inference_mode(False), torch.no_grad():
            try:
                freed = self._change(list(self._pairs()))
            except Exception as exc:  # noqa: BLE001 - nothing has changed and nothing runs yet, so the original can answer
                return f"the weights of the engine cannot be read: {exc}"
        self._seen = self._layers[0][1].weight.data_ptr()
        if freed:  # The engine does not allocate through PyTorch.
            torch.cuda.empty_cache()
        return None

    def _pairs(self) -> Iterator[tuple[Any, Any]]:
        """Each weight for which the engine has exactly the values of the model, and the tensor of the engine."""
        for name, layer in self._layers:
            old = layer.weight
            if not self._own(old):
                continue
            new = self._native.weight(name, old.shape)
            if new is not None and new.device == old.device and self._torch.equal(new, old):
                yield old, new

    @staticmethod
    def _change(pairs: list[tuple[Any, Any]]) -> bool:
        """Let every weight read its new memory. After an error or an interrupt each has its own again."""
        own = []
        try:
            for weight, new in pairs:
                own.append((weight, weight.data))
                weight.data = new
        except BaseException:
            for weight, data in own:
                weight.data = data
            raise
        return bool(pairs)


def _unet_gate(
    torch: Any,
    backend: Any,
    model: Any,
    native: Any,
    sample: Any,
    timestep: Any,
    ctx: Any,
    call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[str | None, Any | None, Any | None]:
    fn = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(fn) and fn():
        return "torch.compile active", None, None
    # The size comes first: the other checks look at every layer, and a call that goes to the original anyway should
    # not pay for that.
    if isinstance(sample, torch.Tensor) and sample.ndim == 4 and sample.is_cuda:
        fused_convs = _has_fused_convs(torch, model, sample, sample.dtype)
        if err := _unet_s1_reason(model, sample, fused_convs):
            return err, None, None
    err, dtype = _unet_inputs_err(
        torch, backend, model, native, sample, ctx, call_args, kwargs
    )
    if err is not None:
        return err, None, None
    ts = _prepare_timestep(torch, timestep, sample.shape[0], sample.device)
    if ts is None:
        return "unsupported timestep format", None, None
    if err := _check_ctrl_residuals(
        torch,
        kwargs.get("down_block_additional_residuals"),
        kwargs.get("mid_block_additional_residual"),
        sample.shape[0],
        sample.device,
    ):
        return err, None, None
    add_emb = None
    if native.add_emb_in_dim > 0:
        err, add_emb = _prepare_sdxl_add_emb(
            torch,
            model,
            kwargs.get("added_cond_kwargs"),
            dtype,
            sample.device,
            sample.shape[0],
        )
        if err is not None:
            return err, None, None
    elif kwargs.get("added_cond_kwargs") is not None:
        return "unexpected added_cond_kwargs on non-SDXL UNet", None, None
    return None, ts, add_emb


def _cache_tfw_path(kind: str, ref: Any, options: Mapping[str, Any], cache_dir: str | Path | None) -> Path:
    from tinyfused_cuda.tfw import default_cache_dir

    cdir = Path(cache_dir) if cache_dir else default_cache_dir("unet_sd")
    sub = options.get("subfolder") or ""
    key = hashlib.sha256(f"{kind}:{ref}:{sub}".encode()).hexdigest()[:16]
    return cdir / f"{kind}_{key}.tfw"


def _unet_setup(backend: Any, cache_dir: str | Path | None) -> Any:
    def setup(
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        from tinyfused_cuda._suite import require_capability
        from tinyfused_cuda.engines.unet_sd import BareCudaUnetSd
        from tinyfused_cuda.packers.unet_sd import pack_diffusers_unet

        require_capability("unet_sd")
        if _has_custom_adapters(model):
            raise ValueError("custom attention processor or LoRA adapter active")
        tfw = pack_diffusers_unet(
            model, _cache_tfw_path("unet", ref, options, cache_dir)
        )
        native = BareCudaUnetSd(tfw)
        globals()["torch"] = backend.torch_module()
        packed = PackedModel(backend.torch_module(), model)
        one_copy = _OneCopy(backend.torch_module(), model, native)
        original = model.forward

        @wraps(original)
        def forward(
            sample: Any,
            timestep: Any,
            encoder_hidden_states: Any,
            *call_args: Any,
            **kwargs: Any,
        ) -> Any:
            pt = backend.torch_module()
            reason, ts, add_emb = _unet_gate(
                pt,
                backend,
                model,
                native,
                sample,
                timestep,
                encoder_hidden_states,
                call_args,
                kwargs,
            )
            if reason is None and not packed.unchanged(model):
                reason = "layers or weights changed after loading"
            if reason is None:  # last, because it changes the model: only a call that runs here may do that
                reason = one_copy.take()
            if reason is not None:
                return backend.delegate(
                    record,
                    original,
                    reason,
                    sample,
                    timestep,
                    encoder_hidden_states,
                    *call_args,
                    **kwargs,
                )
            ret_dict = bool(kwargs.get("return_dict", True))
            down_res = kwargs.get("down_block_additional_residuals")
            mid_res = kwargs.get("mid_block_additional_residual")

            def _run() -> Any:
                out = native.forward_unet_device(
                    sample,
                    ts,
                    encoder_hidden_states,
                    add_emb=add_emb,
                    ctrl_down=down_res,
                    ctrl_mid=mid_res,
                )
                if not ret_dict:
                    return (out,)
                mod = importlib.import_module("diffusers.models.unets.unet_2d_condition")
                return mod.UNet2DConditionOutput(sample=out)

            return backend.run_accelerated(record, "unet_sd UNet.forward", _run)

        return native, {"forward": forward}

    return setup


def install_unet_sd(
    patches: Any, backend: Any, *, cache_dir: str | Path | None = None
) -> bool:
    """Install diffusers UNet2DConditionModel hook (AutoencoderKL delegates to PyTorch)."""
    return bool(
        patches.install(
            (
                "diffusers",
                "UNet2DConditionModel",
                "from_pretrained",
                patches.loader(_unet_setup(backend, cache_dir)),
            ),
            cache_dir=cache_dir,
        )
    )
