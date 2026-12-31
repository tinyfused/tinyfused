# SPDX-License-Identifier: MIT
"""Run the decoder of the codec of Qwen3-TTS, from frames to a waveform.

The package keeps the split of long audio into parts of 300 frames and the cut of each
waveform to its length. Only the network is replaced.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import Any

from tinyfused_runtime._torch_state import FingerprintState

from .. import shader_path
from .._native import NativeCalls, native_call, native_close
from . import qwen3_asr

_LATENT, _WIDEST, _RATES, _DILATIONS = 1024, 1536, (8, 5, 4, 3), (1, 3, 9)
_GROUPS, _DIM, _FFN, _LAYERS, _HEADS, _WINDOW = 16, 512, 1024, 8, 16, 72
_SAMPLES = 1920  # of a frame
# A sample depends on the rows of its own frame and of the five before it, so with one
# frame more the samples of all later frames stay the same.
_REACH = 6
# Set while a call runs that cuts the frames of its reference from the front of every
# waveform: how many frames, for the first part of the codes that it decodes.
DROPPED: ContextVar[list[int] | None] = ContextVar("dropped_frames", default=None)


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    pointer, number = ctypes.c_void_p, ctypes.c_int
    lib.tf_qwen3_codec_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(pointer),
        number,
        ctypes.POINTER(ctypes.c_float),
        number,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.tf_qwen3_codec_create.restype = pointer
    lib.tf_qwen3_codec_destroy.argtypes = [pointer]
    lib.tf_qwen3_codec_destroy.restype = None
    lib.tf_qwen3_codec_run.argtypes = [pointer, pointer, *[number] * 3, pointer]
    return lib


def _name(layer: Any) -> str:
    return type(layer).__name__.removeprefix("Qwen3TTSTokenizerV2")


def _causal(layer: Any, name: str, shape: tuple[int, ...]) -> bool:
    """Whether a layer is the causal convolution of this kind, sizes and dilation."""
    conv = getattr(layer, "conv", None)
    if _name(layer) != name or conv is None or conv.bias is None:
        return False
    wide, narrow, taps, stride, dilation, groups = (*shape, 1)[:6]
    return (
        type(conv).__name__
        == ("ConvTranspose1d" if name == "CausalTransConvNet" else "Conv1d")
        and (conv.in_channels, conv.out_channels) == (wide, narrow)
        and (*conv.kernel_size, *conv.stride, *conv.dilation) == (taps, stride, dilation)
        and (conv.groups, conv.padding_mode, *conv.padding) == (groups, "zeros", 0)
    )


def _chain(decoder: Any) -> list[tuple[Any, Any, int]] | None:
    """Each convolution with the activation after it and its stride if it is transposed."""
    layers = list(decoder.decoder)
    if [_name(layer) for layer in layers] != [
        "CausalConvNet",
        *["DecoderDecoderBlock"] * len(_RATES),
        "SnakeBeta",
        "CausalConvNet",
    ]:
        return None
    blocks = [list(layer.block) for layer in layers[1:-2]]
    if any(
        [_name(part) for part in block]
        != ["SnakeBeta", "CausalTransConvNet"]
        + ["DecoderDecoderResidualUnit"] * len(_DILATIONS)
        for block in blocks
    ):
        return None
    after = [block[0] for block in blocks] + [layers[-2]]
    chain = [(layers[0], after[0], 0)]
    good = _causal(layers[0], "CausalConvNet", (_LATENT, _WIDEST, 7, 1, 1))
    good &= _causal(layers[-1], "CausalConvNet", (_WIDEST >> len(_RATES), 1, 7, 1, 1))
    for i, (block, rate) in enumerate(zip(blocks, _RATES, strict=True)):
        size, units = _WIDEST >> (i + 1), block[2:]
        good &= _causal(
            block[1], "CausalTransConvNet", (2 * size, size, 2 * rate, rate, 1)
        )
        chain.append((block[1], units[0].act1, rate))
        acts = [unit.act1 for unit in units[1:]] + [after[i + 1]]
        for unit, act, dilation in zip(units, acts, _DILATIONS, strict=True):
            good &= _causal(unit.conv1, "CausalConvNet", (size, size, 7, 1, dilation))
            good &= _causal(unit.conv2, "CausalConvNet", (size, size, 1, 1, 1))
            chain += [(unit.conv1, unit.act2, 0), (unit.conv2, act, 0)]
    return chain if good else None


def _front(decoder: Any) -> bool:
    """Whether the layers before those convolutions have the released sizes."""
    config, body = decoder.config, decoder.pre_transformer
    rope = getattr(config, "rope_scaling", None) or {}
    tables = [layer._codebook for layer in _quantizers(decoder)]
    return (
        (config.hidden_size, config.intermediate_size) == (_DIM, _FFN)
        and (config.num_attention_heads, config.num_key_value_heads) == (_HEADS, _HEADS)
        and (config.head_dim, config.latent_dim) == (64, _LATENT)
        and (config.num_quantizers, len(tables)) == (_GROUPS, _GROUPS)
        and len({table.embedding_sum.shape for table in tables}) == 1
        and all(type(q.project_out).__name__ == "Identity" for q in _quantizers(decoder))
        and (config.sliding_window, len(body.layers)) == (_WINDOW, _LAYERS)
        and all(kind == "sliding_attention" for kind in config.layer_types)
        and rope.get("rope_type", "default") == "default"
        and (config.hidden_act, config.attention_bias) == ("silu", False)
        and _causal(decoder.pre_conv, "CausalConvNet", (_DIM, _LATENT, 3, 1, 1))
        and len(decoder.upsample) == 2
        and all(
            _causal(up, "CausalTransConvNet", (_LATENT, _LATENT, 2, 2, 1))
            and _name(block) == "ConvNeXtBlock"
            and _causal(
                block.dwconv, "CausalConvNet", (_LATENT, _LATENT, 7, 1, 1, _LATENT)
            )
            and type(block.act).__name__ == "GELU"
            and block.act.approximate == "none"
            for up, block in decoder.upsample
        )
    )


def _quantizers(decoder: Any) -> list[Any]:
    parts = (decoder.quantizer.rvq_first, decoder.quantizer.rvq_rest)
    return [layer for part in parts for layer in part.vq.layers]


def _scaled(torch: Any, weight: Any, scale: Any) -> tuple[Any, float]:
    """The rows of a matrix times a factor each, brought near 1 for FP16, and the way back."""
    weight = weight.float() * scale.float()[:, None]
    power = 2.0 ** -math.ceil(math.log2(float(weight.abs().max()) or 1.0))
    return weight * power, 1 / power


class WaveDecoder(NativeCalls):
    """The decoder of the codec, with its weights in FP16 on the same card."""

    def __init__(self, torch: Any, decoder: Any, device: Any) -> None:
        self._torch, self.device = torch, device
        chain = _chain(decoder)
        if chain is None or not _front(decoder):
            raise ValueError("unknown layers in the codec")
        self.codes = _quantizers(decoder)[0]._codebook.embedding_sum.shape[0]
        with torch.no_grad():
            front, scales = self._pack_front(torch, decoder)
            self._weights = front + self._pack(torch, chain, decoder.decoder[-1])
        self._weights = [weight.contiguous() for weight in self._weights]
        if not all(bool(weight.isfinite().all()) for weight in self._weights):
            raise ValueError("a weight of the codec does not fit in FP16")
        pointers = (ctypes.c_void_p * len(self._weights))(
            *(weight.data_ptr() for weight in self._weights)
        )
        self._lib = _bind(qwen3_asr._load_lib(None))
        shader = shader_path("tf_qwen3_asr_cuda.cuh", qwen3_asr.ENGINE)
        torch.cuda.current_stream(device).synchronize()
        self._handle = self._lib.tf_qwen3_codec_create(
            str(shader).encode(),
            pointers,
            len(pointers),
            (ctypes.c_float * len(scales))(*scales),
            self.codes,
            decoder.config.rms_norm_eps,
            decoder.upsample[0][1].norm.eps,
        )
        if not self._handle:
            raise RuntimeError(self._error())

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_qwen3_codec_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _error(self) -> str:
        return str(self._lib.tf_qwen3_asr_last_error().decode())

    @staticmethod
    def _pack_front(torch: Any, decoder: Any) -> tuple[list[Any], list[float]]:
        """Everything before the convolutions, in the order of the engine."""
        tables = []
        for part in (decoder.quantizer.rvq_first, decoder.quantizer.rvq_rest):
            for layer in part.vq.layers:
                book = layer._codebook
                # In FP32: the quotients of BF16 numbers would lose what the sums hold.
                usage = book.cluster_usage.float().clamp(min=book.epsilon)
                rows = book.embedding_sum.float() / usage[:, None]
                tables.append(rows @ part.output_proj.weight[:, :, 0].float().T)
        body = decoder.pre_transformer
        weights = [
            torch.stack(tables),
            decoder.pre_conv.conv.weight.permute(2, 0, 1).half(),
            decoder.pre_conv.conv.bias.float(),
            body.input_proj.weight.half(),
            body.input_proj.bias.float(),
            body.rotary_emb.inv_freq.float(),
            body.norm.weight.float(),
            body.output_proj.weight[None].half(),
            body.output_proj.bias.float(),
        ]
        scales = []
        for layer in body.layers:
            attention, mlp = layer.self_attn, layer.mlp
            out, out_scale = _scaled(
                torch, attention.o_proj.weight, layer.self_attn_layer_scale.scale
            )
            down, down_scale = _scaled(
                torch, mlp.down_proj.weight, layer.mlp_layer_scale.scale
            )
            scales += [out_scale, down_scale]
            parts = (attention.q_proj, attention.k_proj, attention.v_proj)
            weights += [
                layer.input_layernorm.weight.float(),
                torch.cat([part.weight.half() for part in parts]),
                out.half(),
                layer.post_attention_layernorm.weight.float(),
                torch.cat([mlp.gate_proj.weight.half(), mlp.up_proj.weight.half()]),
                down.half(),
            ]
        for up, block in decoder.upsample:
            weights += [
                up.conv.weight.permute(2, 1, 0).flatten(0, 1)[None].half(),
                up.conv.bias.float(),
                block.dwconv.conv.weight[:, 0].float(),
                block.dwconv.conv.bias.float(),
                block.norm.weight.float(),
                block.norm.bias.float(),
                block.pwconv1.weight.half(),
                block.pwconv1.bias.float(),
                block.pwconv2.weight.half(),
                block.pwconv2.bias.float(),
                block.gamma.float(),
            ]
        return weights, scales

    @staticmethod
    def _pack(torch: Any, chain: Any, last: Any) -> list[Any]:
        """Weights as [taps, out, in], biases, and the factors of each activation."""
        weights = []
        for layer, act, rate in chain:
            weight = layer.conv.weight
            if rate:
                # Sample t * rate + i takes tap i of input t and tap i + rate of t - 1.
                weight = weight.permute(2, 1, 0)
                weight = torch.stack([weight[rate:], weight[:rate]]).flatten(1, 2)
            else:
                weight = weight.permute(2, 0, 1)
            frequency = act.alpha.float().exp()
            size = 1 / (act.beta.float().exp() + act.no_div_by_zero)
            weights += [
                weight.half(),
                layer.conv.bias.float(),
                torch.stack([frequency, size], -1),
            ]
        return [
            *weights,
            last.conv.weight.permute(2, 0, 1).half(),
            last.conv.bias.float(),
        ]

    @native_call
    def decode(self, codes: Any, first: int = 0) -> Any:
        """Codes [texts, 16, frames] to samples [texts, 1, frames * 1920] in FP32.

        With ``first`` the samples of the frames before it are zeros, and those of the
        five or so after it lack what the convolutions take from the earlier ones.
        """
        torch = self._torch
        texts, _, frames = codes.shape
        codes = codes.long().contiguous()
        wave = torch.empty((texts, 1, (frames - first) * _SAMPLES), device=self.device)
        torch.cuda.current_stream(self.device).synchronize()
        status = self._lib.tf_qwen3_codec_run(
            self._handle, codes.data_ptr(), texts, frames, first, wave.data_ptr()
        )
        if status < 0:
            raise RuntimeError(self._error())
        return torch.nn.functional.pad(wave, (first * _SAMPLES, 0)) if first else wave


def make_forward(
    hooks: Any, torch: Any, decoder: Any, native: Any, same: Callable[[], bool], record: Any
) -> Any:
    """The ``forward`` of the decoder on the engine. The waveform is FP32 for any weights."""
    original = decoder.forward

    @wraps(original)
    @torch.inference_mode()
    def forward(codes: Any) -> Any:
        reason = None
        if (
            codes.ndim != 3
            or codes.shape[1] != decoder.config.num_quantizers
            or not codes.shape[2]
            or codes.device != native.device
            or codes.is_floating_point()
            or bool(((codes < 0) | (codes >= native.codes)).any())
        ):
            reason = "codec input"
        elif decoder.training or hooks.device_autocast_enabled(torch, codes.device):
            reason = "codec context"
        elif not same():
            reason = "modified codec"
        if reason:
            return hooks.delegate(record, original, reason, codes)

        dropped = DROPPED.get()
        first = min(dropped.pop() if dropped else 0, codes.shape[2]) - _REACH
        return hooks.run_accelerated(
            record, "qwen3_tts codec", native.decode, codes, max(first, 0)
        )

    return forward


def matches(decoder: Any) -> bool:
    """Recognize the codec of 12.5 frames per second in its released sizes."""
    return _name(decoder) == "Decoder" and _front(decoder) and _chain(decoder) is not None


def watch(torch: Any, decoder: Any, device: Any) -> Callable[[], bool]:
    """A check that the layers and their weights are still those that were packed."""
    dtype = next(decoder.parameters()).dtype
    state = FingerprintState(torch, decoder, dtype=dtype, device=device)
    return lambda: state.matches(torch, decoder, device)
