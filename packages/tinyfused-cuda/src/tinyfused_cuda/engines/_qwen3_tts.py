# SPDX-License-Identifier: MIT
"""Run the frames of Qwen3-TTS from the ``qwen-tts`` package on the Qwen3 decoder engine.

The package keeps the prompt and the voice encoder. Two parts are replaced: the loop of the
talker, per frame one step of 28 layers and 15 steps of the small decoder, and the network
of the codec, for which see ``_qwen3_codec``. The random numbers come from the generator of
PyTorch in the order and the shapes of the package, so a seed gives the noise that it gives
there.

A list of texts makes one call. The package pads the prompts on the left, masks the padding
and leaves it out of the positions, so each text is computed as if it were alone. Only the
random numbers join them: the package draws them for all texts until the last one ends.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from numbers import Integral
from typing import Any

from tinyfused_runtime._torch_state import FingerprintState, own_calls

from .. import _dropin, shader_path
from .._native import NativeCalls, native_call, native_close
from . import _qwen3_codec, qwen3_asr

_GROUPS, _VOCAB, _SUB_VOCAB, _HEADS, _KV_HEADS, _HEAD_DIM = 16, 3072, 2048, 16, 8, 128
_DRAW_ROWS = 4
_MOST_TEXTS = 32
_MIN_NEW = 2  # Qwen3TTSForConditionalGeneration.generate always asks for this
_DRAW_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
_INSIDE: ContextVar[bool] = ContextVar("tinyfused_qwen3_tts", default=False)


class _Shape(ctypes.Structure):
    _fields_ = [
        *(
            (name, ctypes.c_int)
            for name in (
                "vocab",
                "dim",
                "ffn",
                "layers",
                "sub_vocab",
                "sub_dim",
                "sub_ffn",
                "sub_layers",
                "max_pos",
            )
        ),
        ("eps", ctypes.c_float),
    ]


class _Call(ctypes.Structure):
    _fields_ = [
        *(
            (name, ctypes.c_int)
            for name in ("text_rows", "vocab", "eos", "min_new", "top_k", "sub_top_k")
        ),
        *((name, ctypes.c_float) for name in ("inv_t", "sub_inv_t", "penalty")),
    ]


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    pointer, number = ctypes.c_void_p, ctypes.c_int
    lib.tf_qwen3_tts_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_Shape),
        ctypes.POINTER(pointer),
        number,
    ]
    lib.tf_qwen3_tts_create.restype = pointer
    lib.tf_qwen3_tts_packed.argtypes = [pointer]
    lib.tf_qwen3_tts_destroy.argtypes = [pointer]
    lib.tf_qwen3_tts_destroy.restype = None
    lib.tf_qwen3_tts_generate.argtypes = [
        pointer,
        pointer,
        ctypes.POINTER(number),
        number,
        pointer,
        ctypes.POINTER(_Call),
        number,
        pointer,
        _DRAW_CB,
        pointer,
        pointer,
    ]
    lib.tf_qwen3_tts_last_logits.argtypes = [pointer, pointer]
    lib.tf_qwen3_tts_results.argtypes = [pointer, pointer, pointer, number]
    return lib


class _Draws:
    """The numbers behind ``torch.multinomial(p, 1)`` for every code of a frame.

    PyTorch takes the largest ``p / e`` with ``e = empty_like(p).exponential_(1)``. The
    frames are drawn ahead, so the state of the generator is kept after the first code of
    each, and the one after the last token is put back.
    """

    def __init__(
        self, torch: Any, device: Any, first: bool, others: bool, texts: int = 1
    ) -> None:
        self.ring = torch.ones((_DRAW_ROWS, _GROUPS, texts * _VOCAB), device=device)
        self._rows = [
            [
                self.ring[frame, group, : texts * width].view(texts, width)
                for group, width in enumerate((_VOCAB, *[_SUB_VOCAB] * (_GROUPS - 1)))
            ]
            for frame in range(_DRAW_ROWS)
        ]
        self._first, self._others = first, others
        self._generator = torch.cuda.default_generators[device.index]
        self._states: list[Any] = []

    def __call__(self, frame: int) -> None:
        rows = self._rows[frame % _DRAW_ROWS]
        if self._first:
            rows[0].exponential_(1)
        self._states.append(self._generator.get_state())
        if self._others:
            for row in rows[1:]:
                row.exponential_(1)

    def keep(self, tokens: int) -> None:
        self._generator.set_state(self._states[tokens - 1])


class FrameDecoder(NativeCalls):
    """The two decoders of a talker, with their weights in FP16 on the same card."""

    codec: Any = None  # the engine of the codec, closed with this one

    def __init__(self, torch: Any, talker: Any) -> None:
        self._torch, self.device = torch, talker.device
        config, small = talker.config, talker.config.code_predictor_config
        with torch.no_grad():
            self._weights = self._pack(torch, talker)
        shape = _Shape(
            config.vocab_size,
            config.hidden_size,
            config.intermediate_size,
            config.num_hidden_layers,
            small.vocab_size,
            small.hidden_size,
            small.intermediate_size,
            small.num_hidden_layers,
            config.max_position_embeddings,
            config.rms_norm_eps,
        )
        pointers = (ctypes.c_void_p * len(self._weights))(
            *(weight.data_ptr() for weight in self._weights)
        )
        self._lib = _bind(qwen3_asr._load_lib(None))
        shader = shader_path("tf_qwen3_asr_cuda.cuh", qwen3_asr.ENGINE)
        torch.cuda.current_stream(self.device).synchronize()
        self._handle = self._lib.tf_qwen3_tts_create(
            str(shader).encode(), ctypes.byref(shape), pointers, len(pointers)
        )
        if not self._handle:
            raise RuntimeError(self._error())
        # Whether the steps read weights of 12 bits, which hold a BF16 checkpoint exactly.
        self.packed = bool(self._lib.tf_qwen3_tts_packed(self._handle))

    @native_close
    def close(self) -> None:
        if self.codec is not None:
            self.codec.close()
        if getattr(self, "_handle", None):
            self._lib.tf_qwen3_tts_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _error(self) -> str:
        return str(self._lib.tf_qwen3_asr_last_error().decode())

    def _check(self, status: int) -> int:
        if status < 0:
            raise RuntimeError(self._error())
        return status

    @staticmethod
    def _pack(torch: Any, talker: Any) -> list[Any]:
        """The tensors in the order of the engine. It reads them in place."""
        model, small = talker.model, talker.code_predictor
        device = talker.device
        inverse = 1.0 / talker.config.rope_theta ** (
            torch.arange(0, _HEAD_DIM, 2, device=device).float() / _HEAD_DIM
        )
        places = torch.arange(
            talker.config.max_position_embeddings, device=device
        ).float()
        angles = places[:, None] * inverse[None]
        proj, bias = small.small_to_mtp_projection.weight, small.small_to_mtp_projection.bias
        others = [table.weight for table in small.model.codec_embedding]

        def projected(table: Any) -> Any:
            return table.float() @ proj.float().T + bias.float()

        weights = [
            torch.stack([angles.cos(), angles.sin()], -1),
            model.norm.weight.float(),
            talker.codec_head.weight.half(),
            model.codec_embedding.weight.half(),
            torch.stack([table.half() for table in others]),
            proj.half(),
            bias.float(),
            projected(model.codec_embedding.weight),
            torch.stack([projected(table) for table in others]),
            small.model.norm.weight.float(),
            torch.stack([head.weight.half() for head in small.lm_head]),
        ]
        for layer in (*model.layers, *small.model.layers):
            attention, mlp = layer.self_attn, layer.mlp
            weights += [
                layer.input_layernorm.weight.float(),
                layer.post_attention_layernorm.weight.float(),
                attention.q_norm.weight.float(),
                attention.k_norm.weight.float(),
                torch.cat(
                    [
                        part.weight.half()
                        for part in (attention.q_proj, attention.k_proj, attention.v_proj)
                    ]
                ),
                attention.o_proj.weight.half(),
                torch.cat([mlp.gate_proj.weight.half(), mlp.up_proj.weight.half()]),
                mlp.down_proj.weight.half(),
            ]
        weights = [weight.contiguous() for weight in weights]
        if not all(bool(weight.isfinite().all()) for weight in weights):
            raise ValueError("a weight of the talker does not fit in FP16")
        return weights

    @native_call
    def generate(
        self,
        embeds: Any,
        text: Any,
        *,
        max_steps: int,
        eos: int,
        min_new: int,
        sample: bool,
        top_k: int,
        temperature: float,
        penalty: float,
        sub_sample: bool,
        sub_top_k: int,
        sub_temperature: float,
        lengths: list[int] | None = None,
        draws: Any = None,
    ) -> tuple[Any, Any]:
        """Return the codes [tokens, 16] and the hidden states [tokens, dim].

        The last token is the end mark, or the one that reached ``max_steps``. It has no
        other codes. ``text`` has the padding as its last row.

        With ``lengths`` there are several texts: ``embeds`` has their prompts one after
        the other, ``text`` is [texts, rows, dim] and the results are [tokens, texts, ...].
        A text that ends before the last one gets more end marks, with codes and states of
        zeros. These steps need the weights of 12 bits.
        """
        torch = self._torch
        embeds, text = (x.float().contiguous() for x in (embeds, text))
        shape = (len(lengths),) if lengths else ()
        lengths = lengths or [embeds.shape[0]]
        if sum(lengths) != embeds.shape[0] or (shape and text.shape[0] != shape[0]):
            raise ValueError("the prompts and the texts do not match")
        draws = draws or _Draws(torch, self.device, sample, sub_sample, len(lengths))
        failure: list[BaseException] = []

        def draw(_context: Any, frame: int) -> int:
            try:
                draws(frame)
            except BaseException as error:  # ctypes cannot pass it through the C stack
                failure.append(error)
                return -1
            return 0

        # The best of the one best is the greedy choice.
        call = _Call(
            text.shape[-2],
            _VOCAB,
            eos,
            min_new,
            top_k if sample else 1,
            sub_top_k if sub_sample else 1,
            1 / temperature if sample else 1,
            1 / sub_temperature if sub_sample else 1,
            penalty,
        )
        stream = torch.cuda.current_stream(self.device)
        stream.synchronize()
        tokens = self._lib.tf_qwen3_tts_generate(
            self._handle,
            embeds.data_ptr(),
            (ctypes.c_int * len(lengths))(*lengths),
            len(lengths),
            text.data_ptr(),
            ctypes.byref(call),
            max_steps,
            draws.ring.data_ptr(),
            _DRAW_CB(draw),
            None,
            stream.cuda_stream,
        )
        if failure:
            raise failure[0]
        self._check(tokens)
        draws.keep(tokens)
        self._texts = shape
        codes = torch.empty(
            (tokens, *shape, _GROUPS), dtype=torch.int32, device=self.device
        )
        hidden = torch.empty((tokens, *shape, embeds.shape[1]), device=self.device)
        self._check(
            self._lib.tf_qwen3_tts_results(
                self._handle, codes.data_ptr(), hidden.data_ptr(), tokens
            )
        )
        return codes, hidden

    @native_call
    def last_logits(self) -> Any:
        """The scores behind the last token of the talker, before penalty and mask."""
        out = self._torch.empty((*self._texts, _VOCAB))
        self._check(self._lib.tf_qwen3_tts_last_logits(self._handle, out.data_ptr()))
        return out


def matches_model(wrapper: Any, ref: Any = None) -> bool:
    """Recognize the 1.7B models, whose talker has the shape that the engine takes."""
    del ref
    talker = getattr(getattr(wrapper, "model", None), "talker", None)
    if talker is None:
        return False
    config, small = talker.config, talker.config.code_predictor_config
    rope = config.rope_scaling or {}
    return (
        (config.vocab_size, config.hidden_size) == (_VOCAB, 2048)
        and (small.vocab_size, small.hidden_size) == (_SUB_VOCAB, 1024)
        and rope.get("rope_type", "default") == "default"
        and small.rope_scaling is None
        and config.rope_theta == small.rope_theta
        and config.rms_norm_eps == small.rms_norm_eps
        and all(
            c.num_attention_heads == _HEADS
            and c.num_key_value_heads == _KV_HEADS
            and c.head_dim == _HEAD_DIM
            and c.num_code_groups == _GROUPS
            and c.hidden_act == "silu"
            and not c.attention_bias
            and not c.use_sliding_window
            for c in (config, small)
        )
    )


def _number(value: Any, low: float, high: float) -> bool:
    return isinstance(value, (int, float)) and low <= value <= high


def _padded_left(mask: Any) -> bool:
    """Whether each row is zeros, then at least two ones."""
    ones = mask == 1
    return bool(
        (ones | (mask == 0)).all()
        & ones[:, -2:].all()
        & (ones[:, 1:] | ~ones[:, :-1]).all()
    )


def _valid_talker_int_options(call: dict[str, Any]) -> bool:
    eos, limit = call.pop("eos_token_id", None), call.pop("max_new_tokens", None)
    top_k, sub_top_k = call.pop("top_k", None), call.pop("subtalker_top_k", None)
    marks = [i for i in range(_VOCAB - 1024, _VOCAB) if i != eos]
    return (
        isinstance(eos, Integral)
        and _VOCAB - 1024 <= eos < _VOCAB
        and call.pop("suppress_tokens", None) == marks
        and call.pop("min_new_tokens", None) == _MIN_NEW
        and isinstance(top_k, Integral)
        and top_k > 0
        and isinstance(sub_top_k, Integral)
        and sub_top_k > 0
        and isinstance(limit, Integral)
        and limit >= 1
    )


def _valid_talker_sampling_options(call: dict[str, Any]) -> bool:
    return (
        call.pop("top_p", None) == 1.0
        and call.pop("subtalker_top_p", None) == 1.0
        and isinstance(call.pop("do_sample", None), bool)
        and isinstance(call.pop("subtalker_dosample", None), bool)
        and _number(call.pop("temperature", None), 1e-3, 1e3)
        and _number(call.pop("subtalker_temperature", None), 1e-3, 1e3)
        and _number(call.pop("repetition_penalty", None), 1e-3, 1e3)
        and call.pop("output_hidden_states", None) is True
        and call.pop("return_dict_in_generate", None) is True
        and not call
    )


def _valid_talker_options(call: dict[str, Any]) -> bool:
    return _valid_talker_int_options(call) and _valid_talker_sampling_options(call)


def _reason(device: Any, call: dict[str, Any], packed: bool) -> str | None:
    """Say why a call of the talker stays with the package."""
    call = dict(call)
    embeds, mask = call.pop("inputs_embeds", None), call.pop("attention_mask", None)
    text, pad = call.pop("trailing_text_hidden", None), call.pop("tts_pad_embed", None)
    if any(x is None or x.device != device for x in (embeds, mask, text, pad)):
        return "talker input"
    texts, longest = embeds.shape[:2]
    if texts > (_MOST_TEXTS if packed else 1):
        return "this many texts" if packed else "a batch with weights of 16 bits"
    if (
        longest < 2
        or text.shape[0] != texts
        or mask.shape != (texts, longest)
        or not _padded_left(mask)
    ):
        return "talker input"
    return None if _valid_talker_options(call) else "generation options"


def _make_talker(
    hooks: Any, torch: Any, talker: Any, native: Any, same: Callable[[], bool], record: Any
) -> Any:
    original = talker.generate
    device = talker.device
    longest = talker.config.max_position_embeddings

    @wraps(original)
    @torch.inference_mode()
    def generate(*args: Any, **call: Any) -> Any:
        reason: str | None = "context"
        # Alone, this method returns the states of all layers, which the engine has not.
        if (
            _INSIDE.get()
            and not args
            and not talker.training
            and not hooks.device_autocast_enabled(torch, device)
        ):
            reason = _reason(device, call, native.packed)
            if reason is None:
                rows = call["inputs_embeds"].shape[1]
                if rows + call["max_new_tokens"] > longest:
                    reason = "length"
                elif not same():
                    reason = "modified talker"
        if reason:
            return hooks.delegate(record, original, reason, *args, **call)

        def infer() -> Any:
            from transformers.generation import GenerateDecoderOnlyOutput

            embeds, mask = call["inputs_embeds"], call["attention_mask"].bool()
            text, pad = call["trailing_text_hidden"], call["tts_pad_embed"]
            texts = embeds.shape[0]
            text = torch.cat([text, pad.reshape(1, 1, -1).expand(texts, 1, -1)], 1)
            codes, hidden = native.generate(
                embeds[mask],
                text if texts > 1 else text[0],
                lengths=mask.sum(1).tolist() if texts > 1 else None,
                max_steps=int(call["max_new_tokens"]),
                eos=int(call["eos_token_id"]),
                min_new=_MIN_NEW,
                sample=call["do_sample"],
                top_k=int(call["top_k"]),
                temperature=float(call["temperature"]),
                penalty=float(call["repetition_penalty"]),
                sub_sample=call["subtalker_dosample"],
                sub_top_k=int(call["subtalker_top_k"]),
                sub_temperature=float(call["subtalker_temperature"]),
            )
            hidden = hidden.view(-1, texts, embeds.shape[2]).to(embeds.dtype)
            codes = codes.view(-1, texts, _GROUPS).long()
            states = hidden.transpose(0, 1).split(1, dim=1)
            frames = codes[:-1].unbind()
            return GenerateDecoderOnlyOutput(
                sequences=codes[..., 0].T,
                hidden_states=tuple(
                    ((state,), frame)
                    for state, frame in zip(states, (None, *frames), strict=True)
                ),
            )

        return hooks.run_accelerated(record, "qwen3_tts frames", infer)

    return generate


def _setup(
    wrapper: Any, ref: Any, args: tuple[Any, ...], options: dict[str, Any], record: Any
) -> tuple[Any, dict[str, Any]]:
    del ref, args, options
    torch = _dropin.torch_module()
    model, talker = wrapper.model, wrapper.model.talker
    device, dtype = talker.device, talker.dtype
    if device.type != "cuda" or dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("qwen-tts must be on one CUDA device in FP16, BF16 or FP32")
    state = FingerprintState(torch, talker, dtype=dtype, device=device)
    native = FrameDecoder(torch, talker)
    codec = getattr(getattr(model, "speech_tokenizer", None), "model", None)
    decoder = getattr(codec, "decoder", None)
    waves = {}
    if decoder is not None and _qwen3_codec.matches(decoder):
        native.codec = engine = _qwen3_codec.WaveDecoder(torch, decoder, device)
        waves["model.speech_tokenizer.model.decoder.forward"] = _qwen3_codec.make_forward(
            _dropin,
            torch,
            decoder,
            engine,
            _qwen3_codec.watch(torch, decoder, device),
            record,
        )
    whole = model.generate

    @wraps(whole)
    def generate(*call_args: Any, **call: Any) -> Any:
        token = _INSIDE.set(True)
        dropped = _qwen3_codec.DROPPED.get()
        if dropped is not None:  # generate_voice_clone cuts off these frames in the end
            prompt = call.get("voice_clone_prompt") or {}
            codes = prompt.get("ref_code") or [None]
            dropped[:] = [min(0 if code is None else len(code) for code in codes)]
        try:
            return whole(*call_args, **call)
        finally:
            _INSIDE.reset(token)

    clone = getattr(wrapper, "generate_voice_clone", None)
    if waves and clone is not None:

        @wraps(clone)
        def generate_voice_clone(*call_args: Any, **call: Any) -> Any:
            token = _qwen3_codec.DROPPED.set([])
            try:
                return clone(*call_args, **call)
            finally:
                _qwen3_codec.DROPPED.reset(token)

        waves["generate_voice_clone"] = generate_voice_clone

    return native, {
        "model.generate": generate,
        "model.talker.generate": _make_talker(
            _dropin,
            torch,
            talker,
            native,
            lambda: not own_calls(talker) and state.matches(torch, talker, device),
            record,
        ),
        **waves,
    }


def target() -> tuple[str, str, str, Any]:
    """The loader that ``install`` of the Qwen3 engine patches."""
    return (
        "qwen_tts",
        "Qwen3TTSModel",
        "from_pretrained",
        qwen3_asr._PATCHES.loader(_setup, matches=matches_model),
    )
