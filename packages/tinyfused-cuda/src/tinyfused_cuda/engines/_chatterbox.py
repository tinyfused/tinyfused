# SPDX-License-Identifier: MIT
"""Run ``ChatterboxTTS.generate`` of the ``chatterbox-tts`` package on the LoudKit engine.

The package keeps its frontend, its voice encoder and its watermark. Three methods are
replaced: the token loop of T3, the flow decoder and the vocoder. All three take their
random numbers from the generators of PyTorch, in the order and the shapes of the
package. So a seed gives the noise that it gives there, and code that draws after the
call finds the generators where the package would have left them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial, wraps
from numbers import Integral
from pathlib import Path
from typing import Any

from tinyfused_runtime._torch_state import FingerprintState

from .. import _dropin
from .loudkit import BareCudaLoudkitHandle, TokenDraws

_START_TEXT, _STOP_TEXT = 255, 0
_SPEECH_VOCAB = 8194
_MAX_TEXT = 2048  # learned text positions, without the two marks
_MAX_NEW = 4096  # learned speech positions, without the marks
_FLOW_VOCAB = 6561
_MAX_FLOW_TOKENS = 4096
_SAMPLES = 480  # per mel frame
_HARMONICS = 9
_STEPS = 10
# The layers that T3.inference reads. It also hangs a wrapper of them on the model, so
# the model itself is not the same after a call of the original.
_T3_PARTS = (
    "tfmr",
    "cond_enc",
    "text_emb",
    "speech_emb",
    "text_pos_emb",
    "speech_pos_emb",
    "speech_head",
)


class _Draws:
    """The numbers behind ``torch.multinomial(p, 1)``, one row per token.

    PyTorch takes the largest ``p / e`` with ``e = empty_like(p).exponential_(1)``. The
    decoder runs ahead of the end of the speech, so the state of the generator is kept
    after each row, and the one after the last token used is put back.
    """

    ROWS = 32

    def __init__(self, torch: Any, device: Any) -> None:
        self._ring = torch.empty((self.ROWS, _SPEECH_VOCAB), device=device)
        self._rows = self._ring.split(1)
        self._generator = torch.cuda.default_generators[device.index]
        self._states: list[Any] = []
        self.source = TokenDraws(
            pointer=int(self._ring.data_ptr()),
            rows=self.ROWS,
            stream=int(torch.cuda.current_stream(device).cuda_stream),
            draw=self._draw,
        )

    def _draw(self, first: int, count: int) -> None:
        for index in range(first, first + count):
            self._rows[index % self.ROWS].exponential_(1)
            self._states.append(self._generator.get_state())

    def keep(self, tokens: int) -> None:
        self._generator.set_state(self._states[tokens - 1])


def _number(value: Any, low: float, high: float = math.inf) -> bool:
    return isinstance(value, (int, float)) and low <= value <= high


def matches_model(model: Any, ref: Any = None) -> bool:
    """Recognize the English model with guidance, the only one of this class."""
    del ref
    hp = model.t3.hp
    return (
        hp.text_tokens_dict_size == 704
        and hp.llama_config_name == "Llama_520M"
        and hp.input_pos_emb == "learned"
        and not model.s3gen.meanflow
    )


def _collector(hook: Any) -> bool:
    """Accept the hooks that Transformers leaves on its layers after a call of the original.

    They collect hidden states while a call asks for them, and change nothing.
    """
    code = getattr(hook, "__code__", None)
    return (
        getattr(hook, "__module__", None) == "transformers.utils.output_capturing"
        and code is not None
        and code.co_name == "output_capturing_hook"
    )


class _Weights:
    """Notice a layer or a weight that is no longer the one that was packed."""

    def __init__(self, torch: Any, model: Any, device: Any) -> None:
        self._torch, self._model, self._device = torch, model, device
        self._parts = [getattr(model.t3, name) for name in _T3_PARTS]
        self._t3 = torch.nn.ModuleList(self._parts)
        self._t3_state = self._state(self._t3)
        self._stages = {
            name: (layer := getattr(model.s3gen, name), self._state(layer))
            for name in ("flow", "mel2wav")
        }

    def _state(self, layers: Any) -> FingerprintState:
        return FingerprintState(
            self._torch,
            layers,
            dtype=self._torch.float32,
            device=self._device,
            allowed_hook=_collector,
        )

    def t3(self) -> bool:
        live = [getattr(self._model.t3, name, None) for name in _T3_PARTS]
        return all(
            a is b for a, b in zip(live, self._parts, strict=True)
        ) and self._t3_state.matches(self._torch, self._t3, self._device)

    def stage(self, name: str) -> bool:
        module, state = self._stages[name]
        return getattr(self._model.s3gen, name, None) is module and state.matches(
            self._torch, module, self._device
        )


def _tensor(value: Any, device: Any, *shape: int | None) -> bool:
    return (
        value is not None
        and getattr(value, "device", None) == device
        and value.ndim == len(shape)
        and all(want in (None, have) for want, have in zip(shape, value.shape))
    )


def _t3_reason(torch: Any, t3: Any, device: Any, call: dict[str, Any]) -> str | None:
    """Say why a call of ``T3.inference`` stays with the package."""
    text, cond = call.get("text_tokens"), call.get("t3_cond")
    if call.get("initial_speech_tokens") is not None or call.get(
        "prepend_prompt_speech_tokens"
    ):
        return "speech tokens before the start"
    if not _tensor(text, device, 2, None) or not 3 <= text.shape[1] <= _MAX_TEXT + 2:
        return "text tokens or guidance"
    if (
        not _number(call.get("cfg_weight", 0.5), 1e-9, 1e3)
        or not _number(call.get("temperature", 0.8), 1e-3, 1e3)
        or not _number(call.get("min_p", 0.05), 0.0, 1.0)
        or not _number(call.get("repetition_penalty", 1.2), 1e-3, 1e3)
        or call.get("top_p", 0.95) != 1.0
    ):
        return "sampling options"
    limit = call.get("max_new_tokens")
    if not isinstance(limit, Integral) or not 1 <= limit <= _MAX_NEW:
        return "max_new_tokens"
    if (
        not _tensor(getattr(cond, "speaker_emb", None), device, 1, 256)
        or not _tensor(cond.cond_prompt_speech_tokens, device, 1, None)
        or not _tensor(cond.emotion_adv, device, 1, 1, 1)
        or cond.clap_emb is not None
        or cond.cond_prompt_speech_tokens.shape[1] == 0
    ):
        return "voice"
    # The package leaves the embedded prompt here. Another one may not belong to the tokens.
    prompt = cond.cond_prompt_speech_emb
    if prompt is not None:
        tokens = cond.cond_prompt_speech_tokens
        if not torch.equal(prompt, t3.speech_emb(tokens) + t3.speech_pos_emb(tokens)):
            return "embedded voice prompt"
    return None


def _make_t3(
    hooks: Any, torch: Any, t3: Any, native: Any, same: Callable[[], bool], record: Any
) -> Any:
    original = t3.inference
    device = t3.device

    @wraps(original)
    @torch.inference_mode()
    def inference(*args: Any, **call: Any) -> Any:
        reason: str | None = "context"
        if not (
            args
            or t3.training
            or hooks.device_autocast_enabled(torch, device)
            or t3.device != device
        ):
            reason = _t3_reason(torch, t3, device, call)
            if reason is None and not same():
                reason = "modified T3"
        text = None if reason else call["text_tokens"][0].tolist()
        if text and (text[0] != _START_TEXT or text[-1] != _STOP_TEXT):
            reason = "text without its marks"
        if reason or text is None:
            return hooks.delegate(record, original, reason, *args, **call)

        def infer() -> Any:
            cond = call["t3_cond"]
            draws = _Draws(torch, device)
            tokens, *_ = native.t3_generate(
                text[1:-1],
                cond.speaker_emb.float().cpu().numpy(),
                cond.cond_prompt_speech_tokens.cpu().numpy(),
                emotion_adv=float(cond.emotion_adv),
                silence_ids=(),
                max_new_tokens=int(call["max_new_tokens"]),
                temperature=float(call.get("temperature", 0.8)),
                rep_penalty=float(call.get("repetition_penalty", 1.2)),
                min_p=float(call.get("min_p", 0.05)),
                cfg_weight=float(call.get("cfg_weight", 0.5)),
                observe_eos=False,
                draws=draws.source,
            )
            draws.keep(len(tokens))
            return torch.tensor([tokens], dtype=torch.long, device=device)

        return hooks.run_accelerated(record, "chatterbox tokens", infer)

    return inference


def _flow_reason(device: Any, tokens: Any, ref: Any, options: dict[str, Any]) -> str | None:
    if (
        any(
            options.get(key) is not None
            for key in ("ref_wav", "ref_sr", "speech_token_lens")
        )
        or options.get("n_cfm_timesteps") not in (None, _STEPS)
        or options.get("finalize") is not True
    ):
        return "flow options"
    if tokens.ndim == 1:
        tokens = tokens[None]
    if not isinstance(ref, dict) or not _tensor(tokens, device, 1, None):
        return "flow input"
    prompt, feat = ref.get("prompt_token"), ref.get("prompt_feat")
    if (
        not _tensor(prompt, device, 1, None)
        or not _tensor(feat, device, 1, 2 * prompt.shape[1], 80)
        or not _tensor(ref.get("embedding"), device, 1, 192)
        or tokens.shape[1] == 0
        or tokens.shape[1] + prompt.shape[1] > _MAX_FLOW_TOKENS
    ):
        return "flow voice"
    return None


def _make_flow(
    hooks: Any, torch: Any, s3gen: Any, native: Any, same: Callable[[], bool], record: Any
) -> Any:
    original = s3gen.flow_inference
    device = s3gen.device

    @wraps(original)
    @torch.inference_mode()
    def flow_inference(speech_tokens: Any, *args: Any, **options: Any) -> Any:
        ref = options.get("ref_dict")
        reason: str | None = "context"
        if not (
            args or s3gen.training or hooks.device_autocast_enabled(torch, device)
        ):
            reason = _flow_reason(device, speech_tokens, ref, options)
            if reason is None and not same():
                reason = "modified flow decoder"
        # One transfer for all that the host needs: the tokens, their range, the voice.
        host = None
        if reason is None:
            prompt = ref["prompt_token"]
            count = prompt.shape[1]
            host = (
                torch.cat(
                    [
                        prompt[0].double(),
                        speech_tokens.reshape(-1).double(),
                        ref["prompt_token_len"].reshape(-1).to(device).double(),
                        ref["embedding"][0].double(),
                    ]
                )
                .cpu()
                .numpy()
            )
            row, length = host[: -193], host[-193]
            if length != count or row.min() < 0 or row.max() >= _FLOW_VOCAB:
                reason = "flow tokens"
        if reason:
            return hooks.delegate(
                record, original, reason, speech_tokens, *args, **options
            )

        def infer() -> Any:
            frames = 2 * count
            total = 2 * len(row)
            cond = torch.zeros((80, total), device=device)
            cond[:, :frames] = ref["prompt_feat"][0].T
            prior = torch.randn((1, 80, total), device=device)
            mel = torch.empty((1, 80, total - frames), device=device)
            torch.cuda.current_stream(device).synchronize()
            native.flow_decode_device(
                row,
                host[-192:],
                cond_mel=int(cond.data_ptr()),
                prior=int(prior.data_ptr()),
                out_mel=int(mel.data_ptr()),
                prompt_frames=frames,
                n_speech=len(row) - count,
                euler_steps=_STEPS,
            )
            return mel

        return hooks.run_accelerated(record, "chatterbox mel", infer)

    return flow_inference


def _make_vocoder(
    hooks: Any, torch: Any, s3gen: Any, native: Any, same: Callable[[], bool], record: Any
) -> Any:
    original = s3gen.hift_inference
    device = s3gen.device
    phase = torch.distributions.Uniform(low=-math.pi, high=math.pi)

    @wraps(original)
    @torch.inference_mode()
    def hift_inference(speech_feat: Any, cache_source: Any = None) -> Any:
        if (
            s3gen.training
            or hooks.device_autocast_enabled(torch, device)
            or not _tensor(speech_feat, device, 1, 80, None)
            or speech_feat.dtype != torch.float32
            or not 1 <= speech_feat.shape[2] <= 2 * _MAX_FLOW_TOKENS
            or (cache_source is not None and cache_source.shape[-1])
            or not same()
        ):
            return hooks.delegate(
                record, original, "vocoder input", speech_feat, cache_source
            )

        def infer() -> Any:
            mel = speech_feat.contiguous()
            frames = mel.shape[2]
            samples = frames * _SAMPLES
            phases = phase.sample((1, _HARMONICS, 1)).numpy()
            noise = torch.randn((1, _HARMONICS, samples), device=device)
            # The package draws this as well and then drops it.
            torch.randn((1, samples, 1), device=device)
            wav = torch.empty((1, samples), device=device)
            source = torch.empty((1, 1, samples), device=device)
            torch.cuda.current_stream(device).synchronize()
            native.voc_synthesize_device(
                frames,
                mel=int(mel.data_ptr()),
                phases=int(phases.ctypes.data),
                noise=int(noise.data_ptr()),
                wav=int(wav.data_ptr()),
                source=int(source.data_ptr()),
            )
            return wav, source

        return hooks.run_accelerated(record, "chatterbox waveform", infer)

    return hift_inference


def _check_card(torch: Any, device: Any) -> None:
    """Leave cards before Ampere to the package.

    On a Tesla T4 a sentence took 2156 ms to 2341 ms here and 724 ms to 731 ms in the
    package with its networks compiled. On an L4 the same call is 1.4 times faster here.
    """
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("chatterbox was slower than the package on a Tesla T4, so cards before Ampere stay with it")


def _setup(
    model: Any, ref: Any, args: tuple[Any, ...], options: dict[str, Any], record: Any
) -> tuple[Any, dict[str, Any]]:
    del args
    torch = _dropin.torch_module()
    device = model.t3.device
    if device.type != "cuda" or model.s3gen.device != device:
        raise ValueError("chatterbox must be on one CUDA device")
    _check_card(torch, device)
    weights = _Weights(torch, model, device)
    folder = Path(ref if ref is not None else options["ckpt_dir"])
    # The two files that from_local reads. The multilingual token model lives in the same
    # repository, so the folder may hold that one as well.
    native = BareCudaLoudkitHandle(
        folder / "t3_cfg.safetensors",
        s3gen_path=folder / "s3gen.safetensors",
        device_id=device.index,
    )
    make = (_dropin, torch)
    s3gen = model.s3gen
    flow, vocoder = (partial(weights.stage, name) for name in ("flow", "mel2wav"))
    return native, {
        "t3.inference": _make_t3(*make, model.t3, native, weights.t3, record),
        "s3gen.flow_inference": _make_flow(*make, s3gen, native, flow, record),
        "s3gen.hift_inference": _make_vocoder(*make, s3gen, native, vocoder, record),
    }


patches = _dropin.ModelPatches("loudkit")


def install() -> bool:
    """Accelerate ``ChatterboxTTS`` from ``from_local`` and ``from_pretrained``."""
    return patches.install(
        (
            "chatterbox.tts",
            "ChatterboxTTS",
            "from_local",
            patches.loader(_setup, matches=matches_model),
        )
    )
