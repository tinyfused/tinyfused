# SPDX-License-Identifier: MIT
"""Attach the two pyannote neural stages. The SDK owns the diarization timeline."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial, wraps
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from threading import local
from types import SimpleNamespace
from typing import Any, TypeVar

from . import _audio
from ._torch_state import Float32FingerprintState, plain_layer

_PairT = TypeVar("_PairT")
_InputsT = TypeVar("_InputsT")

_MAX_SAMPLES = 1 << 24
# seg_dims needs 75 SincNet outputs to leave one frame after three pools.
_SEGMENT_SAMPLES = range(251 + 74 * 10, _MAX_SAMPLES + 1)
# A 400-sample fbank window advances by 160. Three halvings must fit 2048 frames.
_FBANK_FRAME = 400
_MAX_MASKS = 64  # masks per window in one call of the native engines
# The text of SpeakerDiarizationMixin.to_diarization, the same from pyannote.audio 3.4.0 to 4.2.0.
_TO_DIARIZATION = "1628d962e2029ee480b90bf758914c42866a072977bda1f2b8c337698d069ac9"
_MAX_RECORDING = 1 << 28  # samples, 1 GB on the card
_EMBED_SAMPLES = range(_FBANK_FRAME, _FBANK_FRAME + 160 * 8 * 2048)


def _segmentation_config(segmenter: Any) -> bool:
    task = segmenter.specifications
    return (
        segmenter.hparams.sample_rate == 16000
        and segmenter.hparams.num_channels == 1
        and segmenter.hparams.sincnet["stride"] == 10
        and task.duration == 10
        and task.powerset_max_classes == 2
        and len(task.classes) == 3
    )


def is_speaker_network(model: Any) -> bool:
    """Whether ``Model.from_pretrained`` returned the speaker network."""
    from pyannote.audio.models.embedding.wespeaker import WeSpeakerResNet34

    return type(model) is WeSpeakerResNet34


def _supported_embedder(embedder: Any) -> bool:
    return (
        is_speaker_network(embedder)
        and not embedder.fbank_only
        and dict(embedder.hparams)
        == {
            "sample_rate": 16000,
            "num_channels": 1,
            "num_mel_bins": 80,
            "frame_length": 25,
            "frame_shift": 10,
            "dither": 0.0,
            "round_to_power_of_two": True,
            "snip_edges": True,
            "window_type": "hamming",
            "use_energy": False,
            "fbank_centering_span": None,
        }
    )


def is_segmentation_network(model: Any) -> bool:
    """Whether ``Model.from_pretrained`` returned the segmentation network."""
    from pyannote.audio.models.segmentation.PyanNet import PyanNet

    return type(model) is PyanNet


def _supported_segmenter(segmenter: Any) -> bool:
    return is_segmentation_network(segmenter) and _segmentation_config(segmenter)


def _supported(segmenter: Any, embedder: Any) -> bool:
    return _supported_segmenter(segmenter) and _supported_embedder(embedder)


def _supported_alone(net: Any) -> bool:
    return _supported_embedder(net) or _supported_segmenter(net)


def _norm_layers(net: Any) -> list[Any]:
    # Both kinds of normalization expose running_var, even when it is None.
    return [layer for layer in net.modules() if hasattr(layer, "running_var")]


def _normalization(layers: list[Any]) -> bool:
    # SincNet uses fixed InstanceNorm epsilon. The packer folds ResNet BatchNorm
    # with the same epsilon.
    return all(getattr(layer, "eps", None) == 1e-5 for layer in layers)


def _checkpoint(torch: Any, *nets: Any) -> Callable[[Any], Callable[[], bool] | None]:
    """Check both networks of a pipeline, or one network alone.

    The result starts the check of one network. None means that it has changed. Otherwise a function
    waits for the card and must confirm the weights before the engine starts.
    """
    supported: Callable[..., bool] = _supported_alone if len(nets) == 1 else _supported
    # Collected once: a walk over all layers took a tenth of a call with one clip. The
    # state below notices a layer that was replaced.
    norms = {net: _norm_layers(net) for net in nets} if supported(*nets) else {}
    if not (
        norms
        and all(plain_layer(net) for net in nets)
        and all(_normalization(layers) for layers in norms.values())
    ):
        raise ValueError("expected an unmodified PyanNet or WeSpeaker ResNet34")
    states = {
        net: Float32FingerprintState(torch, net, device=next(net.parameters()).device)
        for net in nets
    }

    def check(net: Any) -> Callable[[], bool] | None:
        if not (supported(*nets) and _normalization(norms[net])):
            return None
        return states[net].start(torch, net, next(net.parameters()).device)

    return check


def _pack(packer: Any, model: Any, path: Path, *, filters: Any = None) -> Path:
    state = {
        key: value.detach().cpu().numpy() for key, value in model.state_dict().items()
    }
    packer.pack_state(
        state, {}, path, model_id=type(model).__name__, sinc_filters=filters
    )
    return path


def _sinc_filters(segmenter: Any, device: str) -> Any:
    """Return the taps of the first layer, as the target rounds them.

    ParamSincFB rounding can flip a powerset decision. The SDK's live network does not move, and its
    gradients do not change.
    """
    import torch

    with torch.no_grad():
        bank = deepcopy(segmenter.sincnet.conv1d[0].filterbank).to(device)
        return bank.filters()[:, 0, :].cpu().numpy()


def load_pair(
    packer: Any,
    segmentation: Any,
    embedding: Any,
    pair: Callable[[Any, Any], _PairT],
    segmenter: Any,
    embedder: Any,
    *,
    device: str,
) -> _PairT:
    """Pack exactly what the SDK loaded, including a local or revision-pinned bundle."""
    sinc_filters = _sinc_filters(segmenter, device)
    with TemporaryDirectory(prefix="tf-diar-") as directory:
        root = Path(directory)
        with ExitStack() as stack:
            first = stack.enter_context(
                segmentation(
                    _pack(
                        packer,
                        segmenter,
                        root / "segmentation.tfw",
                        filters=sinc_filters,
                    )
                )
            )
            second = stack.enter_context(
                embedding(_pack(packer, embedder, root / "embedding.tfw"))
            )
            engine = pair(first, second)
            stack.pop_all()
            return engine


def load_embedding(packer: Any, embedding: Callable[[Any], Any], embedder: Any) -> Any:
    """Pack the speaker network that the SDK loaded. The result has the shape of a pair."""
    with TemporaryDirectory(prefix="tf-diar-") as directory:
        engine = embedding(_pack(packer, embedder, Path(directory) / "embedding.tfw"))
    return SimpleNamespace(embedding=engine, close=engine.close)


def load_segmentation(
    packer: Any, segmentation: Callable[[Any], Any], segmenter: Any, *, device: str
) -> Any:
    """Pack the segmentation network that the SDK loaded. The result has the shape of a pair."""
    filters = _sinc_filters(segmenter, device)
    with TemporaryDirectory(prefix="tf-diar-") as directory:
        path = Path(directory) / "segmentation.tfw"
        engine = segmentation(_pack(packer, segmenter, path, filters=filters))
    return SimpleNamespace(segmentation=engine, close=engine.close)


def _waves(
    hooks: Any, torch: Any, target: str, model: Any, waves: Any, lengths: range
) -> bool:
    # Lightning can report "mps" or "cuda" while tensors carry a concrete index.
    parameter = next(model.parameters())
    return (
        hooks.strided_tensor(torch, waves)
        and waves.device == parameter.device
        and _audio.supports_device(torch, target, waves.device)
        and waves.dtype == parameter.dtype == torch.float32
        and hooks.inference_context(torch, model, waves)
        and waves.ndim == 3
        and waves.shape[1] == 1
        and all(waves.shape)
        and waves.shape[-1] in lengths
    )


def _segment_batch(target: str, waves: Any) -> bool:
    # Only the CUDA segmentation engine requires the entire batch in one upload.
    return target != "cuda" or bool(waves.shape[0] * waves.shape[-1] <= 1 << 31)


def _weights(torch: Any, hooks: Any, waves: Any, weights: Any) -> bool:
    return (
        hooks.strided_tensor(torch, weights)
        and weights.device == waves.device
        and weights.dtype == waves.dtype
        and weights.ndim in (2, 3)
        and weights.shape[0] == waves.shape[0]
        and all(weights.shape)
        and weights.shape[-1] <= _MAX_SAMPLES
        and (weights.ndim == 2 or weights.shape[1] <= _MAX_MASKS)
    )


def _shared_audio(torch: Any, waves: Any, weights: Any) -> tuple[Any, Any, Any]:
    """Fold neighbouring rows with the same audio into one row with several masks.

    The SDK repeats each window once per local speaker, and only the pooling after
    the network depends on the mask. Returns the distinct windows, their masks
    ``[windows, masks, frames]`` and the place of every input row in that grid.
    """
    if weights is None or weights.ndim != 2 or waves.shape[0] < 2:
        return waves, weights, None
    same = (waves[1:] == waves[:-1]).flatten(1).all(1).tolist()
    if not any(same):
        return waves, weights, None
    first, place = [0], [(0, 0)]
    for row, repeated in enumerate(same, 1):
        window, mask = place[-1]
        if repeated and mask + 1 < _MAX_MASKS:
            place.append((window, mask + 1))
        else:
            first.append(row)
            place.append((window + 1, 0))
    width = 1 + max(mask for _, mask in place)
    # A window with fewer masks repeats its first one. Those results are not read.
    grid = [[row] * width for row in first]
    for row, (window, mask) in enumerate(place):
        grid[window][mask] = row
    spots = [window * width + mask for window, mask in place]
    return waves[first], weights[torch.tensor(grid, device=weights.device)], spots


def _target(hooks: Any, requested: Any, *nets: Any) -> str:
    target = "cuda" if hooks._BACKEND == "cuda" else "mps"
    devices = (next(net.parameters()).device for net in nets)
    if not _audio.supports_device(hooks.torch_module(), target, *devices, requested):
        raise ValueError("unsupported pyannote device")
    return target


def _passed(hooks: Any, target: str, value: Any) -> Any:
    # The CUDA engine reads tensors on the card and leaves its results there. A
    # round trip through host memory took as long as the segmentation network.
    if target == "cuda" and getattr(value, "is_cuda", False) is True:
        return value
    return hooks.as_array(value)


def _ready(
    hooks: Any,
    record: dict[str, Any],
    where: str,
    same: Callable[[], bool],
    prepare: Callable[[], _InputsT],
) -> tuple[bool, _InputsT]:
    """Prepare the inputs of an engine while the card compares the weights: (the answer, the inputs).

    The engine may start only after a yes. Otherwise the call belongs to the original, and nothing has happened yet.
    """
    try:
        inputs = prepare()
    except Exception as exc:  # noqa: BLE001 - not a reason of the original's
        hooks.accelerator_failed(record, exc, where)
    finally:
        unchanged = same()  # also after an error, because a started check holds memory on the card
    return unchanged, inputs


def _segmentation_forward(
    hooks: Any,
    target: str,
    segmenter: Any,
    check: Callable[[Any], Callable[[], bool] | None],
    segment: Callable[[Any], Any],
    record: dict[str, Any],
) -> Callable[..., Any]:
    """Return the ``forward`` of the segmentation network, in a pipeline or alone."""
    torch = hooks.torch_module()
    stock = segmenter.forward

    @wraps(stock)
    def forward(waveforms: Any) -> Any:
        refuse = partial(
            hooks.delegate, record, stock, "segmentation input or state", waveforms
        )
        if not (
            _waves(hooks, torch, target, segmenter, waveforms, _SEGMENT_SAMPLES)
            and _segment_batch(target, waveforms)
        ):
            return refuse()
        same = check(segmenter)
        if same is None:
            return refuse()

        where = "pyannote_diar.segmentation"
        valid, audio = _ready(
            hooks, record, where, same, lambda: _passed(hooks, target, waveforms)
        )
        if not valid:
            return refuse()
        return hooks.run_accelerated(
            record, where, lambda: hooks.tensor_like(segment(audio), waveforms)
        )

    return forward


def _embedding_forward(
    hooks: Any,
    target: str,
    embedder: Any,
    check: Callable[[Any], Callable[[], bool] | None],
    embed: Callable[[Any, Any], Any],
    record: dict[str, Any],
) -> Callable[..., Any]:
    """Return the ``forward`` of the speaker network, in a pipeline or alone."""
    torch = hooks.torch_module()
    stock = embedder.forward
    if precision := getattr(embed, "quant", None):
        record["embedding_precision"] = precision

    @wraps(stock)
    def forward(waveforms: Any, weights: Any = None) -> Any:
        refuse = partial(
            hooks.delegate, record, stock, "embedding input or state", waveforms, weights
        )
        if not _waves(hooks, torch, target, embedder, waveforms, _EMBED_SAMPLES) or (
            weights is not None and not _weights(torch, hooks, waveforms, weights)
        ):
            return refuse()
        same = check(embedder)
        if same is None:
            return refuse()

        def prepare() -> tuple[Any, Any, Any]:
            audio, masks, spots = _shared_audio(torch, waveforms, weights)
            return _passed(hooks, target, audio), _passed(hooks, target, masks), spots

        where = "pyannote_diar.embedding"
        valid, inputs = _ready(hooks, record, where, same, prepare)
        if not valid:
            return refuse()

        def infer() -> Any:
            audio, masks, spots = inputs
            vectors = embed(audio, masks)
            if spots is not None:
                vectors = vectors.reshape(-1, vectors.shape[-1])[spots]
            elif weights is None or weights.ndim == 2:
                vectors = vectors[:, 0]
            return hooks.tensor_like(vectors, waveforms)

        return hooks.run_accelerated(record, where, infer)

    return forward


def _sent(hooks: Any, torch: Any, wave: Any, network: Any) -> Any:
    """Return the recording on the card of the network, or as it is if that is no plain mono recording in FP32."""
    if not (
        hooks.strided_tensor(torch, wave)
        and wave.device.type == "cpu"
        and wave.dtype == torch.float32
        and wave.ndim == 2
        and wave.shape[0] == 1
        and 0 < wave.shape[1] <= _MAX_RECORDING
        and not wave.requires_grad
    ):
        return wave
    try:
        return wave.to(next(network.parameters()).device)
    except torch.cuda.OutOfMemoryError:
        return wave


def windows_on_card(hooks: Any, original: Callable[..., Any]) -> Callable[..., Any]:
    """Return ``Inference.slide``, which sends the recording to the card once for a network that was loaded alone.

    The SDK cuts the recording first and sends every window by itself, ten times the recording with its default step.
    """

    @wraps(original)
    def slide(self: Any, waveform: Any, *args: Any, **options: Any) -> Any:
        record = getattr(self.model, "tinyfused", None)
        if record and record["active"] and self.device.type == "cuda":
            waveform = _sent(hooks, hooks.torch_module(), waveform, self.model)
        return original(self, waveform, *args, **options)

    return slide


def _recording_on_card(
    hooks: Any, torch: Any, pipeline: Any, segmenter: Any
) -> Callable[..., Any]:
    """Return the ``apply`` of a pipeline that sends the recording to the card once.

    The SDK cuts it into windows of 10 s, one every second, and sends each window to the segmentation
    network and then once per local speaker to the speaker network: forty times the recording. It does
    the same with a recording that is on the card already, and then only cuts there.
    """
    stock = pipeline.apply

    def moved(file: Any) -> Any:
        wave = file.get("waveform") if type(file) is dict else None
        if not (
            wave is not None
            # Resampling on the card would round differently.
            and file.get("sample_rate") == pipeline._audio.sample_rate
            and file["sample_rate"] == segmenter.audio.sample_rate
            and not pipeline.training  # it keeps results in the caller's file
        ):
            return file
        sent = _sent(hooks, torch, wave, segmenter)
        return file if sent is wave else {**file, "waveform": sent}

    @wraps(stock)
    def apply(file: Any, *args: Any, **options: Any) -> Any:
        # A hook is given the file, so it keeps the caller's own.
        return stock(file if options.get("hook") else moved(file), *args, **options)

    return apply


def _frames_at_once(pipeline: Any) -> Callable[..., Any] | None:
    """Return the ``to_diarization`` of a pipeline without its Python loop over the frames.

    The loop took a sixth of a call for 30 s of audio. The rest is the SDK's own text, so an SDK with
    another text keeps its function (None).
    """
    stock = getattr(pipeline, "to_diarization", None)
    try:
        text = dedent(getsource(stock)) if stock else ""
    except (OSError, TypeError):
        return None
    if sha256(text.encode()).hexdigest() != _TO_DIARIZATION:
        return None
    sdk = stock.__globals__

    @wraps(stock)
    def to_diarization(segmentations: Any, count: Any) -> Any:
        np = sdk["np"]
        activations = sdk["Inference"].aggregate(
            segmentations,
            count.sliding_window,
            hamming=False,
            missing=0.0,
            skip_average=True,
        )
        missing = int(np.max(count.data)) - activations.data.shape[1]
        if missing > 0:
            activations.data = np.pad(activations.data, ((0, 0), (0, missing)))
        extent = activations.extent & count.extent
        activations = activations.crop(extent, return_data=False)
        count = count.crop(extent, return_data=False)
        frames = min(len(activations.data), len(count.data))
        order = np.argsort(-activations.data[:frames], axis=-1)
        binary = np.zeros_like(activations.data)
        # The most active speakers of a frame, as many as are counted there.
        active = np.arange(order.shape[1]) < count.data[:frames]
        np.put_along_axis(binary[:frames], order, active.astype(binary.dtype), axis=1)
        return sdk["SlidingWindowFeature"](binary, activations.sliding_window)

    return to_diarization


def setup(hooks: Any, load: Callable[..., Any]) -> Callable[..., Any]:
    return partial(_attach, hooks, load)


def _attach(
    hooks: Any,
    load: Callable[..., Any],
    pipeline: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(
        args,
        options,
        *hooks.HF_LOAD_OPTIONS,
        "use_auth_token",
        "hparams_file",
        "checkpoint",
    )
    segmenter = pipeline._segmentation.model
    embedder = pipeline._embedding.model_
    torch = hooks.torch_module()
    target = _target(hooks, options.get("device"), segmenter, embedder)
    check = _checkpoint(torch, segmenter, embedder)
    # This SDK property probes the original model with short inputs.
    getattr(pipeline._embedding, "min_num_samples", None)
    native = _audio.load(torch, target, load, segmenter, embedder)
    methods = {
        "_segmentation.model.forward": _segmentation_forward(
            hooks, target, segmenter, check, native.segmentation, record
        ),
        "_embedding.model_.forward": _embedding_forward(
            hooks, target, embedder, check, native.embedding, record
        ),
    }
    if target == "cuda" and hasattr(pipeline, "apply"):
        methods["apply"] = _recording_on_card(hooks, torch, pipeline, segmenter)
    if frames_at_once := _frames_at_once(pipeline):
        methods["to_diarization"] = frames_at_once
    return native, methods


@contextmanager
def _evaluating(model: Any) -> Iterator[None]:
    """Hold a model in evaluation mode, and give each layer its own mode back."""
    training = [layer for layer in model.modules() if layer.training]
    for layer in training:
        layer.training = False
    try:
        yield
    finally:
        for layer in training:
            layer.training = True


def setup_network(hooks: Any, load: Callable[..., Any]) -> Callable[..., Any]:
    """Attach the speaker or segmentation network that a caller loads without a pipeline."""

    def attach(
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        # These say where the file is and how to read it. Other keywords change the model.
        hooks.load_options(
            args,
            options,
            *hooks.HF_LOAD_OPTIONS,
            "checkpoint",
            "map_location",
            "strict",
            "subfolder",
            "use_auth_token",
        )
        torch = hooks.torch_module()
        target = _target(hooks, None, model)
        # The SDK returns the network in training mode, and Inference changes that later.
        # A call in training mode still goes to the original.
        with _evaluating(model):
            check = _checkpoint(torch, model)
            native = _audio.load(torch, target, load, model)
        if is_speaker_network(model):
            attached, network = _embedding_forward, native.embedding
        else:
            attached, network = _segmentation_forward, native.segmentation
        return native, {
            "forward": attached(hooks, target, model, check, network, record)
        }

    return attach


def separate_loaders(
    pipeline: Callable[[Any], Any], network: Callable[[Any], Any]
) -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    """Keep the hook of ``Model.from_pretrained`` out of pipelines.

    A pipeline loads its networks with the same method. They belong to the hook of the
    pipeline, or stay as they are if someone builds the pipeline by hand.
    """
    inside = local()

    def pipeline_factory(original: Any) -> Any:
        @wraps(original)
        def load(*args: Any, **options: Any) -> Any:
            outer, inside.pipeline = getattr(inside, "pipeline", False), True
            try:
                return original(*args, **options)
            finally:
                inside.pipeline = outer

        return pipeline(load)

    def network_factory(original: Any) -> Any:
        hooked = network(original)

        @wraps(original)
        def load(*args: Any, **options: Any) -> Any:
            # get_model of the SDK, which pipelines use, is the one that asks for strict=False.
            other = getattr(inside, "pipeline", False) or options.get("strict") is False
            return (original if other else hooked)(*args, **options)

        return load

    return pipeline_factory, network_factory
