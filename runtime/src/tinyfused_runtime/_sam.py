# SPDX-License-Identifier: MIT
"""Segment Anything 1.0 routing. The SDK remains the owner of the image state."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from copy import copy
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any

from ._model_watch import ModelWatch, Reference, SameLayers
from ._torch_state import plain_layer
from ._verify import VerifiedSetter

# Ordered tensor names, shapes and contiguous FP32 bytes from Meta's
# sam_vit_b_01ec64.pth, independent of the checkpoint container.
_VIT_B = "ce12fdd7ec49fbd74df6a593dd269229428236971367dcd2fd05e0ba296a38fb"


def _weights(model: Any) -> dict[str, Any]:
    digest = hashlib.sha256()
    arrays = {}
    for key, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str(tuple(data.shape)).encode())
        digest.update(memoryview(data).cast("B"))
        arrays[key] = data
    if digest.hexdigest() != _VIT_B:
        raise ValueError("unrecognized SAM ViT-B weights")
    return arrays


def _normalization(torch: Any, model: Any) -> bool:
    def expected(actual: Any, values: list[float]) -> bool:
        ref = torch.tensor(values, dtype=torch.float32, device=model.device).view(
            3, 1, 1
        )
        return bool(actual.dtype == torch.float32 and torch.equal(actual, ref))

    return expected(model.pixel_mean, [123.675, 116.28, 103.53]) and expected(
        model.pixel_std, [58.395, 57.12, 57.375]
    )


def _active_device(torch: Any, device: Any) -> bool:
    return bool(device.type == "mps" or device.index == torch.cuda.current_device())


def _plain(model: Any) -> bool:
    if model.training or {"preprocess", "postprocess_masks"} & vars(model).keys():
        return False
    return all(not name or plain_layer(m) for name, m in model.named_modules())


def _global_hooks(torch: Any) -> bool:
    hooks = torch.nn.modules.module
    return bool(hooks._global_forward_hooks or hooks._global_forward_pre_hooks)


class _Copies:
    """The values that the native engine packed, split by the method that reads them."""

    def __init__(self, model: Any) -> None:
        def tensors(*parts: Any) -> list[Any]:
            return [x for p in parts for x in (*p.parameters(), *p.buffers())]

        self.prompt = Reference(tensors(model.prompt_encoder, model.mask_decoder))
        pixels = (model.pixel_mean, model.pixel_std)
        self.image = Reference((*tensors(model.image_encoder), *pixels))


class _Features:
    """The features that the caller can reach, their memory and their values.

    The object can stay the same while its memory is exchanged. ``Reference``
    alone would go on reading the old memory, which it keeps alive.
    """

    def __init__(self, tensor: Any) -> None:
        self.tensor = tensor
        self.place = self._current()
        self.values = Reference((tensor,))

    def _current(self) -> tuple[Any, ...]:
        x = self.tensor
        return x.data_ptr(), x.shape, x.stride(), x.dtype, x.device, x.is_neg()

    def in_place(self) -> bool:
        return self._current() == self.place


class _Checkpoint:
    """Notice every change of the model whose weights the native engine packed.

    Layers and tensors are only looked at. The values are compared on the device,
    for a prompt those of the prompt encoder and the mask decoder.
    """

    def __init__(self, hooks: Any, model: Any) -> None:
        self.hooks = hooks
        self.torch = hooks.torch_module()
        self.device = model.device
        self.model = model
        methods = (
            "preprocess",
            "postprocess_masks",
            "predict_masks",
            "get_dense_pe",
            "_embed_points",
            "forward_with_coords",
            "_pe_encoding",
        )
        same = SameLayers(model, methods)
        self.watch = ModelWatch(
            lambda model: _plain(model) and same(model),
            self._packed,
            methods=methods,
            copies=True,
        )

    def _packed(self, model: Any) -> bool:
        tensors = model.state_dict().values()
        if any(x.dtype != self.torch.float32 for x in tensors):
            return False
        if any(x.device != self.device for x in tensors):
            return False
        # An unknown digest raises a ValueError, which the watch takes as a refusal.
        return bool(_weights(model)) and _normalization(self.torch, model)

    def _copies(self, model: Any) -> _Copies | None:
        entry = self.watch.known(model) or self.watch.learn(model)
        if not entry.accepted:
            return None
        if entry.plan is None:
            entry.plan = _Copies(model)
        copies: _Copies = entry.plan
        return copies

    def reference(self, features: Any) -> _Features:
        """Remember the features that the caller can reach and change."""
        return _Features(features)

    def _usable(self, model: Any) -> bool:
        if model is not self.model or model.device != self.device:
            return False
        if not _active_device(self.torch, self.device):
            return False
        if self.hooks.device_autocast_enabled(self.torch, self.device):
            return False
        return not _global_hooks(self.torch)

    def matches(self, model: Any) -> bool:
        """Tell whether the whole model is still the packed one."""
        copies = self._copies(model) if self._usable(model) else None
        return copies is not None and copies.prompt.current(copies.image)

    def decodes(self, model: Any, features: _Features) -> bool:
        """Tell whether a prompt gives the same answer as when the image was set."""
        if not self._usable(model) or not features.in_place():
            return False
        copies = self._copies(model)
        return copies is not None and copies.prompt.current(features.values)


def _image_supported(torch: Any, device: Any, image: Any, size: Any) -> bool:
    if (
        type(image) is not torch.Tensor
        or image.device != device
        or image.dtype != torch.uint8
    ):
        return False
    if (
        type(size) is not tuple
        or len(size) != 2
        or not all(type(v) is int and 0 < v <= 16384 for v in size)
    ):
        return False
    scale = 1024 / max(size)
    shape = tuple(int(v * scale + 0.5) for v in size)
    return min(shape) > 0 and tuple(image.shape) == (1, 3, *shape)


def _point_types(coords: Any, labels: Any) -> bool:
    import numpy as np

    if type(coords) is not np.ndarray or type(labels) is not np.ndarray:
        return False
    integers = (np.int32, np.int64)
    return (
        coords.dtype in (*integers, np.float32, np.float64) and labels.dtype in integers
    )


def _points_supported(coords: Any, labels: Any) -> bool:
    import numpy as np

    if not _point_types(coords, labels):
        return False
    if coords.ndim != 2:
        return False
    n = len(coords)
    return bool(
        1 <= n <= 10
        and coords.shape == (n, 2)
        and labels.shape == (n,)
        and np.isfinite(coords).all()
        and np.isin(labels, (0, 1)).all()
    )


class _Image:
    """Keep the caller's exposed features separate from the native decoder keys."""

    def __init__(self, predictor: Any, native: Any, snapshot: _Checkpoint) -> None:
        self.predictor = predictor
        self.transform = predictor.transform
        self.native = native
        self.snapshot = snapshot
        self.features: Any = None
        self.reference: Any = None

    def encode(self, image: Any, size: tuple[int, int]) -> None:
        p = self.predictor
        p.reset_image()
        self.native.set_torch_image(image, size)
        self.features = self.native.get_image_embedding(as_torch=True).to(
            self.snapshot.device
        )
        self.reference = self.snapshot.reference(self.features)
        p.original_size = size
        p.input_size = tuple(image.shape[2:])
        p.features = self.features
        p.is_image_set = True

    def _same_geometry(self) -> bool:
        p = self.predictor
        if (
            p.original_size != self.native.original_size
            or p.input_size != self.native.input_size
        ):
            return False
        if p.transform is not self.transform or p.transform.target_length != 1024:
            return False
        return not {"apply_coords", "get_preprocess_shape"} & vars(p.transform).keys()

    def current(self) -> bool:
        p = self.predictor
        if (
            not p.is_image_set
            or self.features is None
            or p.features is not self.features
        ):
            return False
        if p.model.mask_threshold != 0.0 or "predict_torch" in vars(p):
            return False
        return self._same_geometry() and bool(
            self.snapshot.decodes(p.model, self.reference)
        )


def _methods(image: _Image, record: dict[str, Any]) -> dict[str, Callable[..., Any]]:
    p = image.predictor
    snapshot = image.snapshot
    hooks = snapshot.hooks
    upstream_set = p.set_torch_image
    upstream_predict = p.predict
    lock = RLock()

    @wraps(upstream_set)
    def set_image(transformed_image: Any, original_image_size: Any) -> Any:
        with lock:
            image.features = image.reference = None
            args = (transformed_image, original_image_size)
            if not _image_supported(
                snapshot.torch, snapshot.device, *args
            ) or not snapshot.matches(p.model):
                return hooks.delegate(
                    record,
                    upstream_set,
                    "unsupported SAM image or modified model",
                    *args,
                )
            return hooks.run_accelerated(record, "SAM image", image.encode, *args)

    @wraps(upstream_predict)
    def predict(
        point_coords: Any = None,
        point_labels: Any = None,
        box: Any = None,
        mask_input: Any = None,
        multimask_output: bool = True,
        return_logits: bool = False,
    ) -> Any:
        args = (
            point_coords,
            point_labels,
            box,
            mask_input,
            multimask_output,
            return_logits,
        )
        with lock:
            points = (
                box is None
                and mask_input is None
                and _points_supported(point_coords, point_labels)
            )
            flags = type(multimask_output) is bool and type(return_logits) is bool
            if not points or not flags or not image.current():
                return hooks.delegate(
                    record,
                    upstream_predict,
                    "unsupported SAM prompt or changed image",
                    *args,
                )
            return hooks.run_accelerated(
                record, "SAM prompt", image.native.predict, *args
            )

    def reference(*args: Any, **kwargs: Any) -> Any:
        # The SDK setter replaces feature and geometry fields. Keep its writes
        # on a separate receiver so verification cannot invalidate the decoder.
        shadow = copy(p)
        upstream_set.__func__(shadow, *args, **kwargs)
        return shadow.features

    setter = VerifiedSetter(set_image, lambda: p.features, reference)
    return {"set_torch_image": setter, "predict": predict}


def _prepare(
    predictor: Any,
    record: dict[str, Any],
    hooks: Any,
    pack: Callable[..., Any],
    load: Callable[..., Any],
) -> Any:
    model = predictor.model
    weights = _weights(model)
    snapshot = _Checkpoint(hooks, model)
    if not snapshot.matches(model):
        raise ValueError("SAM requires an unchanged FP32 model on the active device")
    with TemporaryDirectory(prefix="tinyfused-sam-") as tmp:
        path = Path(tmp) / "sam.tfw"
        pack(weights, path, _VIT_B)
        native = load(path, snapshot.device)
    record.update(
        precision="fp16", effective_precision="fp16", device=str(snapshot.device)
    )
    return native, _methods(_Image(predictor, native, snapshot), record)


def install(
    patches: Any,
    hooks: Any,
    target: str,
    pack: Callable[..., Any],
    load: Callable[..., Any],
) -> bool:
    def constructor(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def initialize(predictor: Any, *args: Any, **kwargs: Any) -> None:
            patches.detach(predictor)
            original(predictor, *args, **kwargs)
            if not _candidate(predictor, target):
                return
            patches.load(
                predictor, lambda record: _prepare(predictor, record, hooks, pack, load)
            )

        return initialize

    return bool(
        patches.install(("segment_anything", "SamPredictor", "__init__", constructor))
    )


def _candidate(predictor: Any, target: str) -> bool:
    model = predictor.model
    if getattr(getattr(model, "device", None), "type", None) != target:
        return False
    from segment_anything import SamPredictor
    from segment_anything.modeling import Sam

    return (
        type(predictor) is SamPredictor
        and type(model) is Sam
        and len(model.image_encoder.blocks) == 12
        and model.image_encoder.img_size == 1024
    )
