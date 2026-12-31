# SPDX-License-Identifier: MIT
"""Adapt the fitted TabICL v1 classifier to a backend-specific logits plan."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from pathlib import Path
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from numpy.typing import NDArray

from ._model_watch import ModelWatch
from ._torch_state import WeightFingerprint, checksums, no_global_hooks, plain_layer

TOO_LARGE = "table exceeds the size that the kernels support"
NO_MEMORY = "not enough free accelerator memory for the table"
_SETTINGS = (bool, int, float, str, FunctionType, BuiltinFunctionType)


class _Fit(NamedTuple):
    """The answer of the comparison, with the plan or the reason of a refusal."""

    network: Any
    plan: Any
    watch: Any = None
    # The values, if PyTorch does not count writes to them.
    sums: Any = None
    reason: str = ""

    def unchanged(self, network: Any) -> bool:
        if network is not self.network:
            return False
        if self.watch is None:  # A refusal stays until there is another network.
            return True
        import torch

        if self.sums is None:
            values_ok = True
        elif isinstance(self.sums, WeightFingerprint):
            values_ok = self.sums.unchanged()
        else:
            values_ok = _sums(network) == self.sums
        return (
            no_global_hooks(torch)
            and self.watch.known(network) is not None
            and values_ok
        )


def checkpoint_file(model: Any) -> Path:
    """Return the file that the estimator loaded its network from."""
    source = getattr(model, "model_path_", None) or getattr(model, "model_path", None)
    if not isinstance(source, (str, Path)) or not Path(source).is_file():
        raise ValueError("the fitted TabICL checkpoint is unavailable")
    return Path(source)


def _settings(layer: Any) -> dict[str, Any]:
    """Return the attributes that are no tensors, caches or helper objects."""
    names = vars(layer).items()
    methods = {k: v.__func__ for k, v in names if isinstance(v, MethodType)}
    return {k: v for k, v in names if isinstance(v, _SETTINGS)} | methods


def _layers(network: Any) -> list[Any]:
    return [(name, type(m), _settings(m)) for name, m in network.named_modules()]


def _sums(network: Any) -> list[int]:
    import torch

    return checksums(torch, network.state_dict().values())


def _uncounted_sums(network: Any) -> WeightFingerprint | None:
    """Return a fast device fingerprint for a network loaded in inference mode.

    Its tensors have no version counter, so every call has to verify the values.
    """
    import torch

    tensors = list(network.state_dict().values())
    if not any(x.is_inference() for x in tensors):
        return None
    return WeightFingerprint(torch, tensors)


def network_mismatch(model: Any) -> str:
    """Tell how the network differs from its checkpoint, or return an empty string.

    The plan is packed from the file. ``FinetunedTabICLClassifier`` trains a network
    and gives it to a new estimator that still names the file it started from.
    """
    import torch
    from tabicl._model.tabicl import TabICL  # type: ignore[import-not-found]

    network = model.model_
    saved = torch.load(checkpoint_file(model), map_location="cpu", weights_only=True)
    with torch.device("meta"):
        fresh = TabICL(**saved["config"]).eval()
    plain = no_global_hooks(torch) and all(map(plain_layer, network.modules()))
    if not plain or _layers(network) != _layers(fresh):
        return "layers of the network differ from its checkpoint"
    live, stored = network.state_dict(), saved["state_dict"]
    try:
        same = live.keys() == stored.keys() and checksums(
            torch, live.values()
        ) == checksums(torch, (stored[name] for name in live))
    except RuntimeError:  # The network is on two devices or not contiguous.
        same = False
    return "" if same else "weights of the network differ from its checkpoint"


def _full_precision(config: Any) -> bool:
    # TabICL resolves "auto" during fit, using both the device and table size.
    return all(
        getattr(getattr(config, stage, None), "use_amp", None) is False
        for stage in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")
    )


def _refusal(model: Any) -> str | None:
    """Name the setting of a fitted classifier that the plan does not cover."""
    if getattr(model.device_, "index", -1) not in (None, 0):
        return "the model is not on device 0"
    if getattr(model, "inference_config", None) is not None:
        return "a custom inference_config"
    if not _full_precision(getattr(model, "inference_config_", None)):
        return (
            "mixed precision, which TabICL turns on from 1024 rows or 60 features, "
            "needs use_amp=False"
        )
    if getattr(model, "model_kv_cache_", None) is not None:
        return "the fit keeps a key-value cache"
    if getattr(getattr(model, "model_", None), "training", None) is not False:
        return "the network is in training mode"
    return None


def _numeric_table(model: Any, X: Any) -> Any:
    if (
        not isinstance(X, (np.ndarray, list, tuple))
        or not hasattr(model, "classes_")
        or getattr(getattr(model, "ensemble_generator_", None), "X_", None) is None
        or not hasattr(model, "X_encoder_")
    ):
        return None
    return _numeric_input(X, getattr(model, "n_features_in_", None))


def _numeric_input(X: Any, features: int | None) -> Any:
    try:
        table = np.asarray(X)
    except ValueError:
        return None
    if (
        table.ndim != 2
        or not table.size
        or table.dtype.kind not in "iuf"
        or (features is not None and table.shape[1] != features)
    ):
        return None
    return table if _numeric_values(table) else None


def _numeric_values(table: Any) -> bool:
    return not (np.isinf(table).any() or np.isnan(table).all(axis=0).any())


def _ensemble_members(model: Any, table: Any, classes: int) -> Any:
    generator = model.ensemble_generator_
    # Reuse the fitted preprocessing and ensemble transformations, including
    # class and feature permutations. The native model receives preprocessed rows.
    data = generator.transform(model.X_encoder_.transform(table), mode="both")
    members = []
    for method, (tables, labels) in data.items():
        tables = _tables_seen(model, tables, generator.feature_shuffles_[method])
        shuffles = generator.class_shuffles_[method]
        for features, encoded, order in zip(tables, labels, shuffles):
            if not np.isfinite(features).all() or len(order) != classes:
                return None
            members.append((features, encoded, order))
    return members


def _tables_seen(model: Any, tables: Any, columns: Any) -> list[Any]:
    """Return the tables of the members as the network of TabICL sees them.

    It embeds only the first table of a batch and reorders the columns of the result
    for the others. The map that it uses for this is the inverse of their real order,
    so the answer depends on ``batch_size``.
    """
    reorder = model.model_.col_embedder.map_feature_shuffle
    batches = int(np.ceil(len(tables) / (model.batch_size or len(tables))))
    seen = []
    for batch in np.array_split(np.arange(len(tables)), batches):
        first = batch[0]
        seen.append(tables[first])
        seen += [
            tables[first][:, reorder(columns[first], columns[i])] for i in batch[1:]
        ]
    return seen


def _size_refusal(plan: Any, members: Any) -> str:
    if not members:
        return "estimator has no cached ensemble members"
    features, encoded, _ = members[0]  # All members have the same shape.
    train = len(encoded)
    return str(plan.reserve(train, len(features) - train, features.shape[1]))


def _softmax(model: Any, logits: NDArray[np.float32]) -> NDArray[np.float32]:
    scaled = logits / model.softmax_temperature
    exp = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    result: NDArray[np.float32] = exp / exp.sum(axis=1, keepdims=True)
    return result


def _infer(plan: Any, model: Any, members: Any) -> NDArray[np.float32]:
    # Accumulate in the SDK's order and undo each class permutation.
    classes = len(model.classes_)
    average: NDArray[np.float32] = np.zeros(
        (len(members[0][0]) - len(members[0][1]), classes), dtype=np.float32
    )
    for features, encoded, order in members:
        logits = plan.predict(features, encoded)[:, :classes]
        scores = logits if model.average_logits else _softmax(model, logits)
        average += scores[:, order]
    average /= len(members)
    if model.average_logits:
        average = _softmax(model, average)
    average /= average.sum(axis=1, keepdims=True)
    return average


class ClassifierHook:
    """Keep a plan only for the network that was fitted on this device.

    A refusal lasts until the estimator gets another network, for example from
    ``fit``. Another checkpoint file in the same place does not end it. A file that was
    missing or unreadable leaves no answer, so the next call tries again.
    """

    def __init__(self, hooks: Any, load: Callable[[Any], Any], device: str) -> None:
        self._hooks = hooks
        self._patches = hooks.ModelPatches("tabicl")
        self._load = load
        self._device = device
        # Models that never got a plan have no status record of their own.
        self._refused: WeakKeyDictionary[Any, dict[str, Any]] = WeakKeyDictionary()
        # The networks that the kernel does not support, so their file is read once.
        self._unsupported: WeakSet[Any] = WeakSet()

    def _here(self, model: Any) -> bool:
        device = getattr(getattr(model, "device_", None), "type", None)
        return hasattr(model, "classes_") and device == self._device

    def _attach(self, model: Any) -> Any:
        network = model.model_
        if network in self._unsupported:
            return None

        def setup(record: dict[str, Any]) -> Any:
            # Only the comparison with the file accepts a network. The watch tells
            # when to repeat it, so it starts first.
            watch = ModelWatch(lambda _: True, lambda _: True)
            watch.learn(network)
            if reason := network_mismatch(model):
                return _Fit(network, None, reason=reason), {}
            try:
                plan = self._load(model)
                if not 1 < len(model.classes_) <= plan.max_classes:
                    raise ValueError("unsupported TabICL class count")
            except ValueError:
                self._unsupported.add(network)
                raise
            return _Fit(network, plan, watch, _uncounted_sums(network)), {}

        return self._patches.load(model, setup)

    def _current(self, model: Any) -> Any:
        state = self._patches.state(model)
        if state is None:
            return None
        if state.native.unchanged(getattr(model, "model_", None)):
            return state
        # The next call compares the network with its checkpoint again.
        self._patches.detach(model)
        return None

    def _refused_record(self, model: Any) -> dict[str, Any]:
        if model not in self._refused:
            self._refused[model] = self._hooks.new_record("tabicl")
        return self._refused[model]

    def _wrap(self, original: Callable[..., Any]) -> Any:
        @wraps(original)
        def predict_proba(model: Any, X: Any, *args: Any, **kwargs: Any) -> Any:
            state = self._current(model)
            if not self._here(model):
                return original(model, X, *args, **kwargs)
            if reason := _refusal(model):
                record = state.record if state else self._refused_record(model)
                return self._hooks.delegate(
                    record, original, reason, model, X, *args, **kwargs
                )
            if args or kwargs:
                if state is None:
                    return original(model, X, *args, **kwargs)
                return self._hooks.delegate(
                    state.record, original, "predict options", model, X, *args, **kwargs
                )
            state = self._attach(model)
            if state is None:
                return original(model, X)
            return self._predict(state, original, model, X)

        return predict_proba

    def _predict(self, state: Any, original: Any, model: Any, X: Any) -> Any:
        if reason := state.native.reason:
            return self._hooks.delegate(state.record, original, reason, model, X)
        table = _numeric_table(model, X)
        if table is None:
            reason = "table is not a finite numeric matrix"
        else:
            members = _ensemble_members(model, table, len(model.classes_))
            reason = _size_refusal(state.native.plan, members)
            if not reason:
                return self._hooks.run_accelerated(
                    state.record,
                    "tabicl predict_proba",
                    lambda: _infer(state.native.plan, model, members),
                )
        return self._hooks.delegate(state.record, original, reason, model, X)

    def install(self) -> bool:
        return bool(
            self._patches.install(
                ("tabicl", "TabICLClassifier", "predict_proba", self._wrap),
            )
        )

    def uninstall(self) -> None:
        self._patches.uninstall()
        self._unsupported.clear()
        self._refused.clear()
