# SPDX-License-Identifier: MIT
"""Shared launch contract for optional regression SDK blocks."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from threading import RLock, local
from typing import Any, Callable, Literal
from weakref import WeakKeyDictionary

from . import _gpu
from .._env import size_limits
from .. import Block, PatchResult, PatchTarget, Reason, Status, distribution_version

# The largest batch that the kernels take.
_ROWS = 65536


def _backend() -> Literal["metal", "cuda"]:
    return "cuda" if sys.platform == "linux" else "metal"


def _supported_platform() -> bool:
    from platform import machine

    return (sys.platform, machine()) in {("darwin", "arm64"), ("linux", "x86_64")}


@lru_cache(maxsize=1)
def _available() -> bool:
    """Search for the GPU package once: a search reads files."""
    from importlib.util import find_spec

    if _backend() == "cuda":
        tested = distribution_version("cupy-cuda13x") == _gpu.CUPY_VERSION
        return tested and find_spec("cupy") is not None
    return find_spec("Metal") is not None


class _Plan:
    """One immutable table, with a prepared callable for each device used."""

    def __init__(self, table: Any, bias: float) -> None:
        self.table = table
        self.bias = bias
        self._runs: dict[int, _gpu.Predict] = {}

    def prepare(self, device: _gpu.Device) -> _gpu.Predict:
        if device.ordinal not in self._runs:
            self._runs[device.ordinal] = device.build(self.table, self.bias)
        return self._runs[device.ordinal]


class _Plans(local):
    """Bound CPU and device storage to two snapshots per thread and SDK."""

    def __init__(self) -> None:
        self.cache: list[tuple[bytes | str, _Plan | None]] = []
        # The number of trees of each model at the time it was refused.
        self.refused: WeakKeyDictionary[Any, int] = WeakKeyDictionary()
        self.failed: set[int] = set()


class ForestBlock:
    """The SDK adapter validates call options and serializes the fitted estimator.

    ``rows_per_core`` gives the batch from which the kernel was faster than the SDK,
    by backend and for each CPU core. The SDKs share a batch among the cores, but
    the serialization always takes the same time. Smaller batches stay with the SDK.
    The largest batch that the kernel takes always runs on it.

    ``trees`` counts the trees without a copy of the model. A model that was refused
    is serialized again only after that number changed.
    """

    def __init__(
        self,
        name: str,
        tested: frozenset[str],
        owner: str,
        method: str,
        options: Callable[[dict[str, Any]], bool],
        snapshot: Callable[[Any], bytes | str],
        pack: Callable[[Any], tuple[Any, float]],
        dtype: str,
        *,
        rows_per_core: dict[str, int] | None = None,
        trees: Callable[[Any], int] | None = None,
    ) -> None:
        self.original_import = name
        self._tested = tested
        self._owner = owner
        self._method = method
        self._options = options
        self._snapshot = snapshot
        self._pack = pack
        self._dtype = dtype
        self._backend = _backend()
        self._trees = trees
        least = (rows_per_core or {}).get(self._backend, 0) * (os.cpu_count() or 1)
        self._least = min(least, _ROWS)
        self._block = Block(
            name,
            distribution_version("tinyfused-" + name),
            tested=tested,
            original_version=self._version,
            backend=self._backend,
            platform=_supported_platform,
            capability=self._capable,
        )
        self._plans = _Plans()
        self._target: PatchTarget | None = None
        self._lock = RLock()

    def _capable(self) -> bool:
        if not _available():
            return False
        if not self._plans.failed:
            return True
        device = _gpu.current(self._backend)
        return device is not None and device.ordinal not in self._plans.failed

    def _version(self) -> str | None:
        return getattr(sys.modules.get(self.original_import), "__version__", None)

    def status(self) -> Status:
        return self._block.status()

    def patch(self) -> PatchResult:
        if self._version() not in self._tested:
            return PatchResult(False, Reason.UNTESTED_VERSION)
        with self._lock:
            if self._target is None:
                owner = getattr(sys.modules[self.original_import], self._owner)
                self._target = self._bind(owner)
            return self._block.patch(self._target)

    def unpatch(self) -> PatchResult:
        with self._lock:
            result = self._block.unpatch()
            self._plans = _Plans()
            return result

    def _bind(self, owner: type) -> PatchTarget:
        from inspect import signature

        call = signature(getattr(owner, self._method))
        # Unpatch may release cached models after selection but before dispatch.
        pending = local()

        def supported(*args: Any, **kwargs: Any) -> bool | Reason:
            try:
                bound = call.bind(*args, **kwargs)
                values = dict(bound.arguments)
                model = values.pop("self")
                data = values.pop("data")
                if (
                    type(model) is not owner
                    or not _dense(data)
                    or not self._options(values)
                ):
                    return False
                if len(data) < self._least and size_limits():
                    return Reason.ORIGINAL_FASTER
                pending.run = self._prepare(model)
                return pending.run is not None
            except (
                TypeError,
                ValueError,
                KeyError,
                AttributeError,
                RuntimeError,
                ImportError,
                OSError,
                MemoryError,
            ):
                return False

        def predict(*args: Any, **kwargs: Any) -> Any:
            data = call.bind(*args, **kwargs).arguments["data"]
            run: _gpu.Predict | None = pending.run
            del pending.run
            if run is None:
                raise RuntimeError("No matching forest plan")
            result = run(data)
            return result.astype(self._dtype, copy=False)

        return PatchTarget(owner, self._method, predict, supported)

    def _prepare(self, model: Any) -> _gpu.Predict | None:
        device = _gpu.current(self._backend)
        if device is None:
            return None
        plan = self._plan(model)
        if plan is None:
            return None
        try:
            return plan.prepare(device)
        except (RuntimeError, OSError, ImportError, MemoryError):
            # Retry a failed device only after explicit unpatch / patch.
            self._plans.failed.add(device.ordinal)
            return None

    def _plan(self, model: Any) -> _Plan | None:
        plans = self._plans
        trees = self._trees(model) if self._trees else None
        # A refusal that lasts too long costs speed. It gives no wrong result.
        if trees is not None and plans.refused.get(model) == trees:
            return None
        # A booster is mutable. Neither identity nor tree count proves freshness.
        snapshot = self._snapshot(model)
        # Comparing takes a tenth of the time of a hash.
        found = [plan for known, plan in plans.cache if known == snapshot]
        if found:
            return found[0]
        try:
            plan = _Plan(*self._pack(model))
        except ValueError:
            plan = None
            if trees is not None:
                plans.refused[model] = trees
        plans.cache = [*plans.cache[-1:], (snapshot, plan)]
        return plan


def _dense(data: Any) -> bool:
    import numpy as np  # type: ignore[import-not-found]

    return (
        type(data) is np.ndarray
        and data.dtype == np.float32
        and data.ndim == 2
        and data.shape[1] == 32
        and 0 < data.shape[0] <= _ROWS
        and data.flags.c_contiguous
        and data.flags.writeable
    )
