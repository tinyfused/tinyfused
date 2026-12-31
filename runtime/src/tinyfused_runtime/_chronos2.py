# SPDX-License-Identifier: MIT
"""Accelerate Chronos-2: one forecast step, and whole calls for series without covariates."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import Any

from . import _chronos_frames
from ._model_watch import pywatch_handle
from ._native_hooks import distribution_version
from ._series_lengths import tables
from ._torch_state import (
    Float32FingerprintState,
    Float32State,
    WeightFingerprint,
    plain_layer,
    stores_values,
)
from ._vision import PackedModel


def _is_nn_module(torch: Any, model: Any) -> bool:
    nn_mod = getattr(getattr(torch, "nn", None), "Module", None)
    return isinstance(nn_mod, type) and isinstance(model, nn_mod)


class Checkpoint:
    """Track the parameters, forecast settings and nonpersistent RoPE buffers."""

    def __init__(self, torch: Any, model: Any) -> None:
        self.config = deepcopy(model.chronos_config)
        self._packed: PackedModel | None = None
        self.state: Float32FingerprintState | Float32State | None = None
        self.buffers: dict[str, Any] = {}
        self._compared: dict[str, tuple[Any, int, int, Any, Any, WeightFingerprint]] = {}
        is_mod = _is_nn_module(torch, model)
        if (
            is_mod
            and next(model.named_children(), None) is not None
            and next(model.parameters(recurse=False), None) is None
        ):
            self._packed = PackedModel(torch, model)
            self._pywatch_armed = pywatch_handle() is not None
            self._param_dtype_ref = next(model.parameters(), None)
            self.buffers = {
                name: tensor.detach().clone()
                for name, tensor in model.named_buffers(recurse=False)
            }
        else:
            state_cls: type[Float32FingerprintState | Float32State] = (
                Float32FingerprintState if is_mod else Float32State
            )
            self.state = state_cls(torch, model)
            self.buffers = {
                name: tensor.detach().clone() for name, tensor in model.named_buffers()
            }

    def _buffers_match(self, torch: Any, model: Any) -> bool:
        if not self.buffers and self._packed is not None:
            return next(model.named_buffers(recurse=False), None) is None
        named = (
            model.named_buffers(recurse=False)
            if self._packed is not None
            else model.named_buffers()
        )
        current = dict(named)
        if self.buffers.keys() != current.keys():
            return False
        for name, saved in self.buffers.items():
            value = current[name]
            if value.dtype != saved.dtype or value.device != model.device:
                return False
            if self._still_equal(name, value):
                continue
            ref = saved if value.device == saved.device else saved.to(value.device)
            if not torch.equal(value, ref):
                return False
            if (
                self._packed is not None
                and not value.is_inference()
                and value.layout is torch.strided
                and value.is_contiguous()
                and stores_values(value)
            ):
                self._compared[name] = (
                    value,
                    value._version,
                    int(value.data_ptr()),
                    value.shape,
                    value.stride(),
                    WeightFingerprint(torch, [value]),
                )
        return True

    def _still_equal(self, name: str, value: Any) -> bool:
        """Tell whether a buffer still has the same content since it was compared.

        PyTorch does not increment ``_version`` on ``.data`` writes, so checking
        the ``WeightFingerprint`` verifies full buffer content even when the
        version counter did not advance.
        """
        last = self._compared.get(name)
        if (
            last is None
            or last[0] is not value
            or value.is_inference()
            or last[1] != value._version
            or last[2] != int(value.data_ptr())
            or last[3] != value.shape
            or last[4] != value.stride()
            or value.is_neg()
        ):
            return False
        return last[5].unchanged()

    def matches(self, torch: Any, model: Any) -> bool:
        if not plain_layer(model) or self.config != model.chronos_config:
            return False
        # Chronos reads this ID from the outer transformer config at each step.
        if getattr(self.config, "use_reg_token", False) and (
            getattr(model.config, "reg_token_id", None) != 1
        ):
            return False
        if self._packed is not None:
            if not self._pywatch_armed and pywatch_handle() is not None:
                self._packed.watch_again()
                self._pywatch_armed = True
            ref_p = self._param_dtype_ref
            # Chronos takes and gives FP32 whatever the dtype of the model. The kernels are as close to FP32 as ever.
            if ref_p is not None and ref_p.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                return False
            return self._buffers_match(torch, model) and bool(
                self._packed.unchanged(model)
            )
        state = self.state
        if state is None:
            raise RuntimeError("Chronos-2 state missing")
        return self._buffers_match(torch, model) and state.matches(
            torch, model, model.device
        )


def _cuda_stream(torch: Any, device: Any) -> int:
    get_raw = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
    if get_raw is not None:
        return int(get_raw(device.index or 0))
    return int(torch.cuda.current_stream(device).cuda_stream)


def _signed(values: Any) -> Any:
    """Apply a pending sign, because the kernels and NumPy read the memory itself."""
    return values.resolve_neg() if hasattr(values, "resolve_neg") else values


def _positions(native: Any, lengths: Any, patches: int) -> Any:
    """Count what the network computes for a row: its patches, one for the register and those of the forecast."""
    return -(-lengths // native.patch_size) + 1 + patches


def _filled(torch: Any, context: Any) -> Any:
    """Return the length of each row from its first number on."""
    numbers = ~torch.isnan(context)
    first = numbers.to(torch.uint8).argmax(1)  # the first of equal ones, and 0 where there is none
    return context.shape[1] - first.cpu().numpy()


def _parts(native: Any, filled: Any, group: Any, patches: int) -> list[Any]:
    """Return the rows of each table and its length, if more than one table is better. A group stays together."""
    import numpy as np

    longest = np.zeros(group.max() + 1, dtype=np.int64)
    np.maximum.at(longest, group, filled)
    found = tables(_positions(native, longest, patches), np.bincount(group), len(group), native.pass_positions)
    return [(np.flatnonzero(np.isin(group, part)), int(longest[part].max())) for part in found] if len(found) > 1 else []


def _steps(native: Any, filled: Any, patches: int) -> tuple[Any, list[tuple[int, int]]] | None:
    """Return the rows by length, and how many of them with how many values form each table of one pass.

    Series of a group look at each other, so they cannot be in passes of their own. None where one table is as good.
    """
    import numpy as np

    filled, fixed = np.minimum(filled, native.context_length), native.table_positions
    lengths = _positions(native, filled, patches)
    found = tables(lengths, np.ones_like(lengths), len(lengths), fixed)
    while len(found) > native.most_tables:
        fixed *= 2
        found = tables(lengths, np.ones_like(lengths), len(lengths), fixed)
    empty = len(lengths) * lengths.max() - sum(len(part) * lengths[part].max() for part in found)
    if empty < 2 * native.pass_positions:
        return None
    return np.concatenate(found), [(len(part), int(filled[part].max())) for part in found]


def forecast(
    hooks: Any, native: Any, context: Any, groups: Any, future: Any, patches: int
) -> Any:
    """Forecast a batch, series that begin with empty places in tables of about their own length."""
    import numpy as np

    count, length = context.shape
    if count < 2 or count * _positions(native, length, patches) < 2 * native.pass_positions:
        return _forward(hooks, native, context, groups, future, patches)
    filled = _filled(hooks.torch_module(), context)
    group = np.arange(count) if groups is None else np.unique(hooks.as_array(groups), return_inverse=True)[1]
    parts = _parts(native, filled, group, patches)
    if not parts:
        shared = context.device.type == "cuda" and getattr(native, "has_tables", False) and group.max() + 1 < count
        steps = _steps(native, filled, patches) if shared else None
        if steps is None:
            return _forward(hooks, native, context, groups, future, patches)
        parts = [(steps[0], length, steps[1])]
    out = None
    for rows, length, *inside in parts:
        rows = hooks.torch_module().from_numpy(rows).to(context.device)
        some = [None if table is None else table[rows.to(table.device)] for table in (groups, future)]
        made = _forward(hooks, native, context[rows, -length:], *some, patches, *inside)
        out = made.new_empty((len(context), *made.shape[1:])) if out is None else out
        out[rows] = made
    return out


def _forward(
    hooks: Any, native: Any, context: Any, groups: Any, future: Any, patches: int, inside: Any = None
) -> Any:
    horizon = patches * native.patch_size
    context, future = _signed(context), _signed(future)
    get_torch = getattr(hooks, "torch_module", None)
    if (
        get_torch is not None
        and getattr(context.device, "type", None) == "cuda"
        and getattr(native, "has_device_forward", False)
    ):
        torch = get_torch()
        if isinstance(context, torch.Tensor):
            ctx_c = context.contiguous()
            b_sz, l_ctx = int(ctx_c.shape[0]), int(ctx_c.shape[1])
            fut_c = None
            l_fut = 0
            if future is not None:
                fut_c = future.to(device=ctx_c.device, dtype=torch.float32).contiguous()
                l_fut = int(fut_c.shape[1])
            grp_np = None
            if groups is not None and b_sz > 1:
                grp_np = (
                    groups.detach().cpu().to(dtype=torch.int32).numpy()
                    if isinstance(groups, torch.Tensor)
                    else hooks.as_array(groups)
                )
            out = torch.empty(
                (b_sz, native.num_quantiles, horizon),
                dtype=torch.float32,
                device=ctx_c.device,
            )
            native.forward_device(
                context_ptr=int(ctx_c.data_ptr()),
                b_sz=b_sz,
                l_ctx=l_ctx,
                prediction_length=horizon,
                out_ptr=int(out.data_ptr()),
                group_ids=grp_np,
                future_ptr=int(fut_c.data_ptr()) if fut_c is not None else 0,
                l_fut=l_fut,
                stream_ptr=_cuda_stream(torch, ctx_c.device),
                **({} if inside is None else {"tables": inside}),
            )
            return out
    result = native.forward_raw(
        hooks.as_array(context),
        prediction_length=horizon,
        group_ids=hooks.as_array(groups),
        future_covariates=None if future is None else hooks.as_array(future),
    )
    if result.shape != (len(context), native.num_quantiles, horizon):
        raise RuntimeError("unexpected Chronos-2 prediction shape")
    return hooks.tensor_like(result, context)


def _placement(torch: Any, device: Any, target: str) -> bool:
    if device.type == "cpu":
        return True
    if device.type != target:
        return False
    return target != "cuda" or bool(
        device.index == 0 and torch.cuda.current_device() == 0
    )


def _validate(pipeline: Any, native: Any) -> None:
    if (
        tuple(pipeline.quantiles) != tuple(native.quantiles)
        or pipeline.model_output_patch_size != native.patch_size
        or pipeline.model_context_length != native.context_length
        or pipeline.max_output_patches != native.max_output_patches
    ):
        raise ValueError("the loaded Chronos-2 pipeline does not match the checkpoint")


def _valid_context(
    hooks: Any, torch: Any, model: Any, native: Any, target: str, context: Any
) -> bool:
    return bool(
        _placement(torch, context.device, target)
        and context.device == model.device
        and context.dtype == torch.float32
        and not hooks.autocast_enabled(torch, context)
        and 1 <= context.shape[1] <= native.context_length
    )


def _step(
    hooks: Any,
    pipeline: Any,
    native: Any,
    record: dict[str, Any],
    target: str,
    checkpoint: Checkpoint | None = None,
) -> Callable[..., Any]:
    original = pipeline._predict_step
    model = pipeline.model
    torch = hooks.torch_module()
    checkpoint = checkpoint or Checkpoint(torch, model)

    @wraps(original)
    def predict(
        context: Any, group_ids: Any, future_covariates: Any, num_output_patches: int
    ) -> Any:
        args = (context, group_ids, future_covariates, num_output_patches)
        if (
            pipeline.model is not model
            or not _valid_context(hooks, torch, model, native, target, context)
            or type(num_output_patches) is not int
            or not 1 <= num_output_patches <= native.max_output_patches
            or not checkpoint.matches(torch, model)
        ):
            return hooks.delegate(
                record, original, "forecast context or model state", *args
            )
        return hooks.run_accelerated(
            record, "chronos2 forecast", forecast, hooks, native, *args
        )

    return predict


class Series:
    """``predict`` and ``predict_quantiles`` for plain series, from host memory to host memory.

    Chronos copies every series twice, builds a data set and a loader for one batch, waits for
    the card several times and cuts the answer apart again series by series. With a small batch
    that takes as long as the network. This class repeats the two methods of one release for a
    stack or a list of series without covariates: one table goes to the card and one comes
    back. Every other call, and a pipeline or a class that somebody changed, takes the way of
    Chronos, whose steps are accelerated too.
    """

    RELEASE = "3.0.0"  # of chronos-forecasting
    MODULE = "chronos.chronos2.pipeline"
    ROUTED = ("predict", "predict_quantiles", "_predict_step")
    READ = (
        "_predict_batch",
        "quantiles",
        "max_output_patches",
        "model_context_length",
        "model_output_patch_size",
        "model_prediction_length",
    )

    def __init__(
        self,
        hooks: Any,
        pipeline: Any,
        native: Any,
        record: dict[str, Any],
        target: str,
        checkpoint: Checkpoint,
    ) -> None:
        self.hooks, self.pipeline, self.native = hooks, pipeline, native
        self.record, self.target, self.checkpoint = record, target, checkpoint
        self.torch, self.model = hooks.torch_module(), pipeline.model
        cls = type(pipeline)
        self._class = {n: vars(cls)[n] for n in (*self.ROUTED, *self.READ)}
        self._bound = {n: getattr(pipeline, n) for n in self.ROUTED}
        torch = self.torch
        self._types = frozenset(
            (torch.float32, torch.float64, torch.float16, torch.int32, torch.int64)
        )

    @classmethod
    def fits(cls, pipeline: Any, native: Any) -> bool:
        """Tell whether the methods are those of the release that this class repeats."""
        if not getattr(native, "has_host_forward", False):
            return False
        if distribution_version("chronos-forecasting") != cls.RELEASE:
            return False
        names = vars(type(pipeline))
        found = [names.get(n) for n in (*cls.ROUTED, *cls.READ)]
        methods = [f.fget if isinstance(f, property) else f for f in found]
        return not vars(pipeline).keys() & {*cls.ROUTED, *cls.READ} and all(
            inspect.isfunction(f) and f.__module__ == cls.MODULE for f in methods
        )

    def _untouched(self) -> bool:
        """Tell whether Chronos would still run its own code around the accelerated step."""
        own, names = vars(self.pipeline), vars(type(self.pipeline))
        if any(names.get(n) is not f for n, f in self._class.items()):
            return False
        if any(n in own for n in self.READ):
            return False
        for name, method in self._bound.items():
            route = getattr(own.get(name), "__wrapped__", None)
            if getattr(route, "__wrapped__", None) != method:
                return False
        return True

    def _ready(self) -> bool:
        torch, model = self.torch, self.model
        return bool(
            self.pipeline.model is model
            and self._untouched()
            and _placement(torch, model.device, self.target)
            and not self.hooks.autocast_enabled(torch, model)
            and self.checkpoint.matches(torch, model)
        )

    def _plain(self, x: Any) -> bool:
        torch = self.torch
        return bool(
            type(x) is torch.Tensor
            and x.dtype in self._types
            and x.device.type == "cpu"
            and x.layout is torch.strided
            and not x.requires_grad
            and x.numel()
            and stores_values(x)
        )

    def _items(self, inputs: Any) -> Any:
        """Return a stack ``[n, variates, length]`` or a list, None for anything else."""
        import numpy as np

        torch = self.torch
        if type(inputs) is np.ndarray:
            inputs = torch.from_numpy(inputs)
        if type(inputs) is torch.Tensor:
            return inputs if inputs.ndim == 3 and self._plain(inputs) else None
        if type(inputs) is not list or not inputs:
            return None
        items = [torch.from_numpy(x) if type(x) is np.ndarray else x for x in inputs]
        if not all(self._plain(x) and 1 <= x.ndim <= 2 for x in items):
            return None
        shape = items[0].shape
        if all(x.shape == shape for x in items):
            stack = torch.stack(items)
            return stack if stack.ndim == 3 else stack.unsqueeze(1)
        return [x if x.ndim == 2 else x.unsqueeze(0) for x in items]

    def _tables(
        self, items: Any, length: int, rows: int, patches: int
    ) -> Iterator[tuple[Any, list[int], Any]]:
        """Yield a table for each batch, NaN before shorter series, the rows of each item and the places of the items."""
        import numpy as np

        torch = self.torch
        if type(items) is not list:
            count, variates = items.shape[:2]
            step = -(-rows // variates)
            for i in range(0, count, step):
                part = items[i : i + step, :, -length:]
                yield part.reshape(-1, part.shape[-1]), [variates] * len(part), range(i, i + len(part))
            return
        native, lengths = self.native, np.array([min(x.shape[1], length) for x in items])
        for places in tables(_positions(native, lengths, patches), [len(x) for x in items], rows, native.pass_positions):
            part = [items[i][:, -length:] for i in places]
            sizes, longest = [len(x) for x in part], max(x.shape[1] for x in part)
            table = torch.full(
                (sum(sizes), longest), torch.nan, device="cpu", dtype=torch.float32
            )
            at = 0
            for x, size in zip(part, sizes, strict=True):
                table[at : at + size, longest - x.shape[1] :] = x
                at += size
            yield table, sizes, places

    def _run(
        self,
        table: Any,
        sizes: list[int],
        horizon: int,
        arrange: Callable[[Any, list[int]], tuple[tuple[list[Any], ...], Callable[[], Any] | None]],
    ) -> Any:
        """Forecast one batch, and make the tensors for the caller while the card works.

        ``arrange`` cuts them from the table that is still empty, and names the rest that has
        to wait for the values.
        """
        import numpy as np

        torch, native = self.torch, self.native
        table = table.to(torch.float32).contiguous()
        shape = (len(table), native.num_quantiles, horizon)
        alone = len(sizes) == len(table)
        groups = (
            None if alone else np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        )
        parts, fill = None, None

        def meanwhile() -> int:
            nonlocal parts, fill
            out = torch.empty(shape, dtype=torch.float32, device="cpu")
            parts, fill = arrange(out, sizes)
            return int(out.data_ptr())

        native.forward_host(
            context_ptr=table.data_ptr(),
            b_sz=shape[0],
            l_ctx=table.shape[1],
            prediction_length=horizon,
            group_ids=groups,
            meanwhile=meanwhile,
        )
        if fill is not None:
            fill()
        return parts

    def forecasts(
        self,
        arrange: Callable[[Any, list[int]], tuple[tuple[list[Any], ...], Callable[[], Any] | None]],
        /,
        inputs: Any,
        prediction_length: Any = None,
        batch_size: Any = 256,
        context_length: Any = None,
        cross_learning: Any = False,
        limit_prediction_length: Any = False,
        **others: Any,
    ) -> list[Any] | None:
        """Return the lists that ``arrange`` makes, with an entry for each item, or None for Chronos."""
        native = self.native
        longest = native.max_output_patches * native.patch_size
        horizon = longest if prediction_length is None else prediction_length
        length = native.context_length if context_length is None else context_length
        if (
            others
            or cross_learning is not False
            or not (type(horizon) is int and 1 <= horizon <= longest)
            or not (type(length) is int and 1 <= length <= native.context_length)
            or not (type(batch_size) is int and batch_size >= 1)
        ):
            return None
        items = self._items(inputs)
        if items is None:
            return None
        # The last reason for Chronos, before the card starts or a number is drawn.
        if not self._ready():
            return None
        # The loader of Chronos takes a number from the generator of the caller.
        self.torch.empty((), dtype=self.torch.int64).random_()
        run, record = self.hooks.run_accelerated, self.record
        found, at = [], []
        for table, sizes, places in self._tables(items, length, batch_size, -(-horizon // native.patch_size)):
            found.append(run(record, "chronos2 forecast", self._run, table, sizes, horizon, arrange))
            at.extend(places)
        order = sorted(range(len(at)), key=at.__getitem__)
        lists = [[part for parts in made for part in parts] for made in zip(*found, strict=True)]
        return [[parts[i] for i in order] for parts in lists]

    def _parts(self, values: Any, sizes: list[int]) -> list[Any]:
        if len(sizes) == len(values):
            return list(self.torch.unsafe_split(values, 1))
        return list(self.torch.unsafe_split_with_sizes(values, sizes))

    def methods(self) -> dict[str, Callable[..., Any]]:
        whole, quantiles = self._bound["predict"], self._bound["predict_quantiles"]
        defaults = inspect.signature(quantiles).parameters["quantile_levels"].default

        def split(values: Any, sizes: list[int]) -> tuple[tuple[list[Any]], None]:
            return (self._parts(values, sizes),), None

        @wraps(whole)
        def predict(*args: Any, **kwargs: Any) -> Any:
            found = None
            if args or "inputs" in kwargs:
                found = self.forecasts(split, *args, **kwargs)
            if found is None:
                return whole(*args, **kwargs)
            return found[0]

        @wraps(quantiles)
        def predict_quantiles(
            inputs: Any,
            prediction_length: Any = None,
            quantile_levels: Any = defaults,
            **options: Any,
        ) -> Any:
            trained = self.pipeline.quantiles

            def choose(values: Any, sizes: list[int]) -> tuple[tuple[list[Any], ...], Callable[[], Any]]:
                torch, table = self.torch, values.transpose(1, 2)
                columns = torch.tensor(
                    [trained.index(q) for q in quantile_levels],
                    dtype=torch.int64,
                    device="cpu",
                )
                chosen = torch.empty(
                    (*table.shape[:2], len(columns)), dtype=table.dtype, device="cpu"
                )
                mean = table[..., trained.index(0.5)]
                return (self._parts(chosen, sizes), self._parts(mean, sizes)), (
                    lambda: torch.index_select(table, 2, columns, out=chosen)
                )

            known = type(quantile_levels) in (list, tuple) and 0.5 in trained
            found = None
            if known and set(quantile_levels).issubset(trained):
                found = self.forecasts(choose, inputs, prediction_length, **options)
            if found is None:
                return quantiles(
                    inputs,
                    prediction_length=prediction_length,
                    quantile_levels=quantile_levels,
                    **options,
                )
            return tuple(found)

        return {"predict": predict, "predict_quantiles": predict_quantiles}


def install(
    patches: Any,
    hooks: Any,
    load: Callable[..., Any],
    target: str,
    cache_dir: str | Path | None,
) -> bool:
    """Patch the step shared by predict, predict_quantiles and predict_df, and the first two."""

    def setup(
        pipeline: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
        native = load(
            hooks.pretrained_reference(ref, pipeline, options), cache_dir=cache_dir
        )
        try:
            _validate(pipeline, native)
            checkpoint = Checkpoint(hooks.torch_module(), pipeline.model)
            step = _step(hooks, pipeline, native, record, target, checkpoint)
            methods = {"_predict_step": step}
            if Series.fits(pipeline, native):
                series = Series(hooks, pipeline, native, record, target, checkpoint)
                methods.update(series.methods())
        except Exception:
            native.close()
            raise
        return native, methods

    return bool(
        patches.install(
            ("chronos", "Chronos2Pipeline", "from_pretrained", patches.loader(setup)),
            (
                "chronos.df_utils",
                "",
                "infer_freq_from_df",
                _chronos_frames.infer_freq_from_df,
            ),
            cache_dir=cache_dir,
        )
    )
