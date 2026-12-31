# SPDX-License-Identifier: MIT
"""Reusable single-decision hook dispatch pipeline (Template Method).

Enforces the two core drop-in invariants in one place:
1. All admission checks run *before* native execution starts (``prepare`` returns
   either a delegation reason ``str`` or an opaque prepared payload).
2. Once native execution starts via ``hooks.run_accelerated(...)``, call-time
   failures propagate and never replay the original upstream implementation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from inspect import Parameter
from typing import Any, Generic, TypeVar

from tinyfused_runtime._protocols import DropInHooks

_Prepared = TypeVar("_Prepared")


def _bind_single_key(
    args: tuple[Any, ...], kwargs: Mapping[str, Any], key: str
) -> dict[str, Any] | None:
    if not kwargs and len(args) == 1:
        return {key: args[0]}
    if not args and len(kwargs) == 1 and key in kwargs:
        return {key: kwargs[key]}
    return None


def bind_forward_args(
    sig: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    single_key: str | None = None,
) -> dict[str, Any] | str:
    """Bind positional & keyword arguments against an upstream ``forward`` signature."""
    if single_key is not None and (single := _bind_single_key(args, kwargs, single_key)) is not None:
        return single
    try:
        bound = sig.bind(*args, **kwargs)
    except TypeError:
        return "forward arguments do not match expected signature"
    bound.apply_defaults()
    merged = dict(bound.arguments)
    for name, param in sig.parameters.items():
        if param.kind == Parameter.VAR_KEYWORD:
            merged.update(merged.pop(name, ()))
    extra = set(merged.keys()) - allowed
    if extra:
        return f"unsupported forward options {sorted(extra)}"
    return merged


def check_forward_options(
    hooks: DropInHooks,
    bound: Mapping[str, Any],
    config: Any,
    disallowed: Sequence[tuple[str, str]],
) -> str | None:
    """Return a delegation reason if any disallowed option or output flag is active."""
    for key, reason in disallowed:
        if bound.get(key) is not None:
            return reason
    if hooks.config_flag(bound, config, "output_attentions"):
        return "output_attentions=True"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    return None


def run_hook_call(
    hooks: DropInHooks,
    record: dict[str, Any],
    original: Callable[..., Any],
    where: str,
    prepare: Callable[[], _Prepared | str],
    run_native: Callable[[_Prepared], Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute one hook call: decide once, then delegate or accelerate."""
    prepared = prepare()
    if isinstance(prepared, str):
        return hooks.delegate(record, original, prepared, *args, **kwargs)
    return hooks.run_accelerated(record, where, run_native, prepared)


def run_guarded_native(
    on_delegate: Callable[[], Any],
    prepare: Callable[[], _Prepared | None],
    run_native: Callable[[_Prepared], Any],
    /,
) -> Any:
    """Execute a lazy-wrapper call whose prepare returns ``None`` to delegate."""
    prepared = prepare()
    if prepared is None:
        return on_delegate()
    return run_native(prepared)


class HookPipeline(Generic[_Prepared]):
    """Template Method wrapper binding ``prepare`` and ``run_native`` to one hooked method."""

    def __init__(
        self,
        hooks: DropInHooks,
        record: dict[str, Any],
        where: str,
        prepare: Callable[..., _Prepared | str],
        run_native: Callable[[_Prepared], Any],
    ) -> None:
        self._hooks = hooks
        self._record = record
        self._where = where
        self._prepare = prepare
        self._run_native = run_native

    def wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        """Return a ``@wraps(original)`` function executing this pipeline."""
        hooks = self._hooks
        record = self._record
        where = self._where
        prepare = self._prepare
        run_native = self._run_native

        @wraps(original)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            return run_hook_call(
                hooks,
                record,
                original,
                where,
                lambda: prepare(*args, **kwargs),
                run_native,
                *args,
                **kwargs,
            )

        return wrapped
