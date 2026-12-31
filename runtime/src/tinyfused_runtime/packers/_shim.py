# SPDX-License-Identifier: MIT
"""Per-backend module loader for packer shims with isolated module globals."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Iterable
from types import CodeType, ModuleType
from typing import Any

_PRESERVED_META = (
    "__name__",
    "__file__",
    "__package__",
    "__spec__",
    "__loader__",
    "__cached__",
)

_CODE_CACHE: dict[tuple[str, str | None], tuple[CodeType, Any]] = {}


def _load_canonical_code(target: str) -> tuple[CodeType, Any]:
    spec = importlib.util.find_spec(target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot locate canonical packer module {target!r}")
    cache_key = (target, spec.origin)
    cached = _CODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    get_source = getattr(spec.loader, "get_source", None)
    code: CodeType | None = None
    if callable(get_source) and spec.origin:
        source = get_source(target)
        if source is not None:
            code = compile(source, spec.origin, "exec", optimize=0)
    if code is None:
        get_code = getattr(spec.loader, "get_code", None)
        if callable(get_code):
            code = get_code(target)
    if code is None:
        raise ImportError(f"Cannot compile canonical packer module {target!r}")
    result = (code, spec)
    _CODE_CACHE[cache_key] = result
    return result


class _SyncedShimModule(ModuleType):
    """Per-backend shim module that forwards non-local and ``PACK_VERSION`` updates to its private ``_impl``."""

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        impl = self.__dict__.get("_impl")
        local = self.__dict__.get("_shim_local")
        if impl is not None and (
            local is None or name not in local or name == "PACK_VERSION"
        ):
            setattr(impl, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        impl = self.__dict__.get("_impl")
        local = self.__dict__.get("_shim_local")
        if impl is not None and (
            local is None or name not in local or name == "PACK_VERSION"
        ):
            if hasattr(impl, name):
                delattr(impl, name)


def alias_packer(
    module_name: str,
    canonical: str,
    *,
    local: Iterable[str] = (),
    main_fn: Any = None,
) -> None:
    """Populate ``sys.modules[module_name]`` with isolated globals from ``tinyfused_runtime.packers.<canonical>``.

    Each backend shim executes the canonical packer code into its own isolated
    namespace so mutations (such as patching ``PACK_VERSION``) never leak
    between CUDA and Metal. When ``local`` overrides are present, canonical code
    runs inside a private per-backend ``_impl`` module so internal canonical
    calls never recurse into narrower backend wrappers while non-local and
    ``PACK_VERSION`` patches on the shim propagate only to that backend's
    ``_impl``.
    """
    if module_name == "__main__":
        import runpy

        local_main = (
            main_fn
            if callable(main_fn)
            else sys._getframe(1).f_globals.get("main")
        )
        if callable(local_main):
            local_main()
            return
        target = f"tinyfused_runtime.packers.{canonical}"
        existing = sys.modules.get(target)
        if existing is not None and hasattr(existing, "main"):
            existing.main()
            return
        prev = sys.modules.pop(target, None)
        try:
            runpy.run_module(target, run_name="__main__")
        finally:
            if prev is not None:
                sys.modules[target] = prev
        return

    target = f"tinyfused_runtime.packers.{canonical}"
    orig = sys.modules[module_name]
    ns = orig.__dict__
    saved_meta = {k: ns[k] for k in _PRESERVED_META if k in ns}
    local_names = frozenset(local)
    saved_local = {k: ns[k] for k in local_names if k in ns}
    code, spec = _load_canonical_code(target)

    if local_names:
        isolated = ModuleType(target)
        impl_ns = isolated.__dict__
        impl_ns["__name__"] = target
        impl_ns["__file__"] = spec.origin
        impl_ns["__package__"] = "tinyfused_runtime.packers"
        impl_ns["__spec__"] = spec
        exec(code, impl_ns)
        if "PACK_VERSION" in saved_local:
            impl_ns["PACK_VERSION"] = saved_local["PACK_VERSION"]
        for k, v in impl_ns.items():
            if k not in _PRESERVED_META:
                ns[k] = v
        ns.update(saved_meta)
        ns.update(saved_local)
        ns["_impl"] = isolated
        ns["_shim_local"] = local_names
        orig.__class__ = _SyncedShimModule
        return

    ns["__package__"] = "tinyfused_runtime.packers"
    ns["__spec__"] = spec
    try:
        exec(code, ns)
    finally:
        ns.update(saved_meta)
    if "_impl" not in ns:
        ns["_impl"] = importlib.import_module(target)
