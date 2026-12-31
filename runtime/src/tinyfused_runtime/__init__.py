# SPDX-License-Identifier: MIT
"""Guarded dispatch and in-place patches for tinyfused blocks."""

# Each name loads its module on first access, so importing the package stays cheap
# for blocks that only need the environment and result types. Type checkers see
# the same names eagerly; this constant avoids importing typing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from ._block import Block
    from ._env import ENV_VARS, Config, EnvVar, parse_env
    from ._models import (
        PatchResult,
        Reason,
        Status,
        TinyfusedError,
        TinyfusedFallbackWarning,
        distribution_version,
    )
    from ._patch import PatchTarget
    from ._telemetry import DispatchCall, Invocation, invocation

_EXPORTS = {
    "Block": "._block",
    "Config": "._env",
    "DispatchCall": "._telemetry",
    "ENV_VARS": "._env",
    "EnvVar": "._env",
    "Invocation": "._telemetry",
    "PatchResult": "._models",
    "PatchTarget": "._patch",
    "Reason": "._models",
    "Status": "._models",
    "TinyfusedError": "._models",
    "TinyfusedFallbackWarning": "._models",
    "distribution_version": "._models",
    "invocation": "._telemetry",
    "parse_env": "._env",
}

__all__ = [
    "Block",
    "Config",
    "DispatchCall",
    "ENV_VARS",
    "EnvVar",
    "Invocation",
    "PatchResult",
    "PatchTarget",
    "Reason",
    "Status",
    "TinyfusedError",
    "TinyfusedFallbackWarning",
    "distribution_version",
    "invocation",
    "parse_env",
]


def __getattr__(name: str) -> object:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
