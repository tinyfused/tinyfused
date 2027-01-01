# SPDX-License-Identifier: MIT
"""Registry and validation for tinyfused environment variables."""

import os
import re
import warnings
from collections.abc import Mapping
from functools import lru_cache
from threading import RLock
from types import MappingProxyType

from ._categories import CATEGORIES
from ._models import _Record


class EnvVar(_Record):
    """Describe a supported tinyfused environment variable.

    Parameters
    ----------
    type : str
        Accepted syntax for the variable's value.
    default : str
        Value used when the variable is unset.
    read_time : str
        When the runtime reads the variable.
    precedence : str
        How the variable affects other runtime settings.
    description : str
        Effect of setting the variable.
    scope : str
        Blocks that use the variable.

    Examples
    --------
    >>> ENV_VARS['TINYFUSED_QUIET'].default
    '0'
    """

    __slots__ = _fields = (
        "type",
        "default",
        "read_time",
        "precedence",
        "description",
        "scope",
    )
    __match_args__ = _fields
    type: str
    default: str
    read_time: str
    precedence: str
    description: str
    scope: str

    def __init__(
        self,
        type: str,
        default: str,
        read_time: str,
        precedence: str,
        description: str,
        scope: str,
    ) -> None:
        set_field = object.__setattr__
        set_field(self, "type", type)
        set_field(self, "default", default)
        set_field(self, "read_time", read_time)
        set_field(self, "precedence", precedence)
        set_field(self, "description", description)
        set_field(self, "scope", scope)


ENV_VARS: Mapping[str, EnvVar] = MappingProxyType(
    {
        "TINYFUSED_DISABLE": EnvVar(
            type="0, 1, true/yes/on/all/*, false/no/off, or comma-separated canonical block or native engine IDs",
            default="0",
            read_time="At patch, status, and each routed call; unknown names are reported once with a warning and ignored",
            precedence="Overrides version, platform, capability, and argument guards",
            description="Route all or selected blocks to their original implementations",
            scope="All blocks",
        ),
        "TINYFUSED_QUIET": EnvVar(
            type="0 or 1",
            default="0",
            read_time="At patch, status, and each routed call; unknown names are reported once with a warning and ignored",
            precedence="Controls fallback warnings independently of backend selection",
            description="Suppress fallback warnings",
            scope="All blocks",
        ),
        "TINYFUSED_SIZE_LIMITS": EnvVar(
            type="0 or 1",
            default="1",
            read_time="At each routed call; validated at patch and status",
            precedence="0 lifts only the size limits; all other guards still apply",
            description="Leave a request to the original if that was measured to be faster for its size",
            scope="Blocks with a size limit",
        ),
        "TINYFUSED_AUTO": EnvVar(
            type="0 or 1",
            default="0",
            read_time="At interpreter start by the tinyfused-auto.pth hook; validated at patch and status",
            precedence="1 imports tinyfused.auto before the program runs, like python -m tinyfused run",
            description="Activate installed blocks in every Python process without code changes",
            scope="All blocks",
        ),
        "TINYFUSED_VERIFY": EnvVar(
            type="0 or 1",
            default="0",
            read_time="At each routed native call; validated at patch and status",
            precedence="Changes no output: the native result is returned and the original runs only as a shadow",
            description="Run the original beside the first TINYFUSED_VERIFY_CALLS accelerated calls of each engine and log one parity line per call to stderr",
            scope="tinyfused-metal and tinyfused-cuda routed drop-ins",
        ),
        "TINYFUSED_VERIFY_CALLS": EnvVar(
            type="Positive integer",
            default="3",
            read_time="At each routed native call while TINYFUSED_VERIFY=1",
            precedence="Ignored unless TINYFUSED_VERIFY=1",
            description="Number of accelerated calls per engine that TINYFUSED_VERIFY checks",
            scope="tinyfused-metal and tinyfused-cuda routed drop-ins",
        ),
        "TINYFUSED_VERIFY_STRICT": EnvVar(
            type="0 or 1",
            default="0",
            read_time="At each verified call while TINYFUSED_VERIFY=1; validated at patch and status",
            precedence="Ignored unless TINYFUSED_VERIFY=1",
            description="Raise TinyfusedError after logging a verified call whose parity breached its threshold or whose shadow could not run (for CI); incomparable and skipped calls are only logged",
            scope="tinyfused-metal and tinyfused-cuda routed drop-ins and the moonshine hook",
        ),
        "TINYFUSED_STRICT_ERRORS": EnvVar(
            type="0 or 1",
            default="0",
            read_time="By @tinyfused/transformers at each accelerated call",
            precedence="An explicit per-call { tinyfused: { strictErrors } } (true or false) wins over the environment",
            description="In JavaScript, raise TinyfusedError when an accelerated call fails instead of replaying it on transformers.js; Python drop-ins always raise TinyfusedError once native execution has started",
            scope="@tinyfused/transformers",
        ),
        "TINYFUSED_QUANT": EnvVar(
            type="auto, fp16, q8, bf12 or q4 (case-insensitive)",
            default="auto",
            read_time="By parse_quant(); tinyfused.doctor() reports it and an invalid value as an error entry",
            precedence="auto and fp16 keep lossless weights; q8, bf12 and q4 are opt-in precision-changing modes",
            description="Select the weight quantization mode of the native engines",
            scope="tinyfused-metal and tinyfused-cuda",
        ),
        "TINYFUSED_CACHE_DIR": EnvVar(
            type="Directory path",
            default="$XDG_CACHE_HOME/tinyfused/tfw, else ~/.cache/tinyfused/tfw",
            read_time="Each time tfw.default_cache_dir() resolves a cache directory",
            precedence="Overrides the default cache root",
            description="Root of the .tfw weight caches placed by tfw.default_cache_dir()",
            scope="tinyfused-metal and tinyfused-cuda",
        ),
        "TINYFUSED_METAL_LIB_DIR": EnvVar(
            type="Directory path",
            default="unset",
            read_time="At the first load of each engine library",
            precedence="Searched before the package's bundled _libs directory",
            description="Directory of prebuilt bare-Metal engine .dylib files",
            scope="tinyfused-metal",
        ),
        "TINYFUSED_CUDA_LIB_DIR": EnvVar(
            type="Directory path",
            default="unset",
            read_time="At the first load of each engine library",
            precedence="Searched before the package's bundled _libs directory",
            description="Directory of prebuilt Bare-CUDA engine .so files",
            scope="tinyfused-cuda",
        ),
        "TINYFUSED_NO_GRAPHS": EnvVar(
            type="Exact string 1 disables graphs; all other values are ignored",
            default="unset",
            read_time="At native LoudKit CUDA engine creation",
            precedence="Overrides the engine's graph enablement",
            description="Disable CUDA graph capture and replay in LoudKit",
            scope="LoudKit CUDA engine",
        ),
        "TINYFUSED_NATIVE_DIR": EnvVar(
            type="Directory path",
            default="unset",
            read_time="At wheel or sdist build time only",
            precedence="Searched before the checkout's and the sdist's native/ tree",
            description="native/ source tree to build the suite libraries from",
            scope="tinyfused-metal and tinyfused-cuda builds",
        ),
        "TINYFUSED_METAL_SKIP_BUILD": EnvVar(
            type="1 or unset",
            default="unset",
            read_time="At wheel build time only",
            precedence="Ignored unless every prebuilt library is newer than its sources",
            description="Reuse fresh prebuilt .dylib files instead of compiling",
            scope="tinyfused-metal builds",
        ),
        "TINYFUSED_CUDA_SKIP_BUILD": EnvVar(
            type="1 or unset",
            default="unset",
            read_time="At wheel build time only",
            precedence="Ignored unless every prebuilt library is newer than its sources",
            description="Reuse fresh prebuilt .so files instead of compiling",
            scope="tinyfused-cuda builds",
        ),
        "TINYFUSED_METAL_WITHOUT": EnvVar(
            type="macos26 or unset",
            default="unset",
            read_time="At library build time only",
            precedence="No effect with a macOS 26 SDK; another name stops the build",
            description="Accept an older SDK and leave the macOS 26 interface out",
            scope="tinyfused-metal builds",
        ),
        "TINYFUSED_CUDA_WITHOUT": EnvVar(
            type="cudnn or unset",
            default="unset",
            read_time="At library build time only",
            precedence="An unknown feature name stops the build",
            description="Leave cuDNN and with it Kokoro's KModel out of the libraries",
            scope="tinyfused-cuda builds",
        ),
    }
)
"""Supported environment variables with their types, defaults, and read rules."""

_BLOCK_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_GLOBAL_DISABLE_VALUES = frozenset({"1", "true", "yes", "on", "all", "*"})
_GLOBAL_ENABLE_VALUES = frozenset({"0", "false", "no", "off"})
_NATIVE_DISABLE_IDS = frozenset(
    engine for category in CATEGORIES.values() for engine in category
)


class Config(_Record):
    """Inspect the configuration from one read of the environment variables.

    Parameters
    ----------
    disable_all : bool
        Whether acceleration is disabled for every block.
    disabled_blocks : frozenset[str]
        Canonical IDs of the blocks with acceleration disabled.
    quiet : bool
        Whether fallback warnings are suppressed.

    Examples
    --------
    >>> config = parse_env({'TINYFUSED_QUIET': '1'})
    >>> config.quiet
    True
    """

    __slots__ = _fields = ("disable_all", "disabled_blocks", "quiet")
    __match_args__ = _fields
    disable_all: bool
    disabled_blocks: frozenset[str]
    quiet: bool

    def __init__(
        self, disable_all: bool, disabled_blocks: frozenset[str], quiet: bool
    ) -> None:
        object.__setattr__(self, "disable_all", disable_all)
        object.__setattr__(self, "disabled_blocks", disabled_blocks)
        object.__setattr__(self, "quiet", quiet)

    def disabled(self, block: str) -> bool:
        """Check whether you disabled acceleration for a block.

        Parameters
        ----------
        block : str
            Canonical block ID.

        Returns
        -------
        bool
            Whether the configuration forces the block to use the original.

        Examples
        --------
        >>> config = parse_env({'TINYFUSED_DISABLE': 'pdfminer-six'})
        >>> config.disabled('pdfminer-six'), config.disabled('example')
        (True, False)
        """
        return self.disable_all or block in self.disabled_blocks


_ENV_CACHE: tuple[object, object, int, Config] | None = None
_ENV_PID = os.getpid()
_ENV_PREFIX_BYTES = b"TINYFUSED_"


def _unknown_env_names(environ: Mapping[str, str]) -> list[str]:
    raw = getattr(environ, "_data", None)
    if type(raw) is dict:
        found: list[str] = []
        for key in raw:
            if type(key) is bytes:
                if key.startswith(_ENV_PREFIX_BYTES):
                    name = os.fsdecode(key)
                    if name not in ENV_VARS:
                        found.append(name)
            elif isinstance(key, str) and key.startswith("TINYFUSED_") and key not in ENV_VARS:
                found.append(key)
        return sorted(found)
    return sorted(
        name
        for name in environ
        if name.startswith("TINYFUSED_") and name not in ENV_VARS
    )


def _cached_process_env() -> Config | None:
    if os.getpid() != _ENV_PID:
        return None
    cached = _ENV_CACHE
    if cached is None:
        return None
    env_obj, raw_obj, saved_gen, cfg = cached
    if os.environ is not env_obj or getattr(env_obj, "_data", None) is not raw_obj:
        return None
    from ._model_watch import pywatch_handle

    pw = pywatch_handle()
    if pw is not None and pw.gen() == saved_gen:
        return cfg
    return None


def _store_process_env(env_obj: object, cfg: Config) -> None:
    global _ENV_CACHE, _ENV_PID
    raw = getattr(env_obj, "_data", None)
    if type(raw) is not dict:
        return
    from ._model_watch import pywatch_handle

    pw = pywatch_handle()
    if pw is not None and pw.watch_dict(raw) == 1:
        _ENV_PID = os.getpid()
        _ENV_CACHE = (env_obj, raw, pw.gen(), cfg)


def parse_env(environ: Mapping[str, str] | None = None) -> Config:
    """Read and validate the supported tinyfused environment variables.

    Parameters
    ----------
    environ : Mapping[str, str] or None, optional
        Mapping to read. Pass None to read the current process environment.

    Returns
    -------
    Config
        Configuration snapshot for the given environment.

    Raises
    ------
    ValueError
        If a supported variable has an invalid value. Use lowercase letters,
        digits and single hyphens in block IDs. Separate multiple IDs with
        commas. An empty value counts as unset.

    Warns
    -----
    UserWarning
        Once per process for each unknown variable starting with
        ``TINYFUSED_``. The variable is ignored, so a typo cannot stop your
        application. A filter that turns the warning into an error is ignored
        for this advisory too.

    Examples
    --------
    >>> config = parse_env({'TINYFUSED_DISABLE': 'langdetect,pdfminer-six'})
    >>> config.disabled('langdetect')
    True
    """
    is_default = environ is None
    if is_default:
        hit = _cached_process_env()
        if hit is not None:
            return hit
        environ = os.environ

    if environ is None:
        raise RuntimeError("environment mapping missing")
    unknown = _unknown_env_names(environ)
    if unknown:
        _warn_unknown(unknown)

    cfg = _known_values(environ)
    if is_default:
        _store_process_env(environ, cfg)
    return cfg


QUANT_MODES = ("auto", "fp16", "q8", "bf12", "q4")
"""Accepted ``TINYFUSED_QUANT`` values; ``auto`` is the default."""

LOSSLESS_QUANT = frozenset({"auto", "fp16"})
"""Quant modes that keep the original weights' values."""


def parse_quant(value: str | None) -> str:
    """Validate a ``TINYFUSED_QUANT`` value.

    Parameters
    ----------
    value : str or None
        Raw setting; None or an empty string selects the default.

    Returns
    -------
    str
        One of ``auto``, ``fp16``, ``q8``, ``bf12`` or ``q4``. Only ``auto``
        and ``fp16`` are lossless (see ``LOSSLESS_QUANT``).

    Raises
    ------
    ValueError
        If the value names no quant mode.

    Examples
    --------
    >>> parse_quant(None), parse_quant(" BF12 ")
    ('auto', 'bf12')
    """
    mode = (value or "").strip().lower() or "auto"
    if mode not in QUANT_MODES:
        raise ValueError(
            f"Invalid TINYFUSED_QUANT value <redacted>. Set it to one of {', '.join(QUANT_MODES)}."
        )
    return mode


def resolve_weight_quant(
    engine: str, requested: str | None, table: Mapping[str, str]
) -> str:
    """Pick an engine's weight format from ``quant=`` and ``TINYFUSED_QUANT``.

    The caller's argument wins; ``None`` or ``"auto"`` defers to ``TINYFUSED_QUANT``; with neither set the
    mode is ``auto``, which every engine table maps to its lossless format. A mode the engine has no weights
    for raises when passed explicitly, so an explicit opt-in is never silently replaced; when it comes from
    ``TINYFUSED_QUANT`` the engine warns and keeps its lossless weights.

    Parameters
    ----------
    engine : str
        Engine name, used in the error message.
    requested : str or None
        The engine's ``quant`` / ``dec_quant`` argument.
    table : Mapping[str, str]
        The engine's modes (``auto`` plus any of ``fp16``, ``q8``, ``bf12``, ``q4`` and engine aliases)
        mapped to its weight format names.

    Returns
    -------
    str
        ``table[mode]``.

    Raises
    ------
    ValueError
        If the mode is unknown or the engine has no weights for it.

    Examples
    --------
    >>> resolve_weight_quant("florence2", None, {"auto": "fp16", "fp16": "fp16", "q8": "q8"})
    'fp16'
    """
    mode = (requested or "").strip().lower()
    from_env = mode in ("", "auto")
    if from_env:
        try:
            mode = parse_quant(os.environ.get("TINYFUSED_QUANT"))
        except ValueError:
            try:
                warnings.warn(
                    f"{engine}: invalid TINYFUSED_QUANT value <redacted> ignored, using lossless weights",
                    UserWarning,
                    stacklevel=2,
                )
            except UserWarning:
                pass
            return table["auto"]
    elif mode not in table:
        mode = parse_quant(mode)
    if mode not in table and from_env:
        # A process-wide opt-in must not break engines without that format: they stay lossless.
        try:
            warnings.warn(
                f"{engine} has no {mode} weights; TINYFUSED_QUANT={mode} ignored, using lossless weights",
                UserWarning,
                stacklevel=2,
            )
        except UserWarning:
            pass
        return table["auto"]
    if mode not in table:
        supported = ", ".join(sorted(table))
        raise ValueError(
            f"{engine} has no {mode} weights; quant must be one of {supported}"
        )
    return table[mode]


_warned_unknown: set[str] = set()
_warned_unknown_lock = RLock()


def _before_fork() -> None:
    _warned_unknown_lock.acquire()


def _after_fork_parent() -> None:
    _warned_unknown_lock.release()


def _after_fork_child() -> None:
    global _warned_unknown_lock, _ENV_CACHE, _ENV_PID
    _warned_unknown_lock = RLock()
    _ENV_CACHE = None
    _ENV_PID = os.getpid()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


def _warn_unknown(names: list[str]) -> None:
    with _warned_unknown_lock:
        new = [name for name in names if name not in _warned_unknown]
        _warned_unknown.update(new)
    if not new:
        return
    try:
        warnings.warn(
            f"Ignoring unknown tinyfused environment variables {', '.join(new)}. "
            f"Supported variables are {', '.join(ENV_VARS)}.",
            UserWarning,
            stacklevel=3,
        )
    except UserWarning:
        # A filter such as -W error must not turn a typo into a crash.
        pass


_DEFAULT_CONFIG = Config(disable_all=False, disabled_blocks=frozenset(), quiet=False)
_B_AUTO = b"TINYFUSED_AUTO"
_B_DISABLE = b"TINYFUSED_DISABLE"
_B_QUIET = b"TINYFUSED_QUIET"
_B_VERIFY = b"TINYFUSED_VERIFY"
_B_VERIFY_CALLS = b"TINYFUSED_VERIFY_CALLS"
_B_VERIFY_STRICT = b"TINYFUSED_VERIFY_STRICT"
_B_SIZE_LIMITS = b"TINYFUSED_SIZE_LIMITS"
_ROUTED_NAMES = (
    "TINYFUSED_AUTO",
    "TINYFUSED_DISABLE",
    "TINYFUSED_QUIET",
    "TINYFUSED_VERIFY",
    "TINYFUSED_VERIFY_CALLS",
    "TINYFUSED_VERIFY_STRICT",
    "TINYFUSED_SIZE_LIMITS",
)
_ALL_NONE_ROUTED = (None, None, None, None, None, None, None)
_BOOL_FLAG_BYTES = {
    "TINYFUSED_SIZE_LIMITS": _B_SIZE_LIMITS,
    "TINYFUSED_VERIFY_STRICT": _B_VERIFY_STRICT,
}


def _raw_disable_env() -> str | None:
    """Return the raw ``TINYFUSED_DISABLE`` value using the POSIX bytes fast path."""
    raw = getattr(os.environ, "_data", None)
    if type(raw) is dict and os.name == "posix":
        value = raw.get(_B_DISABLE)
        if value is None:
            return None
        if value == b"0":
            return "0"
        if value == b"1":
            return "1"
        return os.fsdecode(value)
    return os.environ.get("TINYFUSED_DISABLE")


def _known_values(environ: Mapping[str, str]) -> Config:
    # Empty means unset, matching the tinyfused-auto.pth hook that only acts on "1".
    auto = environ.get("TINYFUSED_AUTO") or ENV_VARS["TINYFUSED_AUTO"].default
    if auto not in ("0", "1"):
        raise ValueError("Invalid TINYFUSED_AUTO value <redacted>. Set it to 0 or 1.")
    verify_budget(environ)
    verify_strict(environ)
    size_limits(environ)
    return _config(
        environ.get("TINYFUSED_DISABLE", ENV_VARS["TINYFUSED_DISABLE"].default),
        environ.get("TINYFUSED_QUIET") or ENV_VARS["TINYFUSED_QUIET"].default,
    )


@lru_cache(maxsize=64)
def _config_from_raw_bytes(values: tuple[bytes | None, ...]) -> Config:
    decoded = {
        name: os.fsdecode(raw)
        for name, raw in zip(_ROUTED_NAMES, values)
        if raw is not None
    }
    return _known_values(decoded)


def _routed_config() -> Config:
    # A routed call reads the registered values only; patch and status also report unknown names.
    raw = getattr(os.environ, "_data", None)
    if type(raw) is dict and os.name == "posix":
        get = raw.get
        key = (
            get(_B_AUTO),
            get(_B_DISABLE),
            get(_B_QUIET),
            get(_B_VERIFY),
            get(_B_VERIFY_CALLS),
            get(_B_VERIFY_STRICT),
            get(_B_SIZE_LIMITS),
        )
        if key == _ALL_NONE_ROUTED:
            return _DEFAULT_CONFIG
        return _config_from_raw_bytes(key)
    return _known_values(os.environ)


def _valid_disable_target(block: str) -> bool:
    return block in _NATIVE_DISABLE_IDS or (
        bool(_BLOCK_ID.fullmatch(block)) and not block.isdigit()
    )


@lru_cache(maxsize=32)
def _config(disable: str, quiet: str) -> Config:
    if quiet not in ("0", "1"):
        raise ValueError("Invalid TINYFUSED_QUIET value <redacted>. Set it to 0 or 1.")

    disable = disable.strip() or ENV_VARS["TINYFUSED_DISABLE"].default
    lower = disable.lower()
    if lower in _GLOBAL_DISABLE_VALUES:
        return Config(disable_all=True, disabled_blocks=frozenset(), quiet=quiet == "1")
    if lower in _GLOBAL_ENABLE_VALUES:
        return Config(disable_all=False, disabled_blocks=frozenset(), quiet=quiet == "1")

    blocks = tuple(block.strip() for block in disable.split(","))
    if any(not _valid_disable_target(block) for block in blocks):
        raise ValueError(
            "Invalid TINYFUSED_DISABLE value <redacted>. Set it to 0, 1, true, yes, on, all, *, "
            "or a comma-separated list of canonical block IDs or native engine IDs such as langdetect,text_enc."
        )

    return Config(
        disable_all=False,
        disabled_blocks=frozenset(blocks),
        quiet=quiet == "1",
    )


def _bool_flag(name: str, environ: Mapping[str, str] | None) -> bool:
    live = environ is None
    if environ is None:
        raw = getattr(os.environ, "_data", None)
        bname = _BOOL_FLAG_BYTES.get(name)
        if bname is not None and type(raw) is dict and os.name == "posix":
            raw_val = raw.get(bname)
            if not raw_val:
                return ENV_VARS[name].default == "1"
            if raw_val == b"0":
                return False
            if raw_val == b"1":
                return True
        environ = os.environ
    value = environ.get(name) or ENV_VARS[name].default
    if value not in ("0", "1"):
        if live:  # in the middle of a call, where the default is better than an error
            return ENV_VARS[name].default == "1"
        raise ValueError(f"Invalid {name} value <redacted>. Set it to 0 or 1.")
    return value == "1"


def size_limits(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether the size limits of the blocks apply.

    Parameters
    ----------
    environ : Mapping[str, str] or None, optional
        Mapping to read. Pass None to read the current process environment.

    Returns
    -------
    bool
        False when ``TINYFUSED_SIZE_LIMITS=0``.

    Raises
    ------
    ValueError
        If the value is not 0 or 1.

    Examples
    --------
    >>> size_limits({}), size_limits({"TINYFUSED_SIZE_LIMITS": "0"})
    (True, False)
    """
    return _bool_flag("TINYFUSED_SIZE_LIMITS", environ)


def verify_budget(environ: Mapping[str, str] | None = None) -> int:
    """Return how many accelerated calls per engine ``TINYFUSED_VERIFY`` checks.

    Parameters
    ----------
    environ : Mapping[str, str] or None, optional
        Mapping to read. Pass None to read the current process environment.

    Returns
    -------
    int
        0 when verification is off, else ``TINYFUSED_VERIFY_CALLS``.

    Raises
    ------
    ValueError
        If ``TINYFUSED_VERIFY`` is not 0 or 1, or ``TINYFUSED_VERIFY_CALLS`` is
        not a positive integer while verification is on.

    Examples
    --------
    >>> verify_budget({}), verify_budget({"TINYFUSED_VERIFY": "1"})
    (0, 3)
    """
    if environ is None:
        raw = getattr(os.environ, "_data", None)
        if type(raw) is dict and os.name == "posix":
            enabled_b = raw.get(_B_VERIFY)
            if not enabled_b or enabled_b == b"0":
                return 0
        environ = os.environ
    enabled = environ.get("TINYFUSED_VERIFY") or ENV_VARS["TINYFUSED_VERIFY"].default
    if enabled == "0":
        return 0
    if enabled != "1":
        raise ValueError(
            "Invalid TINYFUSED_VERIFY value <redacted>. Set it to 0 or 1."
        )
    calls = (
        environ.get("TINYFUSED_VERIFY_CALLS")
        or ENV_VARS["TINYFUSED_VERIFY_CALLS"].default
    )
    if not calls.isdigit() or int(calls) < 1:
        raise ValueError(
            "Invalid TINYFUSED_VERIFY_CALLS value <redacted>. Set it to a positive integer."
        )
    return int(calls)


def verify_strict(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether ``TINYFUSED_VERIFY_STRICT`` turns verification failures into errors.

    Parameters
    ----------
    environ : Mapping[str, str] or None, optional
        Mapping to read. Pass None to read the current process environment.

    Returns
    -------
    bool
        True when ``TINYFUSED_VERIFY_STRICT=1``. It only matters while
        ``TINYFUSED_VERIFY=1``.

    Raises
    ------
    ValueError
        If the value is not 0 or 1.

    Examples
    --------
    >>> verify_strict({}), verify_strict({"TINYFUSED_VERIFY_STRICT": "1"})
    (False, True)
    """
    return _bool_flag("TINYFUSED_VERIFY_STRICT", environ)
