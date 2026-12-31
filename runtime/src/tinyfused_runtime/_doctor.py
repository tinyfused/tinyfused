# SPDX-License-Identifier: MIT
"""Diagnostics behind ``tinyfused.doctor()``: passive collectors and a pure report builder.

The collectors read installed metadata, probe the host suite's device and run
``nvidia-smi``; they never import an original library and never patch. The
builder turns those facts into a JSON-ready report, so it is tested with fake
facts for every host shape.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import re
import subprocess
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib import metadata
from typing import Any, NamedTuple

from . import _precision
from ._apple_chip import is_capable
from ._categories import CATEGORIES
from ._compat import compatibility
from ._env import ENV_VARS, LOSSLESS_QUANT, QUANT_MODES, Config, parse_env, parse_quant
from ._native_hooks import (
    DEFAULT,
    EXPERIMENTAL,
    FRAMEWORK_PINS,
    STANDALONE,
    TESTED,
    UPSTREAM_LIMITS,
    UPSTREAMS,
    activation,
    explicit_only,
    explicit_reason,
    tested_releases,
)
from ._release_trial import newer

SCHEMA = 1
REQUIRED_KEYS = (
    "schema",
    "platform",
    "backend",
    "upstream",
    "packages",
    "quant",
    "activation",
    "targets",
    "errors",
    "compatibility",
)
# Frameworks the originals run on, then every distribution a native hook is tested against.
UPSTREAM_DISTRIBUTIONS = tuple(
    dict.fromkeys(
        (
            "torch",
            "numpy",
            "onnxruntime",
            "onnxruntime-gpu",
            "mlx",
            *sorted(distribution for distribution, _ in TESTED.values()),
        )
    )
)
_DEVICE_NAMES = {"metal": "Metal", "cuda": "CUDA"}
_SMI = (
    "nvidia-smi",
    "--query-gpu=name,compute_cap,driver_version",
    "--format=csv,noheader",
)

Facts = Mapping[str, Any]
Report = dict[str, Any]
Runner = Callable[..., "subprocess.CompletedProcess[str]"]
Finder = Callable[[str], object]


def known_engines() -> tuple[str, ...]:
    """Return every native engine name the runtime knows without a suite installed.

    Returns
    -------
    tuple[str, ...]
        Hooked engines first, then the other category members, without repeats.

    Examples
    --------
    >>> "text_enc" in known_engines() and "insightface" in known_engines()
    True
    """
    members = (name for names in CATEGORIES.values() for name in names)
    return tuple(dict.fromkeys((*UPSTREAMS, *members)))


# ---------------------------------------------------------------- pure builder


class _Context(NamedTuple):
    facts: Facts
    backend: str | None
    config: Config | None
    quant: str


_URI_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>|]+")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"<>|:,;()\[\]{}]+")
_POSIX_PATH_RE = re.compile(r"(?:(?<=^)|(?<=[\s'\"(=:]))(?:~|\.{1,2})?(?:/[^\s'\"<>|:,;()\[\]{}]+)+")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(secret|token|password|api[_-]?key|bearer)\s*([:=])\s*\S+"
)


def _redact_message(text: str) -> str:
    """Strip file paths, URIs, and obvious secret assignments from diagnostics."""
    cleaned = _URI_RE.sub("<redacted-uri>", text)
    cleaned = _WIN_PATH_RE.sub("<redacted-path>", cleaned)
    cleaned = _POSIX_PATH_RE.sub("<redacted-path>", cleaned)
    return _SECRET_KV_RE.sub(r"\1\2<redacted>", cleaned)


def _config(environ: Mapping[str, str], errors: list[dict[str, str]]) -> Config | None:
    unknown = sorted(
        name
        for name in environ
        if name.startswith("TINYFUSED_") and name not in ENV_VARS
    )
    for _ in unknown:
        errors.append(
            {
                "source": "environment",
                "message": "unknown TINYFUSED_* variable <redacted> is ignored",
            }
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return parse_env(environ)
    except ValueError as error:
        errors.append(
            {"source": "environment", "message": _redact_message(str(error))}
        )
        return None


def _quant(environ: Mapping[str, str], errors: list[dict[str, str]]) -> dict[str, Any]:
    raw = environ.get("TINYFUSED_QUANT")
    setting = raw
    try:
        mode = parse_quant(raw)
    except ValueError as error:
        errors.append(
            {"source": "TINYFUSED_QUANT", "message": _redact_message(str(error))}
        )
        mode = "auto"
        setting = "<redacted>"
    lossless = mode in LOSSLESS_QUANT
    return {
        "mode": mode,
        "setting": setting,
        "source": "default" if raw is None else "TINYFUSED_QUANT",
        "lossless": lossless,
        "precision_changing": not lossless,
        "modes": list(QUANT_MODES),
        # Engines that read the setting; every other engine keeps its own default.
        "honored_by": [],
    }


def _suite_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    host_reason = ctx.facts.get("host_reason")
    if host_reason:
        return "unsupported", str(host_reason)
    suite = ctx.facts["suite"]
    if not suite["installed"]:
        return "skipped", f"native suite not installed: {suite['name']}"
    if suite.get("error"):
        return "skipped", f"native suite failed to load: {_redact_message(str(suite['error']))}"
    return None


def _device_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    device = ctx.facts["device"]
    if device.get("available"):
        return None
    label = _DEVICE_NAMES.get(str(ctx.backend), "GPU")
    reason = device.get("reason")
    return "skipped", _redact_message(str(reason)) if reason else f"no {label} device"


def _disabled_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    engine = ctx.facts["suite"]["engines"].get(name, {})
    ids = (name, *engine.get("block_ids", ()))
    if ctx.config is not None and any(ctx.config.disabled(block) for block in ids):
        return "skipped", "disabled: TINYFUSED_DISABLE"
    return None


def _policy_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    # An older suite can decline a hook enabled by the current runtime.
    engine = ctx.facts["suite"]["engines"].get(name, {})
    if reason := engine.get("unsupported"):
        return STANDALONE, reason
    policy, why = activation(name, str(ctx.backend))
    if policy != DEFAULT:
        return policy, why
    hooked = [(name, upstream) for upstream in engine.get("upstreams", ())]
    if any(
        explicit_only(distribution, version, hooked)
        for distribution, version in ctx.facts["distributions"].items()
    ):
        return EXPERIMENTAL, explicit_reason(name)
    return None


def _library_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    engine = ctx.facts["suite"]["engines"].get(name)
    if engine is None:
        return "skipped", f"{ctx.facts['suite']['name']} has no engine {name}"
    if not engine.get("library_present"):
        return "skipped", f"native library missing: {engine.get('library')}"
    return None


def _upstream_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    engine = ctx.facts["suite"]["engines"][name]
    pins = tested_releases(engine.get("upstreams", ()))
    if not pins:
        return "unsupported", "no tested upstream version is recorded"
    status = _check_versions(ctx.facts["distributions"], pins)
    if status is not None or name not in FRAMEWORK_PINS:
        return status
    distribution, tested = FRAMEWORK_PINS[name]
    return _check_versions(ctx.facts["distributions"], {distribution: tested})


def _limits_check(ctx: _Context, name: str) -> tuple[str, str] | None:
    """Refuse an engine if every hook for the installed release has an unmet limit."""
    versions = ctx.facts["distributions"]
    refusals = [
        _unmet_limit(ctx, upstream)
        for upstream in ctx.facts["suite"]["engines"][name].get("upstreams", ())
        if upstream in TESTED
        and versions.get(TESTED[upstream][0]) in TESTED[upstream][1]
    ]
    return refusals[0] if refusals and all(refusals) else None


def _unmet_limit(ctx: _Context, upstream: str) -> tuple[str, str] | None:
    pins = UPSTREAM_LIMITS.get(upstream)
    if pins is None:
        return None
    found = ctx.facts["device"].get("name")
    if not is_capable(found or ""):
        distribution, versions = TESTED[upstream]
        return "unsupported", (
            f"{distribution} {', '.join(versions)} needs the GPU of an Apple M1 or "
            f"later, this is {found or 'an unknown chip'}"
        )
    checks = (
        _check_versions(ctx.facts["distributions"], {distribution: tested}, exact=True)
        for distribution, tested in pins.items()
    )
    return next((check for check in checks if check), None)


def _check_versions(
    versions: Mapping[str, str | None], pins: Mapping[str, tuple[str, ...]], *, exact: bool = False
) -> tuple[str, str] | None:
    present = [(dist, versions.get(dist)) for dist in pins if versions.get(dist)]
    if not present:
        return "skipped", f"upstream library not installed: {' or '.join(pins)}"
    if any(version in pins[dist] or (not exact and newer(dist, version, pins[dist])) for dist, version in present):
        return None
    dist, version = present[0]
    return "unsupported", (
        f"untested upstream version: {dist} {version} (tested: {', '.join(pins[dist])})"
    )


_ENGINE_CHECKS = (
    _suite_check,
    _device_check,
    _disabled_check,
    _library_check,
    _policy_check,
    _upstream_check,
    _limits_check,
)


def _engine_target(ctx: _Context, name: str) -> dict[str, Any]:
    status, reason = "active", ""
    for check in _ENGINE_CHECKS:
        result = check(ctx, name)
        if result is not None:
            status, reason = result
            break
    default = ctx.backend is not None and _policy_check(ctx, name) is None
    precision, changing = (
        (None, False)
        if ctx.backend is None
        else _precision.effective_precision(name, ctx.backend, ctx.quant)
    )
    return {
        "id": name,
        "kind": "engine",
        "status": status,
        "reason": reason,
        "activation": "default" if default else "opt_in",
        "default_active": default,
        "categories": sorted(
            alias for alias, names in CATEGORIES.items() if name in names
        ),
        "precision": precision,
        "precision_changing": changing,
    }


def _block_status(snapshot: Mapping[str, Any]) -> tuple[str, str]:
    reason = str(snapshot.get("reason"))
    if reason == "disabled":
        return "skipped", "disabled: TINYFUSED_DISABLE"
    if snapshot.get("original_version") is None:
        return "skipped", "upstream library not installed"
    if reason == "untested-version" or not snapshot.get("tested"):
        return (
            "unsupported",
            f"untested upstream version: {snapshot['original_version']}",
        )
    if reason in ("ok", "not-patched"):
        return "active", ""
    return "unsupported", reason


def _block_target(block: Mapping[str, Any]) -> dict[str, Any]:
    snapshot = block.get("snapshot")
    if snapshot is None:
        err = _redact_message(str(block.get("error")))
        status, reason = "skipped", f"block failed to load: {err}"
    else:
        status, reason = _block_status(snapshot)
    return {
        "id": block["id"],
        "kind": "block",
        "status": status,
        "reason": reason,
        "activation": "default",
        "default_active": True,
        "precision": None,
        "precision_changing": False,
        "version": (snapshot or {}).get("version"),
        "original_version": (snapshot or {}).get("original_version"),
    }


def _redacted_device(device: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = dict(device)
    if isinstance(cleaned.get("reason"), str):
        cleaned["reason"] = _redact_message(cleaned["reason"])
    if isinstance(cleaned.get("notes"), list):
        cleaned["notes"] = [_redact_message(str(note)) for note in cleaned["notes"]]
    return cleaned


def _backend(facts: Facts) -> dict[str, Any]:
    suite = facts.get("suite")
    if suite is None:
        status = f"unsupported: {facts.get('host_reason')}"
    elif not suite["installed"]:
        status = f"skipped: {suite['name']} not installed"
    elif suite.get("error"):
        status = f"failed: {_redact_message(str(suite['error']))}"
    else:
        status = "ok"
    return {
        "suite": None if suite is None else suite["name"],
        "installed": bool(suite and suite["installed"]),
        "version": None if suite is None else suite.get("version"),
        "status": status,
        "device": _redacted_device(facts["device"]),
    }


def build_report(facts: Facts) -> Report:
    """Build the doctor report from collected facts; never raises for bad settings.

    Parameters
    ----------
    facts : Mapping[str, Any]
        Output of :func:`collect`, or an equivalent fake: ``platform``,
        ``host_reason``, ``suite``, ``device``, ``distributions``,
        ``packages``, ``environ`` and ``blocks``.

    Returns
    -------
    dict[str, Any]
        JSON-ready report with the keys in ``REQUIRED_KEYS``. Each target has
        a ``status`` (``active``, ``standalone``, ``experimental``,
        ``unsupported`` or ``skipped``) and an exact ``reason``.
    """
    errors: list[dict[str, str]] = []
    environ = facts.get("environ", {})
    config = _config(environ, errors)
    quant = _quant(environ, errors)
    suite = facts.get("suite")
    backend = None if suite is None else str(suite["backend"])
    ctx = _Context(facts, backend, config, quant["mode"])
    names = tuple(suite["engines"]) if suite and suite["engines"] else known_engines()
    targets = [_engine_target(ctx, name) for name in names]
    targets += [_block_target(block) for block in facts.get("blocks", ())]
    quant["honored_by"] = [] if backend is None else _precision.honors_quant(backend)
    quant["precision_changing_targets"] = [
        t["id"] for t in targets if t["precision_changing"]
    ]
    return {
        "schema": SCHEMA,
        "platform": dict(facts["platform"]),
        "backend": _backend(facts),
        "upstream": dict(facts["distributions"]),
        "packages": dict(facts["packages"]),
        "quant": quant,
        "activation": {
            "default_active": sorted(t["id"] for t in targets if t["default_active"]),
            "opt_in": sorted(t["id"] for t in targets if not t["default_active"]),
        },
        "targets": targets,
        "errors": errors,
        "compatibility": compatibility(facts["distributions"], backend),
    }


def _device_line(device: Mapping[str, Any]) -> str:
    if not device.get("available"):
        return f"unavailable ({device.get('reason')})"
    if device.get("kind") == "metal":
        flags = ", ".join(
            f"{label}: {'yes' if device.get(key) else 'no'}"
            for label, key in (("Metal 4", "metal4"), ("bf16", "bf16"))
        )
        return f"{device.get('name')} ({flags})"
    return (
        f"{device.get('name')} ({device.get('compute_capability')}, "
        f"driver {device.get('driver_version')}, via {device.get('source')})"
    )


def _quant_line(quant: Mapping[str, Any]) -> str:
    kind = "lossless" if quant["lossless"] else "precision-changing, opt-in"
    honored = ", ".join(quant.get("honored_by", ())) or "no engine"
    changing = quant.get("precision_changing_targets", ())
    return (
        f"setting {quant['mode']} ({kind}) from {quant['source']}; read by {honored}; "
        f"{len(changing)} target(s) run precision-changing weights (see Targets)"
    )


def _versions(versions: Mapping[str, str | None]) -> str:
    found = [f"{name} {version}" for name, version in versions.items() if version]
    return ", ".join(found) or "none"


def _compat_line(rows: Sequence[Mapping[str, Any]]) -> str:
    off = [
        f"{row['distribution']} {row['installed']} {row['status']} "
        f"(tested {row['oldest']}..{row['latest']})"
        for row in rows
        if row["status"] not in ("tested", "not-installed")
    ]
    return "; ".join(off) if off else "all installed versions tested"


def render_text(report: Report) -> str:
    """Render a doctor report as plain text for a terminal.

    Parameters
    ----------
    report : dict[str, Any]
        Output of :func:`build_report`.

    Returns
    -------
    str
        Human-readable lines ending in a newline.
    """
    host = report["platform"]
    backend = report["backend"]
    suite = backend["suite"] or "none"
    lines = [
        "tinyfused doctor",
        f"Platform    {host.get('system')} {host.get('machine')}, "
        f"{host.get('implementation')} {host.get('python')}",
        f"Backend     {suite} {backend['version'] or ''}".rstrip()
        + f": {backend['status']}",
        f"Device      {_device_line(backend['device'])}",
        f"Quant       {_quant_line(report['quant'])}",
        f"Packages    {_versions(report['packages'])}",
        f"Upstream    {_versions(report['upstream'])}",
        f"Compat      {_compat_line(report.get('compatibility', []))}",
        f"Auto        {', '.join(report['activation']['default_active']) or 'nothing'}",
        "Targets",
    ]
    width = max((len(t["id"]) for t in report["targets"]), default=0)
    for target in report["targets"]:
        precision = target.get("precision") or "-"
        if target.get("precision_changing"):
            precision += " (precision-changing)"
        reason = f"  {target['reason']}" if target["reason"] else ""
        lines.append(
            f"  {target['id'].ljust(width)}  {target['status'].ljust(12)}"
            f"  {target['activation'].ljust(7)}  {precision}{reason}"
        )
    if report["errors"]:
        lines.append("Errors")
        lines += [f"  {e['source']}: {e['message']}" for e in report["errors"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- collectors


def parse_nvidia_smi(output: str) -> dict[str, str]:
    """Parse the first GPU of ``nvidia-smi --query-gpu=name,compute_cap,driver_version``.

    Parameters
    ----------
    output : str
        CSV output without a header, one line per GPU.

    Returns
    -------
    dict[str, str]
        ``name``, ``compute_capability`` (``sm_XX``) and ``driver_version``.

    Raises
    ------
    ValueError
        If the output has no complete GPU line.

    Examples
    --------
    >>> parse_nvidia_smi("NVIDIA L4, 8.9, 550.90.07")["compute_capability"]
    'sm_89'
    """
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and all(fields):
            name, capability, driver = fields
            major, _, minor = capability.partition(".")
            return {
                "name": name,
                "compute_capability": f"sm_{int(major)}{int(minor or 0)}",
                "driver_version": driver,
            }
    raise ValueError("Unrecognized nvidia-smi output")


def _nvidia_smi(run: Runner) -> dict[str, str] | str:
    try:
        result = run(list(_SMI), capture_output=True, text=True, timeout=15)
    except FileNotFoundError:
        return "nvidia-smi not found"
    except (OSError, subprocess.SubprocessError) as error:
        return f"nvidia-smi failed: {type(error).__name__}"
    if result.returncode != 0:
        return f"nvidia-smi exited {result.returncode}"
    try:
        return parse_nvidia_smi(result.stdout)
    except ValueError as error:
        return str(error)


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except Exception:  # a missing or broken distribution reads as not installed
        return None


def _engine_facts(spec: Any, library_path: Callable[[str], object]) -> dict[str, Any]:
    hook = spec.hook
    try:
        library_path(spec.name)
        present = True
    except (FileNotFoundError, OSError):
        present = False
    return {
        "hook": hook is not None,
        "unsupported": "" if hook is None else hook.unsupported,
        "block_ids": [] if hook is None else list(hook.block_ids),
        "upstreams": [] if hook is None else list(hook.upstreams),
        "library": getattr(spec, "dylib_name", None) or getattr(spec, "lib_name", None),
        "library_present": present,
    }


def _suite_facts(suite: str, find: Finder) -> tuple[dict[str, Any], Any]:
    module = suite.replace("-", "_")
    facts: dict[str, Any] = {
        "name": suite,
        "backend": suite.removeprefix("tinyfused-"),
        "installed": False,
        "version": None,
        "error": None,
        "engines": {},
    }
    try:
        if find(module) is None:
            return facts, None
        backend = importlib.import_module(f"{module}._suite")
        facts["installed"] = True
        facts["version"] = _version(suite) or getattr(backend, "__version__", None)
        facts["engines"] = {
            name: _engine_facts(spec, backend.library_path)
            for name, spec in backend.ENGINE_SPECS.items()
        }
    except Exception as error:
        facts["installed"] = True
        facts["error"] = type(error).__name__
        return facts, None
    return facts, backend


def _probe(backend: Any) -> tuple[dict[str, Any], list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info: dict[str, Any] = backend.device_info()
    return info, [str(w.message) for w in caught]


def _metal_device(suite: Mapping[str, Any], backend: Any) -> dict[str, Any]:
    device: dict[str, Any] = {"kind": "metal", "available": False}
    if backend is None:
        device["reason"] = suite.get("error") or f"{suite['name']} not installed"
        return device
    if not any(e["library_present"] for e in suite["engines"].values()):
        device["reason"] = "no native library to probe the Metal device"
        return device
    try:
        info, notes = _probe(backend)
    except Exception as error:
        device["reason"] = f"device probe failed: {type(error).__name__}"
        return device
    ok = bool(info.get("metal_ok") and info.get("device_name"))
    device.update(
        available=ok,
        name=info.get("device_name") or None,
        metal4=bool(info.get("has_metal4")),
        bf16=bool(info.get("has_bf16")),
        notes=notes,
    )
    if not ok:
        device["reason"] = "no Metal device"
    return device


def _cuda_from_suite(backend: Any) -> dict[str, Any] | None:
    if backend is None:
        return None
    try:
        info, notes = _probe(backend)
    except Exception:
        return None
    if not (info.get("cuda_ok") and info.get("device_name")):
        return None
    sm = int(info.get("sm_version") or 0)
    return {
        "name": info["device_name"],
        "compute_capability": f"sm_{sm}" if sm else None,
        "bf16": bool(info.get("has_bf16")),
        "notes": notes,
    }


def _cuda_device(suite: Mapping[str, Any], backend: Any, run: Runner) -> dict[str, Any]:
    device: dict[str, Any] = {"kind": "cuda", "available": False}
    native = _cuda_from_suite(backend)
    smi = _nvidia_smi(run)
    if native is not None:
        driver = smi.get("driver_version") if isinstance(smi, dict) else None
        device.update(
            native,
            available=True,
            driver_version=driver,
            source=suite["name"].replace("-", "_"),
        )
    elif isinstance(smi, dict):
        device.update(smi, available=True, source="nvidia-smi")
    elif backend is None:
        not_installed = suite.get("error") or f"{suite['name']} not installed"
        device["reason"] = f"unavailable: {not_installed} and {smi}"
    else:
        device["reason"] = f"no CUDA device ({smi})"
    return device


def _platform(host: Sequence[str]) -> dict[str, Any]:
    return {
        "system": host[0],
        "machine": host[1],
        "release": platform.release(),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
    }


def _packages() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name.startswith("tinyfused"):
            found.setdefault(
                name, dist.version
            )  # the first on sys.path is the one imported
    return dict(sorted(found.items()))


def collect(
    *,
    host: Sequence[str],
    suite: str | None,
    blocks: Iterable[Mapping[str, Any]],
    environ: Mapping[str, str] | None = None,
    run: Runner = subprocess.run,
    find: Finder = importlib.util.find_spec,
) -> dict[str, Any]:
    """Collect the facts :func:`build_report` needs, without patching anything.

    Parameters
    ----------
    host : Sequence[str]
        ``(sys.platform, machine)`` of this host.
    suite : str or None
        Native suite distribution serving this host, or None when none does.
    blocks : Iterable[Mapping[str, Any]]
        Installed entry-point blocks: ``id``, ``snapshot`` (status fields, or
        None) and ``error``.
    environ : Mapping[str, str] or None, optional
        Environment to read; None reads ``os.environ``.
    run : Callable, optional
        ``subprocess.run`` replacement used for ``nvidia-smi``.
    find : Callable, optional
        ``importlib.util.find_spec`` replacement used to detect the suite.

    Returns
    -------
    dict[str, Any]
        Facts for :func:`build_report`.
    """
    env = os.environ if environ is None else environ
    suite_facts: dict[str, Any] | None = None
    if suite is None:
        device: dict[str, Any] = {
            "kind": None,
            "available": False,
            "reason": "no GPU backend for this host",
        }
    else:
        suite_facts, backend = _suite_facts(suite, find)
        if suite_facts["backend"] == "cuda":
            device = _cuda_device(suite_facts, backend, run)
        else:
            device = _metal_device(suite_facts, backend)
    return {
        "platform": _platform(host),
        "host_reason": None
        if suite is not None
        else f"no native suite for {host[0]} {host[1]}",
        "suite": suite_facts,
        "device": device,
        "distributions": {name: _version(name) for name in UPSTREAM_DISTRIBUTIONS},
        "packages": _packages(),
        "environ": {k: v for k, v in env.items() if k.startswith("TINYFUSED_")},
        "blocks": [dict(block) for block in blocks],
    }
