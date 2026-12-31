# SPDX-License-Identifier: MIT
"""Shared Qwen3.5 hybrid OCR VLM engine logic (OvisOCR3, surya-ocr-2.5, MiniCPM-OCR-1.0)."""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, make_close, native_call

ENGINE = "qwen35_vlm"
WEIGHT_MODES: dict[str, int] = {"auto": 0, "fp16": 1, "bf12": 2, "q8": 3}
LOGITS_MODES: dict[str, int] = {"none": 0, "last": 1, "all": 2}
FMT_NAMES = ("fp16", "bf12", "q8")
MAX_EOS = 8

_I32P = ctypes.POINTER(ctypes.c_int32)
_F32P = ctypes.POINTER(ctypes.c_float)


def configure_q35_lib(lib: ctypes.CDLL, *, create_char_args: int, has_audit: bool) -> None:
    vp, i32, i64, cp = ctypes.c_void_p, ctypes.c_int32, ctypes.c_longlong, ctypes.c_char_p
    signatures: dict[str, tuple[list[Any], Any]] = {
        "last_error": ([], cp),
        "create": ([cp] * create_char_args + [i32, i32], vp),
        "destroy": ([vp], None),
        "get_info": ([vp, _I32P, i32], i32),
        "set_commit": ([vp, i32, i32], i32),
        "encode_image": (
            [vp, _F32P, i32, _I32P, _I32P, i32, _I32P, _I32P, i32, _F32P, i64, _F32P],
            i32,
        ),
        "prefill": (
            [vp, _I32P, i32, _I32P, _I32P, i32, i32, i32, _F32P, i64, _F32P],
            i32,
        ),
        "decode_logits": ([vp, i32, _F32P, i64], i32),
        "generate": (
            [vp, _I32P, i32, _I32P, _I32P, i32, i32, _I32P, i32, _I32P, _F32P],
            i32,
        ),
    }
    if has_audit:
        signatures["audit_kernels"] = ([vp, cp, i32], i32)
    bind_signatures(lib, "tf_q35", signatures)


def load_q35_lib(
    lib_path: str | os.PathLike[str] | None,
    *,
    dylib: str,
    env_var: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], ctypes.CDLL],
    load_library: Callable[[str], ctypes.CDLL],
    configure: Callable[[ctypes.CDLL], None],
    cache: list[ctypes.CDLL | None],
    lock: Any,
) -> ctypes.CDLL:
    with lock:
        if lib_path is not None:
            lib = loader(str(lib_path))
            configure(lib)
            return lib
        if cache[0] is not None:
            return cache[0]
        try:
            lib = load_library(ENGINE)
        except KeyError:
            candidates: list[pathlib.Path] = []
            env_dir = os.environ.get(env_var)
            if env_dir:
                candidates.append(pathlib.Path(env_dir) / dylib)
            candidates.append(
                pathlib.Path(pkg_file).resolve().parents[1] / "_libs" / dylib
            )
            found = next((p for p in candidates if p.is_file()), None)
            if found is None:
                raise FileNotFoundError(
                    f"{dylib} not found; build it or set {env_var}"
                ) from None
            lib = loader(str(found))
        configure(lib)
        cache[0] = lib
        return lib


def _i32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.int32)


def _f32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.float32)


def _ip(a: np.ndarray | None) -> Any:
    return None if a is None else a.ctypes.data_as(_I32P)


def _fp(a: np.ndarray | None) -> Any:
    return None if a is None else a.ctypes.data_as(_F32P)


@dataclass(frozen=True)
class VisionBatch:
    """Engine-ready vision inputs: patches ``[N, K]``, ``aux [N, 4]``, ``cu [S+1]``, permutations."""

    patches: np.ndarray
    aux: np.ndarray
    cu: np.ndarray
    win_perm: np.ndarray | None
    merge_perm: np.ndarray | None


def _validate_qwen_grids(pv: np.ndarray, grids: np.ndarray, merge: int) -> int:
    if pv.ndim != 2 or grids.size == 0 or (grids <= 0).any():
        raise ValueError("pixel_values must be [N, C*Tp*P*P] with positive grid_thw")
    if (grids[:, 0] != 1).any():
        raise ValueError("video inputs (grid t > 1) are not supported")
    if (grids[:, 1] % merge).any() or (grids[:, 2] % merge).any():
        raise ValueError("grid h and w must be multiples of the merge size")
    return int((grids[:, 1] * grids[:, 2]).sum())


def _validate_qwen_vision(
    pv: np.ndarray, grids: np.ndarray, patch_k: int, merge: int, channels: int
) -> tuple[np.ndarray, int]:
    n = _validate_qwen_grids(pv, grids, merge)
    if pv.shape[0] != n or patch_k % channels or pv.shape[1] % patch_k:
        raise ValueError(
            f"pixel_values {pv.shape} does not match {n} patches of {patch_k} values per frame"
        )
    fr = pv.reshape(n, channels, pv.shape[1] // patch_k, patch_k // channels)
    if not (fr == fr[:, :, :1]).all():
        raise ValueError("temporal frames differ: only still images are supported")
    return np.ascontiguousarray(fr[:, :, 0, :].reshape(n, patch_k)), n


def qwen_vision_batch(
    pixel_values: Any, grid_thw: Any, *, patch_k: int, merge: int = 2, channels: int = 3
) -> VisionBatch:
    """Qwen3.5 ViT inputs from processor ``pixel_values [N, C*Tp*P*P]`` and ``image_grid_thw``."""
    pv = _f32(pixel_values)
    grids = _i32(grid_thw).reshape(-1, 3)
    patches, _ = _validate_qwen_vision(pv, grids, patch_k, merge, channels)
    aux_parts, cu = [], [0]
    for _, h, w in grids.tolist():
        b = np.arange(h * w)
        blk, within = b // (merge * merge), b % (merge * merge)
        row = (blk // (w // merge)) * merge + within // merge
        col = (blk % (w // merge)) * merge + within % merge
        aux_parts.append(
            np.stack([row, col, np.full_like(row, h), np.full_like(row, w)], axis=1)
        )
        cu.append(cu[-1] + h * w)
    return VisionBatch(patches, _i32(np.concatenate(aux_parts)), _i32(cu), None, None)


def siglip_bucket_ids(h: int, w: int, side: int) -> np.ndarray:
    """Nearest-bucket position ids of an ``h x w`` patch grid."""
    step = 1.0 / side
    n_bounds = int(np.ceil((1.0 - step) / step))
    boundaries = (step + np.arange(n_bounds, dtype=np.float64) * step).astype(
        np.float32
    )
    fh = np.arange(h, dtype=np.float32) / np.float32(h)
    fw = np.arange(w, dtype=np.float32) / np.float32(w)
    bh = np.searchsorted(boundaries, fh, side="right")
    bw = np.searchsorted(boundaries, fw, side="right")
    return (bh[:, None] * side + bw[None, :]).reshape(-1)


def _raster_merge_perm(h: int, w: int) -> np.ndarray:
    """Row order that groups a raster ``h x w`` grid into 2x2 windows (window-major, raster inside)."""
    r = np.arange(h * w).reshape(h // 2, 2, w // 2, 2)
    return r.transpose(0, 2, 1, 3).reshape(-1)


def _validate_siglip_inputs(
    pixel_values: Any, tgt_sizes: Any, patch: int, window_merger: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    sizes = _i32(tgt_sizes).reshape(-1, 2)
    pv = _f32(pixel_values)
    if pv.ndim == 4:
        if pv.shape[0] != 1:
            raise ValueError("pixel_values strip must have batch size 1")
        pv = pv[0]
    total = int((sizes[:, 0] * sizes[:, 1]).sum())
    if sizes.size == 0 or pv.shape != (3, patch, total * patch):
        raise ValueError(
            f"pixel_values must be [1, 3, {patch}, {total * patch}], got {pv.shape}"
        )
    quantum = 4 if window_merger else 2
    if (sizes <= 0).any() or (sizes % quantum).any():
        raise ValueError(f"slice grids must be positive multiples of {quantum}")
    return pv, sizes, total


def siglip_vision_batch(
    pixel_values: Any,
    tgt_sizes: Any,
    *,
    side: int,
    patch: int = 14,
    window_merger: bool = False,
) -> VisionBatch:
    """MiniCPM-OCR inputs: the processor's patch strip ``[1, 3, P, L*P]`` and ``tgt_sizes [S, 2]``."""
    pv, sizes, total = _validate_siglip_inputs(pixel_values, tgt_sizes, patch, window_merger)
    patches = (
        pv.reshape(3, patch, total, patch)
        .transpose(2, 0, 1, 3)
        .reshape(total, 3 * patch * patch)
    )
    aux = np.zeros((total, 4), dtype=np.int32)
    cu, wperm, mperm = [0], [], []
    base2 = 0
    for h, w in sizes.tolist():
        base = cu[-1]
        aux[base : base + h * w, 0] = siglip_bucket_ids(h, w, side)
        cu.append(base + h * w)
        if window_merger:
            wperm.append(_raster_merge_perm(h, w) + base)
            mperm.append(_raster_merge_perm(h // 2, w // 2) + base2)
            base2 += h * w // 4
        else:
            mperm.append(_raster_merge_perm(h, w) + base)
    return VisionBatch(
        _f32(patches),
        aux,
        _i32(cu),
        _i32(np.concatenate(wperm)) if window_merger else None,
        _i32(np.concatenate(mperm)),
    )


def mrope_positions(
    input_ids: Any, image_token_id: int, llm_grids: list[tuple[int, int]]
) -> tuple[np.ndarray, int]:
    """``(pos3 [3, T], next_position)`` following Qwen3.5 ``get_rope_index`` for still images."""
    ids = _i32(input_ids).reshape(-1)
    pos = np.zeros((3, ids.size), dtype=np.int32)
    t, nxt, img = 0, 0, 0
    while t < ids.size:
        if ids[t] != image_token_id:
            pos[:, t] = nxt
            nxt += 1
            t += 1
            continue
        if img >= len(llm_grids):
            raise ValueError("more image-token runs than images")
        h, w = llm_grids[img]
        n = h * w
        if t + n > ids.size or (ids[t : t + n] != image_token_id).any():
            raise ValueError("image-token run length does not match the image grid")
        rr, cc = np.divmod(np.arange(n), w)
        pos[0, t : t + n] = nxt
        pos[1, t : t + n] = nxt + rr
        pos[2, t : t + n] = nxt + cc
        nxt += max(h, w)
        t += n
        img += 1
    if img != len(llm_grids):
        raise ValueError("fewer image-token runs than images")
    return pos, nxt


def linear_positions(n_tokens: int) -> tuple[np.ndarray, int]:
    """1-D positions on all three axes (MiniCPM-OCR text RoPE)."""
    p = np.arange(n_tokens, dtype=np.int32)
    return np.ascontiguousarray(np.stack([p, p, p])), n_tokens


def image_rows(input_ids: Any, image_token_id: int, n_features: int) -> np.ndarray:
    """Feature row of every image token (in order), ``-1`` for text tokens."""
    ids = _i32(input_ids).reshape(-1)
    rows = np.full(ids.size, -1, dtype=np.int32)
    mask = ids == image_token_id
    if int(mask.sum()) != n_features:
        raise ValueError(
            f"{int(mask.sum())} image tokens but {n_features} image features"
        )
    rows[mask] = np.arange(n_features, dtype=np.int32)
    return rows


def q35_error(self: Any) -> str:
    return decode_last_error(self._lib, "tf_q35_last_error", "unknown error")


def q35_check(self: Any, rc: int, what: str) -> int:
    if rc < 0:
        raise RuntimeError(f"{what} failed: {self._error()}")
    return rc


q35_close = make_close("tf_q35_destroy")


def q35_del(self: Any) -> None:
    """Release the engine when garbage collected."""
    try:
        self.close()
    except Exception:  # noqa: BLE001 - interpreter shutdown
        pass


@native_call
def q35_info(self: Any) -> dict[str, Any]:
    """Engine dimensions and the active decode weight format."""
    buf = np.zeros(16, dtype=np.int32)
    n = self._lib.tf_q35_get_info(self._handle, _ip(buf), buf.size)
    keys = (
        "vision_kind",
        "lm_hidden",
        "vocab",
        "lm_layers",
        "vis_hidden",
        "vis_out",
        "patch_k",
        "max_ctx",
        "decode_format",
        "bf12_valid",
        "bf12_total",
        "window_merger",
        "vis_layers",
        "n_features",
    )
    out: dict[str, Any] = dict(zip(keys, buf[:n].tolist()))
    out["decode_format"] = FMT_NAMES[out["decode_format"]]
    return out


@native_call
def q35_set_commit(self: Any, layers_per_commit: int = 0, steps_per_commit: int = 8) -> None:
    self._lib.tf_q35_set_commit(
        self._handle, int(layers_per_commit), int(steps_per_commit)
    )


@native_call
def q35_audit_kernels(self: Any) -> tuple[int, dict[str, Any]]:
    """``(max local bytes, per-kernel registers / local / shared bytes)`` of every engine kernel."""
    buf = ctypes.create_string_buffer(1 << 16)
    worst = self._check(
        self._lib.tf_q35_audit_kernels(self._handle, buf, len(buf)), "audit_kernels"
    )
    report: dict[str, Any] = json.loads(buf.value.decode("utf-8"))
    return worst, report


@native_call
def q35_encode_vision(
    self: Any, batch: VisionBatch, *, stop_block: int = -1
) -> tuple[np.ndarray, float]:
    """Run the vision encoder; features stay on the GPU for the next prefill and are returned."""
    patches = _f32(batch.patches)
    aux = _i32(batch.aux)
    cu = _i32(batch.cu)
    n = patches.shape[0]
    if (
        patches.ndim != 2
        or patches.shape[1] != self.config["vis_patch_k"]
        or aux.shape != (n, 4)
    ):
        raise ValueError("patches must be [N, vis_patch_k] with aux [N, 4]")
    wp = None if batch.win_perm is None else _i32(batch.win_perm)
    mp = None if batch.merge_perm is None else _i32(batch.merge_perm)
    width = self.config["vis_hidden"] if stop_block >= 0 else self.config["vis_out"]
    out = np.empty((n, width), dtype=np.float32)
    ms = ctypes.c_float(0.0)
    rows = self._check(
        self._lib.tf_q35_encode_image(
            self._handle,
            _fp(patches),
            n,
            _ip(aux),
            _ip(cu),
            cu.size - 1,
            _ip(wp),
            _ip(mp),
            int(stop_block),
            _fp(out),
            out.size,
            ctypes.byref(ms),
        ),
        "encode_image",
    )
    return out[:rows], float(ms.value)


def q35_prompt(
    self: Any, input_ids: Any, pos3: Any, img_rows: Any | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    ids = _i32(input_ids).reshape(-1)
    p3 = _i32(pos3).reshape(3, -1)
    if p3.shape[1] != ids.size:
        raise ValueError("pos3 must be [3, T]")
    rows = None if img_rows is None else _i32(img_rows).reshape(-1)
    if rows is not None and rows.size != ids.size:
        raise ValueError("img_rows must have one entry per token")
    return ids, p3, rows


@native_call
def q35_prefill(
    self: Any,
    input_ids: Any,
    pos3: Any,
    next_position: int,
    *,
    img_rows: Any | None = None,
    logits: str = "last",
    stop_layer: int = -1,
) -> tuple[np.ndarray, float]:
    """Run the prompt; returns logits (``last`` -> ``[V]``, ``all`` -> ``[T, V]``) or hidden states."""
    ids, p3, rows = self._prompt(input_ids, pos3, img_rows)
    t, v, d = ids.size, self.config["lm_vocab"], self.config["lm_hidden"]
    mode = "none" if stop_layer >= 0 else logits
    if mode not in LOGITS_MODES:
        raise ValueError(f"logits must be one of {sorted(LOGITS_MODES)}")
    shape = {"none": (t, d), "last": (v,), "all": (t, v)}[mode]
    out = np.empty(shape, dtype=np.float32)
    ms = ctypes.c_float(0.0)
    self._check(
        self._lib.tf_q35_prefill(
            self._handle,
            _ip(ids),
            t,
            _ip(rows),
            _ip(p3),
            int(next_position),
            int(stop_layer),
            LOGITS_MODES[mode],
            _fp(out),
            out.size,
            ctypes.byref(ms),
        ),
        "prefill",
    )
    return out, float(ms.value)


@native_call
def q35_decode_step(self: Any, token: int) -> tuple[int, np.ndarray]:
    """Feed ``token`` at the next position; returns ``(greedy next token, logits [V])``."""
    out = np.empty(self.config["lm_vocab"], dtype=np.float32)
    nxt = self._check(
        self._lib.tf_q35_decode_logits(self._handle, int(token), _fp(out), out.size),
        "decode",
    )
    return nxt, out


@native_call
def q35_generate(
    self: Any,
    input_ids: Any,
    pos3: Any,
    next_position: int,
    *,
    img_rows: Any | None = None,
    max_new_tokens: int = 256,
    eos_token_ids: Any | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Greedy decode on the GPU; returns ``(tokens, {prefill_ms, decode_ms})`` (EOS included)."""
    ids, p3, rows = self._prompt(input_ids, pos3, img_rows)
    eos = _i32(
        self.config["eos_token_ids"] if eos_token_ids is None else eos_token_ids
    ).reshape(-1)
    if eos.size > MAX_EOS:
        raise ValueError(f"at most {MAX_EOS} eos ids")
    out = np.empty(max(int(max_new_tokens), 1), dtype=np.int32)
    ms = np.zeros(2, dtype=np.float32)
    n = self._check(
        self._lib.tf_q35_generate(
            self._handle,
            _ip(ids),
            ids.size,
            _ip(rows),
            _ip(p3),
            int(next_position),
            int(max_new_tokens),
            _ip(eos),
            eos.size,
            _ip(out),
            _fp(ms),
        ),
        "generate",
    )
    return out[:n].copy(), {"prefill_ms": float(ms[0]), "decode_ms": float(ms[1])}


def q35_generate_qwen(
    self: Any,
    input_ids: Any,
    pixel_values: Any,
    image_grid_thw: Any,
    *,
    max_new_tokens: int = 256,
    eos_token_ids: Any | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """OvisOCR3 / surya: processor outputs -> generated token ids."""
    merge = int(self.config["vis_merge"])
    batch = qwen_vision_batch(
        pixel_values,
        image_grid_thw,
        patch_k=int(self.config["vis_patch_k"]),
        merge=merge,
    )
    feats, vis_ms = self.encode_vision(batch)
    grids = _i32(image_grid_thw).reshape(-1, 3)
    llm = [(int(h) // merge, int(w) // merge) for _, h, w in grids.tolist()]
    pos3, nxt = mrope_positions(input_ids, int(self.config["image_token_id"]), llm)
    rows = image_rows(input_ids, int(self.config["image_token_id"]), feats.shape[0])
    toks, times = self.generate(
        input_ids,
        pos3,
        nxt,
        img_rows=rows,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )
    times["vision_ms"] = vis_ms
    return toks, times


def q35_generate_minicpm(
    self: Any,
    input_ids: Any,
    pixel_values: Any,
    tgt_sizes: Any,
    *,
    window_merger: bool | None = None,
    max_new_tokens: int = 256,
    eos_token_ids: Any | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """MiniCPM-OCR-1.0: processor patch strip + ``tgt_sizes`` -> generated token ids."""
    use_vm = (
        bool(self.config["downsample"] == 16)
        if window_merger is None
        else bool(window_merger)
    )
    batch = siglip_vision_batch(
        pixel_values,
        tgt_sizes,
        side=int(self.config["vis_pos_side"]),
        patch=int(self.config["vis_patch"]),
        window_merger=use_vm,
    )
    feats, vis_ms = self.encode_vision(batch)
    ids = _i32(input_ids).reshape(-1)
    pos3, nxt = linear_positions(ids.size)
    rows = image_rows(ids, int(self.config["image_token_id"]), feats.shape[0])
    toks, times = self.generate(
        ids,
        pos3,
        nxt,
        img_rows=rows,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )
    times["vision_ms"] = vis_ms
    return toks, times


def make_q35_from_pretrained(pack_fn: Any, default_cache_dir_fn: Any) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_dir: str | os.PathLike[str],
        *,
        quant: str = "fp16",
        cache_dir: str | os.PathLike[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Pack ``model_dir`` (cached by source signature) and open the engine."""
        src = pathlib.Path(model_dir)
        cache = (
            pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir_fn()
        )
        out = cache / f"{src.name}-qwen35_vlm-{quant}.tfw"
        pack_fn(src, out, quant=quant)
        return cls(out, **kwargs)

    return from_pretrained
