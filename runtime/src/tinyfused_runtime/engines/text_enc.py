# SPDX-License-Identifier: MIT
"""Shared text encoder & reranker helpers across CUDA and Metal engines."""

from __future__ import annotations

import ctypes
import importlib
import json
import struct
import weakref
from array import array
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from functools import partial, wraps
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _fill_mask
from tinyfused_runtime._long_texts import LongTexts
from tinyfused_runtime._sentence_transformers import TextAdapter
from tinyfused_runtime._text_inputs import drops_token_types
from tinyfused_runtime._text_modules import PackedWeights
from tinyfused_runtime._torch_state import refused_context, runs_now, score_refusal
from tinyfused_runtime._vision import PackedModel
from tinyfused_runtime._wordpiece import WordPieceRows
from tinyfused_runtime.engines._ctypes_wrapper import (
    CTypesABI,
    check_native_handle,
    check_native_rc,
    native_call,
)

POOL_CLS = 0
POOL_MEAN = 1
HEAD_RERANK = 2
HEAD_TOKEN = 3

# TeRowsCall in tf_text_enc_engine.cpp.
ROWS_CALL_STRUCT = struct.Struct("=9Q6i")
_AHEAD_NUMEL = 1 << 20
_ONE_TYPE = -1
_TEXTS_TOGETHER = 64
_SHORT_LIST = 128
_PASSES_AHEAD = 8
DEFAULT_COUNTED_TYPES = 1536

HF_ALLOWED_KWARGS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "position_ids",
        "head_mask",
        "inputs_embeds",
        "labels",
        "encoder_hidden_states",
        "encoder_attention_mask",
        "past_key_values",
        "use_cache",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)

HF_FORBIDDEN_NON_NONE = (
    "position_ids",
    "head_mask",
    "inputs_embeds",
    "labels",
    "encoder_hidden_states",
    "encoder_attention_mask",
    "past_key_values",
)

NO_TOKEN_TYPES_CUDA = ("distilbert", "mpnet", "modernbert")
NO_TOKEN_TYPES_METAL = ("distilbert", "mpnet")
PLAIN_OUTPUT_CUDA = ("distilbert", "modernbert", "deberta-v2")
PLAIN_OUTPUT_METAL = ("distilbert",)
POOLING_TYPES_CUDA = ("albert", "mpnet", "gte", "nomic_bert")
POOLING_TYPES_METAL = ("albert", "mpnet")

HF_TARGETS_METAL: tuple[tuple[str, str, str], ...] = (
    ("DistilBertModel", "distilbert", "base"),
    ("DistilBertForSequenceClassification", "distilbert", "seq_cls"),
    ("DistilBertForTokenClassification", "distilbert", "tok_cls"),
    ("DistilBertForMaskedLM", "distilbert", "words"),
    ("ElectraModel", "electra", "base"),
    ("ElectraForSequenceClassification", "electra", "seq_cls"),
    ("ElectraForTokenClassification", "electra", "tok_cls"),
    ("AlbertModel", "albert", "base"),
    ("AlbertForSequenceClassification", "albert", "seq_cls"),
    ("AlbertForTokenClassification", "albert", "tok_cls"),
    ("AlbertForMaskedLM", "albert", "words"),
    ("BertModel", "bert", "base"),
    ("BertForSequenceClassification", "bert", "seq_cls"),
    ("BertForTokenClassification", "bert", "tok_cls"),
    ("BertForMaskedLM", "bert", "words"),
    ("MPNetModel", "mpnet", "base"),
    ("RobertaModel", "roberta", "base"),
    ("RobertaForSequenceClassification", "roberta", "seq_cls"),
    ("RobertaForTokenClassification", "roberta", "tok_cls"),
    ("RobertaForMaskedLM", "roberta", "words"),
    ("XLMRobertaModel", "xlm-roberta", "base"),
    ("XLMRobertaForSequenceClassification", "xlm-roberta", "seq_cls"),
    ("XLMRobertaForTokenClassification", "xlm-roberta", "tok_cls"),
    ("XLMRobertaForMaskedLM", "xlm-roberta", "words"),
)

HF_TARGETS_CUDA: tuple[tuple[str, str, str], ...] = HF_TARGETS_METAL + (
    ("CamembertModel", "camembert", "base"),
    ("CamembertForSequenceClassification", "camembert", "seq_cls"),
    ("CamembertForTokenClassification", "camembert", "tok_cls"),
    ("ModernBertModel", "modernbert", "base"),
    ("ModernBertForSequenceClassification", "modernbert", "seq_cls"),
    ("ModernBertForTokenClassification", "modernbert", "tok_cls"),
    ("DebertaV2Model", "deberta-v2", "base"),
    ("DebertaV2ForSequenceClassification", "deberta-v2", "seq_cls"),
    ("DebertaV2ForTokenClassification", "deberta-v2", "tok_cls"),
    ("GteModel", "gte", "base"),
    ("NomicBertModel", "nomic_bert", "base"),
)


class MetalForwardStats(ctypes.Structure):
    _fields_ = [
        ("commits", ctypes.c_int),
        ("waits", ctypes.c_int),
        ("simdgroup_gemms", ctypes.c_int),
        ("stage_ms", ctypes.c_double),
        ("encode_ms", ctypes.c_double),
        ("gpu_ms", ctypes.c_double),
        ("wait_ms", ctypes.c_double),
        ("readback_ms", ctypes.c_double),
    ]


_MODELING_OUTPUTS: Any = None
_RAW_STREAM_FN: Any = False
_UNIFORM_CU_CACHE: dict[tuple[int, int], tuple[np.ndarray[Any, Any], Any]] = {}
_MEANWHILE_CB = ctypes.CFUNCTYPE(None)
_I32P = ctypes.POINTER(ctypes.c_int32)
_F32P = ctypes.POINTER(ctypes.c_float)


def modeling_outputs() -> Any:
    global _MODELING_OUTPUTS
    if _MODELING_OUTPUTS is None:
        _MODELING_OUTPUTS = importlib.import_module("transformers.modeling_outputs")
    return _MODELING_OUTPUTS


def raw_cuda_stream(torch: Any, device: Any) -> int:
    global _RAW_STREAM_FN
    if _RAW_STREAM_FN is False:
        _RAW_STREAM_FN = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
    if _RAW_STREAM_FN is not None:
        idx = device.index
        return int(_RAW_STREAM_FN(0 if idx is None else idx))
    return int(torch.cuda.current_stream(device).cuda_stream)


def mask_codes(torch: Any) -> dict[Any, tuple[int, int]]:
    """Size in bytes and bits of a one, for every type an attention mask can have."""
    return {
        torch.bool: (1, 1),
        torch.uint8: (1, 1),
        torch.int8: (1, 1),
        torch.int16: (2, 1),
        torch.int32: (4, 1),
        torch.int64: (8, 1),
        torch.float16: (2, 0x3C00),
        torch.bfloat16: (2, 0x3F80),
        torch.float32: (4, 0x3F800000),
        torch.float64: (8, 0x3FF0000000000000),
    }


def uniform_cu_pair(batch: int, seq_len: int) -> tuple[np.ndarray[Any, Any], Any]:
    key = (batch, seq_len)
    pair = _UNIFORM_CU_CACHE.get(key)
    if pair is None:
        if len(_UNIFORM_CU_CACHE) >= 32:
            _UNIFORM_CU_CACHE.clear()
        cu = (np.arange(batch + 1, dtype=np.int32) * seq_len).astype(np.int32)
        pair = (cu, cu.ctypes.data_as(_I32P))
        _UNIFORM_CU_CACHE[key] = pair
    return pair


def uniform_cu(batch: int, seq_len: int) -> np.ndarray[Any, Any]:
    return uniform_cu_pair(batch, seq_len)[0]


def length_buckets(
    lengths: Sequence[int], max_tokens: int, max_batch_size: int
) -> Iterator[list[int]]:
    group: list[int] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__):
        size = lengths[index]
        if len(group) == max_batch_size or tokens + size > max_tokens:
            yield group
            group, tokens = [], 0
        group.append(index)
        tokens += size
    if group:
        yield group


_PACKED_ARGS = ("v", "i32*", "i32*", "i32*", "i", "i", "i", "f*", "d*")

TEXT_ENC_CORE_ABI = CTypesABI(
    "tf_te",
    {
        "create": (["s", "s", "s"], "v"),
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "get_info": (["v", *(["i*"] * 8)], "i"),
        "forward_packed": (_PACKED_ARGS, "i"),
    },
    optional={
        "forward_tokens": (_PACKED_ARGS, "i"),
        "forward_positioned": ([*_PACKED_ARGS, "i32*"], "i"),
        "forward_hidden": (["v", "i32*", "i32*", "i32*", "i32*", "i", "i", "f*", "d*"], "i"),
    },
)

TEXT_ENC_CUDA_EXTRA_ABI = CTypesABI(
    "tf_te",
    {"get_vram_bytes": (["v"], "u64")},
    optional={
        "forward_device": (["v", "z", "z", "i32*", "i", "i", "i", "z", "z", "d*"], "i"),
        "forward_device_ex": (["v", "z", "z", "i32*", "i", "i", "i", "i", "z", "z", "d*"], "i"),
        "forward_hidden_device": (["v", "z", "z", "i32*", "i32*", "i", "i", "i", "z", "z", "d*"], "i"),
        "forward_hidden_device_ex": (["v", "z", "z", "i32*", "i32*", "i", "i", "i", "i", "z", "z", "d*"], "i"),
        "forward_hidden_pooled_device": (
            ["v", "z", "z", "i32*", "i32*", "i", "i", "i", "i", "z", "z", "z", "z", "z", "d*"],
            "i",
        ),
        "forward_rows": (["v", "v", "d*"], "i"),
    },
)


def bind_text_enc_core_lib(lib: ctypes.CDLL) -> None:
    """Bind the common C ABI entrypoints shared by CUDA and Metal text_enc libs."""
    TEXT_ENC_CORE_ABI.bind(lib)


def bind_text_enc_cuda_lib(lib: ctypes.CDLL, meanwhile_cb: Any = _MEANWHILE_CB) -> ctypes.CDLL:
    """Bind common + CUDA-specific text_enc C ABI entrypoints."""
    TEXT_ENC_CORE_ABI.bind(lib)
    TEXT_ENC_CUDA_EXTRA_ABI.bind(lib)
    meanwhile = getattr(lib, "tf_te_forward_meanwhile", None)
    if meanwhile is not None:
        meanwhile.argtypes = [*lib.tf_te_forward_packed.argtypes, _I32P, meanwhile_cb]
        meanwhile.restype = ctypes.c_int
    return lib


def bind_text_enc_metal_lib(
    lib: ctypes.CDLL, stats_struct: type[ctypes.Structure] = MetalForwardStats
) -> ctypes.CDLL:
    """Bind common + Metal-specific text_enc C ABI entrypoints."""
    TEXT_ENC_CORE_ABI.bind(lib)
    CTypesABI(
        "tf_te",
        {},
        optional={
            "reserve": (["v", "i", "i"], "i"),
            "get_forward_stats": (["v", ctypes.POINTER(stats_struct)], "i"),
            "forward_hidden_rows": (
                ["v", "i32*", "i32*", "i32*", "i", "i32*", "i", "i", "f*", "d*"],
                "i",
            ),
        },
    ).bind(lib)
    return lib


def _load_optional_tokenizer(tok_p: Path, *, ignore_import_error: bool) -> Any:
    if not tok_p.is_file():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
    except ImportError:
        if ignore_import_error:
            return None
        raise
    tok = Tokenizer.from_file(str(tok_p))
    tok.no_padding()
    return tok


def init_text_enc_meta(
    enc: Any, tfw_path: Path, *, ignore_missing_tokenizer: bool
) -> None:
    """Load sidecar JSON metadata, optional tokenizer, and native WordPiece bridge."""
    enc._meta = json.loads(Path(f"{tfw_path}.json").read_text(encoding="utf-8"))
    enc.config = enc._meta["config"]
    enc.model_id = enc._meta["model_id"]
    enc.model_type = enc._meta["model_type"]
    tok_p = Path(f"{tfw_path}.tokenizer.json")
    if not tok_p.is_file():
        meta_tok = str(enc._meta.get("tokenizer_path", ""))
        tok_p = Path(meta_tok) if meta_tok else tok_p
    enc.tokenizer = _load_optional_tokenizer(tok_p, ignore_import_error=ignore_missing_tokenizer)
    enc._word_pieces = WordPieceRows.create(enc._lib, enc.tokenizer)


def init_text_enc_info(
    enc: Any, *, head_token_mode: int = HEAD_TOKEN, cuda: bool = False
) -> None:
    """Check created handle and populate model geometry from ``tf_te_get_info``."""
    check_native_handle(enc._handle, enc._lib, "tf_te_last_error", "tf_te_create")
    vals = [ctypes.c_int() for _ in range(8)]
    enc._lib.tf_te_get_info(enc._handle, *(ctypes.byref(v) for v in vals))
    hd, nl, nh, dh, pm, nlab, dl2, msl = (v.value for v in vals)
    enc.hidden_dim, enc.num_layers, enc.num_heads, enc.head_dim = hd, nl, nh, dh
    enc.pool_mode = pm
    if enc.pool_mode == head_token_mode and not hasattr(enc._lib, "tf_te_forward_tokens"):
        enc.close()
        raise RuntimeError("The text_enc library does not support token classification")
    enc.num_labels, enc.default_l2_norm, enc.max_seq_len, enc.last_ms = nlab, bool(dl2), msl, 0.0
    if cuda:
        enc.output_dim = int(enc.config.get("output_dim", enc.hidden_dim))
        enc._ms_buf = ctypes.c_double(0.0)
        enc._ms_ptr = ctypes.byref(enc._ms_buf)
        enc._hidden_pooled_fn = getattr(enc._lib, "tf_te_forward_hidden_pooled_device", None)
        enc._hidden_ex_fn = getattr(enc._lib, "tf_te_forward_hidden_device_ex", None)
        enc._rows_fn = getattr(enc._lib, "tf_te_forward_rows", None)
        enc.runs_meanwhile = hasattr(enc._lib, "tf_te_forward_meanwhile")
        enc._rows_call = ctypes.create_string_buffer(ROWS_CALL_STRUCT.size)
        enc._rows_ptr = ctypes.addressof(enc._rows_call)
        enc._next_outputs = None
    else:
        enc.out_dim = (
            int(enc.config.get("dense1_dim", 0))
            or int(enc.config.get("embed_dim", 0))
            or int(enc.config.get("output_dim", 0))
            or enc.hidden_dim
        )


# ---------------------------------------------------------------------------
# Tokenization & packed/hidden host forward
# ---------------------------------------------------------------------------


def _int32(rows: Sequence[list[int]]) -> np.ndarray[Any, Any]:
    """One vector of all rows. ``array`` reads a list several times faster than numpy does."""
    values = array("i")
    for row in rows:
        values.fromlist(row)
    return np.asarray(values, dtype=np.int32)


def _type_rule(ids: list[int], types: list[int]) -> int | None:
    if not any(types):
        return _ONE_TYPE
    first = types.index(1)
    separator = ids[first - 1]
    known = types == [0] * first + [1] * (len(ids) - first) and first > 0
    return separator if known and ids.count(separator) == 2 and ids[-1] == separator else None


def _compute_token_types(
    enc: Any, ids: np.ndarray[Any, Any], cu: np.ndarray[Any, Any], single: bool
) -> np.ndarray[Any, Any] | None:
    frame = enc.tokenizer.post_processor
    key = (single, None if frame is None else frame.__getstate__())
    if key not in enc._type_rules:
        probe = enc.tokenizer.encode("a") if single else enc.tokenizer.encode("a", "b")
        enc._type_rules[key] = _type_rule(probe.ids, probe.type_ids)
    rule = enc._type_rules[key]
    if rule is None:
        return None
    types = np.zeros(len(ids), dtype=np.int32)
    if rule == _ONE_TYPE:
        return types
    ends = np.flatnonzero(ids == rule)
    if len(ends) != 2 * (len(cu) - 1) or (ends[1::2] != cu[1:] - 1).any() or (ends[::2] < cu[:-1]).any():
        return None
    second = cu[1:] - 1 - ends[::2]
    starts = np.cumsum(second) - second
    types[np.repeat(ends[::2] + 1 - starts, second) + np.arange(second.sum())] = 1
    return types


def _tokenize_pack_common(
    self: Any,
    inputs: Sequence[str] | Sequence[tuple[str, str]],
    max_length: int | None = None,
    *,
    missing_msg: str = "Tokenizer not loaded",
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    if self.tokenizer is None:
        raise RuntimeError(missing_msg)
    ml = min(int(max_length), self.max_seq_len) if max_length is not None else min(512, self.max_seq_len)
    lock = getattr(self, "_tokenizer_lock", self._call_lock)
    with lock:
        if self._long_texts is None or self._long_texts.tokenizer is not self.tokenizer:
            self._long_texts = LongTexts(self.tokenizer)
        return self._long_texts.rows(list(inputs), ml, self._token_rows)


def _maybe_counted_types(
    enc: Any, items: Sequence[Any], ids: np.ndarray[Any, Any], cu: np.ndarray[Any, Any],
    counted_types_fn: Callable[[], int] | None,
) -> np.ndarray[Any, Any] | None:
    if counted_types_fn is None or len(ids) < counted_types_fn():
        return None
    kinds = {isinstance(item, str) for item in items}
    return enc._token_types(ids, cu, kinds.pop()) if len(kinds) == 1 else None


def _token_rows_common(
    self: Any,
    items: Sequence[Any],
    limit: int,
    *,
    counted_types_fn: Callable[[], int] | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    native = self._word_pieces
    made = native.rows(items, limit) if native is not None and native.serves(self.tokenizer) else None
    if made is not None:
        ids, tt, counts = made
        return ids, tt, np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    if self.tokenizer is None:
        raise RuntimeError("Tokenizer not loaded")
    self.tokenizer.enable_truncation(max_length=limit)
    encs = getattr(self.tokenizer, "encode_batch_fast", self.tokenizer.encode_batch)(items)
    rows = [e.ids for e in encs]
    cu = np.zeros(len(rows) + 1, dtype=np.int32)
    np.cumsum(np.fromiter(map(len, rows), np.int32, len(rows)), out=cu[1:])
    ids = _int32(rows)
    tt = _maybe_counted_types(self, items, ids, cu, counted_types_fn)
    return ids, _int32([e.type_ids for e in encs]) if tt is None else tt, cu


def _prepare_packed_inputs(
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None,
    tt_err: str,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], int, Any, Any]:
    ids = np.ascontiguousarray(input_ids, dtype=np.int32)
    cu = np.ascontiguousarray(cu_seqlens, dtype=np.int32)
    if cu.ndim != 1 or cu.size < 2 or ids.ndim != 1 or cu[-1] != ids.size:
        raise ValueError("cu_seqlens must span the packed input_ids")
    tt_arr, tt_ptr = None, None
    if token_type_ids is not None:
        tt_arr = np.ascontiguousarray(token_type_ids, dtype=np.int32)
        if tt_arr.shape != ids.shape:
            raise ValueError(tt_err)
        tt_ptr = tt_arr.ctypes.data_as(_I32P)
    return ids, cu, int(cu.size - 1), tt_arr, tt_ptr


def _prepare_positions(
    lib: Any, positions: np.ndarray[Any, Any], ids_shape: tuple[int, ...], max_seq_len: int
) -> tuple[Any, np.ndarray[Any, Any], tuple[Any, ...]]:
    pos = np.asarray(positions)
    bad = (
        pos.shape != ids_shape
        or pos.dtype.kind not in "iu"
        or bool(np.any(pos < 0))
        or bool(np.any(pos >= max_seq_len))
    )
    if bad:
        raise ValueError("positions must match packed input_ids and lie within the sequence limit")
    pos_c = np.ascontiguousarray(pos, dtype=np.int32)
    forward = getattr(lib, "tf_te_forward_positioned", None)
    if forward is None:
        raise RuntimeError("The installed text encoder library does not support explicit positions")
    return forward, pos_c, (pos_c.ctypes.data_as(_I32P),)


def _select_packed_target(enc: Any, n_ids: int, batch: int) -> tuple[Any, np.ndarray[Any, Any]]:
    if enc.pool_mode == HEAD_TOKEN:
        return enc._lib.tf_te_forward_tokens, np.empty((n_ids, enc.num_labels), dtype=np.float32)
    cols = enc.num_labels if enc.pool_mode == HEAD_RERANK else enc.output_dim
    return enc._lib.tf_te_forward_packed, np.empty((batch, cols), dtype=np.float32)


def _forward_packed_common(
    enc: Any,
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None,
    l2_normalize: bool | None,
    mode_flag: int,
    positions: np.ndarray[Any, Any] | None,
    meanwhile_arg: Any,
) -> np.ndarray[Any, Any]:
    ids, cu, batch, _tt_arr, tt_ptr = _prepare_packed_inputs(
        input_ids, cu_seqlens, token_type_ids, "check failed: len(tt_arr) == len(ids)"
    )
    l2_flag = -1 if l2_normalize is None else (1 if l2_normalize else 0)
    forward, out = _select_packed_target(enc, len(ids), batch)
    _pos_keep: Any = None
    extra_args: tuple[Any, ...] = ()
    if positions is not None:
        forward, _pos_keep, extra_args = _prepare_positions(enc._lib, positions, ids.shape, enc.max_seq_len)
    if meanwhile_arg is not None:
        forward = enc._lib.tf_te_forward_meanwhile
        extra_args = (*(extra_args or (None,)), meanwhile_arg)
    ms = ctypes.c_double(0.0)
    rc = forward(
        enc._handle, ids.ctypes.data_as(_I32P), tt_ptr, cu.ctypes.data_as(_I32P),
        batch, l2_flag, mode_flag, out.ctypes.data_as(_F32P), ctypes.byref(ms), *extra_args,
    )
    check_native_rc(rc, enc._lib, "tf_te_last_error", "tf_te_forward_packed")
    enc.last_ms = ms.value
    return out


@native_call
def text_enc_forward_packed_cuda(
    self: Any,
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None = None,
    l2_normalize: bool | None = None,
    use_cuda_graph: bool | None = None,
    *,
    positions: np.ndarray[Any, Any] | None = None,
    meanwhile: Callable[[], None] | None = None,
) -> np.ndarray[Any, Any]:
    """Run unpadded inference with one output row per sequence or classified token."""
    g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else -1
    cb = _MEANWHILE_CB(meanwhile) if meanwhile is not None else None
    return _forward_packed_common(self, input_ids, cu_seqlens, token_type_ids, l2_normalize, g_flag, positions, cb)


@native_call
def text_enc_forward_packed_metal(
    self: Any,
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None = None,
    l2_normalize: bool | None = None,
    layers_per_commit: int | None = None,
    *,
    positions: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """Run unpadded inference with one output row per sequence or classified token."""
    lpc = self.layers_per_commit if layers_per_commit is None else int(layers_per_commit)
    return _forward_packed_common(self, input_ids, cu_seqlens, token_type_ids, l2_normalize, lpc, positions, None)


def _forward_hidden_common(
    enc: Any,
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None,
    k_lens: np.ndarray[Any, Any] | None,
    mode_flag: int,
    rows: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    fn_name = "tf_te_forward_hidden" if rows is None else "tf_te_forward_hidden_rows"
    forward = getattr(enc._lib, fn_name, None)
    if forward is None:
        raise RuntimeError("The text_enc library does not support hidden forward")
    ids, cu, batch, _tt_arr, tt_ptr = _prepare_packed_inputs(
        input_ids, cu_seqlens, token_type_ids, "token_type_ids must match input_ids"
    )
    _kl_arr, kl_ptr = None, None
    if k_lens is not None:
        _kl_arr = np.ascontiguousarray(k_lens, dtype=np.int32)
        if _kl_arr.shape != (batch,):
            raise ValueError("k_lens must have length B")
        kl_ptr = _kl_arr.ctypes.data_as(_I32P)
    _wanted: Any = None
    texts: tuple[Any, ...] = (kl_ptr, batch)
    count = ids.size
    if rows is not None:
        if k_lens is not None:
            raise ValueError("rows and k_lens cannot be used together")
        _wanted = np.ascontiguousarray(rows, dtype=np.int32)
        count = _wanted.size
        texts = (batch, _wanted.ctypes.data_as(_I32P), count)
    out = np.empty((count, enc.hidden_dim), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = forward(
        enc._handle, ids.ctypes.data_as(_I32P), tt_ptr, cu.ctypes.data_as(_I32P),
        *texts, mode_flag, out.ctypes.data_as(_F32P), ctypes.byref(ms),
    )
    check_native_rc(rc, enc._lib, "tf_te_last_error", "tf_te_forward_hidden")
    enc.last_ms = ms.value
    return out


@native_call
def text_enc_forward_hidden_cuda(
    self: Any,
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None = None,
    k_lens: np.ndarray[Any, Any] | None = None,
    use_cuda_graph: bool | None = None,
) -> np.ndarray[Any, Any]:
    """Run encoder layers only and return [M_active, hidden_dim] FP32 hidden states."""
    g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else -1
    return _forward_hidden_common(self, input_ids, cu_seqlens, token_type_ids, k_lens, g_flag)


@native_call
def text_enc_forward_hidden_metal(
    self: Any,
    input_ids: np.ndarray[Any, Any],
    cu_seqlens: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None = None,
    k_lens: np.ndarray[Any, Any] | None = None,
    layers_per_commit: int | None = None,
    *,
    rows: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """Run encoder layers only and return [M_active, hidden_dim] FP32 hidden states."""
    lpc = self.layers_per_commit if layers_per_commit is None else int(layers_per_commit)
    return _forward_hidden_common(self, input_ids, cu_seqlens, token_type_ids, k_lens, lpc, rows=rows)


def _validate_padded_inputs(
    input_ids: np.ndarray[Any, Any], attention_mask: np.ndarray[Any, Any], max_seq_len: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    ids, mask = np.asarray(input_ids), np.asarray(attention_mask)
    if ids.ndim != 2 or mask.shape != ids.shape or np.any((mask != 0) & (mask != 1)):
        raise ValueError("expected [B, S] input_ids and a matching binary attention_mask")
    mask_bool = mask.astype(bool, copy=False)
    lengths = mask_bool.sum(axis=1)
    if not len(lengths) or np.any(lengths == 0) or np.any(lengths > max_seq_len):
        raise ValueError("each sequence must contain 1..max_seq_len active tokens")
    if lengths.sum() > np.iinfo(np.int32).max:
        raise ValueError("packed token count exceeds int32")
    return ids, mask_bool, lengths


def text_enc_forward_padded(
    self: Any,
    input_ids: np.ndarray[Any, Any],
    attention_mask: np.ndarray[Any, Any],
    token_type_ids: np.ndarray[Any, Any] | None = None,
    **options: Any,
) -> np.ndarray[Any, Any]:
    """Run a masked [B, S] batch at the tokens' original positions."""
    ids, mask, lengths = _validate_padded_inputs(input_ids, attention_mask, self.max_seq_len)
    tt = None
    if token_type_ids is not None:
        types = np.asarray(token_type_ids)
        if types.shape != ids.shape:
            raise ValueError("token_type_ids must match input_ids")
        tt = types[mask]
    cu = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))).astype(np.int32)
    if np.any(mask[:, 1:] & ~mask[:, :-1]):
        options["positions"] = np.nonzero(mask)[1]
    output = self.forward_packed(ids[mask], cu, token_type_ids=tt, **options)
    if self.pool_mode == HEAD_TOKEN:
        padded = np.zeros((*ids.shape, self.num_labels), dtype=np.float32)
        padded[mask] = output
        return padded
    return output


def _validate_bucket_inputs(
    sequences: Sequence[Sequence[int]],
    token_type_ids: Sequence[Sequence[int]] | None,
    max_tokens: int,
    max_batch_size: int,
    max_seq_len: int,
) -> tuple[list[np.ndarray[Any, Any]], list[np.ndarray[Any, Any]] | None]:
    bad_budget = (
        not isinstance(max_tokens, int)
        or not isinstance(max_batch_size, int)
        or not 0 < max_tokens <= np.iinfo(np.int32).max
        or max_batch_size < 1
    )
    if bad_budget:
        raise ValueError("invalid batch budget")
    limit = min(max_tokens, max_seq_len)
    rows = [np.asarray(row) for row in sequences]
    if not rows or any(row.ndim != 1 or not 1 <= row.size <= limit for row in rows):
        raise ValueError("expected nonempty sequences within max_tokens and max_seq_len")
    if token_type_ids is None:
        return rows, None
    types = [np.asarray(row) for row in token_type_ids]
    if len(types) != len(rows) or any(t.shape != r.shape for t, r in zip(types, rows)):
        raise ValueError("token_type_ids must match sequences")
    return rows, types


def _scatter_bucket(
    engine: Any, group: list[int], rows: list[np.ndarray[Any, Any]],
    types: list[np.ndarray[Any, Any]] | None, output: list[np.ndarray[Any, Any]], options: dict[str, Any],
) -> None:
    cu = np.concatenate(([0], np.cumsum([rows[i].size for i in group], dtype=np.int64)))
    tt = None if types is None else np.concatenate([types[i] for i in group])
    values = engine.forward_packed(
        np.concatenate([rows[i] for i in group]), cu, token_type_ids=tt, **options
    )
    if engine.pool_mode == HEAD_TOKEN:
        for i, index in enumerate(group):
            output[index] = values[cu[i] : cu[i + 1]]
    else:
        for index, value in zip(group, values):
            output[index] = value


def text_enc_forward_bucketed(
    self: Any,
    sequences: Sequence[Sequence[int]],
    *,
    max_tokens: int = 4096,
    max_batch_size: int = 32,
    token_type_ids: Sequence[Sequence[int]] | None = None,
    **options: Any,
) -> np.ndarray[Any, Any] | list[np.ndarray[Any, Any]]:
    """Batch similar lengths within both budgets and scatter back to input order."""
    rows, types = _validate_bucket_inputs(
        sequences, token_type_ids, max_tokens, max_batch_size, self.max_seq_len
    )
    if hasattr(self._lib, "tf_te_reserve") and hasattr(self, "reserve"):
        self.reserve(min(max_tokens, sum(row.size for row in rows)), min(max_batch_size, len(rows)))
    output: list[np.ndarray[Any, Any]] = [np.empty(0, dtype=np.float32)] * len(rows)
    for group in length_buckets([row.size for row in rows], max_tokens, max_batch_size):
        _scatter_bucket(self, group, rows, types, output, options)
    return output if self.pool_mode == HEAD_TOKEN else np.stack(output)


# ---------------------------------------------------------------------------
# CUDA device methods & streaming batch helpers
# ---------------------------------------------------------------------------


def _validate_device_ids(
    torch: Any, input_ids: Any, token_type_ids: Any | None, valid_id_dts: tuple[Any, ...], err_msg: str
) -> None:
    if (
        not isinstance(input_ids, torch.Tensor)
        or not input_ids.is_cuda
        or input_ids.dtype not in valid_id_dts
        or input_ids.ndim != 1
        or not input_ids.is_contiguous()
    ):
        raise ValueError(err_msg)
    if token_type_ids is not None and (
        not isinstance(token_type_ids, torch.Tensor)
        or token_type_ids.device != input_ids.device
        or token_type_ids.dtype not in valid_id_dts
        or token_type_ids.shape != input_ids.shape
        or not token_type_ids.is_contiguous()
    ):
        raise ValueError("token_type_ids must match input_ids")


def _validate_device_cu_and_stream(
    torch: Any, input_ids: Any, cu_seqlens: np.ndarray[Any, Any], stream: Any | None
) -> tuple[np.ndarray[Any, Any], int, Any]:
    cu = np.ascontiguousarray(cu_seqlens, dtype=np.int32)
    tokens = input_ids.numel()
    if cu.ndim != 1 or len(cu) < 2 or cu[0] != 0 or cu[-1] != tokens:
        raise ValueError("cu_seqlens must span the packed input_ids")
    cur_stream = torch.cuda.current_stream(input_ids.device) if stream is None else stream
    if cur_stream.device != input_ids.device:
        raise ValueError("stream must belong to the input tensor's device")
    return cu, tokens, cur_stream


@native_call
def _cuda_vram_mb(self: Any) -> float:
    if not getattr(self, "_handle", None):
        return 0.0
    return float(self._lib.tf_te_get_vram_bytes(self._handle)) / (1024.0 * 1024.0)


def _make_cuda_device_methods(
    torch_module_fn: Callable[[], Any],
    counted_types_fn: Callable[[], int],
    packer_module: str,
    default_cache_dir_fn: Callable[[str], Path],
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | Path,
        cache_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
        lib_path: str | Path | None = None,
        model_class: str | None = None,
    ) -> Any:
        pack_fn = importlib.import_module(packer_module).pack_text_enc_weights
        slug = str(model_id_or_dir).strip("/").replace("/", "__")
        cdir = Path(cache_dir) if cache_dir else default_cache_dir_fn("text_enc")
        tfw = pack_fn(model_id_or_dir, cdir / f"{slug}.tfw", model_class=model_class)
        return cls(tfw, use_cuda_graph=use_cuda_graph, lib_path=lib_path)

    @native_call
    def forward_packed_device(
        self: Any,
        input_ids: Any,
        cu_seqlens: np.ndarray[Any, Any],
        token_type_ids: Any | None = None,
        *,
        stream: Any | None = None,
        l2_normalize: bool | None = None,
    ) -> Any:
        torch = torch_module_fn()
        forward = getattr(self._lib, "tf_te_forward_device", None)
        if forward is None:
            raise RuntimeError("The text_enc library does not support device forward")
        _validate_device_ids(
            torch, input_ids, token_type_ids, (torch.int32,),
            "input_ids must be a contiguous CUDA int32 vector",
        )
        cu, tokens, cur_stream = _validate_device_cu_and_stream(torch, input_ids, cu_seqlens, stream)
        rows = tokens if self.pool_mode == HEAD_TOKEN else len(cu) - 1
        cols = self.num_labels if self.pool_mode >= HEAD_RERANK else self.output_dim
        with torch.cuda.stream(cur_stream):
            output = torch.empty((rows, cols), device=input_ids.device, dtype=torch.float32)
        ms = ctypes.c_double()
        rc = forward(
            self._handle, input_ids.data_ptr(),
            token_type_ids.data_ptr() if token_type_ids is not None else 0,
            cu.ctypes.data_as(_I32P), len(cu) - 1, tokens,
            -1 if l2_normalize is None else int(bool(l2_normalize)),
            output.data_ptr(), cur_stream.cuda_stream, ctypes.byref(ms),
        )
        check_native_rc(rc, self._lib, "tf_te_last_error", "tf_te_forward_device")
        self.last_ms = ms.value
        return output

    @native_call
    def _forward_packed_cuda_fast(
        self: Any, torch: Any, input_ids: Any, cu_ptr: Any, batch: int, tokens: int,
        token_type_ids: Any | None, out_dtype: Any,
    ) -> Any:
        out_f16 = out_dtype == torch.float16
        flags = (
            (1 if out_f16 else 0)
            | (2 if input_ids.dtype == torch.int64 else 0)
            | (4 if (token_type_ids is not None and token_type_ids.dtype == torch.int64) else 0)
        )
        rows = tokens if self.pool_mode == HEAD_TOKEN else batch
        cols = self.num_labels if self.pool_mode >= HEAD_RERANK else self.output_dim
        output = torch.empty((rows, cols), device=input_ids.device, dtype=torch.float16 if out_f16 else torch.float32)
        rc = self._lib.tf_te_forward_device_ex(
            self._handle, input_ids.data_ptr(),
            token_type_ids.data_ptr() if token_type_ids is not None else 0,
            cu_ptr, batch, tokens, 0, flags, output.data_ptr(),
            raw_cuda_stream(torch, input_ids.device), self._ms_ptr,
        )
        check_native_rc(rc, self._lib, "tf_te_last_error", "tf_te_forward_device_ex")
        self.last_ms = self._ms_buf.value
        return output

    def _new_outputs(self: Any, torch: Any, device: Any, key: tuple[Any, ...]) -> tuple[Any, Any | None]:
        batch, length, hidden, half, pool = key[:5]
        dtype = torch.float16 if half else torch.float32
        size: tuple[int, ...] = (
            (batch, length, self.hidden_dim) if hidden
            else (batch, length, self.num_labels) if self.pool_mode == HEAD_TOKEN
            else (batch, self.num_labels)
        )
        output = torch.empty(size, device=device, dtype=dtype)
        return output, torch.empty((batch, self.hidden_dim), device=device, dtype=dtype) if pool else None

    def _rows_flags(torch: Any, input_ids: Any, token_type_ids: Any | None, hidden: bool, half: bool, may_join: bool) -> tuple[int, int]:
        flags = (1 if half else 0) | (2 if input_ids.dtype is torch.int64 else 0) | (8 if hidden else 0) | (16 if may_join else 0)
        if token_type_ids is None:
            return flags, 0
        if token_type_ids.dtype is torch.int64:
            flags |= 4
        return flags, token_type_ids.data_ptr()

    @native_call
    def _forward_rows(
        self: Any, torch: Any, input_ids: Any, token_type_ids: Any | None, mask: Any | None,
        mask_code: tuple[int, int], hidden: bool, half: bool, pool_w: int = 0, pool_b: int = 0,
        may_join: bool = False,
    ) -> tuple[Any, Any | None] | None:
        device, (batch, length) = input_ids.device, input_ids.shape
        flags, types = _rows_flags(torch, input_ids, token_type_ids, hidden, half, may_join)
        stream = raw_cuda_stream(torch, device)
        key = (batch, length, hidden, half, bool(pool_w), stream, torch.is_inference_mode_enabled())
        ahead, self._next_outputs = self._next_outputs, None
        outputs = ahead[1] if ahead is not None and ahead[0] == key else self._new_outputs(torch, device, key)
        output, pooled = outputs
        ROWS_CALL_STRUCT.pack_into(
            self._rows_call, 0, input_ids.data_ptr(), types, 0 if mask is None else mask.data_ptr(), mask_code[1],
            output.data_ptr(), pool_w, pool_b, 0 if pooled is None else pooled.data_ptr(), stream,
            mask_code[0], batch, length, flags, 1 if self.use_cuda_graph else -1, 0,
        )
        rc = self._rows_fn(self._handle, self._rows_ptr, self._ms_ptr)
        if rc == 1:
            return None
        check_native_rc(rc, self._lib, "tf_te_last_error", "tf_te_forward_rows")
        self.last_ms = self._ms_buf.value
        if output.numel() <= _AHEAD_NUMEL:
            self._next_outputs = (key, self._new_outputs(torch, device, key))
        joined = ROWS_CALL_STRUCT.unpack(self._rows_call)[-1]
        return (output.view(-1, self.hidden_dim)[:joined], pooled) if joined else outputs

    def _cuda_ex_flags(torch: Any, out_f16: bool, input_ids: Any, token_type_ids: Any | None) -> int:
        return (
            int(out_f16)
            | (2 * int(input_ids.dtype == torch.int64))
            | (4 * int(token_type_ids is not None and token_type_ids.dtype == torch.int64))
        )

    @native_call
    def _forward_hidden_cuda_fast(
        self: Any, torch: Any, input_ids: Any, cu_ptr: Any, batch: int, seq_len: int,
        token_type_ids: Any | None, k_lens: np.ndarray[Any, Any] | None, out_dtype: Any,
        pool_w: Any | None = None, pool_b: Any | None = None,
    ) -> tuple[Any, Any | None]:
        _kl = np.ascontiguousarray(k_lens, dtype=np.int32) if k_lens is not None else None
        kl_ptr = _kl.ctypes.data_as(_I32P) if _kl is not None else None
        out_f16 = out_dtype == torch.float16
        flags = _cuda_ex_flags(torch, out_f16, input_ids, token_type_ids)
        output = torch.empty((batch, seq_len, self.hidden_dim), device=input_ids.device, dtype=torch.float16 if out_f16 else torch.float32)
        raw_st = raw_cuda_stream(torch, input_ids.device)
        tt_ptr = token_type_ids.data_ptr() if token_type_ids is not None else 0
        common = (self._handle, input_ids.data_ptr(), tt_ptr, cu_ptr, kl_ptr, batch, batch * seq_len, 1 if self.use_cuda_graph else -1, flags, output.data_ptr())
        pooled_out = None
        if self._hidden_pooled_fn is not None and out_f16 and pool_w is not None:
            pooled_out = torch.empty((batch, self.hidden_dim), device=input_ids.device, dtype=torch.float16)
            rc = self._hidden_pooled_fn(*common, pool_w.data_ptr(), pool_b.data_ptr() if pool_b is not None else 0, pooled_out.data_ptr(), raw_st, self._ms_ptr)
        else:
            rc = self._hidden_ex_fn(*common, raw_st, self._ms_ptr)
        check_native_rc(rc, self._lib, "tf_te_last_error", "tf_te_forward_hidden_device")
        self.last_ms = self._ms_buf.value
        return output, pooled_out

    def _alloc_hidden_out(torch: Any, device: Any, shape: tuple[int, int], dtype: Any, stream: Any | None, cur_stream: Any) -> Any:
        if stream is None:
            return torch.empty(shape, device=device, dtype=dtype)
        with torch.cuda.stream(cur_stream):
            return torch.empty(shape, device=device, dtype=dtype)

    def _pack_hidden_device_klens(k_lens: np.ndarray[Any, Any] | None, bsz: int) -> tuple[Any, Any]:
        if k_lens is None:
            return None, None
        kl = np.ascontiguousarray(k_lens, dtype=np.int32)
        if kl.shape != (bsz,):
            raise ValueError("k_lens must have length B")
        return kl, kl.ctypes.data_as(_I32P)

    @native_call
    def forward_hidden_device(
        self: Any, input_ids: Any, cu_seqlens: np.ndarray[Any, Any],
        token_type_ids: Any | None = None, k_lens: np.ndarray[Any, Any] | None = None,
        *, use_cuda_graph: bool | None = None, stream: Any | None = None, out_dtype: Any | None = None,
    ) -> Any:
        torch = torch_module_fn()
        forward_ex = getattr(self._lib, "tf_te_forward_hidden_device_ex", None)
        forward = getattr(self._lib, "tf_te_forward_hidden_device", None)
        if forward is None and forward_ex is None:
            raise RuntimeError("The text_enc library does not support device hidden forward")
        valid_dts = (torch.int32, torch.int64) if forward_ex is not None else (torch.int32,)
        _validate_device_ids(torch, input_ids, token_type_ids, valid_dts, "input_ids must be a contiguous CUDA int32/int64 vector")
        cu, tokens, cur_stream = _validate_device_cu_and_stream(torch, input_ids, cu_seqlens, stream)
        bsz = len(cu) - 1
        _kl, kl_ptr = _pack_hidden_device_klens(k_lens, bsz)
        out_f16 = bool(forward_ex is not None and out_dtype == torch.float16)
        output = _alloc_hidden_out(torch, input_ids.device, (tokens, self.hidden_dim), torch.float16 if out_f16 else torch.float32, stream, cur_stream)
        g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else -1
        ms = ctypes.c_double()
        tt_ptr = token_type_ids.data_ptr() if token_type_ids is not None else 0
        flags = _cuda_ex_flags(torch, out_f16, input_ids, token_type_ids)
        base = (self._handle, input_ids.data_ptr(), tt_ptr, cu.ctypes.data_as(_I32P), kl_ptr, bsz, tokens, g_flag)
        use_ex = forward_ex is not None and (flags != 0 or forward is None)
        rc = (
            forward_ex(*base, flags, output.data_ptr(), cur_stream.cuda_stream, ctypes.byref(ms))
            if use_ex
            else forward(*base, output.data_ptr(), cur_stream.cuda_stream, ctypes.byref(ms))
        )
        check_native_rc(rc, self._lib, "tf_te_last_error", "tf_te_forward_hidden_device")
        self.last_ms = ms.value
        return output

    def _enqueue_stream_group(
        self: Any, torch: Any, stream: Any, group: Sequence[Sequence[Any]], max_length: int | None,
        normalize: bool | None, running: deque[tuple[Any, Any]],
    ) -> None:
        ids, tt, cu = self._tokenize_pack([text for batch in group for text in batch], max_length)
        both = torch.empty((2, len(ids)), dtype=torch.int32, device="cpu", pin_memory=True)
        np.stack((ids, tt), out=both.numpy())
        both = both.to(stream.device, non_blocking=True)
        last = 0
        for batch in group:
            first, last = last, last + len(batch)
            span = slice(int(cu[first]), int(cu[last]))
            rows = self.forward_packed_device(
                both[0, span], cu[first : last + 1] - cu[first], both[1, span], stream=stream, l2_normalize=normalize
            ).to("cpu", non_blocking=True)
            running.append((stream.record_event(), rows))

    def _stream(
        self: Any, batches: Sequence[Sequence[Any]], max_length: int | None, normalize: bool | None
    ) -> Iterator[np.ndarray[Any, Any]]:
        torch = None
        if len(batches) > 1 and hasattr(self._lib, "tf_te_forward_device"):
            with suppress(ImportError):
                torch = torch_module_fn()
        if torch is None or not torch.cuda.is_available():
            for batch in batches:
                ids, tt, cu = self._tokenize_pack(batch, max_length)
                yield self.forward_packed(ids, cu, token_type_ids=tt, l2_normalize=normalize)
            return
        stream, running = torch.cuda.current_stream(0), deque()
        size = max(1, len(batches[0]))
        together = max(1, (_TEXTS_TOGETHER if len(batches) * size > _SHORT_LIST else _TEXTS_TOGETHER // 2) // size)
        for start in range(0, len(batches), together):
            _enqueue_stream_group(self, torch, stream, batches[start : start + together], max_length, normalize, running)
            while len(running) > _PASSES_AHEAD or (running and running[0][0].query()):
                done, rows = running.popleft()
                done.synchronize()
                yield rows.numpy().copy()
        while running:
            done, rows = running.popleft()
            done.synchronize()
            yield rows.numpy().copy()

    def encode(
        self: Any, texts: str | Sequence[str], normalize: bool | None = None,
        max_length: int | None = None, use_cuda_graph: bool | None = None,
        *, meanwhile: Callable[[], None] | None = None,
    ) -> np.ndarray[Any, Any] | list[np.ndarray[Any, Any]]:
        single = isinstance(texts, str)
        items: list[str] = [texts] if single else list(texts)
        ids, tt, cu = self._tokenize_pack(items, max_length=max_length)
        emb = self.forward_packed(ids, cu, token_type_ids=tt, l2_normalize=normalize, use_cuda_graph=use_cuda_graph, meanwhile=meanwhile)
        if self.pool_mode == HEAD_TOKEN:
            rows = np.split(emb, cu[1:-1])
            return rows[0] if single else rows
        return emb[0] if single else emb

    def rerank(
        self: Any, pairs: Sequence[tuple[str, str]], max_length: int | None = None,
        use_cuda_graph: bool | None = None, *, meanwhile: Callable[[], None] | None = None,
    ) -> np.ndarray[Any, Any]:
        ids, tt, cu = self._tokenize_pack(list(pairs), max_length=max_length)
        logits = self.forward_packed(ids, cu, token_type_ids=tt, l2_normalize=False, use_cuda_graph=use_cuda_graph, meanwhile=meanwhile)
        return logits[:, 0] if logits.shape[1] == 1 else logits

    return {
        "from_pretrained": from_pretrained,
        "vram_mb": _cuda_vram_mb,
        "forward_packed": text_enc_forward_packed_cuda,
        "forward_packed_device": forward_packed_device,
        "has_hidden_device_forward": property(lambda self: getattr(self._lib, "tf_te_forward_hidden_device", None) is not None),
        "has_hidden_device_forward_ex": property(lambda self: getattr(self._lib, "tf_te_forward_hidden_device_ex", None) is not None),
        "forward_hidden": text_enc_forward_hidden_cuda,
        "_forward_packed_cuda_fast": _forward_packed_cuda_fast,
        "_new_outputs": _new_outputs,
        "_forward_rows": _forward_rows,
        "_forward_hidden_cuda_fast": _forward_hidden_cuda_fast,
        "forward_hidden_device": forward_hidden_device,
        "forward_padded": text_enc_forward_padded,
        "forward_bucketed": text_enc_forward_bucketed,
        "_tokenize_pack": lambda self, inputs, max_length=None: _tokenize_pack_common(
            self, inputs, max_length,
            missing_msg="Tokenizer not loaded (install `tokenizers` or pass token IDs to forward_packed)",
        ),
        "_token_rows": lambda self, items, limit: _token_rows_common(self, items, limit, counted_types_fn=counted_types_fn),
        "_token_types": _compute_token_types,
        "_stream": _stream,
        "encode_batches": lambda self, batches, *, normalize=None, max_length=None: self._stream(batches, max_length, normalize),
        "rerank_batches": lambda self, batches, *, max_length=None: (logits[:, 0] if logits.shape[1] == 1 else logits for logits in self._stream(batches, max_length, False)),
        "encode": encode,
        "rerank": rerank,
    }


def make_text_enc_metal_methods(
    packer_module: str, default_cache_dir_fn: Callable[[str], Path]
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any], model_id_or_dir: str | Path, cache_dir: str | Path | None = None, layers_per_commit: int = 0
    ) -> Any:
        pack_fn = importlib.import_module(packer_module).pack_text_enc_weights
        slug = str(model_id_or_dir).strip("/").replace("/", "__")
        cdir = Path(cache_dir) if cache_dir else default_cache_dir_fn("text_enc")
        return cls(pack_fn(model_id_or_dir, cdir / f"{slug}.tfw"), layers_per_commit=layers_per_commit)

    @native_call
    def reserve(self: Any, max_tokens: int, max_batch_size: int) -> None:
        limit = np.iinfo(np.int32).max
        if not (isinstance(max_tokens, int) and isinstance(max_batch_size, int) and 0 < max_tokens <= limit and 0 < max_batch_size <= limit):
            raise ValueError("expected positive int32 token and batch capacities")
        if self._lib.tf_te_reserve(self._handle, max_tokens, max_batch_size):
            raise RuntimeError(self._lib.tf_te_last_error().decode())

    @native_call
    def forward_stats(self: Any) -> dict[str, int | float]:
        stats = MetalForwardStats()
        if self._lib.tf_te_get_forward_stats(self._handle, ctypes.byref(stats)):
            raise RuntimeError("Unable to read text encoder forward statistics")
        return {key: getattr(stats, key) for key, *_ in stats._fields_}

    def last_submission_counts(self: Any) -> tuple[int, int]:
        stats = self.forward_stats()
        return int(stats["commits"]), int(stats["waits"])

    def encode(
        self: Any, texts: str | Sequence[str], normalize: bool | None = None,
        max_length: int | None = None, layers_per_commit: int | None = None,
    ) -> np.ndarray[Any, Any] | list[np.ndarray[Any, Any]]:
        single = isinstance(texts, str)
        items: list[str] = [texts] if single else list(texts)
        ids, tt, cu = self._tokenize_pack(items, max_length=max_length)
        emb = self.forward_packed(ids, cu, token_type_ids=tt, l2_normalize=normalize, layers_per_commit=layers_per_commit)
        if self.pool_mode == HEAD_TOKEN:
            rows = np.split(emb, cu[1:-1])
            return rows[0] if single else rows
        return emb[0] if single else emb

    def rerank(
        self: Any, pairs: Sequence[tuple[str, str]], max_length: int | None = None, layers_per_commit: int | None = None
    ) -> np.ndarray[Any, Any]:
        ids, tt, cu = self._tokenize_pack(list(pairs), max_length=max_length)
        logits = self.forward_packed(ids, cu, token_type_ids=tt, l2_normalize=False, layers_per_commit=layers_per_commit)
        return logits[:, 0] if logits.shape[1] == 1 else logits

    return {
        "from_pretrained": from_pretrained,
        "reserve": reserve,
        "forward_stats": forward_stats,
        "last_submission_counts": property(last_submission_counts),
        "output_dim": property(lambda self: self.out_dim),
        "forward_packed": text_enc_forward_packed_metal,
        "forward_hidden": text_enc_forward_hidden_metal,
        "forward_padded": text_enc_forward_padded,
        "forward_bucketed": text_enc_forward_bucketed,
        "_tokenize_pack": _tokenize_pack_common,
        "_token_rows": _token_rows_common,
        "encode": encode,
        "rerank": rerank,
    }


def make_text_enc_cuda_methods(
    torch_module_fn: Callable[[], Any],
    counted_types_fn: Callable[[], int],
    packer_module: str,
    default_cache_dir_fn: Callable[[str], Path],
) -> dict[str, Any]:
    return _make_cuda_device_methods(
        torch_module_fn, counted_types_fn, packer_module, default_cache_dir_fn
    )


# ---------------------------------------------------------------------------
# HF Drop-in validation, mask parsing, output construction & runners
# ---------------------------------------------------------------------------


def _check_rotary_config(model_type: str, config: Any) -> str | None:
    if model_type == "gte":
        rp = getattr(config, "rope_parameters", None) or {}
        if rp.get("rope_type") not in (None, "default", "linear"):
            return "unsupported GTE rope_type"
    if model_type == "nomic_bert" and float(getattr(config, "rotary_emb_fraction", 1.0)) != 1.0:
        return "unsupported NomicBert rotary_emb_fraction"
    return None


def _check_model_type_rules(model_type: str, config: Any) -> str | None:
    if model_type == "distilbert" and getattr(config, "sinusoidal_pos_embds", False):
        return "sinusoidal DistilBERT positions are unsupported"
    if model_type == "mpnet" and int(getattr(config, "relative_attention_num_buckets", 32)) != 32:
        return "unsupported MPNet relative_attention_num_buckets"
    abs_pos_types = ("bert", "electra", "roberta", "xlm-roberta", "camembert")
    if model_type in abs_pos_types and getattr(config, "position_embedding_type", "absolute") != "absolute":
        return "non-absolute position embeddings are unsupported"
    return _check_rotary_config(model_type, config)


def _check_geometry_and_head(model_type: str, task: str, config: Any, native: Any) -> str | None:
    nc = native.config
    hidden = int(getattr(config, "hidden_size", getattr(config, "dim", 0)))
    layers = int(getattr(config, "num_hidden_layers", getattr(config, "n_layers", 0)))
    if model_type == "albert":
        layers *= int(getattr(config, "inner_group_num", 1))
    heads = int(getattr(config, "num_attention_heads", getattr(config, "n_heads", 0)))
    if (hidden, layers, heads) != (int(nc["hidden_dim"]), int(nc["num_layers"]), int(nc["num_heads"])):
        return "model geometry differs from packed weights"
    if task == "seq_cls" and (native.pool_mode != HEAD_RERANK or native.num_labels != int(getattr(config, "num_labels", -1))):
        return "checkpoint lacks a matching sequence classification head"
    if task == "tok_cls" and (native.pool_mode != HEAD_TOKEN or native.num_labels != int(getattr(config, "num_labels", -1))):
        return "checkpoint lacks a matching token classification head"
    return None


def hf_config_mismatch(model_type: str, task: str, config: Any, native: Any) -> str | None:
    if getattr(config, "model_type", None) != model_type:
        return f"expected model_type={model_type}"
    if getattr(config, "is_decoder", False) or getattr(config, "add_cross_attention", False):
        return "decoder or cross-attention config is unsupported"
    return _check_model_type_rules(model_type, config) or _check_geometry_and_head(model_type, task, config, native)


def hf_options_ok(
    config: Any, options: Mapping[str, Any], allow_tt: bool, config_flag_fn: Callable[[Mapping[str, Any], Any, str], Any]
) -> bool:
    if options.keys() - HF_ALLOWED_KWARGS:
        return False
    if not allow_tt and options.get("token_type_ids") is not None:
        return False
    if any(options.get(k) is not None for k in HF_FORBIDDEN_NON_NONE) or options.get("use_cache"):
        return False
    return not any(config_flag_fn(options, config, name) for name in ("output_attentions", "output_hidden_states"))


def mask_sig(mask: Any, *, require_cuda: bool = False) -> tuple[int, tuple[int, ...], tuple[int, ...], Any, int] | None:
    if require_cuda and not getattr(mask, "is_cuda", False):
        return None
    try:
        ver = getattr(mask, "_version", None)
    except RuntimeError:
        return None
    if ver is None:
        return None
    return (int(mask.data_ptr()), tuple(mask.shape), tuple(mask.stride()), mask.dtype, int(ver))


def _mask_cache_matches(torch: Any, cached: Any, attention_mask: Any, sig: Any) -> bool:
    if cached is None or len(cached) < 6 or cached[0]() is not attention_mask or cached[1] != sig or cached[5] is None:
        return False
    with torch.no_grad():
        return bool(torch.equal(attention_mask, cached[5]))


def mask_cache_lookup(
    torch: Any, native: Any | None, attention_mask: Any, *, sig_fn: Callable[[Any], Any] = mask_sig
) -> tuple[Any, tuple[str | None, Any | None, np.ndarray[Any, Any] | None] | None]:
    if native is None:
        return None, None
    sig = sig_fn(attention_mask)
    if sig is None:
        return None, None
    cached = getattr(native, "_last_mask", None)
    if _mask_cache_matches(torch, cached, attention_mask, sig):
        return sig, (cached[2], cached[3], cached[4])
    if cached is not None:
        native._last_mask = None
    return sig, None


def mask_cache_store(
    torch: Any, native: Any | None, sig: Any, attention_mask: Any,
    mask_val: Any | None = None, lens: np.ndarray[Any, Any] | None = None,
) -> tuple[str | None, Any | None, np.ndarray[Any, Any] | None]:
    if native is not None and sig is not None:
        with torch.no_grad():
            snapshot = attention_mask.detach().clone()
        native._last_mask = (weakref.ref(attention_mask), sig, None, mask_val, lens, snapshot)
    return None, mask_val, lens


def _parse_mask_gpu_facts(torch: Any, attention_mask: Any) -> tuple[str | None, Any | None, np.ndarray[Any, Any] | None]:
    if bool((attention_mask == 1).all()):
        return None, None, None
    mask_bool = attention_mask.bool()
    non_binary = ((attention_mask != 0) & (attention_mask != 1)).any()
    gap = (mask_bool[:, 1:] & ~mask_bool[:, :-1]).any()
    facts = torch.cat([torch.stack([non_binary, gap]).long(), mask_bool.sum(dim=1)]).cpu().numpy()
    if facts[0]:
        return "non-binary attention_mask", None, None
    if facts[1]:
        return "non-right-padded attention_mask", None, None
    return None, mask_bool, facts[2:].astype(np.int32)


def _parse_mask_cpu_facts(attention_mask: Any) -> tuple[str | None, Any | None, np.ndarray[Any, Any] | None]:
    arr = attention_mask.detach().cpu().numpy()
    if bool(np.all(arr == 1)):
        return None, None, None
    if bool(np.any((arr != 0) & (arr != 1))):
        return "non-binary attention_mask", None, None
    mask_np = arr.astype(bool, copy=False)
    if bool(np.any(mask_np[:, 1:] & ~mask_np[:, :-1])):
        return "non-right-padded attention_mask", None, None
    return None, mask_np, mask_np.sum(axis=1).astype(np.int32)


def hf_parse_mask(
    torch: Any, input_ids: Any, attention_mask: Any, native: Any | None = None,
    *, sig_fn: Callable[[Any], Any] = mask_sig, gpu_facts: bool = False,
) -> tuple[str | None, Any | None, np.ndarray[Any, Any] | None]:
    if attention_mask is None:
        return None, None, None
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.shape != input_ids.shape
        or attention_mask.device != input_ids.device
    ):
        return "attention_mask shape or device mismatch", None, None
    sig, hit = mask_cache_lookup(torch, native, attention_mask, sig_fn=sig_fn)
    if hit is not None:
        return hit
    err, mask_val, lens = _parse_mask_gpu_facts(torch, attention_mask) if gpu_facts else _parse_mask_cpu_facts(attention_mask)
    if err is not None:
        return err, None, None
    if lens is None or bool(np.all(lens == input_ids.shape[1])):
        return mask_cache_store(torch, native, sig, attention_mask)
    if bool(np.any(lens < 1)):
        return "empty sequence in attention_mask", None, None
    return mask_cache_store(torch, native, sig, attention_mask, mask_val, lens)


def _bad_input_ids(torch: Any, model: Any, input_ids: Any) -> bool:
    return (
        getattr(model, "training", True)
        or torch.is_grad_enabled()
        or not isinstance(input_ids, torch.Tensor)
        or input_ids.ndim != 2
        or not all(input_ids.shape)
        or input_ids.dtype not in (torch.int32, torch.int64)
    )


def _is_compiling(torch: Any) -> bool:
    fn = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(fn) and fn())


def _check_gate_basics(
    dropin: Any, torch: Any, model: Any, native: Any, input_ids: Any, call_args: tuple[Any, ...], first_param: Any
) -> tuple[str | None, Any]:
    if _is_compiling(torch):
        return "torch.compile active", None
    if _bad_input_ids(torch, model, input_ids):
        return refused_context(model, "input_ids dtype, shape or inference context"), None
    dtype = first_param.dtype if first_param is not None else dropin.model_dtype(model)
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return "unsupported model dtype", None
    if call_args:
        return "extra positional arguments", None
    dev = first_param.device if first_param is not None else dropin.model_device(model)
    if input_ids.device != dev:
        return "input_ids device differs from the model", None
    if input_ids.shape[1] > native.max_seq_len:
        return f"sequence length {input_ids.shape[1]} exceeds {native.max_seq_len}", None
    return None, dtype


def _bad_token_types(torch: Any, input_ids: Any, token_type_ids: Any, allow_tt: bool) -> bool:
    if token_type_ids is None:
        return False
    if not allow_tt:
        return True
    return (
        not isinstance(token_type_ids, torch.Tensor)
        or token_type_ids.shape != input_ids.shape
        or token_type_ids.device != input_ids.device
        or token_type_ids.dtype not in (torch.int32, torch.int64)
    )


def hf_s1_reason(
    model_type: str, task: str, native: Any, input_ids: Any, lens: np.ndarray[Any, Any] | None
) -> str | None:
    """Gate dense compute-bound large-batch shapes that fall below stock eager (Spec S1)."""
    if task != "base" or lens is not None or not getattr(input_ids, "is_cuda", False):
        return None
    tokens = int(input_ids.shape[0]) * int(input_ids.shape[1])
    if model_type == "distilbert" and tokens >= 4096:
        return f"dense distilbert M={tokens} delegates to stock eager (S1)"
    if model_type == "bert" and native.hidden_dim >= 1024 and 2048 <= tokens <= 8192:
        return f"dense large bert M={tokens} delegates to stock eager (S1)"
    return None


def hf_short_reason(native: Any, input_ids: Any, dtype: Any) -> str | None:
    """Leave short calls of wide models with few layers, such as DistilBERT, to PyTorch on a Mac.

    On an M3 Pro DistilBERT and DistilRoBERTa without a head took 1.03 to 1.19 times as long as in PyTorch in FP32 up to
    128 tokens, and 1.09 to 1.14 times in FP16 with 8. Longer calls and narrower models such as MiniLM are faster on the
    kernels.
    """
    tokens = int(input_ids.shape[0]) * int(input_ids.shape[1])
    if native.hidden_dim < 768 or native.num_layers > 6 or tokens > (128 if str(dtype) == "torch.float32" else 8):
        return None
    return f"{tokens} tokens in {dtype} take less time in the original"


def hf_gate_common(
    dropin: Any, torch: Any, model: Any, config: Any, native: Any, model_type: str,
    input_ids: Any, attention_mask: Any, token_type_ids: Any, call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any], *, no_token_types: tuple[str, ...],
    parse_mask_fn: Callable[..., tuple[str | None, Any | None, np.ndarray[Any, Any] | None]],
    extra_check_fn: Callable[[np.ndarray[Any, Any] | None], str | None] | None = None,
    first_param: Any = None,
) -> tuple[str | None, Any, Any | None, np.ndarray[Any, Any] | None]:
    err, dtype = _check_gate_basics(dropin, torch, model, native, input_ids, call_args, first_param)
    if err is not None:
        return err, None, None, None
    allow_tt = model_type not in no_token_types
    if not hf_options_ok(config, kwargs, allow_tt, dropin.config_flag):
        return f"text encoder options {sorted(kwargs)}", None, None, None
    if _bad_token_types(torch, input_ids, token_type_ids, allow_tt):
        return "invalid token_type_ids", None, None, None
    mask_err, mask_val, lens = parse_mask_fn(torch, input_ids, attention_mask, native)
    if mask_err is not None or extra_check_fn is None:
        return mask_err, dtype, mask_val, lens
    return extra_check_fn(lens), dtype, mask_val, lens


def base_out_cls(model_type: str, *, plain_output: tuple[str, ...], pooling_types: tuple[str, ...]) -> tuple[Any, bool]:
    outputs = modeling_outputs()
    if model_type in plain_output:
        return outputs.BaseModelOutput, False
    if model_type == "electra":
        return outputs.BaseModelOutputWithPastAndCrossAttentions, False
    if model_type in pooling_types:
        return outputs.BaseModelOutputWithPooling, True
    return outputs.BaseModelOutputWithPoolingAndCrossAttentions, True


def _compute_pooled(model: Any, model_type: str, hidden: Any, pool_fn: Callable[[Any, Any], Any], pooled_pre: Any | None) -> Any:
    if pooled_pre is not None:
        return pooled_pre
    pooler = getattr(model, "pooler", None)
    if pooler is None:
        return None
    if model_type == "albert":
        act = getattr(model, "pooler_activation", None)
        return act(pooler(hidden[:, 0])) if act is not None else None
    return pool_fn(pooler, hidden)


def hf_base_output(
    model: Any, model_type: str, hidden: Any, return_dict: bool,
    *, plain_output: tuple[str, ...], pooling_types: tuple[str, ...],
    pool_fn: Callable[[Any, Any], Any], pooled_pre: Any | None = None,
) -> Any:
    out_cls, has_pooler = base_out_cls(model_type, plain_output=plain_output, pooling_types=pooling_types)
    if not has_pooler:
        return out_cls(last_hidden_state=hidden) if return_dict else (hidden,)
    pooled = _compute_pooled(model, model_type, hidden, pool_fn, pooled_pre)
    return out_cls(last_hidden_state=hidden, pooler_output=pooled) if return_dict else (hidden, pooled)


def _fast_pooler(torch: Any, pooler: Any, hidden: Any) -> Any:
    dense, act = getattr(pooler, "dense", None), getattr(pooler, "activation", None)
    if (
        dense is not None
        and type(act).__name__ == "Tanh"
        and not getattr(pooler, "_forward_hooks", None)
        and not getattr(pooler, "_forward_pre_hooks", None)
        and not getattr(dense, "_forward_hooks", None)
        and not getattr(dense, "_forward_pre_hooks", None)
    ):
        if dense.bias is not None:
            return torch.addmm(dense.bias, hidden[:, 0], dense.weight.t()).tanh_()
        return torch.mm(hidden[:, 0], dense.weight.t()).tanh_()
    return pooler(hidden)


def _valid_fp16_linear(torch: Any, mod: Any, dim: int | None = None) -> tuple[Any | None, Any | None]:
    w, b = getattr(mod, "weight", None), getattr(mod, "bias", None)
    bad_w = w is None or not w.is_cuda or w.dtype != torch.float16 or not w.is_contiguous() or (dim is not None and tuple(w.shape) != (dim, dim))
    bad_b = b is not None and (not b.is_cuda or b.dtype != torch.float16 or not b.is_contiguous() or (dim is not None and tuple(b.shape) != (dim,)))
    return (None, None) if (bad_w or bad_b) else (w, b)


def _fast_pooler_linear(model: Any, model_type: str) -> Any | None:
    if model_type in (*PLAIN_OUTPUT_CUDA, "electra"):
        return None
    pooler = getattr(model, "pooler", None)
    if pooler is None:
        return None
    if model_type == "albert":
        return pooler if type(getattr(model, "pooler_activation", None)).__name__ == "Tanh" else None
    dense = getattr(pooler, "dense", None)
    return dense if (dense is not None and type(getattr(pooler, "activation", None)).__name__ == "Tanh") else None


def _live_tanh_pooler_tensors(torch: Any, model: Any, model_type: str, batch: int, dtype: Any) -> tuple[Any | None, Any | None]:
    if batch > 8 or dtype != torch.float16 or model_type in (*PLAIN_OUTPUT_CUDA, "electra"):
        return None, None
    pooler = getattr(model, "pooler", None)
    if pooler is None or getattr(pooler, "_forward_hooks", None) or getattr(pooler, "_forward_pre_hooks", None):
        return None, None
    if model_type == "albert":
        act = getattr(model, "pooler_activation", None)
        if type(act).__name__ != "Tanh" or getattr(act, "_forward_hooks", None) or getattr(act, "_forward_pre_hooks", None):
            return None, None
        return _valid_fp16_linear(torch, pooler)
    dense = getattr(pooler, "dense", None)
    if dense is None or type(getattr(pooler, "activation", None)).__name__ != "Tanh" or getattr(dense, "_forward_hooks", None) or getattr(dense, "_forward_pre_hooks", None):
        return None, None
    return _valid_fp16_linear(torch, dense)


def _fast_pool_pair(torch: Any, pool_linear: Any, hidden_dim: int, cache: list[Any]) -> tuple[int, int]:
    if cache:
        pw, pb, pw_ptr, pb_ptr = cache
        if pool_linear.weight is pw and pool_linear.bias is pb and pw.data_ptr() == pw_ptr and (pb is None or pb.data_ptr() == pb_ptr):
            return pw_ptr, pb_ptr
        cache.clear()
    pw, pb = _valid_fp16_linear(torch, pool_linear, hidden_dim)
    if pw is None:
        return 0, 0
    cache[:] = [pw, pb, pw.data_ptr(), pb.data_ptr() if pb is not None else 0]
    return cache[2], cache[3]


def run_hidden_host(
    native: Any, torch: Any, input_ids: Any, token_type_ids: Any, k_lens: np.ndarray[Any, Any] | None, dtype: Any
) -> Any:
    bsz, seq_len = input_ids.shape
    cu = uniform_cu(bsz, seq_len)
    ids_np = np.ascontiguousarray(input_ids.detach().cpu().numpy(), dtype=np.int32).reshape(-1)
    tt_np = np.ascontiguousarray(token_type_ids.detach().cpu().numpy(), dtype=np.int32).reshape(-1) if token_type_ids is not None else None
    out_np = native.forward_hidden(ids_np, cu, tt_np, k_lens=k_lens)
    return torch.as_tensor(out_np.reshape(bsz, seq_len, native.hidden_dim), device=input_ids.device, dtype=dtype)


def _flat_ids_for_device(torch: Any, tensor: Any | None, can_i64: bool) -> Any | None:
    if tensor is None:
        return None
    return tensor.contiguous().view(-1) if can_i64 else tensor.to(dtype=torch.int32).contiguous().view(-1)


def _contiguous_opt(tensor: Any | None) -> Any | None:
    if tensor is None:
        return None
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def run_hidden_cuda(
    native: Any, torch: Any, input_ids: Any, token_type_ids: Any, k_lens: np.ndarray[Any, Any] | None,
    dtype: Any, *, pool_w: Any | None = None, pool_b: Any | None = None,
) -> tuple[Any, Any | None]:
    bsz, seq_len = input_ids.shape
    cu, cu_ptr = uniform_cu_pair(bsz, seq_len)
    if not (input_ids.is_cuda and native.has_hidden_device_forward):
        return run_hidden_host(native, torch, input_ids, token_type_ids, k_lens, dtype), None
    can_i64 = getattr(native, "has_hidden_device_forward_ex", False) is True
    if can_i64 and hasattr(native, "_forward_hidden_cuda_fast"):
        shaped, pooled = native._forward_hidden_cuda_fast(
            torch, _contiguous_opt(input_ids), cu_ptr, bsz, seq_len, _contiguous_opt(token_type_ids),
            k_lens, dtype, pool_w=pool_w, pool_b=pool_b,
        )
        return (shaped if shaped.dtype == dtype else shaped.to(dtype=dtype)), pooled
    out = native.forward_hidden_device(
        _flat_ids_for_device(torch, input_ids, can_i64), cu, _flat_ids_for_device(torch, token_type_ids, can_i64),
        k_lens=k_lens, out_dtype=dtype,
    ).view(bsz, seq_len, native.hidden_dim)
    return (out if out.dtype == dtype else out.to(dtype=dtype)), None


def run_seq_cls_host(
    native: Any, torch: Any, input_ids: Any, token_type_ids: Any,
    mask_np: np.ndarray[Any, Any] | None, lens: np.ndarray[Any, Any] | None, dtype: Any,
) -> Any:
    bsz, seq_len = input_ids.shape
    ids_full = input_ids.detach().cpu().numpy()
    tt_full = token_type_ids.detach().cpu().numpy() if token_type_ids is not None else None
    if mask_np is not None and lens is not None:
        ids_np = np.ascontiguousarray(ids_full[mask_np], dtype=np.int32)
        tt_np = np.ascontiguousarray(tt_full[mask_np], dtype=np.int32) if tt_full is not None else None
        cu = np.concatenate(([0], np.cumsum(lens, dtype=np.int64))).astype(np.int32)
    else:
        ids_np = np.ascontiguousarray(ids_full, dtype=np.int32).reshape(-1)
        tt_np = np.ascontiguousarray(tt_full, dtype=np.int32).reshape(-1) if tt_full is not None else None
        cu = uniform_cu(bsz, seq_len)
    return torch.as_tensor(native.forward_packed(ids_np, cu, tt_np, l2_normalize=False), device=input_ids.device, dtype=dtype)


def _select_seq_cls_inputs(
    input_ids: Any, token_type_ids: Any, mask_bool: Any | None, lens: np.ndarray[Any, Any] | None
) -> tuple[Any, Any, np.ndarray[Any, Any], Any, int]:
    bsz, seq_len = input_ids.shape
    if mask_bool is not None and lens is not None:
        ids_sel = input_ids[mask_bool]
        tt_sel = token_type_ids[mask_bool] if token_type_ids is not None else None
        cu = np.concatenate(([0], np.cumsum(lens, dtype=np.int64))).astype(np.int32)
        return ids_sel, tt_sel, cu, cu.ctypes.data_as(_I32P), int(cu[-1])
    cu, cu_ptr = uniform_cu_pair(bsz, seq_len)
    return _contiguous_opt(input_ids), _contiguous_opt(token_type_ids), cu, cu_ptr, bsz * seq_len


def run_seq_cls_cuda(
    native: Any, torch: Any, input_ids: Any, token_type_ids: Any,
    mask_bool: Any | None, lens: np.ndarray[Any, Any] | None, dtype: Any,
) -> Any:
    bsz = input_ids.shape[0]
    ids_sel, tt_sel, cu, cu_ptr, tokens = _select_seq_cls_inputs(input_ids, token_type_ids, mask_bool, lens)
    if input_ids.is_cuda:
        if getattr(native._lib, "tf_te_forward_device_ex", None) is not None and hasattr(native, "_forward_packed_cuda_fast"):
            logits = native._forward_packed_cuda_fast(
                torch, _contiguous_opt(ids_sel), cu_ptr, bsz, tokens, _contiguous_opt(tt_sel), dtype
            )
            return logits if logits.dtype == dtype else logits.to(dtype=dtype)
        ids_dev = ids_sel.reshape(-1).to(dtype=torch.int32).contiguous()
        tt_dev = tt_sel.reshape(-1).to(dtype=torch.int32).contiguous() if tt_sel is not None else None
        return native.forward_packed_device(ids_dev, cu, tt_dev, l2_normalize=False).to(dtype=dtype)
    ids_np = np.ascontiguousarray(ids_sel.detach().cpu().numpy(), dtype=np.int32).reshape(-1)
    tt_np = np.ascontiguousarray(tt_sel.detach().cpu().numpy(), dtype=np.int32).reshape(-1) if tt_sel is not None else None
    return torch.as_tensor(native.forward_packed(ids_np, cu, tt_np, l2_normalize=False), device=input_ids.device, dtype=dtype)


def hf_output_common(
    native: Any, torch: Any, model: Any, model_type: str, task: str,
    input_ids: Any, token_type_ids: Any, mask_val: Any | None, lens: np.ndarray[Any, Any] | None,
    dtype: Any, return_dict: bool, *,
    run_base_fn: Callable[..., Any], run_hidden_fn: Callable[..., Any],
    run_seq_cls_fn: Callable[..., Any], modernbert_head: bool = False,
) -> Any:
    outputs = modeling_outputs()
    if task == "base":
        return run_base_fn(native, torch, model, model_type, input_ids, token_type_ids, lens, dtype, return_dict)
    if task == "seq_cls":
        logits = run_seq_cls_fn(native, torch, input_ids, token_type_ids, mask_val, lens, dtype)
        return outputs.SequenceClassifierOutput(logits=logits) if return_dict else (logits,)
    if task == "words":
        hidden = run_hidden_fn(native, torch, input_ids, token_type_ids, lens, dtype)
        logits = _fill_mask.head_of(model).scores(hidden)
        return outputs.MaskedLMOutput(logits=logits) if return_dict else (logits,)
    if lens is not None:
        hidden = run_hidden_fn(native, torch, input_ids, token_type_ids, lens, dtype)
        proj = model.head(hidden) if (modernbert_head and model_type == "modernbert") else hidden
        logits = model.classifier(proj)
    else:
        bsz, seq_len = input_ids.shape
        logits = run_seq_cls_fn(native, torch, input_ids, token_type_ids, None, None, dtype).view(bsz, seq_len, native.num_labels)
    return outputs.TokenClassifierOutput(logits=logits) if return_dict else (logits,)


def _run_base_cuda(
    native: Any, torch: Any, model: Any, model_type: str, input_ids: Any, token_type_ids: Any,
    lens: np.ndarray[Any, Any] | None, dtype: Any, return_dict: bool,
) -> Any:
    pw, pb = _live_tanh_pooler_tensors(torch, model, model_type, int(input_ids.shape[0]), dtype)
    hidden, pooled_pre = run_hidden_cuda(native, torch, input_ids, token_type_ids, lens, dtype, pool_w=pw, pool_b=pb)
    return hf_base_output(
        model, model_type, hidden, return_dict,
        plain_output=PLAIN_OUTPUT_CUDA, pooling_types=POOLING_TYPES_CUDA,
        pool_fn=lambda pooler, h: _fast_pooler(torch, pooler, h), pooled_pre=pooled_pre,
    )


def _run_base_metal(
    native: Any, torch: Any, model: Any, model_type: str, input_ids: Any, token_type_ids: Any,
    lens: np.ndarray[Any, Any] | None, dtype: Any, return_dict: bool,
) -> Any:
    hidden = run_hidden_host(native, torch, input_ids, token_type_ids, lens, dtype)
    return hf_base_output(
        model, model_type, hidden, return_dict,
        plain_output=PLAIN_OUTPUT_METAL, pooling_types=POOLING_TYPES_METAL,
        pool_fn=lambda pooler, h: pooler(h),
    )


class HFTextRunner:
    """Shared fallback, fast-path, and fill-mask coordinator for CUDA & Metal HF text encoders."""

    def __init__(
        self,
        dropin: Any,
        patches: Any,
        torch: Any,
        model: Any,
        config: Any,
        native: Any,
        packed: PackedModel,
        model_type: str,
        task: str,
        record: dict[str, Any],
        *,
        cuda: bool,
        parse_mask_fn: Callable[..., tuple[str | None, Any | None, np.ndarray[Any, Any] | None]],
    ) -> None:
        self.dropin, self.patches, self.torch = dropin, patches, torch
        self.model, self.config, self.native, self.packed = model, config, native, packed
        self.model_type, self.task, self.record, self.cuda = model_type, task, record, cuda
        self.parse_mask_fn = parse_mask_fn
        self.original = model.forward
        self.no_tt = NO_TOKEN_TYPES_CUDA if cuda else NO_TOKEN_TYPES_METAL
        self.allow_tt = model_type not in self.no_tt
        self.drops_tt = drops_token_types(model_type, self.original)
        self.only_dict = task == "base" and getattr(model, "pooler", False) is None
        self.first_param: Any = (
            next(model.parameters(), None)
            if (hasattr(model, "parameters") and dropin.model_dtype(model) is not None and dropin.model_device(model) is not None)
            else None
        )
        self.where = f"text_enc {model_type}.{task}"
        self.head = _fill_mask.head_of(model) if task == "words" else None
        self.use_fast = cuda and self.first_param is not None and getattr(native, "_rows_fn", None) is not None
        self.is_base = task == "base"
        self.wants_hidden = self.is_base or self.head is not None
        if cuda:
            self._init_cuda_fast_fields()

    def _init_cuda_fast_fields(self) -> None:
        torch = self.torch
        if self.is_base:
            self.out_cls, self.has_pooler = base_out_cls(
                self.model_type, plain_output=PLAIN_OUTPUT_CUDA, pooling_types=POOLING_TYPES_CUDA
            )
        else:
            kinds = modeling_outputs()
            self.out_cls = {"seq_cls": kinds.SequenceClassifierOutput, "tok_cls": kinds.TokenClassifierOutput, "words": kinds.MaskedLMOutput}[self.task]
            self.has_pooler = False
        self.pool_linear = _fast_pooler_linear(self.model, self.model_type) if self.has_pooler else None
        self.max_seq = self.native.max_seq_len
        self.need_s1 = self.is_base and (self.model_type == "distilbert" or (self.model_type == "bert" and self.native.hidden_dim >= 1024))
        self.valid_dts = (torch.float32, torch.float16, torch.bfloat16)
        self.valid_id_dts = (torch.int32, torch.int64)
        self.is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        self.mask_codes = mask_codes(torch)
        self.quick_options = {"token_type_ids", "return_dict"} if self.allow_tt else {"return_dict"}
        self.pool_cache: list[Any] = []
        self.plain_config = not any(self.dropin.config_flag({}, self.config, n) for n in ("output_attentions", "output_hidden_states"))
        self.config_return_dict = self.dropin.return_model_output(self.config, {})

    def _fast_context_ok(self, input_ids: Any) -> bool:
        torch = self.torch
        if (
            (callable(self.is_compiling) and self.is_compiling())
            or not runs_now()
            or self.model.training
            or torch.is_grad_enabled()
            or type(input_ids) is not torch.Tensor
            or input_ids.ndim != 2
            or not input_ids.is_cuda
            or input_ids.dtype not in self.valid_id_dts
            or input_ids.device != self.first_param.device
        ):
            return False
        shape = input_ids.shape
        return (
            self.first_param.dtype in self.valid_dts
            and 0 < shape[1] <= self.max_seq
            and shape[0] > 0
            and not (self.need_s1 and hf_s1_reason(self.model_type, self.task, self.native, input_ids, None) is not None)
        )

    def _prep_aux(self, input_ids: Any, attention_mask: Any, tt: Any) -> tuple[Any, Any, tuple[int, int]] | None:
        torch, shape = self.torch, input_ids.shape
        if tt is not None:
            if type(tt) is not torch.Tensor or tt.shape != shape or tt.device != input_ids.device or tt.dtype not in self.valid_id_dts:
                return None
            if not tt.is_contiguous():
                tt = tt.contiguous()
        code = (0, 0)
        if attention_mask is not None:
            if type(attention_mask) is not torch.Tensor or attention_mask.shape != shape or attention_mask.device != input_ids.device or attention_mask.dtype not in self.mask_codes:
                return None
            code = self.mask_codes[attention_mask.dtype]
            if not attention_mask.is_contiguous():
                attention_mask = attention_mask.contiguous()
        return attention_mask, tt, code

    def run_kernels(self, input_ids: Any, attention_mask: Any, tt: Any, dt: Any, may_join: bool = False) -> tuple[Any, Any | None] | None:
        if not self._fast_context_ok(input_ids):
            return None
        try:
            aux = self._prep_aux(input_ids, attention_mask, tt)
            if aux is None or not self.packed.unchanged(self.model):
                return None
            attention_mask, tt, code = aux
            if not input_ids.is_contiguous():
                input_ids = input_ids.contiguous()
            half = dt is self.torch.float16
            pool_w = pool_b = 0
            if self.pool_linear is not None and half and input_ids.shape[0] <= 8:
                pool_w, pool_b = _fast_pool_pair(self.torch, self.pool_linear, self.native.hidden_dim, self.pool_cache)
            started = self.native._forward_rows(
                self.torch, input_ids, tt, attention_mask, code, self.wants_hidden, half, pool_w, pool_b, may_join
            )
        except Exception as exc:
            self.pool_cache.clear()
            self.dropin.accelerator_failed(self.record, exc, self.where)
        if started is None:
            return None
        if not self.packed.unchanged(self.model):
            self.pool_cache.clear()
            self.dropin.accelerator_failed(
                self.record, RuntimeError("layers, config, or weights changed during native execution"), self.where
            )
        result, pooled = started
        return (result if result.dtype is dt else result.to(dtype=dt)), pooled

    def run_fast(self, input_ids: Any, attention_mask: Any, tt: Any, return_dict: Any) -> Any | None:
        started = self.run_kernels(input_ids, attention_mask, tt, self.first_param.dtype)
        if started is None:
            return None
        result, pooled = started
        as_class = self.config_return_dict if return_dict is None else bool(return_dict)
        if self.head is not None:
            try:
                result = self.head.scores(result)
            except Exception as exc:
                self.dropin.accelerator_failed(self.record, exc, self.where)
        if not self.is_base:
            out = self.out_cls(logits=result) if as_class else (result,)
        elif self.has_pooler and pooled is not None:
            out = self.out_cls(last_hidden_state=result, pooler_output=pooled) if as_class else (result, pooled)
        else:
            out = hf_base_output(
                self.model, self.model_type, result, as_class,
                plain_output=PLAIN_OUTPUT_CUDA, pooling_types=POOLING_TYPES_CUDA,
                pool_fn=lambda pooler, h: _fast_pooler(self.torch, pooler, h),
            )
        self.dropin.count_accelerated(self.record)
        return out

    def _run_output(
        self, torch: Any, input_ids: Any, tt: Any, mask_val: Any, lens: Any, dtype: Any, return_dict: bool
    ) -> Any:
        if self.cuda:
            return hf_output_common(
                self.native, torch, self.model, self.model_type, self.task, input_ids, tt, mask_val, lens, dtype, return_dict,
                run_base_fn=_run_base_cuda, run_hidden_fn=lambda *a: run_hidden_cuda(*a)[0],
                run_seq_cls_fn=run_seq_cls_cuda, modernbert_head=True,
            )
        return hf_output_common(
            self.native, torch, self.model, self.model_type, self.task, input_ids, tt, mask_val, lens, dtype, return_dict,
            run_base_fn=_run_base_metal, run_hidden_fn=run_hidden_host,
            run_seq_cls_fn=run_seq_cls_host, modernbert_head=False,
        )

    def _try_cuda_fast(self, input_ids: Any, attention_mask: Any, call_args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
        if not (
            self.use_fast
            and self.plain_config
            and not call_args
            and (not kwargs or kwargs.keys() <= self.quick_options or hf_options_ok(self.config, kwargs, self.allow_tt, self.dropin.config_flag))
        ):
            return None
        return self.run_fast(input_ids, attention_mask, kwargs.get("token_type_ids"), kwargs.get("return_dict"))

    def _extract_tt(self, call_args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str | None, Any, tuple[Any, ...]]:
        if self.cuda and self.allow_tt and call_args and "token_type_ids" in kwargs:
            return "duplicate token_type_ids argument", None, call_args
        tt = kwargs.get("token_type_ids")
        if self.allow_tt and call_args and (self.cuda or tt is None):
            return None, call_args[0], call_args[1:]
        return None, tt, call_args

    def _pop_unused_tt(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.drops_tt and "token_type_ids" in kwargs:
            return {"token_type_ids": kwargs.pop("token_type_ids")}
        return {}

    def forward(self, input_ids: Any = None, attention_mask: Any = None, *call_args: Any, **kwargs: Any) -> Any:
        torch = self.torch if self.cuda else self.dropin.torch_module()
        raw_call_args = call_args
        unused = self._pop_unused_tt(kwargs)
        if self.only_dict and not self.dropin.return_model_output(self.config, kwargs):
            return self.dropin.delegate(
                self.record, self.original, "a tuple from a model without a pooler",
                input_ids, attention_mask, *raw_call_args, **kwargs, **unused,
            )
        if self.cuda and (fast_out := self._try_cuda_fast(input_ids, attention_mask, call_args, kwargs)) is not None:
            return fast_out
        dup_err, tt, call_args = self._extract_tt(call_args, kwargs)
        if dup_err is not None:
            return self.dropin.delegate(
                self.record, self.original, dup_err, input_ids, attention_mask, *raw_call_args, **kwargs, **unused
            )
        extra = (
            (lambda lens: hf_s1_reason(self.model_type, self.task, self.native, input_ids, lens))
            if self.cuda
            else (lambda lens: hf_short_reason(self.native, input_ids, self.dropin.model_dtype(self.model)))
        )
        reason, dtype, mask_val, lens = hf_gate_common(
            self.dropin, torch, self.model, self.config, self.native, self.model_type,
            input_ids, attention_mask, tt, call_args, kwargs,
            no_token_types=self.no_tt, parse_mask_fn=self.parse_mask_fn, extra_check_fn=extra, first_param=self.first_param,
        )
        if reason is None and not self.packed.unchanged(self.model):
            reason = "layers or weights changed after loading"
        if reason is not None:
            return self.dropin.delegate(
                self.record, self.original, reason, input_ids, attention_mask, *raw_call_args, **kwargs, **unused
            )
        return self.dropin.run_accelerated(
            self.record, self.where, self._run_output, torch, input_ids, tt, mask_val, lens, dtype,
            self.dropin.return_model_output(self.config, kwargs),
        )

    def run_masked_cuda(
        self, input_ids: Any, tt: Any, attention_mask: Any, finish: Callable[[Any], Any], may_join: bool = False
    ) -> Any | None:
        if not self.plain_config or (tt is not None and not self.allow_tt and not self.drops_tt):
            return None
        started = self.run_kernels(input_ids, attention_mask, tt if self.allow_tt else None, self.torch.float32, may_join)
        return None if started is None else self.dropin.run_accelerated(self.record, self.where, finish, started[0])

    def run_masked_metal(
        self, ids: Any, tt: Any, mask: Any, finish: Callable[[Any], Any], rows: Any
    ) -> Any | None:
        batch, length = ids.shape
        tt = None if self.drops_tt else tt
        lens = np.full(batch, length) if mask is None else mask.sum(axis=1)
        if mask is not None and (not lens.all() or not np.array_equal(mask, np.arange(length) < lens[:, None])):
            return None
        if (
            length > self.native.max_seq_len
            or self.model.training
            or not hf_options_ok(self.config, {"token_type_ids": tt}, self.allow_tt, self.dropin.config_flag)
            or not self.packed.unchanged(self.model)
        ):
            return None

        def call() -> Any:
            text = slice(None) if mask is None else mask.reshape(-1).astype(bool)
            types = None if tt is None else tt.reshape(-1)[text]
            starts = np.concatenate(([0], np.cumsum(lens)))
            return finish(self.native.forward_hidden(ids.reshape(-1)[text], starts, types, rows=rows))

        return self.dropin.run_accelerated(self.record, self.where, call)

    def here(self) -> bool:
        hooks = self.model._forward_hooks or self.model._forward_pre_hooks
        routed = type(vars(self.model).get("forward")) is self.dropin._InstanceRoute and self.patches.state(self.model) is not None
        return routed and not hooks and bool(self.record.get("active"))


def make_hf_setup(
    *,
    dropin: Any,
    patches: Any,
    encoder_cls: type[Any],
    model_type: str,
    task: str,
    cache_dir: str | Path | None,
    cuda: bool,
    parse_mask_fn: Callable[..., tuple[str | None, Any | None, np.ndarray[Any, Any] | None]],
    config_mismatch_fn: Callable[[str, str, Any, Any], str | None] = hf_config_mismatch,
    require_cap: Callable[[str], None] | None = None,
    module_globals: dict[str, Any] | None = None,
) -> Any:
    def setup(
        model: Any, ref: Any, args: tuple[Any, ...], options: dict[str, Any], record: dict[str, Any]
    ) -> Any:
        if require_cap is not None:
            require_cap("text_enc")
        dropin.load_options(args, options, *dropin.HF_LOAD_OPTIONS, "attn_implementation", "add_pooling_layer")
        config = getattr(model, "config", None)
        if task == "seq_cls" and (refusal := score_refusal(dropin._BACKEND, model)):
            raise ValueError(refusal)
        source = dropin.pretrained_reference(ref, model, options)
        load_kw: dict[str, Any] = {"cache_dir": cache_dir}
        if cuda:
            load_kw["model_class"] = type(model).__name__ if task in ("tok_cls", "seq_cls") else None
        native = encoder_cls.from_pretrained(source, **load_kw)
        mismatch = config_mismatch_fn(model_type, task, config, native)
        if mismatch is not None:
            native.close()
            raise ValueError(mismatch)
        torch = dropin.torch_module()
        if module_globals is not None:
            module_globals["torch"] = torch
        weights = None
        if (folder := Path(source)).is_dir():
            weights = partial(PackedWeights(model, native, folder, task != "base", dropin._BACKEND), model)
        runner = HFTextRunner(
            dropin, patches, torch, model, config, native,
            PackedModel(torch, model, same_values=weights),
            model_type, task, record, cuda=cuda, parse_mask_fn=parse_mask_fn,
        )
        if cuda and runner.head is not None and runner.use_fast:
            native.fill_mask = _fill_mask.Route(
                runner.run_masked_cuda, runner.head, runner.first_param, runner.here, may_join=True
            )
        elif not cuda and task == "words" and runner.first_param is not None:
            native.fill_mask = _fill_mask.Route(
                runner.run_masked_metal, _fill_mask.head_of(model), runner.first_param, runner.here, on_host=True
            )

        @wraps(runner.original)
        def forward(*f_args: Any, **f_kwargs: Any) -> Any:
            return runner.forward(*f_args, **f_kwargs)

        return native, {"forward": forward}

    return setup


def install_text_enc(
    patches: Any,
    dropin: Any,
    from_pretrained: Callable[..., Any],
    variants: tuple[Any, ...],
    hf_targets: tuple[tuple[str, str, str], ...],
    hf_setup_fn: Callable[[str, str, str | Path | None], Any],
    *,
    extra_targets: tuple[Any, ...] = (),
    cache_dir: str | Path | None = None,
) -> bool:
    adapter = TextAdapter(patches, dropin, from_pretrained, HEAD_TOKEN, variants)
    st_ok = adapter.install(cache_dir)
    hf_ok = patches.install(
        *(
            (
                "transformers",
                cls,
                "from_pretrained",
                patches.loader(hf_setup_fn(model_type, task, cache_dir)),
            )
            for cls, model_type, task in hf_targets
        ),
        *_fill_mask.targets(),
        *extra_targets,
        cache_dir=cache_dir,
    )
    return bool(st_ok or hf_ok)
