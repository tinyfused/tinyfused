# SPDX-License-Identifier: MIT
"""High-throughput production helpers for TinyFused CUDA engines.

Provides three composable, zero-duplication levers:
  1. Token-budget unpadded micro-batching (`pack_token_budget`, `encode_text_throughput`)
     for variable-length text encoders (`forward_packed` / `cu_seqlens`).
  2. Multi-stream concurrent engine pooling (`CudaEnginePool`) for overlapping PCIe H2D
     with compute and saturating SMs on latency-bound B=1 models (TTS, VAD, ASR).
  3. Double-buffered host RGB uint8 vision batching (`encode_vision_rgb_u8_pool`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Condition, local
from typing import Any, Generic, TypeVar

import numpy as np  # type: ignore[import-not-found]

T = TypeVar("T")
R = TypeVar("R")

# Matches tf_text_enc_engine.cpp's semi-log CUDA Graph bucket ladder (up to 65536 tokens).
TEXT_GRAPH_TOKEN_BUCKETS: tuple[int, ...] = (
    16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384,
    512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144,
    8192, 10240, 12288, 16384, 20480, 24576, 32768, 40960, 49152, 65536,
)


@dataclass(frozen=True)
class TokenBudgetBatch:
    """One unpadded variable-length micro-batch ready for `forward_packed`."""

    packed_ids: Any
    cu_seqlens: Any
    orig_indices: Any
    total_tokens: int


def _token_ids(sequence: Sequence[int] | Any) -> Any:
    ids = np.asarray(sequence)
    if ids.size == 0:
        raise ValueError("All token sequences must be non-empty")
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError(f"Token IDs must be a 1-D integer sequence, got shape {ids.shape} of {ids.dtype}")
    limits = np.iinfo(np.int32)
    if ids.min() < limits.min or ids.max() > limits.max:
        raise ValueError("Token IDs must fit in int32")
    return ids.astype(np.int32)


def _one_row_per_input(rows: Any, inputs: int) -> Any:
    out = np.asarray(rows, dtype=np.float32)
    if out.ndim == 0 or out.shape[0] != inputs:
        raise RuntimeError(f"The engine returned shape {out.shape} for {inputs} inputs")
    return out


def _ffd_bins(
    order: Any, lengths: Any, max_tokens: int, max_batch: int
) -> tuple[list[list[int]], list[int]]:
    """First-fit-decreasing bin packing bounded by `(max_tokens, max_batch)`."""
    bins: list[list[int]] = []
    bin_tokens: list[int] = []
    for idx_np in order:
        idx = int(idx_np)
        seq_len = int(lengths[idx])
        target = next(
            (
                bi
                for bi in range(len(bins))
                if len(bins[bi]) < max_batch and bin_tokens[bi] + seq_len <= max_tokens
            ),
            -1,
        )
        if target >= 0:
            bins[target].append(idx)
            bin_tokens[target] += seq_len
        else:
            bins.append([idx])
            bin_tokens.append(seq_len)
    return bins, bin_tokens


def _build_token_batch(
    arrays: list[Any], bin_idxs: list[int], total: int
) -> TokenBudgetBatch:
    cu = np.empty(len(bin_idxs) + 1, dtype=np.int32)
    cu[0] = 0
    parts = []
    cursor = 0
    for pos, orig_i in enumerate(bin_idxs):
        arr = arrays[orig_i]
        parts.append(arr)
        cursor += int(arr.size)
        cu[pos + 1] = cursor
    return TokenBudgetBatch(
        packed_ids=np.concatenate(parts) if len(parts) > 1 else parts[0].copy(),
        cu_seqlens=cu,
        orig_indices=np.asarray(bin_idxs, dtype=np.int64),
        total_tokens=int(total),
    )


def pack_token_budget(
    sequences: Sequence[Sequence[int] | Any],
    *,
    max_tokens: int = 16384,
    max_batch: int = 256,
) -> list[TokenBudgetBatch]:
    """Pack variable-length token ID sequences into unpadded token-budget micro-batches.

    Sequences are sorted by descending length and greedily binned so each micro-batch
    stays within `(max_tokens, max_batch)` with zero padding tokens. A sequence longer than
    `max_tokens` cannot be split and raises `ValueError`.
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if max_batch <= 0:
        raise ValueError(f"max_batch must be positive, got {max_batch}")
    if not sequences:
        return []

    arrays = [_token_ids(seq) for seq in sequences]
    lengths = np.array([int(a.size) for a in arrays], dtype=np.int64)
    if lengths.max() > max_tokens:
        raise ValueError(f"A sequence of {lengths.max()} tokens exceeds max_tokens={max_tokens}")

    # Sort descending by length (stable) so long tails pair tightly with short sequences.
    order = np.argsort(-lengths, kind="stable")
    bins, bin_tokens = _ffd_bins(order, lengths, max_tokens, max_batch)
    return [
        _build_token_batch(arrays, bin_idxs, tot)
        for bin_idxs, tot in zip(bins, bin_tokens)
    ]


def encode_text_throughput(
    engine: Any,
    sequences: Sequence[Sequence[int] | Any],
    *,
    max_tokens: int = 16384,
    max_batch: int = 256,
    l2_normalize: bool | None = None,
) -> Any:
    """Encode variable-length token sequences via unpadded token-budget micro-batches.

    Returns an array of shape `(len(sequences), D)` in the exact input order.
    """
    n = len(sequences)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)

    batches = pack_token_budget(sequences, max_tokens=max_tokens, max_batch=max_batch)
    out: Any = None
    for batch in batches:
        kwargs: dict[str, Any] = {}
        if l2_normalize is not None:
            kwargs["l2_normalize"] = l2_normalize
        emb = _one_row_per_input(
            engine.forward_packed(batch.packed_ids, batch.cu_seqlens, **kwargs),
            len(batch.orig_indices),
        )
        if out is None:
            out = np.empty((n, *emb.shape[1:]), dtype=emb.dtype)
        out[batch.orig_indices] = emb
    return out


class CudaEnginePool(Generic[T]):
    """Thread-safe pool of independent bare-CUDA engine instances on separate streams.

    Because every TinyFused CUDA engine owns its own non-blocking `cudaStream_t` and
    releases the Python GIL inside native C++ calls, running 2-4 workers concurrently
    both overlaps PCIe H2D/D2H with compute and increases aggregate GPU utilization on
    latency-bound B=1 models (e.g., TTS, VAD, ASR, online serving).
    """

    def __init__(self, factory: Callable[[], T], num_workers: int = 2) -> None:
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        self._workers: list[T] = []
        self._idle: list[T] = []
        self._changed = Condition()  # guards _workers, _idle and _closed
        self._closed = False
        self._thread = local()
        self._executor = ThreadPoolExecutor(max_workers=num_workers)
        try:
            for _ in range(num_workers):
                self._workers.append(factory())
                self._idle.append(self._workers[-1])
        except BaseException:
            self.close()
            raise

    @property
    def num_workers(self) -> int:
        return len(self._workers)

    def run(self, fn: Callable[[T], R]) -> R:
        """Call `fn` with an engine that nobody else uses meanwhile."""
        self._refuse_nested("run")
        with self._changed:
            self._changed.wait_for(lambda: self._closed or self._idle)
            if self._closed:
                raise RuntimeError("CudaEnginePool is closed")
            eng = self._idle.pop(0)
        self._thread.leased = True
        try:
            return fn(eng)
        finally:
            self._thread.leased = False
            with self._changed:
                self._idle.append(eng)
                self._changed.notify_all()

    def _refuse_nested(self, call: str) -> None:
        # The thread would wait for the engine that it holds itself.
        if getattr(self._thread, "leased", False):
            raise RuntimeError(f"{call}() called from a function that already holds an engine of this pool")

    def map(self, fn: Callable[[T, Any], R], items: Sequence[Any]) -> list[R]:
        """Execute `fn(engine, item)` concurrently across pool streams, preserving order."""
        if self._closed:
            raise RuntimeError("CudaEnginePool is closed")
        if not items:
            return []
        def _task(item: Any) -> R:
            return self.run(lambda e: fn(e, item))

        futures = [self._executor.submit(_task, item) for item in items]
        return [f.result() for f in futures]

    def close(self) -> None:
        """Finish the accepted work, then close every engine."""
        self._refuse_nested("close")
        self._executor.shutdown(wait=True)
        with self._changed:
            self._closed = True
            self._changed.notify_all()
            self._changed.wait_for(lambda: len(self._idle) == len(self._workers))
            workers = self._workers
            self._workers, self._idle = [], []
        for eng in workers:
            close_fn = getattr(eng, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> CudaEnginePool[T]:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def encode_vision_rgb_u8_pool(
    pool: CudaEnginePool[Any],
    images_rgb_u8: Any,
    *,
    batch_size: int = 64,
    l2_normalize: bool = True,
) -> Any:
    """Encode a batch of NHWC uint8 RGB images with overlapped multi-stream H2D + compute."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    arr = np.ascontiguousarray(images_rgb_u8)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected NHWC uint8 RGB array (N, H, W, 3), got shape {arr.shape} of {arr.dtype}")
    n = int(arr.shape[0])
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)

    chunks = [arr[i : i + batch_size] for i in range(0, n, batch_size)]
    outs = pool.map(
        lambda eng, chunk: _one_row_per_input(
            eng.forward_rgb_u8(chunk, l2_normalize=l2_normalize), len(chunk)
        ),
        chunks,
    )
    return np.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
