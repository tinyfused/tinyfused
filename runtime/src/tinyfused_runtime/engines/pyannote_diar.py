# SPDX-License-Identifier: MIT
"""Shared pyannote speaker diarization ctypes, Stage 3 host pipeline, and engine helpers."""

from __future__ import annotations

import ctypes
import json
import math
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    bind_signatures,
    decode_last_error,
    make_cached_loader,
    native_call,
)

_LIB_NAME = "pyannote_diar"
_STAGE_OUTPUT = 0
_STAGE_FEATURES = 1
_STAGE_LSTM = 2


class PyannoteDiarInfo(ctypes.Structure):
    """Mirror of ``struct PyannoteDiarInfo``."""

    _fields_ = [
        ("family", ctypes.c_int32),
        ("sample_rate", ctypes.c_int32),
        ("chunk_samples", ctypes.c_int32),
        ("num_frames", ctypes.c_int32),
        ("num_classes", ctypes.c_int32),
        ("num_speakers", ctypes.c_int32),
        ("max_speakers_per_frame", ctypes.c_int32),
        ("lstm_layers", ctypes.c_int32),
        ("lstm_kreg", ctypes.c_int32),
        ("embed_dim", ctypes.c_int32),
        ("min_num_samples", ctypes.c_int32),
        ("feat_dim", ctypes.c_int32),
        ("has_half", ctypes.c_int32),
    ]


def follows_streams(lib: Any) -> bool:
    return hasattr(lib, "tf_pd_segment_f32_ex") and hasattr(lib, "tf_pd_embed_f32_ex")


def configure_pd_lib(lib: ctypes.CDLL, *, is_cuda: bool) -> None:
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)
    c_int = ctypes.c_int
    vp = ctypes.c_void_p
    embed_args: list[Any] = [vp, f32p, c_int, c_int, f32p, c_int, c_int, c_int, c_int]
    if is_cuda:
        embed_args.append(c_int)
    embed_args.extend([f32p, f64p])
    sigs: dict[str, tuple[list[Any], Any]] = {
        "last_error": ([], ctypes.c_char_p),
        "create": (
            [ctypes.c_char_p, ctypes.c_char_p, c_int]
            if is_cuda
            else [ctypes.c_char_p, ctypes.c_char_p],
            vp,
        ),
        "destroy": ([vp], None),
        "get_info": ([vp, ctypes.POINTER(PyannoteDiarInfo)], c_int),
        "num_frames": ([vp, c_int], c_int),
        "segment_f32": ([vp, f32p, c_int, c_int, c_int, c_int, f32p, f64p], c_int),
        "embed_f32": (embed_args, c_int),
    }
    if is_cuda:
        sigs["audit_kernels"] = ([vp, ctypes.c_char_p, c_int], c_int)
    bind_signatures(lib, "tf_pd", sigs)
    if is_cuda and follows_streams(lib):
        for name in ("tf_pd_segment_f32", "tf_pd_embed_f32"):
            call = getattr(lib, f"{name}_ex")
            call.argtypes = [*getattr(lib, name).argtypes, ctypes.c_longlong]
            call.restype = c_int


load_pd_lib = make_cached_loader(_LIB_NAME)


def last_error(lib: ctypes.CDLL) -> str:
    return decode_last_error(lib, "tf_pd_last_error", "unknown native error")


def load_pyannote_meta(engine: Any, sidecar_path: pathlib.Path) -> None:
    """Read sidecar JSON metadata and verify the packed pyannote family."""
    meta: dict[str, Any] = json.loads(sidecar_path.read_text(encoding="utf-8"))
    engine.config = dict(meta.get("config", {}))
    engine.model_id = str(meta.get("model_id", engine.tfw_path.stem))
    if engine.config.get("family") != engine._family_name:
        raise ValueError(
            f"{engine.tfw_path} holds family {engine.config.get('family')!r}, expected {engine._family_name!r}"
        )


def finish_pyannote_init(engine: Any, handle: Any) -> None:
    """Validate created native handle and populate ``PyannoteDiarInfo`` fields."""
    if not handle:
        raise RuntimeError(f"tf_pd_create failed: {last_error(engine._lib)}")
    engine._handle = int(handle)
    info = PyannoteDiarInfo()
    if (
        engine._lib.tf_pd_get_info(engine._handle, ctypes.byref(info)) != 0
        or info.family != engine._family
    ):
        engine.close()
        raise RuntimeError(f"tf_pd_get_info failed: {last_error(engine._lib)}")
    engine.info = info
    engine.sample_rate = int(info.sample_rate)
    engine.last_ms = 0.0


@native_call
def pd_num_frames(self: Any, num_samples: int) -> int:
    """Output frames for an ``num_samples`` input (segmentation frames or fbank frames)."""
    frames = int(self._lib.tf_pd_num_frames(self._handle, int(num_samples)))
    if frames < 1:
        raise ValueError(f"{num_samples} samples is too short for {self._family_name}")
    return frames


def seg_call(self: Any, waveforms: Any) -> Any:
    """Powerset log-probabilities ``[B, frames, num_classes]`` for waveforms ``[B, N]``."""
    return self._run(waveforms, _STAGE_OUTPUT, self.num_classes)


def seg_sincnet(self: Any, waveforms: Any) -> Any:
    """SincNet features ``[B, frames, 60]`` (stage tap)."""
    width = int(self.config["conv_channels"])
    return self._run(waveforms, _STAGE_FEATURES, int(self.info.feat_dim))[..., :width]


def seg_lstm(self: Any, waveforms: Any) -> Any:
    """BiLSTM output ``[B, frames, 256]`` (stage tap)."""
    return self._run(waveforms, _STAGE_LSTM, 2 * int(self.config["lstm_hidden"]))


def seg_multilabel(self: Any, waveforms: Any) -> Any:
    """Hard multilabel speaker activity ``[B, frames, num_speakers]``."""
    return powerset_to_multilabel(self(waveforms), self.powerset_mapping)


class PyannoteDiarizationBase:
    """Stage 1 + Stage 2 on GPU, Stage 3 in NumPy: audio in, speaker turns out."""

    def __init__(
        self,
        segmentation: Any,
        embedding: Any,
        params: DiarizationParams | None = None,
    ) -> None:
        self.segmentation = segmentation
        self.embedding = embedding
        self.params = params or DiarizationParams()
        self.geometry = SegmentationGeometry.from_config(segmentation.config)

    def __call__(
        self,
        waveform: Any,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[tuple[float, float, int]]:
        """Diarize one 16 kHz mono waveform into ``(start_s, end_s, speaker_id)`` turns."""
        return diarize(
            waveform,
            self.segmentation.multilabel,
            self.embedding,
            self.geometry,
            self.params,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

    def close(self) -> None:
        self.segmentation.close()
        self.embedding.close()


# ============================================================================
# Stage 3 (pure NumPy host pipeline)
# ============================================================================
@dataclass(frozen=True)
class DiarizationParams:
    """speaker-diarization-3.1 hyper-parameters (pipeline config.yaml defaults)."""

    clustering_threshold: float = 0.7045654963945799
    min_cluster_size: int = 12
    exclude_overlap: bool = True
    min_active_ratio: float = 0.2
    step_ratio: float = 0.1
    batch_size: int = 32
    embedding_min_samples: int = 400


@dataclass(frozen=True)
class SegmentationGeometry:
    """Chunking and frame timing of the segmentation model."""

    sample_rate: int
    chunk_samples: int
    frames_per_chunk: int
    frame_step_s: float
    frame_duration_s: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> SegmentationGeometry:
        """Derive the receptive field from the packed SincNet layout (991 / 270 samples)."""
        size, jump = int(cfg["sinc_kernel"]), int(cfg["sinc_stride"])
        pool, conv_k = int(cfg["pool"]), int(cfg["conv_kernel"])
        size, jump = size + (pool - 1) * jump, jump * pool
        for _ in range(2):
            size += (conv_k - 1) * jump
            size, jump = size + (pool - 1) * jump, jump * pool
        rate, chunk = int(cfg["sample_rate"]), int(cfg["chunk_samples"])
        frames = (
            (chunk - int(cfg["sinc_kernel"])) // int(cfg["sinc_stride"]) + 1
        ) // pool
        for _ in range(2):
            frames = (frames - conv_k + 1) // pool
        return cls(rate, chunk, frames, jump / rate, size / rate)


def chunk_waveform(waveform: Any, chunk_samples: int, step_samples: int) -> Any:
    """pyannote Inference.slide chunks ``[C, chunk_samples]``; the last one is zero-padded."""
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    total = int(wav.shape[0])
    full = (total - chunk_samples) // step_samples + 1 if total >= chunk_samples else 0
    has_last = total < chunk_samples or (total - chunk_samples) % step_samples > 0
    chunks = np.zeros((full + int(has_last), chunk_samples), dtype=np.float32)
    for c in range(full):
        chunks[c] = wav[c * step_samples : c * step_samples + chunk_samples]
    if has_last:
        tail = wav[full * step_samples :]
        chunks[full, : tail.shape[0]] = tail
    return chunks


def powerset_to_multilabel(log_probs: Any, mapping: Any) -> Any:
    """Hard powerset decoding: one-hot(argmax) @ mapping -> ``[..., num_speakers]``."""
    mapping = np.asarray(mapping, dtype=np.float32)
    return mapping[np.argmax(np.asarray(log_probs), axis=-1)]


def _closest_frame(t: float, start: float, duration: float, step: float) -> int:
    return int(np.rint((t - start - 0.5 * duration) / step))


def aggregate_chunks(
    scores: Any,
    chunk_step_s: float,
    chunk_duration_s: float,
    geo: SegmentationGeometry,
    skip_average: bool,
) -> Any:
    """pyannote Inference.aggregate (no hamming, no warm-up, missing = 0) -> ``[frames, K]``."""
    num_chunks, per_chunk, num_classes = scores.shape
    dur, step = geo.frame_duration_s, geo.frame_step_s
    end = 0.0 + chunk_duration_s + (num_chunks - 1) * chunk_step_s + 0.5 * dur
    num_frames = _closest_frame(end, 0.0, dur, step) + 1
    out = np.zeros((num_frames, num_classes), dtype=np.float32)
    count = np.zeros((num_frames, num_classes), dtype=np.float32)
    seen = np.zeros((num_frames, num_classes), dtype=np.float32)
    for c in range(num_chunks):
        score = np.array(scores[c], dtype=np.float64)
        mask = 1 - np.isnan(score)
        np.nan_to_num(score, copy=False, nan=0.0)
        first = _closest_frame(0.0 + c * chunk_step_s + 0.5 * dur, 0.0, dur, step)
        out[first : first + per_chunk] += score * mask
        count[first : first + per_chunk] += mask
        seen[first : first + per_chunk] = np.maximum(
            seen[first : first + per_chunk], mask
        )
    average = out if skip_average else out / np.maximum(count, 1e-12)
    average[seen == 0.0] = 0.0
    return average


def speaker_count(
    binary: Any, chunk_step_s: float, chunk_duration_s: float, geo: SegmentationGeometry
) -> Any:
    """Instantaneous number of speakers per output frame ``[frames]`` (uint8)."""
    summed = np.sum(binary, axis=-1, keepdims=True)
    return np.rint(
        aggregate_chunks(summed, chunk_step_s, chunk_duration_s, geo, False)[:, 0]
    ).astype(np.uint8)


def embedding_masks(
    binary: Any, exclude_overlap: bool, geo: SegmentationGeometry, min_samples: int
) -> Any:
    """Per (chunk, speaker) pooling weights ``[C, S, F]`` as pyannote get_embeddings builds them."""
    masks = np.nan_to_num(np.transpose(binary, (0, 2, 1)), nan=0.0).astype(np.float32)
    if not exclude_overlap:
        return masks
    frames = binary.shape[1]
    min_frames = math.ceil(frames * min_samples / geo.chunk_samples)
    clean = masks * (np.sum(binary, axis=2) < 2)[:, None, :].astype(np.float32)
    use_clean = np.sum(clean, axis=2, keepdims=True) > min_frames
    return np.where(use_clean, clean, masks).astype(np.float32)


def _pairwise_euclidean(x: Any) -> Any:
    n = x.shape[0]
    dist = np.empty((n, n), dtype=np.float64)
    for i0 in range(0, n, 16):
        diff = x[i0 : i0 + 16, None, :] - x[None, :, :]
        dist[i0 : i0 + 16] = np.sqrt(np.sum(diff * diff, axis=-1))
    return dist


def centroid_linkage(x: Any) -> Any:
    """scipy.cluster.hierarchy.linkage(x, 'centroid', 'euclidean') -> ``[n-1, 4]``."""
    n = int(x.shape[0])
    dist = _pairwise_euclidean(np.asarray(x, dtype=np.float64))
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    dist[~upper] = np.inf
    size = np.ones(n, dtype=np.int64)
    cid = np.arange(n)
    row_min = dist.min(axis=1)
    row_arg = dist.argmin(axis=1)
    merges = np.zeros((n - 1, 4), dtype=np.float64)
    for k in range(n - 1):
        x_i = int(np.argmin(row_min))
        y_i = int(row_arg[x_i])
        d_xy = float(row_min[x_i])
        nx, ny = int(size[x_i]), int(size[y_i])
        lo, hi = sorted((int(cid[x_i]), int(cid[y_i])))
        merges[k] = (lo, hi, d_xy, nx + ny)
        alive = size > 0
        alive[[x_i, y_i]] = False
        z = np.nonzero(alive)[0]
        d_xz = np.where(z < x_i, dist[z, x_i], dist[x_i, z])
        d_yz = np.where(z < y_i, dist[z, y_i], dist[y_i, z])
        nz = nx + ny
        with np.errstate(invalid="ignore"):
            new = np.sqrt(
                ((nx * d_xz * d_xz) + (ny * d_yz * d_yz) - (nx * ny * d_xy * d_xy) / nz)
                / nz
            )
        lower, higher = z[z < y_i], z[z > y_i]
        dist[lower, y_i] = new[z < y_i]
        dist[y_i, higher] = new[z > y_i]
        dist[x_i, :] = np.inf
        dist[:, x_i] = np.inf
        size[x_i], size[y_i], cid[y_i] = 0, nz, n + k
        row_min[x_i] = np.inf
        stale = np.nonzero((size > 0) & ((row_arg == x_i) | (row_arg == y_i)))[0]
        for r in [int(v) for v in stale] + [y_i]:
            if r < n - 1 and size[r] > 0:
                row_arg[r] = int(np.argmin(dist[r]))
                row_min[r] = dist[r, row_arg[r]]
        better = lower[dist[lower, y_i] < row_min[lower]]
        row_min[better] = dist[better, y_i]
        row_arg[better] = y_i
        row_min[n - 1] = np.inf
    return merges


def _subtree_max_distances(merges: Any, n: int) -> Any:
    max_dist = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 1):
        best = merges[i, 2]
        for child in (int(merges[i, 0]), int(merges[i, 1])):
            if child >= n:
                best = max(best, max_dist[child - n])
        max_dist[i] = best
    return max_dist


def _label_leaves(
    leaves: tuple[int, int], n: int, leader: int, n_cluster: int, labels: Any
) -> int:
    for leaf in leaves:
        if leaf < n:
            if leader == -1:
                n_cluster += 1
            labels[leaf] = n_cluster
    return n_cluster


def _next_unvisited_child(left: int, right: int, n: int, visited: Any) -> int:
    for child in (left, right):
        if child >= n and not visited[child]:
            return child
    return -1


def fcluster_distance(merges: Any, threshold: float) -> Any:
    """scipy fcluster(Z, t, criterion='distance') (1-based labels, scipy label order)."""
    n = int(merges.shape[0]) + 1
    max_dist = _subtree_max_distances(merges, n)
    labels = np.zeros(n, dtype=np.int64)
    visited = np.zeros(2 * n - 1, dtype=bool)
    stack = [2 * n - 2]
    n_cluster, leader = 0, -1
    while stack:
        root = stack[-1] - n
        left, right = int(merges[root, 0]), int(merges[root, 1])
        if leader == -1 and max_dist[root] <= threshold:
            leader, n_cluster = root, n_cluster + 1
        next_child = _next_unvisited_child(left, right, n, visited)
        if next_child != -1:
            visited[next_child] = True
            stack.append(next_child)
            continue
        n_cluster = _label_leaves((left, right), n, leader, n_cluster, labels)
        if leader == root:
            leader = -1
        stack.pop()
    return labels


def _cosine_cdist(a: Any, b: Any) -> Any:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1.0 - (a @ b.T) / (na * nb.T)


def _large_clusters(clusters: Any, min_size: int) -> tuple[Any, Any, Any]:
    unique, counts = np.unique(clusters, return_counts=True)
    return unique, counts, unique[counts >= min_size]


def _tune_cluster_count(
    merges: Any,
    threshold: float,
    min_size: int,
    num_clusters: int,
    num: int,
) -> tuple[Any, Any, Any, Any]:
    by_index = merges.copy()
    by_index[:, 2] = np.arange(num - 1)
    best_iteration, best_large = num - 1, 1
    clusters = np.zeros(num, dtype=np.int64)
    unique, counts, large = _large_clusters(clusters, min_size)
    for iteration in np.argsort(np.abs(merges[:, 2] - threshold)):
        if by_index[iteration, 3] < min_size:
            continue
        clusters = fcluster_distance(by_index, float(iteration)) - 1
        unique, counts, large = _large_clusters(clusters, min_size)
        if abs(len(large) - num_clusters) < abs(best_large - num_clusters):
            best_iteration, best_large = int(iteration), len(large)
        if len(large) == num_clusters:
            break
    if best_large != num_clusters:
        clusters = fcluster_distance(by_index, float(best_iteration)) - 1
        unique, counts, large = _large_clusters(clusters, min_size)
    return clusters, unique, counts, large


def _reassign_small_clusters(
    emb: Any, clusters: Any, unique: Any, counts: Any, large: Any, min_size: int
) -> Any:
    if len(large) == 0:
        clusters[:] = 0
        return clusters
    small = unique[counts < min_size]
    if len(small) == 0:
        return clusters
    large_centroids = np.vstack([np.mean(emb[clusters == k], axis=0) for k in large])
    small_centroids = np.vstack([np.mean(emb[clusters == k], axis=0) for k in small])
    nearest = np.argmin(_cosine_cdist(large_centroids, small_centroids), axis=0)
    for small_k, large_k in enumerate(nearest):
        clusters[clusters == small[small_k]] = large[large_k]
    return np.unique(clusters, return_inverse=True)[1]


def agglomerative_clusters(
    embeddings: Any,
    threshold: float,
    min_cluster_size: int,
    min_clusters: int,
    max_clusters: int,
    num_clusters: int | None,
) -> Any:
    """pyannote AgglomerativeClustering.cluster (centroid, cosine) -> 0-based labels."""
    num = int(embeddings.shape[0])
    min_size = min(min_cluster_size, max(1, round(0.1 * num)))
    if num == 1:
        return np.zeros((1,), dtype=np.int64)
    emb = np.asarray(embeddings, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True)
    merges = centroid_linkage(emb)
    clusters = fcluster_distance(merges, threshold) - 1
    unique, counts, large = _large_clusters(clusters, min_size)
    if len(large) < min_clusters:
        num_clusters = min_clusters
    elif len(large) > max_clusters:
        num_clusters = max_clusters
    if num_clusters is not None and len(large) != num_clusters:
        clusters, unique, counts, large = _tune_cluster_count(
            merges, threshold, min_size, num_clusters, num
        )
    return _reassign_small_clusters(emb, clusters, unique, counts, large, min_size)


def cluster_embeddings(
    embeddings: Any,
    binary: Any,
    params: DiarizationParams,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> Any:
    """pyannote BaseClustering.__call__ -> hard clusters ``[C, S]`` (int)."""
    num_chunks, frames, num_local = binary.shape
    single = np.sum(binary, axis=2, keepdims=True) == 1
    clean_frames = np.sum(binary * single, axis=1)
    active = clean_frames >= params.min_active_ratio * frames
    valid = ~np.any(np.isnan(embeddings), axis=2)
    chunk_idx, spk_idx = np.where(active * valid)
    train = embeddings[chunk_idx, spk_idx]
    count = int(train.shape[0])
    min_c = max(1, min(count, num_speakers or min_speakers or 1))
    max_c = max(1, min(count, num_speakers or max_speakers or count))
    if min_c > max_c:
        raise ValueError(
            f"min_speakers ({min_c}) must not exceed max_speakers ({max_c})"
        )
    want = min_c if min_c == max_c else num_speakers
    if max_c < 2:
        return np.zeros((num_chunks, num_local), dtype=np.int64)
    labels = agglomerative_clusters(
        train, params.clustering_threshold, params.min_cluster_size, min_c, max_c, want
    )
    num_clusters = int(np.max(labels)) + 1
    centroids = np.vstack(
        [np.mean(train[labels == k], axis=0) for k in range(num_clusters)]
    )
    soft = 2.0 - _cosine_cdist(
        embeddings.reshape(num_chunks * num_local, -1), centroids
    )
    return np.argmax(soft, axis=1).reshape(num_chunks, num_local).astype(np.int64)


def reconstruct(
    binary: Any,
    hard_clusters: Any,
    count: Any,
    chunk_step_s: float,
    chunk_duration_s: float,
    geo: SegmentationGeometry,
) -> Any:
    """Clustered overlap-add + top-``count`` selection -> discrete diarization ``[frames, K]``."""
    num_chunks, frames, _ = binary.shape
    num_clusters = int(np.max(hard_clusters)) + 1
    clustered = np.full((num_chunks, frames, num_clusters), np.nan)
    for c in range(num_chunks):
        for k in np.unique(hard_clusters[c]):
            if k == -2:
                continue
            clustered[c, :, k] = np.max(binary[c][:, hard_clusters[c] == k], axis=1)
    activations = aggregate_chunks(clustered, chunk_step_s, chunk_duration_s, geo, True)
    max_count = int(np.max(count)) if count.size else 0
    if activations.shape[1] < max_count:
        activations = np.pad(
            activations, ((0, 0), (0, max_count - activations.shape[1]))
        )
    order = np.argsort(-activations, axis=-1)
    out = np.zeros_like(activations)
    for t in range(min(activations.shape[0], count.shape[0])):
        out[t, order[t, : int(count[t])]] = 1.0
    return out


def _speaker_turns(
    scores: Any, middles: list[float], speaker: int
) -> list[tuple[float, float, int]]:
    turns: list[tuple[float, float, int]] = []
    start, active = middles[0], bool(scores[0] > 0.5)
    for t, y in zip(middles[1:], scores[1:]):
        if active and y < 0.5:
            turns.append((start, t, speaker))
            start, active = t, False
        elif not active and y > 0.5:
            start, active = t, True
    if active:
        turns.append((start, middles[-1], speaker))
    return turns


def binarize_turns(
    discrete: Any, geo: SegmentationGeometry
) -> list[tuple[float, float, int]]:
    """pyannote Binarize(onset=offset=0.5) at frame middles -> sorted ``(start_s, end_s, speaker)``."""
    frames, speakers = discrete.shape
    if frames == 0:
        return []
    middles = [
        i * geo.frame_step_s + 0.5 * geo.frame_duration_s for i in range(frames)
    ]
    turns: list[tuple[float, float, int]] = []
    for k in range(speakers):
        turns.extend(_speaker_turns(discrete[:, k], middles, k))
    labels = sorted({k for _, _, k in turns})
    rename = {k: i for i, k in enumerate(labels)}
    return sorted((s, e, rename[k]) for s, e, k in turns)


def diarize(
    waveform: Any,
    segment_multilabel: Callable[[Any], Any],
    embed: Callable[[Any, Any], Any],
    geo: SegmentationGeometry,
    params: DiarizationParams,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[tuple[float, float, int]]:
    """Full pipeline over one waveform; neural stages are injected callables."""
    step = round(params.step_ratio * geo.chunk_samples)
    chunk_s = geo.chunk_samples / geo.sample_rate
    step_s = step / geo.sample_rate
    chunks = chunk_waveform(waveform, geo.chunk_samples, step)
    binary = np.concatenate(
        [
            segment_multilabel(chunks[i : i + params.batch_size])
            for i in range(0, len(chunks), params.batch_size)
        ]
    ).astype(np.float32)
    count = speaker_count(binary, step_s, chunk_s, geo)
    if count.size == 0 or int(np.max(count)) == 0:
        return []
    masks = embedding_masks(
        binary, params.exclude_overlap, geo, params.embedding_min_samples
    )
    embeddings = np.concatenate(
        [
            embed(chunks[i : i + params.batch_size], masks[i : i + params.batch_size])
            for i in range(0, len(chunks), params.batch_size)
        ]
    )
    hard = cluster_embeddings(
        embeddings, binary, params, num_speakers, min_speakers, max_speakers
    )
    cap = num_speakers or max_speakers
    if cap is not None:
        count = np.minimum(count, cap)
    hard[np.sum(binary, axis=1) == 0] = -2
    return binarize_turns(reconstruct(binary, hard, count, step_s, chunk_s, geo), geo)


def waveform_batch(waveforms: Any, contiguous_fn: Callable[[Any], Any]) -> Any:
    """Normalize ``[N]``, ``[B, N]``, or ``[B, 1, N]`` waveforms into contiguous ``[B, N]``."""
    arr = contiguous_fn(waveforms)
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = contiguous_fn(arr[:, 0])
    if arr.ndim == 1:
        arr = arr[None]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(
            f"Expected waveforms [B, N] (or [B, 1, N]), got shape {np.shape(waveforms)}"
        )
    return arr


def validate_embed_weights(
    weights: Any, batch: int, contiguous_fn: Callable[[Any], Any]
) -> tuple[Any, int, int]:
    """Validate optional ``[B, S, F]`` or ``[B, F]`` speaker weights for WeSpeaker."""
    if weights is None:
        return None, 0, 0
    mask = contiguous_fn(weights)
    if mask.ndim == 2:
        mask = mask[:, None, :]
    if mask.ndim != 3 or mask.shape[0] != batch or mask.shape[1] < 1 or mask.shape[2] < 1:
        raise ValueError(
            f"Expected weights [B, S, F] or [B, F] with B={batch}, got {np.shape(weights)}"
        )
    mask = contiguous_fn(mask)
    return mask, int(mask.shape[1]), int(mask.shape[2])


def init_segmentation_attrs(eng: Any) -> None:
    """Populate common PyanNet attributes from ``eng.info`` and ``eng.config``."""
    eng.chunk_samples = int(eng.info.chunk_samples)
    eng.num_classes = int(eng.info.num_classes)
    eng.num_speakers = int(eng.info.num_speakers)
    eng.powerset_mapping = np.asarray(eng.config["powerset_mapping"], dtype=np.float32)


def pack_pyannote_model(
    pack_fn: Callable[..., Any],
    default_cache_dir_fn: Callable[[str], pathlib.Path],
    model: str | pathlib.Path,
    cache_dir: str | pathlib.Path | None,
    force: bool,
) -> pathlib.Path:
    """Pack a pyannote model into ``cache_dir`` (or default cache dir) and return its ``.tfw`` path."""
    slug = str(model).strip("/").replace("/", "__")
    cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn(_LIB_NAME)
    return pathlib.Path(pack_fn(model, cdir / f"{slug}.tfw", force=force))

