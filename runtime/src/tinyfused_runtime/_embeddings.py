# SPDX-License-Identifier: MIT
"""One batch per kernel. The adapter owns shapes, batching and postprocessing."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

if TYPE_CHECKING:
    import numpy as np  # type: ignore[import-not-found]
    from numpy.typing import NDArray  # type: ignore[import-not-found]


class Encoder(Protocol):
    """The sentence head of a native text encoder."""

    default_l2_norm: bool

    @property
    def output_dim(self) -> int: ...

    tokenizer: Any
    pool_mode: int
    num_labels: int

    def encode(
        self, texts: Sequence[str], *, normalize: bool, max_length: int | None
    ) -> object: ...


E = TypeVar("E", bound=Encoder)
_Consumer = TypeVar("_Consumer", bound=Encoder, contravariant=True)


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """The full-width forward requested from a kernel."""

    texts: tuple[str, ...]
    max_length: int | None
    normalize: bool
    # For an encoder with ``runs_meanwhile``: it calls this once while its pass runs.
    meanwhile: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True)
class EmbeddingVariant(Generic[_Consumer]):
    """Matching may inspect the request but must never start execution."""

    name: str
    supports: Callable[[_Consumer, EmbeddingBatch], bool]
    run: Callable[[_Consumer, EmbeddingBatch], NDArray[np.float32]]


def _native(encoder: Encoder, batch: EmbeddingBatch) -> NDArray[np.float32]:
    import numpy as np

    more: dict[str, Any] = {} if batch.meanwhile is None else {"meanwhile": batch.meanwhile}
    result = encoder.encode(
        batch.texts, normalize=batch.normalize, max_length=batch.max_length, **more
    )
    if not isinstance(result, np.ndarray):
        raise TypeError("expected sentence embeddings")
    return result


NATIVE: EmbeddingVariant[Encoder] = EmbeddingVariant("native", lambda *_: True, _native)


def select_embedding(
    variants: tuple[EmbeddingVariant[E], ...], encoder: E, batch: EmbeddingBatch
) -> EmbeddingVariant[E]:
    """Choose in declaration order. The last entry normally covers all batches."""
    for variant in variants:
        if variant.supports(encoder, batch):
            return variant
    raise ValueError("no embedding implementation matches the batch")


def _forward(
    variants: tuple[EmbeddingVariant[E], ...], encoder: E, batch: EmbeddingBatch
) -> NDArray[np.float32]:
    variant = select_embedding(variants, encoder, batch)
    return _checked(variant.name, variant.run(encoder, batch), encoder, batch)


def _checked(
    name: str, values: object, encoder: Encoder, batch: EmbeddingBatch
) -> NDArray[np.float32]:
    import numpy as np

    shape = (len(batch.texts), encoder.output_dim)
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.shape != shape
    ):
        raise ValueError(
            f"{name} must return float32 embeddings of shape {shape}"
        )
    return values


def _batch_embeddings(
    variants: tuple[EmbeddingVariant[E], ...], encoder: E, batches: list[EmbeddingBatch]
) -> Iterator[NDArray[np.float32]]:
    """One result per batch. An encoder with ``encode_batches`` tokenizes a batch while others run."""
    stream = getattr(encoder, "encode_batches", None)
    if stream is None or len(batches) < 2 or any(
        select_embedding(variants, encoder, batch) is not NATIVE for batch in batches
    ):
        for batch in batches:
            yield _forward(variants, encoder, batch)
        return
    results = stream(
        [batch.texts for batch in batches],
        normalize=batches[0].normalize,
        max_length=batches[0].max_length,
    )
    for batch, values in zip(batches, results, strict=True):
        yield _checked(NATIVE.name, values, encoder, batch)


def embed(
    variants: tuple[EmbeddingVariant[E], ...],
    encoder: E,
    texts: list[str],
    *,
    batch_size: int,
    max_length: int | None,
    normalize: bool,
    truncate_dim: int | None,
    meanwhile: Callable[[], None] | None = None,
    done: Callable[[], object] | None = None,
) -> NDArray[np.float32]:
    """Apply the model's Normalize before truncation and the user's after it.

    ``meanwhile`` goes to the first batch, and ``done`` is called after every batch.
    """
    import numpy as np

    native_norm = encoder.default_l2_norm or (normalize and truncate_dim is None)
    width = len(range(encoder.output_dim)[:truncate_dim])
    output = np.empty((len(texts), width), dtype=np.float32)
    batches = [
        EmbeddingBatch(
            tuple(texts[start : start + batch_size]),
            max_length,
            native_norm,
            None if start else meanwhile,
        )
        for start in range(0, len(texts), batch_size)
    ]
    for number, values in enumerate(_batch_embeddings(variants, encoder, batches)):
        start = number * batch_size
        output[start : start + batch_size] = values[:, :width]
        if done is not None:
            done()
    if truncate_dim is not None and normalize:
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        output /= np.maximum(norms, 1e-12)
    return output
