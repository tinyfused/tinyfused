# SPDX-License-Identifier: MIT
"""Token ids of BERT tokenizers from native code, the same ones the ``tokenizers`` library gives.

The library is asked once about every character it is shown and its answer is kept, so nothing about Unicode is written
down here. Texts that need more than that go to the library itself: with a special token in them, or with a character
that changes with its neighbours. MPNet cuts words as BERT does and puts <s> and </s> around them; its pairs, with two
</s> in the middle, stay with the library.
"""

from __future__ import annotations

import ctypes
import json
import string
import unicodedata
from collections.abc import Sequence
from typing import Any

import numpy as np

_LETTER, _SPACE, _PUNCTUATION = range(3)
_DONE, _UNKNOWN_CHAR = 0, 1
# By the number of parts that a character between two letters leaves.
_KINDS = {1: _LETTER, 2: _SPACE, 3: _PUNCTUATION}
_SAMPLES = (
    "",
    " ",
    "a",
    "The quick brown fox, it's 3.14% (or $5) - \"unbelievably\" slow?",
    "tab\tline\nreturn\r\x00\x07\x0b\x0c\x1f\x7f end",
    "#hash ##double @user_name http://example.org/a?b=c&d=e~f `code` {x} [y] <z> ^|\\",
    "antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis",
    "z" * 100 + " " + "z" * 101 + " tail",
    "na\u00efve caf\u00e9 \u2013 \u201cquoted\u201d \u2026 \u4f60\u597d \u0130\u1e9e\ufb01 \U0001f600",
)
_WHOLE, _CUT = 1 << 20, 16  # lengths for the comparison with the library


def _declare(lib: Any) -> bool:
    if not hasattr(lib, "tf_wp_rows"):
        return False
    p, i32, i64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
    text = ctypes.c_char_p
    lib.tf_wp_create.argtypes, lib.tf_wp_create.restype = [text, p, i32, i32, i32, i32, i32], p
    lib.tf_wp_destroy.argtypes, lib.tf_wp_destroy.restype = [p], None
    lib.tf_wp_set_char.argtypes = [p, ctypes.c_uint32, p, text, i32]
    lib.tf_wp_set_char.restype = i32
    lib.tf_wp_rows.argtypes = [p, text, p, i32, i32, i32, i32, p, p, i64, p, p]
    lib.tf_wp_rows.restype = i64
    return True


def _special_ids(state: dict[str, Any]) -> list[int] | None:
    """Return the ids of [UNK] and of the tokens around a text, or None where the words are not cut as in BERT."""
    model, normalizer = state.get("model") or {}, state.get("normalizer") or {}
    if (
        model.get("type") != "WordPiece"
        or model.get("continuing_subword_prefix") != "##"
        or normalizer.get("type") != "BertNormalizer"
        or (state.get("pre_tokenizer") or {}).get("type") != "BertPreTokenizer"
        or not isinstance(model.get("vocab"), dict)
    ):
        return None
    post = state.get("post_processor") or {}
    if post.get("type") in ("BertProcessing", "RobertaProcessing"):
        around = [post["cls"][0], post["sep"][0]]
    elif post.get("type") == "TemplateProcessing":
        around = [part["SpecialToken"]["id"] for part in post["single"] if "SpecialToken" in part]
    else:
        return None
    added = {token["content"]: token["id"] for token in state.get("added_tokens") or []}
    ids = [added.get(name, model["vocab"].get(name)) for name in (model["unk_token"], *around)]
    return [i for i in ids if i is not None] if len(ids) == 3 and None not in ids else None


def _first_characters(tokenizer: Any, state: dict[str, Any]) -> set[str] | None:
    """Return the first character of every added token that is looked for in the normalized text.

    A text with one of them goes to the library. None where that could be a letter, since then all texts would.
    """
    first = set()
    for token in state.get("added_tokens") or []:
        if token["normalized"]:
            text = tokenizer.normalizer.normalize_str(token["content"])
            if text[:1] not in tuple(string.punctuation):
                return None
            first.add(text[0])
    return first


def _second_type(tokenizer: Any) -> int | None:
    """Return the type of the second text of a pair, or None where the types are not those of BERT."""
    one, two = tokenizer.encode("a").type_ids, tokenizer.encode("a", "b").type_ids
    if any(one) or len(one) != 3 or len(two) != 5 or any(two[:3]) or two[3] != two[4]:
        return None
    return int(two[4])


def _settings(tokenizer: Any) -> tuple[Any, ...] | None:
    """Collect what decides about the ids and is cheap to read. The words themselves are only counted.

    They are counted without the added tokens, which are listed here anyway: up to version 0.23.1 the library builds the
    whole vocabulary to count it with them, which takes longer than the encoder for one text.
    """
    parts = (tokenizer.normalizer, tokenizer.pre_tokenizer, tokenizer.post_processor)
    if [type(part).__name__ for part in parts[:2]] != ["BertNormalizer", "BertPreTokenizer"] or parts[2] is None:
        return None
    model = tokenizer.model
    return (
        *(part.__getstate__() for part in parts),
        repr(tokenizer.get_added_tokens_decoder()),
        tokenizer.get_vocab_size(with_added_tokens=False),
        type(model).__name__,
        getattr(model, "unk_token", None),
        getattr(model, "continuing_subword_prefix", None),
        getattr(model, "max_input_chars_per_word", None),
    )


class WordPieceRows:
    """Token ids for lists of texts or of pairs of texts. Make one with ``create``.

    While the tokenizer has other settings than at the start, ``rows`` gives None.
    One thread at a time: a call can store characters that it has not seen before.
    """

    def __init__(
        self, lib: Any, handle: int, tokenizer: Any, special: Sequence[str], first: set[str], second: int | None
    ) -> None:
        self._lib, self._handle, self._tokenizer = lib, handle, tokenizer
        self._special, self._first, self._second = (*special, *sorted(first)), first, second
        self._known: set[str] = set()
        self._made_for = _settings(tokenizer)

    @classmethod
    def create(cls, lib: Any, tokenizer: Any) -> WordPieceRows | None:
        """None where the library has no such function or the tokenizer is of another kind."""
        if tokenizer is None or not _declare(lib):
            return None
        state = json.loads(tokenizer.to_str())
        ids = _special_ids(state)
        first = _first_characters(tokenizer, state) if ids is not None else None
        if ids is None or first is None:
            return None
        second = _second_type(tokenizer)
        if second is None and state["post_processor"]["type"] != "RobertaProcessing":
            return None
        words = state["model"]["vocab"]
        names: list[bytes] = [b""] * (max(words.values()) + 1)
        for word, index in words.items():
            names[index] = word.encode()
        offsets = _offsets(names)
        limit = int(state["model"].get("max_input_chars_per_word", 100))
        blob = b"".join(names)
        handle = lib.tf_wp_create(blob, offsets.ctypes.data, len(names), *ids, limit)
        if not handle:
            return None
        special = [token["content"] for token in state.get("added_tokens") or []]
        made = cls(lib, handle, tokenizer, special, first, second)
        return made if made._made_for is not None and made._agrees() else None

    def serves(self, tokenizer: Any) -> bool:
        """Tell whether this was made for that very object."""
        return tokenizer is self._tokenizer

    def __del__(self) -> None:
        handle, self._handle = getattr(self, "_handle", 0), 0
        if handle:
            self._lib.tf_wp_destroy(handle)

    def _agrees(self) -> bool:
        """Compare every ASCII character and a few texts with the library, whole and cut, alone and in pairs."""
        self._learn(set(map(chr, range(128))))
        texts = [
            *_SAMPLES,
            *(f"a{chr(c)}b {chr(c)} {chr(c)}{chr(c)}c" for c in range(128)),
        ]
        before = self._tokenizer.truncation
        try:
            for length in (_WHOLE, _CUT):
                self._tokenizer.enable_truncation(max_length=length)
                pairs = list(zip(texts, reversed(texts), strict=True))
                for items in (texts, pairs) if self._second is not None else (texts,):
                    wanted = self._tokenizer.encode_batch(items)
                    ids, types, counts, original = self._run(items, length)
                    ends = np.cumsum(counts)
                    for i in set(range(len(items))).difference(original):
                        row = slice(ends[i] - counts[i], ends[i])
                        if ids[row].tolist() != wanted[i].ids:
                            return False
                        if types[row].tolist() != wanted[i].type_ids:
                            return False
        finally:
            if before is None:
                self._tokenizer.no_truncation()
            else:
                self._tokenizer.enable_truncation(**before)
        return True

    def _learn(self, characters: set[str]) -> None:
        normalize = self._tokenizer.normalizer.normalize_str
        split = self._tokenizer.pre_tokenizer.pre_tokenize_str
        for c in characters - self._known:
            text = normalize(c)
            kinds = [_KINDS.get(len(split(f"a{part}a")), -1) for part in text]
            # Marks are put in order across characters, which one character does not show.
            alone = -1 not in kinds and not any(map(unicodedata.combining, text))
            # Another character that becomes the first one of an added token hides that token from the search in rows.
            alone = alone and (c in self._first or self._first.isdisjoint(text))
            parts = (ctypes.c_uint32 * (len(text) + 1))(*map(ord, text))
            if not alone or not self._lib.tf_wp_set_char(
                self._handle, ord(c), parts, bytes(kinds), len(text)
            ):
                self._lib.tf_wp_set_char(self._handle, ord(c), None, None, -1)
        self._known |= characters

    def _call(self, items: Sequence[Any], max_length: int) -> tuple[Any, Any, Any, Any]:
        pair = not isinstance(items[0], str)
        parts = [text.encode() for text in (_flat(items) if pair else items)]
        offsets, rows = _offsets(parts), len(items)
        # A text has no more tokens than bytes, and three more around it.
        room = min(int(offsets[-1]) + 3 * rows, rows * max_length)
        ids, types = np.empty(room, dtype=np.int32), np.empty(room, dtype=np.int32)
        counts, status = np.empty(rows, dtype=np.int32), np.empty(rows, dtype=np.uint8)
        used = self._lib.tf_wp_rows(
            self._handle,
            b"".join(parts),
            offsets.ctypes.data,
            rows,
            pair,
            max_length,
            self._second or 0,
            ids.ctypes.data,
            types.ctypes.data,
            room,
            counts.ctypes.data,
            status.ctypes.data,
        )
        if used < 0:
            raise RuntimeError("more tokens than bytes")
        return ids[:used], types[:used], counts, status

    def _run(self, items: Sequence[Any], max_length: int) -> tuple[Any, Any, Any, list[int]]:
        ids, types, counts, status = self._call(items, max_length)
        new = np.flatnonzero(status == _UNKNOWN_CHAR)
        if len(new):
            shown = [items[i] for i in new]
            self._learn(set().union(*(shown if isinstance(shown[0], str) else _flat(shown))))
            ids, types, counts, status = self._call(items, max_length)
        return ids, types, counts, np.flatnonzero(status != _DONE).tolist()

    def rows(self, items: Sequence[Any], max_length: int) -> tuple[Any, Any, Any] | None:
        """Return the ids and types of all rows one after the other, and the number of tokens of each.

        None where the library has to do the whole list.
        """
        if not items or _settings(self._tokenizer) != self._made_for:
            return None
        single = isinstance(items[0], str)
        if any(isinstance(item, str) != single for item in items) or (self._second is None and not single):
            return None
        try:
            texts = items if single else _flat(items)
            whole = "\n".join(texts)
            special = [name for name in self._special if name in whole]
            left = {i for i, item in enumerate(items) if _holds(item, special)} if special else set()
            if len(left) == len(items):
                return None
            chosen = [item for i, item in enumerate(items) if i not in left] if left else items
            ids, types, counts, original = self._run(chosen, max_length)
        except (TypeError, ValueError):  # not text, or half of a surrogate pair
            return None
        if original:
            return None
        return self._merged(items, left, max_length, ids, types, counts) if left else (ids, types, counts)

    def _merged(
        self, items: Sequence[Any], left: set[int], max_length: int, ids: Any, types: Any, counts: Any
    ) -> tuple[Any, Any, Any]:
        """Put the rows of ``left``, which the library makes, between the others."""
        self._tokenizer.enable_truncation(max_length=max_length)
        own = iter(self._tokenizer.encode_batch([items[i] for i in sorted(left)]))
        cuts = np.cumsum(counts)[:-1]
        rest = zip(np.split(ids, cuts), np.split(types, cuts), strict=True)
        rows = [_arrays(next(own)) if i in left else next(rest) for i in range(len(items))]
        lengths = np.array([len(row[0]) for row in rows], dtype=np.int32)
        return np.concatenate([row[0] for row in rows]), np.concatenate([row[1] for row in rows]), lengths


def _arrays(row: Any) -> tuple[Any, Any]:
    return np.array(row.ids, dtype=np.int32), np.array(row.type_ids, dtype=np.int32)


def _holds(item: Any, names: Sequence[str]) -> bool:
    return any(name in text for text in ((item,) if isinstance(item, str) else item) for name in names)


def _flat(pairs: Sequence[Any]) -> list[str]:
    return [text for first, second in pairs for text in (first, second)]


def _offsets(parts: Sequence[bytes]) -> np.ndarray[Any, Any]:
    offsets = np.zeros(len(parts) + 1, dtype=np.int64)
    np.cumsum([len(part) for part in parts], out=offsets[1:])
    return offsets
