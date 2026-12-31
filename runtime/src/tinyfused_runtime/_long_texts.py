# SPDX-License-Identifier: MIT
"""Texts far longer than a row are cut before the tokenizer reads them.

The ``tokenizers`` library finds the tokens of the whole text and then drops those that do not fit into the row. A model
that reads 128 tokens takes the first paragraphs of a page, and most of the call goes to the tokens of the others. The
tokens of a word do not depend on the words after it, so a text that is cut at a space begins with the same tokens. A
row that is not full after the cut is made again from the whole text.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

# Characters that are left for each token of the row. Real texts have 2 to 5.
_CHARACTERS = 6
_SPACES = " \t\r\n"
_NEAR = 256  # how far behind that place the next space is looked for
# Steps of a tokenizer that look at a character and its marks, or at a word.
_NORMALIZERS = frozenset(
    ("BertNormalizer", "Precompiled", "NFC", "NFD", "NFKC", "NFKD", "StripAccents", "Lowercase", "Strip", "Prepend")
)
_PRE_TOKENIZERS = frozenset(("BertPreTokenizer", "Whitespace", "WhitespaceSplit", "Metaspace", "ByteLevel"))
_RUNS_OF_SPACES = (" {2,}", r"\s+")

_Rows = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]


def _steps(part: Any, name: str) -> list[dict[str, Any]]:
    if part is None:
        return []
    state = json.loads(part.__getstate__())
    steps: list[dict[str, Any]] = state[name] if state["type"] == "Sequence" else [state]
    return steps


def _keeps_words(step: dict[str, Any]) -> bool:
    """Tell whether this normalizer never joins a word with the text behind the next space."""
    if step["type"] != "Replace":
        return step["type"] in _NORMALIZERS
    text = step["pattern"].get("String")
    return step["pattern"].get("Regex") in _RUNS_OF_SPACES if text is None else text == " " or _has_no_space(text)


def _has_no_space(text: str) -> bool:
    return not any(map(str.isspace, text))


def _normalized(tokenizer: Any, text: str) -> str:
    return text if tokenizer.normalizer is None else str(tokenizer.normalizer.normalize_str(text))


def _reads_words(tokenizer: Any) -> bool:
    """Tell whether every word gets its tokens alone."""
    words = _steps(tokenizer.pre_tokenizer, "pretokenizers")
    if not words or not all(
        step["type"] in _PRE_TOKENIZERS and step.get("split", True) and step.get("use_regex", True) for step in words
    ):
        return False
    if not all(map(_keeps_words, _steps(tokenizer.normalizer, "normalizers"))):
        return False
    # An added token is found anywhere in the text. One with a space between letters could lie across the cut.
    added = tokenizer.get_added_tokens_decoder().values()
    names = [_normalized(tokenizer, token.content) if token.normalized else token.content for token in added]
    return all(name.isspace() or _has_no_space(name) for name in names)


def _settings(tokenizer: Any) -> tuple[str, ...]:
    parts = (tokenizer.normalizer, tokenizer.pre_tokenizer, tokenizer.get_added_tokens_decoder())
    return tuple(map(repr, parts))


def _is_text(text: str) -> bool:
    """Tell whether the library takes this text. It raises an error for half of a surrogate pair, wherever that is."""
    if text.isascii():
        return True
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


class LongTexts:
    """Token rows for lists with long texts, for one tokenizer. One thread at a time: its truncation is set here."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self._settings: tuple[str, ...] | None = None
        self._words = False

    def _reads_words(self) -> bool:
        """Tell whether every word gets its tokens alone, with the settings that the tokenizer has now."""
        settings = _settings(self.tokenizer)
        if settings != self._settings:
            self._settings, self._words = settings, _reads_words(self.tokenizer)
        return self._words

    def rows(self, items: Sequence[Any], limit: int, make: Callable[[Sequence[Any], int], _Rows]) -> _Rows:
        """Return what ``make`` gives for ``items``: ids and types of all rows one after the other, and their ends.

        ``make`` has to keep the first ``limit`` tokens of a text, and of a pair those that ``longest_first`` keeps.
        """
        cut = self._cut(items, limit)
        while True:
            made = make([cut.get(i, item) for i, item in enumerate(items)] if cut else items, limit)
            short = [i for i in cut if made[2][i + 1] - made[2][i] < limit]
            if not short:
                return made
            for i in short:
                del cut[i]

    def _cut(self, items: Sequence[Any], limit: int) -> dict[int, Any]:
        """Return the shorter texts and pairs by their place in the list."""
        far = _CHARACTERS * limit
        long = [i for i, item in enumerate(items) if (len(item) if isinstance(item, str) else max(map(len, item), default=0)) > far]
        if not long or not self._reads_words():
            return {}
        self.tokenizer.enable_truncation(max_length=limit)
        counts: dict[str, int] = {}
        found = {}
        for i in long:
            item = items[i]
            shorter: Any = (
                self._shorter(item, limit - self.tokenizer.num_special_tokens_to_add(False))
                if isinstance(item, str)
                else self._shorter_pair(item, limit - self.tokenizer.num_special_tokens_to_add(True), counts)
            )
            if shorter is not None:
                found[i] = shorter
        return found

    def _shorter(self, text: str, tokens: int) -> str | None:
        """Cut the text behind a word where ``tokens`` tokens should be left, or None."""
        start = _CHARACTERS * tokens
        places = [text.find(space, start, start + _NEAR) for space in " \n"] if tokens > 0 else []
        ends = [place for place in places if place >= 0]
        if not ends:
            return None
        kept = text[: min(ends)].rstrip(_SPACES)
        around = text[len(kept) - 1 : len(kept) + 2]
        return kept if kept and self._is_end(around) and _is_text(text) else None

    def _shorter_pair(self, pair: Sequence[str], tokens: int, counts: dict[str, int]) -> tuple[str, str] | None:
        """Cut the longer text. The shorter one has to stay whole with any text beside it: it needs less than half."""
        if len(pair) != 2:
            return None  # the library has its own words for that
        first, second = pair
        short, long = sorted(pair, key=len)
        if 2 * len(short) > _CHARACTERS * tokens:
            return None
        if short not in counts:
            counts[short] = len(self.tokenizer.encode(short, add_special_tokens=False).ids)
        if 2 * counts[short] >= tokens:
            return None
        kept = self._shorter(long, tokens - counts[short])
        if kept is None:
            return None
        return (kept, second) if long is first else (first, kept)

    def _is_end(self, around: str) -> bool:
        """Tell whether the first of three characters ends a word, as the tokenizer itself splits them."""
        split = self.tokenizer.pre_tokenizer.pre_tokenize_str
        last = split(_normalized(self.tokenizer, around[0]))
        return not around[0].isspace() and split(_normalized(self.tokenizer, around))[:1] == last
