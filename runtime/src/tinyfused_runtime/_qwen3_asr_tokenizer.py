# SPDX-License-Identifier: MIT
"""Tokenizer for the standalone Qwen3 ASR engines."""

import json
from importlib import import_module
from pathlib import Path
from typing import Any


def load_tokenizer(model_dir: Path) -> Any:
    """Open a serialized tokenizer or assemble it from Qwen's BPE files."""
    tokenizers = import_module("tokenizers")
    serialized = model_dir / "tokenizer.json"
    if serialized.is_file():
        return tokenizers.Tokenizer.from_file(str(serialized))
    cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok = tokenizers.Tokenizer(
        tokenizers.models.BPE.from_file(
            str(model_dir / "vocab.json"), str(model_dir / "merges.txt")
        )
    )
    tok.normalizer = tokenizers.normalizers.NFC()
    words = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
        [
            tokenizers.pre_tokenizers.Split(
                tokenizers.Regex(words), behavior="isolated"
            ),
            tokenizers.pre_tokenizers.ByteLevel(
                add_prefix_space=cfg.get("add_prefix_space", False), use_regex=False
            ),
        ]
    )
    tok.decoder = tokenizers.decoders.ByteLevel()
    for token_id, properties in sorted(
        cfg["added_tokens_decoder"].items(), key=lambda item: int(item[0])
    ):
        token = tokenizers.AddedToken(**properties)
        if properties["special"]:
            tok.add_special_tokens([token])
        else:
            tok.add_tokens([token])
        if tok.token_to_id(properties["content"]) != int(token_id):
            raise ValueError(
                "Qwen3-ASR tokenizer does not preserve checkpoint token ids"
            )
    return tok
