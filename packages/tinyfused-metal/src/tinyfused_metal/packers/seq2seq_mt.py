# SPDX-License-Identifier: MIT
"""Re-export canonical seq2seq MT packer from ``tinyfused_runtime.packers.seq2seq_mt``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tinyfused_runtime.packers import seq2seq_mt as _impl
from tinyfused_runtime.packers._shim import alias_packer


def pack_synthetic_seq2seq_mt(*args: Any, **kwargs: Any) -> Path:
    """Generate deterministic translation weights with Metal default ``scale_embedding``."""
    kwargs.setdefault("scale_embedding", None)
    return _impl.pack_synthetic_seq2seq_mt(*args, **kwargs)


alias_packer(__name__, "seq2seq_mt", local=("pack_synthetic_seq2seq_mt",))
