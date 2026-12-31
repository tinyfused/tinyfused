# SPDX-License-Identifier: MIT
"""Content identity for native packs built from Hugging Face snapshots."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

_BLOCK = 1 << 20


def file_digest(path: Path) -> bytes:
    """Name the bytes of a file. Any changed byte gives another name.

    One thread reads the file in order, as a disk needs it. Above 64 blocks four others hash it, every fourth block each.
    A smaller file has its plain SHA-256 as name.
    """
    lanes = 4 if path.stat().st_size > 64 * _BLOCK else 1
    waiting: list[Queue[bytes]] = [Queue(8) for _ in range(lanes)]  # so few blocks are in memory

    def lane(blocks: Queue[bytes]) -> bytes:
        digest = hashlib.sha256()
        while block := blocks.get():
            digest.update(block)
        return digest.digest()

    with path.open("rb") as stream, ThreadPoolExecutor(lanes) as pool:
        digests = pool.map(lane, waiting)
        try:
            for number, block in enumerate(iter(lambda: stream.read(_BLOCK), b"")):
                waiting[number % lanes].put(block)
        finally:
            for blocks in waiting:
                blocks.put(b"")  # the end, also when the disk fails
    return next(digests) if lanes == 1 else hashlib.sha256(b"".join(digests)).digest()


def pack_version(source: Path) -> str:
    """Distinguish local checkpoints even when file sizes and mtimes are preserved."""
    digest = hashlib.sha256()
    for path in sorted(source.iterdir()):
        if path.suffix not in {".json", ".safetensors", ".bin"} or not path.is_file():
            continue
        digest.update(path.name.encode())
        digest.update(file_digest(path))
    return digest.hexdigest()
