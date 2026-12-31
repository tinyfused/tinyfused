# SPDX-License-Identifier: MIT
"""Whether the original could still get its memory while a block keeps graphs."""

from __future__ import annotations


def fits(device: int, size: int) -> bool:
    """Whether PyTorch could allocate this many bytes without a graph being dropped.

    The size is a sum of several allocations, so gaps between them are not seen.
    Each block measures how much its original needs.
    """
    import torch

    free, total = torch.cuda.mem_get_info(device)
    share = torch.cuda.get_per_process_memory_fraction(device)
    if share == 1 and free >= size:
        return True
    held = unused = 0
    for segment in torch.cuda.memory_snapshot():
        if segment["device"] != device:
            continue
        held += segment["total_size"]
        # PyTorch gives these back when an allocation needs them. The pool of a
        # graph keeps its memory for as long as the graph lives.
        if segment["segment_pool_id"] == (0, 0) and (
            segment["is_expandable"] or not segment["active_size"]
        ):
            unused += segment["total_size"] - segment["active_size"]
    return bool(min(free, total * share - held) + unused >= size)
