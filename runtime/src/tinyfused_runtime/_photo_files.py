# SPDX-License-Identifier: MIT
"""Files of images for the pipelines and image processors of Transformers.

To decode a photo takes a processor longer than most networks need for it on a GPU, and the original decodes one after
another. Pillow lets other threads run while it decodes. So here several files of a list are decoded at the same time, before
their turn comes. ``load_image`` of Transformers then copies every image twice. That is left out where it changes nothing.

What cannot be decoded here reaches the original as it came, so the errors are the original's too.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from typing import Any

from ._photo_plan import part

AHEAD = 8  # images that are being decoded or wait for their turn
_PIXELS = 1 << 26  # and no more of them once they have so many pixels, which take 200 MB


@cache
def _decoders(_process: int) -> ThreadPoolExecutor:  # one pool per process: threads do not survive a fork
    return ThreadPoolExecutor(min(AHEAD, os.cpu_count() or 1), thread_name_prefix="tinyfused-photo")


def _opened(item: Any) -> Any:
    """Return the image of a file, of which only the header was read. None for anything that ``load_image`` has to read."""
    if not isinstance(item, str) or item.startswith(("http://", "https://")) or not os.path.isfile(item):
        return None
    try:
        image = sys.modules["PIL.Image"].open(item)
    except Exception:  # noqa: BLE001 - the original meets it when the image is used, and says it in its own words
        return None
    return image if type(image).__module__.startswith("PIL.") else None  # another plugin may not run in several threads


def _decoded(path: str, image: Any) -> Any:
    """Return what ``load_image`` makes of a file that was opened, or the path where that function has to do it."""
    try:
        image.load()
        if image.mode != "RGB" or image.getexif().get(0x0112, 1) != 1:
            image = part("transformers.image_utils", "load_image")(image)
    except Exception:  # noqa: BLE001 - as above
        return path
    return image


def ahead(items: Sequence[Any]) -> Iterator[Any]:
    """Yield the items of a list of images. The files among them are decoded before their turn."""
    waiting, last = deque[tuple[Any, Future[Any] | None, int]](), len(items)
    at = 0
    while True:
        while at < last and len(waiting) < AHEAD and sum(pixels for _, _, pixels in waiting) < _PIXELS:
            item, at = items[at], at + 1
            image = _opened(item)
            if image is None:
                waiting.append((item, None, 0))
            else:
                waiting.append((item, _decoders(os.getpid()).submit(_decoded, item, image), image.width * image.height))
            del image  # nobody but its user keeps an image whose turn has come
        if not waiting:
            return
        item, future, _ = waiting.popleft()
        yield item if future is None else future.result()
        del item, future


def _is_unread(image: Any) -> bool:
    """Whether Pillow itself has opened a file for this image, and only looked at its first bytes so far."""
    return (
        type(image).__module__.startswith("PIL.")
        and bool(getattr(image, "tile", None))
        and getattr(image, "_exclusive_fp", False) is True  # images can also share one open file
        and "load" not in vars(image)
    )


def _error_of(load: Callable[[], Any]) -> Exception | None:
    try:
        load()
    except Exception as error:  # noqa: BLE001 - raised by the caller
        return error
    return None


def load_all(images: Sequence[Any]) -> None:
    """Decode the images that are still files, several at a time. An error is that of the first image that has one."""
    unread = {id(image): image for image in images if _is_unread(image)}
    if len(unread) > 1:
        for error in _decoders(os.getpid()).map(_error_of, [image.load for image in unread.values()]):
            if error is not None:
                raise error
