# SPDX-License-Identifier: MIT
"""Shared CUDA Graph capture for single tensor forwards on the current GPU."""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from threading import RLock
from typing import Any

from ._native_hooks import distribution_version

# Capture and enqueue on a stream are inseparable across different adapters.
_lock = RLock()


def available(torch: Any) -> bool:
    """Check optional distributions without initializing CUDA at import time."""
    from ._cuda_kernel import available as kernels_available

    return kernels_available(torch) and distribution_version("triton") == "3.8.0"


# Capture streams whose graph is gone, per device. A destroyed stream could come back
# at the same address, so none is ever destroyed.
_spare: dict[Any, list[Any]] = {}


def _new_stream(device: Any) -> Any:
    import torch

    try:
        from cuda.bindings import driver
    except ImportError as error:
        # Blocks go back to the original after a RuntimeError.
        raise RuntimeError("cuda-bindings is missing or broken") from error
    with torch.cuda.device(device):
        # The driver needs a context, and a new thread has none before this call.
        torch.cuda.set_device(device)
        status, handle = driver.cuStreamCreate(
            driver.CUstream_flags.CU_STREAM_NON_BLOCKING
        )
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA stream creation failed ({status})")
    try:
        return torch.cuda.ExternalStream(int(handle), device=device)
    except Exception:
        driver.cuStreamDestroy(handle)
        raise


@cache
def _shared_stream(device: Any) -> Any:
    return _new_stream(device)


def private_stream(device: Any) -> Any:
    """Keep one stream per device for warm-ups and replays. Nothing captures on it."""
    with _lock:
        return _shared_stream(device)


class PrivateGraph:
    """A captured graph that owns all the memory it writes to.

    PyTorch keeps one cuBLAS workspace per stream. It frees the workspace when any graph
    of that stream is dropped, and torch.compile frees all of them. A graph that found
    the workspace of a warm-up would go on writing there. This one is captured on a
    stream that nothing else uses, so its workspace comes from its own memory pool.

    Capture rarely. For a model that takes several shapes, ShapeGraphs decides when. A
    capture gives the cached memory of the whole application back to CUDA. On an idle
    RTX 3090 with 3.3 GB cached this took 50 ms. It also waits until every queued replay
    has finished.

    Run body() on the current stream first. Triton and cuBLAS cannot start in a capture.
    Do not capture an FFT. Its workspace belongs to PyTorch's plan cache, which can free it.

    A graph may be dropped while it still runs. CUDA then destroys it after the run. Its
    pool stays in PyTorch's cache, where no other graph takes from it. empty_cache()
    waits for the capture stream before it returns the memory, and every replay holds
    that stream back. So the next graph can use the stream at once.
    """

    def __init__(self, body: Callable[[], Any], device: Any) -> None:
        import torch

        # Stays None after a failed capture. Then nobody uses the stream again.
        self.capture_stream: Any = None
        self.graph = torch.cuda.CUDAGraph()
        self._spare = _spare.setdefault(device, [])
        with _lock:
            # This graph cannot use cached memory, also not that of dropped graphs.
            torch.cuda.empty_cache()
            stream = self._spare.pop() if self._spare else _new_stream(device)
            with torch.cuda.stream(stream):
                # The default mode breaks CUDA calls of other threads meanwhile.
                self.graph.capture_begin(capture_error_mode="thread_local")
                try:
                    self.output = body()
                finally:
                    self.graph.capture_end()
        self.capture_stream = stream

    def replay(self) -> None:
        """Run the graph on the current stream."""
        import torch

        self.graph.replay()
        # empty_cache() would otherwise unmap expandable segments under a running graph.
        self.capture_stream.wait_stream(torch.cuda.current_stream())

    def __del__(self) -> None:
        if self.capture_stream is not None:
            # This frees the workspace of the stream, so it has to come first. Somebody
            # else may still hold the torch graph.
            self.graph.reset()
            self._spare.append(self.capture_stream)


class CapturedForward:
    """Retain the captured tensors and isolate replay outputs across callers.

    One graph serves callers in inference mode and under ``torch.no_grad()``. PyTorch
    lets nobody else write to a tensor of inference mode, so its buffers are ordinary.
    """

    def __init__(
        self,
        forward: Callable[[Any], Any],
        sample: Any,
        state: Iterable[Any],
    ) -> None:
        import torch

        self.stream = private_stream(sample.device)
        self.storage = tuple(t.detach() for t in state)
        self.pointers = tuple(t.data_ptr() for t in self.storage)
        with _lock, torch.inference_mode(False), torch.no_grad():
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for tensor in self.storage:
                    tensor.record_stream(self.stream)
                sample.record_stream(self.stream)
                self.input = sample.clone()
                forward(self.input)
                self.graph = PrivateGraph(lambda: forward(self.input), sample.device)
                self.output = self.graph.output

    def run(self, x: Any) -> Any:
        """Copy input, replay and copy output as one ordered stream operation."""
        import torch

        if (
            x.device != self.input.device
            or x.shape != self.input.shape
            or x.dtype != self.input.dtype
        ):
            raise ValueError("CUDA Graph input metadata changed")
        with _lock:
            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                x.record_stream(self.stream)
                self.input.copy_(x)
                self.graph.replay()
                result = self.output.clone()
            caller.wait_stream(self.stream)
            result.record_stream(caller)
            return result


class ShapeGraphs:
    """The graphs of one model, for the input shapes that keep coming.

    A capture takes as long as three to eight replays save, so a shape gets no graph when
    it comes first. The original library answers that call. The second call captures.
    There are four places unless a hook asks for more. When all are taken, a shape has to
    come eight times after the last use of the graph whose place it takes. Without that
    condition more shapes than places in changing order would capture again at almost
    every call.

    A key contains everything that a graph depends on, usually the shape of the input.
    """

    # Calls that pay for a capture.
    WORTH = 8
    # Shapes whose calls are counted. A shape that comes later than that is new again.
    KNOWN = 32
    # A failed capture blocks one place for this many calls. The cause may be permanent.
    PAUSE = 256

    def __init__(self, places: int = 4) -> None:
        self._most = places
        self._now = 0
        # Each graph with the number of the call that used it last.
        self._places: dict[Any, tuple[Any, int]] = {}
        self._calls: OrderedDict[Any, deque[int]] = OrderedDict()

    def find(self, key: Any) -> Any:
        """Return the graph of this shape, or None."""
        with _lock:
            if key not in self._places:
                return None
            graph, _ = self._places[key]
            self._now += 1
            self._places[key] = graph, self._now
            return graph

    def expects(self, key: Any) -> bool:
        """Tell whether ``obtain`` would return a graph. If not, count the call."""
        with _lock:
            calls = self._calls.get(key, ())
            if key in self._places or self._worth(calls):
                return True
            self._now += 1
            self._calls[key] = deque((*calls, self._now), maxlen=self.WORTH - 1)
            self._calls.move_to_end(key)
            if len(self._calls) > self.KNOWN:
                self._calls.popitem(last=False)
            return False

    def obtain(self, key: Any, capture: Callable[[], Any]) -> Any:
        """Return the graph of this shape. Capture it now if the shape is worth it.

        None means that the original has to answer, also after a failed capture. That may
        have failed for lack of memory, so the other graphs give theirs back.
        """
        with _lock:
            graph = self.find(key)
            if graph is not None or not self.expects(key):
                return graph
            del self._calls[key]
            if len(self._places) == self._most:
                # Before the capture, so that there is never one graph too many.
                del self._places[self._oldest()]
            self._now += 1
            try:
                graph = capture()
            except Exception:
                logging.getLogger(__name__).debug("CUDA capture failed", exc_info=True)
                blocked = {k: v for k, v in self._places.items() if v[0] is None}
                self._places = {**blocked, object(): (None, self._now + self.PAUSE)}
                return None
            self._places[key] = graph, self._now
            return graph

    def _oldest(self) -> Any:
        return min(self._places, key=lambda key: self._places[key][1])

    def _worth(self, earlier: Sequence[int]) -> bool:
        """Tell whether a call after these earlier ones pays for a capture."""
        if len(self._places) < self._most:
            return len(earlier) > 0
        _, used = self._places[self._oldest()]
        return len(earlier) == self.WORTH - 1 and earlier[0] > used


def too_new(watch: Any, model: Any, key: Any) -> bool:
    """Tell whether a shape gets no graph yet, from the last answer about its model.

    A hook asks this before its other checks. They can take a tenth of the time of the
    original, which is wasted if the original answers. The model may have changed since,
    but the original computes with the change. Only weights in other memory need the
    checks at once, because they make the hook drop the old weights and their graphs.
    """
    last = watch.last(model)
    if last is None or last.plan is None or last.plan.expects(key):
        return False
    return bool(last.same_memory())
