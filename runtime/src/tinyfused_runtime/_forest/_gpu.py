# SPDX-License-Identifier: MIT
"""Metal and CUDA kernels that predict with a packed forest."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Literal, NamedTuple

CUPY_VERSION = "14.0.1"
Predict = Callable[[Any], Any]


class Device(NamedTuple):
    ordinal: int
    build: Callable[[Any, float], Predict]


def current(backend: Literal["cuda", "metal"]) -> Device | None:
    if backend == "metal":
        return Device(0, metal)
    index = cuda_device()
    return None if index is None else Device(index, cuda)


# One row per thread. The splits read the row from threadgroup memory as keys that order like its values, 0 for a missing one.
# The scores are added in float32 in the order of the trees, as XGBoost does, so its predictions keep their bits.
_METAL = """
#include <metal_stdlib>
using namespace metal;
kernel void forest(device const uint* x [[buffer(0)]], device const uint2* nodes [[buffer(1)]], device float* y [[buffer(2)]],
                   constant float& bias [[buffer(3)]], device const float* leaves [[buffer(4)]],
                   uint row [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint keys[32 * 64];
    for (uint column = 0; column < 32; ++column) {
        uint bits = x[row * 32 + column], magnitude = bits & 0x7fffffffu;
        if (magnitude == 0) bits = 0;
        keys[column * 64 + lane] = magnitude > 0x7f800000u ? 0 : bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    }
    float sum = bias;
    for (uint tree = 0; tree < 128; tree += 8) {
        uint path[8];
        for (uint i = 0; i < 8; ++i) path[i] = 1;
        for (uint depth = 0; depth < 6; ++depth)
            for (uint i = 0; i < 8; ++i) {
                uint2 node = nodes[(tree + i) * 64 + path[i]];
                // A split that sends missing values to the right has the bit set, and 0 - 1 is above every key.
                uint missing = node.y >> 5;
                path[i] = 2 * path[i] + uint(keys[(node.y & 31) * 64 + lane] - missing >= node.x - missing);
            }
        for (uint i = 0; i < 8; ++i) sum += leaves[(tree + i) * 64 + path[i] - 64];
    }
    y[row] = sum;
}
"""

# One SIMD group per row, and all lanes traverse four trees each. Node keys and leaf scores share a 16-byte row.
_CUDA = """
typedef unsigned int uint;
extern "C" __global__ void forest(const unsigned* x, const uint4* nodes, float* y,
                                 float bias, unsigned count) {
    unsigned idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx / 32 >= count) return;
    uint lane = idx % 32, row = idx / 32;
    float sum = 0;
    for (uint tree = lane; tree < 128; tree += 32) {
        uint path = 1;
        for (uint depth = 0; depth < 6; ++depth) {
            uint4 node = nodes[path * 128 + tree];
            uint bits = x[row * 32 + (node.y & 31)];
            uint magnitude = bits & 0x7fffffffu;
            if (magnitude == 0) bits = 0;
            uint key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
            uint right = magnitude > 0x7f800000u ? (node.y >> 5) : uint(key >= node.x);
            path = 2 * path + right;
        }
        sum += __uint_as_float(nodes[(path - 64) * 128 + tree].z);
    }
    for (uint d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (lane == 0) y[row] = sum + bias;
}
"""


def _pipeline(device: Any) -> tuple[Any, Any]:
    if device is None:
        raise RuntimeError("No Metal device")
    library, error = device.newLibraryWithSource_options_error_(_METAL, None, None)
    if library is None:
        raise RuntimeError(str(error))
    function = library.newFunctionWithName_("forest")
    pipeline, error = device.newComputePipelineStateWithFunction_error_(function, None)
    if pipeline is None:
        raise RuntimeError(str(error))
    queue = device.newCommandQueue()
    if queue is None:
        raise RuntimeError("Cannot create Metal command queue")
    return pipeline, queue


@lru_cache(maxsize=1)
def context() -> tuple[Any, Any, Any]:
    """Cache successful pipelines only. The block owns the failed-device policy."""
    import Metal  # type: ignore[import-not-found]

    device = Metal.MTLCreateSystemDefaultDevice()
    pipeline, queue = _pipeline(device)
    return device, pipeline, queue


def _batch(device: Any, count: int) -> list[tuple[Any, Any]]:
    """Shared memory for rows and predictions, each as a buffer and an array. New memory costs more than the kernel."""
    import Metal
    import numpy as np

    pairs = []
    for size in (count * 128, count * 4):
        buffer = device.newBufferWithLength_options_(
            size, Metal.MTLResourceStorageModeShared
        )
        if buffer is None:
            raise MemoryError("Metal forest buffer")
        memory = buffer.contents().as_buffer(size)
        pairs.append((buffer, np.frombuffer(memory, dtype=np.float32)))
    return pairs


def metal(table: Any, bias: float) -> Callable[[Any], Any]:
    """Use Metal directly. Importing torch can load a second OpenMP into the SDK process."""
    import Metal
    import numpy as np  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    ready = context()
    if ready is None:
        raise RuntimeError("No Metal device")
    device, pipeline, queue = ready
    shared = Metal.MTLResourceStorageModeShared

    def upload(array: Any) -> Any:
        return device.newBufferWithBytes_length_options_(
            array.tobytes(), array.nbytes, shared
        )

    trees = table.transpose(1, 0, 2)
    nodes, leaves = upload(trees[..., :2]), upload(trees[..., 2])
    if nodes is None or leaves is None:
        raise MemoryError("Metal forest weights")
    offset = np.float32(bias).tobytes()
    batch: list[tuple[Any, Any]] = []  # of the largest call so far: one thread owns it

    def predict(data: Any) -> Any:
        nonlocal batch
        with objc.autorelease_pool():
            count = len(data)
            if not batch or count > len(batch[1][1]):
                batch = _batch(device, count)
            (rows, x), (output, y) = batch
            x[: count * 32] = data.reshape(-1)
            command = queue.commandBuffer()
            encoder = command.computeCommandEncoder()
            encoder.setComputePipelineState_(pipeline)
            for index, buffer in ((0, rows), (1, nodes), (2, output), (4, leaves)):
                encoder.setBuffer_offset_atIndex_(buffer, 0, index)
            encoder.setBytes_length_atIndex_(offset, 4, 3)
            encoder.dispatchThreads_threadsPerThreadgroup_(
                Metal.MTLSizeMake(count, 1, 1), Metal.MTLSizeMake(64, 1, 1)
            )
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if command.status() != Metal.MTLCommandBufferStatusCompleted:
                raise RuntimeError(str(command.error()))
            return y[:count].copy()

    return predict


def cuda_device() -> int | None:
    """Return the active device on the SDK thread, before any input upload."""
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if getattr(cp, "__version__", None) != CUPY_VERSION:
            return None
        return int(cp.cuda.runtime.getDevice())
    except (ImportError, RuntimeError, OSError):
        return None


def cuda(table: Any, bias: float) -> Callable[[Any], Any]:
    import cupy as cp

    # No user input has reached the device. CuPy compile errors vary by toolkit.
    try:
        kernel = cp.RawKernel(_CUDA, "forest")
        kernel.compile()
        nodes = cp.asarray(table)
    except (OSError, RuntimeError, MemoryError) as error:
        raise RuntimeError("CUDA forest preparation failed") from error
    except cp.cuda.compiler.CompileException as error:
        raise RuntimeError("CUDA forest compilation failed") from error

    def predict(data: Any) -> Any:
        with nodes.device:
            count = len(data)
            out = cp.empty(count, dtype=cp.float32)
            args = (cp.asarray(data), nodes, out, cp.float32(bias), cp.uint32(count))
            kernel(((count + 3) // 4,), (128,), args)
            return out.get()

    return predict
