# SPDX-License-Identifier: MIT
"""Observe live floating-point model state for adapters backed by packed weights."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable, Iterable, Iterator
from functools import cache
from threading import Lock
from typing import Any

_CHUNK_BYTES = 32 * 1024 * 1024
_DIFFER = """
#include <metal_stdlib>
using namespace metal;

kernel void quads(device const packed_uint4* live [[buffer(0)]],
                  device const packed_uint4* saved [[buffer(1)]],
                  device atomic_uint* flag [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (any(uint4(live[i]) != uint4(saved[i]))) {
        atomic_store_explicit(flag, 1u, memory_order_relaxed);
    }
}

kernel void words(device const uint* live [[buffer(0)]],
                  device const uint* saved [[buffer(1)]],
                  device atomic_uint* flag [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (live[i] != saved[i]) {
        atomic_store_explicit(flag, 1u, memory_order_relaxed);
    }
}
"""
# Positions with a weight of their own.
_CHUNK_ITEMS = 1024 * 1024
# Words that are summed at once. The products take 1 MiB, the most that PyTorch still
# serves from its pool for small blocks: a larger request reserves another 20 MiB of the
# device, and PyTorch keeps it for the life of the process.
_BLOCK_ITEMS = 128 * 1024
# A tensor with so many words belongs to a model that dwarfs 24 MiB of scratch memory.
# It is summed in whole chunks, which takes fewer calls. The CPU has no such pool.
_LARGE_ITEMS = 16 * _CHUNK_ITEMS


# Layers that Transformers lets the ``kernels`` package replace while it loads a model.
# Each maps to the replacement from the Hub that computes the same function: the
# results differ only in rounding. A replacement that is not listed here counts as a
# changed layer.
_ACTIVATIONS = "kernels-community/activation"
_HUB_LAYERS = {
    "SiLU": (_ACTIVATIONS, "Silu"),
    "GeLU": (_ACTIVATIONS, "Gelu"),
    "GeluTanh": (_ACTIVATIONS, "GeluTanh"),
    "NewGELU": (_ACTIVATIONS, "NewGELU"),
    "FastGELU": (_ACTIVATIONS, "FastGELU"),
    "QuickGELU": (_ACTIVATIONS, "QuickGELU"),
    "RMSNorm": ("kernels-community/liger-kernels", "LigerRMSNorm"),
    "rotary_pos_emb": ("kernels-community/rotary", "apply_rotary_transformers"),
}


def supports_device(device: Any, target: str) -> bool:
    """Check for MPS or CUDA device zero without switching the active device."""
    torch = sys.modules.get("torch")
    if device is not None:
        if torch is not None and type(device) is getattr(torch, "device", None):
            device = str(device)
        if type(device) is not str or device not in (target, target + ":0"):
            return False
    if target != "cuda" or torch is None:
        return True
    # Creating the CUDA context calls cudaSetDevice(0). Do not change
    # another active device even when the caller supplied cuda:0 explicitly.
    return not torch.cuda.is_initialized() or bool(torch.cuda.current_device() == 0)


def no_global_hooks(torch: Any) -> bool:
    """Tell whether nobody watches every layer of every model."""
    hooks = torch.nn.modules.module
    return not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks)


def _plain_layers(
    torch: Any, model: Any, allowed_hook: Callable[[Any], bool] | None
) -> bool:
    return no_global_hooks(torch) and all(
        not name or plain_layer(layer, allowed_hook)
        for name, layer in model.named_modules()
    )


def plain_layer(layer: Any, allowed_hook: Callable[[Any], bool] | None = None) -> bool:
    return not (
        layer.training
        or any(
            allowed_hook is None or not allowed_hook(hook)
            for hook in layer._forward_hooks.values()
        )
        or layer._forward_pre_hooks
        or ("forward" in vars(layer) and not _placed_by_kernels(layer))
    )


def own_calls(model: Any) -> bool:
    """Tell whether a call of the model itself runs more than the library, which its ``generate`` would do for each token."""
    forward = vars(model).get("forward")
    while "_dynamo" in getattr(getattr(forward, "__code__", None), "co_filename", ""):
        forward = getattr(forward, "__wrapped__", None)  # torch.compile computes the same
    return bool(
        model._forward_hooks
        or model._forward_pre_hooks
        or (forward is not None and getattr(forward, "_tinyfused_route", None) != id(forward))
    )


def _placed_by_kernels(layer: Any) -> bool:
    """Tell whether a listed replacement stands here, put there by its package.

    Anybody can set the mark that the package leaves on a layer. So the forward also
    has to be the function that the package loaded for this repository.
    """
    repo = vars(layer).get("_kernel_repo")
    name = getattr(type(layer), "kernel_layer_name", None)
    source = getattr(repo, "_repo_id", None), getattr(repo, "layer_name", None)
    if _HUB_LAYERS.get(str(name)) != source:
        return False
    package = sys.modules.get("kernels._internals.layer.layer")
    loaded = getattr(package, "_CACHED_LAYER", {}).get(repo)
    forward = vars(layer)["forward"]
    return (
        loaded is not None
        and getattr(forward, "__self__", None) is layer
        and getattr(forward, "__func__", None) is loaded.forward
    )


def stores_values(*tensors: Any) -> bool:
    """Tell whether memory holds the values, without a pending sign or zero.

    A tensor made inside a function transform is a wrapper without memory, also
    after the transform has ended. A cache can keep such a tensor.
    """
    import torch

    wrapped = torch._C._functorch.is_functorch_wrapped_tensor
    for x in tensors:
        if x.is_neg() or x._is_zerotensor() or wrapped(x):
            return False
    return True


def runs_now() -> bool:
    """Tell whether PyTorch runs this call now, on plain numbers.

    A trace does not see a kernel, and a kernel ignores the hidden batch of
    vmap and the tangents of forward-mode differentiation. The tensors look
    ordinary from Python in all these cases.

    A TorchFunctionMode is not detected. PyTorch uses one for a default device,
    so a mode does not mean that somebody watches the operations.
    """
    # Every call asks this, and an import statement looks for much more than the module.
    torch, forward_ad = sys.modules.get("torch"), sys.modules.get("torch.autograd.forward_ad")
    if torch is None or forward_ad is None:
        import torch
        from torch.autograd import forward_ad

    core = torch._C
    return not (
        core._is_tracing()
        or core._functorch.peek_interpreter_stack() is not None
        or forward_ad._current_level >= 0
        or core._len_torch_dispatch_stack()
    )


def no_gradients() -> bool:
    """Tell whether nobody can ask for a derivative of the call that runs now.

    Inference mode ends every kind of differentiation. ``torch.no_grad()`` ends only
    the backward kind: a tangent or a function transform still passes through it.
    """
    import torch

    return runs_now() and (
        torch.is_inference_mode_enabled() or not torch.is_grad_enabled()
    )


def refused_context(model: Any, other: str) -> str:
    """Name what a caller can change after a gate refused the context of a call, or else the other reason.

    A gate asks about everything at once, because every call pays for it. This is for the calls that it refused.
    """
    import torch

    if getattr(model, "training", False):
        return "the model is in training mode: call model.eval() first"
    if torch.is_grad_enabled():
        return "the call records gradients, the kernels do not: call it under torch.no_grad() or torch.inference_mode()"
    return other


def score_refusal(backend: str, model: Any) -> str | None:
    """Return the reason to leave a reranker that is loaded in FP32 on Apple silicon to the original, else None.

    The kernels compute in FP16. That moves the one score of a pair by up to 6e-3, and 2e-3 is the limit. A reranker in FP16 stays accelerated: there the kernels
    are closer to FP32 than the original.
    """
    if backend != "metal" or getattr(getattr(model, "config", None), "num_labels", None) != 1:
        return None
    parameters = getattr(model, "parameters", None)
    dtype = getattr(next(iter(parameters()), None), "dtype", None) if callable(parameters) else None
    return fp16_only(dtype) if str(dtype) == "torch.float32" else None


def fp16_only(dtype: Any) -> str:
    """The reason to refuse a model in another precision than its only kernels."""
    return f"the model runs in {dtype}, its kernels in FP16 only: load it with dtype=torch.float16"


class FloatingState:
    """Track parameters and BatchNorm buffers even for writes via tensor aliases."""

    def __init__(
        self,
        torch: Any,
        model: Any,
        *,
        dtype: Any,
        device: Any = None,
        include_buffers: bool = False,
        defer_cpu_copy: bool = False,
        allowed_hook: Callable[[Any], bool] | None = None,
    ) -> None:
        self.dtype = dtype
        self._deferred = defer_cpu_copy
        self.include_buffers = include_buffers
        self._allowed_hook = allowed_hook
        self.layers = [(name, id(layer)) for name, layer in model.named_modules()]
        state = self._snapshot(model)
        self.layout = [
            (name, value.shape, value.dtype) for name, value in state.items()
        ]
        values = _values(
            torch, state, model.device if device is None else device, dtype
        )
        if not values:
            raise ValueError(f"unsupported model state for {dtype} weights")
        self.reference: Any = None
        if defer_cpu_copy:
            if not isinstance(dtype, tuple):
                raise TypeError("deferred state requires byte comparisons")
            self._lock = Lock()
            self._digest = _digest(values)
        else:
            self.reference = torch.cat(values)

    def _snapshot(self, model: Any) -> dict[str, Any]:
        state = dict(model.state_dict())
        if self.include_buffers:
            # Rotary frequencies can affect generation without being persisted.
            for name, value in model.named_buffers():
                state.setdefault(name, value.detach())
        # Do not let reshape materialize an entire non-contiguous parameter.
        if self._deferred and any(
            not tensor.is_contiguous() for tensor in state.values()
        ):
            return {}
        return state

    def matches(self, torch: Any, model: Any, device: Any) -> bool:
        if not _plain_layers(torch, model, self._allowed_hook):
            return False
        if self.layers != [(name, id(layer)) for name, layer in model.named_modules()]:
            return False
        state = self._snapshot(model)
        if self.layout != [
            (name, value.shape, value.dtype) for name, value in state.items()
        ]:
            return False
        values = _values(torch, state, device, self.dtype)
        if not values:
            return False
        if self._deferred:
            return self._match_chunks(torch, values)
        self.reference = self.reference.to(device)
        # Several types are compared as bytes, one type as values of up to 4 bytes.
        width = 1 if isinstance(self.dtype, tuple) else 4
        return _same_values(torch, values, self.reference, _CHUNK_BYTES // width)

    def round_to(self, torch: Any, dtype: Any) -> None:
        """Expect the saved values in a smaller type, as after ``model.to(dtype)``."""
        if self._deferred or isinstance(self.dtype, tuple):
            raise TypeError("only a state with one saved type can be rounded")
        self.layout = [
            (name, shape, dtype if saved == self.dtype else saved)
            for name, shape, saved in self.layout
        ]
        self.reference = self.reference.to(dtype)
        self.dtype = dtype

    def _match_chunks(self, torch: Any, values: list[Any]) -> bool:
        # A single flattened byte tensor can exceed the MPS dimension limit.
        # Save device chunks only after verifying the initial CPU snapshot.
        with self._lock:
            chunks = _chunks(torch, values, _CHUNK_BYTES)
            if self.reference is None:
                candidate = tuple(chunks)
                if _digest(candidate) != self._digest:
                    return False
                self.reference = candidate
                return True
            return all(
                torch.equal(saved, live)
                for saved, live in zip(self.reference, chunks, strict=True)
            )


def _digest(values: Iterable[Any]) -> bytes:
    digest = hashlib.sha256()
    for value in values:
        for chunk in value.split(_CHUNK_BYTES):
            digest.update(chunk.detach().cpu().numpy())
    return digest.digest()


def _position_weights(torch: Any, count: int, device: Any, start: int = 0) -> Any:
    """Give each position from ``start`` an odd weight of its own below 2**33.

    Both steps only permute the 32-bit numbers, so no weight comes twice. They also
    break up the even spacing, which would hide a change of 1, -2, 1 in a row.
    """
    mask = 2**32 - 1
    x = torch.arange(start, start + count, dtype=torch.int64, device=device)
    x.mul_(0x5BD1E995).bitwise_and_(mask)
    x.bitwise_xor_(x >> 15).mul_(0x2C1B3C6D).bitwise_and_(mask)
    return x.bitwise_xor_(x >> 13).mul_(2).add_(1)


def checksums(torch: Any, tensors: Iterable[Any]) -> list[int]:
    """Sum the content of contiguous tensors on their device, one number per chunk.

    A write through ``.data`` leaves the version counter alone, so a guard has to
    read the values. This neither keeps a second copy of them nor sends them to the
    CPU, and all sums arrive in one transfer. Every device returns the same numbers.
    Tensors on two devices raise a RuntimeError.

    The sums wrap at 2**64. One changed word always shows, because its weight is
    odd. So does an exchange of two words in a chunk: words are at most 32 bits
    wide, and their weights differ by less than 2**33. The order of the sums covers
    an exchange between chunks or tensors.

    Several changes at once can cancel out. The clearest case is a flipped sign of
    two FP32 numbers that had the same sign: it stays hidden if their weights add up
    to 2**33, as 140 of the 5.5e11 pairs in a full chunk do, for example positions
    18241 and 42373. This does not protect against somebody who aims for a collision.
    """
    parts: list[Any] = []  # the sums of the blocks, on the device
    owners: list[int] = []  # the chunk of each block
    count = 0
    # New memory per block can leave the CPU heap at twice the weights. That includes
    # the copy that PyTorch makes to multiply two integer types.
    scratch: dict[int, tuple[Any, Any]] = {}
    later: tuple[int, Any] = (0, None)  # the last block that was not the first
    for tensor in tensors:
        word = {1: torch.uint8, 2: torch.int16}.get(tensor.itemsize, torch.int32)
        words = tensor.detach().reshape(-1).view(word)
        chunks = words.split(_CHUNK_ITEMS)
        large = _CHUNK_ITEMS if tensor.device.type == "cpu" else _LARGE_ITEMS
        size = min(_CHUNK_ITEMS, _BLOCK_ITEMS if words.numel() < large else large)
        if size not in scratch:
            weight = _position_weights(torch, size, tensor.device)
            scratch[size] = weight, torch.empty_like(weight)
        first, product = scratch[size]
        for start in range(0, max(1, chunks[0].numel()), size):
            if start and start != later[0]:
                later = start, _position_weights(torch, size, tensor.device, start)
            weight = later[1] if start else first
            for index, chunk in enumerate(chunks, count):
                block = chunk[start : start + size]
                n = block.numel()
                if n or not start:
                    parts.append(product[:n].copy_(block).mul_(weight[:n]).sum())
                    owners.append(index)
        count += len(chunks)
    sums = [0] * count
    for owner, part in zip(owners, torch.stack(parts).tolist() if parts else []):
        sums[owner] += part
    return [(total + 2**63) % 2**64 - 2**63 for total in sums]


class Float32State(FloatingState):
    """Match only models whose packed checkpoint requires FP32 tensors."""

    def __init__(self, torch: Any, model: Any, *, device: Any = None) -> None:
        super().__init__(torch, model, dtype=torch.float32, device=device)


def _raw_values(
    state: dict[str, Any], device: Any, dtype: Any
) -> list[Any] | None:
    allowed = dtype if isinstance(dtype, tuple) else (dtype,)
    values = []
    for name, value in state.items():
        if name.endswith(".num_batches_tracked"):
            continue
        if value.device != device or value.dtype not in allowed:
            return None
        values.append(value)
    return values


def _tensor_meta(tensors: list[Any]) -> list[tuple[Any, ...]]:
    return [
        (
            int(t.data_ptr()),
            t.shape,
            t.stride(),
            t.dtype,
            t.device,
            t.is_neg(),
            None if t.is_inference() else t._version,
        )
        for t in tensors
    ]


class FingerprintState:
    """Track parameters and buffers without a second weight copy, via WeightFingerprint.

    Computes ``checksums`` at init (zero extra full-weight copy) and lazily arms
    ``ModelWatch`` on the model's child modules (ignoring root hook metadata such as
    ``model.tinyfused``) plus ``WeightFingerprint`` (single-launch device hash catching
    in-place ``.data`` writes). Any structural or pointer change (such as
    ``load_state_dict(..., assign=True)``) re-runs the full layer/layout/dtype/device
    and checksum check before re-arming.
    """

    def __init__(
        self,
        torch: Any,
        model: Any,
        *,
        dtype: Any,
        device: Any = None,
        include_buffers: bool = False,
        allowed_hook: Callable[[Any], bool] | None = None,
        round_dtypes: tuple[Any, ...] = (),
    ) -> None:
        self.dtype = dtype
        self.include_buffers = include_buffers
        self._allowed_hook = allowed_hook
        self.layers = [(name, id(layer)) for name, layer in model.named_modules()]
        state = self._snapshot(model)
        self.layout = [
            (name, value.shape, value.dtype) for name, value in state.items()
        ]
        values = _raw_values(state, model.device if device is None else device, dtype)
        if not values or not stores_values(*values):
            raise ValueError(f"unsupported model state for {dtype} weights")
        self._init_sums = checksums(torch, values)
        self._rounded_sums: dict[Any, list[int]] = {
            target: checksums(torch, (v.to(target) for v in values))
            for target in round_dtypes
            if target != dtype
        }
        self._lock = Lock()
        self._fp: WeightFingerprint | None = None
        self._fp_native = False
        self._fp_device: Any = None
        self._watch: Any = None
        self._watch_root: Any = None
        self._root_children: list[tuple[str, int]] = []
        self._root_params: list[tuple[str, int]] = []
        self._root_buffers: list[tuple[str, int]] = []
        self._root_tensors: list[Any] = []
        self._root_meta: list[tuple[Any, ...]] = []

    def _snapshot(self, model: Any) -> dict[str, Any]:
        state = dict(model.state_dict())
        if self.include_buffers:
            for name, value in model.named_buffers():
                state.setdefault(name, value.detach())
        return state

    def _clear_fast(self) -> None:
        self._fp = None
        self._fp_native = False
        self._fp_device = None
        self._watch = None
        self._watch_root = None
        self._root_children = []
        self._root_params = []
        self._root_buffers = []
        self._root_tensors = []
        self._root_meta = []

    def _arm_fast(
        self, torch: Any, model: Any, values: list[Any], device: Any
    ) -> None:
        from ._model_watch import ModelWatch

        fp = WeightFingerprint(torch, values)
        # Watch only the child submodules so drop-in metadata on the root
        # (such as ``model.tinyfused["calls"]``) never invalidates pywatch.
        watch_root = torch.nn.ModuleList(model._modules.values())
        watch = ModelWatch(lambda _m: True, lambda _m: True, copies=True)
        entry = watch.learn(watch_root)
        if not entry.accepted:
            self._clear_fast()
            return
        entry.plan = True
        root_tensors = [
            v
            for v in (*model._parameters.values(), *model._buffers.values())
            if v is not None
        ]
        self._fp = fp
        self._fp_native = fp._mode in ("cuda_native", "mps")
        self._fp_device = device
        self._watch = watch
        self._watch_root = watch_root
        self._root_children = [(k, id(v)) for k, v in model._modules.items()]
        self._root_params = [(k, id(v)) for k, v in model._parameters.items()]
        self._root_buffers = [(k, id(v)) for k, v in model._buffers.items()]
        self._root_tensors = root_tensors
        self._root_meta = _tensor_meta(root_tensors) if root_tensors else []

    def _same_root(self, model: Any) -> bool:
        if [(k, id(v)) for k, v in model._modules.items()] != self._root_children:
            return False
        if [(k, id(v)) for k, v in model._parameters.items()] != self._root_params:
            return False
        if [(k, id(v)) for k, v in model._buffers.items()] != self._root_buffers:
            return False
        return (
            not self._root_tensors
            or _tensor_meta(self._root_tensors) == self._root_meta
        )

    def _can_upgrade_cuda(self, device: Any) -> bool:
        if self._fp_native or getattr(device, "type", None) != "cuda":
            return False
        from ._model_watch import pywatch_handle

        pw = pywatch_handle()
        return pw is not None and pw.fp_create is not None

    def _fast_start(
        self, torch: Any, model: Any, device: Any
    ) -> Callable[[], bool] | None:
        fp = self._fp
        if (
            fp is None
            or self._watch is None
            or device != self._fp_device
            or self._can_upgrade_cuda(device)
        ):
            return None
        if not no_global_hooks(torch):
            return lambda: False
        if not self._same_root(model) or self._watch.known(self._watch_root) is None:
            return None
        return fp.start()

    def _slow_matches(self, torch: Any, model: Any, device: Any) -> bool:
        if not _plain_layers(torch, model, self._allowed_hook):
            self._clear_fast()
            return False
        if self.layers != [(name, id(layer)) for name, layer in model.named_modules()]:
            self._clear_fast()
            return False
        state = self._snapshot(model)
        if self.layout != [
            (name, value.shape, value.dtype) for name, value in state.items()
        ]:
            self._clear_fast()
            return False
        values = _raw_values(state, device, self.dtype)
        if not values or not stores_values(*values):
            self._clear_fast()
            return False
        if checksums(torch, values) != self._init_sums:
            self._clear_fast()
            return False
        self._arm_fast(torch, model, values, device)
        return True

    def round_to(self, torch: Any, dtype: Any) -> None:
        """Expect the saved values in a smaller type, as after ``model.to(dtype)``."""
        with self._lock:
            if isinstance(self.dtype, tuple) or dtype not in self._rounded_sums:
                raise TypeError("only a state with precomputed rounded sums can round")
            self.layout = [
                (name, shape, dtype if saved == self.dtype else saved)
                for name, shape, saved in self.layout
            ]
            self._init_sums = self._rounded_sums.pop(dtype)
            self.dtype = dtype
            self._clear_fast()

    def start(self, torch: Any, model: Any, device: Any) -> Callable[[], bool]:
        """Queue the comparison on the device and return the function that waits for the answer.

        It compares the weights as they are at this point of the current stream, like ``matches``.
        Consume the answer exactly once, before starting the engine.
        """
        with self._lock:
            fast = self._fast_start(torch, model, device)
            if fast is not None:
                return fast
            same = self._slow_matches(torch, model, device)
            return lambda: same

    def matches(self, torch: Any, model: Any, device: Any) -> bool:
        return self.start(torch, model, device)()


def run_checked(
    hooks: Any, record: dict[str, Any], where: str, same: Callable[[], bool], call: Callable[[], Any]
) -> tuple[bool, Any]:
    """Finish the pending weight check before calling the engine.

    Only (False, None) permits delegation. Once the engine starts, its
    result or failure belongs to this call and must never be replayed.
    """
    if not same():
        return False, None
    try:
        result = call()
    except Exception as exc:
        hooks.accelerator_failed(record, exc, where)
        raise
    hooks.count_accelerated(record)
    return True, result


class Float32FingerprintState(FingerprintState):
    """Fingerprint-backed FP32 state guard without a second GPU weight copy."""

    def __init__(self, torch: Any, model: Any, *, device: Any = None) -> None:
        super().__init__(torch, model, dtype=torch.float32, device=device)


@cache
def _shader() -> Any:
    import torch

    return torch.mps.compile_shader(_DIFFER)


def _metal_comparable(torch: Any, live: list[Any], saved: Any) -> bool:
    return (
        saved.element_size() == 4
        and hasattr(torch.mps, "compile_shader")
        and sum(x.numel() for x in live) == saved.numel()
        and stores_values(saved, *live)
        and all(x.is_contiguous() for x in live)
    )


def metal_flag(live: list[Any], saved: Any) -> Any:
    """Compare flat tensors on Metal with their joined copy, in place and bit by bit.

    MPS needs three times as long for the same comparison, because it writes
    temporary tensors. The result is a tensor with one value, which is not zero
    after a difference. It is None if the shader cannot compare these tensors.
    """
    if str(saved.device).partition(":")[0] != "mps":
        return None
    import torch

    if not _metal_comparable(torch, live, saved):
        return None
    flag = torch.zeros(1, dtype=torch.int32, device=saved.device)
    offset = 0
    for x in live:
        copy = saved[offset : offset + x.numel()]
        offset += x.numel()
        quads = x.numel() // 4
        if quads:
            _shader().quads(x, copy, flag, threads=quads)
        if x.numel() % 4:
            _shader().words(
                x[quads * 4 :], copy[quads * 4 :], flag, threads=x.numel() % 4
            )
    return flag


def _same_values(torch: Any, values: list[Any], reference: Any, limit: int) -> bool:
    """Compare with the joined reference on its device and wait for it once."""
    flag = metal_flag(values, reference)
    if flag is not None:
        return not flag.item()
    different = []
    offset = 0
    for current in _chunks(torch, values, limit):
        end = offset + current.numel()
        different.append((current != reference[offset:end]).any())
        offset = end
    return offset == reference.numel() and not bool(torch.stack(different).any())


def _chunks(torch: Any, values: list[Any], limit: int) -> Iterator[Any]:
    """Bound both the concatenation and the scratch buffer of a comparison."""
    pending: list[Any] = []
    remaining = limit
    for value in values:
        while value.numel() >= remaining:
            pending.append(value[:remaining])
            yield torch.cat(pending)
            value = value[remaining:]
            pending = []
            remaining = limit
        if value.numel():
            pending.append(value)
            remaining -= value.numel()
    if pending:
        yield torch.cat(pending)


def _values(
    torch: Any, state: dict[str, Any], device: Any, dtype: Any
) -> list[Any] | None:
    values = []
    for name, value in state.items():
        if name.endswith(".num_batches_tracked"):
            continue
        mixed = isinstance(dtype, tuple)
        if value.device != device or value.dtype not in (dtype if mixed else (dtype,)):
            return None
        flat = value.reshape(-1)
        # Compare mixed FP32 and reduced-precision state without promoting it.
        values.append(flat.contiguous().view(torch.uint8) if mixed else flat)
    return values


_HASH28_BATCH = 28
_HASH28 = """
#include <metal_stdlib>
using namespace metal;

inline uint mix32(uint x) {
    x = x * 0x5BD1E995u;
    x = (x ^ (x >> 15)) * 0x2C1B3C6Du;
    return (x ^ (x >> 13)) | 1u;
}

inline uint load_u32_unaligned(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline void hash_bytes(device const uchar* raw, uint nb, uint seed, uint tid, uint grid,
                       thread uint& a0, thread uint& a1, thread uint& a2) {
    uint nw = nb >> 2;
    uint q = nw >> 2;
    uint s = seed >> 1;
    if ((seed & 1u) == 0u) {
        device const packed_uint4* pq = (device const packed_uint4*)raw;
        for (uint i = tid; i < q; i += grid) {
            uint4 v = uint4(pq[i]);
            uint base = (i << 2) + s;
            uint m0 = v.x * mix32(base);
            uint m1 = v.y * mix32(base + 1u);
            uint m2 = v.z * mix32(base + 2u);
            uint m3 = v.w * mix32(base + 3u);
            a0 += m0 + m1 + m2 + m3;
            a1 += v.x * mix32(base ^ 0x9E3779B9u)
                + v.y * mix32((base + 1u) ^ 0x9E3779B9u)
                + v.z * mix32((base + 2u) ^ 0x9E3779B9u)
                + v.w * mix32((base + 3u) ^ 0x9E3779B9u);
            a2 ^= (m0 ^ (v.x >> 16)) + (m1 ^ (v.y >> 16))
                + (m2 ^ (v.z >> 16)) + (m3 ^ (v.w >> 16));
        }
        uint rem_w = q << 2;
        device const uint* pw = (device const uint*)raw;
        for (uint i = rem_w + tid; i < nw; i += grid) {
            uint w = pw[i];
            uint idx = i + s;
            uint m = w * mix32(idx);
            a0 += m;
            a1 += w * mix32(idx ^ 0x9E3779B9u);
            a2 ^= m ^ (w >> 16);
        }
    } else {
        for (uint i = tid; i < nw; i += grid) {
            uint w = load_u32_unaligned(raw + (i << 2));
            uint idx = i + s;
            uint m = w * mix32(idx);
            a0 += m;
            a1 += w * mix32(idx ^ 0x9E3779B9u);
            a2 ^= m ^ (w >> 16);
        }
    }
    if (tid == 0u) {
        uint tail = nb & 3u;
        if (tail) {
            uint w = 0u;
            uint base_b = nw << 2;
            for (uint b = 0u; b < tail; ++b) {
                w |= uint(raw[base_b + b]) << (b * 8u);
            }
            uint idx = nw + s;
            uint m = w * mix32(idx);
            a0 += m;
            a1 += w * mix32(idx ^ 0x9E3779B9u);
            a2 ^= m ^ (w >> 16);
        }
    }
}

kernel void hash28(
    device const uchar* b0  [[buffer(0)]],  device const uchar* b1  [[buffer(1)]],
    device const uchar* b2  [[buffer(2)]],  device const uchar* b3  [[buffer(3)]],
    device const uchar* b4  [[buffer(4)]],  device const uchar* b5  [[buffer(5)]],
    device const uchar* b6  [[buffer(6)]],  device const uchar* b7  [[buffer(7)]],
    device const uchar* b8  [[buffer(8)]],  device const uchar* b9  [[buffer(9)]],
    device const uchar* b10 [[buffer(10)]], device const uchar* b11 [[buffer(11)]],
    device const uchar* b12 [[buffer(12)]], device const uchar* b13 [[buffer(13)]],
    device const uchar* b14 [[buffer(14)]], device const uchar* b15 [[buffer(15)]],
    device const uchar* b16 [[buffer(16)]], device const uchar* b17 [[buffer(17)]],
    device const uchar* b18 [[buffer(18)]], device const uchar* b19 [[buffer(19)]],
    device const uchar* b20 [[buffer(20)]], device const uchar* b21 [[buffer(21)]],
    device const uchar* b22 [[buffer(22)]], device const uchar* b23 [[buffer(23)]],
    device const uchar* b24 [[buffer(24)]], device const uchar* b25 [[buffer(25)]],
    device const uchar* b26 [[buffer(26)]], device const uchar* b27 [[buffer(27)]],
    device const uint* meta [[buffer(28)]],
    device atomic_uint* out [[buffer(29)]],
    uint tid [[thread_position_in_grid]],
    uint tpg [[threads_per_threadgroup]],
    uint lid [[thread_position_in_threadgroup]],
    uint grid [[threads_per_grid]])
{
    uint a0 = 0u, a1 = 0u, a2 = 0u;
    if (meta[0])  hash_bytes(b0,  meta[0],  meta[28], tid, grid, a0, a1, a2);
    if (meta[1])  hash_bytes(b1,  meta[1],  meta[29], tid, grid, a0, a1, a2);
    if (meta[2])  hash_bytes(b2,  meta[2],  meta[30], tid, grid, a0, a1, a2);
    if (meta[3])  hash_bytes(b3,  meta[3],  meta[31], tid, grid, a0, a1, a2);
    if (meta[4])  hash_bytes(b4,  meta[4],  meta[32], tid, grid, a0, a1, a2);
    if (meta[5])  hash_bytes(b5,  meta[5],  meta[33], tid, grid, a0, a1, a2);
    if (meta[6])  hash_bytes(b6,  meta[6],  meta[34], tid, grid, a0, a1, a2);
    if (meta[7])  hash_bytes(b7,  meta[7],  meta[35], tid, grid, a0, a1, a2);
    if (meta[8])  hash_bytes(b8,  meta[8],  meta[36], tid, grid, a0, a1, a2);
    if (meta[9])  hash_bytes(b9,  meta[9],  meta[37], tid, grid, a0, a1, a2);
    if (meta[10]) hash_bytes(b10, meta[10], meta[38], tid, grid, a0, a1, a2);
    if (meta[11]) hash_bytes(b11, meta[11], meta[39], tid, grid, a0, a1, a2);
    if (meta[12]) hash_bytes(b12, meta[12], meta[40], tid, grid, a0, a1, a2);
    if (meta[13]) hash_bytes(b13, meta[13], meta[41], tid, grid, a0, a1, a2);
    if (meta[14]) hash_bytes(b14, meta[14], meta[42], tid, grid, a0, a1, a2);
    if (meta[15]) hash_bytes(b15, meta[15], meta[43], tid, grid, a0, a1, a2);
    if (meta[16]) hash_bytes(b16, meta[16], meta[44], tid, grid, a0, a1, a2);
    if (meta[17]) hash_bytes(b17, meta[17], meta[45], tid, grid, a0, a1, a2);
    if (meta[18]) hash_bytes(b18, meta[18], meta[46], tid, grid, a0, a1, a2);
    if (meta[19]) hash_bytes(b19, meta[19], meta[47], tid, grid, a0, a1, a2);
    if (meta[20]) hash_bytes(b20, meta[20], meta[48], tid, grid, a0, a1, a2);
    if (meta[21]) hash_bytes(b21, meta[21], meta[49], tid, grid, a0, a1, a2);
    if (meta[22]) hash_bytes(b22, meta[22], meta[50], tid, grid, a0, a1, a2);
    if (meta[23]) hash_bytes(b23, meta[23], meta[51], tid, grid, a0, a1, a2);
    if (meta[24]) hash_bytes(b24, meta[24], meta[52], tid, grid, a0, a1, a2);
    if (meta[25]) hash_bytes(b25, meta[25], meta[53], tid, grid, a0, a1, a2);
    if (meta[26]) hash_bytes(b26, meta[26], meta[54], tid, grid, a0, a1, a2);
    if (meta[27]) hash_bytes(b27, meta[27], meta[55], tid, grid, a0, a1, a2);
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_xor(a2);
    threadgroup uint s0[8];
    threadgroup uint s1[8];
    threadgroup uint s2[8];
    uint lane = lid & 31u;
    uint sg = lid >> 5;
    if (lane == 0u) { s0[sg] = a0; s1[sg] = a1; s2[sg] = a2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint t0 = 0u, t1 = 0u, t2 = 0u;
        uint nsg = (tpg + 31u) >> 5;
        for (uint k = 0u; k < nsg; ++k) { t0 += s0[k]; t1 += s1[k]; t2 ^= s2[k]; }
        atomic_fetch_add_explicit(&out[0], t0, memory_order_relaxed);
        atomic_fetch_add_explicit(&out[1], t1, memory_order_relaxed);
        atomic_fetch_xor_explicit(&out[2], t2, memory_order_relaxed);
    }
}
"""


@cache
def _hash_shader() -> Any:
    import torch

    return torch.mps.compile_shader(_HASH28)


def _byte_views_same_device(tensors: list[Any], dev_type: str) -> list[tuple[int, Any]] | None:
    if not tensors or not stores_values(*tensors):
        return None
    dev = tensors[0].device
    if dev.type != dev_type:
        return None
    out: list[tuple[int, Any]] = []
    for idx, t in enumerate(tensors):
        if t.device != dev or not t.is_contiguous():
            return None
        nb = t.numel() * t.element_size()
        if nb >= (1 << 32):
            return None
        if nb > 0:
            out.append((idx, t.detach().reshape(-1).view(sys.modules["torch"].uint8)))
    return out


def _in_memory_order(tensor: Any) -> Any:
    """Return the same values as they lie in memory. ``pytorch_model.bin`` of CLIP holds a transposed matrix, which is not contiguous as it is."""
    if tensor.is_contiguous():
        return tensor
    return tensor.permute(sorted(range(tensor.dim()), key=tensor.stride().__getitem__, reverse=True))


class WeightFingerprint:
    """Fast same-device byte-exact content guard for inference-mode tensors without versions.

    - On MPS: 28-buffer-per-dispatch Metal shader (96-bit position-weighted sum/xor,
      zero extra weight copies).
    - On CUDA: single-launch native ``tf_cuda_core_fp_check`` (192-bit position-weighted
      sum/xor on the active stream) when loaded, otherwise falls back to ``checksums``.
    - Everywhere else: falls back cleanly to ``checksums``.
    """

    def __init__(self, torch: Any, tensors: list[Any]) -> None:
        self._torch = torch
        self._tensors = [*map(_in_memory_order, tensors)]
        self._lock = Lock()
        self._mode = "fallback"
        self._mps_batches: list[tuple[list[Any], Any, int]] = []
        self._mps_out: Any = None
        self._mps_expected: list[int] = []
        self._cuda_handle = 0
        self._cuda_free: Callable[[int], None] | None = None
        self._cuda_check: Callable[[int, int], int] | None = None
        self._cuda_start: Callable[[int, int], int] | None = None
        self._cuda_finish: Callable[[int, int], int] | None = None
        self._cuda_dev: Any = None
        self._fallback_sums: list[int] | None = None
        self._init_backend()

    def _init_backend(self) -> None:
        if not self._tensors:
            self._mode = "empty"
            return
        dev_type = self._tensors[0].device.type
        if dev_type == "mps" and self._try_init_mps():
            return
        if dev_type == "cuda" and self._try_init_cuda():
            return
        self._fallback_sums = checksums(self._torch, self._tensors)

    def _try_init_mps(self) -> bool:
        if not hasattr(self._torch.mps, "compile_shader"):
            return False
        views = _byte_views_same_device(self._tensors, "mps")
        if views is None:
            return False
        if not views:
            self._mode = "empty"
            return True
        dev = views[0][1].device
        indexed = sorted(views, key=lambda p: p[1].numel(), reverse=True)
        with self._torch.inference_mode(False), self._torch.no_grad():
            dummy = self._torch.zeros(1, dtype=self._torch.uint8, device=dev)
            self._mps_out = self._torch.zeros(3, dtype=self._torch.int32, device=dev)
            batches: list[tuple[list[Any], Any, int]] = []
            for start in range(0, len(indexed), _HASH28_BATCH):
                chunk = indexed[start : start + _HASH28_BATCH]
                pad = _HASH28_BATCH - len(chunk)
                bufs = [v for _, v in chunk] + [dummy] * pad
                nbs = [v.numel() for _, v in chunk] + [0] * pad
                seeds = [
                    ((((idx + 1) * 1000003) & 0x7FFFFFFF) << 1)
                    | int((v.storage_offset() & 3) != 0)
                    for idx, v in chunk
                ] + [0] * pad
                meta = self._torch.tensor(
                    nbs + seeds, dtype=self._torch.uint32, device=dev
                )
                max_q = max(nb >> 4 for nb in nbs)
                nt = min(max(256, ((max_q + 255) // 256) * 256), 16384)
                batches.append((bufs, meta, nt))
        self._mps_batches = batches
        self._mps_expected = self._eval_mps()
        self._mode = "mps"
        return True

    def _try_init_cuda(self) -> bool:
        from ._model_watch import pywatch_handle

        pw = pywatch_handle()
        if pw is None or pw.fp_create is None or pw.fp_check is None or pw.fp_free is None:
            return False
        if not stores_values(*self._tensors):
            return False
        dev = self._tensors[0].device
        if any(t.device != dev or not t.is_contiguous() for t in self._tensors):
            return False
        ptrs: list[int] = []
        nbytes: list[int] = []
        for t in self._tensors:
            nb = t.numel() * t.element_size()
            if nb > 0:
                ptrs.append(int(t.data_ptr()))
                nbytes.append(nb)
        if not ptrs:
            self._mode = "empty"
            return True
        stream = int(self._torch.cuda.current_stream(dev).cuda_stream)
        handle = pw.fp_create(ptrs, nbytes, stream)
        if not handle:
            return False
        self._cuda_handle = handle
        self._cuda_check = pw.fp_check
        self._cuda_start = pw.fp_start
        self._cuda_finish = pw.fp_finish
        self._cuda_free = pw.fp_free
        self._cuda_dev = dev
        self._mode = "cuda_native"
        return True

    def _eval_mps(self) -> list[int]:
        lib = _hash_shader()
        out = self._mps_out
        with self._torch.inference_mode(False), self._torch.no_grad():
            out.zero_()
            for bufs, meta, nt in self._mps_batches:
                lib.hash28(*bufs, meta, out, threads=nt, group_size=256)
            return list(out.tolist())

    def unchanged(self) -> bool:
        if self._mode == "empty":
            return True
        if self._mode == "mps":
            with self._lock:
                return self._eval_mps() == self._mps_expected
        if self._mode == "cuda_native" and self._cuda_check is not None:
            stream = int(self._torch.cuda.current_stream(self._cuda_dev).cuda_stream)
            rc = self._cuda_check(self._cuda_handle, stream)
            if rc >= 0:
                return rc == 1
        try:
            if self._fallback_sums is None:
                return False
            return checksums(self._torch, self._tensors) == self._fallback_sums
        except RuntimeError:
            return False

    def start(self) -> Callable[[], bool]:
        """``unchanged`` in two halves. Only the card can work ahead: elsewhere the answer is ready here."""
        begin, finish = self._cuda_start, self._cuda_finish
        if self._mode == "cuda_native" and begin is not None and finish is not None:
            stream = int(self._torch.cuda.current_stream(self._cuda_dev).cuda_stream)
            if ticket := begin(self._cuda_handle, stream):

                def answer() -> bool:
                    nonlocal ticket
                    rc = finish(self._cuda_handle, ticket)
                    ticket = 0  # a second question fails, and never reads the check of another call
                    return rc == 1

                return answer
        same = self.unchanged()
        return lambda: same

    def __del__(self) -> None:
        h = getattr(self, "_cuda_handle", 0)
        free = getattr(self, "_cuda_free", None)
        if h and free is not None:
            self._cuda_handle = 0
            free(h)
