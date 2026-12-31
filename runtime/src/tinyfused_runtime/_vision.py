# SPDX-License-Identifier: MIT
"""Decide whether a ViT pack and a live Transformers model are the same network."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from itertools import chain
from types import FunctionType
from typing import Any
from weakref import ref

from ._gradients import answered_with
from ._model_watch import Entry, ModelWatch, SameLayers, pywatch_handle
from ._torch_state import WeightFingerprint, checksums, no_global_hooks, runs_now

# The numbers of the packers. The packers store every other name as exact GELU.
_ACTIVATIONS = {
    "gelu": 0,
    "quick_gelu": 1,
    "gelu_pytorch_tanh": 2,
    "gelu_new": 2,
    "gelu_fast": 2,
}


def _encoder(config: Any, packed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    return {
        "hidden_act": (_ACTIVATIONS.get(config.hidden_act), packed["act_type"]),
        "hidden_size": (config.hidden_size, packed["hidden_dim"]),
        "layer_norm_eps": (config.layer_norm_eps, packed["ln_eps"]),
        "num_attention_heads": (config.num_attention_heads, packed["num_heads"]),
        "num_hidden_layers": (config.num_hidden_layers, packed["num_layers"]),
        "patch_size": (config.patch_size, packed["patch_size"]),
    }


def _contrastive(config: Any, packed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    return {
        **_encoder(config, packed),
        "image_size": (config.image_size, packed["base_img_h"]),
        "intermediate_size": (config.intermediate_size, packed["mlp_dim"]),
    }


def _text_tower(config: Any, packed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    return {
        "hidden_act": (_ACTIVATIONS.get(config.hidden_act), packed["act_type"]),
        "hidden_size": (config.hidden_size, packed["hidden_dim"]),
        "layer_norm_eps": (config.layer_norm_eps, packed["ln_eps"]),
        "num_attention_heads": (config.num_attention_heads, packed["num_heads"]),
        "num_hidden_layers": (config.num_hidden_layers, packed["num_layers"]),
        "intermediate_size": (config.intermediate_size, packed["mlp_dim"]),
        "vocab_size": (config.vocab_size, packed["vocab_size"]),
        "max_position_embeddings": (config.max_position_embeddings, packed["max_pos"]),
    }


def _vit_cls(config: Any, packed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    fields = {
        **_encoder(config, packed),
        "image_size": (config.image_size, packed["base_img_h"]),
        "intermediate_size": (config.intermediate_size, packed["mlp_dim"]),
    }
    if packed.get("head_type") == 5:
        fields["num_labels"] = (getattr(config, "num_labels", None), packed["proj_dim"])
    return fields


def _dinov3(config: Any, packed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    return {
        **_encoder(config, packed),
        "intermediate_size": (config.intermediate_size, packed["mlp_dim"]),
        "num_register_tokens": (
            getattr(config, "num_register_tokens", 0),
            packed.get("num_register_tokens", 0),
        ),
        "rope_theta": (
            float(getattr(config, "rope_theta", 100.0)),
            float(packed.get("rope_theta", 100.0)),
        ),
        "use_gated_mlp": (
            int(bool(getattr(config, "use_gated_mlp", False))),
            int(packed.get("use_gated_mlp", 0)),
        ),
    }


# Sizes of the neck and the head in the released models. Others gave wrong results.
_DEPTH_SIZES = (
    ((48, 96, 192, 384), 64, 32),
    ((96, 192, 384, 768), 128, 32),
    ((256, 512, 1024, 1024), 256, 32),
)


def _depth(config: Any, packed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    backbone = config.backbone_config
    metric = config.depth_estimation_type == "metric"
    # Number 0 is the input of the first layer, which the kernels do not give out.
    outputs = [int(i) % (backbone.num_hidden_layers + 1) for i in backbone.out_indices]
    neck = tuple(config.neck_hidden_sizes)
    sizes = (neck, config.fusion_hidden_size, config.head_hidden_size)
    return {
        "neck and head sizes": (sizes in _DEPTH_SIZES, True),
        "backbone apply_layernorm": (backbone.apply_layernorm, True),
        "backbone out_indices": (
            [i - 1 if i else None for i in outputs],
            list(packed["dpt_tap_layers"]),
        ),
        "backbone reshape_hidden_states": (backbone.reshape_hidden_states, False),
        # The kernel reads the output of the last fusion stage.
        "head_in_index": (config.head_in_index in (-1, 3), True),
        "reassemble_factors": (list(config.reassemble_factors), [4, 2, 1, 0.5]),
        "depth_estimation_type": (int(metric), packed["dpt_is_metric"]),
        "max_depth": (config.max_depth, packed["dpt_max_depth"]),
    }


def _root(name: Any) -> str:
    return str(name).partition(".")[0]


# These packages wrap methods of the model libraries, or add some to PyTorch's layers.
_WRAPPERS = (
    "contextlib",
    "functools",
    "huggingface_hub",
    "kernels",
    "torch",
    "transformers",
)


def _patched(classes: Iterable[type]) -> str | None:
    """Name a method that code outside its library has put on one of the classes."""
    for cls in classes:
        home = (_root(cls.__module__), *_WRAPPERS)
        for name, value in vars(cls).items():
            while isinstance(value, FunctionType):
                source = _root(value.__globals__.get("__name__"))
                if source not in home and not source.startswith("tinyfused"):
                    return f"{cls.__name__}.{name}"
                value = getattr(value, "__wrapped__", None)
    return None


# What Transformers writes into the config of a loaded model without changing its layers.
# Saving sets the first ones. ModernBERT decides on its first call whether to compile
# parts of itself, and a classifier that gets labels names its loss. A call of the
# original does either one, so the kernels would never answer again.
_WRITTEN_BY_THE_LIBRARY = frozenset(
    (
        "architectures",
        "transformers_version",
        "_attn_implementation_autoset",
        "reference_compile",
        "problem_type",
    )
)


def _plain(value: Any) -> Any:
    """Return the fields of a config, without what the library itself changes in them."""
    if isinstance(value, Mapping):
        fields = value
    elif hasattr(value, "to_dict"):
        fields = vars(value)
    else:
        return value
    return {
        k: str(v).removeprefix("torch.") if str(k).endswith("dtype") else _plain(v)
        for k, v in fields.items()
        if k not in _WRITTEN_BY_THE_LIBRARY
    }


def vision_mismatch(kind: str, config: Any, packed: Mapping[str, Any]) -> str | None:
    """Name the first setting with which the pack computes another function.

    The packer reads ``config.json`` with defaults of its own, and the kernels know
    only some activations and only one form of the depth head. ``packed`` holds the
    values that the engine uses, ``config`` those of the model that was loaded.
    """
    if kind in ("clip", "siglip"):
        fields = _contrastive(config.vision_config, packed)
    elif kind in ("clip_text", "siglip_text"):
        tc = getattr(config, "text_config", config)
        fields = _text_tower(tc, packed)
    elif kind == "vit":
        fields = _vit_cls(config, packed)
    elif kind == "dinov3_vit":
        fields = _dinov3(config, packed)
    elif kind == "depth_anything":
        fields = _encoder(config.backbone_config, packed) | _depth(config, packed)
    else:
        fields = _encoder(config, packed)
    return next((name for name, (live, used) in fields.items() if live != used), None)


def _collectors() -> dict[str, Any]:
    """Return what collects hidden states and attentions in Transformers 5, if it is loaded."""
    module = sys.modules.get("transformers.utils.output_capturing")
    return getattr(module, "__dict__", {})


def _collects_now(library: Any) -> bool:
    """Tell whether a call around this one is collecting the outputs of the layers."""
    collector = getattr(library, "_active_collector", None)
    return collector is not None and bool(collector.get())


def _collects_outputs(hook: Any) -> bool:
    """Tell whether Transformers itself put this hook on a layer.

    It does nothing unless a call wants the outputs.
    """
    library = _collectors()
    code = getattr(library.get("install_output_capuring_hook"), "__code__", None)
    return (
        code is not None
        and getattr(hook, "__globals__", None) is library
        and any(part is getattr(hook, "__code__", 0) for part in code.co_consts)
    )


class _PackedLayers(SameLayers):
    """The same layers, also after a call for hidden states has left its hooks on them."""

    def __init__(self, model: Any, ignored: tuple[str, ...]) -> None:
        super().__init__(model, ignored=(*ignored, "_output_capturing_hooks_installed"))

    def _parts(self, model: Any) -> list[Any]:
        def kept(part: Any) -> Any:
            if type(part) is not list:
                return part
            return [
                x for x in part if type(x) is not tuple or not _collects_outputs(x[-1])
            ]

        return [*map(kept, super()._parts(model))]


def _fitted(window: tuple[Any, Any], stage: int | None, side: int) -> tuple[Any, Any]:
    """The shift and the size of a window after an input whose shorter side has so many patches. Each stage halves it, rounding up."""
    least = None if stage is None else -(-side >> stage)
    return window if least is None or least > window[1] else (0, least)


class SwinWindows:
    """The windows of Swin layers, which the original fits to its input and then leaves like that.

    Where a stage is no larger than a window, the first call takes the shift away for good. Kernels start from the layers as they
    were loaded. Both give the same output as long as an input would meet the same windows in both. ``NAMES`` is what a pack ignores.
    """

    NAMES = ("shift_size", "window_size")

    def __init__(self, root: Any, depths: Iterable[int]) -> None:
        stages = iter([stage for stage, depth in enumerate(depths) for _ in range(depth)])
        modules_fn = getattr(root, "modules", None)
        modules = () if modules_fn is None else modules_fn()
        self._places = [
            (vars(m), next(stages) if hasattr(type(m), "set_shift_and_window_size") else None)
            for m in modules
            if any(name in vars(m) for name in self.NAMES)
        ]
        self._loaded = [self._window(own) for own, _ in self._places]

    @staticmethod
    def _window(own: Mapping[str, Any]) -> tuple[Any, Any]:
        return own.get("shift_size"), own.get("window_size")

    def as_loaded(self, height: int, width: int) -> bool:
        """Whether an input of so many patches meets the same windows as in the layers that were loaded."""
        side = min(height, width)
        for (own, stage), loaded in zip(self._places, self._loaded, strict=True):
            now = self._window(own)
            if now != loaded and _fitted(now, stage, side) != _fitted(loaded, stage, side):
                return False
        return True

    def fit(self, height: int, width: int) -> None:
        """Leave the layers as the original does after an input of so many patches, for a larger one that comes later."""
        side = min(height, width)
        for own, stage in self._places:
            if stage is not None:
                now = self._window(own)
                fitted = _fitted(now, stage, side)
                if fitted != now:
                    own.update(zip(self.NAMES, fitted, strict=True))


def _quick_to_compare(live: Any, saved: Any) -> tuple[Any, Any]:
    """Two equal configs as the dictionaries behind them, anything else as it is.

    A config of Transformers 5 compares itself field by field and looks for another name of each one, which takes fifty times longer.
    """
    if hasattr(live, "__dict__") and type(live) is type(saved) and vars(live) == vars(saved):
        return vars(live), vars(saved)
    return live, saved


def _weight_layout(named: list[tuple[str, Any]]) -> list[tuple[str, Any, Any]]:
    return [(key, tensor.shape, tensor.dtype) for key, tensor in named]


def _members(model: Any, recurse: bool) -> list[tuple[str, Any]]:
    return list(chain(model.named_parameters(recurse=recurse), model.named_buffers(recurse=recurse)))


class PackedModel:
    """Tell whether a model still has the layers and weights that its pack was made from.

    Its configs must have the same values too, because Transformers reads some of them
    on every call. A backbone has a config of its own. PyTorch does not count writes
    through ``weight.data``, so even a hit in the layout cache needs a content check.

    A file-backed comparator can also validate a dtype conversion against the
    packed checkpoint. Otherwise the loading dtype and values have to match.
    """

    def __init__(
        self,
        torch: Any,
        model: Any,
        names: tuple[str, ...] = (),
        ignored: tuple[str, ...] = (),
        same_values: Callable[[], bool] | None = None,
    ) -> None:
        children = dict(model.named_children())
        self._parts = {n: x for n, x in children.items() if not names or n in names}
        self._lookup = type(model).__getattr__, type(model).__getattribute__
        # The hook puts its own attributes on the model, so only the parts are watched.
        self._root = torch.nn.ModuleList(self._parts.values())
        self._config = getattr(model, "config", None)
        found = [getattr(m, "config", None) for m in (model, *self._root.modules())]
        self._configs = list({id(c): c for c in found if c is not None}.values())
        self._settings = self._copied()
        self._cfg_pairs: list[tuple[dict[str, Any], dict[str, Any]]] | None = None
        self._cfg_live: list[Any] = []
        self._cfg_saved: list[Any] = []
        self._cfg_places: list[tuple[dict[str, Any], str, Any]] = []
        self._cfg_owners: list[tuple[Any, dict[str, Any]]] = []
        self._cfg_watched = False
        self._cfg_gen = 0
        self._init_config_fast()
        own = dict.fromkeys(b for m in self._root.modules() for b in type(m).__mro__)
        libraries = {_root(cls.__module__) for cls in own}
        entry = [c for c in type(model).__mro__ if _root(c.__module__) in libraries]
        if method := _patched((*own, *entry)):
            raise ValueError(f"{method} was replaced")
        self._torch = torch
        self._owner = ref(model)
        self._direct = None if names else self._direct_state(model)
        self._compare = same_values
        named = _members(self._root, True)
        self._layout = _weight_layout(named)
        self._sums = checksums(torch, [t for _, t in named]) if same_values is None else []
        self._entry: Entry | None = None  # the last answer that accepted the layers
        self._watch = ModelWatch(
            _PackedLayers(self._root, ignored), self._same_layout, copies=True
        )

    def watch_again(self) -> None:
        """Compare all of it in the next call, and watch from then on. For the first engine that brings a watcher."""
        self._init_config_fast()
        self._watch.clear()
        self._entry = None

    def _init_config_fast(self) -> None:
        self._cfg_gen = 0
        self._cfg_watched = False
        self._cfg_live, self._cfg_saved, self._cfg_places, self._cfg_owners = [], [], [], []
        if not all(
            not isinstance(c, Mapping) and hasattr(c, "__dict__")
            for c in self._configs
        ):
            self._cfg_pairs = None
            return
        pairs = [
            (vars(live), vars(saved))
            for live, saved in zip(self._configs, self._settings, strict=True)
        ]
        self._cfg_pairs = pairs
        # The configuration can acquire a different dictionary between reads.
        # Watch precisely the one whose contents we compare.
        self._cfg_owners = [
            (config, live) for config, (live, _) in zip(self._configs, pairs, strict=True)
        ]
        pw = pywatch_handle()
        if pw is not None:
            self._watch_config(pw, pairs)

    def _watch_config(self, pw: Any, pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
        to_watch: list[dict[str, Any]] = []
        non_dict: list[tuple[Any, Any, Any]] = []
        places: list[tuple[dict[str, Any], str, Any]] = []
        for live, saved in pairs:
            to_watch.append(live)
            for k, v in live.items():
                if type(v) is dict:
                    to_watch.append(v)
                    if any(isinstance(nv, (dict, list, set)) for nv in v.values()):
                        return
                elif isinstance(v, (list, set)) or hasattr(v, "__dict__"):
                    non_dict.append((v, *_quick_to_compare(v, saved.get(k))))
                else:
                    continue
                places.append((live, k, v))
        if all(pw.watch_dict(d) == 1 for d in to_watch):
            self._cfg_live = [live for _, live, _ in non_dict]
            self._cfg_saved = [saved for _, _, saved in non_dict]
            self._cfg_owners += [(config, own) for config, own, _ in non_dict if own is not config]
            self._cfg_places = places
            # The generation stays 0, which no watcher has, so the next check compares everything once more.
            self._cfg_watched = True

    def _same_owners(self) -> bool:
        """Whether every config still has the dictionary that is compared in its place."""
        look = object.__getattribute__  # that of Transformers takes six times longer
        for config, own in self._cfg_owners:  # noqa: SIM110 - in every call, and a generator takes twice as long
            if look(config, "__dict__") is not own:
                return False
        return True

    def _copied(self) -> list[Any]:
        # A config of diffusers is a frozen dict, which cannot be copied as it is.
        return [
            deepcopy(dict(c) if isinstance(c, Mapping) else c) for c in self._configs
        ]

    def _same_settings(self) -> bool:
        if not self._same_owners():
            self._init_config_fast()
            if not self._same_owners():
                return False
        if self._settings_match():
            return True
        if [*map(_plain, self._configs)] != [*map(_plain, self._settings)]:
            return False
        self._settings = self._copied()  # ``save_pretrained`` has written into them
        self._init_config_fast()
        return True

    def _settings_match(self) -> bool:
        pairs = self._cfg_pairs
        if pairs is None:
            return self._configs == self._settings
        pw = pywatch_handle()
        # Read before comparing. A concurrent write must invalidate the next answer.
        gen = pw.gen() if self._cfg_watched and pw is not None else 0
        if gen and gen == self._cfg_gen and self._cfg_live == self._cfg_saved:
            return True
        if not all(live == saved for live, saved in pairs):
            return False
        if any(own.get(key) is not item for own, key, item in self._cfg_places):
            self._init_config_fast()  # a new container with the same contents
        else:
            self._cfg_gen = gen
        return True

    def _same_layout(self, root: Any) -> bool:
        return self._matches_layout(_members(root, True))

    def _matches_layout(self, named: list[tuple[str, Any]]) -> bool:
        if self._compare is None:
            return _weight_layout(named) == self._layout
        # The file comparison owns the dtype check, never the identity of a layer.
        return [(k, t.shape) for k, t in named] == [(k, shape) for k, shape, _ in self._layout]

    def _matches_values(self, tensors: list[Any]) -> bool:
        if self._compare is not None:
            return self._compare()
        return checksums(self._torch, tensors) == self._sums

    def _direct_state(self, model: Any) -> tuple[Any, ...]:
        """Check the outer module's parameters and buffers without retaining it."""
        # The outer object can be a plain pipeline that only holds the module.
        if not getattr(model, "_parameters", None) and not getattr(model, "_buffers", None):
            return ()
        named = _members(model, False)
        return _weight_layout(named), checksums(self._torch, [t for _, t in named])

    def _same_direct(self, model: Any) -> bool:
        try:
            return self._direct is None or self._direct == self._direct_state(model)
        except RuntimeError:
            return False

    def _same_config(self, model: Any) -> bool:
        return getattr(model, "config", None) is self._config and self._same_settings()

    def _structure_unchanged(self, model: Any) -> bool:
        return (
            self._same_direct(model)
            and all(getattr(model, name, None) is part for name, part in self._parts.items())
            and self._same_config(model)
            and no_global_hooks(self._torch)
        )

    def unchanged(self, model: Any) -> bool:
        """Tell whether the kernels may answer this call for the model."""
        # Reading the packed weights can release the GIL. The settings must
        # still describe the live model before we launch or publish a result.
        same = self._at_once(model) or (
            self._may_answer(model) and self._same_layers() and self._structure_unchanged(model)
        )
        if same:
            answered_with(self)
        return same

    def same_weights(self) -> bool:
        """Recheck the live tensors, including direct buffers, before gradient replay."""
        model = self._owner()
        if model is None or not self._same_direct(model) or not self._same_parts(model):
            return False
        try:
            named = _members(self._root, True)
            return self._matches_layout(named) and self._matches_values([t for _, t in named])
        except RuntimeError:
            return False

    def _at_once(self, model: Any) -> bool:
        """Tell quickly that this call is like the last one: the questions of ``_may_answer`` and ``_same_layers`` in one place.

        The native check brackets the content read so a change of storage during
        that read ends the answer. False sends the caller through the full checks.
        """
        entry = self._entry
        if entry is None:
            return False
        # The settings and both native checks must use a single generation.
        gen = entry.snapshot.generation
        return (
            gen != 0
            and gen == self._cfg_gen
            and self._can_check_now()
            and entry.at_once(self._root, gen)
            and entry.plan.unchanged()
            and self._outer_matches(model)
            and entry.at_once(self._root, gen, details=False)
        )

    def _can_check_now(self) -> bool:
        if self._torch.compiler.is_compiling() or not runs_now():
            return False
        collecting = sys.modules.get("transformers.utils.output_capturing")
        return collecting is None or not _collects_now(collecting)

    def _outer_matches(self, model: Any) -> bool:
        return (
            self._same_direct(model)
            and self._same_parts(model)
            and getattr(model, "config", None) is self._config
            and self._same_owners()
            and self._cfg_live == self._cfg_saved
            and no_global_hooks(self._torch)
        )

    def _same_parts(self, model: Any) -> bool:
        """The saved ModuleList does not see children replaced on the outer model."""
        cls, own = type(model), vars(model)
        if (cls.__getattr__, cls.__getattribute__) != self._lookup:
            return False
        children, parameters, buffers = (own.get(kind, {}) for kind in ("_modules", "_parameters", "_buffers"))
        for name, part in self._parts.items():
            # With the lookup of the class as it was, ``getattr`` returns the child if nothing else has its name.
            if children.get(name) is not part or name in own or name in parameters or name in buffers or hasattr(cls, name):
                return False
        return True

    def overlap(self, model: Any, launch: Callable[[], Any]) -> Any:
        """Launch kernels with weights of their own, and look at those of the model while the card works.

        The output is given out only if nothing has changed. After None the caller asks
        ``unchanged`` and runs the kernels in the ordinary way, which reports their errors.
        """
        if not self._may_answer(model):
            return None
        last = self._watch.last(self._root)
        if last is None or not last.accepted or last.plan is None or not self.unchanged(model):
            return None
        try:
            output = launch()
        except Exception:  # noqa: BLE001
            return None
        return output if self.unchanged(model) else None

    def _may_answer(self, model: Any) -> bool:
        """Check the context and structure before launching the kernels.

        A compiler would follow the rest through every layer, which takes minutes. A
        trace or a transform does not see the kernels.
        """
        if self._torch.compiler.is_compiling() or not runs_now():
            return False
        if not self._structure_unchanged(model):
            return False
        # A model around this one may be collecting what the layers here give out.
        collector = _collectors().get("_active_collector")
        return collector is None or not collector.get()

    def _same_layers(self) -> bool:
        entry = self._watch.known(self._root)
        self._entry = entry if entry is not None and entry.accepted else None
        if entry is None:
            return self._bind(self._watch.learn(self._root))
        return entry.accepted and entry.plan.unchanged() and entry.valid(self._root)

    @property
    def _fast_fp(self) -> WeightFingerprint | None:
        entry = self._watch.last(self._root)
        return entry.plan if entry is not None else None

    def _bind(self, entry: Entry) -> bool:
        """Publish the fingerprint only after comparing its storage to the pack.

        A failed comparison leaves plan unset. A subsequent write through .data
        can restore the original values without changing any version counter.
        """
        if not entry.accepted:
            if entry.weights is False:
                # The negative cache checks versions, not a restored .data view.
                self._watch.clear()
            return False
        try:
            named = _members(self._root, True)
            tensors = [t.detach() for _, t in named]
            fingerprint = WeightFingerprint(self._torch, tensors)
            if not self._matches_values(tensors):
                return False
            if not fingerprint.unchanged() or not entry.valid(self._root):
                return False
        except RuntimeError:  # Mixed devices or unreadable weights.
            return False
        entry.plan = fingerprint
        return True


class Ahead:
    """Runs of the engine that begin before the model is called, for a pipeline that has the pixels on the card long before it gets there.

    ``gate`` is the one of the call. For pixels alone it returns a text with the reason against a run, or what the call has to know beside
    them. So a run that began is this call already: its error reaches the caller at once, and the call takes the output without asking
    again. After an output that no call took, no run begins early until the engine answers again. The photo part keeps this object for as
    long as the model lives, so nothing in here may hold the model.

    ``has_room`` asks the engine for the memory of a batch. The gate asks that too, but its answer is kept, and the memory may be gone.
    ``after`` leaves the model as its original does after a call with these pixels, for the answers that go past the call.
    """

    def __init__(
        self,
        hooks: Any,
        record: dict[str, Any],
        where: str,
        gate: Callable[[Any, Any], Any],
        packed: PackedModel | None = None,
        run: Callable[[Any], Any] | None = None,
        has_room: Callable[[Any], bool] | None = None,
        after: Callable[[Any], None] | None = None,
    ) -> None:
        self.run, self.packed, self._after = run, packed, after
        self._hooks, self._record, self._where, self._gate = hooks, record, where, gate
        self._has_room = has_room
        self._open = False  # a run whose output no call has taken
        self._known: dict[Any, Any] = {}
        self._forms: dict[Any, Any] = {}

    def _allowed(self, model: Any, pixels: Any) -> Any:
        """Return what the call has to know, or None where it would not run the kernels.

        Beside the form of the pixels the gate looks at the model and its config, and ``unchanged`` compares both with those that it saw
        the first time. What is left is the state of this thread, and an attribute that timm keeps on the model itself.
        """
        torch = self._hooks.torch_module()
        packed = self.packed
        if packed is None:
            raise RuntimeError("Ahead.packed is not set")
        if (
            type(pixels) is not torch.Tensor
            or not self._hooks.inference_context(torch, model, pixels)
            or vars(model).get("grad_checkpointing")
            or not packed.unchanged(model)
        ):
            return None
        form = pixels.shape, pixels.dtype, pixels.device
        known = self._known.get(form)
        if known is None:
            known = self._gate(model, pixels)
            if isinstance(known, str):
                return None
            if len(self._known) >= 64:
                self._known.clear()
            self._known[form] = known
        return known if self._has_room is None or self._has_room(pixels) else None

    def start(self, model: Any, pixels: Any) -> None:
        if self._open or self.run is None:
            return
        rest = self._allowed(model, pixels)
        if rest is None:
            return
        self._open = True
        try:
            output = self.run(pixels)
        except Exception as exc:  # noqa: BLE001 - raised again
            self._hooks.accelerator_failed(self._record, exc, self._where)
        pixels._tinyfused_ahead = self, output, rest

    def allows(self, model: Any, *form: Any) -> bool:
        """Whether the engine would answer a call with pixels of this shape, type and device."""
        if self.run is None or self.packed is None:
            return False
        like = self._forms.get(form)
        if like is None:  # a tensor of this form, without memory for it
            shape, dtype, device = form
            if len(self._forms) >= 64:
                self._forms.clear()
            like = self._forms[form] = self._hooks.torch_module().empty((), dtype=dtype, device=device).expand(shape)
        return self._allowed(model, like) is not None

    def answer(self, model: Any, pixels: Any, dtype: Any, device: Any, then: Callable[[Any], Any] | None = None) -> Any:
        """Return what the model would for these pixels, which are in host memory, as the output is.

        That is one accelerated call. None, and no call at all, where one with these pixels on ``device`` would go to the original.
        ``dtype`` is the type that the pixels would have there. ``then`` makes the answer from the output, as a part of the same call.
        """
        run, packed = self.run, self.packed
        if run is None or packed is None or not self.allows(model, pixels.shape, dtype, device):
            return None

        def output() -> Any:
            result = run(pixels)
            if then is not None:
                result = then(result)
            elif result.dtype is not dtype:
                result = result.to(dtype)
            if not packed.unchanged(model):  # last, for ``then`` may ask the engine too
                raise RuntimeError("layers, config, or weights changed during native execution")
            return result

        answer = self._hooks.run_accelerated(self._record, self._where, output)
        if self._after is not None:
            self._after(pixels)
        return answer

    def begun(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> tuple[Any, Any] | None:
        """Return the pixels and what the gate said, if a run is under way for this call. None for a call with anything but its pixels."""
        if len(args) + len(kwargs) != 1:
            return None
        pixels = args[0] if args else next(iter(kwargs.values()))
        kept = getattr(pixels, "_tinyfused_ahead", None)
        return (pixels, kept[2]) if kept is not None and kept[0] is self else None

    def output(self, pixels: Any) -> Any:
        """Return the output for exactly this tensor, from the run that is under way or from a new one."""
        self._open = False
        kept = getattr(pixels, "__dict__", {}).pop("_tinyfused_ahead", None)
        if kept is not None and kept[0] is self:
            return kept[1]
        run = self.run
        if run is None:
            raise RuntimeError("Ahead.run is not set")
        return run(pixels)


def run_packed(
    hooks: Any,
    record: dict[str, Any],
    where: str,
    packed: PackedModel,
    model: Any,
    run: Callable[[], Any],
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    begun: bool = False,
) -> Any:
    """Answer a call with kernels that have weights of their own, or with the original after a change of the model.

    ``begun``: the kernels are on their way, and this was asked before they started.
    """
    if not begun and not packed.unchanged(model):
        reason = "layers, config, or weights changed after loading"
        return hooks.delegate(record, original, reason, *args, **kwargs)

    return run_with_state_check(hooks, record, where, lambda: packed.unchanged(model), run)


def run_with_state_check(
    hooks: Any,
    record: dict[str, Any],
    where: str,
    unchanged: Callable[[], bool],
    run: Callable[..., Any],
    *args: Any,
) -> Any:
    """Recheck the admitted model before recording success or publishing output."""

    def answer() -> Any:
        output = run(*args)
        if not unchanged():
            raise RuntimeError("layers, config, or weights changed during native execution")
        return output

    return hooks.run_accelerated(record, where, answer)


def setup_packed_method(
    hooks: Any,
    load_native: Callable[[Any, Any, dict[str, Any]], Any],
    model: Any,
    ref: Any,
    options: dict[str, Any],
    record: dict[str, Any],
    *,
    matches: Callable[[Any], bool],
    error_message: str,
    arch: str,
    method_name: str,
    make_method: Callable[[Any, Any, Any, PackedModel, dict[str, Any]], Any],
) -> tuple[Any, dict[str, Any]]:
    """Validate ``model``, load its native engine, snapshot weights, and wrap one method."""
    if not matches(model):
        raise ValueError(error_message)
    torch = hooks.torch_module()
    native = load_native(ref, model, options)
    packed = PackedModel(torch, model)
    record["arch"] = arch
    return native, {method_name: make_method(hooks, model, native, packed, record)}
