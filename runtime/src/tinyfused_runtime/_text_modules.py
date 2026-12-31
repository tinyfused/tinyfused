# SPDX-License-Identifier: MIT
"""What the text encoders of both suites compute behind the transformer.

The packers bake the pooling and the final normalization into the packed weights.
They read them here from the files of sentence-transformers and refuse what the
encoder does not have. The hook compares the result with the live model, because a
file can be missing, and a program can change a loaded model.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from copy import deepcopy
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._model_watch import ModelWatch, SameLayers
from ._torch_state import _CHUNK_ITEMS, checksums, score_refusal

# The pooling modes of the encoders, with their number in the packed weights.
POOLING = {"cls": 0, "mean": 1}

# Keys of older 1_Pooling/config.json files, in the order of sentence-transformers.
_OLD_KEYS = {
    "pooling_mode_cls_token": "cls",
    "pooling_mode_max_tokens": "max",
    "pooling_mode_mean_tokens": "mean",
    "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens": "weightedmean",
    "pooling_mode_lasttoken": "lasttoken",
}

# The packed weights hold no other module: Dense, CNN, LayerNorm, Router, ...
STACKS = {
    False: (["Transformer", "Pooling"], ["Transformer", "Pooling", "Normalize"]),
    True: (["Transformer"],),
}


def _pooling_number(config: Mapping[str, Any]) -> int:
    """Read a pooling configuration as sentence-transformers does."""
    mode = config.get("pooling_mode")
    if mode is None:
        active = [name for key, name in _OLD_KEYS.items() if config.get(key)]
        mode = active or "mean"
    if isinstance(mode, list) and len(mode) == 1:
        mode = mode[0]
    if not isinstance(mode, str) or mode not in POOLING:
        raise ValueError(f"Unsupported pooling mode: {mode!r}")
    return POOLING[mode]


def saved_pooling(model_dir: Path, default: tuple[int, int]) -> tuple[int, int]:
    """Return the pooling number and whether the embeddings are normalized.

    ``default`` is for a checkpoint without files of sentence-transformers.
    """
    pooling, normalize = "1_Pooling", default[1]
    modules = model_dir / "modules.json"
    if modules.is_file():
        entries = json.loads(modules.read_text(encoding="utf-8"))
        stack = [str(entry["type"]).rpartition(".")[2] for entry in entries]
        if stack not in STACKS[False]:
            raise ValueError(f"Unsupported modules after the transformer: {stack}")
        pooling, normalize = entries[1]["path"], int("Normalize" in stack)
    if not (model_dir / pooling / "config.json").is_file():
        return default[0], normalize
    config = (model_dir / pooling / "config.json").read_text(encoding="utf-8")
    return _pooling_number(json.loads(config)), normalize


# Transformers' names of the activations, with their number in the packed weights.
_ACTIVATIONS = {
    **dict.fromkeys(("gelu", "gelu_python"), 0),
    **dict.fromkeys(("gelu_new", "gelu_fast", "gelu_accurate"), 1),
    **dict.fromkeys(("gelu_pytorch_tanh", "gelu_python_tanh"), 1),
    **dict.fromkeys(("silu", "swish"), 2),
}
# The encoders have one activation for each of these families.
_FAMILY_ACTIVATION = {
    **dict.fromkeys(("bert", "roberta", "xlm-roberta", "mpnet", "gte", "new"), 0),
    "nomic_bert": 2,
}
# The only values that the encoders compute. A missing key or null is the default.
_ABSOLUTE = {"position_embedding_type": "absolute"}
_FAMILY_VALUES: dict[str, dict[str, Any]] = {
    **dict.fromkeys(("bert", "roberta", "xlm-roberta"), _ABSOLUTE),
    "mpnet": {"relative_attention_num_buckets": 32},
    "esm": {"rope_theta": 10000},
    "nomic_bert": {
        "activation_function": "swiglu",
        "parallel_block": False,
        "prenorm": False,
        "rotary_emb_fraction": 1,
        "use_rms_norm": False,
    },
    "new": {
        "layer_norm_type": "layer_norm",
        "logn_attention_scale": False,
        "position_embedding_type": "rope",
    },
}
_MPNET_HEADS = (32, 64)  # the other attention kernels have no relative positions


def activation_number(name: Any) -> int:
    """Return the number of an activation, or refuse one the encoders do not have."""
    if name not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {name!r}")
    return _ACTIVATIONS[name]


def _check_rope(config: Mapping[str, Any], family: str) -> None:
    rope = config.get("rope_parameters") or {}
    parts = [part for part in rope.values() if isinstance(part, dict)] or [rope]
    kinds = {part.get("rope_type") or "default" for part in parts}
    if config.get("rope_scaling"):  # the older key, which the packers do not read
        kinds.add(str(config["rope_scaling"]))
    supported = {"default", "linear"} if family == "gte" else {"default"}
    if unknown := sorted(kinds - supported):
        raise ValueError(f"Unsupported rotary position type: {unknown[0]!r}")


def check_config(config: Mapping[str, Any]) -> None:
    """Refuse a checkpoint with a setting that the encoder would compute otherwise."""
    family = str(config.get("model_type"))
    keys = ("hidden_act", "hidden_activation", "classifier_activation")
    numbers = {activation_number(config[key]) for key in keys if config.get(key)}
    if family in _FAMILY_ACTIVATION and numbers - {_FAMILY_ACTIVATION[family]}:
        raise ValueError(f"Unsupported activation: {config['hidden_act']!r}")
    for key, value in ({"is_decoder": False} | _FAMILY_VALUES.get(family, {})).items():
        if config.get(key) is not None and config[key] != value:
            raise ValueError(f"Unsupported {key}: {config[key]!r}")
    _check_rope(config, family)
    if family == "mpnet":
        width = config["hidden_size"] // config["num_attention_heads"]
        if width not in _MPNET_HEADS:
            raise ValueError(f"Unsupported MPNet head width: {width}")


def check_arguments(model_dir: Path) -> None:
    """Refuse a checkpoint whose configuration is changed while the original loads it.

    sentence-transformers passes these saved arguments to Transformers. The packers
    read ``config.json`` as it is.
    """
    for path in model_dir.glob("sentence_*_config.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        for key in ("config_args", "config_kwargs", "model_args", "model_kwargs"):
            # The original drops this one as well.
            if names := sorted(set(saved.get(key) or ()) - {"trust_remote_code"}):
                raise ValueError(f"Unsupported {key} in {path.name}: {names}")


# Their scoring heads are not packed. sentence-transformers then runs the original.
_UNPACKED_CLASSIFIERS = ("esm", "plamo", "embedding_gemma2", "embedding_gemma2_text")


def checked_pooling(
    model_dir: Path, config: Mapping[str, Any]
) -> tuple[int, int] | None:
    """Refuse a checkpoint that the encoders do not compute, and read its pooling.

    The packers call this before they look for packed weights, because an earlier
    version may have packed what is refused here. The result is that of
    ``saved_pooling``, or None for a model that brings its own head.
    """
    family = str(config.get("model_type", "")).lower()
    names = config.get("architectures") or ()
    if family in _UNPACKED_CLASSIFIERS and any(
        "SequenceClassification" in name for name in names
    ):
        raise ValueError(f"Unsupported sequence classification model: {family}")
    check_config(config)
    check_arguments(model_dir)
    if "gemma2" in family or any("Classification" in name for name in names):
        return None
    # What sentence-transformers puts behind a checkpoint without its files.
    return saved_pooling(model_dir, (POOLING["mean"], 0))


def esm_tokenizer(vocabulary: str) -> str:
    """Build the tokenizer of ESM, which the checkpoint holds as a list only.

    The original splits at white space and then at every known token. What is left
    between two known tokens becomes one unknown token, however long it is.
    """
    import re

    from tokenizers import (  # type: ignore[import-not-found]
        Regex,
        Tokenizer,
        models,
        pre_tokenizers,
        processors,
    )

    vocab = {token: i for i, token in enumerate(vocabulary.splitlines())}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.add_special_tokens(
        [token for token in vocab if token.startswith("<") and token.endswith(">")]
    )
    known = "".join(re.escape(token) for token in vocab if len(token) == 1)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Split(Regex(f"[{known}]|[^{known}]+"), "isolated"),
        ]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<cls> $A <eos>",
        special_tokens=[("<cls>", vocab["<cls>"]), ("<eos>", vocab["<eos>"])],
    )
    return str(tokenizer.to_str())


_LIBRARY = {
    "sentence_transformers.sentence_transformer.model.SentenceTransformer": (
        "SentenceTransformer"
    ),
    "sentence_transformers.cross_encoder.model.CrossEncoder": "CrossEncoder",
    "sentence_transformers.base.modules.transformer.Transformer": "Transformer",
    "sentence_transformers.sentence_transformer.modules.pooling.Pooling": "Pooling",
    "sentence_transformers.base.modules.normalize.Normalize": "Normalize",
}


def _kind(module: Any) -> str:
    """Name a module of the library. A subclass or a copy may compute anything."""
    name = f"{type(module).__module__}.{type(module).__qualname__}"
    return _LIBRARY.get(name, name)


# What encode and predict call on the model and on its modules.
_METHODS = ("__call__", "_call_impl", "forward", "preprocess", "_inference")


def _methods(module: Any) -> list[Any]:
    """Return the functions behind the methods, also if an instance has its own."""
    methods = [getattr(module, name, None) for name in _METHODS]
    return [getattr(method, "__func__", method) for method in methods]


def _hooked(module: Any) -> bool:
    from torch.nn.modules import module as every

    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or every._global_forward_hooks
        or every._global_forward_pre_hooks
    )


def _tokenizer_settings(
    module: Any, native: Any, reranker: bool
) -> Iterator[tuple[str, Any, Any]]:
    tokenizer = module.tokenizer
    yield "padding_side", tokenizer.padding_side, "right"
    yield "truncation_side", tokenizer.truncation_side, "right"
    if offset := native.config.get("pos_offset"):
        # RoBERTa and MPNet count positions from the padding token of the model.
        yield "pad_token_id of the tokenizer", tokenizer.pad_token_id, offset - 1
    split = getattr(tokenizer, "split_special_tokens", False)
    yield "split_special_tokens", split, False
    needed = ["attention_mask"]  # without it the original also reads the padding
    if reranker and (getattr(module.model.config, "type_vocab_size", 0) or 0) > 1:
        needed.append("token_type_ids")  # without them both texts have the type 0
    for name in needed:
        sent = name in tokenizer.model_input_names
        yield f"{name} in model_input_names", sent, True


def _transformer_settings(
    module: Any, native: Any, reranker: bool
) -> Iterator[tuple[str, Any, Any]]:
    """Yield name, live value and the value that the packed encoder computes with."""
    task = "sequence-classification" if reranker else "feature-extraction"
    output = "logits" if reranker else "last_hidden_state"
    forward = {"method": "forward", "method_output_name": output}
    yield "transformer_task", module.transformer_task, task
    yield "modality_config", module.modality_config, {"text": forward}
    name = "scores" if reranker else "token_embeddings"
    yield "module_output_name", module.module_output_name, name
    yield "processing_kwargs", module.processing_kwargs, {}
    for name in ("query_length", "document_length", "query_expansion"):
        yield name, getattr(module, name), None
    adapter = getattr(module.model, "_hf_peft_config_loaded", False)
    yield "PEFT adapter", adapter, False
    yield from _tokenizer_settings(module, native, reranker)


def _head_settings(
    model: Any, modules: list[Any], native: Any, reranker: bool
) -> Iterator[tuple[str, Any, Any]]:
    for module in (model, *modules):
        yield f"a forward hook of {_kind(module)}", _hooked(module), False
    if reranker:
        return
    pooling = {number: mode for mode, number in POOLING.items()}
    yield "pooling_mode", modules[1].pooling_mode, pooling.get(native.pool_mode)
    yield "Normalize module", len(modules) == 3, bool(native.default_l2_norm)
    for name in ("module_input_name", "module_output_name"):
        for normalize in modules[2:]:
            yield f"Normalize {name}", getattr(normalize, name), "sentence_embedding"
    yield "Dense projection", False, bool(native.config.get("dense1_dim"))


def _tokenizer_state(first: Any) -> tuple[Any, ...]:
    """Collect what is cheap to read. The vocabulary itself is not compared again.

    Its words are counted without the added tokens, which are compared below. Up to
    version 0.23.1, tokenizers builds the whole vocabulary to count it with them: 0.1 s
    for the 250 000 words of XLM-R, before every call.
    """
    tokenizer = first.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    words = len(tokenizer) if backend is None else backend.get_vocab_size(with_added_tokens=False)
    parts = ("normalizer", "pre_tokenizer", "post_processor")
    return (
        first.processor,
        type(tokenizer),
        words,
        tokenizer.added_tokens_decoder,
        dict(tokenizer.special_tokens_map),
        list(tokenizer.model_input_names),
        backend,
        *(repr(getattr(backend, part, None)) for part in parts),
    )


# ESM has no fast tokenizer to compare with: unknown runs, spaces, a masked token.
_PROBES = ("MKTAYIAKQRQ", "mkt MKabV  J\nJL", "MK <mask>V", "M1.-*Xé", "")


# sentence-transformers puts this Lowercase in front for the setting do_lower_case, as
# in bge-*-en-v1.5. A BertNormalizer that lowercases gives the same text without it.
_TWICE_LOWERCASE = re.compile(
    r'\{"type":"Sequence","normalizers":\[\{"type":"Lowercase"\},'
    r'(\{"type":"BertNormalizer",[^{}]*"lowercase":true\})\]\}'
)


def _encoding_part(tokenizer: Any) -> tuple[str, str]:
    """Cut out what every call sets (truncation, padding) and the decoder."""
    text = tokenizer.to_str().partition('"added_tokens"')[2]
    text = _TWICE_LOWERCASE.sub(r"\1", text, count=1)
    steps, _, rest = text.partition('"decoder":')
    return steps, rest.partition('"model":')[2]


def _same_tokenizer(live: Any, packed: Any) -> bool:
    backend = getattr(live, "backend_tokenizer", None)
    if backend is None:
        return live.get_vocab() == packed.get_vocab() and all(
            live(text)["input_ids"] == packed.encode(text).ids for text in _PROBES
        )
    return _encoding_part(backend) == _encoding_part(packed)


def _tokenizer_for(live: Any, packed: Any) -> Any:
    """Return the tokenizer that gives the encoder what the model gets, or None.

    Transformers 5 builds the one of XLM-R anew and cuts at other spaces than the file
    of the checkpoint. The encoder only sees numbers. So a copy of the live one serves
    it as long as each word has its number and a text its special tokens as before.
    """
    if _same_tokenizer(live, packed):
        return packed
    backend = getattr(live, "backend_tokenizer", None)
    if backend is None or backend.get_vocab() != packed.get_vocab():
        return None
    text = backend.to_str()
    ours, theirs = json.loads(packed.to_str()), json.loads(text)
    if any(ours[part] != theirs[part] for part in ("added_tokens", "post_processor")):
        return None
    own = type(packed).from_str(text)
    own.no_padding()
    own.no_truncation()
    return own


def _settings_reason(
    model: Any, modules: list[Any], native: Any, reranker: bool
) -> str | None:
    owner = "CrossEncoder" if reranker else "SentenceTransformer"
    if _kind(model) != owner:
        return f"the class {_kind(model)} is not {owner} itself"
    stack = [_kind(module) for module in modules]
    if stack not in STACKS[reranker]:
        return f"module stack {stack} is not packed natively"
    if modules[0].tokenizer is None:
        return "the model has no tokenizer"
    for name, live, packed in chain(
        _transformer_settings(modules[0], native, reranker),
        _head_settings(model, modules, native, reranker),
    ):
        if live != packed:
            return f"{name} is {live!r}, the packed encoder has {packed!r}"
    limit = modules[0].max_seq_length
    # Without room for the special tokens the tokenizers cut a text differently.
    least = max(1, native.tokenizer.num_special_tokens_to_add(is_pair=reranker))
    if type(limit) is not int or not least <= limit <= native.max_seq_len:
        return f"max_seq_length {limit!r} is not within {least} to {native.max_seq_len}"
    return None


def _config_state(config: Any) -> dict[str, Any]:
    """Collect the fields. Saving a model turns the dtype into a string."""
    return {k: v for k, v in vars(config).items() if k not in ("dtype", "torch_dtype")}


def _weights(network: Any) -> list[int]:
    """Sum up all values. PyTorch raises a RuntimeError if it cannot read them."""
    import torch

    return checksums(torch, chain(network.parameters(), network.buffers()))


# Transformers splits these tensors of nomic_bert and gte while it loads them.
_JOINED = {"qkv": 3, "up_gate_proj": 2}
# sentence-transformers does not call these layers, and checkpoints may lack them.
_UNUSED = ("pooler.", "contact_head.")
_CONFIG_KEYS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "intermediate_size",
    "layer_norm_eps",
    "hidden_act",
    "vocab_size",
    "type_vocab_size",
)


def _layer_position(name: str) -> tuple[int, ...]:
    """Return integer layer indices in a tensor name, ignoring model prefixes."""
    return tuple(int(part) for part in name.split(".") if part.isdigit())


def _checkpoint(folder: Path) -> Iterator[tuple[str, Any]]:
    """Read the tensors from the files that the packers take, one after another."""
    import torch
    from safetensors import safe_open  # type: ignore[import-not-found]

    index, single = folder / "model.safetensors.index.json", "model.safetensors"
    if index.is_file():
        shards = json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        files = sorted({folder / name for name in shards})
    elif (folder / single).is_file():
        files = [folder / single]
    elif (saved := folder / "pytorch_model.bin").is_file():
        # Files from before PyTorch 1.6, such as those of ELECTRA, are no archives and cannot be mapped.
        options = {"map_location": "cpu", "mmap": zipfile.is_zipfile(saved), "weights_only": True}
        yield from torch.load(saved, **options).items()
        return
    else:
        files = sorted(folder.glob("*.safetensors"))
    for path in files:
        with safe_open(path, framework="pt") as stored:
            for name in stored.keys():
                yield name, stored.get_tensor(name)


def _parts(folder: Path) -> Iterator[tuple[tuple[int, ...], Any]]:
    """Yield what a layer of the network can hold: a tensor of the file or its split."""
    import torch

    for name, tensor in _checkpoint(folder):
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            pos = _layer_position(name)
            yield pos, tensor
            for joined, count in _JOINED.items():
                if joined in name:
                    for chunk in tensor.chunk(count):
                        yield pos, chunk


def _identities(
    items: Iterable[tuple[tuple[int, ...], Any]], like: Any
) -> list[tuple[Any, ...]]:
    """Return the layer position, shape and sums of each tensor in ``like``'s dtype.

    The values go to the device of ``like`` in small pieces, so that a large file
    needs no memory of its size there.
    """
    import torch

    meta = []

    def pieces() -> Iterator[Any]:
        for pos, tensor in items:
            split = tensor.detach().reshape(-1).split(_CHUNK_ITEMS)
            meta.append((pos, tuple(tensor.shape), len(split)))
            for piece in split:
                yield piece.to(device=like.device, dtype=like.dtype)

    sums = iter(checksums(torch, pieces()))
    return [(pos, shape, *islice(sums, count)) for pos, shape, count in meta]


def _is_int_list(value: Any) -> bool:
    return isinstance(value, list) and all(
        type(item) is int for item in value
    )


def _parse_weight_entry(entry: Any) -> tuple[Any, ...] | None:
    if not isinstance(entry, list) or len(entry) < 3:
        return None
    pos, shape, *sums = entry
    if not (_is_int_list(pos) and _is_int_list(shape) and _is_int_list(sums)):
        return None
    return (tuple(pos), tuple(shape), *sums)


def _parse_kept_weights(
    kept: Any, source: list[Any]
) -> set[tuple[Any, ...]] | None:
    """Validate cached weight identities; return None if missing or malformed."""
    if not isinstance(kept, dict) or kept.get("source") != source:
        return None
    raw = kept.get("weights")
    if not isinstance(raw, list) or not raw:
        return None
    parsed: set[tuple[Any, ...]] = set()
    for entry in raw:
        item = _parse_weight_entry(entry)
        if item is None:
            return None
        parsed.add(item)
    return parsed


def _packed_weights(native: Any, folder: Path, like: Any) -> set[tuple[Any, ...]]:
    """Return the identities of the checkpoint in ``folder`` that was packed.

    Only the first load after packing reads the files again. The result is kept next to
    the packed weights and used for as long as they belong to the same files.
    """
    # A file for each dtype, for a program that loads in FP32 and then calls ``half()`` needs two.
    kind = str(like.dtype).removeprefix("torch.")
    path = Path(f"{native.tfw_path}.{'' if kind == 'float32' else kind + '.'}sums.json")
    # The number belongs to _identities and _parts. Another way to sum needs another.
    source = [2, native._meta["source_signature"], str(like.dtype)]
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        if (parsed := _parse_kept_weights(kept, source)) is not None:
            return parsed
    except (OSError, ValueError, KeyError, TypeError):
        pass
    weights = _identities(_parts(folder), like)
    text = json.dumps({"source": source, "weights": weights})
    with suppress(OSError), TemporaryDirectory(dir=path.parent) as scratch:
        # Another process never sees half a file.
        whole = Path(scratch) / path.name
        whole.write_text(text, encoding="utf-8")
        os.replace(whole, path)
    return set(weights)


def _config_mismatch(network: Any, folder: Path) -> str | None:
    """Name a core config field that differs between the live model and ``folder``."""
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict):
        return None
    live_cfg = getattr(network, "config", None)
    for key in _CONFIG_KEYS:
        if key in saved and getattr(live_cfg, key, None) != saved[key]:
            return f"the packed config differs for {key}"
    return None


def _other_weight(
    network: Any, native: Any, folder: Path, reranker: bool
) -> str | None:
    """Name a live weight that the checkpoint of the pack does not hold, or None.

    The original and the packer look for the files of a model separately. This finds
    a repository, revision or cache folder that is not the same for both. Prefixes
    are ignored because Transformers changes them, while layer indices are kept.
    """
    live = {
        name: weight
        for name, weight in network.named_parameters()
        if reranker or not name.startswith(_UNUSED)
    }
    if not live:
        return None
    like = next(iter(live.values()))
    saved = _packed_weights(native, folder, like)
    items = [(_layer_position(name), weight) for name, weight in live.items()]
    identities = zip(live, _identities(items, like))
    return next((name for name, weight in identities if weight not in saved), None)


class PackedWeights:
    """Tell whether a network has the values that it was loaded with, also in another dtype.

    ``model.half()`` rounds the weights, so their sums change. They are compared with the
    files of the pack then, rounded in the same way, once for each dtype. The buffers have
    to be those from the loading. A reranker that was made FP32 with ``model.float()`` is
    refused as one that was loaded so.
    """

    def __init__(
        self, network: Any, native: Any, folder: Path, reranker: bool, backend: str
    ) -> None:
        self._files = native, folder, reranker
        self._backend = backend
        self._buffers = [tensor.detach().clone() for tensor in network.buffers()]
        self._sums = {self._dtype(network): _weights(network)}

    @staticmethod
    def _dtype(network: Any) -> Any:
        """Return the only dtype of the weights, or None if they have several."""
        kinds = {tensor.dtype for tensor in network.parameters()}
        return kinds.pop() if len(kinds) == 1 else None

    def _converted(self, network: Any, dtype: Any) -> bool:
        import torch

        live = list(network.buffers())
        if dtype is None or len(live) != len(self._buffers):
            return False
        for now, old in zip(live, self._buffers):
            kind = dtype if old.is_floating_point() else old.dtype
            if now.dtype != kind or not torch.equal(now, old.to(now.device, kind)):
                return False
        try:
            return _other_weight(network, *self._files) is None
        except (MemoryError, RuntimeError):
            raise  # it can go away by itself, so the next call tries again
        except Exception:  # noqa: BLE001 - the files are gone or no longer whole
            return False

    def __call__(self, network: Any) -> bool:
        sums, dtype = _weights(network), self._dtype(network)
        if dtype not in self._sums:
            refused = self._files[2] and score_refusal(self._backend, network)
            self._sums[dtype] = sums if not refused and self._converted(network, dtype) else []
        return sums == self._sums[dtype]


class LiveModules:
    """The modules of one loaded model that its packed encoder stands for.

    Creating it compares everything, also the tokenizers and the weights with the
    checkpoint in ``folder`` that was packed. It raises ``ValueError`` if the encoder
    computes something else than the model.

    ``ModelWatch`` looks after the network of Transformers inside the model. The
    modules around it are left out: the library and the hook write into them during
    ordinary calls, so their settings, methods and forward hooks are read by name.
    """

    def __init__(self, model: Any, native: Any, reranker: bool, folder: Path, backend: str) -> None:
        self._native = native
        self._reranker = reranker
        modules = list(model.children())
        if reason := _settings_reason(model, modules, native, reranker):
            raise ValueError(reason)
        first = modules[0]
        tokenizer = _tokenizer_for(first.tokenizer, native.tokenizer)
        if tokenizer is None:
            raise ValueError("the tokenizer differs from the packed one")
        if reason := _config_mismatch(first.model, folder):
            raise ValueError(reason)
        if name := _other_weight(first.model, native, folder, reranker):
            raise ValueError(f"the packed files have other values for {name}")
        packed = PackedWeights(first.model, native, folder, reranker, backend)
        native.tokenizer = tokenizer
        self._tokenizer = _tokenizer_state(first)
        self._config = deepcopy(_config_state(first.model.config))
        self._methods = [_methods(module) for module in (model, *modules)]
        # The last call found the model as it was packed.
        self.settled = False
        # The first parameter, as long as the network has the layers of the entry.
        self.parameter: Any = None
        self._entry: Any = None
        # No reference to this object: a cycle would keep the encoder in GPU memory.
        self._network = ModelWatch(SameLayers(first.model), packed, copies=True)

    def _changed(self, model: Any, modules: list[Any]) -> str | None:
        """Name what is no longer as it was at load. The cheapest comes first."""
        network = modules[0].model
        if _tokenizer_state(modules[0]) != self._tokenizer:
            return "the tokenizer was changed after loading"
        if _config_state(network.config) != self._config:
            return "the configuration was changed after loading"
        if [_methods(module) for module in (model, *modules)] != self._methods:
            return "a method was replaced after loading"
        try:
            entry = self._network.known(network) or self._network.learn(network)
        except (MemoryError, RuntimeError) as error:
            # Such as no memory left on the GPU. The watch keeps no answer then, so
            # the next call tries again. The message can differ each time.
            return f"the weights could not be compared ({type(error).__name__})"
        if not entry.accepted:
            return "the layers, weights or training mode were changed after loading"
        entry.plan = self._native  # without a plan the watch would sum again
        if entry is not self._entry:
            self._entry, self.parameter = entry, next(network.parameters(), None)
        return None

    def reason(
        self, model: Any, texts: Iterable[str] = (), prompted: bool = False
    ) -> str | None:
        """Return why the encoder computes something else than the model now, or None.

        ``prompted`` says that all ``texts`` begin with the same prompt.

        This runs before every call. PyTorch does not count a write through
        ``weight.data``, so new values that came in that way are not noticed. The
        README names all changes of this kind.
        """
        self.settled = False
        modules = list(model.children())
        reason = _settings_reason(
            model, modules, self._native, self._reranker
        ) or self._changed(model, modules)
        if reason:
            return reason
        if prompted and not modules[1].include_prompt:
            return "include_prompt is False, so the pooling leaves out the prompt"
        if self._native.config.get("pos_offset"):
            # RoBERTa and MPNet give this token no position of its own.
            padding = modules[0].tokenizer.pad_token
            if any(padding in text for text in texts):
                return "a text has the padding token"
        self.settled = True
        return None
