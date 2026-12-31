# SPDX-License-Identifier: MIT
"""Zero-PyTorch unified weight packer for tinyfused Bare-CUDA Text Encoder & Reranker Engine."""

from __future__ import annotations

import pathlib

from tinyfused_runtime.packers._common import make_packer_main
from tinyfused_runtime.packers._text_enc_shared import (
    ACT_GEGLU_TANH,
    ACT_GELU_EXACT,
    ACT_GELU_TANH,
    ACT_RELU,
    ACT_SILU,
    HEAD_DEBERTA_CLS,
    HEAD_DENSE_PROJ,
    HEAD_LINEAR,
    HEAD_MODERNBERT_CLS,
    HEAD_RERANK,
    HEAD_STANDARD,
    HEAD_TOKEN,
    NORM_LAYERNORM,
    NORM_RMSNORM,
    POOL_CLS,
    POOL_MEAN,
    POS_ABS,
    POS_DISENTANGLED,
    POS_MPNET,
    POS_ROPE,
    _deberta_spm_to_tokenizer_json,
    _parse_onnx_initializers,
    _pb_skip,
    _pb_varint,
    make_weight_loader_cls,
)
from tinyfused_runtime.packers.text_enc import (
    CUDA_PROFILE,
    _splits_gte_inputs,
    pack_text_enc_weights_for_backend,
    splits_deberta_inputs,
)

from tinyfused_cuda.tfw import (
    TorchTensor,
    TorchZip,
    atomic_tfw_output,
    atomic_write_text,
    cache_is_fresh,
    source_signature,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = CUDA_PROFILE.pack_version

_WeightLoader = make_weight_loader_cls(TorchZip, TorchTensor)


def pack_text_enc_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    force: bool = False,
    model_class: str | None = None,
) -> pathlib.Path:
    """``model_class`` is the class that loads the checkpoint. It says which head to pack when config.json does not."""
    from tinyfused_cuda._dropin import cached_snapshot

    return pack_text_enc_weights_for_backend(
        model_id_or_dir,
        out_tfw_path,
        profile=CUDA_PROFILE,
        loader_cls=_WeightLoader,
        cached_snapshot_fn=cached_snapshot,
        source_signature_fn=source_signature,
        cache_is_fresh_fn=cache_is_fresh,
        atomic_tfw_output_fn=atomic_tfw_output,
        atomic_write_text_fn=atomic_write_text,
        force=force,
        model_class=model_class,
        pack_version=PACK_VERSION,
    )


main = make_packer_main(
    pack_text_enc_weights,
    out_fn=lambda slug: pathlib.Path(__file__).resolve().parent.parent
    / "tfw_cache"
    / f"{slug}.tfw",
    print_packed=False,
)


if __name__ == "__main__":
    main()
