# SPDX-License-Identifier: MIT
"""Zero-PyTorch unified weight packer for tinyfused bare-Metal Text Encoder & Reranker Engine."""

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
    _spm_bpe_to_tokenizer_json,
    make_weight_loader_cls,
)
from tinyfused_runtime.packers.text_enc import (
    METAL_PROFILE,
    pack_text_enc_weights_for_backend,
)

from tinyfused_metal.tfw import (
    TorchTensor,
    TorchZip,
    atomic_tfw_output,
    atomic_write_text,
    cache_is_fresh,
    source_signature,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = METAL_PROFILE.pack_version

_WeightLoader = make_weight_loader_cls(TorchZip, TorchTensor)


def pack_text_enc_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    force: bool = False,
) -> pathlib.Path:
    from tinyfused_metal._dropin import cached_snapshot

    return pack_text_enc_weights_for_backend(
        model_id_or_dir,
        out_tfw_path,
        profile=METAL_PROFILE,
        loader_cls=_WeightLoader,
        cached_snapshot_fn=cached_snapshot,
        source_signature_fn=source_signature,
        cache_is_fresh_fn=cache_is_fresh,
        atomic_tfw_output_fn=atomic_tfw_output,
        atomic_write_text_fn=atomic_write_text,
        force=force,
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
