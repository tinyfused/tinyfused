# SPDX-License-Identifier: MIT
"""Re-export canonical Kokoro packer from ``tinyfused_runtime.packers.kokoro``."""

from __future__ import annotations

import pathlib
import sys as _sys

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.packers import kokoro as _impl
from tinyfused_runtime.packers._shim import alias_packer

from ._conv_streams import conv_stream

PACK_VERSION = "v4"


def pack_kokoro_weights(
    model_dir: pathlib.Path,
    out_path: pathlib.Path,
    *,
    force: bool = False,
) -> pathlib.Path:
    """Pack kokoro-v1_0.pth + config.json -> out_path (.tfw) + out_path.json."""
    return _impl.pack_kokoro_weights(
        model_dir,
        out_path,
        force=force,
        sdk=False,
        pack_version=getattr(_sys.modules.get(__name__), "PACK_VERSION", PACK_VERSION),
        dec_dtype=np.float32,
        conv_stream_fn=conv_stream,
        include_conv_post_f16=False,
        sdk_mod=None,
        metal_sig=True,
    )


def main() -> None:
    import glob
    import json
    import os
    import time

    from tinyfused_metal.tfw import default_cache_dir

    t0 = time.perf_counter()
    snaps = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/*"
        )
    )
    if not snaps:
        raise ValueError("Kokoro-82M not found in local HF cache")
    mdir = pathlib.Path(snaps[0])
    out = default_cache_dir("kokoro") / "kokoro_82m_v1.tfw"
    getattr(_sys.modules.get(__name__), "pack_kokoro_weights", pack_kokoro_weights)(
        mdir, out, force=True
    )
    dt = time.perf_counter() - t0
    meta = json.loads(pathlib.Path(str(out) + ".json").read_text(encoding="utf-8"))
    print(
        f"Packed {out} ({out.stat().st_size / 1e6:.2f} MB, {meta['n_tensors']} tensors) in {dt:.2f} s"
    )
    vpath = mdir / "voices" / "af_heart.pt"
    v = _impl.load_voice_pt_numpy(vpath)
    print(
        f"Loaded voice {vpath.name} without torch: shape={v.shape}, dtype={v.dtype}, norm={np.linalg.norm(v):.4f}"
    )


alias_packer(__name__, "kokoro", local=("PACK_VERSION", "pack_kokoro_weights", "main"))
