# Attribution

This repository contains **code only** (MIT, see `LICENSE`). It does not contain or redistribute model weights.
At runtime it downloads, from Hugging Face:

- **Model:** `nvidia/parakeet-tdt-0.6b-v3` by **NVIDIA**, licensed **CC-BY-4.0**
  (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3).
- **ONNX conversion used:** `ysdede/parakeet-tdt-0.6b-v3-onnx` (CC-BY-4.0, derived from NVIDIA's checkpoint), revision
  `e5356bf6e24bdb7a269536b0e9e7869bc034b893`: `encoder-model.fp16.onnx`, `decoder_joint-model.onnx`, `vocab.txt`.
  Per that repository's ATTRIBUTION.md, its fp32 files are istupakov's export (`istupakov/parakeet-tdt-0.6b-v3-onnx`)
  and the fp16 encoder was converted from it by ysdede. Credit to NVIDIA, istupakov and ysdede.
- **Model (new in 0.3.0):** `nvidia/parakeet-tdt-0.6b-v2` by **NVIDIA**, licensed **CC-BY-4.0**
  (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2).
- **ONNX conversion used:** `ysdede/parakeet-tdt-0.6b-v2-onnx` (CC-BY-4.0, derived from NVIDIA's checkpoint), revision
  `db4a768f5795e0f508187a34241fbeeef6ebb0d3`: the same three files. Credit to NVIDIA and ysdede (see that repository's
  ATTRIBUTION.md for its provenance).
- The decoder weights are re-quantized to int8 in the browser at load time (per-column scales). This happens in the
  user's browser, and no modified weights are stored or distributed.

Code dependencies (corrected in 0.3.0-rc.1: since 0.2.0-rc.4 none is loaded from a CDN by the package):

- **parakeet.js** 1.4.4 (ysdede, MIT), the peer dependency `parakeet.js` (0.3.1; up to 0.3.0 the alias `parakeet-js-original`): mel filterbank and window tables
  (`createMelFilterbank`, `createPaddedHannWindow`); the GPU mel front end mirrors its `JsPreprocessor`; every call we
  do not accelerate runs it.
- **onnxruntime-web** (Microsoft, MIT): parakeet.js's own dependency, used on its paths only.
- Benchmark pages only (not in the package): **hyparquet** 1.17.1 (MIT) reads the evaluation parquet files; the pages
  map parakeet.js and onnxruntime-web 1.31.1 from jsDelivr in their import maps.

Evaluation data (not redistributed): LibriSpeech (CC-BY-4.0) via `hf-internal-testing/librispeech_asr_dummy` and
`openslr/librispeech_asr`.
