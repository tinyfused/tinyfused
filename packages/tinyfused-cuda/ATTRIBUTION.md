# Run-time material used by `tinyfused-cuda`

This package bundles no model weights, voices or third-party code, except the [numerical code](#numerical-code) named below. The engines read weights that you download from their original sources at run time, and the drop-in hooks call the original libraries you installed. Each item keeps its own licence, and you must comply with it.

Only the licences marked **audited** were checked by the repository's licence dossier. A row marked **model card** repeats the licence that the card named on 31 December 2026. A card can change, so read it before you use the weights or redistribute the output.

## Restricted voices and tools

| Item | Licence | Effect |
|---|---|---|
| Piper voice `lessac` (e.g. `en_US-lessac-medium`) | **Research-only / non-commercial** (audited) | Do not use it commercially. |
| Piper voice `ryan` | **CC BY-NC-SA 4.0** (audited) | Non-commercial, share-alike. |
| Piper voice `amy` | **Unsettled** (audited) | Treat as restricted until its licence is settled. |
| Piper voice `ljspeech` | Public domain (audited) | — |
| eSpeak NG (phonemization inside `piper-tts`) | **GPL-3.0** (audited) | Runs inside the original `piper-tts` you installed; tinyfused neither bundles nor links it. |
| `datalab-to/surya-ocr-2.5` (optional checkpoint for `qwen35_vlm`) | **Modified OpenRAIL-M** (audited) | Outside personal use or research, restricted to entities (including affiliated or employer scope where applicable) with ≤ US\$5M prior-year gross revenue and ≤ US\$5M cumulative equity/debt funding; separately bars use by any user, employer, or affiliated entity that offers a competing product or service. Prefer Apache-2.0 `ATH-MaaS/OvisOCR3` or `openbmb/MiniCPM-OCR-1.0`. |
| `gradium/phonon-40m-*` (do not confuse with `phonon-31m-en`) | **CC-BY-NC-4.0** (audited) | Non-commercial. Use Apache-2.0 `gradium/phonon-31m-en` for commercial workloads. |
| `KittenML/kitten-tts-2` (1.7B checkpoint) | **Stellon Labs Community License** (audited) | Commercial use restricted (< US\$1M revenue/funding, revocable, registration required). `kitten_tts` targets only the Apache-2.0 `mini` / `nano` / `pico` checkpoints. |

## Models

| Engine | Models | Licence |
|---|---|---|
| `parakeet` | `nvidia/parakeet-tdt-0.6b-v3` and derived checkpoints | CC-BY-4.0 (audited): attribution required |
| `moonshine` | `UsefulSensors/moonshine-tiny`, `moonshine-base` | MIT (audited) |
| `florence2` | `microsoft/Florence-2-base-ft` | MIT (audited) |
| `kokoro` | `hexgrad/Kokoro-82M` and its voices | Apache-2.0 (model card) |
| `cohere2` | `CohereLabs/cohere-transcribe-2.0-nano` | Apache-2.0 (model card) |
| `piper` | Piper VITS voices | Per voice; see the restricted voices above |
| `whisper` | OpenAI Whisper checkpoints, `distil-whisper/distil-large-v3` | Apache-2.0 or MIT, by checkpoint (`whisper-tiny`: Apache-2.0; `whisper-large-v3-turbo`, `distil-large-v3`: MIT; model cards) |
| `sam` | Segment Anything ViT-B | Apache-2.0 (model card of `facebook/sam-vit-base`) |
| `birefnet` | BiRefNet-general (as distributed by `rembg`) | MIT (model card of `ZhengPeng7/BiRefNet`) |
| `vit` | CLIP ViT-B/32 and ViT-L/14, SigLIP-Base-P16-224/384, DINOv2-Base, Depth-Anything-V2-Small | Apache-2.0 for SigLIP, DINOv2 and Depth-Anything-V2-Small (model cards). The model cards of CLIP name no licence: read them before you use the weights |
| `chronos2` | `amazon/chronos-2` | Apache-2.0 (model card) |
| `text_enc` | `bge-m3`, `bge-large-en-v1.5`, `e5-small-v2`, `all-mpnet-base-v2`, `bge-reranker-v2-m3`, `nomic-embed-text-v1.5`, `gte-multilingual-base`, `snowflake-arctic-embed-l-v2.0`, `gte-small`, `hs-rerank-1`, `USER2-base`, `multilingual-reranker-small`, `plamo-embedding-1b`, `embeddinggemma-2` | Mixed; read each model card |
| `loudkit` | `loudreader/loudr-1`, `loudr-1-turbo`, `ResembleAI/chatterbox` | MIT / Apache-2.0 (read each model card) |
| `ts_forecaster` | `amazon/chronos-bolt-small`, `ibm-granite/granite-timeseries-patchtst` | Apache-2.0 (audited) |
| `idefics3_vlm` | `ibm-granite/granite-docling-258M` | Apache-2.0 (audited) |
| `qwen35_vlm` | `ATH-MaaS/OvisOCR3`, `openbmb/MiniCPM-OCR-1.0`, `datalab-to/surya-ocr-2.5` | Apache-2.0 (`OvisOCR3`, `MiniCPM-OCR-1.0`); Modified OpenRAIL-M \$5M cap (`surya-ocr-2.5`, audited) |
| `nemotron_parse` | `nvidia/NVIDIA-Nemotron-Parse-2.0` | OpenMDW-1.1 weights/code + CC-BY-4.0 tokenizer (audited): attribution required |
| `canary` | `nvidia/canary-1b-v2` | CC-BY-4.0 (audited): attribution required |
| `qwen3_asr` | `Qwen/Qwen3-ASR-0.6B`, `Qwen/Qwen3-ASR-1.7B` | Apache-2.0 (audited) |
| `clap` | `laion/clap-htsat-fused` | Apache-2.0 (audited) |
| `pyannote_diar` | `pyannote/segmentation-3.0` (gated), `pyannote/wespeaker-voxceleb-resnet34-LM` | MIT (`segmentation-3.0`, audited) + CC-BY-4.0 (`wespeaker`, audited) |
| `phonon_tts` | `gradium/phonon-31m-en` | Apache-2.0 (audited; exclude CC-BY-NC `phonon-40m-*`) |
| `vieneu_tts` | `pnnbao-ump/VieNeu-TTS-v3-Turbo`, `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` | Apache-2.0 with NOTICE attribution (audited) |
| `zonos3` | `Zyphra/ZONOS3-Mini` | Apache-2.0 weights + MIT runtime (audited) |
| `voxcpm2` | `openbmb/VoxCPM2` | Apache-2.0 (audited) |
| `kitten_tts` | `KittenML/kitten-tts-2-mini`, `kitten-tts-2-nano`, `kitten-tts-2-pico` | Apache-2.0 (audited; exclude Stellon-licensed 1.7B checkpoint) |
| `silero_vad` | `snakers4/silero-vad` (v5) | MIT (audited) |
| `deepfilternet3` | `Rikorose/DeepFilterNet` (DeepFilterNet3) | MIT / Apache-2.0 dual-licensed (audited) |
| `htdemucs` | `facebookresearch/demucs` (HTDemucs v4) | MIT (audited) |
| `rf_detr` | `Roboflow/rf-detr` (Nano / Small / Medium / Base / Large) | Apache-2.0 (audited; exclude Roboflow-licensed XL/2XL) |
| `super_res` | `SPAN` (2x/4x), `Real-ESRGAN` (`RRDBNet` 2x/4x) | Apache-2.0 (`SPAN`); BSD-3-Clause (`Real-ESRGAN`, audited) |
| `gliner` | `urchade/gliner_small-v2.1`, `gliner_medium-v2.1`, `gliner_multi-v2.1` | Apache-2.0 (audited) |
| `seq2seq_mt` | `Helsinki-NLP/opus-mt-*` (MarianMT), `facebook/nllb-200-distilled-600M` | Apache-2.0 (`opus-mt-*`); CC-BY-NC-4.0 (`nllb-200` weights — read model card) |
| `tabicl` | `jingang/TabICL` / `sodascience/tabicl` | BSD-3-Clause (audited) |
| `vggt` | `facebook/VGGT-1B-Commercial` | VGGT Commercial AUP (gated; non-military commercial use — read model card) |
| `acestep` | `ACE-Step/ACE-Step-v1-3.5B` | MIT runtime + Apache-2.0 weights (audited) |

## Numerical code

`libtf_whisper_cuda.so` takes `log10` with the bits of glibc (`native/cuda/engines/whisper/tf_whisper_log.h`). Its power spectrum has the bits of NumPy, so it follows the passes, the twiddle factors and the order of operations of pocketfft (`tf_whisper_cuda.cuh` and `tf_whisper_engine.cpp` in the same folder).

| Part | From | Licence |
|---|---|---|
| Table, polynomial and steps of `logf` | Arm's Optimized Routines, as in glibc | MIT, Copyright (c) 2017-2018, Arm Limited. The terms are those of [`LICENSE`](LICENSE). |
| Constants and steps of `log10f` | Sun's fdlibm, as in glibc | Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice is preserved. |
| Radix-4 and radix-5 passes and twiddle factors of the real FFT | pocketfft, as in NumPy | BSD-3-Clause, Copyright (C) 2010-2018 Max-Planck-Society. The full text follows. |

```text
Copyright (C) 2010-2018 Max-Planck-Society
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

No lineage review has yet established whether any other packer or engine file ports upstream code.
