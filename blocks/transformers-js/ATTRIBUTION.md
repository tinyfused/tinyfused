# Attribution — @tinyfused/transformers (unreleased)

This package contains code (MIT, see `LICENSE`) and one small data file derived from model weights:
`fl_f16_patch.json` (1,205 values copied from the fp32 files of `onnx-community/Florence-2-base-ft`, MIT; see the
Florence section below). It contains no other model weights. At runtime it downloads, from Hugging Face, the model you
select, at the pinned revisions below; weights are decoded and converted in the browser and nothing derived from them
is stored outside the browser's own caches or published.

## Sentence embeddings (feature-extraction)

| model | original (licence as tagged on its repository) | ONNX port used (pinned revision) | files read |
|---|---|---|---|
| `all-MiniLM-L6-v2` (ids `Xenova/all-MiniLM-L6-v2`, `onnx-community/all-MiniLM-L6-v2-ONNX`) | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) | `Xenova/all-MiniLM-L6-v2` @ `751bff37182d3f1213fa05d7196b954e230abad9` (Apache-2.0) | `onnx/model_fp16.onnx` |
| `bge-small-en-v1.5` | `BAAI/bge-small-en-v1.5` (MIT) | `Xenova/bge-small-en-v1.5` @ `ea104dacec62c0de699686887e3f920caeb4f3e3` | `onnx/model_fp16.onnx` |
| `multilingual-e5-small` | `intfloat/multilingual-e5-small` (MIT) | `Xenova/multilingual-e5-small` @ `761b726dd34fb83930e26aab4e9ac3899aa1fa78` | `onnx/model_fp16.onnx` |
| `bge-base-en-v1.5` | `BAAI/bge-base-en-v1.5` (MIT) | `Xenova/bge-base-en-v1.5` @ `4d6cd88e18e51a5e020c2c305726d76ada9c03cf` (MIT) | `onnx/model_fp16.onnx` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0) | `Xenova/paraphrase-multilingual-MiniLM-L12-v2` @ `2c4055b12046f11709e9df2c122e59ffbdc2f900` | `onnx/model_fp16.onnx` |
| `gte-small` (id `Supabase/gte-small`) | `thenlper/gte-small` (MIT) | `Supabase/gte-small` @ `93b36ff09519291b77d6000d2e86bd8565378086` (MIT) | `onnx/model_fp16.onnx`; `onnx/model.onnx` for `dtype: "fp32"` |

Each also reads `tokenizer.json` and `tokenizer_config.json` from the same revision (tokenised by transformers.js).

## Speech recognition (automatic-speech-recognition)

| model | original (licence) | ONNX export used (pinned revision) | files read (default) |
|---|---|---|---|
| whisper-tiny.en | `openai/whisper-tiny.en` (OpenAI, Apache-2.0) | `onnx-community/whisper-tiny.en` @ `794207fec2761281fe63a23a94b7e9f53a4efbc1` | `onnx/encoder_model_fp16.onnx`, `onnx/decoder_model_fp16.onnx` |
| whisper-tiny | `openai/whisper-tiny` (OpenAI, Apache-2.0) | `onnx-community/whisper-tiny` @ `ff4177021cc41f7db950912b73ea4fdf7d01d8e7` | the fp16 encoder / decoder files |
| whisper-base | `openai/whisper-base` (OpenAI, Apache-2.0) | `onnx-community/whisper-base` @ `27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c` | the fp16 encoder / decoder files |
| whisper-base.en | `openai/whisper-base.en` (OpenAI, Apache-2.0) | `onnx-community/whisper-base.en` @ `51eefc0af78b103839eda9e7e4f4186acc6517fe` | the fp16 encoder / decoder files |
| whisper-small | `openai/whisper-small` (OpenAI, Apache-2.0) | `onnx-community/whisper-small` @ `36050c46d777d46dc4b5f43f6d90574fc38f8732` | the fp16 encoder / decoder files |

Each also reads `tokenizer.json` and `generation_config.json`. For tiny.en and tiny, the loader restores values that
the export's fp16 converter stored as ±2^-23 where the fp32 weight is ±2^-24, so every loaded value equals the fp32
file's bit for bit (size / position guards fall back to the fp32 files). `mel_tables.js` holds the periodic Hann window
and the slaney mel filterbank (80 bins, all five models), as computed by transformers.js 4.3.2's `WhisperFeatureExtractor` from
the standard formulas.

## Segmentation (SamModel, 0.3.0-dev)

| model | original (licence) | weights read (pinned revision) | files read |
|---|---|---|---|
| SlimSAM-77-uniform | SlimSAM (czg1225/SlimSAM, Apache-2.0), pruned from Meta's Segment Anything ViT-B (Apache-2.0) | image encoder: `nielsr/slimsam-77-uniform` @ `72a5ae6ca4d1da579a001f6f008b6fb949282c10` (Apache-2.0 per its card); prompt encoder + mask decoder: `Xenova/slimsam-77-uniform` @ `5850ab45f587c112167512ffef949107115e26a0` | `model.safetensors` (byte ranges); `onnx/prompt_encoder_mask_decoder.onnx` (initializers only, read by `sam_dec_ref.js`) |

The processor (`AutoProcessor`) and its preprocessing are transformers.js's own; only `post_process_masks` has a GPU
path (`tf_sam_post.js`, ORT's Resize tap / weight formula re-implemented, no code copied).

## Reranking (AutoModelForSequenceClassification, 0.4.0-dev)

| model | original (licence) | weights read (pinned revision) | files read |
|---|---|---|---|
| mxbai-rerank-xsmall-v1 | Mixedbread (mixedbread-ai/mxbai-rerank-xsmall-v1, Apache-2.0), a DeBERTa-v3-xsmall cross-encoder | `mixedbread-ai/mxbai-rerank-xsmall-v1` @ `b5c6e9da73abc3711f593f705371cdbe9e0fe422` | `onnx/model.onnx` (fp32 initializers, read by `mxbai.js`; stored f16-exact on the GPU) |
| ms-marco-MiniLM-L6-v2 | sentence-transformers (cross-encoder/ms-marco-MiniLM-L6-v2, Apache-2.0), a 6-layer MiniLM (BERT) cross-encoder; the accelerated `Xenova/ms-marco-MiniLM-L-6-v2` id loads the same original file | `cross-encoder/ms-marco-MiniLM-L6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a` | `onnx/model.onnx` (fp32 initializers, read by `msm.js`; exact f32 on the GPU, f32 math) |

The tokenizer is transformers.js's own; `tf_tok.js` memoises its per-word output for the default call (exact: same token ids as the tokenizer).

## Speech recognition: Moonshine base (automatic-speech-recognition, 0.5.0-dev)

| model | original (licence) | weights read (pinned revision) | files read |
|---|---|---|---|
| moonshine-base | Useful Sensors (UsefulSensors/moonshine-base, MIT); ONNX export by the onnx-community | `onnx-community/moonshine-base-ONNX` @ `b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad` | `onnx/encoder_model_fp16.onnx`, `onnx/decoder_model_fp16.onnx` (initializers read by `moonshine.js`), `tokenizer.json` |
| moonshine-tiny (0.6.0-rc.1, arrays only) | Useful Sensors (UsefulSensors/moonshine-tiny, MIT; licence read from both model cards 2026-11-28); ONNX export by the onnx-community (base_model UsefulSensors/moonshine-tiny, MIT) | `onnx-community/moonshine-tiny-ONNX` @ `a6da1241cd305dcd64eab1edbd615f2bb9aabb95` | `onnx/encoder_model.onnx`, `onnx/decoder_model.onnx` (fp32; initializers read by `moont_moonshine.js`), `tokenizer.json` |

## Image to text: Florence-2 (Florence2ForConditionalGeneration, 0.8.0-rc.1)

| model | original (licence) | weights read (pinned revision) | files read |
|---|---|---|---|
| Florence-2-base-ft | Microsoft (microsoft/Florence-2-base-ft, MIT); ONNX export by the onnx-community (MIT) | `onnx-community/Florence-2-base-ft` @ `e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f` | `onnx/vision_encoder_fp16.onnx`, `onnx/embed_tokens_fp16.onnx`, `onnx/encoder_model_fp16.onnx`, `onnx/decoder_model_fp16.onnx` (initializers read by `tf_florence.js`) |

The export's fp16 converter changed 1,058 tiny weights (|x| < 1e-7) and 147 scalar constants; `fl_f16_patch.json`
holds those 1,205 values copied from the same revision's fp32 files, so the values the kernels read equal the fp32
files bit for bit (MIT, Microsoft / onnx-community; redistributed under that licence). The processor and tokenizer are
transformers.js's own.

## Data file: `fl_f16_patch.json`

| file | values | source (pinned revision) | licence |
|---|---|---|---|
| `fl_f16_patch.json` | 1,205 values (1,058 weights with \|x\| < 1e-7 and 147 scalar constants), stored as `[index, fp32 bits]` per initializer | `onnx-community/Florence-2-base-ft` @ `e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f`: the fp32 files `onnx/vision_encoder.onnx`, `onnx/embed_tokens.onnx`, `onnx/encoder_model.onnx`, `onnx/decoder_model.onnx` | MIT (Florence-2 by Microsoft; ONNX export by the onnx-community) |

The values are copied unchanged; only their selection (the elements where the `_fp16` file differs from the fp32 file)
and their container format are ours. Notice for the copied values:

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Speaker embeddings: WeSpeaker ResNet34-LM (AutoModel + AutoProcessor, 0.8.0-dev)

| model | original (licence) | weights read (pinned revision) | files read |
|---|---|---|---|
| wespeaker-voxceleb-resnet34-LM | WeSpeaker ResNet34-LM trained on VoxCeleb, as published by pyannote (pyannote/wespeaker-voxceleb-resnet34-LM, CC-BY-4.0, following VoxCeleb's CC BY 4.0; licence read from the model card 2026-12-03); ONNX export by the onnx-community | `onnx-community/wespeaker-voxceleb-resnet34-LM` @ `6a61a1833ff2583aabeba044f5c8221f00b67ceb` | `onnx/model.onnx` (fp32; initializers read by `wesp_core.js`), `preprocessor_config.json` |

No weights are redistributed; the processor is transformers.js's own (our GPU fbank reproduces its features).

## Code dependencies

- **transformers.js** (Hugging Face, Apache-2.0): a peer dependency (`^4.3.2 || ^4.4.0`, accelerated only on 4.3.2 and 4.4.0), not
  bundled, used unchanged; every export of this package is its own except the accelerated entry points.
- In the benchmark pages only (not in the package): **hyparquet** 1.17.1 (MIT) reads the evaluation parquet files;
  transformers.js with its bundled onnxruntime-web (Microsoft, MIT) is the baseline runtime.

## Evaluation data (read in the benchmark pages, not redistributed)

STS benchmark test split via `sentence-transformers/stsb`; LibriSpeech test-clean via `openslr/librispeech_asr`
(CC-BY-4.0); FLEURS de_de / es_419 test via `google/fleurs` (CC-BY-4.0); the transformers.js docs audio
(`Xenova/transformers.js-docs`: jfk.wav, french-audio.mp3) for the API examples, and images from the same dataset for
the SAM and Florence pages (the dataset declares no licence); SQuAD v2 validation via
`rajpurkar/squad_v2` (CC BY-SA 4.0) and BEIR ArguAna (CC BY 4.0) for the reranker gates.

## Silero VAD arithmetic

The float32 activation coefficients in `vad_core.js` come from Microsoft ONNX Runtime MLAS
([logistic](https://github.com/microsoft/onnxruntime/blob/v1.27.0/onnxruntime/core/mlas/lib/logistic.cpp)
and [tanh](https://github.com/microsoft/onnxruntime/blob/v1.27.0/onnxruntime/core/mlas/lib/tanh.cpp)).
Copyright (c) Microsoft Corporation. All rights reserved.
The [MIT license terms](LICENSE) apply to those coefficients.

## T5-small

Transformers.js loads the external [Xenova T5-small export](https://huggingface.co/Xenova/t5-small/tree/4e0d91096b13cb313b43a14f35fdbb311a6d9728)
of [Google T5-small](https://huggingface.co/google-t5/t5-small).
The package contains no T5 weights. The TinyFused stack adapts relative
attention and incremental decoding from the internal MIT prototypes
`web/w13/t5.mjs` and `web/e2e/five` at research revision `9062f585`.

## BART-large-MNLI

The SDK supplies the external [Xenova BART export](https://huggingface.co/Xenova/bart-large-mnli/tree/71a9d2a7c389b1a812afc3cc1668f8c877681b00)
of [facebook/bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli).
The package contains no checkpoint. The encoder, decoder and classifier
adapt TinyFused's BART implementation to variable-length sentence pairs.

## BART-large-MNLI FP32

The [ONNX export](https://huggingface.co/Xenova/bart-large-mnli/tree/71a9d2a7c389b1a812afc3cc1668f8c877681b00)
supplies the encoder, decoder and classification head at runtime.
The polynomial coefficients and evaluation order in `bart/arithmetic.js`
follow [ONNX Runtime 1.30.0 MLAS](https://github.com/microsoft/onnxruntime/tree/v1.30.0/onnxruntime/core/mlas/lib)
(`compute.cpp`, `erf.cpp` and `tanh.cpp`).

```
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Grounding DINO Tiny

The SDK loads the Apache-2.0 [ONNX export](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/tree/ff690b0a8050566c290287545bd059350f3e9096)
of IDEA-Research/grounding-dino-tiny, including the tokenizer and image processor.
The package rewrites the FP32 graph in memory and ships no model files.

## Florence-2 WASM vision

The WASM route uses the SDK's FP32 `vision_encoder.onnx` from the MIT
[Florence-2-base-ft ONNX export](https://huggingface.co/onnx-community/Florence-2-base-ft/tree/e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f).
The model, tokenizer and processor stay outside the package. The DaViT
implementation uses TinyFused's own CPU and WebGPU code.
