# `tinyfused-cuda`

Use CUDA kernels on NVIDIA GPUs on Linux with your existing Python model library.

## Use it

You need x86_64 Linux with glibc 2.35 or later (such as Ubuntu 22.04), an NVIDIA GPU and Python 3.10 or later. The package installs the CUDA 12 libraries. There is no ready package for aarch64 or an older glibc: there, pip tries to [build from source](../../docs/from-source.md#python), which needs a compiler and the CUDA 12 headers and was not tested. For small inputs, prefer Python 3.12 or later.

Install TinyFused and the libraries of the example. You can [build from source](../../docs/from-source.md#python) instead.

```sh
python -m pip install 'tinyfused[cuda]' sentence-transformers==6.3.0 transformers==5.27.0
```

Add `import tinyfused.auto` before the library that loads your model.

```python
import tinyfused.auto
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(["hello", "good morning"])
print(vectors.shape)
print(getattr(model, "tinyfused", {}).get("calls"))
```

Expect `(2, 384)` and `{'accelerated': 1, 'original': 0}` when TinyFused handles the call. `None` means the model ran without a TinyFused adapter. With some other library versions, `compared` means both ran and you received the original result. Run `python -m tinyfused doctor` to check your setup.

Use `TINYFUSED_DISABLE=1` to disable all acceleration or `TINYFUSED_DISABLE=text_enc,vit` to disable only those engines. [See the setup guide](../../docs/getting-started.md).

Keep the model loaded for repeated calls. The first call can include weight conversion and kernel compilation. [Measure speed on your GPU](../../README.md#try-it).

## Supported libraries and models

The suite builds 53 native engines on a shared core. The table lists the engines that integrate with a Python library.

| Engine | Upstream distributions and versions recognized by the runtime | `TINYFUSED_DISABLE` IDs |
|---|---|---|
| `kokoro` | `kokoro` 0.9.4 | `kokoro` |
| [`parakeet`](DETAILS.md#parakeet-tdt-with-transformers) | `transformers` 4.49.0, 4.57.6, 5.27.0 | `parakeet` |
| `qwen3_asr` | `qwen-asr` 0.0.6 / `qwen-tts` 0.1.1 | `qwen3_asr` |
| `qwen35_vlm` | `transformers` 5.24.1 with `torch` 2.8.0 | `qwen35_vlm` |
| `surya_ocr` | `surya-ocr` 0.11.0 | `surya_ocr` |
| `canary` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `canary` |
| `cohere2` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `cohere2` |
| `piper` | `piper-tts` 1.9.0 | `piper`, `piper-tts` |
| `whisper` | `openai-whisper` 20250625 / `faster-whisper` 1.2.1 | `whisper`, `openai-whisper`, `faster-whisper` |
| `moonshine` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `moonshine` |
| `birefnet` | `rembg` 2.0.89, 2.0.90 | `birefnet`, `rembg` |
| `florence2` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `florence2`, `florence-2` |
| `vggt` | `vggt` 0.0.1 | `vggt` |
| `nemotron_parse` | `transformers` 5.6.1 | `nemotron_parse` |
| `vit` | `transformers` 4.49.0, 4.57.6, 5.27.0 / `open_clip_torch` 4.3.0 | `vit`, `clip`, `open_clip`, `siglip`, `dinov2`, `dinov3`, `depth-anything` |
| `chronos2` | `chronos-forecasting` 2.3.2, 3.0.0 | `chronos2`, `chronos` |
| [`text_enc`](../../docs/native-suites.md#embeddings-with-sentence-transformers) | `sentence-transformers` 6.3.0 / `transformers` 4.49.0, 4.57.6, 5.27.0 with `transformers` 5.24.1, 5.27.0 | `text_enc`, `sentence-transformers`, `embeddings`, `distilbert`, `electra`, `albert`, `bert` |
| `loudkit` | `loudkit` 0.1.1 / `chatterbox-tts` 0.1.7 | `loudkit` |
| `ts_forecaster` | `chronos-forecasting` 2.3.2, 3.0.0 / `transformers` 4.49.0, 4.57.6, 5.27.0 | `ts_forecaster`, `chronos-bolt`, `patchtst` |
| `clap` | `laion-clap` 1.1.7 / `transformers` 4.49.0, 4.57.6, 5.27.0 | `clap` |
| `pyannote_diar` | `pyannote.audio` 3.3.2, 3.4.0, 4.0.0, 4.0.1, 4.0.2, 4.0.3, 4.0.4, 4.0.5, 4.0.7, 4.1.0, 4.1.1, 4.2.0 | `pyannote_diar`, `pyannote` |
| `turn_detect` | `pipecat-ai` 1.9.0 | `turn_detect`, `smart-turn-v2` |
| `silero_vad` | `silero-vad` 5.1.2 | `silero_vad`, `silero-vad` |
| `deepfilternet3` | `deepfilternet` 0.5.6 | `deepfilternet3`, `deepfilternet` |
| `sam` | `segment-anything` 1.0 | `sam`, `segment-anything` |
| `htdemucs` | `demucs` 4.0.1 | `htdemucs`, `demucs` |
| `super_res` | `realesrgan` 0.3.0 / `spandrel` 0.4.1 | `super_res`, `realesrgan`, `span` |
| `seq2seq_mt` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `seq2seq_mt`, `marian`, `nllb` |
| `tabicl` | `tabicl` 2.2.1 | `tabicl` |
| `acestep` | `ace-step` 0.2.0 | `acestep` |
| `idefics3_vlm` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `idefics3_vlm`, `idefics3`, `granite-docling` |
| `kitten_tts` | `kittenml` 0.9.9 | `kitten_tts` |
| `gliner` | `gliner` 0.2.21 | `gliner` |
| `rf_detr` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `rf_detr`, `rfdetr` |
| `vitpose` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `vitpose` |
| `insightface` | `insightface` 2.2 | `insightface`, `arcface` |
| `vieneu_tts` | `vieneu` 3.8.7 with `transformers` 4.56.0 | `vieneu_tts` |
| `voxcpm2` | `voxcpm` 2.0.3 with `torch` 2.8.0 | `voxcpm2` |
| `phonon_tts` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `phonon_tts` |
| `wav2vec2` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `wav2vec2`, `hubert`, `wavlm` |
| `t5bart` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `t5bart`, `t5`, `mt5`, `umt5`, `bart`, `mbart` |
| `cnn` | `transformers` 4.49.0, 4.57.6, 5.27.0 / `timm` 1.0.31, 1.0.32 | `cnn`, `resnet`, `convnext`, `efficientnet`, `timm` |
| `unet_sd` | `diffusers` 0.32.2 | `unet_sd`, `diffusers`, `sd`, `sdxl` |
| `llm_tts` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `llm_tts`, `bark`, `qwen2_tts` |
| `swin_segformer` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `swin_segformer`, `swin`, `segformer` |
| `asr_ext` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `asr_ext`, `whisper_hf` |
| `audio_ext` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `audio_ext`, `ast` |
| `vocoder` | `vocos` 0.1.0 | `vocoder`, `vocos` |
| `ts_fm` | `granite-tsfm` 0.3.12 | `ts_fm`, `ttm`, `granite-tsfm` |

The version list applies to each upstream distribution. Individual models
may require a newer API. For [Parakeet TDT 0.6B v3](DETAILS.md#parakeet-tdt-with-transformers)
`ParakeetForTDT` was tested only with Transformers 5.27.0.

Most engines can try newer library versions by [comparing the first three calls](../../docs/getting-started.md#library-versions-that-were-not-tested) for each loaded model. Check the [model notes](DETAILS.md#notes-per-model) and [shared requirements](../../docs/native-suites.md) for supported checkpoints, options and input sizes.

## Limits

- The 0.1.0 packages were tested on an RTX 3090. Earlier builds also ran on T4, L4, A100 and RTX PRO 6000 Blackwell. Hopper cards, such as the H100, were not tested.
- **ResNet, ConvNeXt, EfficientNet, Swin and SegFormer need `dtype=torch.float16`.** In FP32 they run the original.
- Text encoders need compute capability 7.5 or later. [Some engines require 8.0](DETAILS.md#hardware-scope). On older cards the original library runs.
- The libraries are for CUDA 12. There is no build for CUDA 13.
- Most kernels compute in FP16 even when the model uses FP32. Outputs may differ from the original.
- `install()` and `uninstall()` act on [the whole process](../../docs/native-suites.md#one-switch-for-the-whole-process). Categories can share an engine, so `tinyfused.uninstall("rerank")` turns the embeddings off too.
- T5 and BART are accelerated in `generate()`, and in the encoder of a model in FP16. A whole decoder pass, `model(...)`, runs the original, except for mT5 and UMT5.
- When an accelerated call fails after it starts, it raises `tinyfused_runtime.TinyfusedError`. It is not repeated on the original, unless the device ran out of memory.
- Calls on one native handle run one after the other. Create one model per thread for parallelism.
- The first call compiles kernels for your GPU. Warm up each batch size before serving requests.
- `torch.cuda.synchronize()` in another thread can break a call with a new input shape. Read the [known limits](DETAILS.md#known-limits) before you use several threads.

## More

- [Hardware](DETAILS.md#hardware-scope) · [Installation by name](DETAILS.md#installation-by-name) · [Build](DETAILS.md#build) · [Environment variables](DETAILS.md#environment-variables)
- [Embeddings, rerankers and the models with the same rules on Metal](../../docs/native-suites.md)

## Licence

The code is MIT ([`LICENSE`](LICENSE)). The package downloads models and voices separately under their own licences. See [`ATTRIBUTION.md`](ATTRIBUTION.md), which flags the non-commercial ones.
