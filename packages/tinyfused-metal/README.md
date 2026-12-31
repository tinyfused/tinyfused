# `tinyfused-metal`

Use Metal kernels on Apple Silicon with your existing Python model library. Install the experimental backend through [`tinyfused[metal]`](../../meta/README.md).

## Use it

You need Apple Silicon, macOS 13 or later and Python 3.10 or later. For small inputs, prefer Python 3.12 or later.

This example uses Sentence Transformers. Run the command below or [install from source](../../docs/from-source.md#python) and add Sentence Transformers to the same environment.

```sh
python -m pip install 'tinyfused[metal]' sentence-transformers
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

Expect `(2, 384)`. The counters `{'accelerated': 1, 'original': 0}` confirm TinyFused handled the call. If you see `None`, the original library ran. Check the warning or run `python -m tinyfused doctor`.

Use `TINYFUSED_DISABLE=1` to disable all acceleration or `TINYFUSED_DISABLE=text_enc,vit` to disable only those engines. [See the setup guide](../../docs/getting-started.md).

On an Apple M3 Pro, MiniLM took **1.34 ms** per text versus 2.25 ms for the original at batch size one (1.68×). With 64 texts the speedup was 1.08×. These measurements exclude startup and use a pre-0.1 build. The first run converts weights and compiles kernels, so short scripts can take longer.

## Supported libraries and models

The suite builds 53 native engines on a shared core. The table lists the engines that integrate with a Python library.

| Engine | Upstream distributions and versions recognized by the runtime | `TINYFUSED_DISABLE` IDs |
|---|---|---|
| `parakeet` | `parakeet-mlx` 0.8.0 | `parakeet`, `parakeet-mlx` |
| `kokoro` | `kokoro` 0.9.4 | `kokoro` |
| `qwen3_asr` | `qwen-asr` 0.0.6 | `qwen3_asr` |
| `qwen35_vlm` | `transformers` 5.24.1 with `torch` 2.8.0 | `qwen35_vlm` |
| `voxcpm2` | `voxcpm` 2.0.3 with `torch` 2.8.0 | `voxcpm2` |
| `zonos3` | `zonos3-mlx` 0.1.0 (explicit install) | `zonos3` |
| `canary` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `canary` |
| `cohere2` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `cohere2` |
| `piper` | `piper-tts` 1.9.0 | `piper`, `piper-tts` |
| `whisper` | `openai-whisper` 20250625 / `faster-whisper` 1.2.1 | `whisper`, `openai-whisper`, `faster-whisper` |
| `moonshine` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `moonshine` |
| `birefnet` | `rembg` 2.0.89, 2.0.90 | `birefnet`, `rembg` |
| `florence2` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `florence2`, `florence-2` |
| `vggt` | `vggt` 0.0.1 | `vggt` |
| `nemotron_parse` | `transformers` 5.6.1 | `nemotron_parse` |
| `vit` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `vit`, `clip`, `siglip`, `dinov2`, `depth-anything` |
| `chronos2` | `chronos-forecasting` 2.3.2, 3.0.0 | `chronos2`, `chronos` |
| [`text_enc`](../../docs/native-suites.md#embeddings-with-sentence-transformers) | `sentence-transformers` 6.3.0 / `transformers` 4.49.0, 4.57.6, 5.27.0 with `transformers` 5.24.1, 5.27.0 | `text_enc`, `sentence-transformers`, `embeddings`, `distilbert`, `electra`, `albert`, `bert`, `mpnet`, `roberta`, `xlm-roberta` |
| `loudkit` | `loudkit` 0.1.1 | `loudkit` |
| `ts_forecaster` | `chronos-forecasting` 2.3.2, 3.0.0 / `transformers` 4.49.0, 4.57.6, 5.27.0 | `ts_forecaster`, `chronos-bolt`, `patchtst` |
| `clap` | `laion-clap` 1.1.7 / `transformers` 4.49.0, 4.57.6, 5.27.0 | `clap` |
| `pyannote_diar` | `pyannote.audio` 3.3.2, 3.4.0, 4.0.0, 4.0.1, 4.0.2, 4.0.3, 4.0.4, 4.0.5, 4.0.7, 4.1.0, 4.1.1, 4.2.0 | `pyannote_diar`, `pyannote` |
| `silero_vad` | `silero-vad` 5.1.2 | `silero_vad`, `silero-vad` |
| `deepfilternet3` | `deepfilternet` 0.5.6 | `deepfilternet3`, `deepfilternet` |
| `sam` | `segment-anything` 1.0 | `sam`, `segment-anything` |
| `htdemucs` | `demucs` 4.0.1 | `htdemucs`, `demucs` |
| `super_res` | `realesrgan` 0.3.0 / `spandrel` 0.4.1 | `super_res`, `realesrgan`, `span` |
| `seq2seq_mt` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `seq2seq_mt`, `marian`, `nllb` |
| `tabicl` | `tabicl` 2.2.1 | `tabicl` |
| `acestep` | `ace-step` 1.5.0 with `mlx` 0.30.6 / `ace-step` 0.2.0 | `acestep` |
| `idefics3_vlm` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `idefics3_vlm`, `idefics3`, `granite-docling` |
| `insightface` | `insightface` 2.2 | `insightface`, `arcface` |
| `turn_detect` | `pipecat-ai` 1.9.0 | `turn_detect`, `smart-turn-v2` |
| `kitten_tts` | `kittenml` 0.9.9 | `kitten_tts` |
| `gliner` | `gliner` 0.2.21 | `gliner` |
| `rf_detr` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `rf_detr`, `rfdetr` |
| `vitpose` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `vitpose` |
| `vieneu_tts` | `vieneu` 3.8.7 with `transformers` 4.56.0 | `vieneu_tts` |
| `phonon_tts` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `phonon_tts` |
| `surya_ocr` | `surya-ocr` 0.11.0 | `surya_ocr` |
| `wav2vec2` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `wav2vec2`, `hubert`, `wavlm` |
| `t5bart` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `t5bart`, `t5`, `mt5`, `umt5`, `bart`, `mbart` |
| `cnn` | `transformers` 4.49.0, 4.57.6, 5.27.0 / `timm` 1.0.31, 1.0.32 | `cnn`, `resnet`, `convnext`, `efficientnet`, `timm` |
| `llm_tts` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `llm_tts`, `bark`, `qwen2_tts` |
| `swin_segformer` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `swin_segformer`, `swin`, `segformer` |
| `asr_ext` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `asr_ext`, `whisper_hf` |
| `audio_ext` | `transformers` 4.49.0, 4.57.6, 5.27.0 | `audio_ext`, `ast` |
| `vocoder` | `vocos` 0.1.0 | `vocoder`, `vocos` |

The version list applies to the upstream distribution. Canary and RF-DETR
Nano both require Transformers 5.27.0 for automatic activation.

Most engines can try newer library versions by [comparing the first three calls](../../docs/getting-started.md#library-versions-that-were-not-tested) for each loaded model. Check the [model notes](DETAILS.md#notes-per-model) and [shared requirements](../../docs/native-suites.md) for supported checkpoints, options and input sizes.

## Limits

- Tested on M1 and M3 Pro. M2, M4 and macOS 13–15 are untested.
- **Rerankers need `dtype=torch.float16`.** A `CrossEncoder` with one score per pair in FP32, the default, [runs the original](../../docs/native-suites.md#embeddings-with-sentence-transformers).
- **ResNet, ConvNeXt, EfficientNet, Swin and SegFormer need `dtype=torch.float16`** as well. In FP32 they run the original. ResNet-50 with images of 224 x 224 or 256 x 256 does so in FP16 too, because PyTorch is closer to FP32 there.
- **Load Whisper with `dtype=torch.float16`.** On M1, measured speedups were 1.4–2× in FP16 and 1.1–1.9× for one recording in FP32. FP32 batches larger than eight use the original.
- Most kernels compute in FP16 even when the model uses FP32. Outputs may differ from the original.
- `install()` and `uninstall()` act on [the whole process](../../docs/getting-started.md#one-switch-for-the-whole-process). Categories can share an engine, so `tinyfused.uninstall("rerank")` turns the embeddings off too.
- T5 and BART are accelerated in `generate()`, and in the encoder of a model in FP16. A whole decoder pass, `model(...)`, runs the original.
- When an accelerated call fails after it starts, it raises `tinyfused_runtime.TinyfusedError`. It is not repeated on the original, unless the device ran out of memory.
- Calls on one native handle run one after the other. Create one model per thread for parallelism.
- The [details page](DETAILS.md#known-limits) has the rest.

## More

- [Hardware](DETAILS.md#hardware-scope) · [Installation by name](DETAILS.md#installation-by-name) · [Build](DETAILS.md#build) · [Environment variables](DETAILS.md#environment-variables)
- [Embeddings, rerankers and the models with the same rules on CUDA](../../docs/native-suites.md)

## Licence

The code is MIT ([`LICENSE`](LICENSE)). The package downloads models and voices separately under their own licences. See [`ATTRIBUTION.md`](ATTRIBUTION.md), which flags the non-commercial ones.
