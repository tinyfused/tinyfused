# TinyFused for ONNX Runtime Web

Use WebGPU or WASM kernels in an existing ONNX Runtime Web application.
Change the import and keep your `InferenceSession.create` and `session.run` calls.

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

**Check your [graph and provider](#supported-graphs) first.** This experimental
adapter targets specific ONNX exports. Other graphs run in ONNX Runtime (ORT).
The package contains no model weights. Measure latency and memory with your own inputs.

## Install and use

Use Node.js 24.19 or 26 to build the adapter. Run these commands in the package directory.

```sh
npm ci
npm pack
```

In your application, install the resulting archive alongside ORT.
Use version 1.31.1 for most models or 1.22.0 for regression forests.
For ViT or FLAN-T5, install the [matching core package](DETAILS.md#core-package) too.

```sh
npm install --save-exact /path/to/tinyfused-onnxruntime-web-*.tgz onnxruntime-web@1.31.1
```

Choose the import from the table below. Use
`@tinyfused/onnxruntime-web/webgpu` for rows marked `/webgpu` and
`@tinyfused/onnxruntime-web` for the other rows. Import `Tensor` and `env`
from the same entry so they share a runtime. In CommonJS, use
`await import('@tinyfused/onnxruntime-web')`.

With your existing model bytes and input tensors, this example checks which
implementation handled the call.

```js
import * as ort from '@tinyfused/onnxruntime-web';

const session = await ort.InferenceSession.create(bytes, {
  executionProviders: ['wasm'],
});
try {
  const outputs = await session.run(feeds);
  // Use the returned tensors, then dispose of them when finished.
  console.log(ort.status(session), ort.reason(session));
} finally {
  await session.release();
}
```

## When a call is accelerated

- Select one provider and keep `ort.env.wasm.proxy` off. Use the exact
  export, input names, shapes, types and options in the [model reference](DETAILS.md).
  Re-exporting the same checkpoint can change its hash. Browser hash checks
  require HTTPS or localhost.
- Pass only `feeds` to `run()`. Explicit fetches or run options use ORT.
  An unsupported call also goes to ORT. An error after a kernel starts
  rejects the call without retrying it.
- Compare `status(session)` before and after each call. The `wasm` or `webgpu`
  counter increases after an accelerated call. The `original` counter counts
  delegated calls. If status is `undefined`, ORT owns the session.
  Check `reason(session)` for the cause.
- Set `globalThis.TINYFUSED_DISABLE = '1'` or `TINYFUSED_DISABLE=1` to use ORT.
  Recreate sessions opened while disabled to enable acceleration.

ORT keeps the original session for fallback. Allow extra startup time and
memory. Call `release()` once when done. See [session behavior](DETAILS.md#session-behavior)
for cache ownership, device loss and errors.

### WASM threads

For rows marked **1 thread**, set `ort.env.wasm.numThreads = 1` before creating
the first session. This setting affects every ORT model in the same runtime.
With several threads ORT keeps those graphs and can be faster. Compare both
settings in separate runs.

## Supported graphs

Select a graph for its export format and input limits. **Yes** means
the default import accepts the provider. Each row uses ORT 1.31.1 unless
specified.

| Graph | WASM | WebGPU |
| --- | --- | --- |
| [DeepFilterNet3 encoder](DETAILS.md#deepfilternet3) | Yes | Yes |
| [BiRefNet General](DETAILS.md#birefnet-general) | Yes, see its requirements | Yes |
| [RF-DETR Nano](DETAILS.md#rf-detr-nano) | `sdk.onnx`, 1 thread | `flat.onnx` |
| [SAM 2.1 Hiera Tiny](DETAILS.md#sam-21-hiera-tiny) | Yes | Yes |
| [SDXL AutoencoderKL decoder](DETAILS.md#sdxl-autoencoderkl) | 1 thread | Yes |
| [Chronos-2](DETAILS.md#chronos-2) | Yes | Yes |
| [GLiNER small v2.1](DETAILS.md#gliner-small-v21) | Yes | Yes |
| [HTDemucs](DETAILS.md#htdemucs-stereo-separation) | `stable` export | `stock` export |
| [Community-1](DETAILS.md#community-1-segmentation-and-speaker-embeddings) | Yes | Yes |
| [MOSS Nano decoder for VieNeu](DETAILS.md#vieneu-387-and-moss-nano) | Yes | Yes |
| [Phonon 31M: Mimi decoder](DETAILS.md#phonon-31m-english) | Yes | Yes |
| [Phonon 31M: prompt and step](DETAILS.md#phonon-31m-english) | 1 thread | Cache on the device, see section |
| [Piper Lessac medium](DETAILS.md#piper-lessac-medium) | 1 thread | No |
| [Kitten TTS 2 Pico, ALBERT prefix](DETAILS.md#kitten-tts-2-pico-english) | 1 thread | Only with `numThreads = 1` |
| [Kokoro 82M](DETAILS.md#kokoro-82m) | 1 thread | No |
| [YOLO11n](DETAILS.md#yolo11n) | 1 thread | Yes |
| [TabICL v1](DETAILS.md#tabicl-v1) | 1 thread | Yes |
| [Wav2Vec2 Base 960h](DETAILS.md#wav2vec2-base-960h) | 1 thread | Yes |
| [ViTPose Plus Small](DETAILS.md#vitpose-plus-small) | 1 thread | Yes |
| [Granite PatchTST](DETAILS.md#granite-patchtst) | 1 thread | Yes |
| [Real-ESRGAN x4plus anime 6B](DETAILS.md#real-esrgan-x4plus-anime-6b) | 1 thread | Yes |
| [timm ResNet-50 A1](DETAILS.md#timm-resnet-50-a1) | 1 thread | Yes |
| [Smart Turn v3.2](DETAILS.md#smart-turn-v32) | 1 thread | Yes |
| [ArcFace Buffalo L](DETAILS.md#arcface-buffalo-l) | 1 thread, also with ORT 1.22.0 | Yes |
| [Surya REC2 vocabulary projection](DETAILS.md#surya-rec2-vocabulary-projection) | 1 thread | Yes |
| [Two-view VGGT](DETAILS.md#two-view-vggt) | 1 thread | Yes |
| [Granite Docling 258M](DETAILS.md#granite-docling-258m) | 1 thread | Yes |
| [Laya English](DETAILS.md#laya-english) | 1 thread | `/webgpu` entry |
| [Loudr-1 vocoder](DETAILS.md#loudr-1-vocoder) | 1 thread | `/webgpu` entry, NCHW options |
| [Cohere Transcribe 2.0 Nano](DETAILS.md#cohere-transcribe-20-nano) | Yes | `/webgpu` entry |
| [Canary 1B v2](DETAILS.md#canary-1b-v2) | 1 thread | Yes |
| [Qwen3 ASR 0.6B](DETAILS.md#qwen3-asr-06b) | 1 thread | Yes |
| [Qwen3.5 0.8B image tower and heads](DETAILS.md#qwen35-08b-image-answers) | 1 thread | `/webgpu` entry |
| [Basal 2.0 Mini](DETAILS.md#basal-20-mini-decisions) | 1 thread | `/webgpu` entry |
| [Kev 0.8B](DETAILS.md#kev-08b-decisions) | 1 thread | `/webgpu` entry |
| [Clef Flash](DETAILS.md#clef-flash-decisions) | 1 thread | `/webgpu` entry |
| [Nemotron Parse 2.0 text decoder](DETAILS.md#nemotron-parse-20-text-decoder) | 1 thread | `/webgpu` entry, cache on the device |
| [ACE-Step 1.5 Turbo](DETAILS.md#ace-step-15-turbo-songs) | 1 thread | `/webgpu` entry, audio decoder only |
| [VoxCPM2 audio decoder](DETAILS.md#voxcpm2-audio-decoder) | Yes | `/webgpu` entry |
| [ZONOS3-Mini codec layers and head](DETAILS.md#zonos3-mini-speech) | 1 thread | `/webgpu` entry |
| [Regression forests](DETAILS.md#regression-forests) | ORT 1.22.0 only | ORT 1.22.0 only |
| [ViT Base](DETAILS.md#vit-base) | 1 thread | 1 thread |
| [FLAN-T5 Small](DETAILS.md#flan-t5-small) | 1 thread | 1 thread |

[Phonon exports and hashes](DETAILS.md#phonon-graphs)

The optional `/plan90` entry exposes separate factories for specific exports.

- [Wav2Vec2 with packed weights](DETAILS.md#wav2vec2-with-packed-weights)
- [FLAN-T5 prefix logits](DETAILS.md#flan-t5-small-prefix-logits)
- [FLAN-T5 from one ONNX file](DETAILS.md#flan-t5-small-from-one-onnx-file)
- [Vocos decoder](DETAILS.md#vocos-decoder-on-wasm-and-webgpu)
