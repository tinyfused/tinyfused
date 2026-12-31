# Details of @tinyfused/parakeet

## Switch in one line

```bash
npm install --save-exact parakeet.js@1.4.4 @tinyfused/parakeet
```

Then import `fromHub` from this package where you want acceleration; everything else stays as it is:

```js
import { fromHub } from "@tinyfused/parakeet";   // instead of "parakeet.js"
const model = await fromHub("parakeet-tdt-0.6b-v3", { backend: "webgpu-hybrid", encoderQuant: "fp16", decoderQuant: "fp32" });
const plain = await model.transcribe(pcm16k, 16000);                              // { utterance_text, words: [], metrics, is_final: true }
const timed = await model.transcribe(pcm16k, 16000, { returnTimestamps: true });  // words + tokens with start / end times
model.tinyfused;   // { accelerated: true, path: "tinyfused", reason: null, reasons: [], calls: { accelerated, original }, fallbacks: [...], kernels }
```

Switch back any time: import `fromHub` from `"parakeet.js"` again (or `npm uninstall @tinyfused/parakeet`); nothing
else changes. Which path ran is always in `model.tinyfused` (details under "Which parakeet.js, and which path ran").

## Parakeet v3 on browser WASM

```js
import { fromHub } from "@tinyfused/parakeet"
const model = await fromHub("parakeet-tdt-0.6b-v3", { backend: "wasm" })
const result = await model.transcribe(pcm16k, 16000, { returnTimestamps: true })
```

With the default INT8 encoder and decoder, the wrapper checks the encoder
bytes against the tested v3 revision `e5356bf6e24bdb7a269536b0e9e7869bc034b893`.
It preserves your revision and uses the SDK's own model resolver. A different
encoder digest, unavailable SIMD or unsupported options select stock.
If preparing the optimized sessions fails, the loader uses the original
URLs once and reports the reason. Errors during transcription propagate.
The Node build of ONNX Runtime treats SDK blob URLs as filesystem paths.
Native Node inference with this loader remains unsupported.
Pass `tinyfused: { accelerate: false }` to disable the adapter.

The original SDK model runs the frontend and decoder. TinyFused supplies the
24 relative position products to the WASM encoder. All other operations run
in ONNX Runtime. Check `model.tinyfused.kernels` for `wasm-i8-linear-pos`.
Here `calls.accelerated` counts completed encoder runs and `projections` counts
individual matrix products. One length up to 256 encoded frames is cached
per session (at most 48 MiB). Audio and transcript data stay out of this
cache. Longer inputs compute these products afresh and require additional
temporary memory. First use includes graph preparation and can cost more
than stock. Use the SDK's usual session release methods when finished.

The results and call routing below concern WebGPU unless otherwise stated.

## Results

See [measured call times](README.md#speed) for Parakeet v2
on an Apple M3 Pro with Chrome 159. The first call compiles shaders.

**Decoder precision affects both accuracy and memory.** With `decoderQuant: "fp32"`,
ten recordings of 2–59 seconds on an M3 Pro took 15–23% longer to encode and decode
than with INT8. Decoder GPU buffers grew from 126 MB to 158 MB. FP32 matched all
1,035 reference tokens from NVIDIA NeMo. INT8 differed on six tokens.
Use the same decoder precision on both systems when measuring speed.

## Which parakeet.js, and which path ran

Use `parakeet.js@1.4.4` as a peer dependency. The SDK exports no version number, so
TinyFused checks exported names and class methods. If they differ, `fromHub()`
uses the original library. Versions with identical API shapes cannot be distinguished
by this check. Pin the version and avoid replacing the original with an npm alias.

Look at `model.tinyfused.path`, `reason`, `kernels` and `calls` to see which
implementation handled each request. TinyFused loads the original on demand for
unsupported calls. If the GPU lacks `shader-f16`, use `encoderQuant: "fp32"` for
those calls. The original may fail to load an FP16 encoder on that hardware.

## Compatibility

| call / option | what runs |
|---|---|
| `fromHub("parakeet-tdt-0.6b-v3" \| "ysdede/parakeet-tdt-0.6b-v3-onnx" \| "parakeet-tdt-0.6b-v2" \| "ysdede/parakeet-tdt-0.6b-v2-onnx", { backend: "webgpu" \| "webgpu-hybrid", encoderQuant: fp32 \| fp16, decoderQuant: int8 \| fp32 })` on a GPU with `shader-f16` (32-lane `subgroups` if present; see the subgroups-free row) | **tinyfused kernels** (encoder fp16 file; decoder from the fp32 file, rounded to int8 in the browser unless you ask for `"fp32"`) |
| the same calls on a GPU with `shader-f16` but without `subgroups` (e.g. Safari 26 on Apple GPUs) | **tinyfused kernels, subgroups-free profile** (`kernels: "fma-noSG"`: the attention score is summed by one thread per key instead of a subgroup sum). Gate on the M1 with the feature hidden: v3 WER 1.921 (parakeet.js fp32 decoder 1.868, int8 1.921), 94 / 100 transcripts equal to the fp32-decoder run, the same transcripts as our subgroup profile on all 100; v2 WER 1.708 = the fp32-decoder run, 96 / 100. Speed on the M1 within session noise of the subgroup profile. No Safari row measured yet |
| the same calls on a GPU without `shader-f16` (Chrome on Linux / NVIDIA), with or without `subgroups` | **tinyfused kernels, no-shader-f16 profile** (`kernels: "fma-u16x"`, or `"fma-u16x-noSG"` with neither feature): f16 weights read as 32-bit words, f32 math. Gate on the M1 with the path forced: v3 WER 1.921, the same 6 / 100 transcripts differ from the fp32-decoder run as on the default path. The RTX 3090 supports this profile |
| `transcribe(pcm, 16000)` (plain transcript), ≤ 80 s | **tinyfused kernels**, same result shape as parakeet.js; `metrics` has only `total_ms` and `rtf` (stages are fused) |
| the text of a transcript | same rule as parakeet.js 1.4.4 for equal tokens. Its rule drops the space before a word that starts with an accented letter or a symbol, so French reads `avoirété` and `parte,ô`. This is the original's behaviour |
| `transcribe(pcm, 16000, { returnTimestamps: true })`, `returnConfidences` off | **tinyfused kernels**: parakeet.js's full result shape (`words`, `tokens`, times); see the timestamp tolerance below |
| `returnConfidences: true` (the parakeet.js README example asks for it), decoder state / streaming, `frameStride`, other sample rates | original, per call (a second model download on first use) |
| `getFrameTimeStride`, `frameToTime`, `getStreamingConstants`, `getPreprocessorBackend`, `setPreprocessorBackend`, `resetMelCache`, `clearIncrementalCache`, `endProfiling`, `createStreamingTranscriber` | answer at once with the values of parakeet.js, without loading the original. The chunks of a streaming transcriber need the decoder state, so they run in the original |
| `transcribeLongAudio`, `computeFeatures` | original, loaded on first use. Data fields that parakeet.js does not declare (e.g. `tokenizer`) are not on the accelerated model and read `undefined`; the types have none either |
| Unsupported WASM configurations, other models, other quants, a WGSL without `packed_4x8_integer_dot_product` (the int8 decoder needs it) | original |
| checked with simulated faults (M1): no WebGPU, no adapter | ours = the original in every case; with the example's `encoderQuant: "fp16"` and no WebGPU / adapter, parakeet.js itself cannot load and both raise its same error. A GPU without `subgroups`, without `shader-f16`, or without both is accelerated (profiles above; checked on the M1 with the features hidden: the original's transcript). With `shader-f16` hidden and the example's `encoderQuant: "fp16"`, ours transcribes while parakeet.js itself cannot load (its error "Program Transpose requires f16 but the device does not support it"; use `"fp32"` for it, as its message says). This is the one documented case where this package returns a transcript and the original throws |

### Module format, Node and bundlers

- The package is ESM only (`"type": "module"`) and declares `engines.node >= 24`. On Node 24, `require('@tinyfused/parakeet')`
  loads it through Node's `require(esm)` support and returns the same exports as `import`. Toolchains that need a
  CommonJS build, such as Jest without ESM support or webpack 4, are not supported.
- `@tinyfused/parakeet/package.json` is exported for tooling that reads it.

## Equivalence

The following decoder tests used INT8 on Apple M1 with Chrome 158.
The reference was parakeet.js 1.4.4 in `webgpu-hybrid` mode with an FP16 encoder,
an FP32 decoder, the JavaScript preprocessor and one CPU thread. Both implementations
used ONNX Runtime Web 1.31.1. Each model ran on 100 LibriSpeech test-clean recordings.

| Model | TinyFused word error rate | Reference | Identical transcripts |
| --- | ---: | ---: | ---: |
| v2 | 1.708% | 1.708% | 96/100 |
| v3 | 1.921% | 1.868% | 94/100 |

The allowed change in word error rate was 0.3 percentage points. Differences included
names, punctuation and capitalization. On 73 separate v3 clips with matching tokens,
95.1% of token timestamps were identical. The largest difference was 0.24 s.
The timestamp check covers v3 only.

## Memory

Relative-position tables grow with the longest clip. Crossing a new size threshold
cost 45–173 ms once in the WebGPU tests. Encoder activation buffers grow in steps
of 10, 20, 40 and 80 seconds. The v3 test on an Apple M1 in Chrome 158 measured
1,473 MB of peak requested GPU buffers for a 5.9 s clip, versus 1,273 MB with
parakeet.js. Actual peak usage depends on decoder precision and clip length.

## Limits

- Clips longer than 80 seconds, `returnConfidences`, streaming and long-audio calls
  use the original model and can require a second download.
- TypeScript: with `moduleResolution: "nodenext"`, parakeet.js 1.4.4's own declaration files do not resolve (their
  relative imports have no file extensions), so its model type, and with it `model.tinyfused`, is `any` there. With
  `"bundler"` (Vite's template) both are fully typed.

## Credits and licences

Parakeet TDT 0.6B v3 and v2 by NVIDIA (CC-BY-4.0); ONNX conversions ysdede/parakeet-tdt-0.6b-v3-onnx and
ysdede/parakeet-tdt-0.6b-v2-onnx (CC-BY-4.0); parakeet.js
by ysdede (MIT), used unchanged as a dependency; the timestamp path follows parakeet.js 1.4.4's `transcribe()`; ONNX
Runtime Web (MIT). tinyfused code: MIT (`LICENSE`).
