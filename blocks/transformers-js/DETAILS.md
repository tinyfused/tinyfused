# Details of @tinyfused/transformers

[Supported models](README.md#supported-models) · [Call options](#compatibility) · [Errors](#errors-after-the-accelerated-path-started) · [Benchmarks](README.md#speed)

**Without a GPU the original runs by default except for Silero VAD in browsers.** The WASM routes below for MiniLM, DINOv2, MarianMT, T5, BART,
Florence-2 and, in Node, Silero VAD also need `tinyfused: { accelerate: true }`, because the original was
faster in the measured CPU cases.

## Use it

Keep your own transformers.js and add this package next to it:

```bash
npm install --save-exact @huggingface/transformers@4.4.0 @tinyfused/transformers
```

Import from `@tinyfused/transformers` only where you want acceleration; the rest of your code keeps importing
`@huggingface/transformers`:

```js
import { pipeline } from "@tinyfused/transformers";   // same call signature as Transformers.js
```

- **Tested versions.** `@huggingface/transformers` is a peer dependency (`^4.3.2 || ^4.4.0`: any 4.x from 4.3.2). Acceleration runs only on the
  tested Transformers.js versions **4.3.2** and **4.4.0**. On any other installed version every call goes to
  transformers.js itself, and `.tinyfused.reason` says `untested transformers.js X.Y.Z`. An app on a version below
  4.3.2 gets npm's own peer-dependency error (`ERESOLVE`) at install time and nothing is changed; with
  `--legacy-peer-deps` it installs, but calls use your installed Transformers.js.
- **Node.** The lowest tested version is 24.19.0: there and on 26.15.1 the unit tests pass on Linux. `engines` asks for
  Node 24 or newer.
- **At load time**, `.tinyfused.path` and `.tinyfused.reason` describe the selected pipeline.
  An active pipeline can still pass individual requests to Transformers.js.
- **After inference**, compare `.tinyfused.calls` with its values before the call, where available.
  An increase in `accelerated` means the primary TinyFused path ran. An increase in `original`
  means Transformers.js handled the call. Check `.tinyfused.fallbacks` for per-call reasons.
- **To switch back**, restore the original import.

## Examples

```js
import { pipeline } from "@tinyfused/transformers";   // instead of "@huggingface/transformers"
const extractor = await pipeline("feature-extraction", "onnx-community/all-MiniLM-L6-v2-ONNX", { device: "webgpu" });
const before = extractor.tinyfused.calls?.accelerated ?? 0;
const output = await extractor("This is a simple test.", { pooling: "mean", normalize: true });   // Tensor [1, 384]
const { calls, fallbacks, reason } = extractor.tinyfused;
console.log((calls?.accelerated ?? 0) - before, calls, fallbacks, reason);
await extractor.dispose();

const transcriber = await pipeline("automatic-speech-recognition", "Xenova/whisper-tiny.en", { device: "webgpu" });
const { text } = await transcriber("https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav");

// SlimSAM, the way the transformers.js segment-anything WebGPU example calls it
import { SamModel, AutoProcessor, RawImage, Tensor } from "@tinyfused/transformers";
const model = await SamModel.from_pretrained("Xenova/slimsam-77-uniform", { device: "webgpu", dtype: "fp32" });
const processor = await AutoProcessor.from_pretrained("Xenova/slimsam-77-uniform");
const image = await RawImage.read("https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/corgi.jpg");
const inputs = await processor(image);
const embeddings = await model.get_image_embeddings(inputs);          // once per image
const input_points = new Tensor("float32", [x, y], [1, 1, 1, 2]);      // in the 1024-px resized frame, as the example does
const input_labels = new Tensor("int64", [1n], [1, 1, 1]);
const { pred_masks, iou_scores } = await model({ ...embeddings, input_points, input_labels });
const masks = await processor.post_process_masks(pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes);

// Reranking, the way the mxbai-rerank-xsmall-v1 model card calls it
import { AutoTokenizer, AutoModelForSequenceClassification } from "@tinyfused/transformers";
const id = "mixedbread-ai/mxbai-rerank-xsmall-v1";
const tokenizer = await AutoTokenizer.from_pretrained(id);
const reranker = await AutoModelForSequenceClassification.from_pretrained(id, { device: "webgpu", dtype: "fp32" });
const pairs = tokenizer(new Array(docs.length).fill(query), { text_pair: docs, padding: true, truncation: true });
const { logits } = await reranker(pairs);   // Tensor float32 [docs.length, 1]
```

Keep using the tokenizers, `env` and `Tensor` from your installed Transformers.js.
For text embeddings, call `extractor(texts, options)` directly. Some wrappers expose
the model ID as `extractor.model`. If you need the underlying model object, pass
`{ tinyfused: { accelerate: false } }` when creating the pipeline to get the original SDK pipeline.

### DINOv2 Small FP32 in Node and Chrome

For a Transformers.js 4.3.2 or 4.4.0 application that already uses the FP32 export,
change the import. The SDK still prepares the image.

```js
import { pipeline } from '@tinyfused/transformers';

const extract = await pipeline('image-feature-extraction', 'Xenova/dinov2-small', {
  dtype: 'fp32', tinyfused: { accelerate: true },
});
try {
  const features = await extract(image);
  console.log(features.dims, extract.tinyfused.calls);
} finally {
  await extract.dispose();
}
```

The same route covers `AutoModel` and `Dinov2Model`. With explicit
`dtype: 'fp32'`, the default device, Node `cpu` and browser `wasm` use a
WASM SIMD worker for 224 × 224 inputs. Keep the SDK cache, default file
selection and default revision. The loader checks the FP32 ONNX digest.
Serve `vit_worker.js` and its relative module imports alongside the package.
Unsupported exports or calls use the SDK. Select `device: 'webgpu'` for
the GPU route. DINOv2 Base has no WASM kernel in this package.

### Experimental CLAP audio classification

The default path stays with Transformers.js. To exercise the experimental
FP32 implementation with [the unfused export](https://huggingface.co/Xenova/clap-htsat-unfused/tree/c28f2883575e590e04d3146ff0713c2448d691ba),
change the pipeline import and opt in. Keep the usual SDK input and result types.

```js
import { pipeline } from '@tinyfused/transformers';

const classify = await pipeline('zero-shot-audio-classification', 'Xenova/clap-htsat-unfused', {
  device: 'webgpu', // 'wasm' in a browser or 'cpu' in Node for WASM SIMD
  dtype: 'fp32',
  tinyfused: { accelerate: true },
});
try {
  const scores = await classify(audio48k, ['speech', 'music']);
  console.log(scores, classify.tinyfused.calls);
} finally {
  await classify.dispose();
}
```

On `webgpu` the `dtype` can be left out, because Transformers.js then loads FP32.
Set `dtype: 'fp32'` on `wasm`, where it would load 8-bit weights, and in Node.

Pass a mono 48 kHz Float32Array. The SDK prepares the features and labels.
One spectrogram and one to eight right-padded captions of up to 77 tokens
can run through both towers. Other shapes go through the original model.
The browser needs the SDK cache enabled and local loading disabled. A pinned
revision without a progress callback requires a readable cache entry.
On Node, use the default revision. Explicit commit pins delegate to the SDK.
TinyFused checks the export digest before reading weights. The original
session remains resident for unsupported calls. Allow room for both models.

The WASM path uses SIMD for projections and JavaScript for attention.
It was slower than native ONNX Runtime on Node. Use the call counters to
check execution. The experimental option gives no latency guarantee.

### Grounding DINO Tiny

Import the pipeline from `@tinyfused/transformers` and use the original
Transformers.js zero-shot detection arguments.

```js
import { pipeline } from '@tinyfused/transformers';

const detect = await pipeline('zero-shot-object-detection',
  'onnx-community/grounding-dino-tiny-ONNX',
  { device: 'webgpu', dtype: 'fp32', tinyfused: { accelerate: true } });
try {
  console.log(await detect(image, ['a cat.']));
} finally {
  await detect.dispose();
}
```

The original runs without `accelerate: true`, because it was as fast in Chrome on
an M3 Pro (1.00 to 1.01) and the smaller graph needs a second session in memory.

Choose `wasm` for Chrome without GPU or `cpu` in Node. The adapter verifies the
FP32 graph digest, keeps the original TopK and removes unused prediction heads.
It retains the original session for unsupported calls. Allow memory for both
sessions. The loader reads the graph from the SDK cache or observes the file
promise when the application supplies a progress callback. Chrome can reject
the 719 MB cache entry. On a cold cache without that callback the SDK may
handle the call. A missing graph, different export or unsupported loader option keeps
the SDK path.

### Experimental BART-large-MNLI

With Transformers.js 4.3.2 or 4.4.0, change the import and keep the original
zero-shot arguments. The adapter verifies the [FP32 graph](https://huggingface.co/Xenova/bart-large-mnli/tree/71a9d2a7c389b1a812afc3cc1668f8c877681b00)
before running an eligible pair.

```js
import { pipeline } from '@tinyfused/transformers';

const classify = await pipeline('zero-shot-classification', 'Xenova/bart-large-mnli', {
  device: 'webgpu', dtype: 'fp32', tinyfused: { accelerate: true },
});
try {
  console.log(await classify('The train arrives tomorrow.', ['sports', 'travel']));
  console.log(classify.tinyfused);
} finally {
  await classify.dispose();
}
```

The original runs without `accelerate: true`. In Chrome on an M3 Pro the process
needed more than 8.8 GB while it loaded, against 7.2 GB with the original alone,
and the speed was not timed.

Use `device: 'wasm'` in Chrome without a GPU or `device: 'cpu'` in
Node on Apple Silicon with relaxed SIMD FMA.
On `webgpu` the `dtype` can be left out, because Transformers.js then loads FP32.
Set `dtype: 'fp32'` on `wasm`, where it would load 8-bit weights, and in Node.
The SDK tokenizes one sentence pair per forward and computes
the probabilities. The adapter accepts one unpadded row with 2 to 160
tokens ending in EOS. Other shapes stay on the original session.

The browser may decline a 1.63 GB cache entry. On the default revision
the experiment uses the SDK progress receiver to read the same model
bytes and checks their digest. This can add metadata requests. With
an explicit pin and no progress callback, or with remote access disabled,
the adapter relies on cached bytes and can stay on stock. Check the
counters after the call. The original session and extra copies of weights
can consume several GB of RAM.

### MarianMT English to German

Change the import from `@huggingface/transformers` to `@tinyfused/transformers`.
The SDK still handles tokenization, generation and text decoding.

```js
import { pipeline } from '@tinyfused/transformers';

const translate = await pipeline('translation', 'Xenova/opus-mt-en-de', {
  device: 'webgpu', dtype: 'fp32', tinyfused: { accelerate: true },
  revision: '1ca130c44c4c5441ef16d48aae521a424ab644f7'
});
try {
  const result = await translate('The orange cat sleeps on a blue chair.', {
    num_beams: 1, do_sample: false, max_new_tokens: 64
  });
  console.log(result, translate.tinyfused?.calls, translate.tinyfused?.marian);
} finally {
  await translate.dispose();
}
```

The original runs without `accelerate: true`, because it was faster in Chrome on
an M3 Pro: these kernels were 0.84 to 0.94 times as fast.

For browser WASM use `device: 'wasm'`. In Node use `device: 'cpu'` and omit
`revision`. Set `dtype: 'fp32'` on every device.
Every route requires the SDK cache and checks the exact FP32
encoder and merged decoder graph hashes. They handle a single unpadded
sequence of up to 160 source tokens with explicit `num_beams: 1` and a
positive integer `max_new_tokens` up to 256. The pipeline sets `max_new_tokens`
to 256 itself. A call without `num_beams: 1` runs the original, because the
model's configuration asks for 4 beams. Batches, sampling and extra generation
options use the SDK as well. Check
`calls.accelerated` after inference. The `marian` counters report completed
encoder and decoder forwards. Use `tinyfused: { accelerate: false }` at
load time to keep the original route.

### T5-small FP32 in Node and Chrome

Use Transformers.js 4.3.2 or 4.4.0 and change the module import in an existing
`text2text-generation` pipeline.

```js
import { pipeline } from '@tinyfused/transformers';

const translate = await pipeline('text2text-generation', 'Xenova/t5-small', {
  device: 'webgpu', dtype: 'fp32', tinyfused: { accelerate: true },
});
try {
  const text = 'translate English to German: A fresh cup of coffee.';
  console.log(await translate(text, { max_new_tokens: 64 }));
  console.log(translate.tinyfused);
} finally {
  await translate.dispose();
}
```

The original runs without `accelerate: true`, because it was as fast in Chrome on
an M3 Pro and faster without a GPU.

Select `device: 'wasm'` for browser WASM or `device: 'cpu'` for Node.
On `webgpu` the `dtype` can be left out, because Transformers.js then loads FP32.
Set `dtype: 'fp32'` on `wasm`, where it would load 8-bit weights, and in Node.
The SDK loads both original FP32 sessions and the tokenizer. TinyFused
checks the two ONNX files in the SDK cache against the hashes of
[Xenova/t5-small](https://huggingface.co/Xenova/t5-small/tree/4e0d91096b13cb313b43a14f35fdbb311a6d9728).
Use the default cache and revision. A missing cache entry, a different
export or an unsupported load option leaves the SDK pipeline intact.
The additional weights and scratch space cost memory. Always dispose the pipeline.

For one unpadded sequence of 1 to 160 tokens and greedy generation of
up to 256 new tokens the adapter runs both stacks. The SDK handles
tokenization, cache updates, sampling and decoding. Keep the model,
sessions and generation configuration unchanged. Additional generation
options, batches and explicit supplied caches use the SDK. Direct
`model.forward` stays with the SDK. Device errors follow the shared
[replay policy](#errors-after-the-accelerated-path-started).

Check the change in `.tinyfused.calls.accelerated` after a successful
request. The counter measures completed generations. See
`.tinyfused.calls.original` and `.tinyfused.fallbacks` for stock calls.
Neither an active status nor a successful request establishes a speedup.

### MiniLM FP32 in Node and Chrome

Change the import and keep the SDK call.

```js
import { pipeline } from '@tinyfused/transformers';

const pipe = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
  dtype: 'fp32', tinyfused: { accelerate: true },
});
try {
  const result = await pipe(['train station', 'rail ticket'], {
    pooling: 'mean', normalize: true,
  });
  console.log(result.dims, pipe.tinyfused.backend, pipe.tinyfused.calls);
} finally {
  await pipe.dispose();
}
```

The default device and explicit Node `cpu` or browser `wasm` use a single
WASM SIMD worker. Browser `device: 'webgpu'` uses the WebGPU encoder.
Both use the SDK tokenizer and the same verified `onnx/model.onnx` from
the SDK cache. Keep the default file selection. The browser cache
also supports revision `751bff37182d3f1213fa05d7196b954e230abad9`.
The worker needs no cross-origin isolation. Serve `fwd5_leader.js` alongside the
browser modules. Bundlers that omit this worker asset fall back to the SDK.

The supported call returns a normalized FP32 vector of width 384 per
string. A batch containing any input longer than 256 tokens including
special tokens goes to the SDK. Other pooling modes, quantized output,
unverified exports and custom session options also use the SDK.
For example, calling `pipe(texts)` without mean pooling and normalization
increments `calls.original` even on an active MiniLM wrapper.
`calls.accelerated` counts completed primary calls. `backend` names
the primary engine. `calls.cpu` is reserved for the optional FP16
short-text path below. The wrapper exposes the model ID as `pipe.model`.
Use the original SDK for direct calls to the underlying model object.

### Silero VAD on WASM and WebGPU

For an existing Transformers.js 4.3.2 or 4.4.0 application, change the import and keep
passing the model card's explicit configuration. The caller owns the state.

```js
import { AutoModel, PretrainedConfig, Tensor } from '@tinyfused/transformers';

const vad = await AutoModel.from_pretrained('onnx-community/silero-vad', {
  config: new PretrainedConfig({ model_type: 'custom' }), dtype: 'fp32',
});
try {
  const sr = new Tensor('int64', BigInt64Array.of(16000n), []);
  let state = new Tensor('float32', new Float32Array(256), [2, 1, 128]);
  for (const chunk of chunks) { // Float32Arrays of 512 samples at 16 kHz
    const input = new Tensor('float32', chunk, [1, 512]);
    const { output, stateN } = await vad({ input, sr, state });
    state = stateN;
    console.log(output.data[0]);
  }
  console.log(vad.tinyfused.backend, vad.tinyfused.calls);
} finally {
  await vad.dispose();
}
```

At 8 kHz use `8000n` and 256 samples per 32 ms chunk. Missing configuration
leaves loading to Transformers.js, including any error fetching its config.
The adapter verifies the SHA-256 digest of the supported ONNX export.
Use the default device, or specify `wasm` on Web and `cpu` in Node. An
explicit GPU request or ambiguous backend stays with the SDK.
`vad.tinyfused.arithmetic` reports `split` for ORT Web and `fused` for native ORT.
ORT Web uses SIMD with separate float32 products and sums. For native ORT,
the adapter requires relaxed SIMD with fused multiply-add. An unknown
export or missing SIMD support routes to the original SDK. The call
counters show which implementation ran. Speed is unqualified.

With the default browser device, batches of 32–64 independent streams can
use WebGPU. Each call processes one 32 ms frame per stream. Supply
normalized audio in `[-1, 1]` and pass back `stateN` in the same stream
order. TinyFused selects this kernel only for ORT Web
`1.31.0-dev.20260914-8d85527a0`, which Transformers.js 4.3.2 uses, in Chromium 159
on Apple `metal-3` hardware. With Transformers.js 4.4.0 these batches use WASM.
Other eligible calls use WASM, including an explicit `device: 'wasm'`.
An explicit `device: 'webgpu'` selects the original SDK implementation.

`vad.tinyfused.devices` counts completed WASM and WebGPU calls separately.
`backend` names the most recent successful TinyFused backend.
Use `webgpuUnavailable` to check why this model or host cannot use WebGPU.
The device is checked on the first eligible batch. An absent reason
before that call does not confirm availability. After a successful WebGPU call,
`adapter` identifies the device. A WASM call clears it.
Call `dispose()` to drain pending work and release the device.

## Errors after the accelerated path started

The Python packages raise `TinyfusedError` when a call fails after native execution has started, and they do not
rerun the original. By default this package does something different: it replays that call on the original
transformers.js. Every accelerated call is an idempotent forward (an embedding, a score, a transcript), so the replay
computes the same call. The replay is counted in `.tinyfused.calls.original`, and
`.tinyfused.fallbacks` names it as `accelerated path failed: …`.

Turn replay off with `{ tinyfused: { strictErrors: true } }` per model or pipeline,
or with `TINYFUSED_STRICT_ERRORS=1` in the environment (Node, Bun or Deno; browsers have no env). With either one set,
the call rejects with an `Error` whose `name` is `'TinyfusedError'`, whose `cause` is the accelerated error, and whose
message says the original was not rerun. An explicit `strictErrors: false` overrides the environment. Load-time
declines and per-call input checks are not errors: they go to the original with a reason, as before.

For embeddings, strict mode also stops a failed optional WASM call before a second attempt on WebGPU.
In the default mode, a successful WebGPU retry increments `.tinyfused.calls.accelerated` and records the
WASM error in `.tinyfused.fallbacks`. A successful optional FP16 WASM call increments `.tinyfused.calls.cpu`.
Always await `pipe.dispose()` when finished. It refuses new calls
and waits for active calls and comparisons before releasing resources.

## Advanced: redirect existing imports

Use the [TinyFused bundler plugin](../../packages/tinyfused-js/README.md#setup)
or a scoped import map to route your app's imports. Keep the original Transformers.js
available to the adapter for fallback. A global npm alias would make the adapter
import itself.

For a browser app under `/app/`, host the original library and the adapter outside
that directory. Adjust these paths to the JavaScript modules you serve.

```html
<script type="importmap">
{
  "imports": { "@huggingface/transformers": "/vendor/transformers.js" },
  "scopes": { "/app/": { "@huggingface/transformers": "/vendor/tinyfused/tf_transformers.js" } }
}
</script>
```

## Compatibility

| call / option | what runs |
|---|---|
| `automatic-speech-recognition` with `onnx-community/whisper-base`, explicit FP32 and opt-in | [Whisper Base on WASM](#whisper-base-on-wasm) |
| `translation` with `Xenova/opus-mt-en-de` and `tinyfused: { accelerate: true }` | [FP32 on WASM and WebGPU](#marianmt-english-to-german) |
| `text2text-generation` with `Xenova/t5-small` and `tinyfused: { accelerate: true }` | [FP32 on WASM and WebGPU](#t5-small-fp32-in-node-and-chrome) |
| `feature-extraction` with `onnx-community/all-MiniLM-L6-v2-ONNX` (the transformers.js docs' model), `Xenova/all-MiniLM-L6-v2`, `Xenova/bge-small-en-v1.5`, `Xenova/bge-base-en-v1.5`, `Xenova/multilingual-e5-small`, `Xenova/paraphrase-multilingual-MiniLM-L12-v2`, `Supabase/gte-small` (the pglite-semantic-search example's model); `device: "webgpu"`; `dtype` fp32 / fp16 / auto / unset; adapter with `shader-f16` and `subgroups` | **tinyfused kernels** (`dtype: "fp32"`: the fp32 export, f32 weights and f32 math, within relative error 1e-5 of the original's WASM fp32 output; fp16 / auto / unset: f16 weights; `.tinyfused.weights` says which) |
| call options `{ pooling: <the model's pooling>, normalize: true }` (mean: MiniLM, e5, multilingual-MiniLM, gte-small; cls: bge) | **tinyfused kernels**; output = transformers.js's `Tensor`, float32 `[n, dim]` |
| `pooling: "none"`, the other pooling, `normalize: false`, `quantize: true` | original, per call |
| an input longer than the model's max sequence length (256 / 512 / 512 / 512 / 512 / 128 / 512 tokens) | original, per call |
| `automatic-speech-recognition` with the Xenova or onnx-community ids of whisper-tiny.en, whisper-tiny, whisper-base, whisper-base.en, whisper-small; `device: "webgpu"`; plain transcription of ≤ 30 s (URL or 16 kHz `Float32Array`); English-only models without `language`; multilingual models with a supported language | **tinyfused kernels** |
| `automatic-speech-recognition` with `onnx-community/moonshine-base-ONNX`, `device: "webgpu"`, URL or 16 kHz `Float32Array` of 1–30 s, or an array of them, no call options; adapter with `shader-f16` (with or without `subgroups`, see the subgroups-free row) | **tinyfused kernels** (arrays: the many-clip decoder) |
| `automatic-speech-recognition` with `onnx-community/moonshine-tiny-ONNX`, `device: "webgpu"`, an ARRAY of ≥ 2 URLs or 16 kHz `Float32Array`s of 1–30 s each, no call options; adapter with ≥ 283 MB storage buffers (with or without `subgroups`, see the subgroups-free row) (`shader-f16` not needed) | **tinyfused kernels** (all-f32 many-clip decoder) |
| Moonshine tiny single clips (`await t(pcm)`, `await t(url)`) | original, per call (by design) |
| [Moonshine Base and Tiny FP32](#moonshine-on-wasm) on WASM with explicit opt-in | **experimental SIMD128** |
| WebGPU Moonshine with call options, clips under 1 s or over 30 s, other Moonshine ids (e.g. `UsefulSensors/moonshine-tiny`), other devices | original, per call |
| ASR with `language` unset on a multilingual model (the original auto-detects; we do not), an unsupported language, `task: "translate"`, `return_timestamps`, `chunk_length_s`, beams, longer audio | original, per call (including the original's own errors, e.g. `language` on an English-only model throws in both) |
| `SamModel.from_pretrained("Xenova/slimsam-77-uniform", { device: "webgpu", dtype: fp32 / fp16 / auto / unset })` on any WebGPU adapter (with or without `shader-f16`): `get_image_embeddings({ pixel_values [1, 3, 1024, 1024] })`, and `model(...)` / `forward(...)` with `input_points` `[1, 1, P ≤ 10, 2]` and optional `input_labels` (1, 0, −1) | **tinyfused kernels** (image encoder, prompt encoder and mask decoder); outputs = transformers.js `Tensor`s with the original's names, dims and dtypes |
| `AutoProcessor.from_pretrained("Xenova/slimsam-77-uniform")` → `post_process_masks` with its default options (mask_threshold 0, binarize true, 1024 pad), one image, masks `[1, 1, 3, 256, 256]` | **tinyfused kernel** (both resizes + threshold in one GPU pass); every other processor method is the original's |
| `model.tinyfused.upload` on an accelerated SlimSAM model | diagnostics of the pixel upload path: `{ stage, staged, direct }` (`staged` / `direct` = counts of uploads through the reused staging buffer / through `queue.writeBuffer`; setting `stage = false` forces `writeBuffer` for later calls). Same bytes, same outputs on either path; absent on the original path |
| SAM with `input_boxes`, `input_masks`, batch or point-batch > 1, more than 10 points, other image sizes, other `post_process_masks` options; other SAM ids | original, per call (the original model is loaded on first need, with the caller's options) |
| `AutoModelForSequenceClassification.from_pretrained("mixedbread-ai/mxbai-rerank-xsmall-v1", { device: "webgpu", dtype: fp32 / auto / unset })` on any WebGPU adapter (with or without `shader-f16`): `model(inputs)` / `forward(inputs)` with `input_ids` `[B ≤ 64, S ≤ 512]` and a right-padded `attention_mask` | **tinyfused kernels** (f16-exact weights, f32 math); output `{ logits }` = transformers.js `Tensor` float32 `[B, 1]` |
| `AutoTokenizer.from_pretrained("mixedbread-ai/mxbai-rerank-xsmall-v1")` | the original tokenizer with an exact memo on its default call (same ids, bit for bit, on 15,706 gate calls); non-ASCII texts and other options run the original code |
| reranker with B > 64, S > 512, left padding, extra inputs, `dtype` q8 / fp16 / …, `device` other than webgpu; other sequence-classification ids | original (per call for shapes; the original model is loaded on first need) |
| `Florence2ForConditionalGeneration.from_pretrained("onnx-community/Florence-2-base-ft", { device: "webgpu", dtype: "fp32" / unset / an object whose values are all "fp32" })` on an adapter with `shader-f16`: `generate({ ...processor(image, prompt), max_new_tokens: 1–270 })`, batch 1, prompt ≤ 63 tokens | **tinyfused kernels** (DaViT vision encoder, BART encoder, decoder with a GPU greedy loop: no-repeat-3-gram, forced BOS / EOS, as transformers.js 4.3.2 applies them); output = the original's int64 `Tensor` `[1, n]`. Processor, tokenizer and `post_process_generation` are the original's |
| Florence with `num_beams`, `do_sample`, `generation_config`, a streamer or any other generation option, `max_new_tokens` unset or > 270, batch > 1, a padded `attention_mask`; other Florence ids (e.g. `onnx-community/Florence-2-base`, `-large-ft`); `dtype` fp16 / q8 / …; `{ tinyfused: { accelerate: false } }` | original SDK with the caller's options |
| `{ tinyfused: { weights: "fp32" } }` on the accelerated Florence id (an addition) | the same kernels and the same values, read from the repo's fp32 ONNX files (1,085.6 MB) instead of the `_fp16` files + an exact patch (543.7 MB; default) |
| `AutoProcessor` / `AutoModel.from_pretrained("onnx-community/wespeaker-voxceleb-resnet34-LM", { device: "webgpu", dtype: fp32 / auto / q4 / bnb4 / unset })` on an adapter with `shader-f16` (f16 storage) or ≥ 20 KB workgroup memory (f32 storage; e.g. Chrome on Linux / NVIDIA): `model(await processor(audio))` with one 16 kHz mono `Float32Array` of 0.11–40 s; or `model({ input_features })` with any float32 `[1, T, 80]` tensor | **tinyfused kernels** (fbank + trunk in one GPU submission; output = the original's name and `Tensor` `[1, 256]` float32) |
| WeSpeaker processor with a `Float64Array` or other input type, or called before the model is loaded | the original processor; the model then runs our trunk from its features |
| WeSpeaker with batch > 1, audio over 40 s, `dtype` q8 / int8 / fp16, another device, `{ tinyfused: { accelerate: false } }` | original, per call (the original model is loaded on first need) |
| any other task, model id, `device` (`wasm`, `cpu`, unset), `dtype` (q8, q4, …), `revision` other than ours | original |
| no WebGPU / no adapter, with `device: "webgpu"` | original — which raises its own error, exactly as without this package (measured: same message on both sides) |
| `feature-extraction` on an adapter with `shader-f16` but without `subgroups` (Safari 26.1 on macOS, from a check on an M3 Pro) with a supported embedding model (five tested with the feature hidden — the onnx-community MiniLM id loads the same kernels and weights as Xenova/all-MiniLM-L6-v2 and was not run separately) | **tinyfused kernels, subgroups-free profile** (the attention's 4-lane reductions go through workgroup memory). Not bit-identical to the subgroup profile in batches (the compiler orders the accumulation differently; both are equally close to an f64 reference); passes the same gate (Safari emulated on the M1 by hiding the feature: top-1 neighbours changed vs fp32 at most transformers.js fp16's own share; b1 5.1–6.2x / throughput 2.7–3.0x vs transformers.js on the same adapter, bge-base 2.7x / 2.4x). No Safari row measured yet |
| `AutoModelForSequenceClassification` with cross-encoder/ms-marco-MiniLM-L6-v2 (or its Xenova port) without `subgroups` | **tinyfused kernels, subgroups-free profile**; gate on the M1 with the feature hidden: rel. L2 2.1e-7, MRR@10 = the original's, top-1 500 / 500 (the reranker gate page). No Safari row measured yet |
| `AutoModelForSequenceClassification` with mixedbread-ai/mxbai-rerank-xsmall-v1 without `subgroups` | **tinyfused kernels, subgroups-free profile** (needs ≥ 20 KB of workgroup memory, which Apple GPUs offer; otherwise the original); gate on the M1 with the feature hidden: rel. L2 3.7e-7, MRR@10 = the original's, top-1 500 / 500 (the SQuAD v2 gate page). No Safari row measured yet |
| `automatic-speech-recognition` with onnx-community/moonshine-base-ONNX (single clips and arrays) or onnx-community/moonshine-tiny-ONNX (arrays) without `subgroups` | **tinyfused kernels, subgroups-free profile** (decoder matrix multiplies reduce through workgroup memory; the many-clip decoder needs ≈ 18 KB of it, which Apple GPUs offer); gate on the M1 with the feature hidden: 73 / 73 transcripts identical to the original fp32 run for both models, same WER (the Moonshine gate pages). About 11–12 % slower than the subgroup profile on the M1. No Safari row measured yet |
| no `shader-f16` (e.g. Chrome on Linux / NVIDIA today); embeddings also without `subgroups` (except the row above) | original; output identical to the original's, bit for bit (simulated faults on the M1). Whisper needs only `shader-f16`, so ASR stays accelerated without `subgroups` (text = the unfaulted run) |
| `{ tinyfused: { accelerate: false } }` | original |
| `await diagnostics({ navigator })` | Returns candidate model IDs without loading weights. With only WASM available an active family lists its WASM subset and the reason WebGPU is unavailable. Skipped families list their known IDs. For CLAP, `activation: 'opt_in'` means a compatible route still requires `tinyfused.accelerate: true`. Inspect `.tinyfused.calls` after inference to confirm execution. |
| `local_files_only: true`, `env.allowRemoteModels = false`, or `env.remoteHost` / `env.remotePathTemplate` other than the Hugging Face default | original, decided before this package requests anything (our weights are pinned files on huggingface.co); the reason is in `.tinyfused.reason` and printed once |
| `feature-extraction` + `{ tinyfused: { b1: "cpu" } }` (opt-in) with Xenova/all-MiniLM-L6-v2, bge-small-en-v1.5, bge-base-en-v1.5 or multilingual-e5-small, a single text of ≤ 32 tokens, on a cross-origin-isolated page | **tinyfused WASM SIMD path** (4 threads, fp16 weights, f32 math); counted in `.tinyfused.calls.cpu` |
| the same opt-in on a page without cross-origin isolation, another id, a longer text or an array; or the CPU path cannot start (e.g. a bundle without the worker file, below) | tinyfused WebGPU kernels as without the option; the reason in `.tinyfused.b1` |
| Node.js | The original by default. With `tinyfused: { accelerate: true }`, WASM for eligible DINOv2 Small FP32, MiniLM FP32, Silero VAD, MarianMT FP32, T5-small FP32 and experimental Whisper Base and Moonshine FP32 calls. Other drop-in calls use the SDK. |
| Deno 2.9.8 (built-in WebGPU, wgpu), SlimSAM (measured on an RTX 3090 only) | **tinyfused kernels**, 102 / 102 calls accelerated; image upload through `queue.writeBuffer` by default there (`model.tinyfused.upload.stage = false`). Other tasks under Deno: not measured |

### Module format, Node and bundlers

- The package is ESM only (`"type": "module"`) and declares `engines.node >= 24`. The original also ships a CommonJS build; this package does not. On Node 24, `require('@tinyfused/transformers')`
  loads it through Node's `require(esm)` support and returns the same exports as `import`. Toolchains that need a
  CommonJS build, such as Jest without ESM support or webpack 4, are not supported.
- `@tinyfused/transformers/package.json` is exported for tooling that reads it.
- No code is loaded from a third-party CDN by default. Two optional paths can use jsDelivr: the ONNX decoder of
  `slimsam.js` (not used by `SamModel`, which runs its own WebGPU decoder) and wabt for a CPU embedder module that is
  not pre-assembled. They refuse before any request unless you set `globalThis.TINYFUSED_ALLOW_CDN = true` (or
  `TINYFUSED_ALLOW_CDN=1` in Node), and the caller keeps the WebGPU path with the reason in `.tinyfused.b1`.

## Sentence embeddings

The following accuracy test used an Apple M1 in Chrome 158 and 1,379 STS-B test pairs.
The reference was the original FP32 WebGPU pipeline with 64 texts per batch.
Each model's Spearman correlation differed by less than 0.0001 from the reference.

| model id | cosine to fp32 (ours / orig fp16) | STS-B Spearman (ours / orig fp32) | top-1 neighbour changed vs fp32 (ours / orig fp16) |
|---|---|---|---|
| onnx-community/all-MiniLM-L6-v2-ONNX | 0.999999 / 0.999975 | 0.820378 / 0.820301 | 0 / 0.73 % |
| Xenova/all-MiniLM-L6-v2 | 0.999999 / 0.999976 | 0.820378 / 0.820301 | 0 / 0.29 % |
| Xenova/bge-small-en-v1.5 | 1.000000 / 0.999990 | 0.858666 / 0.858641 | 0 / 0.07 % |
| Xenova/multilingual-e5-small | 1.000000 / 0.999996 | 0.835573 / 0.835537 | 0.15 % / 0.15 % |
| Xenova/bge-base-en-v1.5 | 1.000000 / 0.999964 | 0.864226 / 0.864194 | 0 / 0.22 % |
| Xenova/paraphrase-multilingual-MiniLM-L12-v2 | 1.000000 / 0.999996 | 0.844137 / 0.844150 | 0.15 % / 0.15 % |

### Single short inputs

Measure with the cadence of your application. On an Apple M1 in Chrome 158,
a MiniLM call took 1.5–3.6 ms depending on preceding work. The original FP32
WASM runtime took about 2.2 ms. A warm batch result can overstate the benefit
for a page that processes a single query after a pause.

For up to 32 tokens, use `tinyfused: { b1: "cpu" }` in a WebGPU pipeline to
request WASM SIMD with four workers, FP16 weights and FP32 math. See
[Compatibility](#compatibility) for the eligible models. This option requires
cross-origin isolation and `SharedArrayBuffer`. Your bundle must also include
the relevant `fwd5_leader.js` or `fwd7_leader.js` worker. If startup fails,
TinyFused uses WebGPU and records the reason in `.tinyfused.b1`.

## Speech recognition

### Moonshine on WebGPU

```js
import { pipeline } from '@tinyfused/transformers';

const asr = await pipeline('automatic-speech-recognition', 'onnx-community/moonshine-base-ONNX', {
  device: 'webgpu', dtype: 'fp32',
});
try {
  console.log(await asr([pcm1, pcm2]), asr.tinyfused.calls);
} finally {
  await asr.dispose();
}
```

Pass URLs or 16 kHz mono float arrays of 1–30 seconds each. Base accepts single clips too.
URLs are decoded and resampled by `read_audio` of Transformers.js, as in the original.
Tiny (`onnx-community/moonshine-tiny-ONNX`) accelerates arrays of at least two clips.
Call options such as `max_new_tokens` send the whole request to Transformers.js.
The SDK receives `progress_callback` for its own assets. Pinned kernel downloads
are separate. The original model, processor and tokenizer stay available.
Calling `asr.model.generate` directly uses the SDK.

**Startup and precision.** The current adapter loads the SDK sessions and a
separate WebGPU engine up front. Base also builds and warms the batch decoder
on its first array call. Budget for both sets of weights, GPU buffers
and initialization. With the FP32 SDK configuration above, Base kernels
use FP16 weights and Tiny kernels use FP32.
Check `asr.tinyfused.moonshine` for the accelerated revision and weight format.
Use `tinyfused: { accelerate: false }` for SDK-only execution. The browser test
checks exact transcripts on two recordings, including repeats and permutations.

### Moonshine on WASM

To try the experimental FP32 route, import the pipeline from
`@tinyfused/transformers` and enable it explicitly. Use `device: 'cpu'`
in Node and `device: 'wasm'` in the browser. The default uses the SDK
because the full model can be slower, especially in Node.

```js
import { pipeline } from '@tinyfused/transformers'

const transcribe = await pipeline('automatic-speech-recognition', 'onnx-community/moonshine-base-ONNX', {
  device: 'wasm',
  dtype: 'fp32',
  tinyfused: { accelerate: true }
})
try {
  const { text } = await transcribe(samples16k)
  console.log(text, transcribe.tinyfused.calls, transcribe.tinyfused.moonshineWasm)
} finally {
  await transcribe.dispose()
}
```

The same call supports `onnx-community/moonshine-tiny-ONNX`. Transformers.js
4.3.2 prepares each unpadded 16 kHz clip and controls generation, token
selection, batching and detokenization. The adapter runs the encoder and
cached decoder for single sequences of 1–30 seconds with a budget of
1–180 new tokens. It uses SIMD128 projections, attention in the encoder
and 32-channel decoder projections. Other generation options use the
original model. Check the per-call changes in both forward counters.

The adapter checks both ONNX files in the SDK cache by SHA-256. It retains
the original SDK sessions alongside the packed weights. Missing or different
files keep the original path.

### Whisper Base on WASM

For Transformers.js 4.3.2 and `onnx-community/whisper-base`, the SDK owns
the processor, tokenizer, generation loop and both fallback sessions.
The WASM path reads the same two FP32 files from the SDK cache and checks
their SHA-256 digests. It needs SIMD128. Browser deployments can pin revision
`27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c`. Node uses the SDK's default
revision and filesystem cache.

```js
import { pipeline } from '@tinyfused/transformers'
const transcribe = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-base', {
  device: 'wasm', dtype: 'fp32', tinyfused: { accelerate: true }
})
try {
  const { text } = await transcribe(samples16k, { language: 'english' })
  console.log(text, transcribe.tinyfused.calls, transcribe.tinyfused.whisperWasm)
} finally {
  await transcribe.dispose()
}
```

Use `device: 'cpu'` for the Node build. This route is experimental.
The stock CPU provider in Node was substantially faster in our tests.
Only `tinyfused.accelerate: true` selects this trial. Plain greedy English
transcription accepts the SDK's default language, `en` or `english` and
up to 444 new tokens. Timestamps, translation, custom generation and
unsupported feature shapes stay with the SDK. The diagnostic counters
report completed encoder and decoder forwards. `relaxed` indicates that
the runtime passed the fused multiply-add check. FP32 logits can differ
slightly across runtimes and reduction orders.

### Whisper revisions and devices

For `onnx-community/whisper-tiny.en`, `whisper-tiny`, `whisper-base`,
`whisper-base.en` and `whisper-small`, the full commit hash used by the
kernel loader is eligible for WebGPU. A different explicit revision, a
short hash or a hash supplied to a Xenova alias goes to Transformers.js.
With a device map, both `encoder_model` and `decoder_model_merged` must specify
WebGPU. Omitted entries keep the SDK's default device through the original pipeline.

```js
import { pipeline } from '@tinyfused/transformers'
const transcribe = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-tiny.en', {
  device: 'webgpu', revision: '794207fec2761281fe63a23a94b7e9f53a4efbc1'
})
try {
  const { text } = await transcribe(samples16k)
  console.log(text, transcribe.tinyfused.whisper, transcribe.tinyfused.calls)
} finally {
  await transcribe.dispose()
}
```

`tinyfused.whisper` reports the actual repository, revision, weight file
format and encoder kernel. File format describes storage. The WebGPU kernels
can use reduced precision even when the SDK would run an FP32 graph.
Use `tinyfused: { accelerate: false }` to keep the original arithmetic.

## Segmentation with SlimSAM

For SlimSAM on WASM,
use `SamModel.from_pretrained('Xenova/slimsam-77-uniform', options)` with
`device: 'cpu'` in Node or `device: 'wasm'` in Chrome, `dtype: 'fp32'`,
`revision: '5850ab45f587c112167512ffef949107115e26a0'` and
`tinyfused: { accelerate: true }`. Both engines fetch a pinned encoder from a
separate model repository. They delegate to the SDK when local models,
a custom cache or cross-origin storage are enabled. Only the model was
exercised on the WASM path.

In Chrome 158 on an Apple M1, the WebGPU test used three images from
transformers.js-docs, four single-point prompts per image and three masks
per prompt. The reference was the original `SamModel` and processor
on WASM with FP32.

| measure | ours | original WebGPU fp32 vs original WASM fp32 (its own cross-runtime floor) | original WebGPU fp16 |
|---|---|---|---|
| image embeddings, max relative L2 | 1.0e-4 | 1.7e-6 | 1.8e-2 |
| masks after `post_process_masks`, min IoU over 36 masks | 0.998 | 0.9993 | 0.076 (fails; not an eligible baseline) |
| displayed masks (the top-score candidate an app shows) below IoU 0.95, of 12 | 0 | 0 | **2** (0.33, a near-tie candidate flip, and 0.79) |
| IoU scores, max abs difference | 9.6e-5 | 4.0e-5 | 0.11 |

## Reranking: AutoModelForSequenceClassification (mxbai-rerank-xsmall-v1)

Tolerance, stated before the runs: relative L2 of the logits ≤ 1e-2 and max |Δ| ≤ 0.10 against the original
(transformers.js on WebGPU, fp32); top-1 the same on ≥ 98 % of queries; MRR@10 within 0.002; and our difference from
the original no larger than the original's own difference between its WebGPU and WASM runs (Equivalence point 3,
scores within 10× that floor and every ranking unchanged). Datasets: SQuAD v2 validation (CC BY-SA 4.0) and BEIR
ArguAna (CC BY 4.0), 500 queries × 10 passages each.

| set (Apple M1, Chrome 158, default flags) | rel. L2 vs original | ranking identical | MRR@10 ours / original | vs the original's own WebGPU–WASM gap |
|---|---:|---:|---:|---:|
| SQuAD v2, through this package (floor ratio from the ArguAna session, same outputs) | 3.79e-7 | 500 / 500 | 0.9663 / 0.9663 | 0.67× |
| BEIR ArguAna | 7.80e-7 | 500 / 500 | 0.2789 / 0.2789 | 0.81× |

The same kernels met both accuracy criteria on the GTX 1080 Ti (Chrome for Testing 157, Linux, Vulkan, no `shader-f16`: u32-packed
halves; SQuAD 3.89e-7, ArguAna 7.57e-7, 500 / 500 rankings each).

## Reranking: AutoModelForSequenceClassification (cross-encoder/ms-marco-MiniLM-L6-v2)

Use the same tokenizer and model ID as your original application.
For the [paired browser timings](README.md#speed),
the input was a batch of 20 query and passage pairs.

```js
import { AutoTokenizer, AutoModelForSequenceClassification } from "@tinyfused/transformers";
const id = "cross-encoder/ms-marco-MiniLM-L6-v2";   // Xenova/ms-marco-MiniLM-L-6-v2 is accelerated too
const tokenizer = await AutoTokenizer.from_pretrained(id);
const model = await AutoModelForSequenceClassification.from_pretrained(id, { device: "webgpu", dtype: "fp32" });
const inputs = tokenizer(new Array(passages.length).fill(query), { text_pair: passages, padding: true, truncation: true });
const { logits } = await model(inputs);   // Tensor float32 [passages.length, 1]
```

## Florence-2 captions with Transformers.js 4.3.2

The WebGPU route loads the original FP32 SDK model first. Its default
configuration also requests four pinned files totaling 543.7 MB for the
custom kernels. Budget about 1.63 GB of model downloads on a cold cache.
Keep the processor, input mask and postprocessing from Transformers.js.
With explicit FP32, Chrome WASM and Node CPU can accelerate the vision
encoder while the SDK generates the caption. They are also the devices that
Transformers.js takes when `device` is left out.

```js
import { AutoProcessor, Florence2ForConditionalGeneration, RawImage } from "@tinyfused/transformers";
const id = "onnx-community/Florence-2-base-ft";
const model = await Florence2ForConditionalGeneration.from_pretrained(id, { device: "webgpu", dtype: "fp32" });
const processor = await AutoProcessor.from_pretrained(id);
const image = await RawImage.fromURL(url);
const inputs = await processor(image, processor.construct_prompts("<MORE_DETAILED_CAPTION>"));
const ids = await model.generate({ ...inputs, max_new_tokens: 256 });
const text = processor.batch_decode(ids, { skip_special_tokens: false })[0];
const result = processor.post_process_generation(text, "<MORE_DETAILED_CAPTION>", image.size);
```

What runs: our WGSL kernels for the DaViT vision encoder, the BART encoder and the decoder, whose greedy loop (argmax,
no-repeat-3-gram ban, forced BOS / EOS) stays on the GPU and reads back once per 8 tokens. transformers.js 4.3.2
implements no beam search, so its output for this model is greedy; we match that. All math is f32. The weights are
stored as f16 on the GPU because every weight matrix of this checkpoint is exactly representable in f16 (0 of 411M
values inexact), so the products are bitwise those of f32 storage. The download uses the repo's `_fp16` ONNX files
plus a 1,205-entry patch shipped in this package: the fp16 converter had changed 1,058 tiny weights (|x| < 1e-7) and 147
scalar constants, and the patch restores them, so the values our kernels read are bit-identical to the fp32 files over all
270,957,983 elements.

## Speaker embeddings with WeSpeaker

Use a single mono 16 kHz clip of up to 40 seconds. WeSpeaker ResNet34-LM
returns a 256-element speaker vector for each clip.

```js
import { AutoProcessor, AutoModel } from "@tinyfused/transformers";
const id = "onnx-community/wespeaker-voxceleb-resnet34-LM";
const processor = await AutoProcessor.from_pretrained(id);
const model = await AutoModel.from_pretrained(id, { device: "webgpu" });
const out = await model(await processor(audio16k));   // { last_hidden_state: Tensor [1, 256] float32 }
```

What runs: one GPU submission computes the fbank features (as the original processor does: rel. RMS difference ≈ 3e-6),
mean normalisation and the ResNet34 trunk (Winograd 3×3 convolutions). The processor still returns the original's
`input_features` tensor, and the model returns the embedding computed for that same tensor. Any other features tensor
goes through our trunk from the features. On adapters with `shader-f16` (Apple), weights and activations are stored as
f16 and the math is f32. Without it (Chrome on Linux / NVIDIA), everything is f32.

Speaker verification used LibriSpeech test-clean (2,620 utterances,
183,922 trials), EER of this package vs transformers.js fp32 on WASM. Bootstrap CI of ΔEER, flips at the reference
threshold, compared with the original's own WebGPU-vs-WASM difference.

| | EER | ΔEER vs transformers.js fp32 WASM [95 % CI] | decisions flipped | 1 − cos vs reference (max) |
|---|---:|---:|---:|---:|
| transformers.js fp32 WebGPU (the original's own floor), M1 | 1.1624 % | 0 | 0 | — |
| this package, Apple M1 (f16 storage) | 1.1657 % | +0.0033 pts [−0.0038, +0.0054] | 9 of 183,922 (bound 184) | 2.3e-5 |
| this package, RTX 3090 (f32 storage) | 1.1624 % | 0 [0, 0] | 0 | 2.4e-11 |
| transformers.js q8 (its WASM default, 6.7 MB) | 1.1853 % | +0.0228 pts [−0.0038, +0.0386] | 384, **fails** | 2.9e-2 |

## Vision, text v4 and background removal (parity checked, speed not measured)

Same opt-in, same fallback behavior. The graph is parsed
from the file the original would load (`onnx_graph.js`, every node the output needs checked); anything the parser does
not recognise, any shape outside the plan and any plan over the device's limits falls back with a `.tinyfused` reason.

| Interface | Accelerated ids | Per call |
| --- | --- | --- |
| `Dinov2Model`, `AutoModel`, `pipeline('image-feature-extraction')` | Xenova/dinov2-small, Xenova/dinov2-base | `pixel_values` float32 [B ≤ 8, 3, 224, 224] → `last_hidden_state` |
| `CLIPVisionModel(WithProjection)`, `SiglipVisionModel`, `pipeline('image-feature-extraction')` | Xenova/clip-vit-base-patch32, -patch16, clip-vit-large-patch14; Xenova/siglip-base-patch16-224, -384 | the vision tower's outputs (CLIP: `image_embeds`; SigLIP: `last_hidden_state`, `pooler_output`) |
| `pipeline('depth-estimation')`, `AutoModelForDepthEstimation` | onnx-community/depth-anything-v2-small, -base | `predicted_depth` |
| `pipeline('feature-extraction')`, `AutoModel` | Xenova/all-mpnet-base-v2, nomic-ai/nomic-embed-text-v1.5, Snowflake/snowflake-arctic-embed-m-v2.0, Xenova/bge-m3 (fp32 only, see below) | `input_ids` / `attention_mask` int64 [B ≤ 64, S] (within the plan budget, below) → `last_hidden_state` (or `token_embeddings`) and, where the graph has it, `sentence_embedding` |
| `AutoModelForSequenceClassification` | onnx-community/bge-reranker-v2-m3-ONNX (fp16) | `logits` [B, 1] |
| `AutoModel`, `AutoModelForImageSegmentation`, `pipeline('background-removal' \| 'image-segmentation')` | briaai/RMBG-1.4 | `input` float32 [1, 3, 1024, 1024] → `output` [1, 1, 1024, 1024] |

- **External data.** Where the original's own file list names `model.onnx_data` (of these ids only Xenova/bge-m3
  fp32, through its `use_external_data_format` config), the same file is read and the initializers resolved from it;
  a cached load fetches nothing. fp32 exports whose `model.onnx_data` transformers.js 4.3.2 does not list (the
  reranker, arctic-embed-l) are loaded by the original as `model.onnx` alone and fall back with the reader's reason.
  The 2.27 GB Xenova/bge-m3 fp32 path is covered by the Node tests on a constructed file, not on the real download.
- **Held in fp16.** Xenova/bge-m3 and Snowflake/snowflake-arctic-embed-l-v2.0 in fp16 run on the original. On
  transformers.js 4.3.2 and 4.4.0 (Apple M3 Pro, Chrome 159) the kernels' embeddings were 0.0102 and 0.0134 (relative
  L2) from the original's on WebGPU, above the limit of 0.01. Against ONNX Runtime on the CPU with the same fp16 files,
  row by row, the kernels were within 0.0014 and the original on WebGPU within 0.0104 (bge-m3) and 0.0132 (arctic-l).
- **Snowflake arctic-embed v2.0.** -l is XLM-R under the sentence-transformers prefix `/0/auto_model` with an L2
  normalised CLS `sentence_embedding`; -m is GTE (fused QKV, rotary tables baked into the graph, GEGLU FFN), which
  4.3.2's `AutoModel` loads through its base-class fallback. The real fp32 graphs of both were parsed by the reader
  (dimensions, depth, rotary rows, pooling); the fp16 exports were not, and the GPU
  kernels are checked on synthetic weights of the same structure.
- **Input contract (text).** int32 ids, mask values other than 0 / 1, an all-zero mask row and non-zero
  `token_type_ids` → the original: its session takes int64 and its additive mask treats them differently.
- **RMBG-1.4 contract.** transformers.js 4.3.2 itself loads this repo through `AutoModel` only;
  `AutoModelForImageSegmentation` and both pipelines throw "Unsupported model type" (checked against the real 4.3.2).
  Accelerated, they work. A load that falls back (declined or forced off) is the original class or pipeline, whole —
  and throws as it always did. `model.config` is the original's: with a `config` option, that object. Graphs with
  more than one output are declined.
- **Limits.** A plan is sized before any buffer is created and refused when a buffer would exceed
  `maxStorageBufferBindingSize` / `maxBufferSize` (every engine) or, for the text encoders, the plan budget
  (min(1 GiB, `maxBufferSize`), least recently used plans evicted first; batches bucketed to powers of two). One
  plan over the budget runs alone: every cached plan is evicted first, and the next plan evicts it. A plan over 4 × the
  budget is that call → the original, with the reason. Refused, from the plans themselves (1 GiB budget; B and S are
  the buckets: B rounded up to a power of two, S to a multiple of 16):

  | Model | f16 | f32 |
  | --- | --- | --- |
  | XLM-R-large (bge-m3, reranker, arctic-l) | B 16 S > 8176, B 32 S > 4080, B 64 S > 2032 | B 8 S > 8176, B 16 S > 4080, B 32 S > 2032, B 64 S > 1008 |
  | Nomic, GTE (arctic-m) | B 16 S > 7264, B 32 S > 3632, B 64 S > 1808 | B 8 S > 7264, B 16 S > 3632, B 32 S > 1808, B 64 S > 896 |
  | MPNet (S ≤ 512) | none | none |

  Nothing is refused at S ≤ 512. The plans over 1 GiB at S 512 (XLM-R-large, Nomic, GTE: B 33–64 in f16, B 17–64
  in f32; MPNet: B 33–64 in f32) also need a device whose limits admit their largest buffer (256–768 MiB); on a
  default-limits device that check refuses them.
  Buffer creation runs inside WebGPU error scopes and a failed build releases everything.
- Some GPU checks used synthetic weights. Measure latency and verify outputs with your own checkpoint.

## Limits

- Use the public methods on accelerated objects. Some wrappers, including
  SlimSAM and the rerankers, do not pass an `instanceof` check against the
  original class.
- SlimSAM accepts one image with point prompts. Florence-2 uses one image,
  greedy generation and at most 270 new tokens. It requires `shader-f16` for WebGPU.
- The WeSpeaker weight patch uses JSON import attributes. If your bundler or
  browser cannot load it, the adapter reads the FP32 files (1,085.6 MB).
  Check `model.tinyfused.weights` and `model.tinyfused.weightsNote`.

## Credits and licences

transformers.js by Hugging Face (Apache-2.0), used unchanged as a dependency. Models: sentence-transformers
all-MiniLM-L6-v2 (Apache-2.0), BAAI bge-small / bge-base-en-v1.5 (MIT), intfloat multilingual-e5-small (MIT),
paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0), thenlper gte-small (MIT; ONNX port Supabase/gte-small, MIT), OpenAI Whisper tiny / base / small (Apache-2.0), SlimSAM-77-uniform
(Apache-2.0, czg1225/SlimSAM, derived from Meta's Segment Anything ViT-B, Apache-2.0; weights from nielsr/ and
Xenova/slimsam-77-uniform), mixedbread-ai mxbai-rerank-xsmall-v1 (Apache-2.0, its own `onnx/model.onnx`), Useful Sensors Moonshine base and tiny (MIT;
ONNX exports onnx-community/moonshine-base-ONNX and onnx-community/moonshine-tiny-ONNX), Microsoft Florence-2-base-ft
(MIT; ONNX export onnx-community/Florence-2-base-ft at revision e88a44ea, MIT; `fl_f16_patch.json` holds 1,205 values
copied from that export's fp32 files), WeSpeaker ResNet34-LM trained on VoxCeleb (CC-BY-4.0; ONNX export
onnx-community/wespeaker-voxceleb-resnet34-LM at revision 6a61a183); ONNX exports by Xenova and the onnx-community. ONNX Runtime
Web (MIT) is the reranker's baseline. Evaluation data, read in the pages and not redistributed: STS-B
(sentence-transformers/stsb), LibriSpeech (CC-BY-4.0), FLEURS (CC-BY-4.0), SQuAD v2 (CC BY-SA 4.0), BEIR ArguAna
(CC BY 4.0), and images from the Xenova/transformers.js-docs dataset (the SAM and Florence pages; the dataset declares no
licence). See `ATTRIBUTION.md`. tinyfused code: MIT
(`LICENSE`).
