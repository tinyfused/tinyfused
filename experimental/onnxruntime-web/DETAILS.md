# ONNX Runtime Web model reference

[Install and use](README.md#install-and-use) · [Graph index](README.md#supported-graphs) · [Session behavior](#session-behavior)

Match your ONNX export and execution provider to the graph below. The adapter does not convert other exports or download model weights.

## Core package

ViT and FLAN-T5 need the matching `@tinyfused/webgpu-core` package.
Run `npm pack` in `packages/tinyfused-webgpu-core` at the same revision and
install its tarball alongside the adapter.

```sh
npm install /path/to/tinyfused-webgpu-core-*.tgz
```

## ViT Base

The ViT classifier accepts only the pinned FP32 `google/vit-base-patch16-224` export
(SHA-256 `5b483c9bc33ee942d1bd0c7c29ebf11f51c36f8328932298ae7bee1fe94d7199`).
Use ORT 1.31.1, one ORT thread and one provider, WASM or WebGPU.
Pass normalized float32 `pixel_values` in the range [−1, 1] with shape
`[B, 3, 224, 224]` for B from 1 to 32. The adapter recovers the weights
from the ONNX bytes. Setup also needs room for a private graph copy and
the repacked weights. The original ORT session remains available if the
core is missing or validation fails. Check `reason(session)` and
`status(session)` after a call. Set `TINYFUSED_DISABLE=vit` to opt out.
Use code splitting to defer downloading the core in a browser bundle.
Measure the classifier on your device before enabling it.

## FLAN-T5 Small

The ordinary imports support two FP32 `google/flan-t5-small` exports.
Use ORT Web 1.31.1 with one thread, the proxy disabled and a single provider.
The root import supports WASM and WebGPU. The `/webgpu` import supports WebGPU.

| Decoder length S | ONNX SHA-256 |
| --- | --- |
| 6 | `b52bce003b179585856e96735217aa09f5d31abec62b8e507f1238c20f687d20` |
| 16 | `beb03c12c14577a58177d8d3627b86da0710be89aeb5547616957b87cbf39f4c` |

Pass CPU `int32` tensors `input_ids` of shape `[B, 12]` and `decoder_input_ids`
of shape `[B, S]` with B from 1 through 32 and token IDs from 0 through 32127.
Call `session.run(feeds)` to return all `float32` logits of shape `[B, S, 32128]`.
The graph fixes S for the session. The caller manages generation.

The ordinary imports use a private ONNX snapshot and keep the ORT session.
Both exports supply the same 307,847,168 bytes of FP32 weights. For S=16
on WASM, setup writes them directly into reserved SIMD memory. The other
paths use a standalone buffer. The generated manifest and complete weight
buffer must match their expected hashes. WebGPU requires both binding and
buffer limits to accommodate the 65,798,144-byte vocabulary projection.
Unsupported graphs stay on ORT. Check `reason(session)`
and `status(session)` after each call. Set `TINYFUSED_DISABLE=t5bart` or
`TINYFUSED_DISABLE=t5` to opt out. Measure both latency and memory with your batch size.

For greedy generation with S=16, keep only the IDs you need. At B=32 one
full output uses 62.75 MiB. Keeping 15 outputs holds 941.25 MiB. Dispose of
the logits and decoder input after selecting each token. A `logits.data`
view can keep the buffer alive after `dispose()`.

## Session behavior

The adapter decides twice. If a condition does not hold, ORT does the work
and nothing is reported as an error.

**When you create the session**, all of these must hold:

* The model is a `Uint8Array`, a whole `ArrayBuffer`, a URL, or a path in Node.
  The adapter reads a URL or path once and gives ORT the bytes. A byte offset or
  a bare `SharedArrayBuffer` uses ORT.
* For fixed exports, the size and SHA-256 of the complete file match a supported graph. A new
  export of the same model usually has another digest and then stays with ORT.
  The digest needs `crypto.subtle`, which browsers offer only on HTTPS and
  localhost.
* The ORT version matches the graph.
* The options contain exactly one execution provider, `'wasm'` or
  `'webgpu'`, and nothing else. Some graphs also accept
  `extra: { session: { disable_cpu_ep_fallback: '1' } }` on WebGPU, and the
  Phonon generator and the Nemotron Parse decoder require
  `preferredOutputLocation` there.
  Their sections say so. You can reuse one options object for several
  sessions.
* `env.wasm.proxy` is off, because the WASM kernels run in the caller's
  thread. Graphs marked "1 thread" in the [index](README.md#supported-graphs) also need ORT to use one WASM
  thread, see the next section.

If a kernel cannot be compiled, for example without the needed SIMD
support, you get the original session. `status(session)` returns `undefined`
for every session without a TinyFused plan. Use `reason(session)` to check why
ORT handled the session or the last call. The adapter checks the ORT version,
session options, [thread count](#wasm-threads), graph and backend setup.
It checks the thread count before the digest. A different graph of the same
size may therefore report a thread mismatch. Keep the thread setting fixed
after opening the first session.

To turn off acceleration, set `globalThis.TINYFUSED_DISABLE = '1'` or set
`TINYFUSED_DISABLE=1` in the process environment. A session created while
disabled stays on ORT. An attached session checks the switch on each new
call. Queued speech calls also check the switch and ORT version just before
their first stage. If either check fails, ORT runs the saved inputs once.
Clear the setting to resume acceleration on eligible sessions.
The ordinary imports check permanent refusals first, then current eligibility
and finally the reason recorded for the latest admitted call. The separate
`/plan90` entry checks the live switch before stored reasons.

**When you call `run`**, all of these must hold:

* You pass only the feeds: `session.run(feeds)`. Explicit fetches or run
  options use ORT.
* Every feed is a CPU tensor with the type, shape and value range given in
  the section of that graph. Only the caches of the Phonon generator and of
  the Nemotron Parse decoder stay on the device with WebGPU.

Otherwise ORT handles this call and `status(session).original` goes up by one.
After a successful TinyFused call `wasm` or `webgpu` goes up by one.
No global method is patched.

**If execution fails**, the ordinary adapter rejects the promise and does not
repeat the call on ORT. This includes a trap in WASM, a missing result and
an error after part of the graph has run. The adapter can delegate an
unsupported request before the kernel starts. A GPU refusal during execution
also retires that kernel. Later calls use the original session. Check
`reason(session)` for the cause and compare counters before and after each
call. Keep device tensors valid until the call settles. If the device is
lost, release the session and recreate it on a working device.

ORT handles loading, errors, metadata and the parts of the graph without a
TinyFused kernel. Its session stays loaded for the fallback, so expect a longer
setup and more memory than with ORT alone. On WebGPU both share the ORT device.

For a session with a plan, call `release()` once. It stops accepting work,
waits for pending calls on both paths and tries both cleanup steps even
if the first fails. A single failure propagates unchanged. Two failures
produce an AggregateError in disposal order. Once closing starts, another
`release()` or `run()` rejects with an invalid-session Error. This check
precedes argument validation, and the message omits ORT's internal numeric
session ID. Sessions without a TinyFused plan retain the SDK behavior.

### WASM threads

TinyFused kernels use one thread. In Node and on a
[cross-origin isolated](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated)
page, ORT uses half the available cores, up to four. With several threads,
ORT handles the graphs marked “1 thread” in the [index](README.md#supported-graphs).
Other pages default to one WASM thread.

To select a single WASM thread, set the count before creating a session.

```js
import { env, InferenceSession, reason, status } from '@tinyfused/onnxruntime-web';

env.wasm.numThreads = 1;
const session = await InferenceSession.create(bytes, { executionProviders: ['wasm'] });
try {
  if (!status(session)) console.log(reason(session) ?? 'ORT runs this session');
  // Run your model here.
} finally {
  await session.release();
}
```

This also gives one thread to every model that ORT runs, and some kernels are
slower than ORT even then, for example those of YOLO11n and Smart Turn. So
measure your application both ways. ORT reads the setting once. Do not change
it later, because the adapter would then see a count that ORT does not use.

## Regression forests

With ORT 1.22.0, the forest adapter supports a single `ai.onnx.ml` opset 3
`TreeEnsembleRegressor` with 128 numeric trees in preorder, at most six
splits per path, explicit missing directions, one base value and one score
per leaf. It requires the default sum and identity transform, only LEQ
splits and a fixed float32 shape of 1–4096 rows and 32 columns. It accepts
up to 4 MiB of ONNX bytes. Results use float32 accumulation. The
tensor-operator export of a forest remains with ORT. The adapter recognizes trees
by graph structure. ORT's reduction order varies with thread count. GPU
compilers can also change rounding. Check your graph and device against the
original before relying on a tolerance or exact equality.

On WASM the adapter chooses one of three kernels when you create the session.
All three give the same bits.

| Forest | Kernel |
| --- | --- |
| At least 32 rows, one split per tree level, missing values go left, as in CatBoost | Compares whole columns |
| At least 32 rows, at most 255 different cuts per column | Compares byte ranks |
| Any other accepted forest | Follows eight paths at a time |

A tree with fewer than six levels is padded with a cut at 0 in column 0. In
a forest with such a tree, that cut counts towards the 255 of column 0.

The first two kernels build tables once per session. Reuse sessions to amortize setup.

## DeepFilterNet3

Use the three published ONNX files from
[DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet/blob/main/models/DeepFilterNet3_onnx.tar.gz).
For ORT Web 1.31.1 the adapter recognizes the original `enc.onnx`
(SHA-256 `7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916`).
It composes the spectral 3×3 and 1×1 projections. The encoder takes
CPU float32 `feat_erb` of shape [1,1,64,32] and `feat_spec` of shape
[1,2,64,96], both in [−32,32]. It returns the original seven tensors.
Use a single provider, `wasm` or `webgpu`. Other frame counts, extra
run arguments and both decoders stay on the original SDK.

For WebGPU the tested application sets the following option on
`df_dec.onnx` with either import. The default WebGPU layout produced
incorrect filter coefficients on the tested M3 Pro. This package never
changes the decoder layout.

```js
const options = { executionProviders: [{ name: 'webgpu', preferredLayout: 'NCHW' }] };
const filter = await InferenceSession.create(decoderBytes, options);
```

## BiRefNet General

Use WebGPU or WASM with ORT Web 1.31.1 and the FP32 `grid.onnx` export
(SHA-256 `b0e6e65947e6d6468cfa0a70172c5349ad591b60d209c8c238846d4d40ef2817`).

The unconverted rembg file stays on the original session.

For WASM, the tested browser configuration uses a cross-origin isolated
page, eight threads, and an absolute same-origin directory URL for
`env.wasm.wasmPaths`. Inference failed with `std::bad_alloc` when both
graphs shared a WASM32 heap. The adapter loads `onnxruntime-web/wasm` for the transformed graph. It
initializes that entry point with the same thread count and directory
only if the entry point has separate, unused settings. The public ORT
instance handles explicit fetches. Other configurations and a second
concurrent mask session keep the public instance alone.

Allow memory for two runtimes, their workers, both copies of the
roughly 1 GB graph and intermediate activations. Release the session
after use. ORT can retain the underlying heaps after release. These
checks establish numerical agreement for a limited set of images.
They provide no guarantee of lower latency.

Call `session.run({ input_image })` with a CPU float32 ImageNet-normalized
RGB tensor [1,3,1024,1024] in [−2.65,2.65]. The result has one
`output_image` tensor of shape [1,1,1024,1024] containing logits.

## RF-DETR Nano

For ORT Web 1.31.1 applications using the fixed default SDPA export
of [Roboflow/rf-detr-nano](https://huggingface.co/Roboflow/rf-detr-nano/tree/9f201577d9415f0378084748d27e68586e6b3600),
replace the package name in the import. Keep the original byte array
(`sdpa/flat.onnx`, SHA256 `751a213ab9822d6ee33cc12a451c6809fa4112436de0dbab0e1abc85e209943a`).
Select `executionProviders: ['webgpu']` and call `session.run({ x })`.
This export stays on stock ORT under WASM. Explicit fetches and proxy
mode also keep the original session.

For **one-thread WASM**, use the separate SDK-reference export
(`sdpa/sdk.onnx`, SHA256 `5d3a4f777bf538d32b33e0acd8c9e99b104c80042ea64c715643c5ed272f2301`).
The tagged export uses Transformers 5.24.1 CPU SDPA as the numerical reference.
Stock ORT can swap proposal rows on close scores. Use the untagged
export if your application depends on ORT's row order. Given the SDK
export, change only the import to `@tinyfused/onnxruntime-web` and keep
`executionProviders: ['wasm']`. The encoder requires fused relaxed SIMD.
With unsupported arithmetic or several ORT threads the original session
handles the call. Check `status(session)?.wasm` after prediction.

The WASM path reserves a 104 MiB workspace per active encoder. It computes
four window batches from pixels and passes the four intermediate feature
tensors to an ORT decoder. The softmax polynomial uses constants from
SLEEF under the [Boost Software License](SLEEF-LICENSE.txt).

The input is one normalized CPU RGB float32 tensor in NCHW order,
[1, 3, 384, 384], in [-2.65, 2.65]. Output `y` is [1, 300, 95] with
91 raw class logits followed by normalized center x, center y, width
and height for every query. The export uses non-overlapping patch rows
and a direct gather of the 300 proposals for the single image.
The adapter moves selection ahead of proposal box regression while
retaining all 576 rows for class ranking and decoder cross-attention.
Both ORT sessions remain allocated until release. ORT controls individual
operator placement. No latency guarantee is implied.

## SAM 2.1 Hiera Tiny

For an ORT Web 1.31.1 application using this fixed image export,
replace the package name in the import. Keep the original ONNX Uint8Array
and select one execution provider, `wasm` or `webgpu`.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', normalizedImage, [1, 3, 1024, 1024]);
  const { y } = await session.run({ x });
  const scores = y.data.slice(0, 3);
  const best = scores.indexOf(Math.max(...scores));
  const mask = y.data.slice(3 + best * 65536, 3 + (best + 1) * 65536);
  console.log(best, mask.length);
  y.dispose();
} finally {
  await session.release();
}
```

This export fixes one positive point at (480, 270) in the resized image.
Pass one CPU float32 image in RGB channel order with the checkpoint's
normalization. Inputs must be finite and in [-2.65, 2.65]. The full graph
recomputes image features and segments the image on each call. The output
contains three predicted IoU scores and all three 256 × 256 masks as logits.
Apply a threshold of zero to select foreground. Video and prompt inputs
are outside this fixed profile.

The adapter verifies the export digest and composes two pairs of adjacent
1×1 projections in the high-resolution skip connections. It creates a
second ORT session with the same provider. ORT controls operator placement.
Both sessions use memory until release. Other exports and unsupported
calls, including explicit fetches, stay on the original SDK path.

## SDXL AutoencoderKL

For an ORT Web 1.31.1 app using the fixed decoder export,
replace the package name in the import. Keep the original ONNX Uint8Array
and choose one execution provider, `wasm` or `webgpu`.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', unscaledLatent, [1, 4, 16, 16]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 3, 128, 128] unclipped RGB
  y.dispose();
} finally {
  await session.release();
}
```

The input is one dense, finite CPU float32 latent in [-32, 32] at the
Diffusers `AutoencoderKL.decode` boundary. Apply any pipeline-specific
unscaling before calling the decoder. The plan includes the post-quantization
convolution, mid-block attention and all three upsampling stages. It returns
the full tensor before conversion to display bytes. The SDK handles explicit
fetches, run options, unsupported latents and other exports. Both the SDK
session and custom buffers require memory until release.

Use the [stabilityai/sdxl-vae](https://huggingface.co/stabilityai/sdxl-vae/tree/6f5909a7e596173e25d4e97b07fd19cdf9611c76) checkpoint.

## Chronos-2

For an ORT Web 1.31.1 application using the fixed export
of [amazon/chronos-2](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c),
change the import and keep the original ONNX bytes and ORT API.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', historyValues, [1, 1968]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 21, 64] for all quantiles and forecast steps
  y.dispose();
} finally {
  await session.release();
}
```

Choose one provider, `wasm` or `webgpu`. Pass a Uint8Array and one dense
CPU float32 series with finite values in [-64, 64] and population variance
at least 0.01. The export includes scaling and inverse scaling. The adapter
verifies the file digest and graph layout. In each of 12 cross-series
attention blocks there is only one possible source, so the optimized graph
keeps the value and output projections and removes query, key and scoring
operations. It processes only the four forecast patches after the last
temporal attention. All temporal attention remains intact.

The original ORT session handles other exports, unsupported histories,
explicit fetches and run options. Both graphs occupy memory until release.
ORT chooses placement for each operator.

## GLiNER small v2.1

For the fixed GLiNER export, replace the `onnxruntime-web` import with
`@tinyfused/onnxruntime-web` in an ORT Web 1.31.1 application.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', embeddings, [1, 23, 768]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 14, 12, 3]
  y.dispose();
} finally {
  await session.release();
}
```

Choose one provider, `webgpu` or `wasm`. Pass the original ONNX bytes as
a Uint8Array. The exporter fixes the three
labels to person, place and organization and uses fourteen single-token
words including punctuation. The application still handles tokenization,
embedding lookup and entity selection. The supported input is a CPU
float32 tensor in [-2, 2]. The graph returns all 504 logits including
invalid spans. Discard spans extending beyond the last word.

The adapter verifies the export digest, then creates a second ORT session.
It projects each word once per endpoint and applies the last span projection
to the three prompt vectors before scoring spans. The original ORT session
handles unsupported inputs, explicit fetches and run options. Other exports
stay on the SDK path. Both sessions use memory until release. This is an
ONNX graph optimization. Individual operator placement remains up to ORT.

## HTDemucs stereo separation

For an ORT Web 1.31.1 application using one of these fixed FP32 exports,
change the import to `@tinyfused/onnxruntime-web`. The time decoder
projects neighboring frames in four layers. The frequency branch and the
application's forward and inverse STFT stay in place.

| Provider | Required graph | SHA-256 |
| --- | --- | --- |
| WebGPU | stock.onnx | `18cf536028938ee9b4a65a84703ab2144eab836c32ea50de3d1dc99876292b58` |
| WASM | stable.onnx | `819d81f2aed4a93fb94d679c349fe91bd08ed0c8eec3ca4dd00d86d6dc8b73b7` |

For WASM use the export with blocked FP32 normalization. An application using `stock.onnx` needs a new
export to use this route. The import alone leaves that graph with ORT.
The input contains 343,980 samples per stereo channel at 44.1 kHz
followed by the complex spectrum. PCM must lie in [-1, 1] and both
components of each spectral bin in [-32, 32]. Use the application's
existing `io.prepare` and `io.finish` for the DSP around the neural graph.

```js
import { InferenceSession, Tensor, status } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: [provider] });
try {
  const x = new Tensor('float32', io.prepare(stereo), [1, 3440472]);
  try {
    const { y } = await session.run({ x });
    try {
      const stems = io.finish(y.data).vector;
      console.log(stems.length, status(session));
    } finally { y.dispose(); }
  } finally { x.dispose(); }
} finally { await session.release(); }
```

The stereo outputs are drums, bass, other and vocals, in that order.

## Community-1 segmentation and speaker embeddings

Use the same ORT import replacement above for each of the two FP32
exports from `pyannote/speaker-diarization-community-1` at
`3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`. Keep both existing calls
to `InferenceSession.create` with the same provider and ONNX bytes.
The graph digest selects the plan.

| File | FP32 input | FP32 output | Plan |
| --- | --- | --- | --- |
| `seg.onnx` | `wav` [1, 1, 160000] | `logprobs` [1, 589, 7] | SincNet filters over rows of ten samples |
| `wes.onnx` | `fbank` [3, 1, 80, 320] | `emb` [3, 256] | Three downsampling shortcuts as channel projections |

PyanNet takes ten seconds of mono 16 kHz PCM in [−1, 1]. WeSpeaker takes
mean-centered Kaldi features in [−64, 64]. For example, compute
these from three windows of 51,440 samples starting at 0, 54,280 and
108,560. The application still owns feature extraction, speaker masks,
clustering and timestamps.

## VieNeu 3.8.7 and MOSS Nano

For an application already using the fixed MOSS Nano export,
change the ORT import to `@tinyfused/onnxruntime-web`. The decoder
accepts one CPU `int64` tensor called `codes` with shape `[16, T]`.
Transpose the SDK's `[T, 16]` codes once if your application still
uses SDK order. The result is a CPU `float32` tensor called `pcm`
with `3840 * T` mono samples at 48 kHz. The adapter handles 1–32
frames and codes from 0 to 1023. Other call shapes retain ORT behavior.

The three intermediate projections emit time-major columns directly.
The graph keeps FP32 weights and converts code indices to int32
before lookup. The accepted graph has 44,683,708 bytes and SHA-256
`c3157fb9b54a8914c6b5e4f25c76b2c0deb22207704f484b123b70ecc8b46330`.
VieNeu still owns text processing, speaker selection and generation.
This graph covers only the codec.

## Phonon 31M English

For an ORT Web 1.31.1 application using the pinned FP32 opset 18 files,
change the import from `onnxruntime-web` to `@tinyfused/onnxruntime-web`.
The two supported Mimi files are `mimi19.onnx` and `mimi20.onnx`. Each takes one sequence
of 19 or 20 frames and returns mono PCM at 24 kHz. The adapter checks both
the byte length and SHA-256 of the entire ONNX file. The exports combine
[Phonon](https://huggingface.co/gradium/phonon-31m-en/tree/0a1604157a6c659480e779361a61f809451d0d49)
and [Mimi](https://huggingface.co/gradium/phonon-mimi/tree/33519be1a8e61c6fa00c6e154e2d38e76a367919).

```js
import { InferenceSession, Tensor, status } from '@tinyfused/onnxruntime-web';

const decoder = await InferenceSession.create(bytes, { executionProviders: ['wasm'] });
const latents = new Tensor('float32', values, [1, frames, 32]);
try {
  const { pcm } = await decoder.run({ latents });
  try {
    console.log(pcm.dims, status(decoder)); // [1, 1, frames * 1920]
  } finally { pcm.dispose(); }
} finally {
  latents.dispose();
  await decoder.release();
}
```

Use `['webgpu']` in a browser with WebGPU. The optimized call accepts a CPU
tensor with finite values in [-32, 32]. Other shapes, explicit fetches
and extra run options use the original session. TinyFused rewrites three
SeaNet transposed convolutions as matrix products over adjacent frames.
ORT runs the resulting graph on the selected provider. The application owns the tokenizer,
generation loop and stopping rule. If the rewritten graph fails, the call
rejects. The original graph does not repeat it.

For generation, the split SDK export folds the two fixed one-step sampling
constants into `prompt.onnx` and `step.onnx`. Set `env.wasm.numThreads = 1`
before creating sessions with `executionProviders: ['wasm']`. The two
sessions use a fused relaxed SIMD kernel when the runtime passes its
rounding check. The original, unfolded exports continue to use ORT.
Check `status(session)?.wasm` on both sessions and on the decoder.

Pass a float32 voice of shape `[1,125,512]` and three int32 text tokens
in `[1,3]` to the prompt. Each step consumes the previous `z`, a rotation
of shape `[2,1,64]` and twelve CPU cache tensors of shape `[1,8,N,64]`
with the same N from 129 to 147. Other cache lengths use ORT. The prompt
and each step produce a new cache, a latent and an EOS score.

On WebGPU the generator keeps its attention cache on the device. Request
that placement when creating both sessions, as an ORT application would
do to avoid copying the cache.

```js
const preferredOutputLocation = { z: 'cpu', eos: 'cpu' };
for (let i = 0; i < 12; i++) preferredOutputLocation['out' + i] = 'gpu-buffer';
const step = await InferenceSession.create(bytes, {
  executionProviders: ['webgpu'], preferredOutputLocation,
});
```

Any other option or placement uses ORT. So does a step whose cache came
from the CPU, another device or an ORT prompt, or was wrapped again with
other dimensions. Voice, latent or rotation values beyond 1e6 in magnitude
also use ORT, because they could overflow FP32. Pass the twelve outputs of
one call to the next and dispose the previous tensors when that call
returns. All matrix products, attention, normalization and activations run
in WGSL. The application still reads the EOS score to stop.

While both generator sessions are open on WebGPU, the kernels hold 234 MB
of GPU memory in addition to ORT's own copy of the weights. Releasing the
sessions destroys every buffer of the kernels. ORT can reuse the weights of
its own released sessions only after its next WebGPU run, and the generator
sessions normally never run in ORT. Each cycle of opening, generating and
releasing both sessions therefore leaves about 153 buffers or 128 MB
allocated. Stock sessions that are released without a run do the same.
WebGPU runs of another ORT session, such as the Mimi decoder, stop this
growth. ORT then reuses most of the memory but keeps it allocated. Keep the two
sessions open for several texts instead of opening them for each one.

The sampler follows PyTorch FP32 rounding with CPU SDPA on Apple silicon.
When the device rounds differently, the adapter uses ORT. Check
`status(session)?.webgpu`. Audio may differ from ORT Web by more than
0.0003 relative L2. Use the original import if exact ORT behavior matters.

### Phonon graphs

Use the FP32 opset 18 files with these hashes.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `prompt.onnx` | 120530688 | `636fa83c6805970d49730c44f346a71bf0215ba9b3f08cc183c276b745435085` |
| `step.onnx` | 110494136 | `b7ae25126d11d9ffac25ae167299de5bb9421d061a6ea7e6bcb20dbb2da7bea2` |
| `mimi19.onnx` | 42603561 | `4981c72b6f47455e4f4e4be62886114fa70e9551be1024f6d0f5c0be837b280e` |
| `mimi20.onnx` | 42737449 | `877b6060454dac2f9c3f67e5714eab7fa264a95ef7b795fd00e32165c3ac3c71` |

Read the matching file as a `Uint8Array` for `InferenceSession.create`.

## Piper Lessac medium

Use [en_US-lessac-medium.onnx](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium)
with SHA-256 `5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f`.
For an existing ORT Web 1.31.1 application using one WASM thread and
relaxed SIMD, change only the import.

```js
import { InferenceSession } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['wasm'] });
try {
  const { output } = await session.run({ input, input_lengths, scales });
  // Read output.data here. The original waveform shape is preserved.
  output.dispose();
} finally {
  await session.release();
}
```

The accelerated call takes three CPU tensors. Supply int64 `input` of
shape [1, N] with at least 3 IDs in [0, 255], int64 `input_lengths` containing
N and float32 `scales` of shape [3]. The noise scales are the voice's defaults, 0.667
and 0.8, or both 0. The length scale between them may be 0.5 to 2. Explicit
fetches, run options and unsupported calls use the original session. Inspect
`status(session)` to check dispatch.

**One call can speak for up to 95 seconds.** ORT computes the durations first, and
the decoder then allocates exactly the arrays for them: 11 MB for each second of speech,
at most 1 GiB, freed after the call. When the IDs and length scale predict
a duration clearly over the limit, the original session handles the call
immediately. If the actual duration first becomes known after the ORT prefix
and the decoder cannot reserve its workspace, the call rejects with a
`RangeError`. The adapter never runs that prefix twice. Split long texts
into sentences to reduce the required workspace.
If ORT itself runs out of memory, the call fails with ORT's error.

ORT runs the encoder, duration predictor, noise generation, upsampling
and final waveform projection. The adapter runs 18 residual convolutions
using four-output SIMD tiles. Four ORT subgraphs and the original session
increase setup time and memory use. Inputs are copied on admission.
Accelerated calls share a workspace in submission order. A failure during
synthesis propagates to the caller. The application still handles phonemes
and playback.

## Kitten TTS 2 Pico English

For an application using the pinned split export, change the ORT import
as above. Use ORT Web 1.31.1 with the same provider for both sessions
(either `wasm` or `webgpu`). Set
`ort.env.wasm.numThreads = 1` before the first session. The tagged prefix
selects ARM64-compatible quantization for the ALBERT encoder. Pass one
CPU int64 row of 5–64 IDs in [0, 177], one float32 style row of 256
values in [-2, 2] and float32 speed [1]. The tested voice is Eleanor at speed 1.
The remainder of the prefix and the decoder still run in ORT. A call with more
IDs or another speed goes to the original session. 64 IDs are a short sentence.
The WebGPU route submits all twelve ALBERT layers together, with the
token embedding and final block-quantized projection on the CPU.
The encoder targets native ARM64 quantization. Audio can differ substantially
from ORT Web. Keep the untagged prefix if you need stock web output.
ORT Web cannot run the original double-precision cumulative sum directly.
Split the graph and accumulate phase in double precision between sessions.

## Kokoro 82M

With ORT Web 1.31.1 and a single WASM thread, the adapter recognizes the
[FP32 model](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/1939ad2a8e416c0acfeecc08a694d14ef25f2231)
by its complete digest. Keep the original three input tensors and call
`session.run(feeds)` as usual. Replace only the package import.

```js
import { InferenceSession } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['wasm'] });
try {
  const { waveform } = await session.run({ input_ids, style, speed });
  // Consume waveform.data before disposal.
  waveform.dispose();
} finally {
  await session.release();
}
```

The decoder accepts CPU tensors with one row of 3–512 int64 IDs in [0, 177],
which is every length that the model has positions for, a float32 style
[1, 256] in [−2, 2] and a float32 speed [1] from 0.5 to 2. Explicit fetches,
run options, other values and other providers stay with ORT. The decoder uses
relaxed SIMD. If the plan cannot compile, `status(session)` returns `undefined`.

**Memory grows with the length of the speech, not of the text.** ORT computes
the durations first. The decoder then reserves room for exactly that many
frames: about 225 MB for ten seconds of speech, plus 100 MB for its
weights. It keeps the largest workspace until the session is released. The
decoder takes at most 1.5 GiB, which is enough for 68 seconds. ORT's own
memory comes on top, and three extra ORT sessions make it larger too. A sentence
of 12 seconds took 1,386 MB in all, against 794 MB with ORT Web alone.

If the decoder cannot reserve its workspace after the ORT prefix computes
the durations, the call rejects with a `RangeError`. The adapter does not
rerun the prefix or increment `status(session).original` for that failure.
Split long texts into sentences to reduce the required workspace.

Accelerated calls on one session run one after the other.

## YOLO11n

Use the exact ORT Web 1.31.1 export identified below. Choose `['wasm']` or `['webgpu']`
as the sole execution provider. Feed `x` as a CPU float32 tensor with
shape `[1, 3, 640, 640]` containing RGB components between zero and one.
The adapter returns the full `y` tensor of shape `[1, 84, 8400]`. The
first four channels hold center coordinates and dimensions in pixels.
The other 80 contain per-class probabilities. Keep preprocessing,
confidence filtering and non-maximum suppression in the caller.

The adapter checks the entire graph against SHA-256
`62d6b32fe2dfdb23c7fbe946a0366663c2ec8cc280873b02ba2583939a99b277`.
Other exports, including YOLO26n with an integrated top-300 selection,
remain with ORT.

## TabICL v1

Use ORT Web 1.31.1 with the fixed FP32 classifier below. Applications that
already run this graph can change just the import.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', table, [1, 2048]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 32, 3]
} finally {
  await session.release();
}
```

Pack 160 normalized rows with 12 features each in row-major order, then
append 128 labels for the first 128 rows. The last 32 rows are queries.
All features must be finite in [-8, 8]. Labels must include all three
classes 0, 1 and 2, encoded as integers. Other data stays with ORT.
The graph contains one ensemble member at temperature 0.9. The caller
handles preprocessing. Close class ties can change under FP32 rounding.

Select `['wasm']` for WASM SIMD with JavaScript reductions and activations.
WebGPU uses FP32 WGSL. Both paths keep the stock session for unsupported
calls and load weights directly from the 106,307,872-byte ONNX graph.
Allow memory for both sessions and call `release()` after use.

## Wav2Vec2 Base 960h

Use ORT Web 1.31.1 and the static FP32 export below. Replace the ORT import
with the package import. Keep your existing audio preparation and CTC decoder.
The input is one normalized mono waveform at 16 kHz, exactly 52,800 samples.
The output contains all 32 logits at each of 164 frames.

Set `TINYFUSED_DISABLE=wav2vec2` to keep this export on ORT for WASM
and WebGPU. A session created with this setting stays on ORT. For an
already accelerated session, clear the setting to resume acceleration
on the next eligible call. Use `reason(session)` and `status(session)`
to check the route.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', waveform, [1, 52800]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 164, 32]
} finally {
  await session.release();
}
```

Select `['wasm']` for standard WASM SIMD with JavaScript reductions and
activations. WebGPU uses FP32 WGSL. The browser needs room for both ORT
and the compiled plan. The ONNX export alone is 377,741,643 bytes.
Other exports, nonfinite input, values outside [-16, 16], explicit fetches
and proxy mode stay with ORT. The shape and range checks do not verify
that the signal contains speech. Small numerical changes can flip close
frame decisions. Check your recordings before deployment.

### Wav2Vec2 with packed weights

The separate `/plan90` entry point accepts stock ORT Web 1.31.1 and the
matching `@tinyfused/webgpu-core/plan90` with dispatch counters.
Use the pinned `wav.onnx` and an additional packed 189,054,976-byte FP16 checkpoint.
Supply the trusted `.tfw` as a Uint8Array and its parsed `.tfw.json` in
original key order. The adapter verifies all three hashes, excluding
the local `model_id` path and cache signature `sig` from the engine
input and the metadata check.

```js
import * as ort from 'onnxruntime-web';
import * as core from '@tinyfused/webgpu-core/plan90';
import { wav2vec2Candidate, status } from '@tinyfused/onnxruntime-web/plan90';

ort.env.wasm.numThreads = 1;
const Session = wav2vec2Candidate(ort, core, { weights, manifest });
const session = await Session.create(onnxBytes, { executionProviders: ['wasm'] });
try {
  const { y } = await session.run({ x });
  console.log(y.dims, status(session));
} finally {
  await session.release();
}
```

Use the `onnxruntime-web/webgpu` entry with `webgpu` for GPU inference. Both require one ORT thread. A declined session stays
with ORT. Check `status(session)` for actual accelerated calls. Errors
after dispatch reject the call. Measure latency on your device.

### FLAN-T5 Small prefix logits

The [standard imports](#flan-t5-small) need only the graph and the matching core package.
For the separate `/plan90` factory, use `flanT5Candidate(ort, core, { weights, manifest })` with
the six-position graph (SHA-256
`b52bce003b179585856e96735217aa09f5d31abec62b8e507f1238c20f687d20`).
Pass CPU `int32` tensors `input_ids` of shape `[B, 12]` and `decoder_input_ids`
of shape `[B, 6]` for B from 1 to 32. WASM and WebGPU return `float32` logits
of shape `[B, 6, 32128]`.

The adapter verifies the original mixed pack and its manifest, then recovers
the FP32 parameters from the verified graph into a private 307,847,168-byte
buffer during setup. It checks the resulting manifest and weights by SHA-256
before execution. A caller with the matching `plan90_flan_fp32` pair can pass
it directly. Within `/plan90`, graph-only setup is specific to the greedy factory below.

### FLAN-T5 Small from one ONNX file

The `/plan90` entry can prepare FP32 weights directly in WASM SIMD memory.
This option accepts only the 308,292,091-byte export with SHA-256
`beb03c12c14577a58177d8d3627b86da0710be89aeb5547616957b87cbf39f4c`.
Use ORT Web 1.31.1 with one thread and the proxy disabled.

```js
import * as ort from 'onnxruntime-web';
import * as core from '@tinyfused/webgpu-core/plan90';
import { flanT5GreedyCandidate, reason, status } from '@tinyfused/onnxruntime-web/plan90';

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const Session = flanT5GreedyCandidate(ort, core, 'onnx');
const session = await Session.create(modelPath, { executionProviders: ['wasm'] });
try {
  const { logits } = await session.run({ input_ids, decoder_input_ids });
  try {
    console.log(logits.dims, status(session), reason(session));
  } finally {
    logits.dispose();
  }
} finally {
  await session.release();
}
```

Provide CPU `int32` tensors shaped `[B, 12]` and `[B, 16]` with the same
batch size from 1 to 32 and token IDs from 0 to 32127. One call returns
all `[B, 16, 32128]` logits. The caller still manages generation. The original
ORT session remains available for unsupported calls. Preparation validates
the graph, generated manifest and packed weights before the first dispatch.
With `'onnx'` the caller can omit the separate weight file. Alternatively,
supply `{ weights, manifest }` explicitly.

## ViTPose Plus Small

Use ORT Web 1.31.1 with the static FP32 ONNX export for dataset expert 2.
Change just the import. The caller supplies one cropped, normalized RGB
image as a CPU tensor in NHWC order. The result contains 17 heatmaps.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', pixels, [1, 256, 192, 3]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 64, 48, 17]
} finally {
  await session.release();
}
```

Select `['wasm']` in Node or Chrome without WebGPU. The WASM path runs SIMD
matrix products alongside JavaScript reductions and image operations.
WebGPU uses FP32 WGSL. The original ORT session and the adapter each hold
weights and workspaces. Release the session after use.

The adapter verifies the entire ONNX digest before loading kernels.
Other exports, explicit fetches, nonfinite values and pixels outside
[-2.65, 2.65] go through ORT. The application still owns detection,
image preparation and conversion from heatmaps to keypoints.

## Granite PatchTST

Use ORT Web 1.31.1 with the static FP32 export below. Supply the last 512
observations for seven channels in time-major order. The forecast contains
96 steps per channel in the original units.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', historyValues, [1, 512, 7]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 96, 7]
} finally {
  await session.release();
}
```

Select `['wasm']` in Node or Chrome without WebGPU. The adapter verifies the
entire ONNX digest and keeps the original session for unsupported calls,
including explicit fetches, nonfinite observations and values outside
[-64, 64]. This range does
not certify every possible time series. Normalization uses all 512 steps.
Patch extraction starts at step 8. Both paths fold evaluation BatchNorm
into the projections. WASM uses SIMD matrix products with JavaScript
reductions and nonlinearities. WebGPU uses one compute pass.

## Real-ESRGAN x4plus anime 6B

Use the root import with ORT Web 1.31.1 and the static Spandrel 0.4.1
RRDBNet export. Keep the original application input and output names.
The session takes one 64 × 64 RGB tile in channel-first order. The
256 × 256 output contains raw FP32 values, including values outside [0, 1].

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', rgb, [1, 3, 64, 64]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 3, 256, 256]
} finally {
  await session.release();
}
```

Use `['wasm']` in Node or Chrome without WebGPU. The accelerator accepts
finite CPU inputs in [0, 1] and the 17,961,277-byte ONNX model with SHA-256
`f373dd9034fde1822f31f4182c5a824310ca036a3424a4a64ee7a1c0412b7aae`.
Other exports and explicit output selections stay with ORT.
The caller handles decoding, tiling and any final clipping.
Both sessions retain weights. The accelerator reuses intermediate buffers
after the last operation reading them.

Use the [Real-ESRGAN anime checkpoint](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth).

## timm ResNet-50 A1

Use ORT Web 1.31.1 and change the import in an existing ONNX application.
The preview supports the static FP32 opset 18 export described below. Keep
the original bytes, ImageNet RGB normalization and input and output names.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const x = new Tensor('float32', crop, [1, 3, 224, 224]);
  const { y } = await session.run({ x });
  console.log(y.dims); // [1, 1000] raw logits
} finally {
  await session.release();
}
```

Select `['wasm']` in Node or Chrome without WebGPU. The input must be
a CPU tensor with finite FP32 values in [-2.65, 2.65]. Explicit fetches,
unsupported inputs and other exports stay with ORT. The adapter checks
the SHA-256 of the 102,146,221-byte file,
`c99f65e488fa4709623196bbd876f85bf016aaf2c97d873501131ce7d436aa92`.
Even changing an exporter version or a tensor name can change this digest.
The accelerator stores its own weights and working memory alongside ORT.

## Smart Turn v3.2

For existing ORT Web 1.31.1 applications, change the import and keep the
original Pipecat `smart-turn-v3.2-gpu.onnx` bytes. The session accepts
Whisper features. The graph already applies a sigmoid.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
try {
  const input_features = new Tensor('float32', features, [1, 80, 800]);
  const { logits } = await session.run({ input_features });
  console.log(logits.data[0]);
} finally {
  await session.release();
}
```

Select `['wasm']` for Node or a browser without GPU access. Both paths
require a CPU FP32 input with finite values in [-2, 2]. The original
ORT session handles other batches, ranges and explicit fetches. The
adapter checks the SHA-256 of the 32,411,198-byte
[original model](https://huggingface.co/pipecat-ai/smart-turn-v3/blob/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-gpu.onnx),
`ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be`.
The accelerator keeps its own weights and working memory alongside ORT.
The WASM path uses SIMD for matrix products and JavaScript for reductions,
nonlinearities and the classification head. WebGPU runs one compute pass.

## ArcFace Buffalo L

Keep the original `w600k_r50.onnx` bytes, feed and output name. Change the
import in an existing ORT Web application. The session still owns the
original model. It also holds an accelerator plan for supported requests.
This increases peak memory during loading and the resident working set.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(bytes, { executionProviders: ['wasm'] });
try {
  const x = new Tensor('float32', crop, [1, 3, 112, 112]);
  const outputs = await session.run({ 'input.1': x });
  console.log(outputs['683'].dims);
} finally {
  await session.release();
}
```

Use a normalized aligned RGB crop with finite values in [-1, 1], channel
planes first. The output is the raw [1, 512] embedding. Detection, alignment
and L2 normalization belong to the application. In Chrome with ORT 1.31.1,
select `['webgpu']` for GPU execution. With 1.22.0 only WASM is eligible
for ArcFace. Unsupported providers, exports, options and inputs stay with
ORT. The adapter verifies the SHA-256 of the 174,383,860-byte export,
`4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`.
Bring your own checkpoint. No weights ship with this package.

The WASM path uses SIMD for the matrix products and Winograd transforms.
WebGPU uses a compute pass with tiled implicit convolutions.

## Surya REC2 vocabulary projection

For a split recognizer with the FP32 REC2 head, keep ORT Web 1.31.1 and
pass the ONNX bytes with a single provider, `wasm` or `webgpu`.

```js
import { InferenceSession, Tensor } from '@tinyfused/onnxruntime-web';

const session = await InferenceSession.create(headBytes, { executionProviders: ['webgpu'] });
// Call once per position. Release the session when the recognizer closes.
async function scores(hidden) {
  const h = new Tensor('float32', hidden, [1, 512]);
  let logits;
  try {
    ({ logits } = await session.run({ h }));
    return logits.data.slice(); // 65,792 FP32 vocabulary scores
  } finally {
    h.dispose();
    logits?.dispose();
  }
}
```

Reuse the session across positions. The fast path accepts one CPU tensor
with values in [−64, 64]. Other call signatures stay with ORT. The graph
SHA-256 is `6950991f07ecc7c33e7248961901ef493f8d752ff4340b5b97870c2e82923685`.
Handle preprocessing, encoding, decoding and text assembly separately. The adapter only runs the final projection.

## Two-view VGGT

For split VGGT-1B graphs, use the same import for all ten sessions.

Use one worker per stage and release it before the next stage.
Keep the original input and output names. For WebGPU the points graph
uses a lowered Sign operation. WASM uses the original graph. The adapter
checks the graph bytes before selecting a kernel.

This profile handles two 238 × 154 views without tracking queries.
It covers 24 DINOv2 blocks, 48 alternating blocks and two dense prediction
heads. ORT still runs the initial image projection and camera refinement.
The adapter does not split a monolithic model or ship weights.

Check the non-commercial terms of the VGGT-1B checkpoint before use.

## Granite Docling 258M

For the fixed three-tile OCR export, use the
same import shown above in place of `onnxruntime-web`. This profile uses
ORT Web 1.31.1 and CPU tensors at the public session boundary. Choose
`{executionProviders: ['wasm']}` or `{executionProviders: ['webgpu']}`.
The WebGPU profile also accepts
`extra: {session: {disable_cpu_ep_fallback: '1'}}`.

The adapter checks the whole graph digest before loading kernels.
It handles a normalized RGB tile (`x` shaped 1 × 3 × 512 × 512) and the
one-token decoder (`x`, `cos`, `sin`, `past`, `mask`, `slot`). The decoder
reads the supplied cache for each call and returns new `present` and
`logits` tensors. The slot is one-hot and the mask uses 0 and −1e9 with
at least one unmasked position. FP32 cache magnitudes above 1024 and
rotary values outside [−1, 1] stay with ORT. The prompt connector and
prefill sessions also use ORT. Inspect `status(session)` after a call
to see which path ran.

## Laya English

For an application using the six graphs,
change the ORT Web 1.31.1 import to `@tinyfused/onnxruntime-web` for WASM
or `@tinyfused/onnxruntime-web/webgpu` for dedicated WebGPU. Keep the
original model bytes and feeds. Do not use a proxy for WASM. For WebGPU set `extra.session.disable_cpu_ep_fallback` to `'1'`. The package does not provide a JavaScript Laya SDK.

The adapter recognizes four pinned seven-layer blocks of
`convaiinnovations/laya` at revision `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`.
Each takes a CPU FP32 tensor `x` shaped `[1, 128, 1024]` and returns
`y` with that shape. The custom path requires finite inputs of magnitude
at most 32768. ORT computes the embeddings and both output heads.

Some hidden token rows exceed 0.0003 relative L2 error against the CPU
implementation, including in stock ORT. Avoid relying on intermediate feature parity.

## Loudr-1 vocoder

With ORT Web 1.31.1, replace the existing ORT import in the browser app.
For WASM use

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

For WebGPU use

```js
import * as ort from '@tinyfused/onnxruntime-web/webgpu';
```

Pass the original [vocoder bytes](https://huggingface.co/loudreader/loudr-1/blob/7516673ee74ab2228ffc4e99223d296d8904d7ff/onnx/vocoder.onnx)
as a Uint8Array. Use a single WASM provider or the release graph's
strict channels-first WebGPU settings.

```js
const options = useGPU
  ? {
      executionProviders: [{ name: 'webgpu', preferredLayout: 'NCHW' }],
      extra: { session: { disable_cpu_ep_fallback: '1' } },
    }
  : { executionProviders: ['wasm'] };
const session = await ort.InferenceSession.create(bytes, options);
try {
  const { vocoder_out } = await session.run({ mel, phase, noise });
  console.log(ort.status(session), vocoder_out.dims);
} finally {
  await session.release();
}
```

Use finite CPU float32 tensors for `mel` [1,80,510], `phase` [1,9,1]
and `noise` [1,9,244800]. TinyFused replaces the harmonic cumulative
sum. ORT computes the oscillator and the rest of the waveform.
The caller receives all 244,800 samples. Unsupported layouts, fetches
or session settings stay with the original session.

## Cohere Transcribe 2.0 Nano

For applications using the four FP32 graphs,
keep the ORT Web 1.31.1 entry point used by the application.
For WASM, replace `onnxruntime-web` with

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

For WebGPU, replace `onnxruntime-web/webgpu` with

```js
import * as ort from '@tinyfused/onnxruntime-web/webgpu';
```

The dedicated WebGPU entry uses the peer's Asyncify build. It accepts
`extra.session.disable_cpu_ep_fallback` set to `'1'`. The root entry's
JSEP build rejected the Cohere step under that setting in Chrome 159.
The [graph index](README.md#supported-graphs) lists the graphs that this entry
recognizes. Other models run in the same ORT build without TinyFused.

Pass the original ONNX bytes to `ort.InferenceSession.create` with
one execution provider, either `wasm` or `webgpu`. The three encoder
graphs run in ORT. Only the exact `step.onnx` graph has a TinyFused
plan. Use `session.run(feeds)` with these CPU tensors.

| Feed | Type and shape | Accepted values |
| --- | --- | --- |
| `token` | int32 [1] | 0 through 16383 |
| `position` | int32 [1] | 0 through 63 |
| `cross` | float32 [4,2,8,126,128] | Finite, magnitude at most 1024 |
| `cm` | float32 [126] | 0 or −10000, at least one zero |
| `history` | float32 [4,2,4,64,128] | Finite, magnitude at most 1024 |

The returned `logits` contain 16,384 float32 values. The `next` tensor
has the shape of `history`, with the requested position replaced.
Pass it as `history` for the next step on that recording.
Use `ort.status(session)` to check the selected backend after a call.

## Canary 1B v2

For code loading the ten graphs, use
ORT Web 1.31.1 and change the session import.

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

Pass ONNX bytes and one execution provider (`wasm` or `webgpu`).
Use CPU tensors and `session.run(feeds)`. Inspect `ort.status(session)`
after the call. Only these two exact graphs have TinyFused plans.

| Graph | Inputs | Outputs |
| --- | --- | --- |
| `cross.onnx` | `x` [1,128,1024] | `y` [16,8,128,128] |
| `step.onnx` | `token` [1], `pos` [1,1024], `cross` [16,8,128,128], `past` [16,8,64,128], `mask` [64], `slot` [64,1] | `logits` [1,16384], `present` [16,8,64,128] |

Use an int32 token from 0 to 16383. Other inputs are finite float32.
The magnitude limit is 1 for position values and 1024 for encoder
and cache values. Use a one-hot slot. Each mask entry must be zero
or −1e9 with at least one zero. The step adds keys and values at the
selected slot. Start with an unused slot and pass the returned
`present` as the next `past` for that recording.

The front end, six encoder graphs and prompt prefill run in ORT.

## Qwen3 ASR 0.6B

For applications using the 13 graphs, replace
the ORT Web 1.31.1 import in the code that creates the sessions.

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

Use CPU tensors and a single execution provider, either `wasm` or
`webgpu`. WebGPU can also set `extra.session.disable_cpu_ep_fallback`
to `'1'`. The adapter verifies the full graph digest and accepts one
FP32 input named `x` with finite values of magnitude at most 1024.
Call `session.run({x})` and inspect `ort.status(session)` after it returns.

| Graph | Input | Output | TinyFused operation |
| --- | --- | --- | --- |
| `stock.onnx` | 96 × 896 | 96 × 1024 | Audio encoder and projector |
| `head.onnx` | 1 × 1024 | 1 × 151936 | Vocabulary projection |

The convolutional front end, prompt construction, four prefill and four
decoder blocks with external weights, and final normalization use ORT.
The tested workflow starts with 7.4 seconds of 16 kHz audio and uses
the English transcription prompt. It keeps each pair of decoder sessions
in a separate worker to limit memory per WASM instance. Resident GPU
tensors, different graph exports and other prompt lengths are outside
this profile.

## Qwen3.5 0.8B image answers

For applications using the 18 graphs, replace
the ORT Web 1.31.1 import in the code that creates the sessions. For WASM use

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

For WebGPU use the dedicated entry. The default ORT bundle has no WebGPU
kernel for the Softplus operators in the decoder.

```js
import * as ort from '@tinyfused/onnxruntime-web/webgpu';
```

Use CPU tensors and a single execution provider. WebGPU can also set
`extra.session.disable_cpu_ep_fallback` to `'1'`. Keep the feeds and the
rest of the application unchanged.

```js
const tower = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
try {
  const { y } = await tower.run({ x: new ort.Tensor('float32', patches, [256, 1536]) });
  console.log(ort.status(tower), y.dims); // [64, 1024]
} finally {
  await tower.release();
}
```

The adapter verifies the digest of the complete file. It accepts one FP32
input named `x` whose values are finite and within the limit below. ORT
handles every other feed.

| Graph | Input | Limit | Output | TinyFused operation |
| --- | --- | ---: | --- | --- |
| `stock.onnx` | 256 × 1536 | 1 | 64 × 1024 | Image tower and patch merger |
| `head0.onnx` to `head3.onnx` | 1 × 1024 | 1024 | 1 × 62080 | One vocabulary shard each |

`patches` holds one 256 by 256 RGB image scaled to [-1, 1]. Rows follow
the merged 2 by 2 blocks, and each row stores channel, repeated frame and
pixel in that order.

The six decoder partitions with external weights and the final
normalization always use ORT. Video, several images, other image sizes, other exports and
GPU-resident tensors are outside this profile.

## Basal 2.0 Mini decisions

For applications using the 18 graphs, replace
the ORT Web 1.31.1 import in the code that creates the sessions. For WASM use

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

For WebGPU use the dedicated entry.

```js
import * as ort from '@tinyfused/onnxruntime-web/webgpu';
```

Use CPU tensors and a single execution provider. WebGPU can also set
`extra.session.disable_cpu_ep_fallback` to `'1'`. Keep the feeds and the
rest of the application unchanged.

```js
let x = embedded; // Float32Array from embed.onnx, 128 rows of 1536
for (const bytes of groups) { // b0.onnx to b15.onnx
  const group = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  try {
    const { y } = await group.run({ x: new ort.Tensor('float32', x, [1, 128, 1536]) });
    x = y.data;
  } finally {
    await group.release();
  }
}
```

The adapter verifies the digest of the complete file. It accepts one FP32
input named `x` whose values are finite and at most 32768 in magnitude. ORT
handles every other feed.

| Graph | Input | Output | TinyFused operation |
| --- | --- | --- | --- |
| `b0.onnx` to `b15.onnx` | 1 × 128 × 1536 | 1 × 128 × 1536 | Two causal Llama layers each |

`embed.onnx` and `head.onnx` always use ORT. The prompt must have exactly
128 tokens. Do not pad a shorter one. The graphs have no padding mask, so
padding can silently change the decision. Each loaded group keeps 375 MB of weights in the adapter in
addition to the ORT session, so load one at a time if memory is limited.
The kernels use standard WebGPU without subgroup features, and WASM relaxed
SIMD.

Other prompt lengths, other exports, batches and GPU-resident tensors are outside
this profile.

## Kev 0.8B decisions

For applications using the 11 graphs, replace the
ORT Web 1.31.1 import as for Basal: `@tinyfused/onnxruntime-web` for WASM and
the tested `@tinyfused/onnxruntime-web/webgpu` for WebGPU. Keep the feeds and
the rest of the application unchanged.

```js
let x = embedded; // Float32Array, the sum of the four embedding shards
for (const bytes of groups) { // b0.onnx to b5.onnx
  const group = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
  try {
    const { y } = await group.run({ x: new ort.Tensor('float32', x, [24, 1024]) });
    x = y.data;
  } finally {
    await group.release();
  }
}
```

The adapter verifies the digest of the complete file. It accepts one FP32
input named `x` whose values are finite and at most 1024 in magnitude. ORT
handles every other feed.

| Graph | Input | Output | TinyFused operation |
| --- | --- | --- | --- |
| `b0.onnx` to `b5.onnx` | 24 × 1024 | 24 × 1024 | Three recurrent layers and one attention layer each |

`embed0.onnx` to `embed3.onnx` and `head.onnx`, which holds the last
normalization and the pointer head, always use ORT. The groups return no
recurrent state or key and value cache, so they serve one decision over a
whole prompt and no text generation. A prompt has at most 24 tokens and is
padded on the right. Each loaded group keeps 332 MB of weights in the adapter
in addition to the ORT session, so load one at a time if memory is limited.
The adapter frees its weights on release. ORT does not always free its own:
while another WebGPU session is open in the same page or worker, about 332 MB
per released group stay allocated, with or without TinyFused.
The kernels use standard WebGPU without subgroup features, and WASM relaxed
SIMD.

Other prompt lengths, other adapters or exports, batches and GPU-resident tensors
are outside this profile.

## Clef Flash decisions

For applications using the 33 graphs, replace the
ORT Web 1.31.1 import as for Kev: `@tinyfused/onnxruntime-web` for WASM and
`@tinyfused/onnxruntime-web/webgpu` for WebGPU. Keep the feeds and the rest of
the application unchanged. On WASM the kernels run only when
[ORT uses one thread](#wasm-threads). For WebGPU name `'webgpu'` as the provider
in this example.

For faster inference on an RTX 3090, use ORT. Opening and running all
graphs for eight requests took 556 s, against 419 s with stock ORT. A layer took
15.9 s to open, against 11.5 s. Only the first run of a layer is faster, because
ORT compiles its shaders then. Later runs of the 24 recurrent layers took 1.32
times as long as with ORT, so more requests do not make up for it.

```js
ort.env.wasm.numThreads = 1;
let x = rows; // Float32Array, the embedding rows of 260 tokens
for (const url of layers) { // d0.bf16 to d31.bf16
  const bytes = await unpack(await download(url));
  const layer = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  try {
    const { y } = await layer.run({ x: new ort.Tensor('float32', x, [260, 4096]) });
    x = y.data;
  } finally {
    await layer.release();
  }
}
```

The files hold BF16 weights. `unpack` restores the exact bytes of the FP32
graph, and the adapter verifies the digest of that graph. It accepts one FP32
input named `x` whose values are finite and at most 1024 in magnitude. ORT
handles every other feed.

| Graph | Input | Output | TinyFused operation |
| --- | --- | --- | --- |
| `d0` to `d31`, except the next row | 260 × 4096 | 260 × 4096 | One recurrent layer each |
| `d3`, `d7` and so on to `d31` | 260 × 4096 | 260 × 4096 | One attention layer each |

`head`, which holds the last normalization and the joint schema head, always
uses ORT. The application reads the embedding rows and the output rows of the
option tokens itself. The graphs take one choice with three options and one
yes or no question in a text request of at most 260 tokens, padded on the
right. They return no recurrent state or key and value cache.

One layer has 0.87 GB of FP32 weights, in the ORT session and again in the
adapter. Open one layer at a time in its own worker and end the worker after
use. All 32 layers together would take 55 GB.
WebGPU needs storage buffers of 201 MB. The kernels use standard WebGPU
without subgroup features, and WASM relaxed SIMD.

On WASM, an application that can use several threads should stay with stock
ORT, which is then faster. On one thread, opening a layer takes longer than with stock
ORT, so a single request can be slower. The results list the times.

Images,
other question layouts, longer requests, batches and GPU-resident tensors are
outside this profile.

## Nemotron Parse 2.0 text decoder

For browser applications using the 36 graphs. The
kernels run one graph, `decoder.onnx`: one token with all ten layers and the
scores of 72,256 tokens. ORT encodes the page. Replace the ORT Web 1.31.1
import as for Basal: `@tinyfused/onnxruntime-web` for WASM and
`@tinyfused/onnxruntime-web/webgpu` for WebGPU.

**WASM.** The kernels run only when [ORT uses one thread](#wasm-threads). Use
`executionProviders: ['wasm']` alone. All inputs are CPU tensors. The kernel reads the
history, keys and values in place before `run()` returns its promise, so you
may change them afterwards.

**WebGPU.** The decoder must leave its new row of history on the device, and the
application must keep the history and the page's keys and values there. An
application that copies them through the CPU for every token spends most of
its time on copies, with or without TinyFused.

```js
const decoder = await ort.InferenceSession.create(bytes, {
  executionProviders: ['webgpu'],
  extra: { session: { disable_cpu_ep_fallback: '1' } },
  preferredOutputLocation: { logits: 'cpu', y: 'cpu', row: 'gpu-buffer' },
});
// page: the outputs k0, v0 to k9, v9 of cross.onnx, on the device.
const { logits, row } = await decoder.run({
  x: new ort.Tensor('float32', embedding, [1, 1024]),
  past: ort.Tensor.fromGpuBuffer(history, { dataType: 'float32', dims: [rows, 20, 1024] }),
  mask: new ort.Tensor('float32', mask, [1, 1, rows + 1]),
  ...page,
});
// Copy row.gpuBuffer behind the last row of history, then call row.dispose().
```

The history
starts with one row that the mask hides, because ORT takes no empty tensor on
the device. Pass exactly these session options. Any other option or placement
uses ORT without a message. Read `status(decoder)` to see which one ran.

| Input | Shape | Place with WebGPU | Limit |
| --- | --- | --- | ---: |
| `x` | 1 × 1024 | CPU | 1e6 |
| `mask` | 1 × 1 × (N + 1) | CPU | 1e9 |
| `past` | N × 20 × 1024, N from 1 to 2055 | Device | not checked |
| `k0` to `k9` | 16 × 64 × 3329 | Device | not checked |
| `v0` to `v9` | 16 × 3329 × 64 | Device | not checked |

Values on the CPU must be finite and within the limit, or ORT runs the call.
The adapter does not check the 273 MB of the page or the history before the
call. If they hold values that are not finite, the call rejects. The session
keeps 884 MB of weights in addition to ORT's own copy, on the device or in a
second WASM memory. The kernels use standard WebGPU without subgroup
features, and WASM relaxed SIMD. Other page sizes, batches, beam search and
other exports are outside this profile.

Only the text decoder is supported. Even the original ORT image encoder
can exceed the error limits against PyTorch for a full page.

## ACE-Step 1.5 Turbo songs

For applications using the 40 graphs, replace the
ORT Web 1.31.1 import as for Basal: `@tinyfused/onnxruntime-web` for WASM and
the tested `@tinyfused/onnxruntime-web/webgpu` for WebGPU. Keep the feeds and
the rest of the application unchanged.

```js
// music: 128 rows of 2048. rest: 6 rows of modulation, 128 of conditions.
for (const bytes of blocks) { // d0.onnx to d23.onnx, once per step
  const block = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  try {
    const x = new Float32Array(262 * 2048);
    x.set(music);
    x.set(rest, music.length);
    const { y } = await block.run({ x: new ort.Tensor('float32', x, [1, 262, 2048]) });
    music = y.data;
  } finally {
    await block.release();
  }
}
```

The adapter verifies the digest of the complete file. It accepts one FP32
input named `x` whose values are finite and at most `limit` in magnitude. ORT
handles every other feed.

| Graph | Input | Output | Limit | WASM | WebGPU |
| --- | --- | --- | ---: | --- | --- |
| `d0.onnx` to `d23.onnx` | 1 × 262 × 2048 | 1 × 128 × 2048 | 65536 | One transformer block each | ORT |
| `sound.onnx` | 1 × 256 × 64 | 1 × 2 × 491520 | 64 | Oobleck decoder | Oobleck decoder |

The other 15 graphs always use ORT: the token embedding, the text encoder,
the lyric and timbre encoders, the time embeddings and the projections. On
WebGPU the 24 transformer blocks use ORT as well. A kernel for them met the
limits in every single step, but over eight steps its errors grew beyond
those of ORT. On WebGPU complete songs of stock ORT itself miss the limits
against PyTorch, so this provider has no accepted result for the model. The
recorded songs used that removed kernel. The present package has never run
complete songs on WebGPU. Only its decoder met the limits, on three songs.

Only the pinned export is accelerated. An export made on another CPU can have
another digest and stays with ORT.

A song has 256 latent frames, 10.24 seconds. If you have longer latents from
elsewhere, `sound.onnx` can decode them in overlapping windows of 256 frames.
Drop the sound of 9 frames at each edge of a window that is not an end of the
song. This overlap has only been checked on a smaller WASM model.
Verify the result on your checkpoint and device. Latents shorter than 256 frames

cannot be padded to the same sound.

With its template a caption has exactly 80 tokens and the lyrics 47. Do not pad
a shorter prompt, because the graphs have no padding mask. On WASM a loaded block keeps 252 MB of weights in
the adapter in addition to the ORT session. The decoder keeps 338 MB on both
providers. All graphs together have 11.5 GB, so load one at a time. The kernels use standard WebGPU without subgroup features, and
WASM relaxed SIMD.

On WebGPU the decoder loads about 0.7 s slower than in stock ORT, so a single song is slower.
Other lengths, other step counts, classifier-free guidance, covers and repainting,
other exports, batches and GPU-resident tensors are outside this profile.

## VoxCPM2 audio decoder

For applications using the 16 graphs, replace the
ORT Web 1.31.1 import in the code that creates the sessions. For WASM use

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

For WebGPU use the dedicated entry.

```js
import * as ort from '@tinyfused/onnxruntime-web/webgpu';
```

Use CPU tensors and a single execution provider. WebGPU can also set
`extra.session.disable_cpu_ep_fallback` to `'1'`. Keep the feeds and the
rest of the application unchanged.

```js
const decoder = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
const x = new ort.Tensor('float32', latents, [1, 64, frames]); // four frames per patch
const { y } = await decoder.run({ x }); // 1 x 1 x 1920 * frames samples at 48 kHz
```

The adapter verifies the digest of the complete file. It accepts one FP32
input named `x` with 5 to 256 frames, at most 10.24 seconds of sound, whose
values are finite and at most 32 in magnitude. ORT handles every other feed.

| Graph | Input | Output | TinyFused operation |
| --- | --- | --- | --- |
| `vae.onnx` | 1 × 64 × T | 1 × 1 × 1920 T | Complete AudioVAE decoder: Snake layers, causal and transposed convolutions |

The other 15 graphs always use ORT: the token embedding, both language
models, the diffusion model, the feature encoder and the projections between
them. The loaded decoder keeps its weights in the adapter in addition to the ORT
session. The kernels use standard WebGPU without subgroup features, and WASM
relaxed SIMD.

On WASM the decoder's memory grows with the longest latent so far and stays at
that size until `release()`. On WebGPU the session keeps the buffers of the
latest length. The first call after a change of length allocates them and compiles
the shaders. In one run on an M3 Pro that call took 440 to 544 ms.

The exporter computes the decoder's normalized weights, and the last bits
depend on the processor. The digest belongs to an export on an Apple M3 Pro. A
decoder exported on an Intel CPU has another digest and stays with ORT, and
`status(session)` returns `undefined` for it. Streaming decoding, reference audio,
other exports, batches and GPU-resident tensors are outside this profile.

## ZONOS3-Mini speech

For applications using the eight graphs, replace
the ORT Web 1.31.1 import in the code that creates the sessions. For WASM use

```js
import * as ort from '@tinyfused/onnxruntime-web';
```

For WebGPU use the dedicated entry. Allow more than 12 GB of memory on an M3 Pro. A 12 GB limit prevented completion on that device.

```js
import * as ort from '@tinyfused/onnxruntime-web/webgpu';
```

Use CPU tensors and a single execution provider. WebGPU can also set
`extra.session.disable_cpu_ep_fallback` to `'1'`. Keep the feeds and the
rest of the application unchanged.

| Graph | Input `x` | Output `y` | Path |
| --- | --- | --- | --- |
| `embed.onnx` | 1 × 211 | 1 × 1024 | ORT |
| `lm0.onnx` to `lm2.onnx` | 1, 9 or 17 rows × 1024, and states | 9, 17 or 1 rows × 1024, and states | ORT |
| `head.onnx` | 1 × 1024 | 1 × 40980 | TinyFused, logits of ten codebooks |
| `latent.onnx` | 10 × 28 codes | 28 × 1024 | ORT |
| `codec.onnx` | 28 × 1024 | 448 × 768 | TinyFused, ten causal transformer layers |
| `wave.onnx` | 448 × 769 | 28 × 2940 | ORT |

The adapter verifies the digest of the complete file. It accepts one FP32
input named `x` whose values are finite and at most 1024 in magnitude. ORT
handles every other feed. The digest of `codec.onnx` belongs to an export on
an Apple M3 Pro. The same file exported on an x86 computer has another digest
and stays with ORT, and `status(session)` returns `undefined` for it.

All eleven language model layers use ORT. They need 3.4 GB of FP32 weights
for the whole request, so the tested application keeps each of the three
partitions in its own worker. A take has at most 28 frames, or 1.87 seconds,
and the prompt and generated rows together at most 64.

Longer
takes, voice cloning from audio, reference codes, other exports and
GPU-resident tensors are outside this profile.

## Vocos decoder on WASM and WebGPU

The opt-in `vocosCandidate` targets the complete `Vocos.decode` call for
[charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz/tree/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21).

Supply the ONNX bytes, FP32 weights and parsed manifest from that export.
The caller supplies finite log mel features in the same channels-first order
as the original SDK. Each example produces 32,512 waveform samples at 24 kHz.

```js
import * as ort from 'onnxruntime-web';
import * as core from '@tinyfused/webgpu-core/plan90';
import { vocosCandidate, status, reason } from '@tinyfused/onnxruntime-web/plan90';

ort.env.wasm.numThreads = 1;
const Session = vocosCandidate(ort, core, { weights, manifest });
const session = await Session.create(onnxBytes, { executionProviders: ['wasm'] });
try {
  const mel = new ort.Tensor('float32', logMelData, [batch, 100, 128]);
  const { audio } = await session.run({ mel });
  console.log(audio.dims, status(session), reason(session));
} finally {
  await session.release();
}
```

For WebGPU use `onnxruntime-web/webgpu` with `executionProviders: ['webgpu']`.
Batches 1 through 32 are eligible. Use `TINYFUSED_DISABLE=vocoder` or
`TINYFUSED_DISABLE=vocos` to delegate to ORT. The stock constructor remains
available as `ort.InferenceSession`. This entry is experimental and carries
no speed guarantee. It excludes waveform preprocessing, BigVGAN and HiFT.
