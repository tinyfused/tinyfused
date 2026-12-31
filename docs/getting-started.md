# Getting started

[Install from source](from-source.md) or use the commands below for registry releases.
TinyFused runs supported calls on your GPU and delegates other calls to your original library.
Model weights download separately.

## 1. Install and switch on

The examples use MiniLM, a small model for text embeddings.

| Platform | Install | Switch on |
| --- | --- | --- |
| Apple Silicon GPU, Python | `tinyfused[metal]` | `import tinyfused.auto` |
| NVIDIA GPU on Linux, Python | `tinyfused[cuda]` | `import tinyfused.auto` |
| WASM in Node, without a GPU | `tinyfused`, `@tinyfused/transformers` | `node --import tinyfused/auto app.mjs` |
| WebGPU in a browser | `@tinyfused/transformers` | Import from `@tinyfused/transformers` |

### Python on Apple Silicon

Use Python 3.12 or newer in a virtual environment.

```sh
python -m pip install 'tinyfused[metal]' sentence-transformers
```

The package also installs on Python 3.10 and 3.11, but the quick check of a model
is not available there and small calls gain less.

This model was tested with Sentence Transformers 6.3.0 and Transformers 5.24.1
and 5.27.0. Some other versions require a [comparison on the first three calls](#library-versions-that-were-not-tested).
Run `python -m tinyfused doctor` to see which libraries TinyFused detected.

Save this as `app.py` outside the repository and run it.

```python
import tinyfused.auto
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(["hello", "cześć"], show_progress_bar=False)
print(vectors.shape, getattr(model, "tinyfused", None))
```

The record must show `'accelerated': 1`. `None` means that the model was not
eligible and the original library did the work. The first run also downloads the
model from Hugging Face and packs its weights into a local cache.

### Python on NVIDIA Linux

Run the same example with the CUDA backend.

```sh
python -m pip install 'tinyfused[cuda]' sentence-transformers
```

MiniLM and the other text encoders need a GPU with compute capability 7.5 (Turing,
for example a T4) or newer. On an older one the original runs. Some model families need 8.0. See the [CUDA requirements](../packages/tinyfused-cuda/DETAILS.md#hardware-scope) or [build from source](from-source.md#python).

### WASM in Node

Use Node.js 24 or newer. The multithreaded original can be faster on CPU, so this
example requests WASM explicitly. Pin Transformers.js to 4.3.2 or 4.4.0.
Other versions use the original implementation.

```sh
npm install --save-exact tinyfused @tinyfused/transformers @huggingface/transformers@4.4.0
```

Save this as `app.mjs`. It imports the original package only.

```js
import { pipeline } from '@huggingface/transformers';

const encode = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
  dtype: 'fp32', tinyfused: { accelerate: true },
});
try {
  const vectors = await encode(['hello', 'cześć'], { pooling: 'mean', normalize: true });
  console.log(vectors.dims, encode.tinyfused?.backend, encode.tinyfused?.calls);
} finally {
  await encode.dispose();
}
```

`node --import tinyfused/auto app.mjs` reports the accelerated model and prints
`[ 2, 384 ] wasm { accelerated: 1, original: 0, cpu: 0 }`. Without
`--import` the same file runs on the original package and prints `undefined`
twice.

### WebGPU in a browser

Install `@tinyfused/transformers` as above. In the module that creates the
pipeline, import `pipeline` from `@tinyfused/transformers` and pass
`device: 'webgpu'`. The [setup table](../packages/tinyfused-js/README.md#setup)
lists the plugins that switch a complete project without changing imports.

If your application loads ONNX files itself, use
[`@tinyfused/onnxruntime-web`](../experimental/onnxruntime-web/README.md) on
WebGPU or WASM.

## 2. Know when a call is accelerated

A call is accelerated only if all of these match a tested combination: the
version of the original library, the model, the device, the options and the
input shape. The page of each package lists the versions and the limits of its
families: [Metal](../packages/tinyfused-metal/README.md),
[CUDA](../packages/tinyfused-cuda/README.md),
[Transformers.js](../blocks/transformers-js/README.md). A mismatch is not
an error. The original library does the work.

| | Python, Metal and CUDA | `@tinyfused/transformers` | `@tinyfused/onnxruntime-web` |
| --- | --- | --- | --- |
| Untested library version | Compared first if it is [newer than the tested ones](#library-versions-that-were-not-tested), otherwise the original | Original | Original |
| Unsupported model, option or shape | Original for this model or call | Original for this model or call | Original for this session or call |
| The kernel fails after it started | Raises `TinyfusedError`. The call is not repeated, except on the original if the device ran out of memory. | Repeats the call on the original. With `strictErrors: true` or `TINYFUSED_STRICT_ERRORS=1` it raises `TinyfusedError`. | If the GPU refused the work, ORT answers this call and all later ones of the session. Any other failure rejects and is not repeated. |
| See which path ran | `model.tinyfused["calls"]` on most families | `.tinyfused.calls` and `.tinyfused.reason` | `status(session)`, and `reason(session)` for two causes |
| Switch off | `TINYFUSED_DISABLE=1`, or a comma-separated list of families | `{ tinyfused: { accelerate: false } }`, or with `tinyfused/auto` also `TINYFUSED_DISABLE=1` | Use the original import |

Always look at the counters. An installed package, an active hook or a
supported model alone does not prove that a call was accelerated.

If a Python call was not accelerated, run `python -m tinyfused doctor`. It
lists each engine as active, skipped or unsupported, with the reason. The most
common reason is a library that is older than the tested ones. Most Transformers
families accept every release from 4.49.0 on. A few accept only one release. The suite tables
linked below list the versions.

`python -m tinyfused status` covers only separately installed blocks. For a
native suite use `doctor`. In JavaScript, `npx tinyfused doctor` shows whether
WebGPU and WASM SIMD are available and what each package can use.

### Library versions that were not tested

This applies to the Python suites. A release that is newer than all tested ones may
run, and so may an untested release of Transformers or Sentence Transformers that is
later than the oldest tested one or has the major version of the newest. An older
release runs in the original. A few engines are tied to one old release and stay with it.

For an eligible untested version, TinyFused compares outputs before switching to the accelerated path.

- It counts per loaded model and accelerated method, and only in the running process.
  Nothing is written to disk, so every new process and every newly loaded model starts again.
- In the first three calls the kernels and the original both run. You get the answer of
  the original, and the call counts as `compared`. These calls take longer than usual.
- The numbers have to be close, and class or token scores have to choose the same. Only the best
  choice of each row is compared, not the order below it. A ranking can still differ
  in its lower places.
- After three equal answers the kernels run alone. An input more than twice as large as
  these is compared too, and new weights in the model start the comparison again.
- After a difference or an error the original keeps this method of this model, with a
  `TinyfusedFallbackWarning` that gives the reason.
- A call that cannot run twice gets the original every time. Such a call changes its
  arguments, as one with a cache or a streamer does, or it draws random numbers, as most
  speech synthesis does.
- openai-whisper, faster-whisper, Moonshine, rembg, LoudKit and Cohere Transcribe have no
  comparison, so an untested release of their library runs the original.

These comparisons cover only the inputs you supply. Use a tested version for reproducible results.
The faster ways through whole lists of texts and images stay off on an untested release.
An untested PyTorch, or Transformers below another library, is only reported by `doctor`
for most engines.

### Models and calls that run in the original

An unsupported option leaves the call to the original. Examples are
`output_attentions=True`, `output_hidden_states=True`, `use_cache=True` where a hook has no
cache, beam search where a hook is greedy only, training mode, inputs that ask for a
gradient, numbers that are not finite, and weights that changed after loading. The call
counts as `original`, the reason is in `last_fallback_reason`, and a
`TinyfusedFallbackWarning` names it.

- **Rerankers on a Mac.** A reranker with one score per pair is accelerated only if it is
  loaded in half precision. In FP32, the default, the original runs. The kernels compute
  in FP16, and their scores can differ from FP32 by more than 2e-3. CUDA has no such rule.
  In Transformers pass `dtype=torch.float16` to `from_pretrained`. The example below shows
  Sentence Transformers.
- **T5 and BART.** `generate()` is accelerated for models in FP32 and FP16. The encoder on
  its own is accelerated only for a model in FP16. A whole decoder pass, `model(...)`
  with decoder tokens, runs in the original, because the original in FP16 can be closer
  to FP32. The exceptions are mT5 and UMT5 on CUDA, whose kernels compute in FP32. They
  need a model in FP16 and `use_cache=False` for this pass. UMT5 for generation on a Mac
  and mBART everywhere run in the original.
- **Models that need FP16.** The hooks for ResNet, ConvNeXt, EfficientNet, Swin and
  SegFormer take only a model in FP16. The fallback reason says so.

A reranker on a Mac:

```python
import tinyfused.auto
import torch
from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2", model_kwargs={"dtype": torch.float16}
)
```

### One switch for the whole process

`install()` and `uninstall()` replace methods of the original libraries for the whole
process, not for one model or one part of your program. Categories are names for groups
of engines, and engines can belong to several: `embeddings` and `rerank` both mean
`text_enc`. After

```python
import tinyfused

tinyfused.install("embeddings")
tinyfused.install("rerank")
tinyfused.uninstall("rerank")
```

the embeddings run in the original too, including models already in memory.
Activate TinyFused in one place, best in the main file of your application. A library
should leave this to the application that uses it. `tinyfused.uninstall()` without a name
gives back the original methods of all engines, including models already in memory.

`TINYFUSED_DISABLE` is read when the hooks are installed and again in every routed call.
It works before the import and at run time, with
`os.environ["TINYFUSED_DISABLE"] = "1"`. The values are:

| Value | Effect |
| --- | --- |
| unset, `0`, `false`, `no`, `off` | Everything is on. |
| `1`, `true`, `yes`, `on`, `all`, `*` | Every original stays. |
| `vit,text_enc` | These blocks or engines are off. Separate the names with commas, without spaces. |

Upper and lower case do not matter for the words. With an invalid value the routed calls
run in the original, and `doctor` reports the problem without printing the value.

### Gradients and changed weights

Plain calls without `torch.no_grad()` run on the kernels too, for the text, photo and
sound encoders and for T5 and BART. Such an answer can still give a gradient: PyTorch then
runs the original model again on the same inputs and returns the gradient of the original.
That second run is not in the counters. Once somebody has asked for a gradient, the later
calls that record gradients go to the original.

Two kinds of change are not noticed, because PyTorch leaves no trace of them. Do not
write to a weight through `weight.data` between two calls of a loaded text model, and do
not change an input through `.data` between a call and its `backward()`. Use an ordinary
in-place operation under `torch.no_grad()` instead, which TinyFused does see.

## 3. Read status and limits

Use the [CUDA](../packages/tinyfused-cuda/README.md) or [Metal](../packages/tinyfused-metal/README.md) tables to look up your model, its supported versions and the name to use with `TINYFUSED_DISABLE`. The [native model guide](native-suites.md) covers precision, weight changes and input limits.
