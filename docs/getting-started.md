# Getting started

## 1. Install and switch on

Choose the integration for your app. All examples use MiniLM for text embeddings.

| Platform | Install | Enable |
| --- | --- | --- |
| Python on NVIDIA Linux or Apple Silicon | [CUDA or Metal](#python) | Add `import tinyfused.auto` before model imports |
| Browser with WebGPU | [Transformers.js adapter](#webgpu-in-a-browser) | Change the `pipeline` import |
| Node.js on CPU | [Loader and adapter](#wasm-in-node) | Start Node with `--import tinyfused/auto` and request WASM |

### Python

Use a fresh Python 3.12 environment. The packages also support Python 3.10 and 3.11,
but small calls may benefit less. On NVIDIA, MiniLM needs compute capability 7.5
or newer. [Some models need 8.0](../packages/tinyfused-cuda/DETAILS.md#hardware-scope).

Choose the command for your computer. It also installs the libraries of the example. You can [build from source](from-source.md#python) instead.

```sh
python -m pip install 'tinyfused[cuda]' sentence-transformers==6.3.0 transformers==5.27.0   # NVIDIA on x86_64 Linux
python -m pip install 'tinyfused[metal]' sentence-transformers==6.3.0 transformers==5.27.0  # Apple Silicon
```

Save this as `example.py` and run `python example.py`. The first run downloads MiniLM.

```python
import tinyfused.auto
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(["hello", "good morning"])
print(vectors.shape)
print(getattr(model, "tinyfused", {}).get("calls"))
```

Expect `(2, 384)`. On a supported configuration with these versions,
`{'accelerated': 1, 'original': 0}` confirms that TinyFused ran the call.
The first run downloads the model and prepares its weights in a local cache.

### WebGPU in a browser

```sh
npm install --save-exact @tinyfused/transformers @huggingface/transformers@4.4.0
```

Import `pipeline` from `@tinyfused/transformers`
and pass `device: 'webgpu'`. For MiniLM, use `pooling: 'mean'` and `normalize: true`
when you call the pipeline. [Run the browser example](../blocks/transformers-js/README.md)
or [configure your bundler](../packages/tinyfused-js/README.md#setup) to keep existing imports.

If your app loads ONNX files directly, check the [supported graphs and providers](../experimental/onnxruntime-web/README.md#supported-graphs).

### WASM in Node

Use Node.js 24 or later.

```sh
npm install --save-exact tinyfused @tinyfused/transformers @huggingface/transformers@4.4.0
```

The multithreaded original can be faster on CPU. MiniLM uses it by default, so this
example requests WASM explicitly. Transformers.js 4.3.2 also works.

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

Run `node --import tinyfused/auto app.mjs`. An accelerated run prints
`[ 2, 384 ] wasm { accelerated: 1, original: 0, cpu: 0 }`.
Run `node app.mjs` for the original pipeline.

## 2. Know when a call is accelerated

Check how the counters change during the call. A model can handle one input with
TinyFused and use the original library for the next.

| Integration | Counters | If the original ran |
| --- | --- | --- |
| Python | `model.tinyfused["calls"]` on adapted models | Check `last_fallback_reason` and `python -m tinyfused doctor`. A missing record can mean the model has no adapter. |
| Transformers.js | `embed.tinyfused?.calls` | Check `fallbacks` for individual calls and `reason` for the pipeline. Run `npx tinyfused doctor` if you installed the loader. |
| ONNX Runtime Web | `status(session)` | Check `reason(session)` and the [session rules](../experimental/onnxruntime-web/DETAILS.md#session-behavior). |

An increase in `accelerated` means TinyFused ran the call. An increase in `original`
means the call was sent to the original library. For MiniLM with the optional short-text CPU path, also check `calls.cpu`. For ONNX, the accelerated counters are `webgpu` and
`wasm`. Most native kernels use FP16 internally, so compare accuracy on real inputs.
For speed, warm up the model and time repeated calls.

### Library versions that were not tested

With [eligible versions of Python libraries](native-suites.md#library-versions-that-were-not-tested),
the first three eligible calls run both implementations in sequence and return the original result.
These calls count as `compared`. If all three checks pass, the kernel can handle
subsequent calls on its own. If the results disagree, the original handles
later calls to that method on the same model. A larger input can trigger another check.
Transformers.js uses the original library on unsupported versions and skips this comparison.
If you explicitly enable `TINYFUSED_VERIFY`, supported calls can also run both implementations for diagnostics.

Run `python -m tinyfused doctor` to see which versions
TinyFused detected.

### If an accelerated call fails

- **Python** raises `TinyfusedError` if an accelerated call fails after it starts. If the device runs out of memory, the call goes to [the original](native-suites.md#when-the-device-is-full).
- **Transformers.js** retries on the original unless you enable `strictErrors: true` or `TINYFUSED_STRICT_ERRORS=1`.
- **ONNX Runtime Web** can delegate before execution. With the ordinary imports, a failure after execution starts rejects the current call without retry. A GPU refusal also retires the kernel for later calls. If the device is lost, recreate the session on a working device.

### Switch off

In Python, run `TINYFUSED_DISABLE=1 python example.py`. For Transformers.js, set
`tinyfused: { accelerate: false }` when creating the pipeline. For ONNX use the original import.

See the [Python reference](native-suites.md) for model limits, gradients and
[process-wide controls](native-suites.md#one-switch-for-the-whole-process).
