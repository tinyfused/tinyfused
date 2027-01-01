<h1 align="center"><img src="docs/assets/mark.svg" width="36" height="27" alt=""> tinyfused</h1>

<p align="center">
  <strong>Same model. One line. Faster inference.</strong>
</p>

TinyFused accelerates supported inference calls in your Python or JavaScript app. Your usual library handles the rest.

[Install](docs/getting-started.md) · [Try it in Colab](https://colab.research.google.com/github/tinyfused/tinyfused/blob/main/examples/quickstart.ipynb) · [Supported models](#supported-models)

## Get started

**[Python · NVIDIA CUDA or Apple Metal](docs/getting-started.md#python)**

```sh
python -m pip install 'tinyfused[cuda]'   # NVIDIA on x86_64 Linux
python -m pip install 'tinyfused[metal]'  # Apple Silicon
```

Add one line before your model imports.

```
import tinyfused.auto
```

**[Browser · WebGPU](docs/getting-started.md#webgpu-in-a-browser)**

```sh
npm install --save-exact @tinyfused/transformers @huggingface/transformers@4.4.0
```

Already using a Transformers.js pipeline with `device: 'webgpu'`? Change the import.

```js
import { pipeline } from '@tinyfused/transformers'
```

## Try it

**“Can I get my money back?”** Run MiniLM with and without TinyFused. See which policy each search finds and compare their median times on the same GPU.

[Open in Colab](https://colab.research.google.com/github/tinyfused/tinyfused/blob/main/examples/quickstart.ipynb) · [Download the notebook](examples/quickstart.ipynb)

Select a GPU, upload [tinyfused-main.zip](https://github.com/tinyfused/tinyfused/archive/refs/heads/main.zip) to **Files** and choose **Runtime → Run all**. The first build can take several minutes.

<details>
<summary>Run MiniLM locally in Python</summary>

Choose the command for your computer. You can [build from source](docs/from-source.md#python) instead.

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

Expect `(2, 384)` and `{'accelerated': 1, 'original': 0}` when TinyFused handles the call. `None` means the model ran without a TinyFused adapter.

</details>

## Did it run?

Normally, each call runs one implementation, either TinyFused or your usual library.
On some untested Python library versions, the first three eligible calls run both in sequence
to check the results. You get the original result and the counter shows `compared`.

Check the counters before and after a call. An increase in `accelerated` means TinyFused handled it. An increase in `original` means your usual library did.

- **Python** — read `model.tinyfused["calls"]` on an adapted model. Run `python -m tinyfused doctor` to check your setup.
- **[Transformers.js](blocks/transformers-js/README.md)** — check `embed.tinyfused?.calls` on your pipeline and `embed.tinyfused?.fallbacks` for skipped calls.

## Speed

Keep the model loaded and time repeated calls after warm-up. Startup costs, input size and precision matter. Most kernels use FP16 internally, so outputs may differ from FP32. Some inputs use the original library, including certain image sizes for ResNet-50 on Apple Silicon.

For a Python comparison, run `TINYFUSED_DISABLE=1 python example.py`. Unset the variable or use `TINYFUSED_DISABLE=0` to enable TinyFused again.

## Supported models

Find model families for embeddings, speech, audio generation, vision, translation, forecasting and tabular prediction. Each guide lists supported versions and input limits.

- **[NVIDIA CUDA](packages/tinyfused-cuda/README.md)** for Linux and **[Apple Metal](packages/tinyfused-metal/README.md)** for Apple Silicon.
- **[Transformers.js](blocks/transformers-js/README.md)** and **[ONNX Runtime Web](experimental/onnxruntime-web/README.md)** for WebGPU and WASM.
- **[Kokoro](blocks/kokoro-js/README.md)**, **[Parakeet](blocks/parakeet-js/README.md)** and **[Piper](blocks/piper-tts-web/README.md)** for speech in JavaScript.

For [Node and bundlers](packages/tinyfused-js/README.md#setup), keep the imports in your code. MiniLM on Node CPU uses the original library unless you [request WASM](docs/getting-started.md#wasm-in-node).

[Usage guide](docs/getting-started.md) · [Report an issue](https://github.com/tinyfused/tinyfused/issues) · [MIT license](LICENSE)

Pull requests are welcome. Model weights have their own licenses.
