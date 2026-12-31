<h1 align="center"><img src="docs/assets/mark.svg" width="36" height="27" alt=""> tinyfused</h1>

<p align="center">
  <strong>Same model. Same API. Faster inference.</strong><br>
  One line in Python or JavaScript. NVIDIA CUDA, Apple Metal and WebGPU.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/tinyfused/tinyfused/blob/main/examples/quickstart.ipynb"><strong>▶ Try semantic search in Colab</strong></a>
</p>

TinyFused runs supported calls on fused GPU kernels and leaves the rest to your original library. Use it for embeddings, speech recognition, audio generation, vision, translation, forecasting and tabular prediction.

## Get started

[Install from source](docs/from-source.md) · [Supported models](#supported-models) · [Usage guide](docs/getting-started.md)

**Python · NVIDIA CUDA or Apple Metal**

Add one line before your model imports.

```
import tinyfused.auto
```

**Browser · WebGPU**

For a Transformers.js pipeline using `device: 'webgpu'`, change the import.

```js
import { pipeline } from '@tinyfused/transformers'
```

**Node.js**

Keep the imports in your app and start it with the loader.

```bash
node --import tinyfused/auto app.mjs
```

The loader selects installed adapters. Some Node workloads use the original library by default. See [Node and browser setup](packages/tinyfused-js/README.md#setup).

## Try it

**Which return policy answers “Can I get my money back?”** Run the same MiniLM search with and without TinyFused. Compare the answer and median time on your GPU.

1. [Open in Colab](https://colab.research.google.com/github/tinyfused/tinyfused/blob/main/examples/quickstart.ipynb) and select a GPU runtime. You can also [download the notebook](examples/quickstart.ipynb) and choose **File → Upload notebook**.
2. Upload [the source ZIP](https://github.com/tinyfused/tinyfused/archive/refs/heads/main.zip) to **Files** in Colab. Select **Runtime → Run all**.

<details>
<summary>Run MiniLM locally in Python</summary>

[Build from source](docs/from-source.md#python) and install `sentence-transformers` in the same environment. For a release available on PyPI, choose one command instead.

```sh
python -m pip install 'tinyfused[cuda]' sentence-transformers   # NVIDIA on Linux
python -m pip install 'tinyfused[metal]' sentence-transformers  # Apple Silicon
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

Expect `(2, 384)`. On a supported configuration the second line reads `{'accelerated': 1, 'original': 0}`. If you see `None`, the original library handled the call.

</details>

## Supported models

Choose your platform to check model families, library versions and input limits.

- **[NVIDIA CUDA](packages/tinyfused-cuda/README.md)** for Linux and **[Apple Metal](packages/tinyfused-metal/README.md)** for Apple Silicon.
- **[Transformers.js](blocks/transformers-js/README.md)** and **[ONNX Runtime Web](experimental/onnxruntime-web/README.md)** for WebGPU and WASM.
- **[Kokoro](blocks/kokoro-js/README.md)**, **[Parakeet](blocks/parakeet-js/README.md)** and **[Piper](blocks/piper-tts-web/README.md)** for speech in JavaScript.

## Speed

Keep the model loaded for repeated calls. Preparing weights and kernels can make a short script slower. Speed depends on the device, batch size and model. Most kernels use FP16 internally, so outputs may differ from FP32. For example, ResNet-50 on Apple Silicon uses the original library at some input sizes.

In Python, check `model.tinyfused["calls"]` to see which implementation ran. Run `python -m tinyfused doctor` to check your setup. Compare with the original using `TINYFUSED_DISABLE=1 python example.py`. Unset the variable or set `TINYFUSED_DISABLE=0` to enable TinyFused again.

[Precision and fallback](docs/getting-started.md#2-know-when-a-call-is-accelerated) · [Report an issue](https://github.com/tinyfused/tinyfused/issues) · [MIT license](LICENSE)

Pull requests are welcome. Model weights have their own licenses.
