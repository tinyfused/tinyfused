# tinyfused

Add `import tinyfused.auto` before your model library imports. TinyFused routes supported inference calls to GPU kernels and leaves other calls to the original library.

Choose a backend for NVIDIA GPUs on Linux or Apple Silicon. TinyFused loads the matching kernels and tracks which calls use them.

## Quick start

Choose the command for your computer. It also installs the libraries of the example. You can [build from source](../docs/from-source.md#python) instead.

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

Expect `(2, 384)` and `{'accelerated': 1, 'original': 0}` when TinyFused handles the call. `None` means the model ran without a TinyFused adapter. With some other library versions, `compared` means both ran and you received the original result. Run `python -m tinyfused doctor` to check your setup.

For other models, see [Metal](../packages/tinyfused-metal/README.md) or [CUDA](../packages/tinyfused-cuda/README.md) for supported libraries, models and versions.

## What to expect

- Keep the model loaded for repeated calls. Small batches often benefit most. Preparing weights and compiling kernels can slow down short scripts. [Timing tips](../README.md#speed)
- Most kernels compute in FP16 even when the model uses FP32. Outputs may differ. Check accuracy on representative inputs before enabling them in production.
- On a Mac, load rerankers with `dtype=torch.float16` to enable acceleration.
- With some [untested library versions](../docs/getting-started.md#library-versions-that-were-not-tested), the first three calls compare both implementations and return the original result. A match on three calls cannot guarantee agreement on every input.
- `tinyfused.install()` and `tinyfused.uninstall()` affect the whole process. Configure TinyFused once in your application.
- The 0.1.0 packages were tested on an RTX 3090 and an Apple M3 Pro. Earlier builds also ran on NVIDIA T4, L4, A100 and RTX PRO 6000 Blackwell, and on an Apple M1.

## Commands

| Command | What it does |
| --- | --- |
| `python -m tinyfused doctor` | Shows installed backends, model libraries and why an engine is inactive. |
| `python -m tinyfused status` | Lists installed blocks and their active backends. |
| `python -m tinyfused run app.py` | Runs an existing script with TinyFused enabled. |

Set `TINYFUSED_DISABLE=1` to use the original libraries for every call.
