# tinyfused

Add `import tinyfused.auto` before your model library imports. TinyFused routes supported inference calls to GPU kernels and leaves other calls to the original library.

Install the `cuda` extra for NVIDIA GPUs on Linux or `metal` for Apple Silicon. The base package discovers installed backends and controls routing. The kernels come with the backend you choose.

The 0.1 API is experimental.

## Quick start

Choose one command for the MiniLM example, or [install from source](../docs/from-source.md#python) and add Sentence Transformers to the same environment.

```sh
python -m pip install 'tinyfused[metal]' sentence-transformers   # Apple Silicon
python -m pip install 'tinyfused[cuda]' sentence-transformers    # NVIDIA on Linux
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

Expect `(2, 384)`. On a supported configuration, the second line shows `{'accelerated': 1, 'original': 0}`. If you see `None`, the original library handled the call. Run `python -m tinyfused doctor` to check your setup.

If your model library is already installed, omit `sentence-transformers` from the command. The pages for [Metal](../packages/tinyfused-metal/README.md) and [CUDA](../packages/tinyfused-cuda/README.md) list the supported libraries, models and versions.

## What to expect

- Keep the model loaded for repeated calls. Small batches often benefit most. Preparing weights and compiling kernels can slow down short scripts. [Timing tips](../README.md#speed)
- Most kernels compute in FP16 even when the model uses FP32. Outputs may differ. Check accuracy on representative inputs before enabling them in production.
- On a Mac, load rerankers with `dtype=torch.float16` to enable acceleration.
- With some [untested library versions](../docs/getting-started.md#library-versions-that-were-not-tested), the first three calls compare both implementations and return the original result. A match on three calls cannot guarantee agreement on every input.
- `tinyfused.install()` and `tinyfused.uninstall()` affect the whole process. Configure TinyFused once in your application.
- Tested devices include NVIDIA T4, L4, RTX 3090, A100 and RTX PRO 6000 Blackwell, plus Apple M1 and M3 Pro.

## Commands

| Command | What it does |
| --- | --- |
| `python -m tinyfused doctor` | Shows installed backends, model libraries and why an engine is inactive. |
| `python -m tinyfused status` | Lists installed blocks and their active backends. |
| `python -m tinyfused run app.py` | Runs an existing script with TinyFused enabled. |

Set `TINYFUSED_DISABLE=1` to use the original libraries for every call.
