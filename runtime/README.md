# tinyfused-runtime

TinyFused uses this Python package to route model calls, check compatibility and count how often each implementation runs. The runtime has no GPU kernels of its own.

[Install TinyFused](../meta/README.md) with CUDA or Metal to accelerate a model. The installer includes the runtime automatically. For a local build, follow the [source instructions](../docs/from-source.md#python).

## Check which backend ran

Run `python -m tinyfused doctor` to check your environment. After inference, inspect `model.tinyfused["calls"]` on a model with a TinyFused adapter.

| Counter | Meaning |
| --- | --- |
| `accelerated` | TinyFused handled the call. |
| `original` | Your original model library handled the call. |
| `compared` | Both implementations ran and the model returned the original result. |

Set `TINYFUSED_DISABLE=1` before starting Python to use the original library. See [getting started](../docs/getting-started.md) for per-model controls and compatibility checks.

[MIT license](LICENSE)
