# Model settings for CUDA and Metal

After [installing a Python backend](from-source.md#python), add
`import tinyfused.auto` before your model imports. Check
`getattr(model, "tinyfused", {}).get("calls")` after inference to see whether
TinyFused or the original library handled the call.

For supported library versions and hardware requirements, see
[CUDA](../packages/tinyfused-cuda/README.md) or
[Metal](../packages/tinyfused-metal/README.md).

## Embeddings with sentence-transformers

At load time the hook compares the weights with files from `cache_folder`,
`SENTENCE_TRANSFORMERS_HOME` or the default cache. It checks the live model
against the packed encoder at load time and before each call. If the model or
call is unsupported, the original library runs. The loading message or
`model.tinyfused["last_fallback_reason"]` identifies the first mismatch.

**On Apple Silicon, load single-score rerankers in FP16.** Pass
`model_kwargs={"dtype": torch.float16}` to `CrossEncoder` or
`dtype=torch.float16` to `AutoModelForSequenceClassification.from_pretrained`.
The FP16 kernel can differ from FP32 by more than 2e-3, so the default FP32
model uses the original library. CUDA has no such restriction.

| Setting | Accelerated | Runs the original |
|---|---|---|
| Model class | `SentenceTransformer`, `CrossEncoder` | Subclasses |
| Modules | `Transformer`, `Pooling`, optional `Normalize` | `Dense`, `Router` and all others, subclasses |
| `pooling_mode` | `mean`, `cls` | `max`, `mean_sqrt_len_tokens`, `weightedmean`, `lasttoken`, several modes together |
| Input of `encode` | A string, list, tuple, NumPy array or `datasets` text column | Pairs, dictionaries, images, audio or empty input |
| `encode` options | `normalize_embeddings`, `truncate_dim`, `batch_size`, `show_progress_bar`, output type, `prompt` and `prompt_name` | a prompt that the pooling leaves out (`include_prompt=False`), other `precision` or `output_value`, a text with the padding token of RoBERTa, XLM-R or MPNet |
| `max_seq_length` | the number of special tokens (often 2) up to the packed length | shorter, longer or `None` |
| Tokenizer | Original vocabulary, right padding and right truncation | Changed token IDs or special tokens, left padding or truncation, missing attention mask |
| Precision | FP32, FP16 and bfloat16 models, including explicit `model_kwargs={"dtype": ...}`. Results retain the library’s output dtype. | Other dtypes, autocast and single-score FP32 `CrossEncoder` on Apple Silicon |
| Options of the constructor | `prompts`, `truncate_dim`, `similarity_fn_name`, `activation_fn`, everything given with its default such as `backend="torch"`, and `dtype`, `device_map`, `attn_implementation` or `low_cpu_mem_usage` in `model_kwargs` | another `backend`, `processor_kwargs`, `config_kwargs`, other entries in `model_kwargs` |
| `CrossEncoder` | heads of BERT, RoBERTa, XLM-R, MPNet, DeBERTa-v2 and ModernBERT with `Sigmoid` or `Identity`, set in the model or for one call | another activation function, heads of ESM, GTE, NomicBERT and others |
| Configuration | the released settings of each family | another `hidden_act`, `is_decoder`, relative positions in BERT, MPNet heads that are not 32 or 64 wide, `config_args` or `model_args` in the saved files |

### Changes after loading

Changes to `max_seq_length`, `truncate_dim` or `model.to(device)` take effect
on the next call. The encoder remains available.

The following changes trigger a warning and route calls to the original library.

- Updating weights with a PyTorch optimizer (including fused optimizers),
  `load_state_dict`, direct parameter writes or new parameters
- Replacing or removing layers, changing `LayerNorm.eps` or enabling training
- Adding forward hooks or replacing `forward` or `preprocess`
- Changing a configuration field such as `is_decoder`
- Changing tokenizer steps, tokens, special tokens or `model_input_names`

Undoing a change such as adding a hook can restore acceleration. For new
weights, save and reload the model.

**Reload after low-level changes to avoid stale results.** The encoder can
miss the following updates. Save and reload the model or disable acceleration
with `TINYFUSED_DISABLE=text_enc`.

- Writes through `weight.data` or a NumPy view of a weight. TinyFused does
  detect PEFT's `merge_and_unload()`.
- Fused PyTorch updates without an optimizer object or on another model
  sharing the same weight storage, as with `load_state_dict(assign=True)`.
- Replacing a private method such as `Pooling._forward_padded` or
  `Transformer._call_processor`.
- Swapping in a vocabulary of the same size in `backend_tokenizer.model`
  or in the `tokenizer.model` of a manually created `BareMetalTextEncoder`
  or `BareCudaTextEncoder`.

Copies and unpickled models use the original library even if they still show
the first model's `active` status and counters. After `model.to("cpu")`,
the old GPU weights remain allocated until the next call.

When a checkpoint lacks `modules.json` and `1_Pooling`, direct encoder calls
return a unit-length CLS vector (the mean for ESM and PLaMo).
Sentence Transformers uses mean pooling in this case.

## Canary 1B v2

Canary needs Transformers 5.27.0 and the `nvidia/canary-1b-v2` snapshot at
`d455706339a6b32e1aa40f82c713a482a0c938e2`. Import `tinyfused.auto` before
loading the model with `from_pretrained` or
`pipeline("automatic-speech-recognition", ...)`. The adapter runs the encoder
and decoder in FP16. It supports greedy decoding or beam search with 2–8 beams
and any of the three `early_stopping` rules. It takes `max_new_tokens` of 1–256, which
the pipeline sets itself, recordings up to 40.96 seconds and prompts of
1–64 tokens. Structured results and other generation options use
Transformers. So does a model loaded with settings other than the
checkpoint's own. Check `model.tinyfused["calls"]` after generation.

## Piper with piper-tts 1.9.0

```python
import tinyfused.auto
from piper_tts import PiperVoice

voice = PiperVoice.load("en_US-lessac-medium.onnx")
chunks = list(voice.synthesize("Hello world."))
```

Keep the voice's JSON file beside the ONNX file. Automatic activation
keeps the original Python voice and ORT session alive. This costs session
memory at load time. Single-speaker, single-output voices can use native
synthesis. Explicit `use_cuda=True`, additional alignment outputs and
replaced sessions stay with Piper. On an accelerated voice, `voice.close()`
releases the native handle. Subsequent requests use the same SDK session.

Explicit engine installation with `lazy_ort=True` retains the separate
low-memory path with a subclass and deferred ORT session.

## TabICL v1 classification

For an application using the [v1 checkpoint](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v1-20250208.ckpt)
and TabICL 2.2.1, add the first import. Keep your existing training
and test arrays and the local checkpoint path.

```python
import tinyfused.auto
from tabicl import TabICLClassifier

model = TabICLClassifier(
    model_path="tabicl-classifier-v1-20250208.ckpt",
    allow_auto_download=False,
    device="mps",  # "cuda:0" on an NVIDIA GPU
    n_estimators=1,
    use_amp=False,
)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
labels = model.predict(X_test)
print(getattr(model, "tinyfused", {}).get("calls"))
```

The SDK fits the estimator and transforms numeric tables. The engine runs
the v1 projections in FP32. With `use_amp="auto"`, all three fitted
stages must have AMP off, which TabICL decides for fewer than 1024 rows and 60
features. A larger table needs `use_amp=False`. CPU, AMP, custom inference
settings, cached keys and values, and masked columns stay with TabICL. All but
the CPU warn once per reason. The v2 checkpoint
selected by default in TabICL 2.2.1 is outside this integration.
Direct calls with existing mixed-precision packs retain their original
format. Use `tinyfused.uninstall("tabicl")` to restore the SDK.

## Granite PatchTST with Transformers

With Transformers 5.27.0, add `import tinyfused.auto` to an existing application.
This example uses the [tested Granite checkpoint](https://huggingface.co/ibm-granite/granite-timeseries-patchtst/tree/7fe295d8bc8fbac8041b60ab351882634165517f)
in a local directory named `checkpoint`.

```python
import tinyfused.auto
import torch
from transformers import PatchTSTForPrediction

model = PatchTSTForPrediction.from_pretrained("checkpoint").eval().to("mps")  # or "cuda:0"
values = torch.zeros(8, 512, 7, device=model.device)
with torch.inference_mode():
    forecast = model(past_values=values).prediction_outputs
print(forecast.shape, getattr(model, "tinyfused", {}).get("calls"))
```

Replace the zeros with finite FP32 observations. Each window contains 512
samples across seven channels and returns 96 forecasts per channel.
On a Mac a call with fewer than eight windows runs the original, which is faster there.
A binary `past_observed_mask` must match the input shape and device.
The first eligible prediction opens the FP32 engine. CPU calls, nonfinite
inputs, changed weights and requests for hidden states use Transformers.
The adapter compares model state on each eligible call. Its overhead
remains unmeasured. Use `tinyfused.uninstall("ts_forecaster")` to restore
the original methods.

## LiveKit turn detector

No hook replaces the LiveKit turn detector. You pack its folder yourself with
`pack_turn_detect_weights(folder, "turn.tfw", variant="livekit")` from
`tinyfused_metal.packers.turn_detect` or `tinyfused_cuda.packers.turn_detect` and open the file with `TurnDetector`.

Use the original LiveKit checkpoint files. If you saved a checkpoint again with
Transformers 5, rebuild its pack before inference. Packs created with older
packers can return incorrect probabilities without warning.
The pack has no version field, so the engine cannot detect this case.
The settings for `v0.2.0-intl` remain unverified.

## Qwen3.5 checkpoints with an output head of their own

The `qwen35_vlm` engine computes the logits with the token embedding. Larger models,
such as Qwen3.5-9B, have a separate `lm_head.weight`. The packer rejects them
even if `config.json` indicates tied weights. Avoid existing packs of these
models because they can silently produce logits from the wrong head.
OvisOCR3, MiniCPM-OCR-1.0 and surya-ocr-2.5 have no separate head.
