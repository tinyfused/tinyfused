# Details of `tinyfused-cuda`

See [installation and supported versions](README.md) for your model library. The [cross-platform guide](../../docs/native-suites.md) covers embeddings, rerankers, Canary, Piper, TabICL, Granite PatchTST and the LiveKit turn detector.

## How it is built

The engines use the CUDA 12 runtime, NVRTC, cuBLASLt, `ctypes` and NumPy. They can run without PyTorch, ONNX Runtime, TensorRT, CTranslate2 or Transformers. Python adapters still import the library they patch. Moonshine loads the original Transformers model before attaching its engine.

- **CUDA libraries.** The package depends on the `nvidia-cuda-runtime-cu12`, `nvidia-cuda-nvrtc-cu12` and `nvidia-cublas-cu12` wheels. Keep them in the same `site-packages` as TinyFused. A `.pth` file pointing to another directory can prevent the loader from finding `libcudart.so.12`, `libnvrtc.so.12` and `libcublasLt.so.12` unless PyTorch already loaded all three. PyTorch 2.5.1 omits `libnvrtc`, so the adapter warns and uses the original library in that setup.
- **Compilation.** NVRTC compiles kernels at run time and caches CUBINs in `~/.cache/tinyfused/tfw/cuda_cache`. You do not need `nvcc`.
- **Weights.** Python and native code both check bounds in the 16 KB page-aligned `.tfw` and `.tfw.json` files.
- **BF12.** The packed format uses 12 bits per weight, 25% less than FP16 before exceptions. It rounds the FP16 mantissa from 10 to 7 bits and retains values with `|w| >= 2.0` in FP16. Phonon and the translation engine preserve every weight. Select `bf12` explicitly or use the standalone Canary and Phonon defaults. Neither `fp16` nor `auto` selects BF12.

## Hardware scope

The minimum compute capability depends on the engine. On an unsupported GPU, `tinyfused.auto` warns and keeps the original implementation.

| Engine | GPU requirement |
|---|---|
| `nemotron_parse`, `qwen35_vlm`, `qwen3_asr`, `vggt`, the `voxcpm2` engine class | Need compute capability 8.0 or newer, so they do not run on a T4. With `tinyfused.auto` the original runs there, no weights are packed, and the warning names the GPU. For `nemotron_parse` this was checked on a T4. The `voxcpm2` hook uses separate kernels, which do run on a T4. |
| `canary`, `chronos2`, `clap`, `florence2`, `idefics3_vlm`, `phonon_tts`, `pyannote_diar`, `text_enc`, `vieneu_tts`, Chronos-Bolt in `ts_forecaster`, Depth Anything in `vit` | Need compute capability 7.5 or newer. `chronos2`, `florence2`, `idefics3_vlm` and Depth Anything were checked on a T4, the refusal of `florence2` on a GTX 1080 Ti (`sm_61`). |
| `acestep` | Needs compute capability 7.0 or newer. |

On a multi-GPU machine, TinyFused checks whether at least one device meets the requirement before packing weights. It checks the selected device again after packing. If you instantiate an engine directly, only the second check runs. An unsupported device then raises an error instead of falling back.

On an RTX 3090, Moonshine Tiny and Base pack the weights on the first call, which can take longer than the original.

## Installation by name

For explicit installation and a per-engine status report, use this in place of `import tinyfused.auto`.
An installed adapter checks each call before routing it.

```python
import tinyfused

result = tinyfused.install()
print(result.status, result.engines)
tinyfused.uninstall()  # idempotent
```

`tinyfused_cuda.install()` and `tinyfused_cuda.uninstall()` let you control this backend directly. Each engine reports one of `installed`, `standalone`, `unsupported: <why>`, `disabled: TINYFUSED_DISABLE`, `skipped: <module> not installed`, or `failed: <error>` (rolled back). TinyFused skips missing model libraries without raising an error.

An engine can report `installed` before your program imports its model library. TinyFused waits for that import and for any classes that the library loads on demand. Check `model.tinyfused["calls"]` to see which implementation handled a request.

To use Parakeet directly, load the engine and choose its decoder precision.

```python
import tinyfused_cuda
from tinyfused_cuda.engines.parakeet import BareCudaParakeet

print(tinyfused_cuda.device_info())
pk = BareCudaParakeet.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", dec_quant="q8")
print(pk.transcribe("speech.flac").text)
```

In a repository checkout, `load_library` warns when a `_libs/` library is older than a native source compiled into it.

## Notes per model

For **DINOv2 Small and ViTPose Plus Small**,
use the usual Transformers API with `import tinyfused.auto` before
`from_pretrained`. DINOv2 Small uses mixed precision. The classic ViTPose
decoder uses FP32 for an FP32 checkpoint. Its default CUDA result still
exceeded the strict heatmap tolerance on L4. Compare heatmaps on representative inputs before relying on numerical equivalence.

For **Qwen3-ASR-0.6B**, add
`import tinyfused.auto` before loading the pinned FP16 model on `cuda:0`.
Use the usual `transcribe(audio, language="English")` call with one clip
and no context. Automatic language detection and custom context stay with
the SDK. Check `model.tinyfused["calls"]` on an attached instance.
`TF_QWEN3_ASR_PACKED=1` keeps a second copy of the decoder's weights in 12 bits
each. The copy takes 0.9 GB of GPU memory
for the 0.6B model and 2.6 GB for the 1.7B one.

The same hook runs the talker of the 1.7B models of Qwen3-TTS from `qwen-tts` 0.1.1
(`Qwen3TTSModel.generate_voice_clone`, `generate_custom_voice` and
`generate_voice_design`) for `top_p=1`, and the decoder of their codec, which turns the
frames into a waveform. A call can have one text, or a list of up to 32 texts if the
weights were loaded in BF16, as the package recommends. The voice encoder stays with the
package. The engine keeps its own weights: 5.8 GB of GPU memory for
`Qwen3-TTS-12Hz-1.7B-Base` in BF16, beside the 4.6 GB of the model. Only that checkpoint
and `generate_voice_clone` were tested.

For **Qwen3.5-0.8B**, add
`import tinyfused.auto` and keep Transformers generation on `cuda:0` with
FP32 weights and torch 2.8.0. The hook handles the gated delta update of
one sequence and one token at a time. Triton compiles it at the first
eligible call, which needs a C compiler. Without one, and for everything
else, the calls stay with Transformers.

For KittenTTS 2 Pico EN, KittenML computes the text features, durations,
pitch and energy, and the engine
decodes them to audio.
Cards with TF32, compute capability 8.0 or higher, first need
`torch.backends.cudnn.allow_tf32 = False` before the model's first call. With PyTorch's default KittenML
decodes there itself, with a warning. It also decodes every part of the
text longer than 512 frames, about 12.8 seconds, at its usual speed.

For **Surya REC2**, add
`import tinyfused.auto` before constructing `RecognitionPredictor` from
Surya 0.11.0. Use the pinned FP16 checkpoint on CUDA 0, one line per
batch and no static cache. Detection and region extraction stay with
the SDK. The comparison covers line recognition with supplied boxes.

For **Moonshine**, the original
model may be in FP32, and on cards from Ampere on Base also in FP16. Tiny in FP16 stays
with Transformers.

For **Silero VAD**,
import `tinyfused.auto` before loading the TorchScript model, with `load_silero_vad` or
with `torch.hub.load`. The weights must be those of silero-vad 5.1.2. Pass one mono
CPU float32 clip at 8 or 16 kHz to `audio_forward` or `get_speech_timestamps`.
Both run on the GPU for clips of up to 60 minutes. Longer clips stay with the SDK.
The SDK handles streaming and ONNX. Check `model.tinyfused["calls"]` on a hooked model to confirm execution.

For pyannote Community-1,
add `import tinyfused.auto` before loading the pipeline. Keep
`Pipeline.from_pretrained` and `pipeline.to(torch.device("cuda"))`.
Use mono 16 kHz audio and the original `pipeline(audio)` call. Inspect
`pipeline.tinyfused["calls"]` for accelerated neural batches. The SDK
retains control of clustering and speaker labels.
A recording in a tensor (`{"waveform": ..., "sample_rate": 16000}`, one channel, FP32) goes
to the card once. A recording in a file, and any call with a `hook`, sends every window
again, as the SDK does.

The speaker network `pyannote/wespeaker-voxceleb-resnet34-LM` is also accelerated when
`Model.from_pretrained` loads it without a pipeline, for example for `Inference`. Its
convolutions run in FP16, in a pipeline too. Embeddings stay
within 3e-3 of FP32 (relative L2 distance), also for masks of a few frames and for silence, where
plain FP16 convolutions are off by up to 2e-2. Clips of less than a second stay in FP32.

The segmentation network of Community-1 is accelerated in the same way when
`Model.from_pretrained` loads it, for `Inference`, `VoiceActivityDetection` or direct calls.
`Inference` switches the model to evaluation mode; before a direct call do that yourself. A model
left on the CPU also runs on `cuda:0`, and its results return to the CPU. Other checkpoints of
this class need 16 kHz mono audio, windows of 10 s and three speakers with at most two at a time,
else they stay on the original. The weights of `pyannote/segmentation-3.0` are gated and were not
tried.

For **Phonon 31M English**, add
`import tinyfused.auto` before loading the model with Transformers 5.27.0.
Use the default voice, one input on `cuda:0` and FP32 model weights.
In inference mode, call `model.generate(**batch, do_sample=False,
return_dict_in_generate=False)` and pass the first result to
`processor.decode`. Check `model.tinyfused["calls"]` on a hooked model.
`device_map` may place the model at load. Name `dtype=torch.float32` too, because
the checkpoint loads in BF16 without it. The checkpoint's own settings sample
at temperature 0.3 and return the SDK's cache, so a call without the two
arguments above stays with Transformers.
On T4 the flow model used native FP16 and Mimi stayed with the SDK.
Structured generation with scores stays with Transformers.

For **VieNeu v3 Turbo**, add
`import tinyfused.auto` before constructing the existing `Vieneu`
application. The tested SDK configuration uses VieNeu 3.8.7,
Transformers 4.56.0, local pinned snapshots, the PyTorch backend on
`cuda:0`, float32 and `VIENEU_FUSED_FRAME=0`. Keep calling `app.infer`.
Check `app.engine.tinyfused["calls"]` on a hooked engine. The T4
comparison covers native MOSS decode with sequential generation in
the SDK. It excludes streaming and fused generation.

For **LoudKit**,
add `import tinyfused.auto` before `loudkit.load` and use the original
`device="cuda"` and `engine.synthesize` calls. LoudKit 0.1.1 uses
`Tokenizer.from_buffer`. The tested version is `tokenizers==0.22.1`.
Version 1.0.0 lacks this method and breaks the stock loader too.

The same hook runs `ChatterboxTTS.generate` of `chatterbox-tts` 0.1.7. On cards before Ampere it
stays with the package, which was faster on a T4. Add
`import tinyfused.auto` before loading the model. A seed gives the random
numbers of the original. The engine computes T3 in FP16, so a long text can
still end at another token than in FP32, as with the original in FP16. Calls
with `top_p` below 1 or without guidance stay with the original. Check
`model.tinyfused["calls"]` to confirm execution.

For **Granite Docling**,
add `import tinyfused.auto` before loading `ibm-granite/granite-docling-258M`.
The call of its model card works, with greedy `generate` on one page or on a
padded batch. The pages of a batch are decoded together. Their caches take extra
GPU memory, 1.2 GB for 32 pages of 1142 tokens with 512 new tokens each. When that
memory is missing, the pages run one after another. A model in BF16 or FP16 gets
the text of the FP32 model, which often differs in some tokens from the original in
BF16. Set `TINYFUSED_DISABLE=idefics3_vlm` before the import to get the BF16 text of
Transformers. Score requests stay with Transformers. Check `model.tinyfused["calls"]`
on a hooked model to confirm execution. Measured with Transformers 5.27.0. Transformers 4.56.0 and 4.57.6 give an FP32 model wrong
image positions, so the text of such a model differs there from the engine's.

For **Florence-2**,
add `import tinyfused.auto` before loading `florence-community/Florence-2-base-ft`.
Use the usual `AutoProcessor` and `generate` on one image with a token
limit. The processor still decodes and parses the output. Check
`model.tinyfused["calls"]` on a hooked model to confirm execution.

T5 and BART generate on the kernels. `generate()` takes a model in FP32 or FP16. The encoder on
its own needs a model in FP16. A whole decoder pass, `model(...)` with decoder tokens, stays with
Transformers, because the original in FP16 can be closer to FP32. mT5 and UMT5 are the exception. Their
kernels compute in FP32 and also take that pass, for a model in FP16 with `use_cache=False`. mBART stays with
Transformers.

For Whisper in Transformers, add `import tinyfused.auto` before loading
`WhisperForConditionalGeneration` or the pipeline
`automatic-speech-recognition`. The kernels write the text of `generate` for a
model in FP16, greedy or with up to five beams, also with
`return_timestamps=True` and for audio of any length. For a model in FP32 they
write a draft. The model reads it in one pass and corrects it, so the tokens are
its own; this covers greedy search without timestamps. Sampling, the thresholds
for a second attempt, `return_token_timestamps` and `condition_on_prev_tokens`
stay with Transformers. Check `model.tinyfused["calls"]` for the actual route.

For **MarianMT**,
add `import tinyfused.auto` before loading `Helsinki-NLP/opus-mt-en-de`.
Keep the model in FP32 evaluation mode and use `model.generate` as usual.
The native decoder uses FP16 weights. Check `model.tinyfused["calls"]`
on a hooked model for the actual route.

For **BiRefNet**,
import `tinyfused.auto` before `session = rembg.new_session("birefnet-general")`.
Keep calling `rembg.remove(image, session=session)`. On a hooked session,
inspect `session.tinyfused["calls"]`. An explicit provider list keeps
the original session. Native execution uses FP16 weights.

For **Chronos-2**,
import `tinyfused.auto` before loading `amazon/chronos-2` with
`device_map="cuda"`, in FP32, FP16 or bfloat16. Keep using `pipeline.predict`
or `pipeline.predict_quantiles`. Inspect `pipeline.tinyfused["calls"]`
on a hooked model. The mixed precision engine checks the live weights
for each forecast step. Chronos handles adapters and changed weights.

For **HTDemucs**,
import `tinyfused.auto` and keep using `demucs.apply.apply_model` with
`get_model("htdemucs")` and stereo float32 audio at 44.1 kHz.
Demucs handles splits and shifts. Inspect `model.tinyfused["calls"]`
to see which forwards ran natively. Each eligible forward checks live
weights, which adds overhead.

For **DeepFilterNet3**,
import `tinyfused.auto` before `df.init_df`. Keep using `df.enhance` with
the original full filter and CPU float32 audio shaped `[channels, samples]`
at 48 kHz. Inspect `model.tinyfused["calls"]` to confirm execution.
The SDK handles attenuation limits and changed weights. Each eligible
call checks the weights, which adds overhead.

For **LAION CLAP**,
import `tinyfused.auto` before loading the fused HTSAT-tiny checkpoint.
The FP16 encoders serve NumPy embeddings. Explicit CPU placement and
tensor outputs keep the SDK path.

For **SAM ViT-B**,
import `tinyfused.auto` before constructing the original `SamPredictor`.
Move the official FP32 model to the active GPU first. Call `set_image` and
`predict` as usual. Check `predictor.tinyfused["calls"]` for actual routing.
The SDK handles boxes, mask refinement and `predict_torch`. The native
encoder uses FP16 projections, so masks can differ near the boundary.
The native engine packs the weights once. Every call compares the packed values
with the live ones, also after a write through `.data`: `set_image` the whole
model, `predict` the prompt encoder, the mask decoder and the image features.
After a change the SDK runs. For this check the adapter keeps a second copy of
the weights on the device, about 358 MiB.

For **GLiNER small v2.1**, import
`tinyfused.auto` before loading the original model. The adapter runs native
FP32 span scoring inside the SDK entity methods. The SDK retains tokenization,
decoding, labels and offsets. Calling the model's full `forward` stays upstream.
Cards before Ampere stay with the SDK, which was faster on a T4.

RF-DETR Nano uses the original Transformers 5.27.0 detector. Add
`import tinyfused.auto` before loading `Roboflow/rf-detr-nano` at revision
`9f201577d9415f0378084748d27e68586e6b3600`. The graph covers the vision
encoder for one 384 × 384 FP32 image on an RTX 3090 at device zero.
It requires PyTorch 2.14.1+cu126, Triton 3.8.0, cuda-bindings 12.9.7 and
the default precision settings. Transformers keeps proposal ordering,
decoding and postprocessing. Check `model.tinyfused["calls"]` after inference.
Other batches and instrumented layers use the SDK. The separate `rfdetr`
package keeps its predictor.

For **Nemotron Parse 2.0**,
add `import tinyfused.auto` before loading the verified local snapshot
with `AutoModel.from_pretrained`. The application must already opt into
the model's Python code. The loader requires `trust_remote_code=True`,
`local_files_only=True` and `use_safetensors=True`. The tested contract
uses FP32 model parameters, one normalized page, the pinned prompt and
greedy generation. The native encoder and decoder use FP16. Inspect
`model.tinyfused["calls"]` to distinguish native generation from
structured output requests that use Transformers. Set
`TINYFUSED_DISABLE=nemotron_parse` before import to disable this hook.
It returned the stock tokens on two synthetic pages on an RTX 3090 and an A10G with
TF32 off. A T4 runs the original.
The margin is thin, so a token can differ on another page.

For **VoxCPM2**, use
`import tinyfused.auto` and the usual `VoxCPM.from_pretrained` with
`device="cuda"` and `optimize=False`. **On an RTX 3090 with default settings
nothing is accelerated**: PyTorch allows TF32 by default, and the hook then
leaves the whole decode to VoxCPM. Set
`torch.backends.cudnn.allow_tf32 = False` in the application to use the native
layers. A Tesla T4 needs no setting. An utterance longer than 10.24 s (256
latent frames) also stays with VoxCPM. During offline
`generate()`, the hook runs the Snake activations and the depthwise and
transposed convolutions of the FP32 48 kHz AudioVAE. The language models,
diffusion and streaming stay with VoxCPM. The hook needs compute capability
7.5 or later. It was compared on an RTX 3090 and a Tesla T4. On another compatible GPU it runs and logs a warning once.

For VGGT, add `import tinyfused.auto` before loading the pinned
`facebook/VGGT-1B` safetensors snapshot with the official SDK at
`a288dd0f14786c93483e45524328726ab7b1b4ce`. Use `model.eval()`
and `torch.inference_mode()` on CUDA with PyTorch 2.14.1+cu126 and Triton 3.8.0.
The hook fuses FP32 rotary embeddings for two 518 × 518 views of
one scene without query points. The SDK still returns all four camera
refinements. Check `model.tinyfused["calls"]` for actual use.
Set `TINYFUSED_DISABLE=vggt` before importing to stay on the SDK path.
The standalone engine requires a separate checkpoint format.

For **Cohere Transcribe 2.0 Nano**,
add `import tinyfused.auto` to a Transformers 5.27.0 application. Keep the
original model and processor and use `apply_transcription_request`.
The verified route uses the pinned BF16 model on CUDA device zero and greedy
generation with an unpadded prompt. Check `model.tinyfused["calls"]`
after generation. Explicit installation still offers the lazy model.

## Known limits

- When an accelerated call fails after it starts, it raises `tinyfused_runtime.TinyfusedError` with the native error as `__cause__`. The original library can retry a call if the device runs out of memory. TinyFused does not replay other failures. Load-time failures fall back to the original before any input is read.
- An older library version than the ones in the [table](README.md#supported-libraries-and-models) keeps stock behavior. A newer one is [compared first](../../docs/getting-started.md#library-versions-that-were-not-tested).
- Calls on one native handle run sequentially. For parallel execution, create one model per thread. Using a handle after `close()` raises `RuntimeError`.
- A wait for the whole device, such as `torch.cuda.synchronize()`, ends a CUDA graph capture of another thread, so that call can fail, and CUDA itself can crash the process when the two meet. Entering `torch.cuda.graph(...)` waits like that too. While other threads may call an engine with a new input shape, wait for a stream instead, for example with `torch.cuda.current_stream().synchronize()`, and record your own graphs before those threads start.
- FP16 kernels also answer for text encoders loaded in FP32. The largest difference was in the pooled vector of ALBERT: on 32 sentences the median was 0.17% and the worst 0.53%, against 0.42% and 1.4% for the original in FP16. `TINYFUSED_DISABLE=text_enc` keeps all text encoders on the original.
- DeBERTa gives other values than the original at padding positions. Its FP16 model runs the original on a Transformers version that was not tested, because the original itself is 4–5% from FP32 in FP16.
- On an RTX PRO 6000 Blackwell, 12 of 5,121 tests of an earlier build missed their accuracy or agreement limit, for example 0.307% against 0.300% for the Whisper large-v3 encoder.
- Multi-speaker Piper voices are refused (no speaker conditioning in the native engine).
- The first call compiles kernels for the GPU and caches them in `TF_CUDA_CACHE_DIR`. On an A10G with an empty cache, Chronos-Bolt Small adds 1.4 s to the first forecast
  of one series, 2.1 s for two and 4.6 s for three or four. Creating RF-DETR takes 5.5 s. The first RF-DETR call in each
  process takes about 0.2 s, and the first VGGT call 0.4 s, also with a filled cache. Make one call of each batch size
  before you serve requests.

## Parakeet TDT with Transformers

Add `import tinyfused.auto` before loading the model. The checked setup uses
Transformers 5.27.0, an unmodified local copy of NVIDIA's
`parakeet-tdt-0.6b-v3` at revision
`541d1f99c6b0c3cd0b11a95167540bb8edefd82b`, and the default FP32 model on
`cuda:0`. Use a mono float32 waveform sampled at 16 kHz.

```python
import tinyfused.auto
from transformers import AutoProcessor, ParakeetForTDT

processor = AutoProcessor.from_pretrained(checkpoint)
model = ParakeetForTDT.from_pretrained(checkpoint).eval().to("cuda:0")
inputs = processor(pcm, sampling_rate=16000, return_tensors="pt").to(model.device)
result = model.generate(**inputs)
print(processor.batch_decode(result.sequences, skip_special_tokens=True))
print(result.durations, model.tinyfused["calls"])
```

The CUDA engine uses FP16 weights and preserves blank steps. Its input is one
clip or a batch of clips of up to 32,768 frames (5 min 27 s), with a Boolean
mask marking the valid prefix of each. Clips of more than 3,000 frames are
computed one after the other. For them the engine takes more memory on the card
and keeps it: 0.9 GB for a clip of 5 min 27 s, and 1.3 GB for one of 240 s and
then one of 300 s, because its buffers double when they grow.
Extra generation options, changed weights and other placements use the original.
The native engine is created on first use. Checkpoint verification, an extra
FP32 weight snapshot and per-call state comparisons cost memory and time.
Allow about 2.4 GB for the snapshot and another 2.4 GB temporarily during
comparison. The Transformers comparison covered two recordings. Standalone Q8 and BF12 use different precision settings.

## Kokoro with KModel

```python
import tinyfused.auto
from kokoro import KModel

model = KModel(repo_id="hexgrad/Kokoro-82M").eval().to("cuda:0")
output = model(phonemes, reference_style, return_output=True)
```

Supply the usual KModel phonemes and voice style. Check the change in
`model.tinyfused["calls"]`. Kokoro 0.9.4 was tested on an RTX 3090 and an A10G.
The hook needs compute capability 7.5 or later. On any other GPU it compares the first
call with the original, and each call that is longer than all before it. The original
answers these calls. If one misses the limits, the model stays with it. If the engine fails in
one, the caller gets the error, and later calls run the original. The SDK route uses the
cuDNN library that PyTorch has already loaded, so nothing else has to be
installed. It needs cuDNN 9, and asks it for the same plans as PyTorch does. PyTorch 2.14.1
from PyPI installs cuDNN 9.24.0. PyTorch for CUDA 12, such as 2.8.0 from PyPI or
2.14.1+cu126 from PyTorch's index, installs cuDNN 9.10.2. With any version but 9.1.0 and
9.10.2 the first calls are compared on every GPU. A CUDA directory in `LD_LIBRARY_PATH` can
replace the version from PyTorch. `torch.backends.cudnn.version()` shows which one is loaded.
Standalone synthesis works without Torch or cuDNN. Unsupported profiles use the
original model. Check the counters again if you change precision, model, speed or style.

## Real-ESRGAN with Spandrel

Install the `tinyfused`, `tinyfused-runtime` and `tinyfused-cuda` wheels from
one commit with Spandrel 0.4.1. Add the first import to your application.

```python
import tinyfused.auto
import torch
from spandrel import ModelLoader

net = ModelLoader(device="cuda").load_from_file("RealESRGAN_x4plus.pth").eval()
with torch.inference_mode():
    output = net(image)
```

Use a single RGB tensor in NCHW format with values in [0, 1] on the model's
device. The live checks retain
a copy of the original FP32 parameters, about 64 MiB for x4plus and 17 MiB
for anime 6B. A changed weight or registered forward hook on these models
uses the original path. Inspect `getattr(net, "tinyfused", {})` for `calls`
and `last_kernel`. Native failures propagate. Call
`tinyfused.uninstall("super_res")` to return the descriptor to Spandrel.

## Buffalo L with InsightFace

For applications using InsightFace 2.2 and onnxruntime-gpu 1.23.2, the
first import activates TinyFused, also with the default options of
InsightFace. Supply your own Buffalo L checkpoint and an aligned BGR image.

```python
import tinyfused.auto
from insightface.model_zoo import get_model

net = get_model("w600k_r50.onnx")
embedding = net.get_feat(aligned_bgr)
print(getattr(net, "tinyfused", {}).get("calls"))
```

The SDK keeps preprocessing and returns raw FP32 vectors of shape
`(1, 512)`. The direct `InsightFace.embed` API retains L2 normalization.
TinyFused checks the checkpoint digest before packing and removes the
temporary pack once the CUDA engine owns the weights.

Only one finite FP32 input of shape `(1, 3, 112, 112)` within `[-1, 1]`
is eligible. ONNX Runtime turns TF32 on by default. The engine computes such a
session in FP32, so its vector can differ from the default ONNX Runtime result. Custom CUDA streams, memory
limits, external allocators and ORT graph capture stay with InsightFace, and a
warning at load names the reason. Batches,
session resets and explicit run options also use ORT. Native failures
propagate without replay. Call `tinyfused.uninstall("insightface")` to
restore the loader and attached sessions. Set `TINYFUSED_DISABLE=arcface`
to opt out.

## Smart Turn v2 with Pipecat

The CUDA hook targets the original deprecated Pipecat v2 analyzer
with `pipecat-ai==1.9.0`, `transformers==4.57.6` and `torch==2.14.1+cu130` in the probes.
Use the [pinned v2 checkpoint](https://huggingface.co/pipecat-ai/smart-turn-v2/tree/3267e96b50db03fe030b9869eb35f849a5eea1fa)
in a local directory. Add the first import to your application.

```python
import tinyfused.auto
from pipecat.audio.turn.smart_turn.local_smart_turn_v2 import LocalSmartTurnAnalyzerV2

analyzer = LocalSmartTurnAnalyzerV2(smart_turn_model_path="checkpoint", sample_rate=16000)
```

Continue using Pipecat's `append_audio`, `analyze_end_of_turn` and `cleanup`.
Pipecat keeps audio preprocessing and the decision threshold. One FP32
waveform on `cuda:0` with a contiguous prefix mask of 400 to 143,360
valid samples is eligible after padding to 16 seconds. Longer prefixes,
other masks, training calls and labels use the original model.
Pipecat pads the clip with zeros. If you call the model yourself with a value
other than zero behind the clip, the result is right, but the engine processes all
16 seconds, which takes about 2.5 times as long for a clip of one second. Check
`getattr(analyzer._turn_model, "tinyfused", None)` for the model's counters.
Call `tinyfused.uninstall("turn_detect")` to restore the loader and model.
The v3 ONNX analyzer has a separate input format and stays unchanged.

On GPUs with compute capability 8.0 or later, the FP32 prefix graph
requires IEEE math for both matrix multiplication and cuDNN convolutions.
The hook checks PyTorch's policy on each call and leaves it unchanged.
TF32 or an unconfirmed setting keeps inference in Pipecat. For example,
on an L4 with default settings, Pipecat handled every clip.

Pipecat defaults to an eight-second buffer. To use the full 16 seconds,
import `SmartTurnParams` from `pipecat.audio.turn.smart_turn.base_smart_turn`
and pass `params=SmartTurnParams(max_duration_secs=16)` to the analyzer.
The hook checks the live weights on each eligible call. This costs about
380 MB for a retained FP32 reference and another 380 MB during comparison.
Weight edits and nested forward hooks route the call back to Pipecat.

## Build

```bash
uv pip install -r native/cuda/requirements.txt   # headers, into the active environment
bash native/cuda/build_all.sh               # all .so files into src/tinyfused_cuda/_libs
bash native/cuda/build_all.sh --only sam    # one engine
uv build packages/tinyfused-cuda            # sdist (carries native/) and Linux wheel
```

Building needs CUDA 12 development files but does not require the NVIDIA driver.
The build records a dependency on `libcuda.so.1` through a temporary, empty link
input. The wheel contains no driver. Loading an engine requires the real driver.
A missing header stops the build. To build without the cuDNN 9 headers, set
`TINYFUSED_CUDA_WITHOUT=cudnn`. Kokoro's `KModel` then runs the original, and
`tf_cuda_core_left_out()` of every library returns `cudnn`. Use this option only for local builds.

The wheel is tagged `manylinux_<glibc>_<arch>` with the build host's own glibc (no auditwheel step), and its libraries keep only `$ORIGIN`-relative RUNPATHs. The sdist builds a wheel outside the repository. On any host other than Linux the wheel contains no native code. In that case, `install()` leaves the original library in control.

## Environment variables

Registered in `tinyfused_runtime.ENV_VARS`:

| Variable | Read | Effect |
|---|---|---|
| `TINYFUSED_DISABLE` | at install | `1`, or comma-separated IDs from the [table](README.md#supported-libraries-and-models) |
| `TINYFUSED_CACHE_DIR` | when a `.tfw` cache is placed | Root of the `.tfw` caches placed by `tfw.default_cache_dir()` |
| `TINYFUSED_CUDA_LIB_DIR` | first library load | Directory of prebuilt `.so` files, searched first |
| `TINYFUSED_NATIVE_DIR` | build only | `native/` tree to build from |
| `TINYFUSED_CUDA_SKIP_BUILD` | build only | `1` reuses prebuilt libraries that are newer than their sources |
| `TINYFUSED_CUDA_WITHOUT` | build only | `cudnn` builds without the cuDNN 9 headers, see above |

Native tuning knobs, read by the C++ core:

| Variable | Default | Effect |
|---|---|---|
| `TF_CUDA_AUTOTUNE` | `0`, for `super_res`, `tabicl`, `ts_forecaster` and `vit` `1` | `1` turns on the matrix product tuner for every engine and `0` turns it off. It times the algorithms of cuBLASLt for the first four input lengths of each product and keeps the choices in `cublaslt_smXX.bin`. Two processes can then choose differently and return different last bits. When off, every shape takes the first algorithm that cuBLASLt proposes. These four engines keep it because one of their inputs took more than 5% longer without it on an A10G: Real-ESRGAN x4plus, a table of 200 rows in TabICL, one series in Chronos-Bolt, and 32 images in CLIP and DINOv2 |
| `TF_CUDA_AUTOTUNE_VERBOSE` | `0` | Print shapes where the autotuner beat the first heuristic by 3% or more |
| `TF_CUDA_CACHE_DIR` | `$TINYFUSED_CACHE_DIR/cuda_cache`, else `${XDG_CACHE_HOME:-~/.cache}/tinyfused/tfw/cuda_cache` | Directory for NVRTC CUBINs and the cuBLASLt cache |
| `TF_FL_FP16_COMP` | `0` | How Florence-2 stores its FP16 decoder weights: `0` = plain FP16, `1` = 14 bits without rounding, `2` = BF12, which rounds and so changes results. `doctor()` does not read this switch |
| `TF_FL_STEP` | `1` | `0` decodes Florence-2 with separate kernels in place of one persistent kernel per step |
| `TF_CUDA_DISABLE_BF12` | `0` | `1` decodes from FP16 where an explicit `bf12` was asked for, in the engines that pack at load (Whisper, Moonshine, Qwen3.5, Qwen3-ASR, Idefics3, Nemotron Parse, Phonon and Canary) |

The switches below lower the precision. All are off, take `1`, and change results. A GPU that lacks the format
ignores the switch. Where the table names a compute capability, it also prints one line.

| Variable | Needs | Effect |
|---|---|---|
| `TF_CUDA_FP8` | 8.9 | FP8 for the FP16 products with static weights whose shape is large enough, in every engine. It also moves the Surya OCR detector from FP32 to FP16 products |
| `TF_CUDA_INT8` | 7.5 | INT8 weights and activations for the same kind of products, where FP8 did not run |
| `TF_CUDA_TF32` | 8.0 | TF32 for FP32 products, except where an engine asks for strict FP32 |
| `TF_PARAKEET_FP8` | 8.9 | FP8 in the Parakeet encoder |
| `TF_WHISPER_FP8_ENC` | 8.9 | FP8 in the Whisper encoder |
| `TF_TEXT_ENC_FP8` | 8.9 | FP8 in the dense products of text encoders without gated MLPs |
| `TF_CLAP_AUDIO_FP8` | | With `TF_CUDA_FP8=1`: FP8 also in the CLAP audio encoder, which stays in FP16 otherwise |
| `TF_SURYA_FP16` | | FP16 weights and inputs with FP32 outputs in the Surya OCR detector |
| `TF_SURYA_TF32` | 8.0 | With `TF_CUDA_TF32=1`: TF32 also in the Surya OCR detector, which stays in strict FP32 otherwise |
| `TF_VLM_Q4` | | Decoder weights in Q4 instead of Q8 in `qwen35_vlm` and `idefics3_vlm`, when Q8 is selected |
| `TF_VLM_Q4_LMHEAD` | | `0` keeps the output projection in Q8 with `TF_VLM_Q4=1` |
