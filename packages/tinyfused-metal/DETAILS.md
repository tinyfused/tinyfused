# Details of `tinyfused-metal`

See [installation and supported versions](README.md) for your model library. The [cross-platform guide](../../docs/native-suites.md) covers embeddings, rerankers, Canary, Piper, TabICL, Granite PatchTST and the LiveKit turn detector.

## How it is built

The engines use `Metal.framework`, `MetalPerformanceShaders.framework`, `Foundation.framework`, `ctypes` and NumPy. They can run without PyTorch, MLX, ONNX Runtime or Core ML. Python adapters still import the library they patch.

- **Weights.** The engine maps 16 KB page-aligned `.tfw` and `.tfw.json` files into unified GPU memory using `mmap` and `newBufferWithBytesNoCopy`. Python and native code both check manifest bounds.
- **Shaders.** The runtime compiles shaders for Metal 4 on macOS 26+ and Metal 3 on macOS 13–15. It caches the `MTLBinaryArchive` under `~/.cache/tinyfused/metal_cache`. BF16 paths require `MTLGPUFamilyApple9`.
- **BF12.** 12-bit weights (1 sign + 4 exponent + 7 mantissa bits) with a list of escapes that keep their FP16 value. 25% smaller than FP16. An explicit `bf12` rounds the mantissa from 10 to 7 bits and keeps only `|w| >= 2.0` as escapes. Under `fp16` and `auto` the Whisper, Cohere ASR v2 and Florence-2 decoders, and `auto` in the Qwen3.5 engine, use BF12 only for a matrix that loses no FP16 bit: every weight that would be rounded is an escape, and a matrix with more than 4,096 of them runs in FP16. In practice only checkpoints stored in BF16 have such matrices. `bf12_stats()` of those engines and `info()` of the Qwen3.5 engine report how many matrices they packed.
- **60 Hz UI pacing:** bounded command-buffer pacing (`lpc`) for apps that render UI on the same GPU.

## Hardware scope

The wheel targets Apple Silicon on macOS 13 or later (`macosx_13_0_arm64`). The 0.1.0 wheel was tested on an M3 Pro. Earlier builds also ran on an M1. M2, M4 and macOS 13–15 are untested. The [source build](#build) requires the macOS 26 SDK or newer.

- For rerankers, [load the model in FP16](../../docs/native-suites.md#embeddings-with-sentence-transformers). FP32 rerankers use the original library.
- DistilBERT, DistilRoBERTa and other text encoders with up to 6 layers and a width of 768 or more use the original library for short calls: up to 128 tokens in the whole batch in FP32, up to 8 in FP16. PyTorch is faster there.
- The **Kokoro adapter** accelerates only the decoder. The decoder uses FP32 and the preceding LSTM retains half-precision weights. The standalone half-precision configuration failed the MPS audio comparison.

## Installation by name

For explicit installation and a per-engine status report, use this in place of `import tinyfused.auto`.
An installed adapter checks each call before routing it.

```python
import tinyfused

result = tinyfused.install()
print(result.status, result.engines)
tinyfused.uninstall()  # idempotent
```

ZONOS3 is opt-in. The decoder exceeded the error limits on 3 of 10 clips. To enable it, call `tinyfused.install("zonos3")`. Automatic activation, `install()` without arguments and category selection leave it to the original library.

A name can stand next to a category, as in `tinyfused.install(["tts", "zonos3"])`,
and counts until `uninstall()`.

`tinyfused_metal.install()` and `tinyfused_metal.uninstall()` let you control this backend directly. Each engine reports one of `installed`, `standalone` (direct library API), `unsupported: <reason>` (stock upstream execution), `disabled: TINYFUSED_DISABLE`, `skipped: <module> not installed`, `skipped: explicit install only: ...` (not named), or `failed: <error>` (rolled back). TinyFused skips missing model libraries without raising an error.

An engine can report `installed` before your program imports its model library. TinyFused waits for that import and for any classes that the library loads on demand. Check `model.tinyfused["calls"]` to see which implementation handled a request.

You can also load the native libraries directly.

```python
import tinyfused_metal

print(tinyfused_metal.device_info())
lib = tinyfused_metal.load_library("whisper")  # ctypes.CDLL
```

In a repository checkout, `load_library` warns when a `_libs/` library is older than a native source compiled into it.

## Notes per model

For **Cohere Transcribe 2.0 Nano**,
add `import tinyfused.auto` to a Transformers 5.27.0 application. Keep the
original model and processor and use `apply_transcription_request`.
The verified route uses the pinned BF16 model on MPS and greedy
generation with an unpadded prompt. Check `model.tinyfused["calls"]`
after generation. Explicit installation still offers the lazy model.

For ViTPose Plus Small, add `import tinyfused.auto` before loading the model.
Keep the usual Transformers processor and call the model in inference mode.
Use FP32 crops of shape `[B, 3, 256, 192]` and a `dataset_index` tensor of shape
`[B]` on the same device. FP32 Metal models run one crop at a time for both
decoders. The batched simple decoder stores projections in FP16 and
remains available for models loaded in FP16.
Mixed experts, changes to the loaded dtype and requests for hidden states
use Transformers.
Check `model.tinyfused["calls"]` to see which path ran.

For **Qwen3.5-0.8B**, add
`import tinyfused.auto` and keep Transformers generation on an Apple M1 or later
with FP32 weights on `mps`. The hook handles the single-token gated delta update
for one sequence. The processor, prefill and token selection stay with
Transformers.

For **VoxCPM2**, use
`import tinyfused.auto` and the usual `VoxCPM.from_pretrained` with
`device="mps"` and `optimize=False`. The comparison used Transformers
4.57.6 on M3 Pro. The hook takes an Apple M1 or later.
During offline `generate()`, the hook runs eligible
FP32 Snake activations, depthwise convolutions and upsampling in the
48 kHz AudioVAE. Streaming and utterances longer than 10.24 s
(256 latent frames) stay with VoxCPM.

For **Qwen3-ASR-0.6B**, add
`import tinyfused.auto` before loading the pinned FP16 model on `mps`.
Use the usual `transcribe(audio, language="English")` call with one clip
and no context. Automatic language detection and custom context stay with
the SDK. Check `model.tinyfused["calls"]` on an attached instance.

For **Moonshine**, the original
model may be in FP32, and Base also in FP16. Tiny in FP16 stays with Transformers.

T5 and BART generate greedily on the kernels. `generate()` takes a model in FP32 or FP16. The encoder
on its own needs a model in FP16. A whole decoder pass, `model(...)` with decoder tokens, stays with
Transformers, because the original in FP16 can be closer to FP32. UMT5 for generation and mBART stay with
Transformers too. Beam search stays with Transformers, also
the four beams that `facebook/bart-large-cnn` uses unless you pass `num_beams=1`.

For **Silero VAD**,
import `tinyfused.auto` before loading the TorchScript model, with `load_silero_vad` or
with `torch.hub.load`. The weights must be those of silero-vad 5.1.2. Pass one mono
CPU float32 clip at 8 or 16 kHz to `audio_forward` or `get_speech_timestamps`.
Both run on the GPU for clips of up to 20 seconds. Longer clips stay with the SDK.
The SDK handles streaming and ONNX. Check `model.tinyfused["calls"]` on a hooked model to confirm execution.

For pyannote Community-1,
add `import tinyfused.auto` before loading the pipeline. Keep
`Pipeline.from_pretrained` and `pipeline.to(torch.device("mps"))`.
Use mono 16 kHz audio and the original `pipeline(audio)` call. Inspect
`pipeline.tinyfused["calls"]` for accelerated neural batches. The SDK
retains control of clustering and speaker labels. On an M1 (torch 2.13) the
whole call takes 2.2 times less than with `torch.compile` for both networks,
for recordings of 30 and 60 seconds.

For **LoudKit**,
add `import tinyfused.auto` before `loudkit.load` and use the original
`device="mps"` and `engine.synthesize` calls. LoudKit 0.1.1 uses
`Tokenizer.from_buffer`. The tested version is `tokenizers==0.22.1`.
Version 1.0.0 lacks this method and breaks the stock loader too.

For **Granite Docling**,
add `import tinyfused.auto` before loading `ibm-granite/granite-docling-258M`.
The call of its model card works, with greedy `generate`. A padded batch of
pages runs one page after the other, so it saves no time over single calls. A
model in BF16 or FP16 gets the text of the FP32 model, which often differs in
some tokens from the original in BF16. Set `TINYFUSED_DISABLE=idefics3_vlm`
before the import to get the BF16 text of Transformers. Requests for scores
stay with Transformers. Check `model.tinyfused["calls"]` on a hooked
model to confirm execution. Measured with
Transformers 5.27.0. Transformers 4.56.0 and 4.57.6 give an FP32 model wrong
image positions, so the text of such a model differs there from the engine's.

For **Florence-2**,
add `import tinyfused.auto` before loading `florence-community/Florence-2-base-ft`.
Use the usual `AutoProcessor` and `generate` on one image with a token
limit. The processor still decodes and parses the output. Check
`model.tinyfused["calls"]` on a hooked model to confirm execution.

For Whisper in Transformers, add `import tinyfused.auto` before loading
`WhisperForConditionalGeneration` or the pipeline
`automatic-speech-recognition`. The kernels write the text of a greedy
`generate` without timestamps. For a model in FP32 this is a draft: the model
reads it in one pass and corrects it, so the tokens are its own. The pipeline
searches with five beams unless you pass `generate_kwargs={"num_beams": 1}`, and
beam search stays with Transformers, as do timestamps and sampling. Check
`model.tinyfused["calls"]` for the actual route.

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
`device_map="mps"`, in FP32, FP16 or bfloat16. Keep using `pipeline.predict`
or `pipeline.predict_quantiles`. Inspect `pipeline.tinyfused["calls"]`
on a hooked model. The mixed precision engine checks the live weights
for each forecast step. Chronos handles adapters and changed weights.

For **HTDemucs**,
import `tinyfused.auto` and keep using `demucs.apply.apply_model` with
`get_model("htdemucs")` and stereo float32 audio at 44.1 kHz.
Demucs handles splits and shifts. Inspect `model.tinyfused["calls"]`
to see which forwards ran natively. Each eligible forward checks live
weights, which adds overhead.
The engine computes the outer level of the released layout in FP32, so
quiet stems stay accurate. A custom model with another outer layout keeps
that level in FP16, for example one with a norm in its first level
(`norm_starts` 0). Its quiet stems are less accurate.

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

For RF-DETR Nano, add `import tinyfused.auto` before loading
`Roboflow/rf-detr-nano` at revision `9f201577d9415f0378084748d27e68586e6b3600`.
Use Transformers 5.27.0 and PyTorch 2.8.0 on an Apple M1 or later. In inference mode the
adapter fuses 24 scale and residual additions in the vision encoder for
one 384 × 384 FP32 image on MPS. Transformers retains the detector and
postprocessing. The separate `rfdetr` Python package stays unchanged.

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
The M3 Pro comparison covers one invoice and one manifest. The margin is thin, so
a token can differ on another page.

For VGGT, add `import tinyfused.auto` before loading the pinned
`facebook/VGGT-1B` safetensors snapshot with the official SDK at
`a288dd0f14786c93483e45524328726ab7b1b4ce`. Use `model.eval()`
and `torch.inference_mode()` on MPS with PyTorch 2.8.0.
The hook fuses FP32 rotary embeddings for two 518 × 518 views of
one scene without query points. The SDK still returns all four camera
refinements. Check `model.tinyfused["calls"]` for actual use.
Set `TINYFUSED_DISABLE=vggt` before importing to stay on the SDK path.
The standalone engine requires a separate checkpoint format.

## Known limits

- When an accelerated call fails after it starts, it raises `tinyfused_runtime.TinyfusedError` with the native error as `__cause__`. The original library can retry a call if the device runs out of memory. TinyFused does not replay other failures. Load-time failures fall back to the original before any input is read.
- An older library version than the ones in the [table](README.md#supported-libraries-and-models) keeps stock behavior. A newer one is [compared first](../../docs/getting-started.md#library-versions-that-were-not-tested).
- Calls on one native handle run sequentially. For parallel execution, create one model per thread. Using a handle after `close()` raises `RuntimeError`.
- Multi-speaker Piper voices are refused by the bare engine (no speaker conditioning) and served by ONNX Runtime.

## Parakeet with parakeet-mlx

```python
import tinyfused.auto
from parakeet_mlx import from_pretrained

model = from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")
print(model.transcribe("speech.wav").text)
```

With parakeet-mlx 0.8.0 and FFmpeg installed, automatic activation retains
the original model and its parameters. A default call on a supported TDT
model can use the native Metal encoder and FP16 decoder. Inspect
`model.tinyfused["calls"]` and `model.tinyfused["effective_decoder_precision"]`
after a native call. Custom transcription options, chunking, streaming
and explicit dtypes remain with the SDK.

Automatic activation keeps both SDK and packed native weights in memory. For deferred loading and lower memory use, install the engine explicitly with `lazy_mlx=True`.

## Smart Turn v2 with Pipecat

The Metal hook targets the original deprecated Pipecat v2 analyzer
with `pipecat-ai==1.9.0`, `transformers==4.57.6` and `torch==2.8.0`.
Use the [pinned v2 checkpoint](https://huggingface.co/pipecat-ai/smart-turn-v2/tree/3267e96b50db03fe030b9869eb35f849a5eea1fa)
in a local directory. Add the first import to your application.

```python
import tinyfused.auto
from pipecat.audio.turn.smart_turn.local_smart_turn_v2 import LocalSmartTurnAnalyzerV2

analyzer = LocalSmartTurnAnalyzerV2(
    smart_turn_model_path="checkpoint", sample_rate=16000
)
```

Continue using Pipecat's `append_audio`, `analyze_end_of_turn` and `cleanup`.
Pipecat keeps audio preprocessing and the decision threshold. One FP32
MPS waveform with a contiguous prefix mask of 400 to 256,000 valid
samples is eligible after padding to 16 seconds. Other masks, training
calls and labels use the original model. Check
`getattr(analyzer._turn_model, "tinyfused", None)` for the model's counters.
Call `tinyfused.uninstall("turn_detect")` to restore the loader and model.
The v3 ONNX analyzer has a separate input format and stays unchanged.

Pipecat defaults to an eight-second buffer. To use the full 16 seconds,
import `SmartTurnParams` from `pipecat.audio.turn.smart_turn.base_smart_turn`
and pass `params=SmartTurnParams(max_duration_secs=16)` to the analyzer.
The hook checks the live weights on each eligible call. This costs about
380 MB for a retained FP32 reference and another 380 MB during comparison.
Weight edits and nested forward hooks route the call back to Pipecat.

## DINOv2 Small with Transformers

Install the local `tinyfused`, `tinyfused-runtime` and `tinyfused-metal` wheels
alongside Transformers 5.27.0 and PyTorch. For an existing application, add
`import tinyfused.auto` before loading the model. Here `image` is a PIL RGB
image and `checkpoint` is the [local DINOv2 Small directory](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056).

```python
import torch
import tinyfused.auto
from transformers import AutoImageProcessor, Dinov2Model

processor = AutoImageProcessor.from_pretrained(checkpoint)
model = Dinov2Model.from_pretrained(checkpoint).eval().to("mps")
inputs = processor(images=image, return_tensors="pt").to("mps")
with torch.inference_mode():
    output = model(**inputs)
```

On M3 Pro the FP32 hook ran full token extraction for 224 × 224 images
with batches of one, two and three. Check `getattr(model, "tinyfused", None)`
for precision and call counters. SwiGLU models, hidden-state requests and
changes in input precision after loading use Transformers. Call
`tinyfused.uninstall("vit")` to restore the original methods. The FP32 path has no verified speedup.

## Buffalo L with InsightFace

With InsightFace 2.2, onnxruntime 1.32.0 and the local Metal wheels on
an Apple M1 or later, add `import tinyfused.auto` to an application already using the
Core ML MLProgram provider on CPU and GPU.

```python
import tinyfused.auto
from insightface.model_zoo import get_model

options = dict(
    ModelFormat="MLProgram",
    MLComputeUnits="CPUAndGPU",
    AllowLowPrecisionAccumulationOnGPU="0",
)
net = get_model(
    "w600k_r50.onnx",
    providers=[("CoreMLExecutionProvider", options), "CPUExecutionProvider"],
)
embedding = net.get_feat(aligned_bgr)
print(getattr(net, "tinyfused", {}).get("calls"))
```

Supply your own Buffalo L checkpoint and aligned image. InsightFace handles
preprocessing. A single FP32 blob of shape `(1, 3, 112, 112)` within
`[-1, 1]` runs the full recognition network on Metal. The SDK returns
its usual raw `(1, 512)` FP32 array. The separate `InsightFace.embed`
API still normalizes its result. The SDK route does no face detection.

Default Core ML NeuralNetwork sessions, other model revisions, custom
session options and CPU-only providers keep the original implementation. For
a Core ML session a warning at load names the reason.
The default NeuralNetwork provider and FP32 MLProgram produced different
embeddings in our tests. Changing providers can change your results.
A batch or provider reset uses the original session. Native failures
propagate without replay. Call `tinyfused.uninstall("insightface")` to
restore the loader and attached sessions.

## Real-ESRGAN with Spandrel

Install the local `tinyfused`, `tinyfused-runtime` and `tinyfused-metal`
wheels with Spandrel 0.4.1, torch 2.8.0 and torchvision 0.23.0.
Add one import to a Spandrel application.

```python
import tinyfused.auto
import torch
from spandrel import ModelLoader

net = ModelLoader(device="mps").load_from_file("RealESRGAN_x4plus_anime_6B.pth").eval()
with torch.inference_mode():
    output = net(image)
```

For SR80, pass one MPS float32 RGB tensor of shape `(1, 3, 256, 256)`
in [0, 1] with the released x4plus anime 6B checkpoint. The output is
`(1, 3, 1024, 1024)`. Spandrel owns padding, cropping and clamping.
The plan requires Metal 4 and F(4,3) Winograd. It uses FP16 weights
and transforms with FP32 matrix accumulation. The integration checks
the live model and weights on each call, including storage alias edits.
It keeps an independent FP32 weight snapshot (about 17 MiB) and compares
values on the caller’s device. Include the cost of this check when timing your application.

The same import
works with `RealESRGAN_x4plus.pth` (23 blocks). That model uses the general
engine and retains about 64 MiB for the FP32 reference. Use matching versions of the runtime, backend and `tinyfused` packages.

Inspect `getattr(net, "tinyfused", {})`. Its `calls` counters distinguish
accelerated and original dispatches. `last_kernel` identifies the last
successful native operation. Other supported sizes and devices without
Metal 4 use the general Metal engine. Unsupported inputs and changes to either
verified model stay with Spandrel. Native failures propagate without replay.
Call `tinyfused.uninstall("super_res")` to return the descriptor to Spandrel.

## Surya OCR 0.11.0

Add `import tinyfused.auto` before constructing your usual
`surya.recognition.RecognitionPredictor`. The verified REC2 setup
uses Torch 2.8.0, Transformers 4.45.2 and the pinned
`vikp/surya_rec2` checkpoint in FP16 on MPS. Use one English tag
per line and `recognition_batch_size=1` for multiple lines.

The SDK still handles detection, cropping, decoding tokens to text and
building the page result. The Metal engine handles line recognition
when the device passes the attention layout check. Other prompt layouts
stay with the SDK. Check `predictor.tinyfused["calls"]` on an attached
predictor to see which route handled a call.

## Build

```bash
./native/metal/build_all.sh                 # all dylibs into src/tinyfused_metal/_libs
./native/metal/build_all.sh --only whisper  # one engine
uv build packages/tinyfused-metal           # sdist (carries native/) and macOS arm64 wheel
```

Building needs the macOS SDK 26 or newer, from Xcode or its command line tools. An older SDK stops the build, because the compiler would drop the code for macOS 26. For local work, `TINYFUSED_METAL_WITHOUT=macos26` accepts the older SDK. The linker records the SDK in every library. Use this option only for local builds.

The sdist builds a wheel outside the repository. On any host other than Apple Silicon macOS the wheel contains no native code. In that case, `install()` leaves the original library in control.

Every engine's packer runs as a module, for example `python -m tinyfused_metal.packers.whisper --help`.

## Environment variables

Registered in `tinyfused_runtime.ENV_VARS`:

| Variable | Read | Effect |
|---|---|---|
| `TINYFUSED_DISABLE` | at install | `1`, or comma-separated IDs from the [table](README.md#supported-libraries-and-models) |
| `TINYFUSED_CACHE_DIR` | when a `.tfw` cache is placed | Root of the `.tfw` caches placed by `tfw.default_cache_dir()` |
| `TINYFUSED_METAL_LIB_DIR` | first library load | Directory of prebuilt dylibs, searched first |
| `TINYFUSED_NATIVE_DIR` | build only | `native/` tree to build from |
| `TINYFUSED_METAL_SKIP_BUILD` | build only | `1` reuses prebuilt dylibs that are newer than their sources |
| `TINYFUSED_METAL_WITHOUT` | build only | `macos26` accepts an SDK older than macOS 26, see [Build](#build) |
