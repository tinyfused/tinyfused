# Changes relative to @huggingface/transformers 4.3.2 and 4.4.0

`@tinyfused/transformers` is a drop-in wrapper around `@huggingface/transformers` 4.3.2 and 4.4.0 (Apache-2.0). It copies no
upstream source file. The original is a peer dependency, imported at run time and re-exported unchanged.

- T5-small shares the original generation loop with WASM and WebGPU
  forwards for both stacks on the verified FP32 export.
- Silero VAD uses WASM for the FP32 AutoModel export with an explicit
  `config: { model_type: 'custom' }`. Absent config goes to the original loader.
  Ordered projections match the selected ORT backend. Unknown ONNX files
  and unsupported SIMD modes route to the SDK. Calling `dispose()` releases the reference to the engine.
- Re-export every public name of the original. `pipeline()` routes a small set of tasks and model ids (Whisper,
  Moonshine, sentence embedders, rerankers, SlimSAM, Florence-2) to tinyfused WebGPU kernels. Every other task, model,
  option or device goes to the original `pipeline()` and returns what it returns.
- Re-implement, without copying code, the behaviour of these upstream parts on the accelerated paths: the Whisper
  log-mel front end (`mel_tables.js` holds numeric tables equal to the original's mel filters and window),
  `SamProcessor` pre- and post-processing (`tf_sam_pre.js`, `tf_sam_post.js`), `RawImage.rgb()` for 4-channel
  images (`rgb_fast.js`), and `DepthEstimationPipeline`'s post-processing: the bilinear resize to the image size, the
  min / max scaling and the uint8 depth image (`depth_post.js`, used by `tf_depth.js`; same values and bytes).
- Add `fl_f16_patch.json`: 1,205 values taken from the fp32 files of `onnx-community/Florence-2-base-ft` (MIT) and
  used in place of their fp16 counterparts (see ATTRIBUTION.md).
- Add optional, documented extras on the returned objects (`.tinyfused = { path, reason }`). Nothing the original
  accepts changes meaning.
- Types: hand-written declarations that re-export the original's types and add the documented extras.

Embedding pipelines honor `strictErrors` on the optional single-sentence WASM path. Previously, a
failed WASM call would retry on WebGPU even in strict mode. The default retry policy is unchanged.
