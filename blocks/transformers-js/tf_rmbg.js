// SPDX-License-Identifier: MIT
// tf_rmbg.js — background removal (RMBG-1.4, IS-Net) for @tinyfused/transformers, with transformers.js 4.3.2's
// interface: pipeline('background-removal' | 'image-segmentation') (transformers.js's own BackgroundRemovalPipeline /
// ImageSegmentationPipeline around the accelerated model: its processor, its resize to the image size, its alpha
// mask), AutoModel (the model card's usage) and AutoModelForImageSegmentation:
//   const remover = await pipeline('background-removal', 'briaai/RMBG-1.4', { device: 'webgpu' });
//   const [cutout] = await remover(url);                                           // RawImage with the alpha mask
//   const model = await AutoModel.from_pretrained('briaai/RMBG-1.4', { device: 'webgpu', config: { model_type: 'custom' } });
//   const { output } = await model({ input: pixel_values });                       // Tensor float32 [1, 1, 1024, 1024]
// tinyfused code; transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// Accelerated: the ids in RMBG_MODELS, device 'webgpu', dtype unset | auto | fp32 | fp16 (the file the original would
// load: onnx/model.onnx → f32 kernels, every conv an exact implicit GEMM; onnx/model_fp16.onnx → f16 storage with
// Winograd F(4×4, 3×3) for the dilation-1 convs, rmbg_gpu.js), revision unset | 'main' → the graph parsed from that
// same file (rmbg_graph.js: every node the output needs checked and compiled), ONE CommandBatch per forward. Per call:
// `input` (or `pixel_values`) float32 [1, 3, 1024, 1024] — the export's fixed input → { output } float32
// [1, 1, 1024, 1024] (post-sigmoid), the original's name, dims and Tensor class. Everything else (batch > 1, another
// size) → the original model, loaded lazily on the first call that needs it; a load that falls back is the original
// pipeline / model, whole. `.tinyfused` says what ran and why; { tinyfused: { accelerate: false } } forces the
// original.
// transformers.js 4.3.2 itself loads this repo through AutoModel only (as a PreTrainedModel: input 'input', output
// 'output'); its AutoModelForImageSegmentation and both pipelines throw "Unsupported model type
// SegformerForSemanticSegmentation" (the config's model_type is in none of their mappings; checked against 4.3.2).
// Accelerated, they work: the per-call fallback of every accelerated object is the original AutoModel (the same
// onnx/model*.onnx), and a load that falls back is the original class / pipeline — which throws as it always did.
// The accelerated model's `config` is the original's: the user's `config` option when one is given (as
// AutoConfig.from_pretrained(id, options) returns it), else the repo's config.json. Graphs with more than one output are
// declined (rmbg_graph.js).
// Not accelerated: briaai/RMBG-2.0 (BiRefNet, Swin backbone), Xenova/modnet, onnx-community/BiRefNet_lite.
import * as T from '@huggingface/transformers';
import { announce, setStatus, fallbackStatus, tfOptions } from './tf_status.js';
import { pixelInput } from './stock_load.js';
import { loadVision, visionModel, visionReasons } from './tf_vit.js';

export const RMBG_MODELS = {
  'briaai/RMBG-1.4': { size: 1024 },
};

async function rmbgEngine(bytes, device, precision, config, external) {
  const [{ readModel }, { compileRmbg }, { RmbgGpu }] = await Promise.all([import('./onnx_graph.js'), import('./rmbg_graph.js'), import('./rmbg_gpu.js')]);
  const R = compileRmbg(readModel(bytes, { external }));
  return new RmbgGpu(device, R, { precision });
}

/** `input` (the export's input name; the pipeline passes it next to pixel_values) → { data, B, H, W } or { reason }. */
function rmbgInput(inputs, name) {
  if (!inputs || typeof inputs !== 'object') return { reason: 'inputs is not an object' };
  const X = inputs[name] ?? inputs.pixel_values;
  const p = pixelInput({ pixel_values: X }, 3);
  return p.reason ? { reason: p.reason.replace('pixel_values', name) } : p;
}

/** The accelerated model for (id, options), or { reasons, opts } for the original. */
async function prepare(id, options, Original) {
  const { tinyfused, opts } = tfOptions(options);
  const reasons = visionReasons(id, opts, tinyfused, RMBG_MODELS, { config: true });   // the model card passes config: { model_type: 'custom' }
  const loaded = await loadVision(id, opts, reasons, rmbgEngine);
  if (!loaded) return { opts, reasons };
  const R = loaded.engine.R, size = RMBG_MODELS[id].size;
  const model = visionModel(loaded, {
    tinyfused, name: id,
    loadOriginal: () => Original.from_pretrained(id, opts),
    mainInput: R.input,
    parse: (inputs) => rmbgInput(inputs, R.input),
    check: ({ B, H, W }) => (B !== 1 ? `batch ${B} (accelerated: 1)` : H !== size || W !== size ? `input ${H}×${W} (the export's input is fixed at ${size} × ${size})` : null),
    run: async ({ data, H, W }) => {
      const r = await loaded.engine.forward(data, H, W);
      return { [R.output]: new T.Tensor('float32', r.output, [1, 1, H, W]) };
    },
  });
  // what transformers.js's segmentation pipelines read from the model (they map pixel_values to the single input)
  model.sessions = { model: { inputNames: [R.input], outputNames: [R.output] } };
  return { opts, model };
}
async function load(what, id, options, Original) {
  const { opts, reasons, model } = await prepare(id, options, T.AutoModel);
  if (model) { announce(what, id, true); return model; }
  announce(what, id, false, reasons);
  const m = await Original.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m;
}
export class AutoModel {
  static from_pretrained(id, options = {}) { return load('AutoModel', id, options, T.AutoModel); }
}
export class AutoModelForImageSegmentation {
  static from_pretrained(id, options = {}) { return load('AutoModelForImageSegmentation', id, options, T.AutoModelForImageSegmentation); }
}

const PIPELINES = { 'background-removal': 'BackgroundRemovalPipeline', 'image-segmentation': 'ImageSegmentationPipeline' };
/** pipeline('background-removal' | 'image-segmentation', id, options): transformers.js's own pipeline class around
 *  the accelerated model (checked against 4.3.2's classes); a load that falls back is the original pipeline. */
export async function segmentationPipeline(task, id, options = {}) {
  const { opts, reasons, model } = await prepare(id, options, T.AutoModel);
  if (!model) { announce(task, id, false, reasons); const p = await T.pipeline(task, id, opts); setStatus(p, fallbackStatus(reasons)); return p; }
  let processor;
  try { processor = await T.AutoProcessor.from_pretrained(id, opts); }
  catch (e) { await model.dispose(); throw e; }
  announce(task, id, true);
  const p = new T[PIPELINES[task]]({ task, model, processor });
  setStatus(p, () => model.tinyfused);
  return p;
}
