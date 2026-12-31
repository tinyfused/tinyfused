// tf_depth.js — Depth Anything V2 for @tinyfused/transformers: a drop-in AutoModelForDepthEstimation and
// pipeline('depth-estimation') with transformers.js 4.3.2's interface:
//   const depth = await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', { device: 'webgpu' });
//   const { predicted_depth, depth: image } = await depth(url);
//   const model = await AutoModelForDepthEstimation.from_pretrained(id, { device: 'webgpu' });
//   const { predicted_depth } = await model(await processor(image));   // Tensor float32 [B, H, W]
// SPDX-License-Identifier: MIT
// (tinyfused code); transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// Accelerated: the ids in DEPTH_MODELS with the options tf_vit.js accepts (device 'webgpu', dtype unset | auto | fp32 |
// fp16 → the original's own onnx/model.onnx or onnx/model_fp16.onnx, read from its cache) → dpt_gpu.js: the DINOv2
// backbone with its four taps and the DPT head (dpt_weights.js, every node checked) in ONE CommandBatch per forward.
// Per call: pixel_values float32 [B, 3, H, W], H and W multiples of the patch size (the processor's
// ensure_multiple_of 14) → { predicted_depth } [B, H, W] as the original returns it. The pipeline is transformers.js's
// own DepthEstimationPipeline around the accelerated model (its processor) with its post-processing done by
// depth_post.js: the same resize to the image size (bit for bit, WASM SIMD128) and the same uint8 depth image, about
// 390 → 45 ms on a 24 MP photo. Everything else → the original, with the reason in `.tinyfused`.
// Not accelerated: Xenova/depth-anything-small-hf (a transformers-style backbone export with other node names; the
// recipe throws on it, so it would fall back anyway) and metric-depth heads.
import * as T from '@huggingface/transformers';
import { fallbackStatus, announce, setStatus, tfOptions } from './tf_status.js';
import { loadVision, visionModel, visionReasons } from './tf_vit.js';
import { depthUint8, resizeDepth } from './depth_post.js';

export const DEPTH_MODELS = {
  'onnx-community/depth-anything-v2-small': { arch: 'depth_anything' },
  'onnx-community/depth-anything-v2-base': { arch: 'depth_anything' },
};

async function depthEngine(bytes, device, precision, config, external) {
  const [{ readModel }, { extractVit }, { extractDpt }, { DepthGpu }] = await Promise.all([
    import('./onnx_graph.js'), import('./vit_weights.js'), import('./dpt_weights.js'), import('./dpt_gpu.js')]);
  const g = readModel(bytes, { external }), W = extractVit(g), D = extractDpt(g, W);
  return new DepthGpu(device, W, D, { precision });
}

async function prepareDepth(id, options) {
  const { tinyfused, opts } = tfOptions(options);
  const reasons = visionReasons(id, opts, tinyfused, DEPTH_MODELS);
  const loaded = await loadVision(id, opts, reasons, depthEngine);
  if (!loaded) return { opts, reasons };
  const { gridFor } = await import('./vit_ref.js');
  const W = loaded.engine.W;
  const model = visionModel(loaded, {
    tinyfused, name: id,
    loadOriginal: () => T.AutoModelForDepthEstimation.from_pretrained(id, opts),
    check: ({ H, W: Wd }) => gridFor(W, H, Wd).reason ?? null,
    run: async ({ data, B, H, W: Wd }) => {
      const r = await loaded.engine.forward(data, B, H, Wd);
      return { predicted_depth: new T.Tensor('float32', r.depth, [B, r.H, r.W]) };
    },
  });
  return { opts, model };
}

export class AutoModelForDepthEstimation {
  static async from_pretrained(id, options = {}) {
    const { opts, reasons, model } = await prepareDepth(id, options);
    if (model) { announce('AutoModelForDepthEstimation', id, true); return model; }
    announce('AutoModelForDepthEstimation', id, false, reasons);
    const m = await T.AutoModelForDepthEstimation.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m;
  }
}

/** The behaviour of transformers.js 4.3.2's DepthEstimationPipeline._call (re-implemented, no code copied): the same
 *  steps and outputs, with the post-processing from depth_post.js: the resize with min / max in one WASM pass
 *  (interpolate_4d where SIMD128 is missing), the uint8 depth image, and the RawImage built on its bytes (the
 *  original's fromTensor permutes [1, H, W] → [H, W, 1]: the same bytes, copied). The processor and the model are read
 *  from `this` on every call, as the original does. */
class DepthPipeline extends T.DepthEstimationPipeline {
  async _call(images) {
    const prepared = await Promise.all((Array.isArray(images) ? images : [images]).map((x) => T.RawImage.read(x)));
    const inputs = await this.processor(prepared);
    const { predicted_depth } = await this.model(inputs);
    const out = [];
    for (let i = 0; i < prepared.length; ++i) {
      const batch = predicted_depth[i];
      const [height, width] = batch.dims.slice(-2);
      const [newWidth, newHeight] = prepared[i].size;
      const fast = batch.type === 'float32' ? resizeDepth(batch.data, height, width, newHeight, newWidth) : null;
      const prediction = fast ? new T.Tensor('float32', fast.data, [newHeight, newWidth])
        : (await T.interpolate_4d(batch.view(1, 1, height, width), { size: [newHeight, newWidth], mode: 'bilinear' })).view(newHeight, newWidth);
      const bytes = depthUint8(prediction.data, fast ? [fast.min, fast.max] : undefined);
      out.push({ predicted_depth: prediction, depth: new T.RawImage(bytes, newWidth, newHeight, 1) });
    }
    return Array.isArray(images) ? out : out[0];
  }
}

export async function depthPipeline(task, id, options = {}) {
  const { opts, reasons, model } = await prepareDepth(id, options);
  if (!model) { announce(task, id, false, reasons); const p = await T.pipeline(task, id, opts); setStatus(p, fallbackStatus(reasons)); return p; }
  let processor;
  try { processor = await T.AutoProcessor.from_pretrained(id, opts); }
  catch (e) { await model.dispose(); throw e; }
  announce(task, id, true);
  const p = new DepthPipeline({ task, model, processor });
  setStatus(p, () => model.tinyfused);
  return p;
}
