// SPDX-License-Identifier: MIT
// tf_vit.js — ViT image encoders for @tinyfused/transformers: DINOv2, CLIP and SigLIP vision towers, as drop-in
// Dinov2Model / AutoModel, CLIPVisionModel / CLIPVisionModelWithProjection / SiglipVisionModel and
// pipeline('image-feature-extraction') with transformers.js 4.3.2's interface:
//   const model = await Dinov2Model.from_pretrained('Xenova/dinov2-small', { device: 'webgpu' });
//   const { last_hidden_state } = await model(await processor(image));   // Tensor float32 [B, 1 + gh·gw, E]
//   const clip = await CLIPVisionModelWithProjection.from_pretrained('Xenova/clip-vit-base-patch16', { device: 'webgpu' });
//   const { image_embeds } = await clip(await processor(image));         // Tensor float32 [B, projection_dim]
//   const extractor = await pipeline('image-feature-extraction', 'Xenova/siglip-base-patch16-224', { device: 'webgpu' });
// tinyfused code; transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// WASM SIMD also covers the verified Xenova/dinov2-small FP32 export at
// 224 × 224 on the SDK's default CPU provider (see vit_loader.js).
// Accelerated: the ids in VIT_MODELS, device 'webgpu', dtype unset | auto | fp32 | fp16 (the ONNX file the original
// would load for those options must be onnx/<base>.onnx → f32 kernels, or onnx/<base>_fp16.onnx → f16 kernels, base
// 'model' for DINOv2, 'vision_model' for the CLIP / SigLIP vision classes), revision unset | 'main', the original's
// default loader settings (stock_load.js) → vit_gpu.js: the encoder parsed from that same file (vit_weights.js /
// clip_weights.js, every node checked), one CommandBatch per forward. Per call: pixel_values float32 [B, 3, H, W]
// (1 ≤ B ≤ 8) whose patch grid the export's position table supports (Xenova/dinov2-*: the 224 px processor size, the
// export traced a constant scale; CLIP / SigLIP: the one size their fixed table encodes) → exactly the graph's
// outputs (DINOv2: last_hidden_state; CLIP vision_model: image_embeds; SigLIP: last_hidden_state, pooler_output)
// with the original's dims. Everything else → the original model, loaded lazily on the first call that needs it (the
// pipeline keeps the original's processor and post-processing: the accelerated model is handed to transformers.js's
// own ImageFeatureExtractionPipeline). `.tinyfused` says what ran and why; { tinyfused: { accelerate: false } }
// forces the original.
// Not accelerated (→ original, with the reason): AutoModel on a CLIP / SigLIP id (transformers.js loads the
// dual-tower model.onnx, which needs text inputs), the text towers, zero-shot-image-classification.
import { wasmVision, loadVitWasm } from './vit_loader.js';
import * as T from '@huggingface/transformers';
import { cpuReason, pipelineLifetime, short, fallbackStatus, acceleratedStatus, loadGuards, announce, watchDeviceLost, setStatus, tfOptions, lazyOriginal, throwIfStrict, transformersDisableReason } from './tf_status.js';
import { loaderReasons, stockFile, stockBytes, visionDevice, pixelInput } from './stock_load.js';

export const VIT_MODELS = {
  'Xenova/dinov2-small': { arch: 'dinov2' },
  'Xenova/dinov2-base': { arch: 'dinov2' },
};
/* CLIP / SigLIP vision towers: transformers.js's CLIPVisionModel(WithProjection) / SiglipVisionModel (and the
   image-feature-extraction pipeline, which picks those classes for model_type clip / siglip) read
   onnx/vision_model[_fp16].onnx */
export const CLIP_MODELS = {
  'Xenova/clip-vit-base-patch32': { arch: 'clip', file: 'vision_model' },
  'Xenova/clip-vit-base-patch16': { arch: 'clip', file: 'vision_model' },
  'Xenova/clip-vit-large-patch14': { arch: 'clip', file: 'vision_model' },
};
export const SIGLIP_MODELS = {
  'Xenova/siglip-base-patch16-224': { arch: 'siglip', file: 'vision_model' },
  'Xenova/siglip-base-patch16-384': { arch: 'siglip', file: 'vision_model' },
};
const TOWER_MODELS = { ...CLIP_MODELS, ...SIGLIP_MODELS };
const OK_DTYPES = [undefined, 'auto', 'fp32', 'fp16'];

/** The reasons (id, options) must go to the original; empty = try the accelerated path. `config: true` accepts the
 *  `config` option (stock_load.js stockFile hands it to the original's file resolver, so the same file is read). */
export function visionReasons(id, opts, tinyfused, models, { config = false, wasm = false } = {}) {
  const r = [];
  if (tinyfused.accelerate === false) r.push('tinyfused.accelerate is false');
  if (!models[id]) r.push(`model ${id} (accelerated: ${Object.keys(models).join(', ')})`);
  if (!wasm && opts.device !== 'webgpu') r.push(`device ${opts.device} (accelerated: 'webgpu')`);
  if (!OK_DTYPES.includes(opts.dtype)) r.push(`dtype ${JSON.stringify(opts.dtype)} (accelerated: ${OK_DTYPES.filter(Boolean).join(', ')})`);
  if (opts.local_files_only === true) r.push('local_files_only');
  r.push(...loaderReasons(T, opts, { config }));
  return r;
}

/**
 * Load an accelerated vision model or return null with the reasons pushed: guards, the original's file (and its
 * external data files), their bytes, a device, `build(bytes, device, precision, config, external)` → engine
 * (`external`: Map data-file name → bytes, for onnx_graph.readModel). The device is destroyed when anything after it
 * fails.
 */
export async function loadVision(id, opts, reasons, build, { modelFileName = null } = {}) {
  if (!reasons.length) reasons.push(...await loadGuards(T, opts));   // before any request
  if (reasons.length) return null;
  let devP = null;
  try {
    const { file, precision, data } = await stockFile(T, id, opts, { modelFileName });
    // the device is requested alongside the fetch: when the fetch or the config fails first, the catch still owns it
    devP = visionDevice(precision);
    // the config the original's from_pretrained resolves (AutoConfig with the same options: the caller's `config`
    // option, when visionReasons accepted one, is what model.config is)
    const [main, config, dev, ...chunks] = await Promise.all([stockBytes(T, id, file), T.AutoConfig.from_pretrained(id, opts), devP, ...data.map((f) => stockBytes(T, id, f))]);
    // external data by the name the graph's tensors use (`location`: the data file's base name)
    const external = new Map(data.map((f, i) => [f.slice(f.lastIndexOf('/') + 1), chunks[i].bytes]));
    const engine = await build(main.bytes, dev.device, precision, config, external);
    return { engine, device: dev.device, adapter: dev.adapter, config, file: [file, ...data].join(' + '), precision, cached: [main, ...chunks].every((c) => c.cached) };
  } catch (e) {
    const dev = devP && await devP.catch(() => null);
    if (dev) { try { dev.device.destroy(); } catch (_) { /* already lost */ } }
    reasons.push('tinyfused load failed: ' + String(e && e.message || e).slice(0, 200));
    return null;
  }
}

function adapterName(loaded) {
  if (loaded.backend === 'wasm') return 'cpu';
  const info = loaded.adapter?.info;
  return info?.description || info?.vendor || 'unknown';
}

function visionStatus(loaded) {
  const format = loaded.precision === 'f32' ? 'fp32' : 'fp16';
  const origin = loaded.cached ? '' : ' after one fetch';
  const status = acceleratedStatus({
    backend: loaded.backend ?? 'webgpu',
    adapter: adapterName(loaded),
    weights: `${loaded.file} (${format} kernels, read from the transformers.js cache${origin})`,
    calls: { accelerated: 0, original: 0 }, fallbacks: [],
  });
  watchDeviceLost(loaded.device, status, () => loaded.engine.destroy());
  loaded.engine.lost?.then(error => Object.assign(status, fallbackStatus([error.message])));
  return status;
}

async function releaseVision(loaded, original) {
  try { await loaded.engine.destroy(); }
  finally {
    try { loaded.device?.destroy(); } catch (_) { /* already lost */ }
    await original.dispose();
  }
}

/**
 * The callable model object: `run(input)` → output tensors object, or throws (that call → the original). `check(input)`
 * → a reason the engine cannot take it, or null. `parse(inputs)` → the engine's input or { reason } (default: pixels;
 * tf_text_v4.js passes token ids). `tinyfused` (the caller's options) and `name` (the model, for the message) decide and
 * name a strictErrors rejection (tf_status.js throwIfStrict).
 */
export function visionModel(loaded, { loadOriginal, check, run, mainInput = 'pixel_values', parse = (inputs) => pixelInput(inputs, 3), tinyfused = {}, name = 'model' }) {
  const original = lazyOriginal(loadOriginal);
  const status = visionStatus(loaded);
  const lifetime = pipelineLifetime(() => releaseVision(loaded, original));
  const note = (why) => { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); };
  async function infer(inputs) {
    const dis = transformersDisableReason();
    const parsed = dis ? { reason: dis } : (status.accelerated ? parse(inputs) : { reason: status.reason });
    const why = parsed.reason ?? check(parsed);
    if (!why) {
      try { const out = await run(parsed); status.calls.accelerated++; return out; }
      catch (e) { throwIfStrict(tinyfused, name, e); note('accelerated path failed: ' + short(e)); }
    } else note(why);
    return (await original.get())(inputs);
  }
  const forward = inputs => lifetime.run(() => infer(inputs));
  return Object.assign(forward, { config: loaded.config, forward, _call: forward,
    tinyfused: status, main_input_name: mainInput, dispose: lifetime.dispose });
}

async function vitEngine(bytes, device, precision, config, external, arch) {
  const [{ readModel }, { VitGpu }] = await Promise.all([import('./onnx_graph.js'), import('./vit_gpu.js')]);
  let W;
  if (arch === 'dinov2') W = (await import('./vit_weights.js')).extractVit(readModel(bytes, { external }));
  else {
    const heads = config?.vision_config?.num_attention_heads;
    W = (await import('./clip_weights.js')).extractClipVision(readModel(bytes, { external }), heads ? { heads } : {});
    if (W.arch !== arch) throw new Error(`the export is a ${W.arch} tower, expected ${arch}`);
  }
  return new VitGpu(device, W, { precision });
}

/** The graph outputs of a CLIP / SigLIP tower as the original's tensors. */
function towerOutputs(W, r, B, towerDims) {
  const out = {};
  for (const { name, kind } of W.outputs) out[name] = new T.Tensor('float32', r.outputs[kind], towerDims(kind, W, r, B));
  return out;
}

function wasmShape(h, w) {
  return h === 224 && w === 224 ? null : 'WASM expects a 224×224 image';
}

async function imageForward(loaded, options) {
  const { gridFor, towerDims } = await import('./vit_ref.js');
  const W = loaded.engine.W;
  const check = ({ H, W: width }) => loaded.backend === 'wasm'
    ? wasmShape(H, width)
    : gridFor(W, H, width).reason ?? null;
  const run = async ({ data, B, H, W: width }) => {
    const r = await loaded.engine.forward(data, B, H, width);
    if (W.outputs) return towerOutputs(W, r, B, towerDims);
    return { last_hidden_state: new T.Tensor('float32', r.last, [B, r.S, W.E]) };
  };
  return visionModel(loaded, { ...options, run, check });
}

/** The accelerated model for (id, options), or { reasons, opts } to hand to the original. `Original` loads the
 *  original model a per-call fallback runs (the class the caller asked for, so the same file). */
async function prepare(id, options, Original) {
  const { tinyfused, opts } = tfOptions(options);
  const M = VIT_MODELS[id] ?? TOWER_MODELS[id];
  const wasm = wasmVision(id, opts);
  const models = TOWER_MODELS[id] ? TOWER_MODELS : VIT_MODELS;
  const reasons = visionReasons(id, opts, tinyfused, models, { wasm });
  const slower = wasm && cpuReason(T, opts.device, tinyfused);
  if (slower) reasons.push(slower);
  if (opts.session_options !== undefined) reasons.push('session_options');
  const { arch, file = null } = M ?? {};
  const build = (...args) => vitEngine(...args, arch);
  const loaded = wasm
    ? await loadVitWasm(id, opts, reasons)
    : await loadVision(id, opts, reasons, build, { modelFileName: file });
  if (!loaded) return { opts, reasons };
  const model = await imageForward(loaded, {
    tinyfused, name: id,
    mainInput: arch === 'dinov2' ? 'input_ids' : 'pixel_values',
    loadOriginal: () => Original.from_pretrained(id, opts),
  });
  return { opts, model };
}
async function load(what, id, options, Original, models) {
  if (!models[id]) {   // an id this class does not accelerate: the original, with the reason
    const { opts } = tfOptions(options), reasons = [`model ${id} (accelerated: ${Object.keys(models).join(', ')})`];
    announce(what, id, false, reasons);
    const m = await Original.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m;
  }
  const { opts, reasons, model } = await prepare(id, options, Original);
  if (model) { announce(what, id, true, [], model.tinyfused.backend === 'wasm' ? 'WASM' : 'WebGPU'); return model; }
  announce(what, id, false, reasons);
  const m = await Original.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m;
}
export class Dinov2Model {
  static from_pretrained(id, options = {}) { return load('Dinov2Model', id, options, T.Dinov2Model, VIT_MODELS); }
}
export class AutoModel {
  static from_pretrained(id, options = {}) { return load('AutoModel', id, options, T.AutoModel, VIT_MODELS); }
}
export class CLIPVisionModel {
  static from_pretrained(id, options = {}) { return load('CLIPVisionModel', id, options, T.CLIPVisionModel, CLIP_MODELS); }
}
export class CLIPVisionModelWithProjection {
  static from_pretrained(id, options = {}) { return load('CLIPVisionModelWithProjection', id, options, T.CLIPVisionModelWithProjection, CLIP_MODELS); }
}
export class SiglipVisionModel {
  static from_pretrained(id, options = {}) { return load('SiglipVisionModel', id, options, T.SiglipVisionModel, SIGLIP_MODELS); }
}

/** pipeline('image-feature-extraction', id, options): transformers.js's own pipeline class (its processor, its
 *  post-processing, `pool`) around the accelerated model; a load that falls back is the original pipeline, whole.
 *  CLIP / SigLIP ids get the class transformers.js's pipeline picks for them (CLIPVisionModelWithProjection /
 *  SiglipVisionModel: onnx/vision_model*.onnx). */
export async function imageFeaturePipeline(task, id, options = {}) {
  const Original = CLIP_MODELS[id] ? T.CLIPVisionModelWithProjection : SIGLIP_MODELS[id] ? T.SiglipVisionModel : T.AutoModel;
  const { opts, reasons, model } = await prepare(id, options, Original);
  if (!model) { announce(task, id, false, reasons); const p = await T.pipeline(task, id, opts); setStatus(p, fallbackStatus(reasons)); return p; }
  let processor;
  try { processor = await T.AutoProcessor.from_pretrained(id, opts); }
  catch (e) { await model.dispose(); throw e; }
  announce(task, id, true, [], model.tinyfused.backend === 'wasm' ? 'WASM' : 'WebGPU');
  const p = new T.ImageFeatureExtractionPipeline({ task, model, processor });
  setStatus(p, () => model.tinyfused);
  return p;
}
