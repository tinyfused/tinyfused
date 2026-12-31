// tf_sam.js — SlimSAM for @tinyfused/transformers (0.3-dev): a drop-in `SamModel` with transformers.js 4.3.2's
// interface.
// SPDX-License-Identifier: MIT
// (tinyfused code); transformers.js (Apache-2.0) is imported
// (peer dependency `@huggingface/transformers`), not copied.
//
// Accelerated: SamModel.from_pretrained('Xenova/slimsam-77-uniform', { device: 'webgpu', dtype: fp32 | fp16 | auto |
// unset, revision: unset | 'main' | the pinned one }) on an adapter with shader-f16 → tinyfused's WGSL image encoder
// (slimsam.js, 0.2 rc kernels) and WGSL prompt encoder + mask decoder (dec_gpu.js, E677 / E680).
//   - get_image_embeddings({ pixel_values }) with pixel_values [1, 3, 1024, 1024] float32 (what SamProcessor returns)
//     → { image_embeddings [1, 256, 64, 64], image_positional_embeddings [1, 256, 64, 64] } (the original's Tensor class).
//   - model(inputs) / model.forward(inputs) with image_embeddings (or pixel_values) and input_points [1, 1, P, 2]
//     (P ≤ 10), optional input_labels [1, 1, P] → { iou_scores [1, 1, 3], pred_masks [1, 1, 3, 256, 256] }.
// WASM: tinyfused.accelerate true, explicit FP32 + pinned revision on the SDK CPU device. See slimsam_wasm/.
// Everything else → the original SamModel, loaded lazily on the first call that needs it: other model ids / devices /
// dtypes, input_boxes, input_masks, batch or point-batch > 1, foreign positional embeddings, any accelerated-path
// error. `model.tinyfused` says what ran and why; { tinyfused: { accelerate: false } } forces the original.
import * as T from '@huggingface/transformers';
import { pipelineLifetime, disposeAll, short, cpuDevice, modelGuards, fallbackStatus, acceleratedStatus, loadGuards, announce, optionReasons, watchDeviceLost, setStatus, ownDevice, tfOptions, lazyOriginal, throwIfStrict, transformersDisableReason } from './tf_status.js';
import { createSlimSam, DECODER } from './slimsam.js';
import { samDevice, releaseSamDevice, samLimits } from './sam_device.js'; // E1168 C1: one GPUDevice per process
import { decoderInits, decoderWeights } from './sam_dec_ref.js';   // = sam03-dev-r1/dec_ref.js (renamed in the package)
import { createGpuDecoder } from './sam_dec_gpu.js';               // = sam03-dev-r1/dec_gpu.js (renamed: Whisper owns dec_gpu.js)
import { patchPreprocess } from './tf_sam_pre.js';                 // E761 exact fused preprocess

export const SAM_MODELS = { 'Xenova/slimsam-77-uniform': { rev: '5850ab45f587c112167512ffef949107115e26a0' } };
const OK_DTYPES = [undefined, 'fp32', 'fp16', 'auto'];


async function loadGpu(tf, get = globalThis.fetch) {
  // E749: f32-storage GEMMs (Equivalence pt 3). E757: f16 'auto' → U16X kernels where the adapter lacks 'shader-f16'
  // (tinyfused.f16: true requires it, false forces U16X). Throws SlimSamUnsupported (no WebGPU / limits).
  const sam = await createSlimSam({ decoder: false, gemmSt: 'f32', f16: tf.f16 ?? 'auto', fetch: get });
  try {  // SlimSAM holds the GPUDevice from here on: a failed decoder download or build releases it
    const response = await get(DECODER);
    if (!response.ok) throw new Error('SlimSAM decoder HTTP ' + response.status);
    const Wt = decoderWeights(decoderInits(new Uint8Array(await response.arrayBuffer())));
    const dec = await createGpuDecoder(sam.device, Wt, sam.encoder.output, sam.positional);
    return gpuEngine(sam, dec);
  } catch (e) { try { await releaseSamDevice(sam.device); } catch (_) { /* already gone */ } throw e; }
}

// Tensors returned to the caller are mutable. A stale GPU cache would
// otherwise silently ignore a caller's edits to a previous embedding.
function sameArray(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function hasShape(tensor, expected) {
  const dims = tensor?.dims;
  return Array.isArray(dims) && dims.length === expected.length &&
    expected.every((size, i) => dims[i] === size);
}

// Keep the checked view for queued calls. A later replacement of tensor.data
// must not turn a full image upload into a partial write over the previous one.
function tensorData(tensor, shape, dtype = 'float32') {
  if (!(tensor instanceof T.Tensor) || tensor.type !== dtype || !hasShape(tensor, shape)) return null;
  const Type = dtype === 'float32' ? Float32Array : BigInt64Array;
  const count = shape.reduce((a, b) => a * b);
  let data;
  try { data = tensor.data; } catch { return null; } // disposed or device-only tensor
  return fixedView(data, Type, count) ? data : null;
}

function fixedView(data, Type, count) {
  return data instanceof Type && data.length === count &&
    !data.buffer.resizable && !data.buffer.growable;
}

const pixelShape = [1, 3, 1024, 1024];
const embeddingShape = [1, 256, 64, 64];

function prompts(points, labels) {
  const count = points?.dims?.[2];
  if (!Number.isInteger(count) || count < 1 || count > 10)
    return { reason: 'input_points dims unsupported (accelerated: [1, 1, P ≤ 10, 2])' };
  const coords = tensorData(points, [1, 1, count, 2]);
  if (!coords) return { reason: 'input_points tensor unsupported' };
  const labs = labels == null ? Array(count).fill(1) : promptLabels(labels, count);
  if (!labs) return { reason: 'input_labels unsupported' };
  const pts = Array.from({ length: count }, (_, i) => [coords[2 * i], coords[2 * i + 1]]);
  return { pts, labs };
}

function promptLabels(labels, count) {
  const data = tensorData(labels, [1, 1, count], 'int64');
  if (!data || !data.every(v => v === 0n || v === 1n || v === -1n)) return null;
  return Array.from(data, Number);
}

function imageInput(inputs, positional) {
  const { image_embeddings, image_positional_embeddings } = inputs;
  if (image_embeddings == null && image_positional_embeddings == null) {
    const pixels = tensorData(inputs.pixel_values, pixelShape);
    return pixels ? { pixels } : { reason: 'pixel_values tensor unsupported' };
  }
  const image = tensorData(image_embeddings, embeddingShape);
  if (!image) return { reason: 'image_embeddings tensor unsupported' };
  const pos = tensorData(image_positional_embeddings, embeddingShape);
  if (!pos || !sameArray(pos, positional)) return { reason: 'image_positional_embeddings unsupported' };
  return { image };
}

function prepare(inputs, positional) {
  if (!inputs) return { reason: 'missing inputs' };
  if (inputs.input_boxes) return { reason: 'input_boxes' };
  if (inputs.input_masks) return { reason: 'input_masks' };
  const prompt = prompts(inputs.input_points, inputs.input_labels);
  if (prompt.reason) return prompt;
  return { ...prompt, ...imageInput(inputs, positional) };
}

function gpuEngine(sam, dec) {
  let current;
  return {
    backend: 'webgpu', kernels: sam.times?.kernels, adapter: sam.adapter, upload: sam.encoder?.upload,
    device: sam.device, positional: sam.positional,
    async encode(px) {
      // Queue the per-image decoder work while the encoder output reads back.
      let pending;
      current = null;
      const image = await sam.encoder.run(px, true, () => {
        pending = dec.setImage({ wait: false });
        pending.catch(() => {}); // awaited below, unless the encoder itself fails first
      });
      await pending;
      current = image.slice();
      return image;
    },
    async decode(image, points, labels) {
      if (!current || !sameArray(current, image)) {
        current = null;
        // The caller can edit image during setImage. Cache exactly what we uploaded.
        const snapshot = new Float32Array(image);
        sam.device.queue.writeBuffer(sam.encoder.output, 0, snapshot.buffer);
        await dec.setImage();
        current = snapshot;
      }
      return dec.decode(points, labels);
    },
    dispose: () => releaseSamDevice(sam.device),
  };
}

function wasmReasons(id, opts, tf) {
  const reasons = modelGuards(T, opts);
  if (tf.accelerate !== true) reasons.push('SlimSAM WASM requires tinyfused.accelerate: true');
  if (opts.dtype !== 'fp32') reasons.push('SlimSAM WASM requires fp32');
  if (!Object.hasOwn(SAM_MODELS, id) || opts.revision !== SAM_MODELS[id].rev) reasons.push('SlimSAM WASM requires the pinned revision');
  return reasons;
}

export class SamModel {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const wasm = opts.device != null && opts.device === cpuDevice(T);
    const reasons = wasm ? wasmReasons(id, opts, tinyfused)
      : optionReasons(id, opts, tinyfused, { models: SAM_MODELS, dtypes: OK_DTYPES, dtypeObjects: true });
    // The pinned loaders cannot honor custom SDK configuration or file sources.
    const allowed = ['device', 'dtype', 'revision'];
    if (!wasm) allowed.push('subfolder', 'model_file_name'); // validated by optionReasons
    for (const key of Object.keys(opts)) if (!allowed.includes(key)) reasons.push('unsupported option ' + key);
    // Both engines fetch a pinned encoder outside the SDK cache.
    for (const key of ['allowLocalModels', 'useCustomCache', 'experimental_useCrossOriginStorage']) {
      if (T.env[key]) reasons.push('env.' + key);
    }
    let acc = null;
    if (!wasm && !reasons.length) reasons.push(...await loadGuards(T, opts)); // E1012: before any weight request
    if (!reasons.length) {
      try {
        acc = wasm
          ? await (await import('./slimsam_wasm/index.js')).createWasm(T.env.fetch)
          : await loadGpu(tinyfused, T.env.fetch);
      } catch (e) { reasons.push('tinyfused load failed: ' + String(e && e.message || e).slice(0, 200)); }
    }
    if (!acc) { announce('SamModel', id, false, reasons); const m = await T.SamModel.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m; }
    announce('SamModel', id, true, [], wasm ? 'WASM SIMD' : 'WebGPU');
    return makeModel(id, opts, acc, tinyfused);
  }
}

function samPostOptWhy(proc, o) {
  const { mask_threshold = 0.0, binarize = true, pad_size = null, ...rest } = o || {};
  if (mask_threshold !== 0 || binarize !== true || Object.keys(rest).length) return 'options';
  const ps = pad_size ?? proc.image_processor?.pad_size ?? proc.pad_size;
  return ps?.height === 1024 && ps?.width === 1024 ? null : 'pad_size';
}

function samPostWhy(proc, masks, original_sizes, reshaped_input_sizes, o) {
  const dis = transformersDisableReason();
  if (dis) return { why: dis, data: null };
  const optWhy = samPostOptWhy(proc, o);
  if (optWhy) return { why: optWhy, data: null };
  if (original_sizes?.length !== 1 || reshaped_input_sizes?.length !== 1) return { why: 'batch', data: null };
  const data = tensorData(masks, [1, 1, 3, 256, 256]);
  return data ? { why: null, data } : { why: 'masks tensor unsupported', data: null };
}

/* E751: AutoProcessor.from_pretrained(<an accelerated SAM id>) → the original processor, with post_process_masks run on
   the GPU (tf_sam_post.js) for its default options (mask_threshold 0, binarize true, pad_size unset / 1024 × 1024) and
   masks [1, 1, 3, 256, 256] float32; anything else, or any GPU error, → the original method. Its own WebGPU device. */
export class AutoProcessor {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const proc = await T.AutoProcessor.from_pretrained(id, opts);
    if (!Object.hasOwn(SAM_MODELS, id) || tinyfused.accelerate === false) return proc;
    const counts = { accelerated: 0, original: 0 };   // post_process_masks calls per path
    const disAtLoad = transformersDisableReason();
    if (disAtLoad) { setStatus(proc, { ...fallbackStatus([disAtLoad]), counts, fallbacks: [], preprocess: null }); return proc; }
    // E761: exact fused preprocess (CPU, bitwise = the original's pixel_values), independent of WebGPU
    let pre = null;
    try { if (tinyfused.preprocess === false) pre = { disabled: 'tinyfused.preprocess is false' }; else if (proc.image_processor && typeof proc.image_processor.preprocess === 'function') pre = patchPreprocess(proc.image_processor, T); } catch (e) { pre = { disabled: 'patch failed: ' + String(e && e.message || e).slice(0, 200) }; }
    if (typeof proc.post_process_masks !== 'function') { setStatus(proc, { ...fallbackStatus(['processor has no post_process_masks']), counts, fallbacks: [], preprocess: pre }); return proc; }
    if (typeof navigator === 'undefined' || !navigator.gpu) { setStatus(proc, { ...fallbackStatus(['no WebGPU: post_process_masks runs on the original']), counts, fallbacks: [], preprocess: pre }); return proc; }
    const orig = proc.post_process_masks.bind(proc);
    const status = acceleratedStatus({ counts, fallbacks: [], preprocess: pre });
    let gp = null, busy = Promise.resolve();
    // E1168 C1: on Deno / Node / Bun (wgpu, Dawn) the post borrows the model's device (one device per process; E1167).
    // E1191 F1: in browsers the post takes its own device (rc.1 form): sharing doubled the click decode on Chrome / Vulkan
    // (E1190: image → first mask S−/B 0.566 [0.526, 0.605], RTX 3090). Re-acquired after a loss / dispose either way.
    const SHARE = typeof Deno !== 'undefined' || !!(globalThis.process?.versions?.node);
    // the post's own device (browsers) is owned through ownDevice: destroyed if the post module or its build fails; the
    // shared device (SHARE) is only borrowed, never destroyed here
    const post = async (dev) => { const { createGpuPost } = await import('./tf_sam_post.js'); const g = createGpuPost(dev); dev.lost.then(() => { gp = null; }); return g; };
    const postOnOwnDevice = async () => { const ad = await navigator.gpu.requestAdapter(); if (!ad) throw new Error('no adapter'); return ownDevice(ad, { requiredLimits: samLimits(ad) }, post); };
    const getGp = () => (gp ??= (SHARE ? samDevice().then(({ dev }) => post(dev)) : postOnOwnDevice()).catch((e) => { gp = null; throw e; }));
    proc.post_process_masks = async function (masks, original_sizes, reshaped_input_sizes, o = {}) {
      let { why, data } = samPostWhy(proc, masks, original_sizes, reshaped_input_sizes, o);
      if (!why) {
        let started = false;   // the size check and the post's load are not a failed run (strictErrors: replayed even then)
        try {
          const [oh, ow] = original_sizes[0].map(Number), [rh, rw] = reshaped_input_sizes[0].map(Number);
          if (!(rh >= 1 && rw >= 1 && rh <= 1024 && rw <= 1024 && oh >= 1 && ow >= 1)) throw new Error('sizes');
          const g = await getGp();
          if (3 * oh * ow > g.maxBytes) throw new Error(`sizes: the masks take ${3 * oh * ow} bytes and the device allows ${g.maxBytes}`);
          const disBeforeRun = transformersDisableReason();
          if (disBeforeRun) why = disBeforeRun;
          else {
            started = true;
            const p = busy.then(() => g.run(data, rh, rw, oh, ow)); busy = p.catch(() => {});
            const u8 = await p;
            counts.accelerated++;
            return [new T.Tensor('bool', u8, [1, 3, oh, ow])];
          }
        } catch (e) { if (started) throwIfStrict(tinyfused, `AutoProcessor ${id} post_process_masks`, e); why = 'gpu post failed: ' + String(e && e.message || e).slice(0, 200); }
      }
      counts.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why);
      return orig(masks, original_sizes, reshaped_input_sizes, o);
    };
    setStatus(proc, status);
    return proc;
  }
}

function makeModel(id, opts, engine, tinyfused) {
  const original = lazyOriginal(() => T.SamModel.from_pretrained(id, opts));
  const getOriginal = original.get;
  const { backend, kernels, adapter, upload } = engine;
  const status = acceleratedStatus({ backend, kernels, adapter, upload, calls: { accelerated: 0, original: 0 }, fallbacks: [] });
  const note = (why) => { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); };
  watchDeviceLost(engine.device, status);
  let busy = Promise.resolve();      // one GPU job at a time (encoder output buffer is shared by encoder and decoder)
  const serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };

  function failed(error) {
    throwIfStrict(tinyfused, `SamModel ${id}`, error);
    note('accelerated path failed: ' + short(error));
  }

  async function get_image_embeddings(inputs) {
    const dis = transformersDisableReason();
    const pixels = !dis && status.accelerated && tensorData(inputs?.pixel_values, pixelShape);
    if (pixels) {
      try {
        const image = await serial(() => engine.encode(pixels));
        const result = {
          image_embeddings: new T.Tensor('float32', image, embeddingShape.slice()),
          image_positional_embeddings: new T.Tensor('float32', engine.positional.slice(), embeddingShape.slice()),
        };
        status.calls.accelerated++;
        return result;
      } catch (e) { failed(e); }
    } else note(dis ?? (status.accelerated ? 'pixel_values tensor unsupported' : status.reason));
    return (await getOriginal()).get_image_embeddings(inputs);
  }
  async function predict(inputs, callable) {
    const dis = transformersDisableReason();
    const plan = dis ? { reason: dis } : (status.accelerated ? prepare(inputs, engine.positional) : { reason: status.reason });
    if (!plan.reason) {
      try {
        const o = await serial(async () => {
          const image = plan.pixels ? await engine.encode(plan.pixels) : plan.image;
          const r = await engine.decode(image, plan.pts, plan.labs);
          return { iou: Float32Array.from(r.iou_scores), masks: Float32Array.from(r.pred_masks) };
        });
        const output = { iou_scores: new T.Tensor('float32', o.iou, [1, 1, 3]), pred_masks: new T.Tensor('float32', o.masks, [1, 1, 3, 256, 256]) };
        const result = callable ? new T.SamImageSegmentationOutput(output) : output;
        status.calls.accelerated++;
        return result;
      } catch (e) { failed(e); }
    } else note(plan.reason);
    const fallback = await getOriginal();
    return callable ? fallback(inputs) : fallback.forward(inputs);
  }
  const lifetime = pipelineLifetime(async () => {
    const resources = [engine, original];
    engine = null;
    Object.assign(status, fallbackStatus(['SlimSAM disposed']));
    await disposeAll(resources);
  });
  const model = inputs => lifetime.run(() => predict(inputs, true));
  Object.assign(model, {
    tinyfused: status, model_id: id, _call: model, dispose: lifetime.dispose,
    forward: inputs => lifetime.run(() => predict(inputs, false)),
    get_image_embeddings: inputs => lifetime.run(() => get_image_embeddings(inputs)),
  });
  return model;
}
