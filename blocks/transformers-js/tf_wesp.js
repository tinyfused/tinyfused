// tf_wesp.js — WeSpeaker ResNet34-LM for @tinyfused/transformers (dev, run 334): drop-in `AutoModel` and
// `AutoProcessor` with transformers.js 4.3.2's interface.
// SPDX-License-Identifier: MIT
// (tinyfused code);
// transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`), not copied.
//
// What users write (unchanged):
//   const processor = await AutoProcessor.from_pretrained(id);
//   const model = await AutoModel.from_pretrained(id, { device: 'webgpu' });
//   const out = await model(await processor(audio));      // { <graph output name>: Tensor [1, 256] float32 }
//
// Accelerated: id 'onnx-community/wespeaker-voxceleb-resnet34-LM' (revision unset | 'main' | pinned), device 'webgpu',
// dtype unset | 'fp32' | 'auto' | 'q4' | 'bnb4' (the last two ship the same fp32 bytes for this repo, E1098), an
// adapter with 'shader-f16' (f16 storage, gate E1090) or maxComputeWorkgroupStorageSize ≥ 20480 (f32 storage, gate E1105).
//   - processor(audio): one mono Float32Array at 16 kHz of 16..4000 frames (0.11 s .. 40 s), the model already loaded
//     through this module → ONE GPU submit computes fbank + CMN + the trunk; it returns the original's contract
//     { input_features: Tensor [1, T, 80] float32 } (features read back from that submit; they differ from the
//     original's JS fbank by rel RMS ≈ 3e-6, E1089) and remembers the embedding for that exact tensor.
//   - model({ input_features }): the tensor the processor just returned, values unchanged → that embedding (no second
//     GPU pass); any other [1, T, 80] float32 tensor → the trunk on the GPU from those features (model-only path).
// Everything else → the original, automatically: other ids / devices / dtypes / revisions, batch > 1, other lengths,
// other input types, a processor call before the model is loaded, any GPU error (per call; the original model is
// loaded lazily on the first call that needs it). `.tinyfused` on model and processor says what ran and why;
// { tinyfused: { accelerate: false } } forces the original; { tinyfused: { storage: 'f32' } } forces f32 storage.
import * as T from '@huggingface/transformers';
import { fallbackStatus, acceleratedStatus, loadGuards, announce, optionReasons, setStatus, ownDevice, watchDeviceLost, tfOptions, lazyOriginal, throwIfStrict, transformersDisableReason } from './tf_status.js';
import { parseOnnx, frontendFrom, makeNet, framesOf, MAXF, SR } from './wesp_core.js';

export const WESP_MODELS = { 'onnx-community/wespeaker-voxceleb-resnet34-LM': { rev: '6a61a1833ff2583aabeba044f5c8221f00b67ceb' } };
const OK_DTYPES = [undefined, 'fp32', 'auto', 'q4', 'bnb4'];
// id -> the live models loaded through this module ({ net, serial, outName, minFrames }), oldest first. Each model
// removes only itself on dispose(); the processor uses the newest live one.
const NETS = new Map();
const liveNet = (id) => NETS.get(id)?.at(-1);
const NO_LIVE = 'no WeSpeaker model loaded through tinyfused is live';
const MADE = new WeakMap();      // input_features Tensor we returned -> { emb, copy }

const short = (e) => String(e && e.message || e).slice(0, 200);

function feCheck(fe) {
  const c = (fe && fe.config) || {};
  if (c.sampling_rate !== undefined && c.sampling_rate !== SR) return `sampling_rate ${c.sampling_rate}`;
  if (c.num_mel_bins !== undefined && c.num_mel_bins !== 80) return `num_mel_bins ${c.num_mel_bins}`;
  if (c.fbank_centering_span !== undefined && c.fbank_centering_span !== null) return 'fbank_centering_span is set';
  if (!fe.mel_filters || !fe.window) return 'feature extractor without mel_filters / window';
  return null;
}

async function loadAccelerated(id, opts, tf) {
  const M = WESP_MODELS[id];
  const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!ad) throw new Error('no WebGPU adapter');
  const f16 = tf.storage !== 'f32' && ad.features.has('shader-f16');
  if (!f16 && ad.limits.maxComputeWorkgroupStorageSize < 20480) throw new Error(`adapter lacks shader-f16 and maxComputeWorkgroupStorageSize ${ad.limits.maxComputeWorkgroupStorageSize} < 20480`);
  const desc = { requiredFeatures: f16 ? ['shader-f16'] : [], requiredLimits: { maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize, maxComputeWorkgroupStorageSize: ad.limits.maxComputeWorkgroupStorageSize } };
  return ownDevice(ad, desc, async (dev) => {
    const proc = await T.AutoProcessor.from_pretrained(id, { revision: M.rev });
    const fe = proc.feature_extractor || proc;
    const bad = feCheck(fe); if (bad) throw new Error(bad);
    const url = `https://huggingface.co/${id}/resolve/${M.rev}/onnx/model.onnx`;
    const r = await fetch(url); if (!r.ok) throw new Error(`HTTP ${r.status} for model.onnx`);
    const graph = parseOnnx(new Uint8Array(await r.arrayBuffer()));
    if (graph.outputs.length !== 1) throw new Error(`graph has ${graph.outputs.length} outputs`);
    const net = await makeNet(dev, graph, frontendFrom(fe), { T: f16 ? 'f16' : 'f32', firstTF: framesOf(10 * SR) });
    let busy = Promise.resolve();
    const serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
    const info = ad.info || {};
    return { dev, net, serial, outName: graph.outputs[0], minFrames: Math.max(16, (fe.config && fe.config.min_num_frames) || 0), storage: f16 ? 'f16' : 'f32', adapter: { vendor: info.vendor, architecture: info.architecture } };
  });
}

export class AutoModel {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const reasons = optionReasons(id, opts, tinyfused, { models: WESP_MODELS, dtypes: OK_DTYPES, dtypeObjects: true });
    let acc = null;
    if (!reasons.length) reasons.push(...await loadGuards(T, opts));
    if (!reasons.length) { try { acc = await loadAccelerated(id, opts, tinyfused); } catch (e) { reasons.push('tinyfused load failed: ' + short(e)); } }
    if (!acc) { announce('AutoModel', id, false, reasons); const m = await T.AutoModel.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m; }
    announce('AutoModel', id, true);
    NETS.set(id, [...(NETS.get(id) ?? []), acc]);
    return makeModel(id, opts, acc, tinyfused);
  }
}

function makeModel(id, opts, acc, tinyfused) {
  const original = lazyOriginal(() => T.AutoModel.from_pretrained(id, opts));
  const getOriginal = original.get;
  const status = acceleratedStatus({ storage: acc.storage, adapter: acc.adapter, calls: { cached: 0, features: 0, original: 0 }, fallbacks: [] });
  const note = (why) => { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); };
  // this model leaves NETS on dispose() or when its device is lost, so the processor stops using it
  const forget = () => { const live = (NETS.get(id) ?? []).filter((a) => a !== acc); if (live.length) NETS.set(id, live); else NETS.delete(id); };
  watchDeviceLost(acc.dev, status, forget);
  const wrap = (emb) => ({ [acc.outName]: new T.Tensor('float32', emb, [1, emb.length]) });
  async function forward(inputs) {
    const X = inputs && inputs.input_features;
    let why = null;
    const keys = inputs ? Object.keys(inputs) : [];
    const dis = transformersDisableReason();
    if (dis) why = dis;
    else if (!status.accelerated) why = status.reason;
    else if (!X || !X.dims) why = 'no input_features tensor';
    else if (keys.some((k) => k !== 'input_features')) why = `extra inputs ${keys.filter((k) => k !== 'input_features').join(', ')}`;
    else if (X.type !== 'float32' || X.dims.length !== 3 || X.dims[0] !== 1 || X.dims[2] !== 80) why = `input_features ${X.type} ${JSON.stringify(X.dims)} (accelerated: float32 [1, T, 80])`;
    else if (X.dims[1] < acc.minFrames || X.dims[1] > MAXF) why = `${X.dims[1]} frames (accelerated: ${acc.minFrames}..${MAXF})`;
    if (!why) {
      try {
        const data = X.data, m = MADE.get(X);
        if (m && data.length === m.copy.length && sameF32(data, m.copy)) { status.calls.cached++; return wrap(m.emb.slice()); }
        const f = data instanceof Float32Array ? data : Float32Array.from(data);
        const emb = await acc.serial(() => acc.net.runFeatures(f, X.dims[1]));
        status.calls.features++;
        return wrap(emb);
      } catch (e) { throwIfStrict(tinyfused, `AutoModel ${id}`, e); why = 'accelerated path failed: ' + short(e); }
    }
    note(why);
    return (await getOriginal())(inputs);
  }
  const model = (inputs) => forward(inputs);
  Object.assign(model, {
    tinyfused: status, model_id: id, forward, _call: forward,
    async dispose() { forget(); try { acc.net.destroy(); acc.dev.destroy(); } catch (_) {} await original.dispose(); },
  });
  return model;
}
function sameF32(a, b) {
  for (let i = 0; i < b.length; i++) if (a[i] !== b[i] && !(a[i] !== a[i] && b[i] !== b[i])) return false;
  return true;
}

function wespProcWhy(acc, audio, rest) {
  const dis = transformersDisableReason();
  if (dis) return dis;
  if (!acc) return NO_LIVE;
  if (rest.length && rest.some((r) => r !== undefined)) return 'extra arguments';
  if (!(audio instanceof Float32Array)) return `audio ${audio && audio.constructor && audio.constructor.name} (accelerated: Float32Array)`;
  const TF = framesOf(audio.length);
  return TF >= acc.minFrames && TF <= MAXF ? null : `${audio.length} samples (accelerated: ${acc.minFrames}..${MAXF} frames)`;
}

/* AutoProcessor.from_pretrained(<accelerated id>) → the original processor; its call runs on the GPU when the model
   was loaded through this module (see the header), else it is the original call. */
export class AutoProcessor {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const proc = await T.AutoProcessor.from_pretrained(id, opts);
    const M = WESP_MODELS[id];
    if (!M || tinyfused.accelerate === false || typeof proc._call !== 'function') return proc;
    if (opts.revision !== undefined && opts.revision !== 'main' && opts.revision !== M.rev) return proc;
    const fe = proc.feature_extractor || proc, bad = feCheck(fe);
    // review R2 N3: 'tinyfused' only while a model loaded through tinyfused is live (derived on every read; the counters
    // persist); per-call fallbacks still say why a call went to the original
    const counters = { calls: { accelerated: 0, original: 0 }, fallbacks: [] };
    const disAtLoad = transformersDisableReason();
    if (disAtLoad) { setStatus(proc, { ...counters, ...fallbackStatus([disAtLoad]) }); return proc; }
    if (bad) { setStatus(proc, { ...counters, ...fallbackStatus([bad]) }); return proc; }
    setStatus(proc, () => {
      const dis = transformersDisableReason();
      if (dis) return { ...counters, ...fallbackStatus([dis]) };
      return liveNet(id) ? acceleratedStatus(counters) : { ...counters, ...fallbackStatus([NO_LIVE]) };
    });
    const status = counters;
    const orig = proc._call.bind(proc);
    const note = (why) => { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); };
    proc._call = async function (audio, ...rest) {
      const acc = liveNet(id);
      let why = wespProcWhy(acc, audio, rest);
      if (!why) {
        try {
          const { emb, feats } = await acc.serial(() => acc.net.run(audio, { features: true }));
          if (!emb.every(Number.isFinite)) throw new Error('non-finite embedding');
          const t = new T.Tensor('float32', feats, [1, feats.length / 80, 80]);
          MADE.set(t, { emb, copy: feats.slice() });
          status.calls.accelerated++;
          return { input_features: t };
        } catch (e) { throwIfStrict(tinyfused, `AutoProcessor ${id}`, e); why = 'accelerated path failed: ' + short(e); }
      }
      note(why);
      return orig(audio, ...rest);
    };
    return proc;
  }
}
