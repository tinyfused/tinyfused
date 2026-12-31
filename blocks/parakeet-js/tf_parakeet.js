// @tinyfused/parakeet — opt-in beside parakeet.js: `npm i parakeet.js@1.4.4 @tinyfused/parakeet`, then import fromHub
// from '@tinyfused/parakeet' where you want acceleration. Every export is the app's own parakeet.js (peer dependency,
// exact pin 1.4.4 = the tested version); fromHub() is wrapped. 0.3.1 (install model of 11-30 / DIRECTION §2): parakeet.js
// exports no version constant, so the runtime check is its API shape (parakeet_version.js); any other shape → the
// original, with a reason.
// SPDX-License-Identifier: MIT
// (tinyfused code; parakeet.js is MIT (ysdede), used unchanged.)
//
// WASM v3 keeps the original model and supplies position products to its encoder.
// WebGPU: fromHub('parakeet-tdt-0.6b-v3' | 'ysdede/parakeet-tdt-0.6b-v3-onnx', { backend: 'webgpu' | 'webgpu-hybrid',
// encoderQuant: fp32 | fp16 | unset, decoderQuant: int8 | fp32 | unset, … }) on a WebGPU adapter (with or without
// shader-f16 / subgroups since 0.3.1: u16x and noSG profiles) → model.transcribe(pcm16k, 16000, opts) runs tinyfused's Parakeet WebGPU kernels (v0.6 rc) when opts ask for
// the plain transcript (parakeet.js's early-exit branch: returnTimestamps false, returnConfidences false, no decoder state,
// frameStride 1, no precomputed features, no token-id / frame / log-prob outputs) and returns that branch's shape:
// { utterance_text, words: [], metrics, is_final: true }. Any other call, method or property → the original model,
// loaded on first use (a second download). Reasons in model.tinyfused.
import { eligible, loadWasm } from './wasm/load.js';
import * as P from 'parakeet.js';
import { loadParakeet } from './parakeet_webgpu.js';
import { deviceEnd, lostReason } from './gpu_work.mjs';
import { parakeetDisableReason, versionReason } from './parakeet_version.js';

export * from 'parakeet.js';

// The tested parakeet.js (1.4.4) by its API shape: parakeet_version.js.
export { TESTED_PARAKEET_JS } from './parakeet_version.js';
const VERSION_REASON = versionReason(P);

/* E879 (dev): v2 = the same kernels with its own vocabulary (read from the file); each id → the weights it was gated on */
const WEIGHTS = {
  v3: { repo: 'ysdede/parakeet-tdt-0.6b-v3-onnx', revision: 'e5356bf6e24bdb7a269536b0e9e7869bc034b893' },
  v2: { repo: 'ysdede/parakeet-tdt-0.6b-v2-onnx', revision: 'db4a768f5795e0f508187a34241fbeeef6ebb0d3' },
};
const ID_WEIGHTS = { 'parakeet-tdt-0.6b-v3': 'v3', 'ysdede/parakeet-tdt-0.6b-v3-onnx': 'v3', 'parakeet-tdt-0.6b-v2': 'v2', 'ysdede/parakeet-tdt-0.6b-v2-onnx': 'v2' };
const ACCEL_IDS = new Set(Object.keys(ID_WEIGHTS));
/* The names the accelerated model forwards to the original: parakeet.js's own ParakeetModel methods (read off its
   prototype; the version gate guarantees it is the tested 1.4.4 shape before any accelerated model exists). */
const originalMethods = () => {
  const proto = (P.ParakeetModel && P.ParakeetModel.prototype) || {};
  return new Set(Object.getOwnPropertyNames(proto).filter((k) => k !== 'constructor' && typeof proto[k] === 'function'));
};
/* The public ones among them that answer at once. They need the model's settings and not its sessions. */
const IMMEDIATE = ['getPreprocessorBackend', 'setPreprocessorBackend', 'resetMelCache', 'clearIncrementalCache', 'getFrameTimeStride', 'frameToTime',
  'getStreamingConstants', 'endProfiling'];
/* parakeet.js's own model object with the settings that its fromUrls would give it, and no session. */
function withoutSessions(vocab, { subsampling, windowStride, nMels, preprocessorBackend = 'js' }) {
  const blank = vocab.indexOf('<blk>'), js = preprocessorBackend === 'js';
  return new P.ParakeetModel({
    tokenizer: { blankId: blank < 0 ? 1024 : blank }, encoderSession: null, joinerSession: null, ort: { Tensor: class {} }, subsampling, windowStride, nMels,
    preprocessor: js ? new P.JsPreprocessor({ nMels: nMels || 128 }) : {},
  });
}
const PLAIN_KEYS = new Set(['returnTimestamps', 'returnConfidences', 'temperature', 'debug', 'enableProfiling', 'skipCMVN', 'frameStride',
  'previousDecoderState', 'returnDecoderState', 'timeOffset', 'returnTokenIds', 'returnFrameIndices', 'returnLogProbs', 'returnTdtSteps',
  'prefixSamples', 'precomputedFeatures', '_skipAudioValidation']);

// E686: parakeet.js 1.4.4 transcribe()'s full path for returnTimestamps: true, returnConfidences: false, timeOffset 0,
// ported from its source (MIT, ysdede): token time = [t·TS, min(Tenc, t + max(1, step > 0 ? step : 1))·TS],
// TS = subsampling (8) · windowStride (0.01); words split on '▁'; word confidence 0 (no confidences requested);
// rounding toFixed(3) as the original. r.tokens = [{ id, t (encoder frame), dur (TDT step) }], r.T = encoder frames.
function timestampShape(r, vocab) {
  const TS = 8 * 0.01, Tenc = r.T, words = [], tokens = [];
  let cur = '', ws = 0, we = 0;
  const push = () => { words.push({ text: cur, start_time: +ws.toFixed(3), end_time: +we.toFixed(3), confidence: +(0).toFixed(4) }); };
  for (const tk of r.tokens) {
    const raw = vocab[tk.id];
    if (raw === '<blk>') continue;
    const durFrames = tk.dur > 0 ? tk.dur : 1, endFrame = Math.min(Tenc, tk.t + Math.max(1, durFrames));
    const ts = [0 + tk.t * TS, 0 + endFrame * TS];
    const isWordStart = raw.startsWith('▁'), cleanTok = isWordStart ? raw.slice(1) : raw;
    tokens.push({ token: cleanTok, raw_token: raw, is_word_start: isWordStart, start_time: +ts[0].toFixed(3), end_time: +ts[1].toFixed(3) });
    if (isWordStart) { if (cur) push(); cur = cleanTok; ws = ts[0]; we = ts[1]; }
    else { cur += cleanTok; we = ts[1]; }
  }
  if (cur) push();
  return { utterance_text: r.text, words, tokens, confidence_scores: { overall_log_prob: null, frame: null, frame_avg: null } };
}

/* rc.2 (run 143): the path is reported once per fromHub() call on the console (release contract), and on .tinyfused */
function announce(id, accelerated, reasons = [], kernels = 'WebGPU kernels') {
  try { console.info(`tinyfused parakeet: ${id}: ${accelerated ? `accelerated (tinyfused ${kernels})` : 'original parakeet.js'}${reasons.length ? ' (' + reasons.join('; ') + ')' : ''}`); } catch (_) {}
}

// The original's `.tinyfused` (types/index.d.ts): always with the reasons, joined in `reason`.
const originalStatus = (reasons) => ({ accelerated: false, path: 'parakeet.js', reason: reasons.join('; '), reasons });

async function settleAll(tasks) {
  const results = await Promise.allSettled(tasks.map(async (fn) => fn()));
  const failed = results.find((r) => r.status === 'rejected');
  if (failed) throw failed.reason;
}

function createIdleGate() {
  let closed = false, active = 0, idleP = null, drain = null;
  return {
    isClosed: () => closed,
    close() { closed = true; },
    enter() { active++; },
    leave() {
      if (--active === 0 && drain) { const r = drain; drain = idleP = null; r(); }
    },
    waitIdle() {
      return active ? (idleP ??= new Promise((r) => { drain = r; })) : Promise.resolve();
    },
  };
}

async function releaseModelResources(model, seen) {
  if (!model || seen.has(model)) return;
  seen.add(model);
  if (typeof model.dispose === 'function') {
    await model.dispose();
    return;
  }
  const sessions = [...new Set([model.encoderSession, model.joinerSession])].filter((s) => typeof s?.release === 'function');
  await settleAll(sessions.map((s) => () => s.release()));
}

async function disposeWebGpu(gate, asr, takePending, fallbacks, released) {
  gate.close();
  await gate.waitIdle();
  const tasks = [() => { try { asr.device.destroy(); } catch (_) {} }];
  const pending = takePending();
  if (pending) {
    const m = await pending.catch(() => null);
    if (m) fallbacks.add(m);
  }
  const list = [...fallbacks];
  fallbacks.clear();
  for (const m of list) tasks.push(() => releaseModelResources(m, released));
  await settleAll(tasks);
}

const hasStreamingOpt = (o) => Boolean(o.previousDecoderState || o.returnDecoderState || o.prefixSamples);
const hasFeatureOpt = (o) => (o.frameStride ?? 1) !== 1 || Boolean(o.precomputedFeatures || o.skipCMVN) || (o.temperature ?? 1.0) !== 1.0;
const hasExtraOutputs = (o) => Boolean(o.returnTokenIds || o.returnFrameIndices || o.returnLogProbs || o.returnTdtSteps);

function optionSkipReasons(o) {
  const why = [];
  if (o.returnConfidences) why.push('confidences');   // E686: returnTimestamps alone is accelerated (full-path shape below)
  if (hasStreamingOpt(o)) why.push('streaming state');
  if (hasFeatureOpt(o)) why.push('decoding / feature options');
  if (hasExtraOutputs(o)) why.push('extra outputs');
  if (o.timeOffset) why.push('timeOffset');
  if (Object.keys(o).some((k) => !PLAIN_KEYS.has(k))) why.push('unknown options');
  return why;
}

function audioSkipReason(audio) {
  if (!(audio instanceof Float32Array)) return 'audio is not a Float32Array';
  if (audio.length === 0) return 'empty audio';
  return audio.length > 80 * 16000 ? 'audio > 80 s' : null;
}

function transcribeSkipReasons(audio, sampleRate, o, status) {
  const why = [];
  const disabled = parakeetDisableReason();
  if (disabled) why.push(disabled);
  why.push(...optionSkipReasons(o));
  if (sampleRate !== 16000) why.push(`sampleRate ${sampleRate}`);
  const audioWhy = audioSkipReason(audio);
  if (audioWhy) why.push(audioWhy);
  if (!status.accelerated) why.push(status.reason);
  return why;
}

function buildMetrics(o, total, len) {
  const { debug = false, enableProfiling = true } = o;
  if (!debug && !enableProfiling) return null;
  /* parakeet.js's early-exit shape; metrics: parakeet.js reports per-stage times — ours are fused, so only the
     total and rtf are filled (rtf = processing time / audio duration; whether parakeet.js defines rtf the same
     way is not checked) */
  return { preprocess_ms: null, encode_ms: null, decode_ms: null, total_ms: total, rtf: total / 1000 / (len / 16000), tinyfused: true };
}

function formatTranscript(r, vocab, metrics, returnTimestamps) {
  if (!returnTimestamps) return { utterance_text: r.text, words: [], metrics, is_final: true };
  return { ...timestampShape(r, vocab), metrics, is_final: true };
}

function snapshotTranscribeOpts(o) {
  if (!o || typeof o !== 'object') return o;
  const snap = { ...o };
  for (const k of PLAIN_KEYS) {
    if (!Object.hasOwn(snap, k) && k in o) snap[k] = o[k];
  }
  return snap;
}

async function runWebGpuTranscribe(asr, status, note, getOriginal, audio, sampleRate, o) {
  const snap = snapshotTranscribeOpts(o);
  const why = transcribeSkipReasons(audio, sampleRate, snap, status);
  if (why.length) { note(why.join('; ')); return (await getOriginal()).transcribe(audio, sampleRate, snap); }
  try {
    const t0 = performance.now();
    const r = await asr.transcribe(audio);
    if (!status.accelerated) throw new Error(status.reason);   // the GPU refused another call while this one waited or ran
    const total = performance.now() - t0; status.calls.accelerated++;
    const metrics = buildMetrics(snap, total, audio.length);
    return formatTranscript(r, asr.vocab, metrics, Boolean(snap.returnTimestamps));
  } catch (e) {
    note('accelerated path failed: ' + String(e?.message || e).slice(0, 200));
    return (await getOriginal()).transcribe(audio, sampleRate, snap);
  }
}

function baseHubReasons(repoIdOrModelKey, tinyfused) {
  const reasons = [];
  if (VERSION_REASON) reasons.push(VERSION_REASON);   // first, before any tinyfused request
  const disabled = parakeetDisableReason();
  if (disabled) reasons.push(disabled);
  if (tinyfused.accelerate === false) reasons.push('tinyfused.accelerate is false');
  if (!ACCEL_IDS.has(repoIdOrModelKey)) reasons.push(`model ${repoIdOrModelKey} (accelerated: ${[...ACCEL_IDS].join(', ')})`);
  return reasons;
}

function webGpuOptionReasons(opts) {
  const reasons = [];
  if (!['webgpu', 'webgpu-hybrid'].includes(opts.backend)) reasons.push(`backend ${opts.backend} (accelerated: webgpu, webgpu-hybrid)`);
  if (![undefined, 'fp32', 'fp16'].includes(opts.encoderQuant)) reasons.push(`encoderQuant ${opts.encoderQuant}`);
  if (![undefined, 'int8', 'fp32'].includes(opts.decoderQuant)) reasons.push(`decoderQuant ${opts.decoderQuant}`);
  return reasons;
}

async function fallbackToOriginalHub(repoIdOrModelKey, opts, reasons) {
  announce(repoIdOrModelKey, false, reasons);
  /* 0.3.1 (E943): on Chrome / Vulkan NVIDIA (no shader-f16) parakeet.js with encoderQuant 'fp16' hung > 900 s, bundled
     and not, in our runs (ORT "Invalid ShaderModule"). We still hand the call over unchanged (the original decides), but
     say so once; encoderQuant 'fp32' works there. */
  if (opts.encoderQuant === 'fp16' && reasons.some((r) => r.includes('shader-f16'))) {
    try { console.warn("tinyfused parakeet: this adapter has no 'shader-f16'; parakeet.js with encoderQuant 'fp16' did not finish on such adapters in our tests (Chrome / Vulkan, NVIDIA). encoderQuant 'fp32' works there."); } catch (_) {}
  }
  const m = await P.fromHub(repoIdOrModelKey, opts);
  // Forward even a non-model return unchanged (e.g. upstream's mocked fromUrls).
  if (Object.isExtensible(m)) m.tinyfused = originalStatus(reasons);
  return m;
}

function profileReasons(asr) {
  const out = [];
  if (asr.path.includes('noSG')) out.push('subgroups-free profile');
  if (asr.u16x) out.push('no-shader-f16 profile');
  return out;
}

function makeOriginalLoader(repoIdOrModelKey, opts, fallbacks, settledBox) {
  let original = null;
  const load = () => (original ??= P.fromHub(repoIdOrModelKey, opts).then((model) => {
    if (model) fallbacks.add(model);
    const backend = settledBox.cur.getPreprocessorBackend();
    if (model.getPreprocessorBackend() !== backend) model.setPreprocessorBackend(backend);   // chosen before the load
    settledBox.cur = model;
    return model;
  }).catch((e) => { original = null; throw e; }));
  const takePending = () => { const p = original; original = null; return p; };
  return { load, takePending };
}

function makeGuardedRunner(gate) {
  return async (fn) => {
    if (gate.isClosed()) throw new Error('Parakeet model disposed');
    gate.enter();
    try { return await fn(); } finally { gate.leave(); }
  };
}

function makeModelProxy(own, note, getOriginal, runGuarded) {
  const forwarded = originalMethods();
  return new Proxy(own, {
    get(t, k) {
      if (k in t) return t[k];
      if (typeof k === 'symbol' || !forwarded.has(k)) return undefined;
      return (...args) => runGuarded(async () => { note(`method ${k}`); return (await getOriginal())[k](...args); });
    },
  });
}

function wrapWebGpuModel(repoIdOrModelKey, opts, asr, decoderQuant) {
  announce(repoIdOrModelKey, true, profileReasons(asr));   // E1043 / E842: profile visible
  const fallbacks = new Set(), released = new WeakSet();
  const settledBox = { cur: withoutSessions(asr.vocab, opts) };   // `settledBox.cur` answers IMMEDIATE: the original itself, once loaded
  const origLoader = makeOriginalLoader(repoIdOrModelKey, opts, fallbacks, settledBox);
  // 0.3.1: `path` / `reason` = the release contract's names; `kernels` = what rc.2 called `path` (asr.path)
  const status = { accelerated: true, path: 'tinyfused', reason: null, reasons: [], calls: { accelerated: 0, original: 0 }, fallbacks: [], kernels: asr.path, decoderQuant, version: asr.version };
  const note = (why) => { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); };
  // review R2 N3: a lost device (driver reset, destroy(), dispose()) is the one transition to the original, in place so
  // held references see it; later calls go straight to parakeet.js
  if (asr.device?.lost) deviceEnd(asr.device).then((info) => Object.assign(status, originalStatus([lostReason(info)])));
  const gate = createIdleGate(), runGuarded = makeGuardedRunner(gate);
  let disposeP = null;
  const own = {
    tinyfused: status,
    transcribe(audio, sampleRate, o = {}) {
      return runGuarded(() => runWebGpuTranscribe(asr, status, note, origLoader.load, audio, sampleRate, o));
    },
    dispose() {
      return (disposeP ??= disposeWebGpu(gate, asr, origLoader.takePending, fallbacks, released));
    },
  };
  for (const k of IMMEDIATE) own[k] = (...args) => settledBox.cur[k](...args);
  const model = makeModelProxy(own, note, origLoader.load, runGuarded);
  own.createStreamingTranscriber = (options) => new P.StatefulStreamingTranscriber(model, options);   // its chunks go through our transcribe()
  return model;
}

async function loadWasmHub(repoIdOrModelKey, opts) {
  const { model, reason } = await loadWasm(P, repoIdOrModelKey, opts);
  if (reason) model.tinyfused = originalStatus([reason]);
  announce(repoIdOrModelKey, !reason, model.tinyfused.reasons, 'WASM SIMD position projections');
  return model;
}

async function tryLoadWebGpuAsr(repoIdOrModelKey, tinyfused, decoderQuant, reasons) {
  // v0.2: lazyPos = E685 bucketed linear_pos tables (tokens bitwise vs the full table, 75 MB vs 201 MB at ≤ 10 s clips)
  // v0.2.0-rc.3: lazyAct = E840 activation buffers sized for 10 s and grown on demand (76 / 76 identical; GPU peak −414 MB)
  // 0.3.1 (E842 merged): u16x 'auto' = adapters without shader-f16 (Chrome on Linux / NVIDIA) run f32 math with the f16
  // weights read as u32 pairs; tinyfused.u16x = true / false forces it (testing on adapters that have shader-f16).
  const u16x = tinyfused.u16x === undefined ? 'auto' : !!tinyfused.u16x;
  const decoderWeights = decoderQuant === 'fp32' ? 'f32' : 'i8';
  try {
    return await loadParakeet({ ...WEIGHTS[ID_WEIGHTS[repoIdOrModelKey]], lazyPos: true, lazyAct: true, u16x, decoderWeights });
  } catch (e) {
    reasons.push('tinyfused load failed: ' + String(e?.message || e).slice(0, 200));
    return null;
  }
}

export async function fromHub(repoIdOrModelKey, options = {}) {
  const { tinyfused: tfIn, ...opts } = options || {};
  const tinyfused = tfIn && typeof tfIn === 'object' ? tfIn : {};   // missing, null or not an object: no settings
  const reasons = baseHubReasons(repoIdOrModelKey, tinyfused);
  if (!reasons.length && ID_WEIGHTS[repoIdOrModelKey] === 'v3' && eligible(P, opts)) {
    return loadWasmHub(repoIdOrModelKey, opts);
  }
  reasons.push(...webGpuOptionReasons(opts));
  const { decoderQuant = 'int8' } = opts;   // the default of parakeet.js
  const asr = reasons.length ? null : await tryLoadWebGpuAsr(repoIdOrModelKey, tinyfused, decoderQuant, reasons);
  if (!asr) return fallbackToOriginalHub(repoIdOrModelKey, opts, reasons);
  return wrapWebGpuModel(repoIdOrModelKey, opts, asr, decoderQuant);
}
