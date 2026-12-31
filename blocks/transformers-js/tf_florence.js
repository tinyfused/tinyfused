// SPDX-License-Identifier: MIT
// Florence2ForConditionalGeneration on transformers.js 4.3.2. The SDK
// constructs the model, owns its sessions, and handles unsupported calls.
// Explicit CPU/WASM FP32 replaces only encode_image for a matching vision file.
// WebGPU also verifies the SDK decoder, embeddings, encoder and generation
// profile before loading separate WGSL weights. On shader-f16 adapters it
// uses DaViT, BART and greedy decoding with no-repeat-3-gram and forced BOS/EOS.
// One image, 1..63 text tokens, all-one attention mask and 1..270 new tokens.
// The output is an int64 Tensor including the initial decoder token.
import * as T from '@huggingface/transformers';
import { cpu, validImage } from './florence/inputs.js';
import { sdkSource } from './florence/source.js';
import { verified, sdkWeights } from './florence/checkpoint.js';
import {
  short,
  fallbackStatus,
  loadGuards,
  acceleratedStatus,
  announce,
  ownDevice,
  watchDeviceLost,
  setStatus,
  tfOptions,
  pipelineLifetime,
  throwIfStrict,
  transformersDisableReason,
} from './tf_status.js';
import { gemm3, packKN } from './slimsam_kernels.js';
import { parseOnnx } from './fl_onnx_inits.js'; // = florence-m4-r1/onnx_inits.js (renamed: the embedders own onnx_inits.js)
import { parseOnnxRaw } from './fl_onnx_raw.js'; // E1116: f16 tensors kept raw (f32 .data widened lazily, exactly as parseOnnx)
import { buildVision } from './fl_davit.js';
import { mapLinears, buildEncoder } from './fl_bart.js';
import { mapDecoder, buildDecoder } from './fl_dec.js';
import { makePrep, isRaw, rawGather } from './fl_prep.js';

// Pinned (run 280): the commit `main` pointed to for every E1023 / E1035 run (lastModified 2025-05-08; licence MIT).
export const FLORENCE_MODELS = {
  'onnx-community/Florence-2-base-ft': { rev: 'e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f' },
};
const D = 768,
  V = 51289,
  LENC = 640,
  TMAX = 272,
  NIMG = 577;
// E1035b: the Florence processor also returns original_sizes / reshaped_input_sizes (image bookkeeping); the docs example
// spreads them into generate(), and the original's generate does not use them — accepted and ignored here too.
const GEN_KEYS = new Set([
  'input_ids',
  'pixel_values',
  'attention_mask',
  'max_new_tokens',
  'original_sizes',
  'reshaped_input_sizes',
]);

// dtype unset on webgpu = fp32 in transformers.js 4.3.2 (utils/dtypes.js: DEFAULT_DEVICE_DTYPE fp32; only wasm maps to
// q8; the model's config.json has no transformers.js_config) → the same files as dtype 'fp32' (E1035c, run 280).
const isFp32 = (d) =>
  d === undefined ||
  d === 'fp32' ||
  (d && typeof d === 'object' && Object.values(d).length > 0 && Object.values(d).every((v) => v === 'fp32'));

// The SDK retains its FP32 sessions for replay. WGSL additionally reads
// 543,656,718 bytes by default and restores the converted entries using
// fl_f16_patch.json. Explicit tinyfused.weights='fp32' skips that patch.
const FILES = {
  f16: [
    'vision_encoder_fp16.onnx',
    'embed_tokens_fp16.onnx',
    'encoder_model_fp16.onnx',
    'decoder_model_fp16.onnx',
  ],
  fp32: ['vision_encoder.onnx', 'embed_tokens.onnx', 'encoder_model.onnx', 'decoder_model.onnx'],
};
async function patchFor(id, weights) {
  let P = null,
    weightsNote = null;
  if (weights === 'f16') {
    // a host without JSON import attributes (or a bundler that drops the file) → the fp32 files: same values, 2× bytes
    try {
      P = (await import('./fl_f16_patch.json', { with: { type: 'json' } })).default;
    } catch (e) {
      weights = 'fp32';
      weightsNote = `fp16 patch not loadable (${short(e)}); fp32 files used`;
    }
    if (P && P.rev !== FLORENCE_MODELS[id].rev) throw new Error('fp16 patch revision mismatch');
  }
  return { P, format: weights, weightsNote };
}

function embeddings(G, embRec) {
  let tab = null,
    embGpu = null,
    gather;
  if (isRaw(embRec)) {
    embGpu = G.table(embRec);
    gather = rawGather(embRec, D);
  } else {
    tab = embRec.data;
    gather = (ids) => {
      const pe = new Float32Array(ids.length * D);
      ids.forEach((t, i) => pe.set(tab.subarray(t * D, t * D + D), i * D));
      return pe;
    };
  }
  return { tab, embGpu, gather };
}

async function loadAccelerated(id, weights = 'f16') {
  const ad = await navigator.gpu.requestAdapter();
  if (!ad) throw new Error('no adapter');
  if (!ad.features.has('shader-f16')) throw new Error('adapter without shader-f16');
  if (typeof Float16Array === 'undefined') throw new Error('no Float16Array');
  const desc = {
    requiredFeatures: ['shader-f16'],
    requiredLimits: {
      maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize,
      maxBufferSize: ad.limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: ad.limits.maxComputeWorkgroupStorageSize,
    },
  };
  return ownDevice(ad, desc, async (dev) => {
    const base = `https://huggingface.co/${id}/resolve/${FLORENCE_MODELS[id].rev}/onnx/`;
    const get = async (f) => {
      const getFile = typeof T.env.fetch === 'function' ? T.env.fetch : fetch;
      const r = await getFile(base + f);
      if (!r.ok) throw new Error(`${f} ${r.status}`);
      return verified(f, new Uint8Array(await r.arrayBuffer()));
    };
    const { P, format, weightsNote } = await patchFor(id, weights);
    return prepare(dev, get, P, format, weightsNote);
  });
}

async function prepare(dev, get, P, weights, weightsNote) {
  const names = FILES[weights];
  // E1117 / E1118: the fp16 files are parsed raw and the vision / encoder linear weights go up as their file f16 bits
  // (patched elements = the f16 of the patched f32), byte-identical to the f16 → f32 → f16 round trip; fp32 files as before
  const pp = (u8, f) => (P ? parseOnnxRaw(u8, P.files[f]) : parseOnnx(u8, null));
  const [vB, eB, encB, decB] = await Promise.all(names.map(get));
  const vis = buildVision(dev, pp(vB, names[0]), { gemm3, packKN, st: 'w16', caScale: 'onnx', raw: true });
  const EW = pp(eB, names[1]);
  const embRec = Object.values(EW.named)
    .concat(EW.anon)
    .find((r) => r.dims.length === 2 && r.dims[1] === D);
  const encM = mapLinears(encB, pp(encB, names[2]));
  // E1116 / E1119: with the fp16 files, the decoder weights and the f32 token table are built on the GPU from the file f16
  // bits (fl_prep.js; byte-identical to the JS path), and the prompt rows are widened on the CPU row by row
  const G = P ? makePrep(dev) : null;
  const { tab, embGpu, gather } = embeddings(G, embRec);
  const dec = buildDecoder(dev, mapDecoder(decB, pp(decB, names[3])), {
    gemm3,
    Lenc: LENC,
    V,
    Tmax: TMAX,
    st: 'f16',
    xsplit: true,
    embTable: tab,
    embGpu,
    prep: G,
  });
  await G?.submit();
  return { dev, vis, gather, encM, dec, encoder: null, weights, weightsNote, raw: Boolean(P) };
}

function validIds(ids) {
  return (
    cpu(ids, 'int64') &&
    ids.dims.length === 2 &&
    ids.dims[0] === 1 &&
    ids.dims[1] >= 1 &&
    ids.dims[1] <= LENC - NIMG &&
    ids.data.length === ids.dims[1] &&
    ids.data.every((x) => x >= 0n && x < BigInt(V))
  );
}

function validMask(mask, ids) {
  return (
    cpu(mask, 'int64') &&
    mask.dims.join() === ids.dims.join() &&
    mask.data.length === ids.data.length &&
    mask.data.every((x) => x === 1n)
  );
}

function invalidOptions(o) {
  if (!o || Object.getPrototypeOf(o) !== Object.prototype) return 'call shape';
  for (const key of Reflect.ownKeys(o)) {
    if (!GEN_KEYS.has(key)) return 'option ' + String(key);
    if (!('value' in Object.getOwnPropertyDescriptor(o, key))) return 'accessor ' + key;
  }
}

function unsupported(o) {
  const shape = invalidOptions(o);
  if (shape) return shape;
  const { input_ids: ids, attention_mask: mask, pixel_values: pixels } = o;
  if (!validIds(ids)) return 'input_ids';
  if (!validImage(pixels)) return 'pixel_values';
  if (!validMask(mask, ids)) return 'attention_mask';
  if (!Number.isInteger(o.max_new_tokens) || o.max_new_tokens < 1 || o.max_new_tokens > TMAX - 2)
    return 'max_new_tokens';
}

function generationState(model) {
  try {
    return JSON.stringify([model.config, model.configs?.generation_config]);
  } catch {
    return null;
  }
}

function releaseEncoder(acc) {
  if (!acc.encoder) return;
  const { buffers } = acc.encoder;
  acc.encoder = null;
  for (const buffer of buffers) buffer.destroy();
}

// Runs inside the generation queue. Keep ownership of partially allocated
// buffers so a failed build or readback releases them before the next call.
function encoderFor(acc, length) {
  if (acc.encoder?.length === length) return acc.encoder.model;
  releaseEncoder(acc);
  const buffers = [];
  acc.encoder = { length, buffers };
  function createBuffer(desc) {
    const buffer = acc.dev.createBuffer(desc);
    buffers.push(buffer);
    return buffer;
  }
  acc.encoder.model = buildEncoder(acc.dev, acc.encM, length, {
    gemm3, st: 'w16', att: 3, qEpi: true, raw: acc.raw, createBuffer,
  });
  return acc.encoder.model;
}

async function generateGpu(acc, o) {
  const ids = Array.from(o.input_ids.data, Number),
    L = NIMG + ids.length;
  const E = encoderFor(acc, L);
  const pe = acc.gather(ids);
  const feat = await acc.vis.run(
    o.pixel_values.data instanceof Float32Array ? o.pixel_values.data : new Float32Array(o.pixel_values.data),
  );
  const emb = new Float32Array(L * D);
  emb.set(feat, 0);
  emb.set(pe, NIMG * D);
  await acc.dec.prefill(await E.run(emb), L);
  const maxLen = 1 + o.max_new_tokens;
  const out = (await acc.dec.generate(maxLen, 8, maxLen)).ids;
  return new T.Tensor(
    'int64',
    BigInt64Array.from(out, (v) => BigInt(v)),
    [1, out.length],
  );
}

function selectRoute({ original, acc, id, tinyfused, status, initial, toOriginal }) {
  let busy = Promise.resolve();
  const { sessions = {} } = original;
  const entries = Object.entries(sessions);
  return async (...args) => {
    const dis = transformersDisableReason();
    if (dis) return toOriginal(dis, args);
    if (!status.accelerated) return toOriginal(status.reason, args);
    if (generationState(original) !== initial || !initial) return toOriginal('generation settings', args);
    if (entries.some(([name, session]) => original.sessions?.[name] !== session))
      return toOriginal('modified SDK sessions', args);
    const o = args[0],
      reason = args.length === 1 ? unsupported(o) : 'call shape';
    if (reason) return toOriginal(reason, args);
    const p = busy.then(() => generateGpu(acc, o));
    busy = p.catch(() => releaseEncoder(acc));
    try {
      const r = await p;
      status.calls.accelerated++;
      return r;
    } catch (e) {
      throwIfStrict(tinyfused, `Florence2ForConditionalGeneration ${id}`, e);
      return toOriginal(`accelerated path failed: ${short(e)}`, args);
    }
  };
}

function makeModel(id, original, acc, tinyfused) {
  const { generate, dispose } = original;
  const initial = generationState(original);
  const lifetime = pipelineLifetime(async () => {
    let released;
    try {
      releaseEncoder(acc);
      acc.dev.destroy();
    } finally {
      released = await dispose.call(original);
    }
    return released;
  });
  const status = acceleratedStatus({
    backend: 'webgpu',
    calls: { accelerated: 0, original: 0 },
    fallbacks: [],
    weights: acc.weights === 'f16' ? 'fp16 files + exact patch' : 'fp32 files',
  });
  if (acc.weightsNote) status.weightsNote = acc.weightsNote;
  watchDeviceLost(acc.dev, status);
  const toOriginal = async (why, args) => {
    status.calls.original++;
    if (status.fallbacks.length < 20) status.fallbacks.push(why);
    return generate.apply(original, args);
  };
  const route = selectRoute({ original, acc, id, tinyfused, status, initial, toOriginal });
  original.generate = async function (inputs) {
    if (this !== original) return generate.apply(this, arguments);
    return lifetime.run(() => route(...arguments));
  };
  original.dispose = lifetime.dispose;
  setStatus(original, status);
  return original;
}

function eligibility(id, opts, tinyfused) {
  const reasons = [];
  for (const key of Object.keys(opts)) {
    if (!['device', 'dtype', 'revision', 'progress_callback'].includes(key)) reasons.push(key);
  }
  if (tinyfused.accelerate === false) reasons.push('tinyfused.accelerate is false');
  if (!FLORENCE_MODELS[id]) reasons.push('unsupported Florence model ' + id);
  else checkFormat(id, opts, reasons);
  return reasons;
}

function checkFormat(id, opts, reasons) {
  if (opts.device !== 'webgpu') reasons.push(`device ${opts.device} (accelerated: 'webgpu')`);
  if (!isFp32(opts.dtype)) reasons.push(`dtype ${JSON.stringify(opts.dtype)} (accelerated: fp32)`);
  if (opts.revision !== undefined && opts.revision !== 'main' && opts.revision !== FLORENCE_MODELS[id].rev)
    reasons.push(`revision ${opts.revision}`);
}

async function tryGpu(id, source, original, tinyfused, reasons) {
  let acc = null;
  if (!reasons.length) reasons.push(...(await loadGuards(T, source.options)));
  if (!reasons.length) {
    try {
      await sdkWeights(T, source, original, FLORENCE_MODELS[id].rev);
      acc = await loadAccelerated(id, tinyfused.weights === 'fp32' ? 'fp32' : 'f16');
    } catch (e) {
      reasons.push(`tinyfused load failed: ${short(e)}`);
    }
  }
  return acc;
}

async function wasmModel(id, opts, tinyfused) {
  let implementation;
  try {
    implementation = await import('./florence/wasm.js');
  } catch (error) {
    const original = await T.Florence2ForConditionalGeneration.from_pretrained(id, opts);
    const reasons = [`Florence WASM module failed to load: ${short(error)}`];
    announce('Florence2ForConditionalGeneration', id, false, reasons);
    setStatus(original, fallbackStatus(reasons));
    return original;
  }
  return implementation.load(id, opts, tinyfused, FLORENCE_MODELS[id].rev);
}

export class Florence2ForConditionalGeneration {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    // The SDK runs a model without a device on its CPU provider.
    const onCpu = opts.device == null || ['cpu', 'wasm'].includes(opts.device);
    if (tinyfused.accelerate !== false && FLORENCE_MODELS[id] && onCpu) {
      return wasmModel(id, opts, tinyfused);
    }
    const reasons = eligibility(id, opts, tinyfused);
    const source = reasons.length ? { options: opts } : sdkSource(T.env, id, opts);
    const original = await T.Florence2ForConditionalGeneration.from_pretrained(id, source.options);
    const acc = await tryGpu(id, source, original, tinyfused, reasons);
    if (!acc) {
      announce('Florence2ForConditionalGeneration', id, false, reasons);
      setStatus(original, fallbackStatus(reasons));
      return original;
    }
    announce('Florence2ForConditionalGeneration', id, true);
    return makeModel(id, original, acc, tinyfused);
  }
}
