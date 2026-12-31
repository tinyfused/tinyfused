// tinyfused — cross-encoder/ms-marco-MiniLM-L6-v2 reranker on WebGPU, rc v0.1 (public entry).
// SPDX-License-Identifier: MIT
// Weights: Xenova/ms-marco-MiniLM-L-6-v2 onnx/model_fp16.onnx (45.6 MB; the fp16 export of cross-encoder/ms-marco-
// MiniLM-L6-v2, Apache-2.0), read in the page; nothing redistributed. Kernels: emb_kernels.js (= tinyfused embedders
// r5, byte-identical) + ce_kernels.js. Config frozen from E500–E505: fma GEMMs with f16 multiplies, packed rows without
// padding, last layer on CLS rows only, attention with staged key validity at key chunk 32.
//   import { createCrossEncoder } from './msm.js';
//   const ce = await createCrossEncoder();                       // rejects with a plain message if WebGPU / f16 / subgroups are missing
//   const tok = await AutoTokenizer.from_pretrained(MODEL.tokenizer);   // transformers.js tokenizer (the model's own)
//   const ranked = await ce.rerank('what is a cross-encoder', passages, tok);   // [{ index, score }] best first
import { CrossEncoderGpu, CE_MODEL } from './ce_gpu.js';
import { ownDevice } from './tf_status.js';

export const MODEL = { id: 'Xenova/ms-marco-MiniLM-L-6-v2', rev: 'a09144355adeed5f58c8ed011d209bf8ee5a1fec', file: 'onnx/model_fp16.onnx', bytes: 45609313,
  source: 'cross-encoder/ms-marco-MiniLM-L6-v2', licence: 'apache-2.0', tokenizer: 'cross-encoder/ms-marco-MiniLM-L6-v2' };
export const MODEL_URL = `https://huggingface.co/${MODEL.id}/resolve/${MODEL.rev}/${MODEL.file}`;
// E800 (gated config, E798): the fp32 original itself — exact weights, f32 math; the only file read with f32Only.
export const MODEL32 = { id: 'cross-encoder/ms-marco-MiniLM-L6-v2', rev: '233902d25c440f23af6f7d6e94d2946bac0bee0a', file: 'onnx/model.onnx', licence: 'apache-2.0' };
export const MODEL32_URL = `https://huggingface.co/${MODEL32.id}/resolve/${MODEL32.rev}/${MODEL32.file}`;

// What this build needs, checked before anything is downloaded. → { ok, missing: [...], adapter }
// E803: { f32Only: true } (the gated config) has no f16 types in any kernel → shader-f16 is not needed.
export async function checkSupport({ f32Only = false } = {}) {
  const missing = [];
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, missing: ['WebGPU (navigator.gpu)'] };
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter(); } catch (e) {}
  if (!adapter) return { ok: false, missing: ['a WebGPU adapter'] };
  if (!f32Only && !adapter.features.has('shader-f16')) missing.push("the 'shader-f16' feature");
  // E1041 (run 281): `subgroups` is optional — without it (Safari 26.1) the attention uses its subgroups-free reductions
  const info = adapter.info || {};
  if (adapter.features.has('subgroups') && info.subgroupMinSize !== undefined && info.subgroupMinSize < 4) missing.push(`subgroups of at least 4 lanes (adapter minimum ${info.subgroupMinSize})`);
  if (adapter.limits.maxComputeWorkgroupStorageSize < 16384 || adapter.limits.maxStorageBuffersPerShaderStage < 9) missing.push('workgroup storage ≥ 16 KB and ≥ 9 storage buffers per stage');
  return { ok: missing.length === 0, missing, adapter };
}

// fetch the pinned fp16 file (with optional progress) → Uint8Array
export async function fetchModel(f = fetch, onProgress) {
  const r = await f(MODEL_URL);
  if (!r.ok) throw new Error(`model download failed: HTTP ${r.status}`);
  const total = Number(r.headers.get('content-length')) || 0;
  if (!r.body || !onProgress) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; onProgress(n, total); }
  const u8 = new Uint8Array(n); let o = 0; for (const p of parts) { u8.set(p, o); o += p.length; } return u8;
}

// createCrossEncoder({ device?, modelBytes?, fetch?, onProgress?, maxPairs? }) → { score, rerank, release, adapterInfo }
// score(ids, mask, tt, B, S): B right-padded pairs of S tokens as a tokenizer returns them (any integer typed array or
//   BigInt64Array [B·S]) → Promise<Float32Array [B]> logits (higher = more relevant; the model has no activation).
// rerank(query, passages, tokenizer) → [{ index, score }] sorted by score. Calls are serialised.
export async function createCrossEncoder(opts = {}) {
  if (opts.device) return buildCrossEncoder(opts.device, null, false, opts);
  const sup = await checkSupport({ f32Only: !!opts.f32Only });
  if (!sup.ok) throw new Error('tinyfused ms-marco-MiniLM: this browser / GPU lacks ' + sup.missing.join(', '));
  const adapter = sup.adapter, l = adapter.limits;
  // the device we create is ours: destroyed if the build fails, and by release()
  return ownDevice(adapter, { requiredFeatures: [...(adapter.features.has('shader-f16') ? ['shader-f16'] : []), ...(adapter.features.has('subgroups') ? ['subgroups'] : [])], requiredLimits: { maxStorageBuffersPerShaderStage: Math.min(10, l.maxStorageBuffersPerShaderStage), maxComputeWorkgroupStorageSize: l.maxComputeWorkgroupStorageSize,
    maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize /* E811: S up to ≈ 150 MB on ArguAna */ } },
  (device) => buildCrossEncoder(device, adapter, true, opts));
}

// fetch the pinned fp32 file → Uint8Array (a failed download names its status; it is never parsed as a model)
async function fetchModel32(f = fetch) {
  const r = await f(MODEL32_URL);
  if (!r.ok) throw new Error(`model download failed: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

async function buildCrossEncoder(device, adapter, owned, opts) {
  const u8 = opts.modelBytes || (opts.f32Only ? await fetchModel32(opts.fetch || fetch) : await fetchModel(opts.fetch || fetch, opts.onProgress));
  const m = await CrossEncoderGpu.create(device, u8, { model: CE_MODEL, maxB: opts.maxPairs || 64, ...(opts.f32Bytes ? { f32Bytes: opts.f32Bytes } : {}), ...(opts.f32Only ? { f32Only: true } : {}) });
  let busy = Promise.resolve(), released = false;
  async function score0(ids, mask, tt, B, S) {
    if (released) throw new Error('cross-encoder released');
    if (!(B >= 1 && B <= m.maxB && S >= 1 && S <= 512)) throw new Error(`unsupported call: B ${B} (1–${m.maxB}), S ${S} (1–512)`);
    if (ids.length !== B * S || mask.length !== B * S || tt.length !== B * S) throw new Error('ids / mask / tt length must be B·S');
    const pairs = [];
    for (let b = 0; b < B; b++) {
      let len = 0; while (len < S && Number(mask[b * S + len]) !== 0) len++;
      for (let t = len; t < S; t++) if (Number(mask[b * S + t]) !== 0) throw new Error('mask is not right-padded');
      if (len === 0) throw new Error('empty pair ' + b);
      const ib = [], tb = []; for (let t = 0; t < len; t++) { ib.push(Number(ids[b * S + t])); tb.push(Number(tt[b * S + t])); }
      pairs.push({ ids: ib, tt: tb });
    }
    return m.score(pairs);
  }
  const score = (ids, mask, tt, B, S) => { const p = busy.then(() => score0(ids, mask, tt, B, S)); busy = p.catch(() => {}); return p; };
  async function rerank(query, passages, tokenizer) {
    const e = tokenizer(new Array(passages.length).fill(query), { text_pair: passages, padding: true, truncation: true, max_length: 512 });
    const s = await score(e.input_ids.data, e.attention_mask.data, e.token_type_ids.data, passages.length, e.input_ids.dims[1]);
    return Array.from(s, (v, index) => ({ index, score: v })).sort((a, b) => b.score - a.score);
  }
  function release() { released = true; m.destroy(); if (owned) { try { device.destroy(); } catch (_) { /* already lost */ } } }
  return { device, score, rerank, release, w32Match: m.w32Match, attPath: m.attPath, matFallbacks: () => m.matFallbacks || 0, adapterInfo: adapter ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture } : null };
}
