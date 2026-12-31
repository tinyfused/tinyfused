// tinyfused — sentence embeddings on the CPU in the browser (WebAssembly SIMD + threads), one hand-written fused
// forward per model family (BERT: all-MiniLM-L6-v2, bge-small-en-v1.5, multilingual-e5-small at 384 wide;
// bge-base-en-v1.5 at 768 wide). Experimental; built by an autonomous AI agent (see README).
// SPDX-License-Identifier: MIT
//
// v3 (E279, development) = embedder_wasm_v2.js + bge-base-en-v1.5. The 384-wide models take EXACTLY the v2 code path
// (fwd4_wat.forwardWat + fwd5_leader.js). bge-base uses fwd6_wat.forwardWatP (same kernels, widths 768 / 64 baked)
// + fwd7_leader.js (worker name suffix -H768); weights 'fp16' (model_fp16.onnx) or 'q4' (model_q4f16.onnx, 4-bit
// blocks dequantised to f16 in JS with the arithmetic of the WebGPU q4 path, then to f32 like the fp16 file).
import { launchEncoder } from './encoder_worker.js';
import { forwardWat } from './fwd4_wat.js';
import { forwardWatP } from './fwd6_wat.js';
import { inits, miniLMTensors } from './onnx_inits.js';
import { u8AsFp16Inits } from './u8_weights.js';
import { T8_LAYOUT } from './weights_io.js';
import { dequantQ4v2, encodeModel } from './loader_0a.js';
import { importExternal } from './cdn.js';

export const VERSION = '0.3.0-dev';
// 0.4.0-rc.3 (run 158, E856): dependency alias. This CPU path is not reached through pipeline() (it asks for
// backend 'webgpu' only). A configuration without a baked module needs wabt from jsDelivr (WABT below), which is
// opt-in (cdn.js): by default that load throws CdnDisabled and the caller keeps the WebGPU path, with the reason.
export const TRANSFORMERS_JS = '@huggingface/transformers';
export const WABT = 'https://cdn.jsdelivr.net/npm/wabt@1.0.36/+esm';
export const MODELS = {
  'all-MiniLM-L6-v2': { repo: 'Xenova/all-MiniLM-L6-v2', revision: '751bff37182d3f1213fa05d7196b954e230abad9', layers: 6, mmBase: 787, pooling: 'mean', maxLength: 256, weights: ['fp16', 'u8', 't8'], D: 384 },
  'bge-small-en-v1.5': { repo: 'Xenova/bge-small-en-v1.5', revision: 'ea104dacec62c0de699686887e3f920caeb4f3e3', layers: 12, mmBase: 1525, pooling: 'cls', maxLength: 512, weights: ['fp16', 't8'], D: 384 },
  'multilingual-e5-small': { repo: 'Xenova/multilingual-e5-small', revision: '761b726dd34fb83930e26aab4e9ac3899aa1fa78', layers: 12, mmBase: 1525, pooling: 'mean', maxLength: 512, weights: ['fp16', 't8'], D: 384 },
  'bge-base-en-v1.5': { repo: 'Xenova/bge-base-en-v1.5', revision: '4d6cd88e18e51a5e020c2c305726d76ada9c03cf', layers: 12, mmBase: 1525, pooling: 'cls', maxLength: 512, weights: ['fp16', 'q4'], D: 768 },
  // v0.6-dev (E526, PRE-REGISTERED 11-23 05:1x): 12 × 384 at S ≤ 256 (leader 'L12', 1450 pages); fp16 only until gated
  'paraphrase-multilingual-MiniLM-L12-v2': { repo: 'Xenova/paraphrase-multilingual-MiniLM-L12-v2', revision: '2c4055b12046f11709e9df2c122e59ffbdc2f900', layers: 12, mmBase: 1525, pooling: 'mean', maxLength: 128, weights: ['fp16'], D: 384 },
};
// must match fwd5_leader.js (384) / fwd7_leader.js (768)
const pagesFor = (layers, big, D) => (D === 768 ? 5600 : big ? (layers > 6 ? 1600 : 900) : (layers > 6 ? 1450 : 760));
const td = new TextDecoder();

function simdSupport() {
  const hdr = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10];
  const simd = new Uint8Array([...hdr, 22, 1, 20, 0, 253, 12, ...new Array(16).fill(0), 11]);
  const relaxed = new Uint8Array([...hdr, 61, 1, 59, 0, ...[0, 1, 2].flatMap(() => [253, 12, ...new Array(16).fill(0)]), 253, 133, 2, 11]);
  return { simd: WebAssembly.validate(simd), relaxed: WebAssembly.validate(relaxed) };
}

// Test knobs (not for apps): forceSingleThread (the no-isolation path), forceMulAdd (the no-relaxed-SIMD path).
// r21 (E920): modules for the shared-memory shapes of the 4 CPU-gated ids, assembled once with wabt 1.0.36 (deterministic)
// and shipped as bytes (cpu_wasm_bins.js, base64, 56.6 KB of modules); each is checked against its sha-256 below before use. Other shapes
// (single-thread, the L12 model) still assemble at run time with wabt (WABT) as in rc.3.
const BAKED_SHA = {
  'D384-p760-big0-fma0-sh0': 'ef5101f3606f14e1fd64e5f112a845b68697e384a339fb178ea43224d0a06cf8',
  'D384-p760-big0-fma1-sh1': 'a9fed339b2ca783939bdfc97fe442f3f40fc3ffb2080195df0711090da1e6ad1',
  'D384-p760-big0-fma0-sh1': '6f464c068750120e21cccc9b61bec4e35e6d8f6fe0c932c81d8b52aafaaa6a1b',
  'D384-p1600-big1-fma1-sh1': '0bddfe91fc770df2b01482d5b2c865b181ab225031629dff93208c61af2a8822',
  'D384-p1600-big1-fma0-sh1': 'c66754aab55738b48a083b4d3a4c2e9b212259939c0c89215cb74da1fd314876',
  'D768-p5600-big1-fma1-sh1': '4a447a200547e2a4b4ea5739d0403c5e67af141a389f71431c5cd8fb3933eefd',
  'D768-p5600-big1-fma0-sh1': '4aec738299c68c1343796c23f9a417d12aa307365b80976f233d43105fb40cb2',
};
async function bakedModule(key) {
  const want = BAKED_SHA[key]; if (!want) return null;
  // E920b: a plain ES module (literal specifier) — no JSON import, so bundlers without a JSON plugin (plain Rollup) build it
  const { BINS } = await import('./cpu_wasm_bins.js');
  const b64 = BINS && BINS[key]; if (!b64) throw new Error('baked module missing: ' + key);
  const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  const h = [...new Uint8Array(await crypto.subtle.digest('SHA-256', u))].map((x) => x.toString(16).padStart(2, '0')).join('');
  if (h !== want) throw new Error('baked module hash mismatch: ' + key);
  return u.buffer;
}

export async function loadEmbedderWasm({ model: modelId = 'all-MiniLM-L6-v2', weights = 'fp16', threads = 4, cache = true, onProgress = null, forceSingleThread = false, forceMulAdd = false, spinMs = 1 } = {}) {
  const M = MODELS[modelId];
  if (!M) throw new Error('unknown model ' + modelId + '; supported: ' + Object.keys(MODELS).join(', '));
  if (!M.weights.includes(weights)) throw new Error(`weights '${weights}' not gated on the CPU path for ${modelId}; allowed: ${M.weights.join(', ')}`);
  const sup = simdSupport();
  if (!sup.simd) throw new Error('this browser lacks WebAssembly SIMD; the tinyfused WASM path cannot run here');
  const shared = !forceSingleThread && self.crossOriginIsolated === true && typeof SharedArrayBuffer !== 'undefined';
  const P = shared ? Math.max(1, Math.min(8, threads | 0)) : 1, fma = sup.relaxed && !forceMulAdd, big = M.maxLength > 256;
  const path = { threads: P, shared, relaxedSimd: fma, maxLength: M.maxLength, weights };
  const base = `https://huggingface.co/${M.repo}/resolve/${M.revision}/`;
  const D = M.D, cfg = { layers: M.layers, mmBase: M.mmBase, D, DH: D === 768 ? 64 : 32, FF: 4 * D };
  const info = { weights, cache_hits: 0, cache_misses: 0, cache_error: null, bytes_network: 0 };
  const store = cache && typeof caches !== 'undefined' ? await caches.open('tinyfused-weights-v1').catch(() => null) : null, deferred = [];
  const cached = async (key, get) => {
    if (store) { try { const r = await store.match(key); if (r) { const u = new Uint8Array(await r.arrayBuffer()); info.cache_hits++; return u; } } catch (e) { info.cache_error = String(e); } }
    const u = await get(); info.cache_misses++; info.bytes_network += u.length; if (store) deferred.push([key, u]); return u;
  };
  const stream = async (r, name) => { const total = Number(r.headers.get('content-length')) || 0, rd = r.body.getReader(), chunks = []; let got = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); got += value.length; onProgress?.(name, got, total); }
    const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; } return out; };
  const getFile = (f) => cached(base + f, async () => { const r = await fetch(base + f); if (!r.ok) throw new Error(f + ': HTTP ' + r.status); return stream(r, f); });
  const getRange = (f, a, b, total) => cached(`${base}${f}?tf_range=${a}-${b}`, async () => {
    const r = await fetch(base + f, { headers: { Range: `bytes=${a}-${b - 1}` } }), cr = r.headers.get('content-range');
    if (r.status !== 206 || cr !== `bytes ${a}-${b - 1}/${total}`) throw new Error(`range ${f}: ${r.status} ${cr}`);
    const u = await stream(r, f); if (u.length !== b - a) throw new Error('range length ' + f); return u; });
  const wat = () => (D === 768 ? forwardWatP(pagesFor(M.layers, big, D), fma, shared, { H: 768, DH: 64, SM: 512 }) : forwardWat(pagesFor(M.layers, big, D), fma, shared, big));
  const [bin, tensors, tok] = await Promise.all([
    (async () => {
      const key = `D${D}-p${pagesFor(M.layers, big, D)}-big${big ? 1 : 0}-fma${fma ? 1 : 0}-sh${shared ? 1 : 0}`;
      const baked = await bakedModule(key); path.module = baked ? 'baked ' + key : 'wabt ' + key;
      if (baked) { if (!WebAssembly.validate(baked)) throw new Error('baked module does not validate'); return baked; }
      const w = await (await importExternal(WABT, 'wabt (CPU embedder module assembly)')).default(); const m = w.parseWat('f.wat', wat(), { simd: true, relaxed_simd: fma, threads: true }); const b = m.toBinary({}).buffer; m.destroy();
      if (!WebAssembly.validate(b)) throw new Error('assembled module does not validate'); return b; })(),
    (async () => {
      if (weights === 'fp16') return miniLMTensors(inits(await getFile('onnx/model_fp16.onnx')), cfg);
      if (weights === 'u8') return miniLMTensors(u8AsFp16Inits(inits(await getFile('onnx/model_uint8.onnx')), cfg), cfg);
      if (weights === 'q4') return miniLMTensors(inits(encodeModel(dequantQ4v2(inits(await getFile('onnx/model_q4f16.onnx')), cfg))), cfg);
      // 't8'
      const L = T8_LAYOUT[modelId]; if (!L || L.rev !== M.revision) throw new Error('t8: no pinned layout for ' + modelId);
      const tEnd = L.fpTab + L.fpTabLen;
      const [pa, pb, pc] = await Promise.all([getRange('onnx/model_fp16.onnx', 0, L.fpTab, L.fpSize), getRange('onnx/model_fp16.onnx', tEnd, L.fpSize, L.fpSize), getRange('onnx/model_quantized.onnx', L.q8Tab, L.q8Tab + L.fpTabLen / 2, L.q8Size)]);
      const full = new Uint8Array(L.fpSize); full.set(pa, 0); full.set(pb, tEnd);
      const lut = new Uint16Array(Float16Array.from({ length: 256 }, (_, v) => (v - L.zp) * L.scale).buffer), tab = new Uint16Array(pc.length);
      for (let i = 0; i < pc.length; i++) tab[i] = lut[pc[i]];
      full.set(new Uint8Array(tab.buffer), L.fpTab);
      const I = inits(full), T = I['embeddings.word_embeddings.weight'];
      if (!T || T.raw.byteOffset !== L.fpTab || T.raw.length !== L.fpTabLen) throw new Error('t8: table offset moved');
      return miniLMTensors(I, cfg); })(),
    (async () => { const [T, tj, tc] = await Promise.all([import('@huggingface/transformers') /* literal: E886 (bundlers) */,getFile('tokenizer.json').then((u) => JSON.parse(td.decode(u))), getFile('tokenizer_config.json').then((u) => JSON.parse(td.decode(u)))]);
      const C = (tc.tokenizer_class && T[tc.tokenizer_class]) || T.PreTrainedTokenizer; return new C(tj, tc); })(),
  ]);
  info.cache_written = store && deferred.length ? Promise.all(deferred.splice(0).map(([k, u]) => store.put(k, new Response(u)))).then(() => true, (e) => { info.cache_error = String(e); return false; }) : Promise.resolve(false);
  return startEncoder({ modelId, path, info, bin, tensors, tok, spinMs });
}

// The SDK owns the tokenizer and ONNX bytes. This path requires neither
// cross-origin isolation nor a second weight file or a compiler download.
export async function loadMiniWasm({ bytes, tokenizer }) {
  const modelId = 'all-MiniLM-L6-v2';
  const module = 'D384-p760-big0-fma0-sh0';
  const bin = await bakedModule(module);
  const tensors = miniLMTensors(inits(bytes), { ...MODELS[modelId], weights: 'fp32' });
  const path = { threads: 1, shared: false, relaxedSimd: false, weights: 'fp32', module };
  const engine = await startEncoder({ modelId, path, bin, tensors, tok: tokenizer, spinMs: 0 });
  return Object.assign(engine, { backend: 'wasm', weights: path.weights });
}

async function startEncoder({ modelId, path, info, bin, tensors, tok, spinMs }) {
  const M = MODELS[modelId], { D } = M, big = M.maxLength > 256;
  const { threads: P, shared } = path;
  const name = `${shared ? 'leader' : 'noshare'}-L${M.layers}${big ? '-S512' : ''}${D === 768 ? '-H768' : ''}`;
  const worker = await launchEncoder(D, name, bin, tensors, P, spinMs);
  const pool = (hid, S) => { const v = new Float64Array(D); if (M.pooling === 'cls') for (let n = 0; n < D; n++) v[n] = hid[n]; else { for (let i = 0; i < S; i++) for (let n = 0; n < D; n++) v[n] += hid[i * D + n]; for (let n = 0; n < D; n++) v[n] /= S; }
    let nn = 0; for (let n = 0; n < D; n++) nn += v[n] * v[n]; nn = Math.sqrt(nn); return Float32Array.from(v, (x) => x / nn); };
  const tokenize = (texts) => texts.map((t) => Int32Array.from(tok([t], { truncation: true, max_length: M.maxLength }).input_ids.data, Number));
  async function embedTokens(seqIds) { const out = []; for (const ids of seqIds) { const S = ids.length; if (S < 1 || S > M.maxLength) throw new Error(`sequence length must be 1..${M.maxLength}`); out.push(pool(await worker.hidden(ids), S)); } return out; }
  return { version: VERSION, modelId, dim: D, pooling: M.pooling, path, info, tokenize, embedTokens, embed: (texts) => embedTokens(tokenize(texts)),
    lost: worker.lost, dispose: worker.dispose };
}
