// tinyfused — sentence embeddings with BERT-family models in the browser on WebGPU, as a few hand-written kernels
// specialised per model (config.js). Experimental; built by an autonomous AI agent (see README).
// SPDX-License-Identifier: MIT
//
//   import { loadEmbedder } from './embedder_webgpu_v4.js';
//   const m = await loadEmbedder({ model: 'all-MiniLM-L6-v2' });
//   const vecs = await m.embed(['first sentence', 'second sentence']);  // Float32Array(D) each, L2-normalised
//
// v0.4 (candidate, 0a): same kernels and API as v0.3; the loader changes.
//  - weights: WEIGHTS_ALLOWED lists the paths that pass the two-split STS-B gate per model (experiments E234 / E247 /
//    E257 / E258b / E259 / E265 / E267); WEIGHTS_DEFAULT picks one per model (MiniLM and bge-small keep fp16 by
//    default; their smaller u8 / t8 variants are opt-in because they change single vectors more (MiniLM u8: min cos
//    0.928 vs fp16, E234); e5 and bge-base default to their smaller path). 'fp16' (Xenova model_fp16.onnx) | 'u8' (model_uint8.onnx,
//    per-tensor uint8 → f16 through a LUT) | 't8' (fp16 file minus its word table + the uint8 table of
//    model_quantized.onnx, by HTTP Range at baked offsets) | 'q4gpu' (model_q4f16.onnx, 4-bit blocks dequantised on the
//    GPU at load). Weights are always dequantised to f16 before the kernels; the kernels are v0.3's.
//    'fp32' (dtype 'fp32', model.onnx): the one path that is not f16 — every weight stays f32 on the GPU, the kernels
//    bind it as f32 and multiply in f32 (f16Math is off); the MMA path already sums in f32, so this matches the
//    original's fp32 output (gated against its WASM fp32 output, rel err ≤ 1e-5).
//  - tokenizer.json / tokenizer_config.json are fetched in parallel with the weights (v0.3 fetched them afterwards).
//  - every downloaded file is kept in the Cache API ('tinyfused-weights-v1', keyed by the pinned-revision URL); writes
//    happen after the model is ready; any storage failure falls back to the network.
import { GpuEmbedder, MODELS, deq8Pipeline } from './emb_gpu.js';
import { CONFIGS } from './config.js';
import { ownDevice } from './tf_status.js';
import { inits, encodeModel, weightNames, dequantU8, T8_LAYOUT } from './weights_io.js';

export const VERSION = '0.6.0-dev';
export { CONFIGS };
// 0.4.0-rc.3 (run 158, E856): the package's own dependency alias, not a second transformers.js from jsDelivr.
export const TRANSFORMERS_JS = '@huggingface/transformers';
export const MMA_FEATURE = 'chromium-experimental-subgroup-matrix';
// v0.5-dev (E274): MiniLM 't8' gated (min cos vs fp16 0.99947); defaults where t8 keeps min cos ≥ 0.999 → t8
// (MiniLM, bge-small, e5). u8 stays opt-in (min cos 0.928).
// v0.6-dev: paraphrase-multilingual-MiniLM-L12-v2 fp16 only; its gate is the PyTorch bar (sentence-transformers
// reference on the Linux test machine). t8 only after its byte layout is measured and gated.
// gte-small (Supabase/gte-small): fp16 / fp32 only (the repo has no uint8 file and no measured t8 layout).
export const WEIGHTS_DEFAULT = { 'all-MiniLM-L6-v2': 't8', 'bge-small-en-v1.5': 't8', 'multilingual-e5-small': 't8', 'bge-base-en-v1.5': 'q4gpu', 'paraphrase-multilingual-MiniLM-L12-v2': 'fp16', 'gte-small': 'fp16' };
export const WEIGHTS_ALLOWED = { 'all-MiniLM-L6-v2': ['t8', 'fp16', 'u8', 'fp32'], 'bge-small-en-v1.5': ['t8', 'fp16', 'fp32'], 'multilingual-e5-small': ['t8', 'fp16', 'fp32'], 'bge-base-en-v1.5': ['q4gpu', 'fp16', 'fp32'], 'paraphrase-multilingual-MiniLM-L12-v2': ['fp16', 'fp32'], 'gte-small': ['fp16', 'fp32'] };
const td = new TextDecoder();

export async function loadEmbedder({ model: modelId = 'all-MiniLM-L6-v2', weights, forceFallback = false, f16Math = true, maxLength, batchSize = 128, maxRows = 8192, maxSplit = 4, pipeline = true, cache = true, onProgress = null, mark = () => {}, t8gpu = true, initRows = 512, oneCopy = true, noSG = false, source } = {}) { // t8gpu default since E277 (bit-identical, E276)
  const cfg = CONFIGS[modelId], model = MODELS[modelId];
  if (!cfg || !model) throw new Error('unknown model ' + modelId + '; supported: ' + Object.keys(CONFIGS).join(', '));
  weights ??= WEIGHTS_DEFAULT[modelId];
  if (!WEIGHTS_ALLOWED[modelId].includes(weights)) throw new Error(`weights '${weights}' not gated for ${modelId}; allowed: ${WEIGHTS_ALLOWED[modelId].join(', ')}`);
  const rev = cfg.revision; maxLength ??= cfg.maxLength;
  if (maxLength > 512) throw new Error('maxLength ≤ 512');
  if (!navigator.gpu) throw new Error('WebGPU not available');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  if (!adapter.features.has('shader-f16')) throw new Error('adapter lacks shader-f16');
  // E1041 (run 281): without `subgroups` (Safari 26.1) the subgroups-free kernel profile runs (v3 attention models only)
  noSG = noSG || !adapter.features.has('subgroups');
  const mma = !noSG && !forceFallback && adapter.features.has(MMA_FEATURE), L = adapter.limits;
  return ownDevice(adapter, { requiredFeatures: ['shader-f16', ...(noSG ? [] : ['subgroups']), ...(mma ? [MMA_FEATURE] : [])],
    requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize } }, async (device) => {
    mark('device_ready');
    const base = `https://huggingface.co/${cfg.repo}/resolve/${rev}/`;
    const info = { weights, cache_hits: 0, cache_misses: 0, cache_error: null, bytes_network: 0 };
    const store = cache && typeof caches !== 'undefined' ? await caches.open('tinyfused-weights-v1').catch(() => null) : null, deferred = [];
    const cached = async (key, get) => {
      if (store) { try { const r = await store.match(key); if (r) { const u = new Uint8Array(await r.arrayBuffer()); info.cache_hits++; return u; } } catch (e) { info.cache_error = String(e); } }
      const u = await get(); info.cache_misses++; info.bytes_network += u.length; if (store) deferred.push([key, u]); return u;
    };
    const stream = async (r, name) => { const total = Number(r.headers.get('content-length')) || 0, reader = r.body.getReader(), chunks = []; let got = 0;
      for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress?.(name, got, total); }
      const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; } return out; };
    const getFile = (f) => cached(base + f, async () => { const r = await fetch(base + f); if (!r.ok) throw new Error(f + ': HTTP ' + r.status); return stream(r, f); });
    const getRange = (f, a, b, total) => cached(`${base}${f}?tf_range=${a}-${b}`, async () => {
      const r = await fetch(base + f, { headers: { Range: `bytes=${a}-${b - 1}` } }), cr = r.headers.get('content-range');
      if (r.status !== 206 || cr !== `bytes ${a}-${b - 1}/${total}`) throw new Error(`range ${f}: ${r.status} ${cr}`);
      const u = await stream(r, f); if (u.length !== b - a) throw new Error('range length ' + f); return u; });

    const tokP = source?.tokenizer ?? (async () => {
      const [T, tj, tc] = await Promise.all([import('@huggingface/transformers') /* literal: E886 (bundlers) */,getFile('tokenizer.json').then((u) => JSON.parse(td.decode(u))), getFile('tokenizer_config.json').then((u) => JSON.parse(td.decode(u)))]);
      const C = (tc.tokenizer_class && T[tc.tokenizer_class]) || T.PreTrainedTokenizer; info.tokClass = (tc.tokenizer_class && T[tc.tokenizer_class]) ? tc.tokenizer_class : 'PreTrainedTokenizer';
      const t = new C(tj, tc); mark('tokenizer_ready'); return t;
    })();
    const netP = (async () => {
      let bytes, u8tab = null, parsed = null;
      if (weights === 'fp16') bytes = await getFile('onnx/model_fp16.onnx');
      else if (weights === 'fp32') bytes = source?.bytes ?? await getFile('onnx/model.onnx');
      else if (weights === 'q4gpu') bytes = await getFile('onnx/model_q4f16.onnx');
      else if (weights === 'u8') bytes = encodeModel(dequantU8(inits(await getFile('onnx/model_uint8.onnx')), model));
      else { // 't8'
        const P = T8_LAYOUT[modelId]; if (!P || P.rev !== rev || P.scale == null) throw new Error('t8: no pinned layout for ' + modelId);
        const tEnd = P.fpTab + P.fpTabLen, pipe8 = t8gpu ? deq8Pipeline(device) : null; // E277: compile ‖ download
        const [pa, pb, pc] = await Promise.all([getRange('onnx/model_fp16.onnx', 0, P.fpTab, P.fpSize), getRange('onnx/model_fp16.onnx', tEnd, P.fpSize, P.fpSize), getRange('onnx/model_quantized.onnx', P.q8Tab, P.q8Tab + P.fpTabLen / 2, P.q8Size)]);
        mark('bytes_ready');
        const full = new Uint8Array(P.fpSize); full.set(pa, 0); full.set(pb, tEnd);
        const F16 = inits(full), lut = new Uint16Array(Float16Array.from({ length: 256 }, (_, v) => (v - P.zp) * P.scale).buffer);
        const TAB = 'embeddings.word_embeddings.weight';
        if (F16[TAB].rawOff !== P.fpTab || F16[TAB].rawLen !== P.fpTabLen) throw new Error('t8: table offset moved');
        const raw16 = (t) => new Uint16Array(t.raw.buffer.slice(t.raw.byteOffset, t.raw.byteOffset + t.raw.length));
        if (t8gpu) { // E276: table stays uint8 until the GPU; same LUT
          u8tab = { q: pc, lut, pipe: pipe8 };
          if (oneCopy) parsed = F16; // E534: create() reads the views directly (no encodeModel, no second parse)
          else bytes = encodeModel(weightNames(model).filter((n) => n !== TAB).map((name) => ({ name, dims: F16[name].dims, u16: raw16(F16[name]) })));
        } else {
          const tab = new Uint16Array(pc.length); for (let i = 0; i < pc.length; i++) tab[i] = lut[pc[i]];
          bytes = encodeModel(weightNames(model).map((name) => { const t = F16[name]; return { name, dims: t.dims, u16: name === TAB ? tab : raw16(t) }; }));
        }
      }
      mark('weights_ready');
      const net = await GpuEmbedder.create(device, bytes, { model, mma, h16: f16Math, maxB: batchSize, maxRows, maxSplit, q4: weights === 'q4gpu', u8tab, mark, initRows, parsed, rawUpload: oneCopy, noSG, f32w: weights === 'fp32' });
      mark('create_end'); return net;
    })();
    const [tok, net] = await Promise.all([tokP, netP]);
    info.cache_written = store && deferred.length ? Promise.all(deferred.splice(0).map(([k, u]) => store.put(k, new Response(u)))).then(() => true, (e) => { info.cache_error = String(e); return false; }) : Promise.resolve(false);
    const D = model.D, stats = { gpuCalls: 0 };

    // token ids (real tokens only) per text, as transformers.js tokenises them (padding: true, truncation at maxLength)
    function tokenize(texts) {
      const e = tok(texts, { padding: true, truncation: true, max_length: maxLength });
      const B = texts.length, L0 = e.input_ids.dims[1], si = e.input_ids.data, sm = e.attention_mask.data, out = [];
      for (let b = 0; b < B; b++) { let n = 0; for (let t = 0; t < L0; t++) n += Number(sm[b * L0 + t]); out.push(Uint32Array.from({ length: n }, (_, t) => Number(si[b * L0 + t]))); }
      return out;
    }
    function plan(seqIds) {
      const out = []; let cur = [], lens = [];
      for (const v of seqIds) { if (cur.length && net.rowsFor([...lens, v.length]) > maxRows) { out.push(cur); cur = []; lens = []; } cur.push(v); lens.push(v.length); }
      if (cur.length) out.push(cur);
      return out;
    }
    async function run(groups, pipe) {
      const out = [], pend = [];
      const drain = async () => { const [s, n] = pend.shift(); const flat = await s.done; for (let i = 0; i < n; i++) out.push(flat.slice(i * D, i * D + D)); };
      for (const g of groups) for (const c of plan(g)) { pend.push([await net.submit(c), c.length]); stats.gpuCalls++; if (!pipe || pend.length > 1) await drain(); }
      while (pend.length) await drain();
      return out;
    }
    const bsz = (b) => { if (!(b >= 1 && b <= batchSize)) throw new Error(`batchSize per call must be 1..${batchSize}`); return b; };
    function* tokGroups(texts, b) { for (let i = 0; i < texts.length; i += b) yield tokenize(texts.slice(i, i + b)); }
    function* idGroups(ids, b) { for (let i = 0; i < ids.length; i += b) yield ids.slice(i, i + b); }
    return {
      device, path: mma ? 'mma' : 'fma', f16Math: net.h16, adapterInfo: adapter.info, version: VERSION, modelId, weights, dim: D, pooling: model.pooling, stats, info,
      batchSize, maxRows, pipeline,
      embed: (texts, { pipeline: p = pipeline, batchSize: b = batchSize } = {}) => run(tokGroups(texts, bsz(b)), p),
      embedTokens: (seqIds, { pipeline: p = pipeline, batchSize: b = batchSize } = {}) => run(idGroups(seqIds, bsz(b)), p),
      tokenize, plan,
      activation: () => ({ rows: net.cap, maxRows: net.maxRows, grows: net.grows || 0 }), // E531: grow-on-demand buffers
    };
  });
}
