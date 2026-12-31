// loader_0a.js (0a dev, E236): cold-start variants of the r3 loader. GpuEmbedder.create / kernels UNCHANGED (cmp-
// identical copies). Options: weights 'fp16' (shipped file) | 'u8' (Xenova model_uint8.onnx, per-tensor uint8,
// dequantised (q − zp)·s → f16 through a 256-entry LUT per tensor = the E234 arithmetic, re-encoded as a synthetic fp16
// ONNX for create()); tok 'tjs' (AutoTokenizer.from_pretrained, as shipped) | 'direct' (tokenizer.json +
// tokenizer_config.json fetched at the pinned revision in parallel, class from tokenizer_config.tokenizer_class).
// Always "reordered": tokenizer path ‖ weights path (shipped awaits the tokenizer after the weights).
// SPDX-License-Identifier: MIT
import { GpuEmbedder, MODELS } from './emb_gpu.js';
import { CONFIGS } from './config.js';
import { ownDevice } from './tf_status.js';
export const TRANSFORMERS_JS = '@huggingface/transformers';   // 0.4.0-rc.3 (run 158, E856): dependency alias, not the CDN

function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) { let p = 0; while (p < u8.length) { let key; [key, p] = varintAt(u8, p); const f = Math.floor(key / 8), w = key & 7;
  if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; } else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
  else if (w === 1) { yield [f, w, u8.subarray(p, p + 8)]; p += 8; } else if (w === 5) { yield [f, w, u8.subarray(p, p + 4)]; p += 4; } else throw new Error('wire ' + w); } }
const td = new TextDecoder();
export function inits(u8) {
  const out = {};
  for (const [f, , v] of fields(u8)) { if (f !== 7) continue;
    for (const [gf, , gv] of fields(v)) { if (gf !== 5) continue;
      const t = { dims: [], dtype: 0, raw: null, fl: [], i32: [] }; let name = '';
      for (const [tf, tw, tv] of fields(gv)) {
        if (tf === 1) { if (tw === 0) t.dims.push(tv); else { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); t.dims.push(d); } } }
        else if (tf === 2) t.dtype = tv; else if (tf === 8) name = td.decode(tv); else if (tf === 9) t.raw = tv;
        else if (tf === 4) { if (tw === 2) t.fl.push(...new Float32Array(tv.slice().buffer)); else t.fl.push(new Float32Array(tv.slice().buffer)[0]); }
        else if (tf === 5) { if (tw === 2) { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); t.i32.push(d); } } else t.i32.push(tv); }
      }
      if (t.raw) { t.rawOff = t.raw.byteOffset - u8.byteOffset; t.rawLen = t.raw.length; }
      out[name] = t; } }
  return out;
}
const scalarF = (t) => t.fl.length ? t.fl[0] : new Float32Array(t.raw.slice().buffer)[0];
const scalarU8 = (t) => t.i32.length ? t.i32[0] : t.raw[0];
const vlen = (n) => { let l = 1; while (n >= 128) { n = Math.floor(n / 128); l++; } return l; };
export function encodeModel(tensors) {
  const enc = new TextEncoder();
  const tm = tensors.map(({ name, dims, u16 }) => { const nb = enc.encode(name), rb = new Uint8Array(u16.buffer, u16.byteOffset, u16.byteLength);
    return { dims, nb, rb, len: dims.reduce((s, d) => s + 1 + vlen(d), 0) + 2 + 1 + vlen(nb.length) + nb.length + 1 + vlen(rb.length) + rb.length }; });
  const glen = tm.reduce((s, m) => s + 1 + vlen(m.len) + m.len, 0), total = 1 + vlen(glen) + glen, out = new Uint8Array(total); let p = 0;
  const vi = (n) => { while (n >= 128) { out[p++] = (n % 128) | 128; n = Math.floor(n / 128); } out[p++] = n; };
  out[p++] = (7 << 3) | 2; vi(glen);
  for (const m of tm) { out[p++] = (5 << 3) | 2; vi(m.len); for (const d of m.dims) { out[p++] = 8; vi(d); } out[p++] = 16; vi(10);
    out[p++] = (8 << 3) | 2; vi(m.nb.length); out.set(m.nb, p); p += m.nb.length; out[p++] = (9 << 3) | 2; vi(m.rb.length); out.set(m.rb, p); p += m.rb.length; }
  if (p !== total) throw new Error('encode length');
  return out;
}
export function weightNames(model) {
  const names = ['embeddings.word_embeddings.weight', 'embeddings.position_embeddings.weight', 'embeddings.token_type_embeddings.weight', 'embeddings.LayerNorm.weight', 'embeddings.LayerNorm.bias'];
  for (let L = 0; L < model.layers; L++) { for (const o of [0, 1, 4, 10, 11, 12]) names.push('onnx::MatMul_' + (model.mmBase + 13 * L + o));
    const P = `encoder.layer.${L}.`; for (const s of ['attention.self.query.bias', 'attention.self.key.bias', 'attention.self.value.bias', 'attention.output.dense.bias', 'attention.output.LayerNorm.weight', 'attention.output.LayerNorm.bias', 'intermediate.dense.bias', 'output.dense.bias', 'output.LayerNorm.weight', 'output.LayerNorm.bias']) names.push(P + s); }
  return names;
}
// uint8 file → [{ name, dims, u16 }] (f16 bits), LUT per quantised tensor; float tensors f32 → f16
export function dequantU8(Q, model) {
  return weightNames(model).map((name) => {
    if (Q[name + '_quantized']) {
      const q = Q[name + '_quantized'], s = scalarF(Q[name + '_scale']), zp = scalarU8(Q[name + '_zero_point']);
      if (q.dtype !== 2) throw new Error(name + ': quantized dtype ' + q.dtype);
      const lut = new Uint16Array(Float16Array.from({ length: 256 }, (_, v) => (v - zp) * s).buffer), raw = q.raw, out = new Uint16Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = lut[raw[i]];
      return { name, dims: q.dims, u16: out };
    }
    const t = Q[name]; if (!t || t.dtype !== 1) throw new Error('uint8 file lacks float ' + name);
    return { name, dims: t.dims, u16: new Uint16Array(Float16Array.from(new Float32Array(t.raw.slice().buffer)).buffer) };
  });
}

// E257: q4f16 file (MatMulNBits bits 4, block 32, no zero-point input → zp 8; B_Q4 [N, K/32, 16] u8, low nibble =
// even k; scales f16 [N · K/32]) → [K, N] f16 as the fp16 file's MatMul B; float tensors already f16 (raw copy).
export function dequantQ4(Q, model) {
  const f16 = new Float16Array(1);
  return weightNames(model).map((name) => {
    const q = Q[name + '_Q4'];
    if (q) {
      const sc = Q[name + '_scales']; if (!sc || sc.dtype !== 10) throw new Error(name + ': scales');
      const s16 = new Float16Array(sc.raw.slice().buffer), [N, nb, blob] = q.dims, K = nb * blob * 2, raw = q.raw, out = new Uint16Array(K * N), ob = new Uint16Array(f16.buffer);
      if (blob !== 16) throw new Error(name + ': blob ' + blob);
      for (let n = 0; n < N; n++) for (let b = 0; b < nb; b++) { const s = s16[n * nb + b], base = (n * nb + b) * 16;
        for (let j = 0; j < 16; j++) { const v = raw[base + j], k = b * 32 + 2 * j;
          f16[0] = ((v & 15) - 8) * s; out[k * N + n] = ob[0]; f16[0] = ((v >> 4) - 8) * s; out[(k + 1) * N + n] = ob[0]; } }
      return { name, dims: [K, N], u16: out };
    }
    const t = Q[name]; if (!t) throw new Error('q4f16 file lacks ' + name);
    if (t.dtype === 10) return { name, dims: t.dims, u16: new Uint16Array(t.raw.slice().buffer) };
    if (t.dtype === 1) return { name, dims: t.dims, u16: new Uint16Array(Float16Array.from(new Float32Array(t.raw.slice().buffer)).buffer) };
    throw new Error(name + ': dtype ' + t.dtype);
  });
}

// E258b byte layout of Xenova/multilingual-e5-small @761b726d (measured in e258g / e258b; scale = f32 0x3c2ccccd)
export const E5T8 = { rev: '761b726dd34fb83930e26aab4e9ac3899aa1fa78', fpSize: 235336732, fpTab: 235247, fpTabLen: 192028416, q8Size: 118308185, q8Tab: 566447, scale: new Float32Array(new Uint32Array([0x3c2ccccd]).buffer)[0], zp: 127 };
// E259 layout of Xenova/bge-small-en-v1.5 @ea104dac; scale / zp: filled from e259c's log (null = not yet baked)
export const T8_LAYOUT = { 'multilingual-e5-small': E5T8,
  'bge-small-en-v1.5': { rev: 'ea104dacec62c0de699686887e3f920caeb4f3e3', fpSize: 66749212, fpTab: 235247, fpTabLen: 23440896, q8Size: 34014426, q8Tab: 566448, scale: new Float32Array(new Uint32Array([0x3c393939]).buffer)[0], zp: 128 } };

// E263: same arithmetic as dequantQ4 (f16((q − 8)·s), s = the block's f16 scale), restructured: one 16-entry f16
// table per (n, block) (16 conversions instead of 32), block-outer loop so the 32 output rows of a block stay cached.
export function dequantQ4fast(Q, model) {
  const f16 = new Float16Array(16), tb = new Uint16Array(f16.buffer);
  return weightNames(model).map((name) => {
    const q = Q[name + '_Q4'];
    if (!q) return null;
    const sc = Q[name + '_scales']; if (!sc || sc.dtype !== 10) throw new Error(name + ': scales');
    const s16 = new Float16Array(sc.raw.slice().buffer), [N, nb, blob] = q.dims, K = nb * blob * 2, raw = q.raw, out = new Uint16Array(K * N);
    if (blob !== 16) throw new Error(name + ': blob ' + blob);
    for (let b = 0; b < nb; b++) { const k0 = b * 32 * N;
      for (let n = 0; n < N; n++) { const s = s16[n * nb + b]; for (let m = 0; m < 16; m++) f16[m] = (m - 8) * s;
        const base = (n * nb + b) * 16; let o = k0 + n;
        for (let j = 0; j < 16; j++, o += 2 * N) { const v = raw[base + j]; out[o] = tb[v & 15]; out[o + N] = tb[v >> 4]; } } }
    return { name, dims: [K, N], u16: out };
  });
}
export function dequantQ4v2(Q, model) {
  const fast = dequantQ4fast(Q, model), names = weightNames(model);
  return names.map((name, i) => {
    if (fast[i]) return fast[i];
    const t = Q[name]; if (!t) throw new Error('q4f16 file lacks ' + name);
    if (t.dtype === 10) return { name, dims: t.dims, u16: new Uint16Array(t.raw.slice().buffer) };
    if (t.dtype === 1) return { name, dims: t.dims, u16: new Uint16Array(Float16Array.from(new Float32Array(t.raw.slice().buffer)).buffer) };
    throw new Error(name + ': dtype ' + t.dtype);
  });
}

export async function loadEmbedder0a({ model: modelId = 'all-MiniLM-L6-v2', weights = 'fp16', tok: tokMode = 'tjs', batchSize = 128, maxRows = 8192, maxSplit = 4, mark = () => {}, cache = true } = {}) {
  const cfg = CONFIGS[modelId], model = MODELS[modelId], rev = cfg.revision, maxLength = cfg.maxLength, base = `https://huggingface.co/${cfg.repo}/resolve/${rev}/`;
  if (!navigator.gpu) throw new Error('WebGPU not available');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const missing = ['shader-f16', 'subgroups'].filter((f) => !adapter.features.has(f));
  if (missing.length) throw new Error('adapter lacks ' + missing.join(', '));
  const mma = adapter.features.has('chromium-experimental-subgroup-matrix'), L = adapter.limits;
  return ownDevice(adapter, { requiredFeatures: ['shader-f16', 'subgroups', ...(mma ? ['chromium-experimental-subgroup-matrix'] : [])],
    requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize } }, async (device) => {
    const info = { tokClass: null, cache_hits: 0, cache_misses: 0 };
    // E264: persistent store (Cache API, like tjs's 'transformers-cache'); keys = pinned-revision URL (+ ?tf_range=a-b for
    // range parts); 206 bodies are re-wrapped as 200 Responses; writes are deferred until the model is ready (off the
    // critical path) and every failure (no Cache API, quota, private mode) falls back to the network silently.
    const store = cache && typeof caches !== 'undefined' ? await caches.open('tinyfused-weights-v1').catch(() => null) : null, deferred = [];
    const cached = async (key, get) => {
      if (store) { try { const r = await store.match(key); if (r) { const u = new Uint8Array(await r.arrayBuffer()); info.cache_hits++; return u; } } catch (e) { info.cache_error = String(e); } }
      const u = await get(); info.cache_misses++; if (store) deferred.push([key, u]); return u;
    };
    const getBytes = (url) => cached(url, async () => { const r = await fetch(url); if (!r.ok) throw new Error(url.split('/').pop() + ': HTTP ' + r.status); return new Uint8Array(await r.arrayBuffer()); });
    const tokP = (async () => {
      if (tokMode === 'tjs') { const T = await import('@huggingface/transformers') /* literal: E886 */; const t = await T.AutoTokenizer.from_pretrained(cfg.repo, { revision: rev }); mark('tokenizer_ready'); return t; }
      const [T, tj, tc] = await Promise.all([import('@huggingface/transformers') /* literal: E886 */, getBytes(base + 'tokenizer.json').then((u) => JSON.parse(td.decode(u))), getBytes(base + 'tokenizer_config.json').then((u) => JSON.parse(td.decode(u)))]);
      mark('tokenizer_files');
      const C = (tc.tokenizer_class && T[tc.tokenizer_class]) || T.PreTrainedTokenizer; info.tokClass = (tc.tokenizer_class && T[tc.tokenizer_class]) ? tc.tokenizer_class : 'PreTrainedTokenizer';
      const t = new C(tj, tc); mark('tokenizer_ready'); return t;
    })();
    const fetchAll = (f) => cached(base + 'onnx/' + f, () => fetchNet(f)).then((u) => { mark('weights_last_byte'); return u; });
    const fetchNet = async (f) => {
      const r = await fetch(base + 'onnx/' + f); if (!r.ok) throw new Error('weights: HTTP ' + r.status);
      const reader = r.body.getReader(), chunks = []; let got = 0, first = true;
      for (;;) { const { done, value } = await reader.read(); if (done) break; if (first) { mark('weights_first_byte'); first = false; } chunks.push(value); got += value.length; }
      mark('weights_last_byte');
      const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; } return out;
    };
    const netP = (async () => {
      let bytes;
      if (weights === 'e5t8' || weights === 't8') {
        // E258b / E259: fp16 file minus its word table + uint8 table of model_quantized.onnx (offsets for the pinned
        // revision, asserted against Content-Range); the table hole stays zero and is replaced by the LUT dequant.
        const L5 = T8_LAYOUT[modelId]; if (!L5 || rev !== L5.rev || L5.scale == null) throw new Error('t8: no pinned layout for ' + modelId);
        const rng = (f, a, b, total) => cached(`${base}onnx/${f}?tf_range=${a}-${b}`, async () => { const r = await fetch(base + 'onnx/' + f, { headers: { Range: `bytes=${a}-${b - 1}` } });
          const cr = r.headers.get('content-range'); if (r.status !== 206 || cr !== `bytes ${a}-${b - 1}/${total}`) throw new Error(`range ${f}: ${r.status} ${cr}`);
          const u = new Uint8Array(await r.arrayBuffer()); return u; }).then((u) => { if (u.length !== b - a) throw new Error('range length ' + f); mark('range_' + f + '_' + a); return u; });
        const tEnd = L5.fpTab + L5.fpTabLen;
        const [pa, pb, pc] = await Promise.all([rng('model_fp16.onnx', 0, L5.fpTab, L5.fpSize), rng('model_fp16.onnx', tEnd, L5.fpSize, L5.fpSize), rng('model_quantized.onnx', L5.q8Tab, L5.q8Tab + L5.fpTabLen / 2, L5.q8Size)]);
        mark('weights_last_byte'); const t0 = performance.now();
        const full = new Uint8Array(L5.fpSize); full.set(pa, 0); full.set(pb, tEnd);
        const F16 = inits(full), lut = new Uint16Array(Float16Array.from({ length: 256 }, (_, v) => (v - L5.zp) * L5.scale).buffer), tab = new Uint16Array(pc.length);
        for (let i = 0; i < pc.length; i++) tab[i] = lut[pc[i]];
        const TAB = 'embeddings.word_embeddings.weight';
        if (F16[TAB].rawOff !== L5.fpTab || F16[TAB].rawLen !== L5.fpTabLen) throw new Error('e5t8: table offset moved');
        const tensors = weightNames(model).map((name) => { const t = F16[name]; return { name, dims: t.dims, u16: name === TAB ? tab : new Uint16Array(t.raw.buffer.slice(t.raw.byteOffset, t.raw.byteOffset + t.raw.length)) }; });
        const t1 = performance.now(); bytes = encodeModel(tensors); info.dequant_ms = +(t1 - t0).toFixed(1); info.encode_ms = +(performance.now() - t1).toFixed(1);
        info.range_bytes = pa.length + pb.length + pc.length;
      } else if (weights === 'fp16') bytes = await fetchAll('model_fp16.onnx');
      else if (weights === 'q4gpu') bytes = await fetchAll('model_q4f16.onnx'); // E265: dequantised on the GPU in create()
      else if (weights === 'q4f16') {
        const u8 = await fetchAll('model_q4f16.onnx'); const t0 = performance.now();
        const tensors = dequantQ4(inits(u8), model); const t1 = performance.now();
        bytes = encodeModel(tensors); info.dequant_ms = +(t1 - t0).toFixed(1); info.encode_ms = +(performance.now() - t1).toFixed(1);
        info.tensors = tensors;
      } else {
        const u8 = await fetchAll('model_uint8.onnx'); const t0 = performance.now();
        const tensors = dequantU8(inits(u8), model); const t1 = performance.now();
        bytes = encodeModel(tensors); info.dequant_ms = +(t1 - t0).toFixed(1); info.encode_ms = +(performance.now() - t1).toFixed(1);
        info.tensors = tensors;
      }
      mark('create_start');
      const net = await GpuEmbedder.create(device, bytes, { model, mma, h16: true, maxB: batchSize, maxRows, maxSplit, q4: weights === 'q4gpu' });
      mark('create_end'); return net;
    })();
    const [tok, net] = await Promise.all([tokP, netP]);
    info.cache_written = store && deferred.length ? Promise.all(deferred.splice(0).map(([k, u]) => store.put(k, new Response(u)))).then(() => true, (e) => { info.cache_error = String(e); return false; }) : Promise.resolve(false);
    const D = model.D;
    function tokenize(texts) {
      const e = tok(texts, { padding: true, truncation: true, max_length: maxLength });
      const B = texts.length, L0 = e.input_ids.dims[1], si = e.input_ids.data, sm = e.attention_mask.data, out = [];
      for (let b = 0; b < B; b++) { let n = 0; for (let t = 0; t < L0; t++) n += Number(sm[b * L0 + t]); out.push(Uint32Array.from({ length: n }, (_, t) => Number(si[b * L0 + t]))); }
      return out;
    }
    function plan(seqIds) { const out = []; let cur = [], lens = []; for (const v of seqIds) { if (cur.length && net.rowsFor([...lens, v.length]) > maxRows) { out.push(cur); cur = []; lens = []; } cur.push(v); lens.push(v.length); } if (cur.length) out.push(cur); return out; }
    async function embedTokens(seqIds) { const out = []; for (let i = 0; i < seqIds.length; i += batchSize) for (const c of plan(seqIds.slice(i, i + batchSize))) { const flat = await net.embed(c); for (let k = 0; k < c.length; k++) out.push(flat.slice(k * D, k * D + D)); } return out; }
    return { device, path: mma ? 'mma' : 'fma', info, tokenize, embedTokens, embed: (texts) => embedTokens(tokenize(texts)), dim: D };
  });
}
