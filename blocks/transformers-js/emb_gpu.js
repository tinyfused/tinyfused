// tinyfused — BERT-family sentence-embedding encoder on WebGPU: weight loader + forward pass (packed batches).
// SPDX-License-Identifier: MIT
// Weights: initializers of the Xenova ONNX export of the model (onnx/model_fp16.onnx), parsed from the protobuf in the
// page. Initializer map (checked against the node graphs): layer L uses onnx::MatMul_{base+13L} query, +1 key,
// +4 value, +10 attention.output.dense, +11 intermediate.dense, +12 output.dense (K-major [in][out]); biases and
// LayerNorm parameters by name. One call = embeddings + layers + pooling in one command buffer.
// v0.3: submit() encodes and submits a call and returns { done } (a promise of the readback) without waiting for the
// GPU, so the caller can prepare and submit the next call first. Results are copied to one of `nRead` readback
// buffers; a slot is reused only after its previous readback finished (per-slot promise chain, taken synchronously, so
// any number of concurrent callers is safe). Per-call inputs go through queue.writeBuffer, which is ordered with
// submits, so a later call's uploads cannot overwrite an earlier call's inputs before its kernels ran.
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { gemm, gemmFallback, gemmReduce, embedLN, layerNorm, attention, attentionDK, attentionV3S, poolMean, poolCLS } from './emb_kernels.js';
import { gemvB1, GEMV_R, GEMV_KC } from './gemv_b1.js';

// pooling 'cls' | 'mean'; att 'v3' (head size 32) | 'dk' (dim-split, head size 64)
export const MODELS = {
  'all-MiniLM-L6-v2': { layers: 6, mmBase: 787, D: 384, DH: 32, FF: 1536, pooling: 'mean', att: 'v3' },
  'bge-small-en-v1.5': { layers: 12, mmBase: 1525, D: 384, DH: 32, FF: 1536, pooling: 'cls', att: 'v3' },
  'multilingual-e5-small': { layers: 12, mmBase: 1525, D: 384, DH: 32, FF: 1536, pooling: 'mean', att: 'v3' },
  'bge-base-en-v1.5': { layers: 12, mmBase: 1525, D: 768, DH: 64, FF: 3072, pooling: 'cls', att: 'dk' },
  // v0.6: E515 attention v3s (key chunk 32) — gated for this model only; the four above keep their v0.5 kernels
  'paraphrase-multilingual-MiniLM-L12-v2': { layers: 12, mmBase: 1525, D: 384, DH: 32, FF: 1536, pooling: 'mean', att: 'v3s', attCH: 32 },
  // Supabase/gte-small: same export layout as bge-small (197 initializers, onnx::MatMul_1525 + 13L ..., checked on model.onnx
  // and model_fp16.onnx at the pinned revision) → bge-small's kernels with mean pooling
  'gte-small': { layers: 12, mmBase: 1525, D: 384, DH: 32, FF: 1536, pooling: 'mean', att: 'v3' },
};

function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) {
  let p = 0;
  while (p < u8.length) {
    let key; [key, p] = varintAt(u8, p);
    const f = Math.floor(key / 8), w = key & 7;
    if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; }
    else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
    else if (w === 1) { yield [f, w, null]; p += 8; }
    else if (w === 5) { yield [f, w, null]; p += 4; }
    else throw new Error('wire ' + w);
  }
}
const td = new TextDecoder();
function onnxInits(u8) {
  const out = {};
  for (const [f, , v] of fields(u8)) {
    if (f !== 7) continue;
    for (const [gf, , gv] of fields(v)) {
      if (gf !== 5) continue;
      let name = '', dims = [], dtype = 0, raw = null;
      for (const [tf, tw, tv] of fields(gv)) {
        if (tf === 1) { if (tw === 0) dims.push(tv); else { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); dims.push(d); } } }
        else if (tf === 2) dtype = tv; else if (tf === 8) name = td.decode(tv); else if (tf === 9) raw = tv;
      }
      out[name] = { dims, dtype, raw };
    }
  }
  return out;
}
const u16 = (raw) => { const c = raw.slice(); return new Uint16Array(c.buffer, 0, c.byteLength / 2); };
// E265 (dev, additive): MatMulNBits 4-bit (block 32, zp 8; B_Q4 [N, K/32, 16], low nibble = even k; f16 scales
// [N · K/32]) dequantised on the GPU into the K-major [K][stride] f16 layout the kernels read, at column offset col.
// (q − 8)·s is exact in f32 (|q − 8| ≤ 8, s f16), so the one rounding to f16 matches the JS path.
const DEQ4 = `enable f16;
struct P { K: u32, N: u32, nb: u32, stride: u32, col: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<f16>;
@group(0) @binding(2) var<storage, read_write> o: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(64, 4) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = g.x; let k = g.y;
  if (n >= p.N || k >= p.K) { return; }
  let b = k / 32u; let idx = (n * p.nb + b) * 16u + (k % 32u) / 2u;
  let byte = (q[idx / 4u] >> ((idx % 4u) * 8u)) & 0xffu;
  let nib = select(byte & 15u, byte >> 4u, (k & 1u) == 1u);
  o[k * p.stride + p.col + n] = f16((f32(nib) - 8.0) * f32(sc[n * p.nb + b]));
}`;
// E276 (dev, additive): uint8 word table → f16 on the GPU through the caller's 256-entry f16 LUT (the same Uint16Array
// the JS t8 path indexes), integer-only, so the table is bit-identical to the CPU path by construction. One thread =
// 2 elements = one output u32. 2-D dispatch (row = 65535 workgroups) for tables over 16.7M pairs.
const DEQ8 = `
struct P { n2: u32, xw: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> lut: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
fn lu(v: u32) -> u32 { return (lut[v >> 1u] >> ((v & 1u) * 16u)) & 0xffffu; }
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = (wg.y * p.xw + wg.x) * 256u + li;
  if (i >= p.n2) { return; }
  let word = q[i / 2u]; let sh = (i & 1u) * 16u;
  let a = (word >> sh) & 0xffu; let b = (word >> (sh + 8u)) & 0xffu;
  o[i] = lu(a) | (lu(b) << 16u);
}`;
// E277: callers may start this compile before the download (cold visit: its first compile cost ≈ 275 ms, E276).
export const deq8Pipeline = (device) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: DEQ8 }), entryPoint: 'main' } });

export class GpuEmbedder {
  // model: an entry of MODELS. mma: subgroup-matrix GEMMs (device must have chromium-experimental-subgroup-matrix) or
  // fma kernels. h16 (fma only, default true): f16 multiplies in the GEMMs. maxB: max sequences per call; maxRows:
  // max packed rows per call (buffers sized for it). G: per-sequence row granularity of the packed layout (4).
  // f32w: onnxBytes is the fp32 export (onnx/model.onnx, the same initializer names with dtype float): every weight stays
  // f32 on the GPU and the kernels bind it as f32 (dtype 'fp32'); f16 multiplies are off (h16 ignored).
  static async create(device, onnxBytes, { model, mma = true, h16 = true, maxB = 128, maxRows = 8192, targetWG = 64, maxSplit = 4, G = 4, nRead = 2, q4 = false, u8tab = null, mark = () => {}, initRows = 512, parsed = null, rawUpload = true, gemv = true, noSG = false, f32w = false } = {}) {
    // E1041: noSG (adapter without `subgroups`) exists for every attention kernel: v3 / v3s (E1041c / d) and dk (bge-base,
    // E1041e — gated before it counts)
    if (noSG && mma) throw new Error('subgroup-matrix GEMM needs subgroups');
    if (!model) throw new Error('model config required');
    if (f32w && (q4 || u8tab || !rawUpload)) throw new Error('f32 weights: no q4 / u8 table / non-raw upload');
    const g = new GpuEmbedder(); g.device = device; g.maxB = maxB; g.maxRows = maxRows; g.targetWG = targetWG; g.maxSplit = maxSplit; g.G = G;
    g.h16 = !mma && h16 && !f32w; g.mma = mma; g.model = model; g.f32w = f32w;
    const D = model.D, FF = model.FF, D3 = 3 * D; g.D = D; g.H = D / model.DH;
    // E713 (dev): calls with ≤ GEMV_R packed rows use the short-input GEMV on the fma path (gemv_b1.js)
    g.gemv = gemv && !mma;
    const ptGemv = g.gemv ? Math.max(...[[D, D3], [D, D], [D, FF], [FF, D]].map(([K, N]) => (K / GEMV_KC) * 64 * N)) : 0;
    // E534: `parsed` = an initializer map already read by the loader (views into its bytes) → no second parse, and fp16
    // matrices go byte-for-byte from those views into mapped buffers (no intermediate copies; same bytes = bitwise).
    const I = parsed || onnxInits(onnxBytes);
    const WT = f32w ? 1 : 10, EB = f32w ? 4 : 2;   // ONNX dtype (1 float, 10 float16) and bytes per weight
    const rawOf = (n) => { const t = I[n]; if (!t || t.dtype !== WT) throw new Error(`missing ${f32w ? 'fp32' : 'fp16'} init ` + n); return t.raw; };
    const need = (n) => u16(rawOf(n));
    // a small tensor's values as f32 (copied: protobuf offsets are not 4-aligned)
    const vals = (n) => f32w ? new Float32Array(rawOf(n).slice().buffer) : Float32Array.from(new Float16Array(need(n).buffer));
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const up = (arr) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: S | CD, mappedAtCreation: true }); new arr.constructor(b.getMappedRange(0, arr.byteLength)).set(arr); b.unmap(); return b; };
    const upRaw = (raw) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(raw.length / 16) * 16), usage: S | CD, mappedAtCreation: true }); new Uint8Array(b.getMappedRange(0, Math.ceil(raw.length / 4) * 4), 0, raw.length).set(raw); b.unmap(); return b; };
    const f32 = (n) => up(vals(n));
    // q4: onnxBytes is the q4f16 file itself; MatMul weights are dequantised on the GPU (one command buffer)
    const work = gpuWork(device);
    let qenc = null, qpipe = null; const qtmp = [];
    if (q4) { qpipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: DEQ4 }), entryPoint: 'main' } }); qenc = device.createCommandEncoder(); }
    const deq = (n, dst, stride, col) => {
      const t = I[n + '_Q4'], s = I[n + '_scales']; if (!t || !s || t.dims[2] !== 16) throw new Error('missing q4 init ' + n);
      const [N, nb] = t.dims, K = nb * 32, qb = up(t.raw), sb = up(s.raw), ub = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | CD });
      device.queue.writeBuffer(ub, 0, new Uint32Array([K, N, nb, stride, col, 0, 0, 0])); qtmp.push(qb, sb, ub);
      const bg = bindGroup(device, 'Embedder', { layout: qpipe.getBindGroupLayout(0), entries: [qb, sb, dst, ub].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const pass = qenc.beginComputePass(); pass.setPipeline(qpipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(K / 4)); pass.end();
      return K;
    };
    const wbuf = (K, N) => device.createBuffer({ size: Math.ceil(K * N * 2 / 16) * 16, usage: S | CD });
    const wmat = (n) => { if (!q4) return rawUpload ? upRaw(rawOf(n)) : up(need(n)); const t = I[n + '_Q4']; const N = t.dims[0], K = t.dims[1] * 32, b = wbuf(K, N); deq(n, b, N, 0); return b; };
    // E276: u8tab = { q: Uint8Array (uint8 table, row-major [V][D]), lut: Uint16Array(256) f16 bits } → word table
    // dequantised on the GPU; the ONNX bytes then carry no word table.
    let wordBuf;
    if (u8tab) {
      const n = u8tab.q.length; if (n % 2 || u8tab.lut.length !== 256) throw new Error('u8tab shape');
      const p8 = await (u8tab.pipe || deq8Pipeline(device));
      const qb = up(u8tab.q), lb = up(u8tab.lut), ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
      wordBuf = device.createBuffer({ size: Math.ceil(n * 2 / 16) * 16, usage: S | CD });
      const groups = Math.ceil(n / 2 / 256), xw = Math.min(groups, 65535), yh = Math.ceil(groups / xw);
      device.queue.writeBuffer(ub, 0, new Uint32Array([n / 2, xw, 0, 0]));
      const bg = bindGroup(device, 'Embedder', { layout: p8.getBindGroupLayout(0), entries: [qb, lb, wordBuf, ub].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const e8 = device.createCommandEncoder(), pass = e8.beginComputePass(); pass.setPipeline(p8); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(xw, yh); pass.end();
      work.submit(() => [e8.finish()]); device.queue.onSubmittedWorkDone().then(() => { qb.destroy(); lb.destroy(); ub.destroy(); });
    } else wordBuf = rawUpload ? upRaw(rawOf('embeddings.word_embeddings.weight')) : up(need('embeddings.word_embeddings.weight'));
    const w = {
      word: wordBuf, pos: f32('embeddings.position_embeddings.weight'), typ: f32('embeddings.token_type_embeddings.weight'),
      lnG: f32('embeddings.LayerNorm.weight'), lnB: f32('embeddings.LayerNorm.bias'), layers: [],
    };
    for (let L = 0; L < model.layers; L++) {
      const id = (o) => 'onnx::MatMul_' + (model.mmBase + 13 * L + o), P = `encoder.layer.${L}.`;
      let qkvBuf;
      if (q4) { qkvBuf = wbuf(D, D3); deq(id(0), qkvBuf, D3, 0); deq(id(1), qkvBuf, D3, D); deq(id(4), qkvBuf, D3, 2 * D); }
      else if (!rawUpload) { const q = need(id(0)), k = need(id(1)), v = need(id(4)), qkv = new Uint16Array(D * D3); // pre-E534 path
        for (let r = 0; r < D; r++) { qkv.set(q.subarray(r * D, r * D + D), r * D3); qkv.set(k.subarray(r * D, r * D + D), r * D3 + D); qkv.set(v.subarray(r * D, r * D + D), r * D3 + 2 * D); }
        qkvBuf = up(qkv); }
      else { // E534: Q | K | V rows interleaved straight into the mapped buffer (bytes; f16 = 2 B)
        const q = rawOf(id(0)), k = rawOf(id(1)), v = rawOf(id(4)), RB = EB * D, RB3 = EB * D3;
        if (q.length !== D * RB || k.length !== D * RB || v.length !== D * RB) throw new Error('qkv shape');
        qkvBuf = device.createBuffer({ size: Math.ceil(D * RB3 / 16) * 16, usage: S | CD, mappedAtCreation: true });
        const dst = new Uint8Array(qkvBuf.getMappedRange(0, D * RB3));
        for (let r = 0; r < D; r++) { dst.set(q.subarray(r * RB, r * RB + RB), r * RB3); dst.set(k.subarray(r * RB, r * RB + RB), r * RB3 + RB); dst.set(v.subarray(r * RB, r * RB + RB), r * RB3 + 2 * RB); }
        qkvBuf.unmap(); }
      const bqkv = new Float32Array(D3);
      bqkv.set(vals(P + 'attention.self.query.bias'), 0); bqkv.set(vals(P + 'attention.self.key.bias'), D); bqkv.set(vals(P + 'attention.self.value.bias'), 2 * D);
      w.layers.push({
        qkv: qkvBuf, bqkv: up(bqkv), wo: wmat(id(10)), bo: f32(P + 'attention.output.dense.bias'),
        ln1G: f32(P + 'attention.output.LayerNorm.weight'), ln1B: f32(P + 'attention.output.LayerNorm.bias'),
        w1: wmat(id(11)), b1: f32(P + 'intermediate.dense.bias'), w2: wmat(id(12)), b2: f32(P + 'output.dense.bias'),
        ln2G: f32(P + 'output.LayerNorm.weight'), ln2B: f32(P + 'output.LayerNorm.bias'),
      });
    }
    if (q4) { work.submit(() => [qenc.finish()]); device.queue.onSubmittedWorkDone().then(() => qtmp.forEach((b) => b.destroy())); }
    const buf = (n) => device.createBuffer({ size: Math.ceil(n * 4 / 16) * 16, usage: S | CD | CS });
    // split-K partials: a GEMM splits only while (S/2)·tiles < targetWG, so S·M·N < 2·targetWG·4096 floats
    // E531: row-sized activation buffers start at initRows (fresh buffers are zero-filled on first use: E530b) and grow
    // in submit() when a call needs more rows; capacity never changes the kernels or their dispatch shapes.
    g.fixed = { seqs: buf(2 * (maxB + 1)), E: buf(maxB * D), Pt: buf(Math.max(2 * targetWG * 4096, ptGemv)) };
    g.rowBufs = (M) => ({ ids: buf(M), mask: buf(M), pos: buf(M), rowSeq: buf(M), x: buf(M * D), qkv: buf(M * D3), ctx: buf(M * D), h: buf(M * FF) });
    g.cap = Math.ceil(Math.min(maxRows, Math.max(64, initRows)) / 64) * 64;
    const a = g.a = { ...g.fixed, ...g.rowBufs(g.cap) };
    g.dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    g.Eread = Array.from({ length: nRead }, () => device.createBuffer({ size: maxB * D * 4, usage: GPUBufferUsage.MAP_READ | CD }));
    g.slotFree = Array.from({ length: nRead }, () => Promise.resolve()); g.slot = 0;
    const GK = {
      qkv: { K: D, N: D3, bias: true }, out: { K: D, N: D, bias: true, resid: true, alpha: 1 },
      ff1: { K: D, N: FF, bias: true, act: 'gelu' }, ff2: { K: FF, N: D, bias: true, resid: true, alpha: 1 },
    };
    g.GK = GK;
    const defs = { embedLN: embedLN(D, f32w), layerNorm: layerNorm(D), attention: model.att === 'v3s' ? attentionV3S({ D, DH: model.DH, CH: model.attCH ?? 96, noSG }) : (model.att === 'dk' ? attentionDK : attention)({ D, DH: model.DH, noSG }),
      pool: model.pooling === 'cls' ? poolCLS(D) : poolMean(D) };
    for (const [k, s] of Object.entries(GK)) { defs['g_' + k] = mma ? gemm({ ...s, wf32: f32w }) : gemmFallback({ ...s, h16: g.h16, wf32: f32w }); defs['r_' + k] = gemmReduce(s); if (g.gemv) defs['v_' + k] = gemvB1({ ...s, wf32: f32w }); }
    const P = {}; mark('upload_end'); // E530: timing marks only (no behaviour change)
    await Promise.all(Object.entries(defs).map(async ([k, code]) => {
      const module = device.createShaderModule({ code, label: k });
      const info = await module.getCompilationInfo(); const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length) throw new Error(`${k}: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ').slice(0, 500));
      P[k] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: k });
    }));
    g.P = P; mark('pipelines_end');
    await work.valid();
    g.w = w; g.bindAll(a);
    return g;
  }

  // (re)build every bind group over activation buffers a (E531: called again after growth)
  bindAll(a) {
    const device = this.device, P = this.P, w = this.w, g = this;
    const bg = (p, e) => bindGroup(device, 'Embedder', { layout: p.getBindGroupLayout(0), entries: Object.entries(e).map(([b, r]) => ({ binding: Number(b), resource: { buffer: r } })) });
    const gm = (k, X, W, Y, B) => ({ k, main: bg(P['g_' + k], { 0: X, 1: W, 2: Y, 3: B, 4: a.Pt, 9: g.dims }), red: bg(P['r_' + k], { 0: a.Pt, 2: Y, 3: B, 9: g.dims }),
      gv: g.gemv ? bg(P['v_' + k], { 0: X, 1: W, 4: a.Pt, 9: g.dims }) : null });
    g.B = {
      embed: bg(P.embedLN, { 0: a.ids, 1: w.word, 2: w.pos, 3: w.typ, 4: w.lnG, 5: w.lnB, 6: a.x, 7: a.pos }),
      pool: bg(P.pool, { 0: a.x, 1: a.mask, 2: a.E, 11: a.seqs }),
      layers: w.layers.map((l) => ({
        qkv: gm('qkv', a.x, l.qkv, a.qkv, l.bqkv), att: bg(P.attention, { 0: a.qkv, 1: a.mask, 2: a.ctx, 10: a.rowSeq, 11: a.seqs }),
        out: gm('out', a.ctx, l.wo, a.x, l.bo), ln1: bg(P.layerNorm, { 0: a.x, 1: l.ln1G, 2: l.ln1B }),
        ff1: gm('ff1', a.x, l.w1, a.h, l.b1), ff2: gm('ff2', a.h, l.w2, a.x, l.b2), ln2: bg(P.layerNorm, { 0: a.x, 1: l.ln2G, 2: l.ln2B }),
      })),
    };
  }

  // E531: grow the row-sized activation buffers to hold `rows` (doubling, capped at maxRows). Calls already submitted
  // keep the old buffers (their bind groups hold them); those are destroyed once the queue has drained past them.
  grow(rows) {
    if (rows <= this.cap) return;
    const cap = Math.ceil(Math.min(this.maxRows, Math.max(rows, 2 * this.cap)) / 64) * 64, old = this.a;
    this.cap = cap; this.a = { ...this.fixed, ...this.rowBufs(cap) }; this.bindAll(this.a); this.grows = (this.grows || 0) + 1;
    this.device.queue.onSubmittedWorkDone().then(() => { for (const k of ['ids', 'mask', 'pos', 'rowSeq', 'x', 'qkv', 'ctx', 'h']) old[k].destroy(); });
  }

  // rows the packed layout needs for these sequence lengths
  rowsFor(lens) { const G = this.G; let r = 0; for (const n of lens) r += Math.max(G, Math.ceil(n / G) * G); return Math.ceil(r / 32) * 32; }

  // seqIds: array of B token-id arrays (real tokens only, 1..512 each; B ≤ maxB, rowsFor(lengths) ≤ maxRows).
  // Returns Float32Array [B·D]: pooled, L2-normalised sentence embeddings.
  async embed(seqIds) { return await (await this.submit(seqIds)).done; }

  // Same input; resolves to { done: Promise<Float32Array [B·D]> } once the call is submitted (not when it finished).
  async submit(seqIds) {
    const B = seqIds.length, G = this.G;
    if (B < 1 || B > this.maxB) throw new Error(`B ${B} not in 1..${this.maxB}`);
    const seqs = new Uint32Array(2 * (B + 1)); let rows = 0;
    for (let b = 0; b < B; b++) { const n = seqIds[b].length; if (n < 1 || n > 512) throw new Error('sequence length must be 1..512'); const Lb = Math.max(G, Math.ceil(n / G) * G); seqs[2 * b] = rows; seqs[2 * b + 1] = Lb; rows += Lb; }
    const tail = (32 - (rows % 32)) % 32; seqs[2 * B] = rows; seqs[2 * B + 1] = tail; rows += tail;
    if (rows > this.maxRows) throw new Error(`packed rows ${rows} > maxRows ${this.maxRows}`);
    const ids = new Uint32Array(rows), mask = new Uint32Array(rows), pos = new Uint32Array(rows), rowSeq = new Uint32Array(rows).fill(B);
    for (let b = 0; b < B; b++) { const s0 = seqs[2 * b], Lb = seqs[2 * b + 1], src = seqIds[b]; for (let t = 0; t < Lb; t++) { rowSeq[s0 + t] = b; pos[s0 + t] = t; if (t < src.length) { ids[s0 + t] = Number(src[t]); mask[s0 + t] = 1; } } }
    // take a readback slot synchronously: wait for its previous user's readback, then hold it until ours is read
    const k = this.slot; this.slot = (k + 1) % this.Eread.length;
    const prev = this.slotFree[k]; let release; this.slotFree[k] = new Promise((r) => { release = r; });
    await prev;
    try {
      this.grow(rows);
      const d = this.device, q = d.queue, work = gpuWork(d), a = this.a, P = this.P, M = Math.ceil(rows / 64) * 64;
      // E713 (dev): ≤ GEMV_R real packed rows → short-input GEMV, and every kernel skips the all-masked tail rows
      // (dims.w = real rows; exact for the real rows, E712a)
      const real = seqs[2 * B], useV = this.gemv && real <= GEMV_R;
      this.lastPath = useV ? 'gemv' : 'tile';
      q.writeBuffer(a.ids, 0, ids); q.writeBuffer(a.mask, 0, mask); q.writeBuffer(a.pos, 0, pos); q.writeBuffer(a.rowSeq, 0, rowSeq); q.writeBuffer(a.seqs, 0, seqs);
      q.writeBuffer(this.dims, 0, new Uint32Array([M, B, 0, useV ? real : rows]));
      const ce = d.createCommandEncoder(); const pass = ce.beginComputePass();
      const run = (p, b, x, y = 1, z = 1) => { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y, z); };
      const gop = (inst) => { // split K while the GEMM has fewer than targetWG workgroups (short inputs)
        if (useV) { const s = this.GK[inst.k], S = s.K / GEMV_KC; run(P['v_' + inst.k], inst.gv, Math.ceil(s.N / 256), 1, S); run(P['r_' + inst.k], inst.red, Math.ceil((M * s.N) / 256), 1, S); return; }
        const s = this.GK[inst.k], base = (s.N / 64) * (M / 64);
        let S = 1; while (S < this.maxSplit && base * S < this.targetWG && s.K % (64 * 2 * S) === 0) S *= 2;
        run(P['g_' + inst.k], inst.main, s.N / 64, M / 64, S);
        if (S > 1) run(P['r_' + inst.k], inst.red, Math.ceil((M * s.N) / 256), 1, S);
      };
      run(P.embedLN, this.B.embed, rows);
      for (const b of this.B.layers) {
        gop(b.qkv); run(P.attention, b.att, rows / 32, this.H); gop(b.out); run(P.layerNorm, b.ln1, M);
        gop(b.ff1); gop(b.ff2); run(P.layerNorm, b.ln2, M);
      }
      run(P.pool, this.B.pool, B);
      pass.end();
      const EB = B * this.D * 4, R = this.Eread[k];
      ce.copyBufferToBuffer(a.E, 0, R, 0, EB);
      work.submit(() => [ce.finish()]);
      const done = (async () => {
        try { await work.read(R, 0, EB); const out = new Float32Array(R.getMappedRange(0, EB).slice(0)); R.unmap(); return out; }
        finally { release(); }
      })();
      return { done };
    } catch (e) { release(); throw e; }
  }
}
