// tinyfused — mxbai-rerank-xsmall-v1 cross-encoder reranker on WebGPU, rc v0.1.
// Weights: the stock onnx/model.onnx of mixedbread-ai/mxbai-rerank-xsmall-v1 (Apache-2.0), read in the page; nothing
// redistributed. Kernels: mxbai_kernels.js. Config frozen from dev experiments E448–E454 (f16 GEMM math with f32
// accumulation, f16-staged relative-position band, packed rows without padding, last layer on CLS rows only).
// SPDX-License-Identifier: MIT
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { inits } from './onnx_inits.js';
import { ownDevice } from './tf_status.js';
import { D, FF, NPOS, gemm, embedLN, embedLNv, addLN, attention, pool, gatherRows, bucketTable, u16x } from './mxbai_kernels.js';

export const MODEL = { id: 'mixedbread-ai/mxbai-rerank-xsmall-v1', rev: 'b5c6e9da73abc3711f593f705371cdbe9e0fe422', licence: 'apache-2.0', file: 'onnx/model.onnx' };
export const MODEL_URL = `https://huggingface.co/${MODEL.id}/resolve/${MODEL.rev}/${MODEL.file}`;
const L = 12;

// What this build needs, checked before anything is downloaded. Returns { ok, missing: [...], adapter }.
export async function checkSupport() {
  const missing = [];
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, missing: ['WebGPU (navigator.gpu)'] };
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter(); } catch (e) {}
  if (!adapter) return { ok: false, missing: ['a WebGPU adapter'] };
  if (!adapter.features.has('shader-f16')) missing.push("the 'shader-f16' feature");
  // E1041f (run 281): `subgroups` is optional — without it (Safari 26.1) the attention sums partials through workgroup
  // memory, which needs ≥ 20 KB of it (the default limit is 16 KB; the device then requests the adapter's limit)
  const info = adapter.info || {};
  if (adapter.features.has('subgroups')) { if (info.subgroupMinSize !== undefined && info.subgroupMinSize < 4) missing.push(`subgroups of at least 4 lanes (adapter minimum ${info.subgroupMinSize})`); }
  else if (adapter.limits.maxComputeWorkgroupStorageSize < 20480) missing.push("the 'subgroups' feature (or ≥ 20 KB of workgroup memory)");
  return { ok: missing.length === 0, missing, adapter };
}

// createReranker({ device?, modelBytes?, fetch?, onProgress?, maxRows? }) → { score, rerank, release, stats, adapterInfo }
// score(ids, mask, B, S): B pairs of S tokens (one query's passages, right-padded as tokenizers do), ids / mask any
//   integer typed array or BigInt64Array [B·S] → Promise<Float32Array [B]> logits (higher = more relevant).
// rerank(query, passages, tokenizer): tokenizer = a transformers.js tokenizer (AutoTokenizer for this model) →
//   [{ index, score }] sorted by score.
const CONV_CODE = `@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
struct U { n: u32, off: u32, a: u32, b: u32 };
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; let j = 2u * i; if (j >= u.n) { return; }
  let hi = select(0.0, src[j + 1u], j + 1u < u.n);
  dst[u.off + i] = pack2x16float(vec2f(src[j], hi)); }`;
export async function createReranker(opts = {}) {
  if (opts.device) return buildReranker(opts.device, null, false, opts);
  const sup = await checkSupport();
  // E780: shader-f16 is optional for the f32-math config (U16X storage); every other lack stays fatal
  const miss = sup.missing.filter((m) => !(m.includes('shader-f16') && opts.gemm32 && opts.pos32s));
  if (!sup.adapter || miss.length) throw new Error('tinyfused mxbai: this browser / GPU lacks ' + (miss.length ? miss : sup.missing).join(', '));
  const adapter = sup.adapter;
  const rl = {};
  if (opts.f32) Object.assign(rl, { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize });
  const sg = adapter.features.has('subgroups');
  if (opts.pos32s) { const ch = opts.attCh || 8, rs = opts.attRs || 16, need = 2 * (31 + ch) * rs * 16 + 2 * ch * 256 + 128 * ch + 16 + (sg ? 0 : 512 * ch);
    if (adapter.limits.maxComputeWorkgroupStorageSize < need) throw new Error(`pos32s needs ${need} B of workgroup memory`); rl.maxComputeWorkgroupStorageSize = adapter.limits.maxComputeWorkgroupStorageSize; }
  if (!sg) rl.maxComputeWorkgroupStorageSize = adapter.limits.maxComputeWorkgroupStorageSize;   // E1041f: + 4 KB partials
  const lim = Object.keys(rl).length ? { requiredLimits: rl } : {};
  // the device we create is ours: destroyed if the build fails, and by release()
  return ownDevice(adapter, { requiredFeatures: [...(adapter.features.has('shader-f16') ? ['shader-f16'] : []), ...(sg ? ['subgroups'] : [])], ...lim },
    (device) => buildReranker(device, adapter, true, opts));
}

async function buildReranker(device, adapter, ownsDevice, opts) {
  const U16 = !!opts.u16x || !device.features.has('shader-f16'); // E780
  if (U16 && !(opts.gemm32 && opts.pos32s)) throw new Error('tinyfused mxbai: without shader-f16 only the f32-math config (gemm32 + pos32s) runs');
  const maxRows = opts.maxRows || 16 * 512;
  // E792b: with gpuConv the conversion pipeline compiles asynchronously from here (overlaps fetch + parse)
  const GC0 = !opts.f32 && !!opts.gpuConv;
  const convPP = GC0 ? device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: CONV_CODE, label: 'f32to16' }), entryPoint: 'main' }, label: 'f32to16' }) : null;
  let u8 = opts.modelBytes;
  if (!u8) u8 = await fetchModel(opts.fetch || fetch, opts.onProgress);
  const I = inits(u8);
  const convPA = convPP ? await convPP : null;
  const S_ = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
  const f32 = (n) => { const t = I[n]; if (!t || t.dtype !== 1) throw new Error('missing fp32 init ' + n); const c = t.raw.slice(); return new Float32Array(c.buffer, 0, c.byteLength / 4); };
  const stats = { inexact: 0, values: 0 };
  const F32 = !!opts.f32; // E769: every weight stored as f32, f32 GEMM math, f32 position rows (no f16 anywhere)
  const FM = F32 || !!opts.f32math; // E769b: f16-stored weights (exact: inexact 0), f32 GEMM math + f32 position rows
  // E774 split: gemm32 / pos32 override FM per half (undefined = follow FM)
  const G32 = opts.gemm32 !== undefined ? !!opts.gemm32 : FM, P32 = opts.pos32 !== undefined ? !!opts.pos32 : FM;
  const P32S = !!opts.pos32s; // E775: f32 band staged in workgroup memory (replaces pos32's global reads)
  stats.f32 = F32; stats.f32math = FM; stats.gemm32 = G32; stats.pos32 = P32 && !P32S; stats.pos32s = P32S;
  // E791: the exactness count is a property of the pinned file (inexact 0, E769b / E790); counted only on request.
  const CHK = opts.checkExact !== undefined ? !!opts.checkExact : true;
  stats.checked = CHK;
  const toH = (a) => { if (F32) return a; const h = Float16Array.from(a); if (CHK) for (let i = 0; i < a.length; i++) if (h[i] !== a[i]) stats.inexact++; stats.values += a.length; return h; };
  const owned = [], loading = gpuWork(device);
  /* E792: f32 → f16 on the GPU (opts.gpuConv). f32 bytes go through one reused 32 MB staging buffer; a compute pass writes
     pack2x16float pairs = the byte layout of Float16Array (element 2i in the low half), exact because every value is
     representable (inexact 0). The destination is read by the F16 and U16X kernels exactly as an uploaded Float16Array. */
  const GC = !F32 && !!opts.gpuConv;
  stats.gpuConv = GC;
  const CH = 8 * 1024 * 1024; let convP = null, stg = null, ub = null;
  const gpuH = (src) => {
    const u8b = src instanceof Uint8Array ? src : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
    const n = u8b.byteLength / 4;
    const dst = device.createBuffer({ size: Math.max(16, Math.ceil(Math.ceil(n / 2) * 4 / 16) * 16), usage: S_ | CD }); owned.push(dst);
    if (!convP) {
      convP = convPA; // E792b: compiled async above
      stg = device.createBuffer({ size: CH * 4, usage: S_ | CD }); ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    }
    const bg = bindGroup(device, 'mxbai reranker', { layout: convP.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: stg } }, { binding: 1, resource: { buffer: dst } }, { binding: 2, resource: { buffer: ub } }] });
    for (let s = 0; s < n; s += CH) {
      const m = Math.min(CH, n - s);
      device.queue.writeBuffer(ub, 0, new Uint32Array([m, s / 2, 0, 0]));
      device.queue.writeBuffer(stg, 0, u8b, s * 4, m * 4);
      const enc = device.createCommandEncoder(); const p = enc.beginComputePass();
      p.setPipeline(convP); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(Math.ceil(m / 2) / 256)); p.end();
      loading.submit(() => [enc.finish()]);
    }
    stats.values += n; return dst;
  };
  const upH = (a) => (GC ? gpuH(a) : up(toH(a)));
  const rawF32 = (n) => { const t = I[n]; if (!t || t.dtype !== 1) throw new Error('missing fp32 init ' + n); return t.raw; };
  const up = (arr, usage = S_ | CD) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage, mappedAtCreation: true }); new arr.constructor(b.getMappedRange(0, arr.byteLength)).set(arr); b.unmap(); owned.push(b); return b; };
  const buf = (bytes, usage = S_ | CD | CS) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage }); owned.push(b); return b; };

  const mm = Object.keys(I).filter((n) => n.startsWith('onnx::MatMul_'));
  if (mm.length !== 6 * L) throw new Error('expected 72 MatMul inits, got ' + mm.length);
  const P = (l) => `deberta.encoder.layer.${l}.`;
  const layers = [];
  for (let l = 0; l < L; l++) {
    const [wq, wk, wv, wo, wi, wout] = mm.slice(6 * l, 6 * l + 6).map(f32);
    const qkv = new Float32Array(D * 3 * D);
    for (let r = 0; r < D; r++) { qkv.set(wq.subarray(r * D, r * D + D), r * 3 * D); qkv.set(wk.subarray(r * D, r * D + D), r * 3 * D + D); qkv.set(wv.subarray(r * D, r * D + D), r * 3 * D + 2 * D); }
    const bqkv = new Float32Array(3 * D); bqkv.set(f32(P(l) + 'attention.self.query_proj.bias'), 0); bqkv.set(f32(P(l) + 'attention.self.key_proj.bias'), D); bqkv.set(f32(P(l) + 'attention.self.value_proj.bias'), 2 * D);
    const qk = new Float32Array(D * 2 * D); for (let r = 0; r < D; r++) { qk.set(wq.subarray(r * D, r * D + D), r * 2 * D); qk.set(wk.subarray(r * D, r * D + D), r * 2 * D + D); }
    layers.push({
      qkv: upH(qkv), bqkv: up(bqkv), qk: upH(qk), bqk: up(bqkv.slice(0, 2 * D)),
      wo: upH(wo), bo: up(f32(P(l) + 'attention.output.dense.bias')), g1: up(f32(P(l) + 'attention.output.LayerNorm.weight')), b1: up(f32(P(l) + 'attention.output.LayerNorm.bias')),
      wi: upH(wi), bi: up(f32(P(l) + 'intermediate.dense.bias')), wout: upH(wout), bout: up(f32(P(l) + 'output.dense.bias')),
      g2: up(f32(P(l) + 'output.LayerNorm.weight')), b2: up(f32(P(l) + 'output.LayerNorm.bias')),
    });
  }
  const word = GC ? gpuH(rawF32('deberta.embeddings.word_embeddings.weight')) : up(toH(f32('deberta.embeddings.word_embeddings.weight')));
  const eG = up(f32('deberta.embeddings.LayerNorm.weight')), eB = up(f32('deberta.embeddings.LayerNorm.bias'));
  const Wp = up(f32('pooler.dense.weight')), bp = up(f32('pooler.dense.bias')), cw = up(f32('classifier.weight')), cbias = up(f32('classifier.bias'));
  const { idxT, disagree } = bucketTable(); const idxB = up(idxT);
  stats.bucket_disagree = disagree;

  stats.kernels = U16 ? 'U16X' : 'F16';
  const mk = async (code, label) => { if (U16) code = u16x(code); return device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' }, label }); };
  const [pQkv, pO, pI, pOut, pPos, pEmb, pAddln, pLn, pAtt, pAttC, pGather, pPool] = await Promise.all([
    mk(gemm({ K: D, N: 3 * D, f32w: F32, f32math: G32 }), 'qkv'), mk(gemm({ K: D, N: D, f32w: F32, f32math: G32 }), 'o'), mk(gemm({ K: D, N: FF, act: 'gelu', f32w: F32, f32math: G32 }), 'i'), mk(gemm({ K: FF, N: D, f32w: F32, f32math: G32 }), 'out'),
    mk(gemm({ K: D, N: 2 * D, f32math: true, f32w: F32 }), 'pos'), mk(F32 ? embedLNv(true) : embedLN, 'emb'), mk(addLN(true), 'addln'), mk(addLN(false), 'ln'),
    mk(attention({ f32pos: P32, f32stage: P32S, ch: opts.attCh, rs: opts.attRs, noSG: !device.features.has('subgroups') }), 'att'), mk(attention({ clsOnly: true, f32pos: P32, f32stage: P32S, ch: opts.attCh, rs: opts.attRs, noSG: !device.features.has('subgroups') }), 'attC'), mk(gatherRows, 'gather'), mk(pool, 'pool')]);
  if (stg) { await device.queue.onSubmittedWorkDone(); stg.destroy(); ub.destroy(); stg = ub = null; } // E792 staging freed
  const bg = (p, e) => bindGroup(device, 'mxbai reranker', { layout: p.getBindGroupLayout(0), entries: Object.entries(e).map(([b, r]) => ({ binding: Number(b), resource: { buffer: r } })) });
  const uni = (v) => up(new Uint32Array(v), GPUBufferUsage.UNIFORM | CD);

  // input-independent: posQ | posK = LN(rel_embeddings) · [Wq | Wk] + [bq | bk] per layer, f32 math, once at load
  const rel = up(f32('deberta.encoder.rel_embeddings.weight')), relN = buf(NPOS * D * 4);
  const pqk = buf(L * NPOS * 2 * D * 4);
  {
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(pLn); pass.setBindGroup(0, bg(pLn, { 0: rel, 1: relN, 2: up(f32('deberta.encoder.LayerNorm.weight')), 3: up(f32('deberta.encoder.LayerNorm.bias')) })); pass.dispatchWorkgroups(NPOS);
    const dimsP = uni([NPOS, 0, 0, NPOS]);
    pass.end();
    const tmps = [];
    for (let l = 0; l < L; l++) {
      const tmp = device.createBuffer({ size: NPOS * 2 * D * 4, usage: S_ | CS }); tmps.push(tmp);
      const p2 = enc.beginComputePass(); p2.setPipeline(pPos); p2.setBindGroup(0, bg(pPos, { 0: relN, 1: layers[l].qk, 2: tmp, 3: layers[l].bqk, 9: dimsP })); p2.dispatchWorkgroups(2 * D / 64, NPOS / 64); p2.end();
      enc.copyBufferToBuffer(tmp, 0, pqk, l * NPOS * 2 * D * 4, NPOS * 2 * D * 4);
    }
    loading.submit(() => [enc.finish()]); await device.queue.onSubmittedWorkDone();
    await loading.valid();
    tmps.forEach((t) => t.destroy());
  }

  const Mmax = Math.ceil(maxRows / 64) * 64;
  const A = { ids: buf(Mmax * 4), mask: buf(Mmax * 4), X: buf(Mmax * D * 4), QKV: buf(Mmax * 3 * D * 4), C: buf(Mmax * D * 4), T: buf(Mmax * D * 4), H: buf(Mmax * FF * 4),
    logit: buf(64 * 4), offs: buf(65 * 4), Xc: buf(64 * D * 4), Cc: buf(64 * D * 4), Tc: buf(64 * D * 4), Hc: buf(64 * FF * 4) };
  const rb = device.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | CD }); owned.push(rb);
  const dimsG = buf(16, GPUBufferUsage.UNIFORM | CD), dimsC = buf(16, GPUBufferUsage.UNIFORM | CD);
  const dimsA = Array.from({ length: L }, () => buf(16, GPUBufferUsage.UNIFORM | CD));
  const wl = layers[L - 1];
  const G = {
    emb: bg(pEmb, { 0: A.ids, 1: word, 2: eG, 3: eB, 4: A.X, 5: A.mask }),
    L: layers.map((w, l) => ({
      qkv: bg(pQkv, { 0: A.X, 1: w.qkv, 2: A.QKV, 3: w.bqkv, 9: dimsG }),
      att: bg(pAtt, { 0: A.QKV, 1: A.offs, 2: A.C, 3: pqk, 4: idxB, 9: dimsA[l] }),
      o: bg(pO, { 0: A.C, 1: w.wo, 2: A.T, 3: w.bo, 9: dimsG }),
      ln1: bg(pAddln, { 0: A.T, 1: A.X, 2: w.g1, 3: w.b1 }),
      i: bg(pI, { 0: A.X, 1: w.wi, 2: A.H, 3: w.bi, 9: dimsG }),
      out: bg(pOut, { 0: A.H, 1: w.wout, 2: A.T, 3: w.bout, 9: dimsG }),
      ln2: bg(pAddln, { 0: A.T, 1: A.X, 2: w.g2, 3: w.b2 }),
    })),
    C: { // last layer: K / V for every row, everything after attention for the B CLS rows only
      att: bg(pAttC, { 0: A.QKV, 1: A.offs, 2: A.Cc, 3: pqk, 4: idxB, 9: dimsA[L - 1] }),
      gather: bg(pGather, { 0: A.X, 1: A.Xc, 2: A.offs }),
      o: bg(pO, { 0: A.Cc, 1: wl.wo, 2: A.Tc, 3: wl.bo, 9: dimsC }),
      ln1: bg(pAddln, { 0: A.Tc, 1: A.Xc, 2: wl.g1, 3: wl.b1 }),
      i: bg(pI, { 0: A.Xc, 1: wl.wi, 2: A.Hc, 3: wl.bi, 9: dimsC }),
      out: bg(pOut, { 0: A.Hc, 1: wl.wout, 2: A.Tc, 3: wl.bout, 9: dimsC }),
      ln2: bg(pAddln, { 0: A.Tc, 1: A.Xc, 2: wl.g2, 3: wl.b2 }),
      pool: bg(pPool, { 0: A.Xc, 1: Wp, 2: bp, 3: cw, 4: A.logit, 5: cbias }),
    },
  };

  let busy = Promise.resolve(), released = false;
  async function score0(ids, mask, B, S) {
    if (released) throw new Error('reranker released');
    if (!(B >= 1 && B <= 64 && S >= 1 && S <= NPOS)) throw new Error(`unsupported call: B ${B} (1–64), S ${S} (1–${NPOS})`);
    if (ids.length !== B * S || mask.length !== B * S) throw new Error('ids / mask length must be B·S');
    const offs = new Uint32Array(B + 1), pid = [];
    for (let b = 0; b < B; b++) { // right-padded masks: pair b's real tokens are its first len_b positions
      let len = 0; while (len < S && Number(mask[b * S + len]) !== 0) len++;
      for (let t = len; t < S; t++) if (Number(mask[b * S + t]) !== 0) throw new Error('mask is not right-padded');
      if (len === 0) throw new Error('empty pair ' + b);
      for (let t = 0; t < len; t++) pid.push(Number(ids[b * S + t]));
      offs[b + 1] = offs[b] + len;
    }
    const M = offs[B];
    if (M > Mmax) throw new Error(`call too large: ${M} tokens > maxRows ${Mmax}`);
    const Mp = Math.ceil(M / 64) * 64;
    device.queue.writeBuffer(A.ids, 0, Uint32Array.from(pid)); device.queue.writeBuffer(A.mask, 0, new Uint32Array(M).fill(1));
    device.queue.writeBuffer(A.offs, 0, offs);
    device.queue.writeBuffer(dimsG, 0, new Uint32Array([S, B, 0, M]));
    device.queue.writeBuffer(dimsC, 0, new Uint32Array([1, B, 0, B]));
    for (let l = 0; l < L; l++) device.queue.writeBuffer(dimsA[l], 0, new Uint32Array([S, B, l * NPOS, M]));
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    const SK = opts.skip; // E776 ablation profile only: 'att' | 'gemm' drops those dispatches (outputs meaningless)
    const run = (p, g, x, y = 1, z = 1) => {
      if (SK === 'att' && (p === pAtt || p === pAttC)) return;
      if (SK === 'gemm' && (p === pQkv || p === pO || p === pI || p === pOut)) return;
      pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(x, y, z); };
    run(pEmb, G.emb, M);
    for (let l = 0; l < L - 1; l++) {
      const g = G.L[l];
      run(pQkv, g.qkv, 3 * D / 64, Mp / 64);
      run(pAtt, g.att, Math.ceil(S / 32), 6, B);
      run(pO, g.o, D / 64, Mp / 64);
      run(pAddln, g.ln1, M);
      run(pI, g.i, FF / 64, Mp / 64);
      run(pOut, g.out, D / 64, Mp / 64);
      run(pAddln, g.ln2, M);
    }
    const c = G.C;
    run(pQkv, G.L[L - 1].qkv, 3 * D / 64, Mp / 64);
    run(pAttC, c.att, 1, 6, B);
    run(pGather, c.gather, B);
    run(pO, c.o, D / 64, 1);
    run(pAddln, c.ln1, B);
    run(pI, c.i, FF / 64, 1);
    run(pOut, c.out, D / 64, 1);
    run(pAddln, c.ln2, B);
    run(pPool, c.pool, B);
    pass.end();
    enc.copyBufferToBuffer(A.logit, 0, rb, 0, 256);
    const work = gpuWork(device);
    work.submit(() => [enc.finish()]);
    await work.read(rb); const out = new Float32Array(rb.getMappedRange(0, B * 4).slice(0)); rb.unmap();
    return out;
  }
  // calls are serialised (one set of activation buffers)
  const score = (ids, mask, B, S) => { const p = busy.then(() => score0(ids, mask, B, S)); busy = p.catch(() => {}); return p; };
  async function rerank(query, passages, tokenizer) {
    const e = tokenizer(new Array(passages.length).fill(query), { text_pair: passages, padding: true, truncation: true, max_length: 512 });
    const s = await score(e.input_ids.data, e.attention_mask.data, passages.length, e.input_ids.dims[1]);
    return Array.from(s, (v, index) => ({ index, score: v })).sort((a, b) => b.score - a.score);
  }
  function release() { released = true; owned.forEach((b) => b.destroy()); if (ownsDevice) { try { device.destroy(); } catch (_) { /* already lost */ } } }
  const dbg = opts.exposeBuffers ? { device, word, qkv0: layers[0].qkv, wout11: layers[L - 1].wout } : undefined; // E792 test hook only
  return { device, score, rerank, release, stats, _bufs: dbg, adapterInfo: adapter ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture } : null };
}

// fetch the stock ONNX file with progress (bytes so far, total) → Uint8Array
export async function fetchModel(f = fetch, onProgress) {
  const r = await f(MODEL_URL);
  if (!r.ok) throw new Error(`model download failed: HTTP ${r.status}`);
  const total = Number(r.headers.get('content-length')) || 0;
  if (!r.body || !onProgress) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; onProgress(n, total); }
  const u8 = new Uint8Array(n); let o = 0; for (const p of parts) { u8.set(p, o); o += p.length; } return u8;
}
