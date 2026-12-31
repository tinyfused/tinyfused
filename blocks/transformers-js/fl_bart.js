// Florence-2-base BART text encoder in WGSL (MIT, tinyfused lab, run 274, E1006 = build M2).
// SPDX-License-Identifier: MIT
// d 768, 12 heads × 64, 6 post-LN layers, FFN 3072 GELU(erf), LN eps 1e-5, learned positions with offset 2,
// layernorm_embedding before layer 0. Batch 1, no padding (attention mask all ones). Tokens [L][768] row-major, f32.
// Weights come from encoder_model.onnx: each linear = MatMul(x, W[K][N]) + Add(bias); mapped through the graph.
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { graphNodes } from './fl_onnx_edit.js';
const D = 768, H = 12, HD = 64, FF = 3072, EPS = 1e-5;

export function mapLinears(bytes, W) {
  const all = { ...W.named }; for (const r of W.anon) all[r.name] = r;
  const nodes = graphNodes(bytes); const prod = {}; for (const n of nodes) for (const o of n.out) prod[o] = n;
  const lin = {}; const pos = { names: [] };
  for (const n of nodes) {
    if (n.op !== 'Add') continue;
    const bi = n.in.find((i) => /\.bias$/.test(i) && all[i]); if (!bi) continue;
    const other = n.in.find((i) => i !== bi); const mm = prod[other];
    if (!mm || mm.op !== 'MatMul' || !all[mm.in[1]]) continue;
    lin[bi.replace(/\.bias$/, '')] = { W: all[mm.in[1]], B: all[bi] };
  }
  return { lin, all, nodes };
}

const LNK = (M) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> Bt: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
var<workgroup> red: array<f32, 64>;
fn rsum(v: f32, li: u32) -> f32 { red[li] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r; }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x; if (m >= ${M}u) { return; } let b = m * ${D}u;
  var s0 = 0.0; for (var c = li; c < ${D}u; c += 64u) { s0 += X[b + c]; }
  let mean = rsum(s0, li) / ${D}.0;
  var s1 = 0.0; for (var c = li; c < ${D}u; c += 64u) { let d = X[b + c] - mean; s1 += d * d; }
  let rs = inverseSqrt(rsum(s1, li) / ${D}.0 + ${EPS});
  for (var c = li; c < ${D}u; c += 64u) { Out[b + c] = (X[b + c] - mean) * rs * G[c] + Bt[c]; }
}`;
// inputs_embeds + positions[t + 2]
const ADDPOS = (L) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) { let e = g.x; if (e >= ${L * D}u) { return; } Out[e] = X[e] + P[e + ${2 * D}u]; }`;
// attention: QKV [L][2304] (q pre-scaled by 1/8, folded into Wq / bq — exact, power of two); one thread per query,
// 64 queries × 1 head per workgroup, K / V tiles of 32 keys in workgroup memory, softmax per tile (online across tiles).
const ATT = (L) => `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;
var<workgroup> Ks: array<f32, ${32 * HD}>; var<workgroup> Vs: array<f32, ${32 * HD}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let t = wg.x * 64u + li; let ok = t < ${L}u; let tq = min(t, ${L - 1}u);
  var q: array<f32, ${HD}>; var acc: array<f32, ${HD}>; var s: array<f32, 32>;
  for (var d = 0u; d < ${HD}u; d++) { q[d] = Q[tq * ${3 * D}u + h * ${HD}u + d]; acc[d] = 0.0; }
  var mx = -3.0e38; var l = 0.0;
  for (var j0 = 0u; j0 < ${L}u; j0 += 32u) {
    for (var e = li; e < ${32 * HD}u; e += 64u) { let j = j0 + e / ${HD}u; let d = e % ${HD}u; let jj = min(j, ${L - 1}u);
      Ks[e] = Q[jj * ${3 * D}u + ${D}u + h * ${HD}u + d]; Vs[e] = Q[jj * ${3 * D}u + ${2 * D}u + h * ${HD}u + d]; }
    workgroupBarrier();
    let nj = min(32u, ${L}u - j0); var tm = mx;
    for (var j = 0u; j < nj; j++) { var a = 0.0; for (var d = 0u; d < ${HD}u; d++) { a += q[d] * Ks[j * ${HD}u + d]; } s[j] = a; tm = max(tm, a); }
    let sc = exp(mx - tm); l = l * sc; for (var d = 0u; d < ${HD}u; d++) { acc[d] = acc[d] * sc; }
    for (var j = 0u; j < nj; j++) { let p = exp(s[j] - tm); l += p; for (var d = 0u; d < ${HD}u; d++) { acc[d] += p * Vs[j * ${HD}u + d]; } }
    mx = tm;
    workgroupBarrier();
  }
  if (ok) { for (var d = 0u; d < ${HD}u; d++) { Out[t * ${D}u + h * ${HD}u + d] = acc[d] / l; } }
}`;

// ATT2 (E1006b): 128 threads per (32-query tile, head). Thread li owns query row r = li / 4; scores for 8 keys
// (cols (li % 4)·8 …) and output dims (li % 4)·16 … +16. Online softmax across 32-key tiles; row stats kept
// redundantly in the 4 threads of a row (identical arithmetic → identical values).
const ATT2 = (L) => `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;
var<workgroup> Qs: array<f32, ${32 * HD}>; var<workgroup> Ks: array<f32, ${32 * HD}>; var<workgroup> Vs: array<f32, ${32 * HD}>;
var<workgroup> Ss: array<f32, ${32 * 33}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let q0 = wg.x * 32u; let r = li / 4u; let part = li % 4u;
  for (var e = li; e < ${32 * HD}u; e += 128u) { let t = min(q0 + e / ${HD}u, ${L - 1}u); Qs[e] = Q[t * ${3 * D}u + h * ${HD}u + e % ${HD}u]; }
  var acc: array<f32, 16>; for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
  var mx = -3.0e38; var l = 0.0;
  for (var j0 = 0u; j0 < ${L}u; j0 += 32u) {
    for (var e = li; e < ${32 * HD}u; e += 128u) { let j = min(j0 + e / ${HD}u, ${L - 1}u); let d = e % ${HD}u;
      Ks[e] = Q[j * ${3 * D}u + ${D}u + h * ${HD}u + d]; Vs[e] = Q[j * ${3 * D}u + ${2 * D}u + h * ${HD}u + d]; }
    workgroupBarrier();
    for (var c = 0u; c < 8u; c++) { let j = part * 8u + c; var a = 0.0;
      for (var d = 0u; d < ${HD}u; d++) { a += Qs[r * ${HD}u + d] * Ks[j * ${HD}u + d]; }
      Ss[r * 33u + j] = select(-3.0e38, a, j0 + j < ${L}u); }
    workgroupBarrier();
    var tm = mx; for (var j = 0u; j < 32u; j++) { tm = max(tm, Ss[r * 33u + j]); }
    let sc = exp(mx - tm); l = l * sc; for (var i = 0u; i < 16u; i++) { acc[i] = acc[i] * sc; }
    for (var j = 0u; j < 32u; j++) { let p = exp(Ss[r * 33u + j] - tm); l += p;
      for (var i = 0u; i < 16u; i++) { acc[i] += p * Vs[j * ${HD}u + part * 16u + i]; } }
    mx = tm;
    workgroupBarrier();
  }
  let t = q0 + r; if (t < ${L}u) { for (var i = 0u; i < 16u; i++) { Out[t * ${D}u + h * ${HD}u + part * 16u + i] = acc[i] / l; } }
}`;

// ATT3 (E1006c): ATT2 with the query row in registers (16 × vec4) and K / V tiles read as vec4 from workgroup memory.
const ATT3 = (L) => `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;
var<workgroup> Ks: array<vec4f, ${32 * HD / 4}>; var<workgroup> Vs: array<vec4f, ${32 * HD / 4}>;
var<workgroup> Ss: array<f32, ${32 * 33}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let q0 = wg.x * 32u; let r = li / 4u; let part = li % 4u;
  let tq = min(q0 + r, ${L - 1}u); let qb = tq * ${3 * D}u + h * ${HD}u;
  var q: array<vec4f, 16>; for (var i = 0u; i < 16u; i++) { q[i] = vec4f(Q[qb + 4u * i], Q[qb + 4u * i + 1u], Q[qb + 4u * i + 2u], Q[qb + 4u * i + 3u]); }
  var acc: array<vec4f, 4>; for (var i = 0u; i < 4u; i++) { acc[i] = vec4f(0.0); }
  var mx = -3.0e38; var l = 0.0;
  for (var j0 = 0u; j0 < ${L}u; j0 += 32u) {
    for (var e = li; e < ${32 * HD / 4}u; e += 128u) { let j = min(j0 + e / 16u, ${L - 1}u); let b = j * ${3 * D}u + h * ${HD}u + (e % 16u) * 4u;
      Ks[e] = vec4f(Q[b + ${D}u], Q[b + ${D + 1}u], Q[b + ${D + 2}u], Q[b + ${D + 3}u]);
      Vs[e] = vec4f(Q[b + ${2 * D}u], Q[b + ${2 * D + 1}u], Q[b + ${2 * D + 2}u], Q[b + ${2 * D + 3}u]); }
    workgroupBarrier();
    for (var c = 0u; c < 8u; c++) { let j = part * 8u + c; var a = vec4f(0.0);
      for (var i = 0u; i < 16u; i++) { a = fma(q[i], Ks[j * 16u + i], a); }
      Ss[r * 33u + j] = select(-3.0e38, a.x + a.y + a.z + a.w, j0 + j < ${L}u); }
    workgroupBarrier();
    var tm = mx; for (var j = 0u; j < 32u; j++) { tm = max(tm, Ss[r * 33u + j]); }
    let sc = exp(mx - tm); l = l * sc; for (var i = 0u; i < 4u; i++) { acc[i] = acc[i] * sc; }
    for (var j = 0u; j < 32u; j++) { let p = exp(Ss[r * 33u + j] - tm); l += p;
      for (var i = 0u; i < 4u; i++) { acc[i] = fma(vec4f(p), Vs[j * 16u + part * 4u + i], acc[i]); } }
    mx = tm;
    workgroupBarrier();
  }
  let t = q0 + r; if (t < ${L}u) { let ob = t * ${D}u + h * ${HD}u + part * 16u;
    for (var i = 0u; i < 4u; i++) { let o = acc[i] / l; Out[ob + 4u * i] = o.x; Out[ob + 4u * i + 1u] = o.y; Out[ob + 4u * i + 2u] = o.z; Out[ob + 4u * i + 3u] = o.w; } }
}`;

export function buildEncoder(dev, M, L, opts) {
  const { gemm3, st = 'f32', createBuffer = dev.createBuffer.bind(dev) } = opts; const { lin, all } = M;
  const find = (re) => { const k = Object.keys(all).find((n) => re.test(n)); if (!k) throw new Error('missing ' + re); return all[k]; };
  const findLin = (re) => { const k = Object.keys(lin).find((n) => re.test(n)); if (!k) throw new Error('missing linear ' + re + ' have ' + Object.keys(lin).slice(0, 8).join(',')); return lin[k]; };
  const U = GPUBufferUsage, MP = Math.ceil(L / 64) * 64;
  const buf = (n, data) => { const b = createBuffer({ size: Math.max(16, Math.ceil(n * 4 / 16) * 16), usage: U.STORAGE | U.COPY_DST | U.COPY_SRC }); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
  const h16buf = (f32) => { const h = new Float16Array(f32.length); h.set(f32); const b = createBuffer({ size: Math.ceil(h.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST }); dev.queue.writeBuffer(b, 0, h); return b; };
  const wbuf = (f32) => (st === 'f32' ? buf(f32.length, f32) : h16buf(f32));
  // E1118 (run 346): opts.raw — weights from parseOnnxRaw go up as their file f16 bits (patched elements =
  // Float16Array(patched f32), the bytes h16buf gives); the fused QKV is a row interleave of the three f16 arrays
  // (exact only with qEpi, where Wq is not scaled).
  const RAW = !!opts.raw && st !== 'f32';
  if (RAW && !opts.qEpi) throw new Error('raw path needs qEpi');
  const f16of = (b) => { const h = new Float16Array(1); h[0] = new Float32Array(new Uint32Array([b >>> 0]).buffer)[0]; return new Uint16Array(h.buffer)[0]; };
  const rawh = (w) => { if (!w.raw16) throw new Error('not raw: ' + w.name); let h = w.raw16; if (w.fix) { h = h.slice(); for (const [i, b] of w.fix) h[i] = f16of(b); } return h; };
  const hbuf = (h) => { const b = createBuffer({ size: Math.ceil(h.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST }); dev.queue.writeBuffer(b, 0, h.buffer, h.byteOffset, h.byteLength); return b; };
  const wsrc = (w) => (RAW ? hbuf(rawh(w)) : wbuf(w.data));
  const layouts = {}, pipes = {};
  const pipe = (code, types) => { if (pipes[code]) return pipes[code]; const key = types.join('');
    const bgl = layouts[key] || (layouts[key] = dev.createBindGroupLayout({ entries: types.map((t, i) => ({ binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type: t === 'w' ? 'storage' : 'read-only-storage' } })) }));
    return (pipes[code] = { p: dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } }), bgl }); };
  const steps = [];
  const add = (code, types, bufs, x, y = 1, tag = '') => { const pp = pipe(code, types); steps.push({ p: pp.p, bg: bindGroup(dev, 'Florence-2', { layout: pp.bgl, entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) }), x, y, tag }); };
  const dummy = buf(4);
  const ROW = (K) => `if (m >= ${L}u) { return 0.0; } return A[m * ${K}u + k];`;
  const G = (m) => `if (m < ${L}u) { ${m} }`;
  const EPI_B = G('Out[m * N + n] = v + B[n];'), EPI_R = G('Out[m * N + n] = R[m * N + n] + v + B[n];');
  const EPI_GELU = G('let x = v + B[n]; Out[m * N + n] = 0.5 * x * (1.0 + erf_(x * 0.70710678118654752));');
  const gemm = (A, Wb, Bb, R, Out, N, K, epi, tag) => add(gemm3({ N, K, loadA: ROW(K), epi, mode: 'f32', st }), ['r', 'r', 'r', 'r', 'w'], [A, Wb, Bb, R || dummy, Out], Math.ceil(N / 64), MP / 64, tag);
  const lnStep = (X, g, b, Out) => add(LNK(L), ['r', 'r', 'r', 'w'], [X, buf(D, g.data), buf(D, b.data), Out], L, 1, 'ln');
  const In = buf(MP * D), X = buf(MP * D), T = buf(MP * D), Ab = buf(MP * D), QKV = buf(MP * 3 * D), Hd = buf(MP * FF);
  const posW = find(/embed_positions\.weight$/); const report = { pos_dims: posW.dims, linears: Object.keys(lin).length };
  add(ADDPOS(L), ['r', 'r', 'w'], [In, buf(posW.data.length, posW.data), T], Math.ceil(L * D / 256), 1, 'pos');
  lnStep(T, find(/layernorm_embedding\.weight$/), find(/layernorm_embedding\.bias$/), X);
  const nL = Object.keys(lin).filter((k) => /layers\.\d+\.fc1$/.test(k)).length; report.layers = nL;
  for (let i = 0; i < nL; i++) {
    const p = `layers\\.${i}\\.`;
    const q = findLin(new RegExp(p + 'self_attn\\.q_proj$')), k = findLin(new RegExp(p + 'self_attn\\.k_proj$')), v = findLin(new RegExp(p + 'self_attn\\.v_proj$'));
    const o = findLin(new RegExp(p + 'self_attn\\.out_proj$')), f1 = findLin(new RegExp(p + 'fc1$')), f2 = findLin(new RegExp(p + 'fc2$'));
    if (i === 0) report.q_dims = q.W.dims;
    const Bc = new Float32Array(3 * D);
    const qs = opts.qEpi ? 1 : 0.125; // E1026b: with qEpi the 1/8 is applied in the epilogue (Wq stays f16-exact)
    let WcBuf;
    if (RAW) { const qh = rawh(q.W), kh = rawh(k.W), vh = rawh(v.W), Hc = new Uint16Array(D * 3 * D);
      for (let r = 0; r < D; r++) { const s = r * D, d = r * 3 * D; Hc.set(qh.subarray(s, s + D), d); Hc.set(kh.subarray(s, s + D), d + D); Hc.set(vh.subarray(s, s + D), d + 2 * D); }
      WcBuf = hbuf(Hc); }
    else { const Wc = new Float32Array(D * 3 * D);
      for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) { Wc[r * 3 * D + c] = q.W.data[r * D + c] * qs; Wc[r * 3 * D + D + c] = k.W.data[r * D + c]; Wc[r * 3 * D + 2 * D + c] = v.W.data[r * D + c]; }
      WcBuf = wbuf(Wc); }
    for (let c = 0; c < D; c++) { Bc[c] = q.B.data[c] * 0.125; Bc[D + c] = k.B.data[c]; Bc[2 * D + c] = v.B.data[c]; }
    const EPI_QKV = opts.qEpi ? G(`Out[m * N + n] = select(v, v * 0.125, n < ${D}u) + B[n];`) : EPI_B;
    gemm(X, WcBuf, buf(3 * D, Bc), null, QKV, 3 * D, D, EPI_QKV, 'qkv');
    if (opts.att === 1) add(ATT(L), ['r', 'w'], [QKV, Ab], MP / 64, H, 'att');
    else add((opts.att === 3 ? ATT3 : ATT2)(L), ['r', 'w'], [QKV, Ab], Math.ceil(L / 32), H, 'att');
    gemm(Ab, wsrc(o.W), buf(D, o.B.data), X, T, D, D, EPI_R, 'oproj');
    lnStep(T, find(new RegExp(p + 'self_attn_layer_norm\\.weight$')), find(new RegExp(p + 'self_attn_layer_norm\\.bias$')), X);
    gemm(X, wsrc(f1.W), buf(FF, f1.B.data), null, Hd, FF, D, EPI_GELU, 'fc1');
    gemm(Hd, wsrc(f2.W), buf(D, f2.B.data), X, T, D, FF, EPI_R, 'fc2');
    lnStep(T, find(new RegExp(p + 'final_layer_norm\\.weight$')), find(new RegExp(p + 'final_layer_norm\\.bias$')), X);
  }
  const fin = Object.keys(all).find((n) => /encoder\.layer_norm\.weight$/.test(n)); report.final_ln = !!fin;
  if (fin) { lnStep(X, all[fin], all[fin.replace(/weight$/, 'bias')], T); steps.push({ copy: [T, X, L * D * 4] }); }
  const rb = createBuffer({ size: L * D * 4, usage: U.MAP_READ | U.COPY_DST });
  const encode = (read = true, only = null) => { const e = dev.createCommandEncoder(); let p = e.beginComputePass();
    for (const s of steps) { if (only && !only.includes(s.tag)) continue; if (s.copy) { p.end(); e.copyBufferToBuffer(s.copy[0], 0, s.copy[1], 0, s.copy[2]); p = e.beginComputePass(); continue; }
      p.setPipeline(s.p); p.setBindGroup(0, s.bg); p.dispatchWorkgroups(s.x, s.y); }
    p.end(); if (read) e.copyBufferToBuffer(X, 0, rb, 0, L * D * 4); return e.finish(); };
  return {
    report, dispatches: steps.length, out: X,
    async run(embeds) { const work = gpuWork(dev); dev.queue.writeBuffer(In, 0, embeds); work.submit(() => [encode()]); await work.read(rb); const d = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return d; },
    async gpuOnly(embeds, n = 5) { const work = gpuWork(dev); dev.queue.writeBuffer(In, 0, embeds); const t = []; for (let i = 0; i < n; i++) { await dev.queue.onSubmittedWorkDone(); const t0 = performance.now(); work.submit(() => [encode(false)]); await dev.queue.onSubmittedWorkDone(); t.push(performance.now() - t0); } return t; },
    async profile(embeds) { const work = gpuWork(dev); dev.queue.writeBuffer(In, 0, embeds); const out = {};
      for (const tag of ['qkv', 'att', 'oproj', 'fc1', 'fc2', 'ln']) { const t = []; for (let i = 0; i < 3; i++) { await dev.queue.onSubmittedWorkDone(); const t0 = performance.now(); work.submit(() => [encode(false, [tag])]); await dev.queue.onSubmittedWorkDone(); t.push(performance.now() - t0); } t.sort((a, b) => a - b); out[tag] = +t[1].toFixed(1); }
      return out; },
  };
}
