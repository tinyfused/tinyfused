// Florence-2-base BART text decoder step in WGSL (MIT, tinyfused lab, run 277, E1015 = build M3a).
// SPDX-License-Identifier: MIT
// d 768, 12 heads × 64, 6 post-LN layers, FFN 3072 GELU(erf), LN eps 1e-5, learned positions offset 2,
// layernorm_embedding, no embed scale. Batch 1, one token per step, self K / V cache, cross K / V precomputed.
// Weights from decoder_model.onnx (MatMul W [K][N] + Add bias), transposed here to [N][K] for the GEMV.
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { graphNodes } from './fl_onnx_edit.js';
import { isRaw } from './fl_prep.js';
const D = 768, H = 12, FF = 3072;

const ERF = `fn erf_(x: f32) -> f32 {
  let ax = abs(x); let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return select(-y, y, x >= 0.0); }`;
// y[n] = act(W[n] · x + B[n]); W [N][K] as vec4f; 4 rows per workgroup, 16 threads per row
const GEMV = `${ERF}
struct P { N: u32, K4: u32, act: u32, _a: u32 }
@group(0) @binding(0) var<storage, read> W: array<vec4f>;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let row = wg.x * 4u + li / 16u; let s = li % 16u; var acc = 0.0;
  if (row < p.N) { for (var k = s; k < p.K4; k += 16u) { acc = fma(1.0, dot(W[row * p.K4 + k], x[k]), acc); } }
  red[li] = acc; workgroupBarrier();
  for (var st = 8u; st > 0u; st = st / 2u) { if (s < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  if (s == 0u && row < p.N) { var v = red[li] + B[row]; if (p.act == 1u) { v = 0.5 * v * (1.0 + erf_(v * 0.70710678118654752)); } y[row] = v; }
}`;
// E1016: the same GEMV with W stored as f16 (f32 math)
const GEMV_H = 'enable f16;\n' + GEMV.replace('var<storage, read> W: array<vec4f>;', 'var<storage, read> W: array<vec4<f16>>;')
  .replace('dot(W[row * p.K4 + k], x[k])', 'dot(vec4f(W[row * p.K4 + k]), x[k])');
// x = LN(x + o) * g + b, in place, one workgroup of 256 (768 = 3 × 256)
const LNR = `
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> O: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
var<workgroup> red: array<f32, 256>;
fn rsum(v: f32, li: u32) -> f32 { red[li] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r; }
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let a = X[li] + O[li]; let b = X[li + 256u] + O[li + 256u]; let c = X[li + 512u] + O[li + 512u];
  let mean = rsum(a + b + c, li) / ${D}.0;
  let da = a - mean; let db = b - mean; let dc = c - mean;
  let rs = inverseSqrt(rsum(da * da + db * db + dc * dc, li) / ${D}.0 + 1e-5);
  X[li] = da * rs * G[li] + Bt[li]; X[li + 256u] = db * rs * G[li + 256u] + Bt[li + 256u]; X[li + 512u] = dc * rs * G[li + 512u] + Bt[li + 512u];
}`;
// one query (q pre-scaled) over L keys / values [L][768]; one workgroup per head, thread li owns output dim li
const ATT = `
struct P { L: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Vv: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> sc: array<f32, 1024>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; var mx = -3.0e38;
  for (var j = li; j < p.L; j += 64u) { var s = 0.0; for (var d = 0u; d < 64u; d++) { s = fma(q[h * 64u + d], K[j * ${D}u + h * 64u + d], s); } sc[j] = s; mx = max(mx, s); }
  red[li] = mx; workgroupBarrier(); for (var st = 32u; st > 0u; st = st / 2u) { if (li < st) { red[li] = max(red[li], red[li + st]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier(); var sum = 0.0;
  for (var j = li; j < p.L; j += 64u) { let e = exp(sc[j] - m); sc[j] = e; sum += e; }
  red[li] = sum; workgroupBarrier(); for (var st = 32u; st > 0u; st = st / 2u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  var acc = 0.0; for (var j = 0u; j < p.L; j++) { acc = fma(sc[j], Vv[j * ${D}u + h * 64u + li], acc); }
  o[h * 64u + li] = acc * inv;
}`;

// E1018: split-L attention for one query. ATTS: workgroup (chunk s, head h) over keys [s·ch, min(L, (s+1)·ch)):
// part[(h·S + s)·68 + {0: max, 1: sum, 2..65: unnormalised P·V}]. ATTC: per head, rescale by exp(m_s − M) and divide.
const XS = 8;
const ATTS = `
struct P { L: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Vv: array<f32>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let s = wg.x; let h = wg.y; let ch = (p.L + ${XS - 1}u) / ${XS}u; let j0 = s * ch; let j1 = min(p.L, j0 + ch);
  var mx = -3.0e38;
  for (var j = j0 + li; j < j1; j += 64u) { var a = 0.0; for (var d = 0u; d < 64u; d++) { a = fma(q[h * 64u + d], K[j * ${D}u + h * 64u + d], a); } sc[j - j0] = a; mx = max(mx, a); }
  red[li] = mx; workgroupBarrier(); for (var st = 32u; st > 0u; st = st / 2u) { if (li < st) { red[li] = max(red[li], red[li + st]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier(); var sum = 0.0;
  for (var j = j0 + li; j < j1; j += 64u) { let e = exp(sc[j - j0] - m); sc[j - j0] = e; sum += e; }
  red[li] = sum; workgroupBarrier(); for (var st = 32u; st > 0u; st = st / 2u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  let l = red[0];
  var acc = 0.0; for (var j = j0; j < j1; j++) { acc = fma(sc[j - j0], Vv[j * ${D}u + h * 64u + li], acc); }
  let b = (h * ${XS}u + s) * 68u; part[b + 2u + li] = acc; if (li == 0u) { part[b] = m; part[b + 1u] = l; }
}`;
const ATTC = `
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; var M = -3.0e38;
  for (var s = 0u; s < ${XS}u; s++) { M = max(M, part[(h * ${XS}u + s) * 68u]); }
  var l = 0.0; var acc = 0.0;
  for (var s = 0u; s < ${XS}u; s++) { let b = (h * ${XS}u + s) * 68u; let w = exp(part[b] - M); l = fma(part[b + 1u], w, l); acc = fma(part[b + 2u + li], w, acc); }
  o[h * 64u + li] = acc / l;
}`;

// E1019: GPU-resident greedy loop. State st (u32): [0] t = position of the current input token, [1] tok, [2] done,
// [3] n = history length, [16 ..] history (decoder ids incl. the start token 2).
const SH = 16;
const EMB = `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read> E: array<f32>;
@group(0) @binding(2) var<storage, read> Pp: array<f32>;
@group(0) @binding(3) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let t = st[0]; let tok = st[1];
  for (var d = li; d < ${D}u; d += 256u) { x[d] = E[tok * ${D}u + d] + Pp[(t + 2u) * ${D}u + d]; }
}`;
const KVPUT = `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> Vv: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let d = g.x; if (d >= ${D}u) { return; } let b = st[0] * ${D}u;
  K[b + d] = qkv[${D}u + d]; Vv[b + d] = qkv[${2 * D}u + d];
}`;
const ATT_ST = ATT.replace('@group(0) @binding(4) var<uniform> p: P;', '@group(0) @binding(4) var<storage, read> st: array<u32>;').replaceAll('p.L', '(st[0] + 1u)');
const NGRAM = `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read_write> lg: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
  let n = st[3]; if (st[2] != 0u || n < 3u) { return; }
  let a = st[${SH}u + n - 2u]; let b = st[${SH}u + n - 1u];
  for (var i = li; i + 2u < n; i += 64u) { if (st[${SH}u + i] == a && st[${SH}u + i + 1u] == b) { lg[st[${SH}u + i + 2u]] = -3.0e38; } }
}`;
const AM1 = (V) => `
@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read_write> part: array<vec2f>;
var<workgroup> rv: array<f32, 256>; var<workgroup> ri: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wg.x * 256u + li; rv[li] = select(-3.4e38, lg[min(i, ${V - 1}u)], i < ${V}u); ri[li] = i; workgroupBarrier();
  for (var s = 128u; s > 0u; s = s / 2u) { if (li < s && rv[li + s] > rv[li]) { rv[li] = rv[li + s]; ri[li] = ri[li + s]; } workgroupBarrier(); }
  if (li == 0u) { part[wg.x] = vec2f(rv[0], bitcast<f32>(ri[0])); }
}`;
const AM2 = (NCH, TMAX) => `
@group(0) @binding(0) var<storage, read> part: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> st: array<u32>;
var<workgroup> rv: array<f32, 256>; var<workgroup> ri: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var bv = -3.4e38; var bi = 0xffffffffu;
  for (var c = li; c < ${NCH}u; c += 256u) { let v = part[c]; let ix = bitcast<u32>(v.y); if (v.x > bv || (v.x == bv && ix < bi)) { bv = v.x; bi = ix; } }
  rv[li] = bv; ri[li] = bi; workgroupBarrier();
  for (var s = 128u; s > 0u; s = s / 2u) { if (li < s && (rv[li + s] > rv[li] || (rv[li + s] == rv[li] && ri[li + s] < ri[li]))) { rv[li] = rv[li + s]; ri[li] = ri[li + s]; } workgroupBarrier(); }
  if (li == 0u && st[2] == 0u) {
    let n = st[3]; var t = ri[0]; if (n == 1u) { t = 0u; }
    // E1035a: tjs ForcedEOS — at max_length − 1 (st[4] = max_length = 1 + max_new_tokens) the token is EOS (2)
    if (st[4] != 0u && n + 1u >= st[4]) { t = 2u; }
    st[${SH}u + n] = t; st[3] = n + 1u; st[0] = st[0] + 1u; st[1] = t;
    if (t == 2u || n + 2u >= ${TMAX}u) { st[2] = 1u; }
  }
}`;

// Map Add(MatMul(x, W), bias) linears plus the LM head (the producer chain of graph output 'logits').
export function mapDecoder(bytes, Wp) {
  const all = { ...Wp.named }; for (const r of Wp.anon) all[r.name] = r;
  const nodes = graphNodes(bytes); const prod = {}; for (const n of nodes) for (const o of n.out) prod[o] = n;
  const lin = {};
  for (const n of nodes) {
    if (n.op !== 'Add') continue;
    const bi = n.in.find((i) => /\.bias$/.test(i) && all[i]); if (!bi) continue;
    const mm = prod[n.in.find((i) => i !== bi)];
    if (!mm || mm.op !== 'MatMul' || !all[mm.in[1]]) continue;
    lin[bi.replace(/\.bias$/, '')] = { W: all[mm.in[1]], B: all[bi] };
  }
  // LM head: walk back from 'logits'
  const head = { trace: [] }; let cur = prod.logits;
  for (let i = 0; i < 6 && cur; i++) {
    head.trace.push(cur.op + '(' + cur.in.join(',') + ')');
    if (cur.op === 'Add') { const ini = cur.in.find((x) => all[x]); if (ini) head.bias = all[ini]; cur = prod[cur.in.find((x) => !all[x])]; continue; }
    if (cur.op === 'MatMul') {
      const w = cur.in[1];
      if (all[w]) { head.W = all[w]; head.layout = 'KN'; }
      else if (prod[w] && prod[w].op === 'Transpose' && all[prod[w].in[0]]) { head.W = all[prod[w].in[0]]; head.layout = 'NK'; }
      break;
    }
    if (cur.op === 'Gemm') { head.W = all[cur.in[1]]; head.layout = 'gemm'; if (cur.in[2]) head.bias = all[cur.in[2]]; break; }
    cur = prod[cur.in[0]];
  }
  return { lin, all, head };
}

const transpose = (src, K, N) => { const out = new Float32Array(N * K); for (let k = 0; k < K; k++) { const r = k * N; for (let n = 0; n < N; n++) out[n * K + k] = src[r + n]; } return out; };

export function buildDecoder(dev, M, opts) {
  const { gemm3, Lenc, Tmax = 64, V, st = 'f32', xsplit = false } = opts; const { lin, all, head } = M;
  if (Lenc > 1024) throw new Error('Lenc > 1024');
  if (xsplit && Math.ceil(Lenc / XS) > 256) throw new Error('chunk > 256');
  const find = (re) => { const k = Object.keys(all).find((n) => re.test(n)); if (!k) throw new Error('missing ' + re); return all[k]; };
  const findOpt = (re) => { const k = Object.keys(all).find((n) => re.test(n)); return k ? all[k] : null; };
  const findLin = (re) => { const k = Object.keys(lin).find((n) => re.test(n)); if (!k) throw new Error('missing linear ' + re); return lin[k]; };
  const U = GPUBufferUsage, MP = Math.ceil(Lenc / 64) * 64;
  const buf = (n, data) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(n * 4 / 16) * 16), usage: U.STORAGE | U.COPY_DST | U.COPY_SRC }); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
  const ubuf = (a) => { const d = new Uint32Array(4); d.set(a); const b = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }); dev.queue.writeBuffer(b, 0, d); return b; };
  const mk = (code) => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
  const P = { gemv: mk(st === 'f16' ? GEMV_H : GEMV), ln: mk(LNR), att: mk(ATT) };
  if (xsplit) { P.atts = mk(ATTS); P.attc = mk(ATTC); }
  const gpuLoop = !!(opts.embTable || opts.embGpu), NCH = Math.ceil(V / 256);   // E1119: embGpu = a ready f32 [V][D] GPU table
  if (gpuLoop) { P.emb = mk(EMB); P.kvput = mk(KVPUT); P.attst = mk(ATT_ST); P.ngram = mk(NGRAM); P.am1 = mk(AM1(V)); P.am2 = mk(AM2(NCH, Tmax)); }
  const stBuf = gpuLoop ? buf(SH + Tmax) : null;
  const wbuf = (f32) => { if (st !== 'f16') return buf(f32.length, f32); const h = new Float16Array(f32.length); h.set(f32);
    const b = dev.createBuffer({ size: Math.ceil(h.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST | (opts.debugW ? U.COPY_SRC : 0) }); dev.queue.writeBuffer(b, 0, h); return b; };
  // E1116: with opts.prep (fl_prep.js makePrep) and f16 storage, weights whose records carry raw16 (parseOnnxRaw of the
  // fp16 files) are built on the GPU from their file f16 bits — byte-identical to the JS loops below; the caller submits
  // the prep before the first use. Any record without raw16 → the JS path for that weight.
  const GP = opts.prep && st === 'f16' ? opts.prep : null;
  const raw = (...r) => !!GP && isRaw(...r);
  const Wd = opts.debugW ? {} : null;   // gate only: the weight buffers by name
  const keep = (k, b) => { if (Wd) Wd[k] = b; return b; };
  const bg = (pp, bufs) => bindGroup(dev, 'Florence-2', { layout: pp.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
  // gemm3 for cross K / V over the encoder states (explicit layout as in bart.js)
  const bglG = dev.createBindGroupLayout({ entries: ['r', 'r', 'r', 'r', 'w'].map((t, i) => ({ binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type: t === 'w' ? 'storage' : 'read-only-storage' } })) });
  const ROW = `if (m >= ${Lenc}u) { return 0.0; } return A[m * ${D}u + k];`, EPI_B = `if (m < ${Lenc}u) { Out[m * N + n] = v + B[n]; }`;
  const pG = dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [bglG] }), compute: { module: dev.createShaderModule({ code: gemm3({ N: D, K: D, loadA: ROW, epi: EPI_B, mode: 'f32', st: 'f32' }) }), entryPoint: 'main' } });
  const dummy = buf(4), Enc = buf(MP * D), zero = buf(D);
  const x = buf(D), o = buf(D), qkv = buf(3 * D), q2 = buf(D), att = buf(D), ff = buf(FF), logits = buf(V);
  const uL = ubuf([1, 0, 0, 0]), uC = ubuf([Lenc, 0, 0, 0]);
  const part = xsplit ? buf(H * XS * 68) : null;
  const gemvU = {}; const gu = (N, K, act) => gemvU[N + ',' + K + ',' + act] || (gemvU[N + ',' + K + ',' + act] = ubuf([N, K / 4, act, 0]));
  const wNK = (lw) => { if (raw(lw.W)) { const b = GP.out(lw.W.dims[0] * lw.W.dims[1] * 2); GP.tr(lw.W, b, 0, false); return b; }
    return wbuf(transpose(lw.W.data, lw.W.dims[0], lw.W.dims[1])); };
  const report = { linears: Object.keys(lin).length, head_layout: head.layout, head_dims: head.W && head.W.dims, head_bias: !!head.bias, head_trace: head.trace };
  const posW = find(/embed_positions\.weight$/); report.pos_dims = posW.dims;
  const lnE = [find(/layernorm_embedding\.weight$/), find(/layernorm_embedding\.bias$/)];
  const finW = findOpt(/(^|\.)decoder\.layer_norm\.weight$/) || findOpt(/^layer_norm\.weight$/); report.final_ln = !!finW;
  const nL = Object.keys(lin).filter((k) => /layers\.\d+\.fc1$/.test(k)).length; report.layers = nL;
  const bgLnE = bg(P.ln, [x, zero, buf(D, lnE[0].data), buf(D, lnE[1].data)]);
  const bgLnF = finW ? bg(P.ln, [x, zero, buf(D, finW.data), buf(D, all[Object.keys(all).find((n) => all[n] === finW).replace(/weight$/, 'bias')].data)]) : null;
  const layers = []; const crossSteps = [];
  for (let i = 0; i < nL; i++) {
    const p = `layers\\.${i}\\.`; const L = (s) => findLin(new RegExp(p + s + '$'));
    const q = L('self_attn\\.q_proj'), k = L('self_attn\\.k_proj'), v = L('self_attn\\.v_proj'), so = L('self_attn\\.out_proj');
    const cq = L('encoder_attn\\.q_proj'), ck = L('encoder_attn\\.k_proj'), cv = L('encoder_attn\\.v_proj'), co = L('encoder_attn\\.out_proj');
    const f1 = L('fc1'), f2 = L('fc2');
    if (i === 0) report.q_dims = q.W.dims;
    // fused self QKV [2304][768], q rows × 1/8 (exact)
    const Bc = new Float32Array(3 * D);
    let WcB;
    if (raw(q.W, k.W, v.W)) { WcB = GP.out(3 * D * D * 2); GP.tr(q.W, WcB, 0, true); GP.tr(k.W, WcB, D, false); GP.tr(v.W, WcB, 2 * D, false); }
    else { const Wc = new Float32Array(3 * D * D);
      for (let kk = 0; kk < D; kk++) for (let n = 0; n < D; n++) { const s = kk * D + n; Wc[n * D + kk] = q.W.data[s] * 0.125; Wc[(D + n) * D + kk] = k.W.data[s]; Wc[(2 * D + n) * D + kk] = v.W.data[s]; }
      WcB = wbuf(Wc); }
    for (let n = 0; n < D; n++) { Bc[n] = q.B.data[n] * 0.125; Bc[D + n] = k.B.data[n]; Bc[2 * D + n] = v.B.data[n]; }
    let WcqB;
    if (raw(cq.W)) { WcqB = GP.out(D * D * 2); GP.tr(cq.W, WcqB, 0, true); } else WcqB = wbuf(transpose(cq.W.data, D, D).map((a) => a * 0.125));
    const Bcq = cq.B.data.map((a) => a * 0.125);
    const f32w = (rec) => { if (raw(rec)) { const b = GP.out(D * D * 4); GP.wi(rec, b); return b; } return buf(D * D, rec.data); };
    const ckB = keep(`L${i}.ck`, f32w(ck.W)), cvB = keep(`L${i}.cv`, f32w(cv.W));
    keep(`L${i}.qkv`, WcB); keep(`L${i}.cq`, WcqB);
    const Ks = buf(Tmax * D), Vs = buf(Tmax * D), Kc = buf(MP * D), Vc = buf(MP * D);
    const lnw = (nm) => [buf(D, find(new RegExp(p + nm + '\\.weight$')).data), buf(D, find(new RegExp(p + nm + '\\.bias$')).data)];
    const [g1, b1] = lnw('self_attn_layer_norm'), [g2, b2] = lnw('encoder_attn_layer_norm'), [g3, b3] = lnw('final_layer_norm');
    crossSteps.push(bindGroup(dev, 'Florence-2', { layout: bglG, entries: [Enc, ckB, buf(D, ck.B.data), dummy, Kc].map((b, j) => ({ binding: j, resource: { buffer: b } })) }));
    crossSteps.push(bindGroup(dev, 'Florence-2', { layout: bglG, entries: [Enc, cvB, buf(D, cv.B.data), dummy, Vc].map((b, j) => ({ binding: j, resource: { buffer: b } })) }));
    layers.push({ Ks, Vs,
      qkv: bg(P.gemv, [WcB, x, buf(3 * D, Bc), qkv, gu(3 * D, D, 0)]),
      attS: bg(P.att, [qkv, Ks, Vs, att, uL]),
      so: bg(P.gemv, [keep(`L${i}.so`, wNK(so)), att, buf(D, so.B.data), o, gu(D, D, 0)]),
      ln1: bg(P.ln, [x, o, g1, b1]),
      cq: bg(P.gemv, [WcqB, x, buf(D, Bcq), q2, gu(D, D, 0)]),
      attC: bg(P.att, [q2, Kc, Vc, att, uC]),
      kvput: gpuLoop ? bg(P.kvput, [stBuf, qkv, Ks, Vs]) : null, attSst: gpuLoop ? bg(P.attst, [qkv, Ks, Vs, att, stBuf]) : null,
      attCS: xsplit ? bg(P.atts, [q2, Kc, Vc, part, uC]) : null, attCC: xsplit ? bg(P.attc, [part, att]) : null,
      co: bg(P.gemv, [keep(`L${i}.co`, wNK(co)), att, buf(D, co.B.data), o, gu(D, D, 0)]),
      ln2: bg(P.ln, [x, o, g2, b2]),
      f1: bg(P.gemv, [keep(`L${i}.f1`, wNK(f1)), x, buf(FF, f1.B.data), ff, gu(FF, D, 1)]),
      f2: bg(P.gemv, [keep(`L${i}.f2`, wNK(f2)), ff, buf(D, f2.B.data), o, gu(D, FF, 0)]),
      ln3: bg(P.ln, [x, o, g3, b3]) });
  }
  // LM head [V][768]
  let HWB;
  if (head.layout !== 'KN' && head.layout !== 'NK') throw new Error('LM head not found: ' + JSON.stringify(head.trace));
  const HB = head.bias ? head.bias.data : new Float32Array(V);
  if (head.W.dims[0] * head.W.dims[1] !== V * D || HB.length !== V) throw new Error('head size ' + head.W.dims.join('x') + ' / ' + HB.length);
  if (head.layout === 'KN' && raw(head.W)) { HWB = GP.out(V * D * 2); GP.tr(head.W, HWB, 0, false); }
  else HWB = wbuf(head.layout === 'KN' ? transpose(head.W.data, head.W.dims[0], head.W.dims[1]) : head.W.data);
  keep('lm', HWB);
  const bgLM = bg(P.gemv, [HWB, x, buf(V, HB), logits, gu(V, D, 0)]);
  const rb = dev.createBuffer({ size: V * 4, usage: U.MAP_READ | U.COPY_DST });
  const pos = posW.data;
  report.dispatches_per_token = 1 + nL * 11 + (finW ? 1 : 0) + 1;
  // only: null = full step; else a Set of tags to encode (E1017 profile): ln, selfw (qkv + out GEMV), selfatt, kv (cache
  // copies), crossw (q + out GEMV), crossatt, ffn, lm. reps > 1 = that many tokens chained in one command buffer.
  const encTok = (t, read, only = null, reps = 1) => {
    const e = dev.createCommandEncoder(); let p = e.beginComputePass();
    const on = (tag) => !only || only.has(tag);
    const run = (tag, pp, g, n, y = 1) => { if (!on(tag)) return; p.setPipeline(pp); p.setBindGroup(0, g); p.dispatchWorkgroups(n, y); };
    for (let r = 0; r < reps; r++) {
      run('ln', P.ln, bgLnE, 1);
      for (const Lr of layers) {
        run('selfw', P.gemv, Lr.qkv, 3 * D / 4);
        if (on('kv')) { p.end(); e.copyBufferToBuffer(qkv, D * 4, Lr.Ks, t * D * 4, D * 4); e.copyBufferToBuffer(qkv, 2 * D * 4, Lr.Vs, t * D * 4, D * 4); p = e.beginComputePass(); }
        run('selfatt', P.att, Lr.attS, H); run('selfw', P.gemv, Lr.so, D / 4); run('ln', P.ln, Lr.ln1, 1);
        run('crossw', P.gemv, Lr.cq, D / 4); if (xsplit) { run('crossatt', P.atts, Lr.attCS, XS, H); run('crossatt', P.attc, Lr.attCC, H); } else run('crossatt', P.att, Lr.attC, H); run('crossw', P.gemv, Lr.co, D / 4); run('ln', P.ln, Lr.ln2, 1);
        run('ffn', P.gemv, Lr.f1, FF / 4); run('ffn', P.gemv, Lr.f2, D / 4); run('ln', P.ln, Lr.ln3, 1);
      }
      if (bgLnF) run('ln', P.ln, bgLnF, 1);
      run('lm', P.gemv, bgLM, Math.ceil(V / 4));
    }
    p.end(); if (read) e.copyBufferToBuffer(logits, 0, rb, 0, V * 4);
    return e.finish();
  };
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  // E1019 GPU loop: K tokens per command buffer, the state read back after each chunk
  let encLoop = null, stRb = null;
  if (gpuLoop) {
    const partB = buf(2 * NCH);
    const bgEmb = bg(P.emb, [stBuf, keep('emb', opts.embGpu || buf(opts.embTable.length, opts.embTable)), buf(posW.data.length, posW.data), x]);
    const bgNg = bg(P.ngram, [stBuf, logits]), bgA1 = bg(P.am1, [logits, partB]), bgA2 = bg(P.am2, [partB, stBuf]);
    stRb = dev.createBuffer({ size: (SH + Tmax) * 4, usage: U.MAP_READ | U.COPY_DST });
    encLoop = (K) => {
      const e = dev.createCommandEncoder(); const p = e.beginComputePass();
      const run = (pp, g, n, y = 1) => { p.setPipeline(pp); p.setBindGroup(0, g); p.dispatchWorkgroups(n, y); };
      for (let r = 0; r < K; r++) {
        run(P.emb, bgEmb, 1); run(P.ln, bgLnE, 1);
        for (const Lr of layers) {
          run(P.gemv, Lr.qkv, 3 * D / 4); run(P.kvput, Lr.kvput, 3); run(P.attst, Lr.attSst, H);
          run(P.gemv, Lr.so, D / 4); run(P.ln, Lr.ln1, 1);
          run(P.gemv, Lr.cq, D / 4);
          if (xsplit) { run(P.atts, Lr.attCS, XS, H); run(P.attc, Lr.attCC, H); } else run(P.att, Lr.attC, H);
          run(P.gemv, Lr.co, D / 4); run(P.ln, Lr.ln2, 1);
          run(P.gemv, Lr.f1, FF / 4); run(P.gemv, Lr.f2, D / 4); run(P.ln, Lr.ln3, 1);
        }
        if (bgLnF) run(P.ln, bgLnF, 1);
        run(P.gemv, bgLM, Math.ceil(V / 4)); run(P.ngram, bgNg, 1); run(P.am1, bgA1, NCH); run(P.am2, bgA2, 1);
      }
      p.end(); e.copyBufferToBuffer(stBuf, 0, stRb, 0, (SH + Tmax) * 4); return e.finish();
    };
  }
  return {
    report, weights: Wd,   // weights: only with opts.debugW (the gate)
    // E1019: greedy decode on the GPU from [2]; returns the history (decoder ids incl. the start token) and chunk count
    // E1035a: maxLen (optional) = tjs max_length = 1 + max_new_tokens; EOS is forced at maxLen − 1 like ForcedEOS
    async generate(maxTok = 200, K = 8, maxLen = 0) {
      if (maxLen && maxLen + 1 > Tmax) throw new Error('max_length ' + maxLen + ' > ' + (Tmax - 1));
      const s0 = new Uint32Array(SH + Tmax); s0[0] = 0; s0[1] = 2; s0[2] = 0; s0[3] = 1; s0[4] = maxLen; s0[SH] = 2; dev.queue.writeBuffer(stBuf, 0, s0);
      const work = gpuWork(dev);
      let chunks = 0, st;
      for (;;) {
        work.submit(() => [encLoop(K)]); chunks++;
        await work.read(stRb); st = new Uint32Array(stRb.getMappedRange().slice(0)); stRb.unmap();
        if (st[2] || st[3] >= maxTok) break;
      }
      return { ids: Array.from(st.subarray(SH, SH + st[3])), chunks };
    },
    // E1017: wall time per submit (submit → onSubmittedWorkDone), median of n; t fixed at 15 (self L = 16)
    async profile(n = 15) {
      const work = gpuWork(dev);
      dev.queue.writeBuffer(uL, 0, new Uint32Array([16, 0, 0, 0])); const out = {};
      const time = async (only, reps = 1) => { const a = []; for (let i = 0; i < n; i++) { await dev.queue.onSubmittedWorkDone(); const t0 = performance.now(); work.submit(() => [encTok(15, false, only, reps)]); await dev.queue.onSubmittedWorkDone(); a.push((performance.now() - t0) / reps); } return +med(a).toFixed(3); };
      out.empty = await time(new Set());
      for (const tag of ['ln', 'selfw', 'selfatt', 'kv', 'crossw', 'crossatt', 'ffn', 'lm']) out[tag] = await time(new Set([tag]));
      out.full = await time(null); out.no_lm = await time(new Set(['ln', 'selfw', 'selfatt', 'kv', 'crossw', 'crossatt', 'ffn']));
      out.full_chained16_per_token = await time(null, 16);
      return out;
    },
    async prefill(encStates, n = Lenc) {  // cross K / V for every layer; n = actual encoder length (≤ the built Lenc)
      if (n > Lenc || (xsplit && Math.ceil(n / XS) > 256)) throw new Error('encoder length ' + n);
      dev.queue.writeBuffer(Enc, 0, encStates); dev.queue.writeBuffer(uC, 0, new Uint32Array([n, 0, 0, 0]));
      const e = dev.createCommandEncoder(); const p = e.beginComputePass(); p.setPipeline(pG);
      for (const g of crossSteps) { p.setBindGroup(0, g); p.dispatchWorkgroups(D / 64, MP / 64); }
      p.end(); const work = gpuWork(dev); work.submit(() => [e.finish()]); await dev.queue.onSubmittedWorkDone(); await work.valid();
    },
    // one step: token embedding row (f32 [768], no scale) + position t; returns logits (copy) when read
    async step(embRow, t, read = true) {
      if (t >= Tmax) throw new Error('t >= Tmax');
      const xin = new Float32Array(D); for (let d = 0; d < D; d++) xin[d] = embRow[d] + pos[(t + 2) * D + d];
      dev.queue.writeBuffer(x, 0, xin); dev.queue.writeBuffer(uL, 0, new Uint32Array([t + 1, 0, 0, 0]));
      const work = gpuWork(dev); work.submit(() => [encTok(t, read)]);
      if (!read) { await dev.queue.onSubmittedWorkDone(); await work.valid(); return null; }
      await work.read(rb); const r = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return r;
    },
  };
}
