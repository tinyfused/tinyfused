// tinyfused Whisper tiny.en decoder-step kernels (M = 1 per stream).
// SPDX-License-Identifier: MIT
// The greedy loop stays on the GPU: a storage buffer `st` = [t (current position), done (EOS seen), n_out, pad] is read
// by every kernel; the argmax kernel writes ids[t + 1], bumps t and sets done on EOS; once done, every kernel returns
// early, so K steps can be recorded per submit with one readback per K steps.
// Layouts: activations f32 vectors [384] / [1536]; weights f16 [K][N] (ONNX MatMul layout); self K / V cache f32
// [448][384]; cross K / V f16 [1500][384] (computed once per window by a GEMM on the encoder states).
const D = 384, H = 6, DH = 64;
const gelu = `fn erf_(x: f32) -> f32 {
  let s = sign(x); let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(a * a, 80.0));
  return s * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }`;
// State gate: t and done are read once into workgroup memory and loaded with workgroupUniformLoad so that the early
// return and the loops over t count as uniform control flow (a plain storage read is non-uniform → barrier errors).
const ST = `@group(0) @binding(7) var<storage, read_write> st: array<u32>;
var<workgroup> w_t: u32;
var<workgroup> w_d: u32;`;
const GATE = `if (li == 0u) { w_t = st[0]; w_d = st[1]; }
  let t_ = workgroupUniformLoad(&w_t);
  if (workgroupUniformLoad(&w_d) != 0u) { return; }`;

// GEMV y = epi(x · W): x f32 [K], W f16 [K][N]. WG 256 = 16 column-vec4 groups × 16 k-slices → 64 columns per WG.
// epi: bias (B f32 [N]), act 'gelu', resid (y += v), kvT (also write v into cache row t: Kc[t][n], for the self K / V).
// Dispatch (N / 64).
// ln (E128): eps → the input is the residual stream (binding 0, [384]) and each WG first computes its LayerNorm
// (G binding 4, B binding 5) into workgroup memory with ln1's exact reduction tree and expressions (K must be 384).
export function gemv({ K, N, bias = false, act = 'none', resid = false, w32 = false, legacy = false, ln = null }) {
  if (ln !== null && K !== 384) throw new Error('gemv ln needs K 384');
  const lnPre = ln === null ? '' : `
  var v = vec4f(0.0); if (li < 96u) { v = xv[li]; lnr[li] = v.x + v.y + v.z + v.w; } workgroupBarrier();
  if (li < 32u) { lnr[li] += lnr[li + 32u] + lnr[li + 64u]; } workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { lnr[li] += lnr[li + s]; } workgroupBarrier(); }
  let mean = lnr[0] / 384.0; workgroupBarrier();
  let d = v - vec4f(mean); if (li < 96u) { lnr[li] = dot(d, d); } workgroupBarrier();
  if (li < 32u) { lnr[li] += lnr[li + 32u] + lnr[li + 64u]; } workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { lnr[li] += lnr[li + s]; } workgroupBarrier(); }
  if (li < 96u) { let yn = d * inverseSqrt(lnr[0] / 384.0 + ${ln === null ? 0 : ln.toExponential(8)}) * LG[li] + LB[li]; xs[li * 4u] = yn.x; xs[li * 4u + 1u] = yn.y; xs[li * 4u + 2u] = yn.z; xs[li * 4u + 3u] = yn.w; }
  workgroupBarrier();`;
  return /* wgsl */ `
enable f16;
${ln === null ? '@group(0) @binding(0) var<storage, read> x: array<f32>;' : `@group(0) @binding(0) var<storage, read> xv: array<vec4f>;
@group(0) @binding(4) var<storage, read> LG: array<vec4f>;
@group(0) @binding(5) var<storage, read> LB: array<vec4f>;
var<workgroup> lnr: array<f32, 96>;
var<workgroup> xs: array<f32, 384>;`}
@group(0) @binding(1) var<storage, read> W: array<${w32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4f>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<vec4f>;' : ''}
${ST}
${gelu}
var<workgroup> red: array<vec4f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}${lnPre}
  let c = li % 16u; let kg = li / 16u; let col4 = wg.x * 16u + c;
  var acc = vec4f(0.0);
  ${legacy ? `for (var k = kg; k < ${K}u; k += 16u) { acc += ${ln === null ? 'x' : 'xs'}[k] * vec4f(W[k * ${N / 4}u + col4]); }`
    : `for (var i = 0u; i < ${K / 16}u; i++) { let k = kg + 16u * i; acc += ${ln === null ? 'x' : 'xs'}[k] * vec4f(W[k * ${N / 4}u + col4]); }`}   // E125: constant trip (E124 lesson), same order
  red[li] = acc;
  workgroupBarrier();
  for (var s = 128u; s >= 16u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li < 16u) {
    var v = red[li]${bias ? ' + B[col4]' : ''};
    ${act === 'gelu' ? 'v = vec4f(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w));' : ''}
    ${resid ? 'y[col4] = y[col4] + v;' : 'y[col4] = v;'}
  }
}`;
}

// LayerNorm of one row (eps from the graph) into a separate vector. Dispatch (1), 96 threads.
export const ln1 = (eps) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> G: array<vec4f>;
@group(0) @binding(2) var<storage, read> Bt: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4f>;
${ST}
var<workgroup> red: array<f32, 96>;
@compute @workgroup_size(96)
fn main(@builtin(local_invocation_index) li: u32) {
  ${GATE}
  let v = x[li];
  red[li] = v.x + v.y + v.z + v.w; workgroupBarrier();
  if (li < 32u) { red[li] += red[li + 32u] + red[li + 64u]; } workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / 384.0; workgroupBarrier();
  let d = v - vec4f(mean); red[li] = dot(d, d); workgroupBarrier();
  if (li < 32u) { red[li] += red[li + 32u] + red[li + 64u]; } workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  y[li] = d * inverseSqrt(red[0] / 384.0 + ${eps.toExponential(8)}) * G[li] + Bt[li];
}`;

// embedding: x = E[ids[t]] + P[t] (E f16 [51864][384], P f32 [448][384]). Dispatch (1), 96 threads.
export const embed = (e32 = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> E: array<${e32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> P: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> x: array<vec4f>;
${ST}
@compute @workgroup_size(96)
fn main(@builtin(local_invocation_index) li: u32) {
  ${GATE}
  let t = t_;
  x[li] = vec4f(E[ids[t] * 96u + li]) + P[t * 96u + li];
}`;

// self-attention decode, one WG per head (64 threads = dims): appends k, v (from qkv [1152]) to the caches at row t,
// then attends q over rows 0..t. scale = qscale (graph constant). Dispatch (6).
export const selfAttn = (qscale) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> Kc: array<f32>;
@group(0) @binding(2) var<storage, read_write> Vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
${ST}
var<workgroup> sc: array<f32, 448>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  let h = wg.x; let t = t_; let c = h * 64u + li;
  Kc[t * 384u + c] = qkv[384u + c]; Vc[t * 384u + c] = qkv[768u + c];
  storageBarrier(); workgroupBarrier();
  let q = qkv[c] * ${qscale.toPrecision(9)};
  for (var j = 0u; j <= t; j++) {
    red[li] = q * Kc[j * 384u + c]; workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
    if (li == 0u) { sc[j] = red[0]; } workgroupBarrier();
  }
  var m = -3.0e38; for (var j = 0u; j <= t; j++) { m = max(m, sc[j]); }
  var z = 0.0; var acc = 0.0;
  for (var j = 0u; j <= t; j++) { let p = exp(sc[j] - m); z += p; acc += p * Vc[j * 384u + c]; }
  o[c] = acc / z;
}`;

// cross-attention decode over the window's 1500 encoder rows, cross K / V f16 [1500][384]. One WG per (head, chunk of
// 1500 / NC keys): partial (max, sum, acc[64]) → part buffer; crossCombine merges the NC chunks. 256 threads = 64 dims ×
// 4 key lanes for PV; scores: thread j-lane computes full 64-dim dots for its keys. Dispatch (6, NC).
// kv32: K / V come from the fused cross GEMM's f32 output KV [rows][768] = K | V (bind it twice); else f16 [1500][384]
// each. Index macros below.
// E127: constant-trip loops (same visiting / summation order); legacy = the old j-bounded loops.
// E127 verdict: no gain (0.080 vs 0.079 ms) → the legacy form stays the default.
export const crossAttn = (qscale, NC, kv32 = false, legacy = true) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> Kx: array<${kv32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> Vx: array<${kv32 ? 'f32' : 'f16'}>;
fn kIdx(j: u32, h: u32, c: u32) -> u32 { return ${kv32 ? 'j * 192u + h * 16u + c' : 'j * 96u + h * 16u + c'}; }
fn vIdx(j: u32, h: u32, d: u32) -> u32 { return ${kv32 ? 'j * 768u + 384u + h * 64u + d' : 'j * 384u + h * 64u + d'}; }
@group(0) @binding(3) var<storage, read_write> part: array<f32>;
${ST}
const CH: u32 = ${Math.ceil(1500 / NC)}u;
var<workgroup> sc: array<f32, ${Math.ceil(1500 / NC)}>;
var<workgroup> qs: array<vec4f, 16>;
var<workgroup> red: array<f32, 256>;
var<workgroup> pacc: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  let h = wg.x; let ch = wg.y; let j0 = ch * CH; let j1 = min(j0 + CH, 1500u);
  if (li < 16u) { qs[li] = vec4f(q[h * 64u + li * 4u], q[h * 64u + li * 4u + 1u], q[h * 64u + li * 4u + 2u], q[h * 64u + li * 4u + 3u]) * ${qscale.toPrecision(9)}; }
  workgroupBarrier();
  var m = -3.0e38;
  ${legacy ? `for (var j = j0 + li; j < j1; j += 256u) {
    var d = 0.0; for (var c = 0u; c < 16u; c++) { d += dot(qs[c], vec4f(Kx[kIdx(j, h, c)])); }
    sc[j - j0] = d; m = max(m, d);
  }` : `{ let j = j0 + li; if (j < j1) {   // CH ≤ 256: one key per thread at most
    var d = 0.0; for (var c = 0u; c < 16u; c++) { d += dot(qs[c], vec4f(Kx[kIdx(j, h, c)])); }
    sc[li] = d; m = max(m, d);
  } }`}
  red[li] = m; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  m = red[0]; workgroupBarrier();
  let dim = li % 64u; let lane = li / 64u; var z = 0.0; var acc = 0.0;
  ${legacy ? `for (var j = j0 + lane; j < j1; j += 4u) { let p = exp(sc[j - j0] - m); z += p; acc += p * f32(Vx[vIdx(j, h, dim)]); }`
    : `for (var i = 0u; i < ${Math.ceil(Math.ceil(1500 / NC) / 4)}u; i++) { let j = j0 + lane + 4u * i; if (j >= j1) { break; } let p = exp(sc[j - j0] - m); z += p; acc += p * f32(Vx[vIdx(j, h, dim)]); }`}
  red[li] = z; pacc[li] = acc; workgroupBarrier();
  if (lane == 0u) {
    let zt = red[dim] + red[dim + 64u] + red[dim + 128u] + red[dim + 192u];
    let at = pacc[dim] + pacc[dim + 64u] + pacc[dim + 128u] + pacc[dim + 192u];
    let base = (h * ${NC}u + ch) * 66u;
    part[base + 2u + dim] = at; if (dim == 0u) { part[base] = m; part[base + 1u] = zt; }
  }
}`;
// merge NC chunk partials per head → o [384]. Dispatch (6), 64 threads.
export const crossCombine = (NC) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
${ST}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  let h = wg.x; var M = -3.0e38;
  for (var c = 0u; c < ${NC}u; c++) { M = max(M, part[(h * ${NC}u + c) * 66u]); }
  var z = 0.0; var a = 0.0;
  for (var c = 0u; c < ${NC}u; c++) { let b = (h * ${NC}u + c) * 66u; let w = exp(part[b] - M); z += w * part[b + 1u]; a += w * part[b + 2u + li]; }
  o[h * 64u + li] = a / z;
}`;

// logits = x · Eᵀ (E f16 [51864][384], the tied embedding): one thread per 4 tokens? No — one WG (256) per 64 tokens:
// 4 threads per token (96 dims each), shuffle-free reduce in workgroup memory. Writes logits f32. Dispatch (ceil(V / 64)).
// E124e: the loop must have a CONSTANT trip count (k < 24u, c = part · 24 + k): the old bounds-dependent form
// (c from part · 24 to part · 24 + 24) ran 1.03 ms vs 0.68 ms — same summation order (bitwise). legacy = old form.
export const logits = (V, e32 = false, legacy = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> E: array<${e32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> lg: array<f32>;
${ST}
var<workgroup> xs: array<vec4f, 96>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  if (li < 96u) { xs[li] = x[li]; } workgroupBarrier();
  let tok = wg.x * 64u + li / 4u; let part = li % 4u; var d = 0.0;
  if (tok < ${V}u) { ${legacy ? `for (var c = part * 24u; c < part * 24u + 24u; c++) { d += dot(xs[c], vec4f(E[tok * 96u + c])); }`
    : `for (var k = 0u; k < 24u; k++) { let c = part * 24u + k; d += dot(xs[c], vec4f(E[tok * 96u + c])); }`} }
  red[li] = d; workgroupBarrier();
  if (part == 0u && tok < ${V}u) { lg[tok] = red[li] + red[li + 1u] + red[li + 2u] + red[li + 3u]; }
}`;

// E129: logits + per-WG masked argmax (legacy semantics: start −3e38 / 0xffffffff, strict >, ascending ids → ties to the
// lowest id; mask bit 1 always, bit 2 at the first free position). Writes lg as before plus partials pv / pi [ceil(V/64)].
export const logitsArg = (V, firstFree, e32 = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> E: array<${e32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> lg: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> pv: array<f32>;
@group(0) @binding(5) var<storage, read_write> pi: array<u32>;
${ST}
var<workgroup> xs: array<vec4f, 96>;
var<workgroup> red: array<f32, 256>;
var<workgroup> bv: array<f32, 64>;
var<workgroup> bi: array<u32, 64>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  let first = t_ + 1u == ${firstFree}u;
  if (li < 96u) { xs[li] = x[li]; } workgroupBarrier();
  let tok = wg.x * 64u + li / 4u; let part = li % 4u; var d = 0.0;
  if (tok < ${V}u) { for (var k = 0u; k < 24u; k++) { let c = part * 24u + k; d += dot(xs[c], vec4f(E[tok * 96u + c])); } }
  red[li] = d; workgroupBarrier();
  if (part == 0u) {
    var val = -3.0e38; var ix = 0xffffffffu;
    if (tok < ${V}u) { let s = red[li] + red[li + 1u] + red[li + 2u] + red[li + 3u]; lg[tok] = s;
      let mk = mask[tok]; if (!((mk & 1u) != 0u || (first && (mk & 2u) != 0u))) { val = s; ix = tok; } }
    bv[li / 4u] = val; bi[li / 4u] = ix;
  }
  workgroupBarrier();
  if (li == 0u) { var b = -3.0e38; var bix = 0xffffffffu; for (var j = 0u; j < 64u; j++) { let v = bv[j]; if (v > b) { b = v; bix = bi[j]; } } pv[wg.x] = b; pi[wg.x] = bix; }
}`;
// E129: final pick over NP partials (ascending WG index = ascending ids), same state update as pick. One WG of 256.
export const pickPart = (NP, eos, maxT) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> pv: array<f32>;
@group(0) @binding(1) var<storage, read> pi: array<u32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;
${ST}
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  ${GATE}
  let t = t_;
  var b = -3.0e38; var bix = 0xffffffffu;
  for (var i = 0u; i < ${Math.ceil(NP / 256)}u; i++) { let p = li + 256u * i; if (p < ${NP}u) { let x = pv[p]; if (x > b) { b = x; bix = pi[p]; } } }
  bv[li] = b; bi[li] = bix; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { let ov = bv[li + s]; let oi = bi[li + s]; if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; } }
    workgroupBarrier();
  }
  if (li == 0u) { var nx = bi[0]; if (t + 1u < st[3]) { nx = ids[t + 1u]; } ids[t + 1u] = nx; st[0] = t + 1u; st[2] = st[2] + 1u; if (nx == ${eos}u || t + 2u >= ${maxT}u) { st[1] = 1u; } }
}`;

// greedy pick: argmax over allowed tokens (mask u32 [V]: 1 = suppressed always, 2 = suppressed at the first free
// position), writes ids[t + 1], t += 1, done on EOS or t + 1 = maxT. Ties → lowest id (= ORT / numpy argmax). One WG
// of 1024. Dispatch (1).
// st[3] = nForced: ids[0 .. nForced − 1] are preset (decoder_start, no-timestamps — or a whole sequence for GPU
// teacher forcing); steps at t + 1 < nForced keep them.
// E127 verdict: the constant-trip form is SLOWER here (0.134 vs 0.124 ms) → legacy form is the default again.
export const pick = (V, eos, firstFree, maxT, legacy = true) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;
${ST}
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  ${GATE}
  let t = t_; let first = t + 1u == ${firstFree}u;
  var b = -3.0e38; var bix = 0xffffffffu;
  ${legacy ? `for (var v = li; v < ${V}u; v += 256u) {` : `for (var i = 0u; i < ${Math.ceil(V / 256)}u; i++) {   // E125: constant trip, same visiting order
    let v = li + 256u * i; if (v >= ${V}u) { break; }`}
    let mk = mask[v]; if ((mk & 1u) != 0u || (first && (mk & 2u) != 0u)) { continue; }
    let x = lg[v]; if (x > b) { b = x; bix = v; }
  }
  bv[li] = b; bi[li] = bix; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { let ov = bv[li + s]; let oi = bi[li + s]; if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; } }
    workgroupBarrier();
  }
  if (li == 0u) { var nx = bi[0]; if (t + 1u < st[3]) { nx = ids[t + 1u]; } ids[t + 1u] = nx; st[0] = t + 1u; st[2] = st[2] + 1u; if (nx == ${eos}u || t + 2u >= ${maxT}u) { st[1] = 1u; } }
}`;
