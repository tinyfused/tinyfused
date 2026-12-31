// tinyfused Whisper decoder-step kernels, TEMPLATED on the model width D and head count H (DH = 64 for every Whisper
// member). Whisper family member 2+ (E478).
// SPDX-License-Identifier: MIT
// = dec_kernels.js (tiny / tiny.en, frozen) with every 384 / 96 / 6 / 768 / 1152 / 24 written from (D, H). Gate T0
// (tmplchk.js): at D 384 / H 6 every generated WGSL string is byte-identical to dec_kernels.js's for every option
// combination the decoders use, so tiny's outputs are unchanged by construction.
// Constraints: D % 64 == 0, D / 4 ≤ 256 (one vec4 per thread in the LN / embed / logits staging: D ≤ 1024; large /
// turbo (D 1280) need another staging form — throws), D / 4 = m · 2^k with m odd (any D here), H · 64 == D.
// Layouts as dec_kernels.js: activations f32 [D] / [4D]; weights f16 [K][N]; self K / V f32 [448][D]; cross K / V
// f16 [1500][D] (or the fused f32 [rows][2D] with kv32).
const gelu = `fn erf_(x: f32) -> f32 {
  let s = sign(x); let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(a * a, 80.0));
  return s * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }`;
const ST = `@group(0) @binding(7) var<storage, read_write> st: array<u32>;
var<workgroup> w_t: u32;
var<workgroup> w_d: u32;`;
const GATE = `if (li == 0u) { w_t = st[0]; w_d = st[1]; }
  let t_ = workgroupUniformLoad(&w_t);
  if (workgroupUniformLoad(&w_d) != 0u) { return; }`;
// reduction of arr[0 .. n) into arr[0] (n = m · 2^k, m odd): tiny's 96 = 3 · 32 form generalised —
//   m > 1: if (li < 2^k) { arr[li] += arr[li + 2^k] + … + arr[li + (m − 1) 2^k]; } then the binary tree from 2^(k−1).
//   m = 1: the binary tree from n / 2. Each line starts with two spaces, as in dec_kernels.js.
function redTree(a, n) {
  let p = 1; while ((n / p) % 2 === 0) p *= 2;
  const m = n / p; let s = '';
  if (m > 1) { const terms = []; for (let i = 1; i < m; i++) terms.push(`${a}[li + ${i * p}u]`); s += `  if (li < ${p}u) { ${a}[li] += ${terms.join(' + ')}; } workgroupBarrier();\n`; }
  const top = m > 1 ? p / 2 : n / 2;
  s += `  for (var s = ${top}u; s > 0u; s >>= 1u) { if (li < s) { ${a}[li] += ${a}[li + s]; } workgroupBarrier(); }`;
  return s;
}
export function makeDecKernels({ D, H }) {
  const D4 = D / 4;
  if (D % 64 !== 0 || H * 64 !== D || D4 > 256) throw new Error(`dec_kernels_t: unsupported D ${D} / H ${H} (needs D % 64 = 0, H · 64 = D, D ≤ 1024)`);
  const P4 = D4 / 4;   // vec4s per logits quarter (24 for tiny)

  function gemv({ K, N, bias = false, act = 'none', resid = false, w32 = false, legacy = false, ln = null, comb = 0 }) {
    if (ln !== null && K !== D) throw new Error(`gemv ln needs K ${D}`);
    if (comb) return gemvComb({ K, N, bias, resid, w32, NC: comb });
    const lnPre = ln === null ? '' : `
  var v = vec4f(0.0); if (li < ${D4}u) { v = xv[li]; lnr[li] = v.x + v.y + v.z + v.w; } workgroupBarrier();
${redTree('lnr', D4)}
  let mean = lnr[0] / ${D}.0; workgroupBarrier();
  let d = v - vec4f(mean); if (li < ${D4}u) { lnr[li] = dot(d, d); } workgroupBarrier();
${redTree('lnr', D4)}
  if (li < ${D4}u) { let yn = d * inverseSqrt(lnr[0] / ${D}.0 + ${ln === null ? 0 : ln.toExponential(8)}) * LG[li] + LB[li]; xs[li * 4u] = yn.x; xs[li * 4u + 1u] = yn.y; xs[li * 4u + 2u] = yn.z; xs[li * 4u + 3u] = yn.w; }
  workgroupBarrier();`;
    return /* wgsl */ `
enable f16;
${ln === null ? '@group(0) @binding(0) var<storage, read> x: array<f32>;' : `@group(0) @binding(0) var<storage, read> xv: array<vec4f>;
@group(0) @binding(4) var<storage, read> LG: array<vec4f>;
@group(0) @binding(5) var<storage, read> LB: array<vec4f>;
var<workgroup> lnr: array<f32, ${D4}>;
var<workgroup> xs: array<f32, ${D}>;`}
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

  // E489: crossCombine(NC) fused into the cross out-projection GEMV's prologue. Every WG rebuilds the D-vector from
  // the chunk partials with crossCombine's exact arithmetic (same loops, same order), then runs gemv's main loop
  // (byte-identical form, reading xs). Outputs bitwise = cc + gemv (checked by the gate hashes).
  function gemvComb({ K, N, bias, resid, w32, NC }) {
    if (K !== D) throw new Error(`gemvComb needs K ${D}`);
    return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<${w32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4f>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<vec4f>;' : ''}
${ST}
var<workgroup> xs: array<f32, ${D}>;
var<workgroup> red: array<vec4f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  for (var e = li; e < ${D}u; e += 256u) {
    let h = e / 64u; let dd = e % 64u; var M = -3.0e38;
    for (var c = 0u; c < ${NC}u; c++) { M = max(M, part[(h * ${NC}u + c) * 66u]); }
    var z = 0.0; var a = 0.0;
    for (var c = 0u; c < ${NC}u; c++) { let b = (h * ${NC}u + c) * 66u; let w = exp(part[b] - M); z += w * part[b + 1u]; a += w * part[b + 2u + dd]; }
    xs[e] = a / z;
  }
  workgroupBarrier();
  let c = li % 16u; let kg = li / 16u; let col4 = wg.x * 16u + c;
  var acc = vec4f(0.0);
  for (var i = 0u; i < ${K / 16}u; i++) { let k = kg + 16u * i; acc += xs[k] * vec4f(W[k * ${N / 4}u + col4]); }
  red[li] = acc;
  workgroupBarrier();
  for (var s = 128u; s >= 16u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li < 16u) {
    var v = red[li]${bias ? ' + B[col4]' : ''};
    ${resid ? 'y[col4] = y[col4] + v;' : 'y[col4] = v;'}
  }
}`;
  }

  const ln1 = (eps) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> G: array<vec4f>;
@group(0) @binding(2) var<storage, read> Bt: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4f>;
${ST}
var<workgroup> red: array<f32, ${D4}>;
@compute @workgroup_size(${D4})
fn main(@builtin(local_invocation_index) li: u32) {
  ${GATE}
  let v = x[li];
  red[li] = v.x + v.y + v.z + v.w; workgroupBarrier();
${redTree('red', D4)}
  let mean = red[0] / ${D}.0; workgroupBarrier();
  let d = v - vec4f(mean); red[li] = dot(d, d); workgroupBarrier();
${redTree('red', D4)}
  y[li] = d * inverseSqrt(red[0] / ${D}.0 + ${eps.toExponential(8)}) * G[li] + Bt[li];
}`;

  const embed = (e32 = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> E: array<${e32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> P: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> x: array<vec4f>;
${ST}
@compute @workgroup_size(${D4})
fn main(@builtin(local_invocation_index) li: u32) {
  ${GATE}
  let t = t_;
  x[li] = vec4f(E[ids[t] * ${D4}u + li]) + P[t * ${D4}u + li];
}`;

  const selfAttn = (qscale) => /* wgsl */ `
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
  Kc[t * ${D}u + c] = qkv[${D}u + c]; Vc[t * ${D}u + c] = qkv[${2 * D}u + c];
  storageBarrier(); workgroupBarrier();
  let q = qkv[c] * ${qscale.toPrecision(9)};
  for (var j = 0u; j <= t; j++) {
    red[li] = q * Kc[j * ${D}u + c]; workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
    if (li == 0u) { sc[j] = red[0]; } workgroupBarrier();
  }
  var m = -3.0e38; for (var j = 0u; j <= t; j++) { m = max(m, sc[j]); }
  var z = 0.0; var acc = 0.0;
  for (var j = 0u; j <= t; j++) { let p = exp(sc[j] - m); z += p; acc += p * Vc[j * ${D}u + c]; }
  o[c] = acc / z;
}`;

  const crossAttn = (qscale, NC, kv32 = false, legacy = true) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> Kx: array<${kv32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> Vx: array<${kv32 ? 'f32' : 'f16'}>;
fn kIdx(j: u32, h: u32, c: u32) -> u32 { return ${kv32 ? `j * ${2 * D4}u + h * 16u + c` : `j * ${D4}u + h * 16u + c`}; }
fn vIdx(j: u32, h: u32, d: u32) -> u32 { return ${kv32 ? `j * ${2 * D}u + ${D}u + h * 64u + d` : `j * ${D}u + h * 64u + d`}; }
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
  const crossCombine = (NC) => /* wgsl */ `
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

  const logits = (V, e32 = false, legacy = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> E: array<${e32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> lg: array<f32>;
${ST}
var<workgroup> xs: array<vec4f, ${D4}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  if (li < ${D4}u) { xs[li] = x[li]; } workgroupBarrier();
  let tok = wg.x * 64u + li / 4u; let part = li % 4u; var d = 0.0;
  if (tok < ${V}u) { ${legacy ? `for (var c = part * ${P4}u; c < part * ${P4}u + ${P4}u; c++) { d += dot(xs[c], vec4f(E[tok * ${D4}u + c])); }`
    : `for (var k = 0u; k < ${P4}u; k++) { let c = part * ${P4}u + k; d += dot(xs[c], vec4f(E[tok * ${D4}u + c])); }`} }
  red[li] = d; workgroupBarrier();
  if (part == 0u && tok < ${V}u) { lg[tok] = red[li] + red[li + 1u] + red[li + 2u] + red[li + 3u]; }
}`;

  const logitsArg = (V, firstFree, e32 = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> E: array<${e32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> lg: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> pv: array<f32>;
@group(0) @binding(5) var<storage, read_write> pi: array<u32>;
${ST}
var<workgroup> xs: array<vec4f, ${D4}>;
var<workgroup> red: array<f32, 256>;
var<workgroup> bv: array<f32, 64>;
var<workgroup> bi: array<u32, 64>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  let first = t_ + 1u == ${firstFree}u;
  if (li < ${D4}u) { xs[li] = x[li]; } workgroupBarrier();
  let tok = wg.x * 64u + li / 4u; let part = li % 4u; var d = 0.0;
  if (tok < ${V}u) { for (var k = 0u; k < ${P4}u; k++) { let c = part * ${P4}u + k; d += dot(xs[c], vec4f(E[tok * ${D4}u + c])); } }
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
  // L3 (E484): EXACT int8 logits screen + f16 rescore. Replaces logitsArg (same pv / pi output, same pickPart after).
  // screen: per row r, ap = s_r · Σ h_i q_ri (q int8, packed 4 per u32), b = ‖h‖₁ · c_r with c_r = max|E_r − s_r q_r| +
  // 1e-4 · max|E_r| (the 1e-4 term covers f32 rounding of both sums: ≤ 2 · 512 · 2^-24 · Σ|h||E| < 1e-4 · ‖h‖₁ max|E|).
  // U[r] = ap + b for allowed rows (−3e38 otherwise); Lm[wg] = max (ap − b) over the WG's allowed rows.
  // rescore: thr = max Lm; rows with U ≥ thr are recomputed with logitsArg's exact f16 arithmetic (same loop, same
  // 4-way sum, same tie order). The f16 argmax row r* has U ≥ exact(r*) ≥ exact(argmax of ap − b) ≥ thr, so it is
  // always rescored, and a non-candidate's exact value < thr ≤ exact(r*): picks are identical to logitsArg.
  const logitsScreen8 = (V, firstFree) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> E8: array<u32>;
@group(0) @binding(2) var<storage, read> RS: array<vec2f>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> U: array<f32>;
@group(0) @binding(5) var<storage, read_write> Lm: array<f32>;
${ST}
var<workgroup> xs: array<vec4f, ${D4}>;
var<workgroup> red: array<f32, 256>;
var<workgroup> bl: array<f32, 64>;
fn q4(w: u32) -> vec4f { return vec4f(f32(bitcast<i32>(w << 24u) >> 24u), f32(bitcast<i32>(w << 16u) >> 24u), f32(bitcast<i32>(w << 8u) >> 24u), f32(bitcast<i32>(w) >> 24u)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  let first = t_ + 1u == ${firstFree}u;
  var a = 0.0;
  if (li < ${D4}u) { let v = x[li]; xs[li] = v; a = abs(v.x) + abs(v.y) + abs(v.z) + abs(v.w); }
  red[li] = a; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let h1 = red[0]; workgroupBarrier();
  let tok = wg.x * 64u + li / 4u; let part = li % 4u; var d = 0.0;
  if (tok < ${V}u) { for (var k = 0u; k < ${P4}u; k++) { let c = part * ${P4}u + k; d += dot(xs[c], q4(E8[tok * ${D4}u + c])); } }
  red[li] = d; workgroupBarrier();
  if (part == 0u) {
    var lo = -3.0e38;
    if (tok < ${V}u) {
      let rs = RS[tok]; let ap = rs.x * (red[li] + red[li + 1u] + red[li + 2u] + red[li + 3u]); let b = h1 * rs.y;
      let mk = mask[tok];
      if (!((mk & 1u) != 0u || (first && (mk & 2u) != 0u))) { U[tok] = ap + b; lo = ap - b; } else { U[tok] = -3.0e38; }
    }
    bl[li / 4u] = lo;
  }
  workgroupBarrier();
  if (li == 0u) { var m = -3.0e38; for (var j = 0u; j < 64u; j++) { m = max(m, bl[j]); } Lm[wg.x] = m; }
}`;
  const logitsRescore = (V, NP) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> E: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> U: array<f32>;
@group(0) @binding(3) var<storage, read> Lm: array<f32>;
@group(0) @binding(4) var<storage, read_write> pv: array<f32>;
@group(0) @binding(5) var<storage, read_write> pi: array<u32>;
${ST}
var<workgroup> xs: array<vec4f, ${D4}>;
var<workgroup> red: array<f32, 256>;
var<workgroup> bv: array<f32, 64>;
var<workgroup> bi: array<u32, 64>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${GATE}
  var m = -3.0e38; for (var j = li; j < ${NP}u; j += 256u) { m = max(m, Lm[j]); }
  red[li] = m; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  let thr = red[0]; workgroupBarrier();
  if (li < ${D4}u) { xs[li] = x[li]; } workgroupBarrier();
  let tok = wg.x * 64u + li / 4u; let part = li % 4u; var d = 0.0;
  var cand = false; if (tok < ${V}u) { cand = U[tok] >= thr; }
  if (cand) { for (var k = 0u; k < ${P4}u; k++) { let c = part * ${P4}u + k; d += dot(xs[c], vec4f(E[tok * ${D4}u + c])); } }
  red[li] = d; workgroupBarrier();
  if (part == 0u) {
    var val = -3.0e38; var ix = 0xffffffffu;
    if (cand) { let s = red[li] + red[li + 1u] + red[li + 2u] + red[li + 3u]; val = s; ix = tok; }
    bv[li / 4u] = val; bi[li / 4u] = ix;
  }
  workgroupBarrier();
  if (li == 0u) { var b = -3.0e38; var bix = 0xffffffffu; for (var j = 0u; j < 64u; j++) { let v = bv[j]; if (v > b) { b = v; bix = bi[j]; } } pv[wg.x] = b; pi[wg.x] = bix; }
}`;
  return { D, H, D4, gemv, ln1, embed, selfAttn, crossAttn, crossCombine, logits, logitsArg, logitsScreen8, logitsRescore };
}
// width-independent kernels: re-exported unchanged from the frozen file
export { pick, pickPart } from './dec_kernels.js';
