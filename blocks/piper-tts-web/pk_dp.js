// pk_dp.js — Piper stochastic duration predictor kernels (WGSL generators), reverse direction only. Layout as pk.js.
// z = the 2-channel flow state, stored [rows, 4] f32 (phys channels 0 / 1, 2 pad). C = 192.
// SPDX-License-Identifier: MIT
import { OFF } from './pk.js';
const C = 192;
export const ERF = /* wgsl */ `fn erf_(x: f32) -> f32 { // Abramowitz & Stegun 7.1.26, |err| ≤ 1.5e-7
  let ax = abs(x); let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}
fn gelu_(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.70710678118654752)); }`;
const PRM = `struct P { T: u32, a: u32, b: u32, c: u32 };`;
// row LN (eps 1e-5) over 3 values per thread (64 threads) held in v0..v2; returns via red[] (two-pass)
const LN = (g, b) => `  red[li] = v0 + v1 + v2; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / ${C}.0; workgroupBarrier();
  red[li] = (v0 - mean) * (v0 - mean) + (v1 - mean) * (v1 - mean) + (v2 - mean) * (v2 - mean); workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let rs = 1.0 / sqrt(red[0] / ${C}.0 + 1e-5);
  let n0 = (v0 - mean) * rs * ${g}[li] + ${b}[li]; let n1 = (v1 - mean) * rs * ${g}[li + 64u] + ${b}[li + 64u]; let n2 = (v2 - mean) * rs * ${g}[li + 128u] + ${b}[li + 128u];`;

// depthwise conv k3 dilation D (+ bias) → LN(g1, b1) → GELU. One WG (64) per row t < T.
export function dwLnGelu(D) {
  let ld = ''; for (let k = 0; k < 3; k++) ld += `  let r${k} = (${OFF - D}u + t + ${k * D}u) * ${C}u;\n`;
  const v = (q) => `BD[c${q}] + WD[c${q} * 3u] * X[r0 + c${q}] + WD[c${q} * 3u + 1u] * X[r1 + c${q}] + WD[c${q} * 3u + 2u] * X[r2 + c${q}]`;
  return /* wgsl */ `${ERF}
${PRM}
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> WD: array<f32>;
@group(0) @binding(2) var<storage, read> BD: array<f32>;
@group(0) @binding(3) var<storage, read> G1: array<f32>;
@group(0) @binding(4) var<storage, read> B1: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
@group(0) @binding(6) var<uniform> prm: P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wg.x; if (t >= prm.T) { return; }
${ld}  let c0 = li; let c1 = li + 64u; let c2 = li + 128u;
  let v0 = ${v(0)}; let v1 = ${v(1)}; let v2 = ${v(2)};
${LN('G1', 'B1')}
  let o = (${OFF}u + t) * ${C}u;
  Y[o + c0] = gelu_(n0); Y[o + c1] = gelu_(n1); Y[o + c2] = gelu_(n2);
}`;
}
// Y = R + GELU(LN(Z)) per row (DDSConv layer tail).
export function lnGeluRes() {
  return /* wgsl */ `${ERF}
${PRM}
@group(0) @binding(0) var<storage, read> Z: array<f32>;
@group(0) @binding(1) var<storage, read> G2: array<f32>;
@group(0) @binding(2) var<storage, read> B2: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> prm: P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wg.x; if (t >= prm.T) { return; }
  let o = (${OFF}u + t) * ${C}u;
  let v0 = Z[o + li]; let v1 = Z[o + li + 64u]; let v2 = Z[o + li + 128u];
${LN('G2', 'B2')}
  Y[o + li] = R[o + li] + gelu_(n0); Y[o + li + 64u] = R[o + li + 64u] + gelu_(n1); Y[o + li + 128u] = R[o + li + 128u] + gelu_(n2);
}`;
}
// ConvFlow pre (1 → 192, 1×1) + g: H[t, c] = Wp[c] · z[t, X0] + bp[c] + G[t, c]. One WG (64) per row.
export function flowPre(X0) {
  return /* wgsl */ `${PRM}
@group(0) @binding(0) var<storage, read> Zs: array<f32>;
@group(0) @binding(1) var<storage, read> WP: array<f32>;
@group(0) @binding(2) var<storage, read> BP: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> H: array<f32>;
@group(0) @binding(5) var<uniform> prm: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wg.x; if (t >= prm.T) { return; }
  let x0 = Zs[(${OFF}u + t) * 4u + ${X0}u]; let o = (${OFF}u + t) * ${C}u;
  for (var c = li; c < ${C}u; c += 64u) { H[o + c] = WP[c] * x0 + BP[c] + G[o + c]; }
}`;
}
// RQ-spline inverse (nflows unconstrained_rational_quadratic_spline, tails 'linear', tail_bound 5, K 10, min bin
// width / height / derivative 1e-3) on z[t, X1], parameters PR[rows, 32] = proj output (widths / heights already
// scaled by 1/sqrt(192) in the proj weights). One thread per t.
export function splineInv(X1) {
  return /* wgsl */ `${PRM}
@group(0) @binding(0) var<storage, read> PR: array<f32>;
@group(0) @binding(1) var<storage, read_write> Zs: array<f32>;
@group(0) @binding(2) var<uniform> prm: P;
fn sp(x: f32) -> f32 { return select(log(1.0 + exp(x)), x, x > 20.0); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; if (t >= prm.T) { return; }
  let zi = (${OFF}u + t) * 4u + ${X1}u; let x = Zs[zi];
  if (x < -5.0 || x > 5.0) { return; }
  let pb = (${OFF}u + t) * 32u;
  var cw: array<f32, 11>; var ch: array<f32, 11>; var dv: array<f32, 11>;
  var mw = -3.0e38; var mh = -3.0e38;
  for (var i = 0u; i < 10u; i++) { mw = max(mw, PR[pb + i]); mh = max(mh, PR[pb + 10u + i]); }
  var sw = 0.0; var sh = 0.0;
  for (var i = 0u; i < 10u; i++) { sw += exp(PR[pb + i] - mw); sh += exp(PR[pb + 10u + i] - mh); }
  var aw = 0.0; var ah = 0.0; cw[0] = -5.0; ch[0] = -5.0;
  for (var i = 0u; i < 10u; i++) {
    aw += 1e-3 + (1.0 - 1e-3 * 10.0) * (exp(PR[pb + i] - mw) / sw);
    ah += 1e-3 + (1.0 - 1e-3 * 10.0) * (exp(PR[pb + 10u + i] - mh) / sh);
    cw[i + 1u] = 10.0 * aw - 5.0; ch[i + 1u] = 10.0 * ah - 5.0;
  }
  cw[10] = 5.0; ch[10] = 5.0;
  let cst = log(exp(1.0 - 1e-3) - 1.0);
  dv[0] = 1e-3 + sp(cst); dv[10] = 1e-3 + sp(cst);
  for (var i = 1u; i < 10u; i++) { dv[i] = 1e-3 + sp(PR[pb + 19u + i]); }
  var k = 0u;
  for (var i = 1u; i < 10u; i++) { if (x >= ch[i]) { k = i; } }
  let icw = cw[k]; let ibw = cw[k + 1u] - cw[k]; let ich = ch[k]; let ih = ch[k + 1u] - ch[k];
  let idl = ih / ibw; let d0 = dv[k]; let d1 = dv[k + 1u];
  let dx = x - ich;
  let a = dx * (d0 + d1 - 2.0 * idl) + ih * (idl - d0);
  let b = ih * d0 - dx * (d0 + d1 - 2.0 * idl);
  let c = -idl * dx;
  let disc = b * b - 4.0 * a * c;
  let root = (2.0 * c) / (-b - sqrt(disc));
  Zs[zi] = root * ibw + icw;
}`;
}
// ElementwiseAffine reverse + durations: a = (z0 − m0) · E0 (E0 = exp(the graph's Exp initializer)), w = exp(a) · ls,
// WOUT[t] = (logw, w, ceil(w), 0).
export function durations() {
  return /* wgsl */ `${PRM}
@group(0) @binding(0) var<storage, read> Zs: array<f32>;
@group(0) @binding(1) var<storage, read> EA: array<f32>; // m0, m1, E0, E1, ls
@group(0) @binding(2) var<storage, read_write> WO: array<vec4f>;
@group(0) @binding(3) var<uniform> prm: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; if (t >= prm.T) { return; }
  let a = (Zs[(${OFF}u + t) * 4u] - EA[0]) * EA[2];
  let w = exp(a) * EA[4];
  WO[t] = vec4f(a, w, ceil(w), 0.0);
}`;
}
