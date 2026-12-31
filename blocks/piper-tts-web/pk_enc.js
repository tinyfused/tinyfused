// pk_enc.js — Piper text-encoder kernels (WGSL generators). Layout as pk.js: time-major rows, data at OFF .. OFF+T−1.
// SPDX-License-Identifier: MIT
import { OFF } from './pk.js';
export const MAXT = 1024; // phoneme ids per call (Piper synthesises per sentence)

// VITS relative-position attention, heads_share, window W = 4, one utterance (no mask). QKV = [rows, 576] (q already
// scaled by 1/sqrt(96) in W_q), EK / EV = [9, 96] for this layer. One workgroup per (query i, head h), 128 threads.
// s_ij = q_i·k_j + (|j − i| ≤ 4 ? q_i·EK[j − i + 4] : 0); p = softmax_j; y_i = Σ_j p_ij v_j + Σ_|j−i|≤4 p_ij EV[j − i + 4].
export function attn({ NH = 2, DH = 96, WIN = 4 } = {}) {
  const C = NH * DH, Q4 = (3 * C) / 4, D4 = DH / 4;
  return /* wgsl */ `
struct P { T: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> QKV4: array<vec4f>;
@group(0) @binding(1) var<storage, read> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> EK: array<vec4f>;
@group(0) @binding(3) var<storage, read> EV: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> prm: P;
var<workgroup> qs: array<vec4f, ${D4}>;
var<workgroup> sc: array<f32, ${MAXT}>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wg.x; let h = wg.y; let T = prm.T;
  if (li < ${D4}u) { qs[li] = QKV4[(${OFF}u + i) * ${Q4}u + h * ${D4}u + li]; }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < T; j += 128u) {
    let kb = (${OFF}u + j) * ${Q4}u + ${C / 4}u + h * ${D4}u;
    var s = 0.0;
    for (var d = 0u; d < ${D4}u; d++) { s += dot(qs[d], QKV4[kb + d]); }
    let r = i32(j) - i32(i) + ${WIN};
    if (r >= 0 && r <= ${2 * WIN}) { var e = 0.0; for (var d = 0u; d < ${D4}u; d++) { e += dot(qs[d], EK[u32(r) * ${D4}u + d]); } s += e; }
    sc[j] = s; mx = max(mx, s);
  }
  red[li] = mx; workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] = max(red[li], red[li + st]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier();
  var sm = 0.0;
  for (var j = li; j < T; j += 128u) { let e = exp(sc[j] - m); sc[j] = e; sm += e; }
  red[li] = sm; workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] = red[li] + red[li + st]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  if (li < ${DH}u) {
    var acc = 0.0;
    for (var j = 0u; j < T; j++) { acc += sc[j] * QKV[(${OFF}u + j) * ${3 * C}u + ${2 * C}u + h * ${DH}u + li]; }
    for (var r = 0; r <= ${2 * WIN}; r++) { let j = i32(i) + r - ${WIN}; if (j >= 0 && j < i32(T)) { acc += sc[u32(j)] * EV[u32(r) * ${DH}u + li]; } }
    Y[(${OFF}u + i) * ${C}u + h * ${DH}u + li] = acc * inv;
  }
}`;
}

// LayerNorm over channels (C = 192), eps 1e-5, two-pass in f32; one workgroup of 64 per row t < T.
export function layerNorm({ C = 192, eps = 1e-5 } = {}) {
  const PT = C / 64;
  let ld = ''; for (let k = 0; k < PT; k++) ld += `  let x${k} = X[base + li + ${64 * k}u];\n`;
  const sum = [...Array(PT).keys()].map((k) => `x${k}`).join(' + '), sq = [...Array(PT).keys()].map((k) => `(x${k} - mean) * (x${k} - mean)`).join(' + ');
  let st = ''; for (let k = 0; k < PT; k++) st += `  Y[base + li + ${64 * k}u] = (x${k} - mean) * rs * G[li + ${64 * k}u] + B[li + ${64 * k}u];\n`;
  return /* wgsl */ `
struct P { T: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> prm: P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (wg.x >= prm.T) { return; } // uniform per workgroup (also keeps binding 4 in the auto layout)
  let base = (${OFF}u + wg.x) * ${C}u;
${ld}  red[li] = ${sum}; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / ${C}.0; workgroupBarrier();
  red[li] = ${sq}; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let rs = 1.0 / sqrt(red[0] / ${C}.0 + ${eps});
${st}}`;
}
