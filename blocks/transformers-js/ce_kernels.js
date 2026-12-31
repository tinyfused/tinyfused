// tinyfused — BERT cross-encoder (ms-marco-MiniLM) extra kernels on top of emb_kernels.js (byte-identical copy of the
// embedders r5 file).
// SPDX-License-Identifier: MIT
// embedLNT: emb_kernels.embedLN with a per-row token type (BERT segment ids: query 0, passage 1) instead of type row 0.
// ceHead:   BertForSequenceClassification head on the CLS row of each sequence: h = tanh(W_p x + b_p), logit = w_c · h + b_c.
import { laneReductions } from './emb_kernels.js';
const fold = (D4) => `if (li < 32u) { red[li] += ${Array.from({ length: D4 / 32 - 1 }, (_, k) => `red[li + ${32 * (k + 1)}u]`).join(' + ')}; }`;
// = emb_kernels.js rowMeanVar (same arithmetic, so type-0-only inputs give the same bits as embedLN)
const rowMeanVar = (D, src) => `  red[li] = ${src}.x + ${src}.y + ${src}.z + ${src}.w;
  workgroupBarrier();
  ${fold(D / 4)}
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / ${D}.0;
  workgroupBarrier();
  let d = ${src} - vec4f(mean);
  red[li] = dot(d, d);
  workgroupBarrier();
  ${fold(D / 4)}
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / ${D}.0 + 1e-12);`;

// E798 w32: the word table stored as f32 (exact fp32 original weights) instead of f16.
export const embedLNT = (D, w32 = false) => /* wgsl */ `
${w32 ? '// w32: no f16 types (E803)' : 'enable f16;'}
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> wordE: array<${w32 ? 'vec4f' : 'vec4<f16>'}>;  // [vocab][D/4]
@group(0) @binding(2) var<storage, read> posE: array<vec4f>;       // [512][D/4]
@group(0) @binding(3) var<storage, read> typE: array<vec4f>;       // [2][D/4]
@group(0) @binding(4) var<storage, read> G: array<vec4f>;
@group(0) @binding(5) var<storage, read> Bt: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> Y: array<vec4f>;    // [M][D/4]
@group(0) @binding(7) var<storage, read> pos: array<u32>;          // [rows] position inside the sequence
@group(0) @binding(8) var<storage, read> tt: array<u32>;           // [rows] token type (0 / 1)
var<workgroup> red: array<f32, ${D / 4}>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x; let t = pos[r];
  let v = vec4f(wordE[ids[r] * ${D / 4}u + li]) + posE[t * ${D / 4}u + li] + typE[tt[r] * ${D / 4}u + li];
${rowMeanVar(D, 'v')}
  Y[r * ${D / 4}u + li] = d * inv * G[li] + Bt[li];
}`;

// E503 (M5a): emb_kernels.attention ('v3') with the key-validity test staged in workgroup memory: per chunk, Kq[j] =
// rowSeq of key j if unmasked, else 0xffffffff (one shared load per key instead of two global loads); every arithmetic
// line is the v3 kernel's. Dispatch (rows/32, H).
// NOTE: Ks + Vs at CH 128 already fill the 32 KB limit, so Kq needs a smaller chunk: CH 96 (chunks stay multiples of 4
// because sequences are padded to 4 rows) → the online-softmax chunking differs from v3 → NOT bitwise; gated.
// staged = false: the same CH-96 kernel with v3's global-memory validity test (the control that isolates the staging).
// E1041 (run 281) noSG: the subgroups-free 4-lane reductions shared with emb_kernels (laneReductions).
export const attentionV3S = ({ D, DH, CH = 96, staged = true, noSG = false }) => {
  const R4 = (3 * D) / 4, D4 = D / 4, H4 = DH / 4, per = H4 / 4;
  if (noSG && CH * H4 < 128) throw new Error('attentionV3S noSG: K tile smaller than the workgroup');
  let outs = '';
  for (let i = 0; i < per; i++) outs += `  o[row * ${D4}u + h * ${H4}u + part * ${per}u + ${i}u] = acc[part * ${per}u + ${i}u] * inv;\n`;
  const { cmRed, endRed, enable } = laneReductions(noSG, H4);
  return /* wgsl */ `
${enable}
@group(0) @binding(10) var<storage, read> rowSeq: array<u32>;
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;  // [M][${R4}]
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>;  // [M][${D4}]
var<workgroup> Ks: array<vec4f, ${CH * H4}>;
var<workgroup> Vs: array<vec4f, ${CH * H4}>;
var<workgroup> Kq: array<u32, ${CH}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let r0 = wg.x * 32u; let sA = seqs[rowSeq[r0]]; let sB = seqs[rowSeq[r0 + 31u]];
  let s0 = sA.x; let L = sB.x + sB.y - s0;
  let qi = li / 4u; let part = li % 4u; let row = r0 + qi; let bq = rowSeq[row];
  var q: array<vec4f, ${H4}>;
  for (var c = 0u; c < ${H4}u; c++) { q[c] = qkv[row * ${R4}u + h * ${H4}u + c] * ${(1 / Math.sqrt(DH)).toPrecision(17)}; }
  var mx = -3.0e38; var sum = 0.0;
  var acc: array<vec4f, ${H4}>;
  for (var c = 0u; c < ${H4}u; c++) { acc[c] = vec4f(0.0); }
  for (var c0 = 0u; c0 < L; c0 += ${CH}u) {
    let cl = min(${CH}u, L - c0); let kp = cl / 4u;
    workgroupBarrier();
    for (var e = li; e < cl * ${H4}u; e += 128u) {
      let j = c0 + e / ${H4}u; let c = e % ${H4}u; let r = (s0 + j) * ${R4}u + h * ${H4}u + c;
      Ks[e] = qkv[r + ${D4}u]; Vs[e] = qkv[r + ${2 * D4}u];
    }
    ${staged ? `for (var e = li; e < cl; e += 128u) { let kr = s0 + c0 + e; Kq[e] = select(0xffffffffu, rowSeq[kr], mask[kr] != 0u); }` : `_ = Kq[0];`}
    workgroupBarrier();
    var s: array<f32, ${CH / 4}>;
    var cm = -3.0e38;
    for (var jj = 0u; jj < kp; jj++) {
      let j = part * kp + jj;
      var d = 0.0;
      for (var c = 0u; c < ${H4}u; c++) { d += dot(q[c], Ks[j * ${H4}u + c]); }
      ${staged ? 'if (Kq[j] != bq) { d = -3.0e38; }' : 'if (mask[s0 + c0 + j] == 0u || rowSeq[s0 + c0 + j] != bq) { d = -3.0e38; }'}
      s[jj] = d; cm = max(cm, d);
    }
    ${cmRed}
    let mn = max(mx, cm);
    var scale = 0.0; if (mx > -1.0e38) { scale = exp(mx - mn); }
    sum *= scale;
    for (var c = 0u; c < ${H4}u; c++) { acc[c] *= scale; }
    mx = mn;
    for (var jj = 0u; jj < kp; jj++) {
      var e = 0.0; if (s[jj] > -1.0e38) { e = exp(s[jj] - mx); }
      sum += e;
      let j = part * kp + jj;
      for (var c = 0u; c < ${H4}u; c++) { acc[c] += e * Vs[j * ${H4}u + c]; }
    }
  }
  ${endRed}
  let inv = select(0.0, 1.0 / sum, sum > 0.0);
${outs}}`;
};

// E811 (run 153): materialised attention, three kernels per layer (the NVIDIA path; Apple keeps attentionV3S). S[b][h] is
// Lb × Lb f32 (row stride Lb) at float offset sOff[b] + h·Lb² (sOff[b] = H · Σ_{b'<b} Lb'²). Keys are confined to the
// pair (no rowSeq test needed); masked keys → −3e38. Scores use v3s's arithmetic (q pre-scaled, d += dot(q[c], k[c]) over
// c in order); the softmax is global (max, 1/Σexp) instead of online, and P is normalised before PV → not bitwise vs v3s;
// gated.
// K1 attMatQK: dispatch (⌈maxL/64⌉, ⌈maxL/64⌉, B·H), 256 threads, 4×4 scores per thread (rows ty + 16r, cols tx + 16c).
export const attMatQK = ({ D, DH }) => {
  const R4 = (3 * D) / 4, D4 = D / 4, H4 = DH / 4, H = D / DH, P = H4 + 1;
  let inner = '', wr = '';
  for (let c = 0; c < 4; c++) inner += `      let k${c} = Ks[(tx + ${16 * c}u) * ${P}u + c];\n`;
  for (let r = 0; r < 4; r++) { inner += `      { let qq = Qs[(ty + ${16 * r}u) * ${P}u + c];`; for (let c = 0; c < 4; c++) inner += ` a${r}${c} += dot(qq, k${c});`; inner += ' }\n'; }
  let decl = ''; for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) decl += `var a${r}${c} = 0.0; `;
  for (let r = 0; r < 4; r++) { wr += `  { let i = i0 + ty + ${16 * r}u; if (i < L) {\n`; for (let c = 0; c < 4; c++) wr += `    { let j = j0 + tx + ${16 * c}u; if (j < L) { var d = a${r}${c}; if (mask[s0 + j] == 0u) { d = -3.0e38; } S[base + i * L + j] = d; } }\n`; wr += '  } }\n'; }
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;  // [M][${R4}]
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(12) var<storage, read> sOff: array<u32>;
var<workgroup> Qs: array<vec4f, ${64 * P}>;
var<workgroup> Ks: array<vec4f, ${64 * P}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.z / ${H}u; let h = wg.z % ${H}u; let sq = seqs[b]; let s0 = sq.x; let L = sq.y;
  let i0 = wg.y * 64u; let j0 = wg.x * 64u;
  if (i0 >= L || j0 >= L) { return; }
  for (var e = li; e < ${64 * H4}u; e += 256u) {
    let r = e / ${H4}u; let c = e % ${H4}u;
    var qv = vec4f(0.0); var kv = vec4f(0.0);
    if (i0 + r < L) { qv = qkv[(s0 + i0 + r) * ${R4}u + h * ${H4}u + c] * ${(1 / Math.sqrt(DH)).toPrecision(17)}; }
    if (j0 + r < L) { kv = qkv[(s0 + j0 + r) * ${R4}u + ${D4}u + h * ${H4}u + c]; }
    Qs[r * ${P}u + c] = qv; Ks[r * ${P}u + c] = kv;
  }
  workgroupBarrier();
  let tx = li % 16u; let ty = li / 16u;
  ${decl}
  for (var c = 0u; c < ${H4}u; c++) {
${inner}  }
  let base = sOff[b] + h * L * L;
${wr}}`;
};
// K2 attMatSt: per (packed real row r, head h): st[r·H + h] = (max_j S, 1 / Σ_j exp(S − max)). Dispatch (realRows, H).
export const attMatSt = ({ D, DH, WG = 128 }) => {
  const H = D / DH;
  return /* wgsl */ `
@group(0) @binding(2) var<storage, read> S: array<f32>;
@group(0) @binding(3) var<storage, read_write> st: array<vec2f>;
@group(0) @binding(10) var<storage, read> rowSeq: array<u32>;
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(12) var<storage, read> sOff: array<u32>;
var<workgroup> red: array<f32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x; let h = wg.y; let b = rowSeq[r]; let sq = seqs[b]; let i = r - sq.x; let L = sq.y;
  let base = sOff[b] + h * L * L + i * L;
  var m = -3.0e38;
  for (var j = li; j < L; j += ${WG}u) { m = max(m, S[base + j]); }
  red[li] = m; workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  let M = red[0]; workgroupBarrier();
  var z = 0.0;
  for (var j = li; j < L; j += ${WG}u) { let s = S[base + j]; if (s > -1.0e38) { z += exp(s - M); } }
  red[li] = z; workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li == 0u) { st[r * ${H}u + h] = vec2f(M, select(0.0, 1.0 / red[0], red[0] > 0.0)); }
}`;
};
// K3 attMatPV: o[row][h·DH ..] = Σ_j p_ij V_j, p = exp(s − m)·inv staged in workgroup memory. Dispatch (⌈maxL/64⌉, B·H),
// 128 threads: tx = li % H4 → one vec4 of the head's output columns, ty = li / H4 → rows ty + 16r (r < 4).
export const attMatPV = ({ D, DH }) => {
  const R4 = (3 * D) / 4, D4 = D / 4, H4 = DH / 4, H = D / DH, NT = 16 * H4, JC = 32, PS = JC + 1;
  if (NT !== 128) throw new Error('attMatPV assumes DH 32');
  let acc = '', wr = '';
  for (let r = 0; r < 4; r++) { acc += `      a${r} += Ps[(ty + ${16 * r}u) * ${PS}u + j] * v;\n`; wr += `  { let i = i0 + ty + ${16 * r}u; if (i < L) { o[(s0 + i) * ${D4}u + h * ${H4}u + tx] = a${r}; } }\n`; }
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@group(0) @binding(3) var<storage, read> st: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;  // [M][${D4}]
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(12) var<storage, read> sOff: array<u32>;
var<workgroup> Ps: array<f32, ${64 * PS}>;
var<workgroup> Vs: array<vec4f, ${JC * H4}>;
var<workgroup> stS: array<vec2f, 64>;
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.y / ${H}u; let h = wg.y % ${H}u; let sq = seqs[b]; let s0 = sq.x; let L = sq.y; let i0 = wg.x * 64u;
  if (i0 >= L) { return; }
  if (li < 64u) { var t = vec2f(0.0); if (i0 + li < L) { t = st[(s0 + i0 + li) * ${H}u + h]; } stS[li] = t; }
  let tx = li % ${H4}u; let ty = li / ${H4}u; let base = sOff[b] + h * L * L;
  var a0 = vec4f(0.0); var a1 = vec4f(0.0); var a2 = vec4f(0.0); var a3 = vec4f(0.0);
  for (var j0 = 0u; j0 < L; j0 += ${JC}u) {
    workgroupBarrier();
    for (var e = li; e < ${64 * JC}u; e += ${NT}u) {
      let r = e / ${JC}u; let j = e % ${JC}u; var p = 0.0;
      if (i0 + r < L && j0 + j < L) { let s = S[base + (i0 + r) * L + j0 + j]; let t = stS[r]; if (s > -1.0e38) { p = exp(s - t.x) * t.y; } }
      Ps[r * ${PS}u + j] = p;
    }
    for (var e = li; e < ${JC * H4}u; e += ${NT}u) {
      let j = e / ${H4}u; let c = e % ${H4}u; var v = vec4f(0.0);
      if (j0 + j < L) { v = qkv[(s0 + j0 + j) * ${R4}u + ${2 * D4}u + h * ${H4}u + c]; }
      Vs[e] = v;
    }
    workgroupBarrier();
    for (var j = 0u; j < ${JC}u; j++) {
      let v = Vs[j * ${H4}u + tx];
${acc}    }
  }
${wr}}`;
};

// E502 (M2, CLS-only last layer). gatherCLS: xc[b] = x[seqs[b].x] (B rows, compact). Dispatch (B), D/4 threads.
export const gatherCLS = (D) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> Xc: array<vec4f>;
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x; Xc[b * ${D / 4}u + li] = X[seqs[b].x * ${D / 4}u + li];
}`;
// attCLS: attention for the CLS query of each sequence only, keys = that sequence's unmasked rows (same q scale and
// softmax as attention(); a different summation order → gate). WG = (sequence b, head h), DH threads: thread t takes keys
// t, t + DH, … for the scores (dot over DH), then thread d sums p_j · V[j][d]. Writes ctxc[b][h·DH + d]. Dispatch (B, H).
export const attCLS = ({ D, DH, maxL = 512 }) => {
  const R4 = (3 * D) / 4, H4 = DH / 4;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;   // [M][${R4}]
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> ctxc: array<f32>; // [B][${D}]
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
var<workgroup> sc: array<f32, ${maxL}>;
var<workgroup> red: array<f32, ${DH}>;
var<workgroup> qv: array<vec4f, ${H4}>;
@compute @workgroup_size(${DH})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x; let h = wg.y; let s0 = seqs[b].x; let L = seqs[b].y;
  if (li < ${H4}u) { qv[li] = qkv[s0 * ${R4}u + h * ${H4}u + li] * ${(1 / Math.sqrt(DH)).toPrecision(17)}; }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < L; j += ${DH}u) {
    var d = 0.0;
    for (var c = 0u; c < ${H4}u; c++) { d += dot(qv[c], qkv[(s0 + j) * ${R4}u + ${D / 4}u + h * ${H4}u + c]); }
    if (mask[s0 + j] == 0u) { d = -3.0e38; }
    sc[j] = d; mx = max(mx, d);
  }
  red[li] = mx; workgroupBarrier();
  for (var s = ${DH / 2}u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier();
  var z = 0.0;
  for (var j = li; j < L; j += ${DH}u) { var e = 0.0; if (sc[j] > -1.0e38) { e = exp(sc[j] - m); } sc[j] = e; z += e; }
  red[li] = z; workgroupBarrier();
  for (var s = ${DH / 2}u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  // output dim li: Σ_j p_j · V[j][h·DH + li] (V as scalars: vec4 index (h·DH + li) / 4, lane li % 4)
  var o = 0.0; let vc = ${2 * (D / 4)}u + h * ${H4}u + li / 4u; let lane = li % 4u;
  for (var j = 0u; j < L; j++) { let v = qkv[(s0 + j) * ${R4}u + vc]; o += sc[j] * v[lane]; }
  ctxc[b * ${D}u + h * ${DH}u + li] = o * inv;
}`;
};

// tr = true: W_p stored [out][in] (torch Linear / ONNX Gemm transB = 1); false: [in][out]. compact: X row b (else the
// CLS row seqs[b].x). Dispatch (B).
export const ceHead = (D, tr, compact = false) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<f32>;      // [M][D]
@group(0) @binding(1) var<storage, read> Wp: array<f32>;     // [D][D]
@group(0) @binding(2) var<storage, read> bp: array<f32>;     // [D]
@group(0) @binding(3) var<storage, read> wc: array<f32>;     // [D]
@group(0) @binding(4) var<storage, read> bc: array<f32>;     // [1] (+ padding)
@group(0) @binding(5) var<storage, read_write> score: array<f32>;  // [B]
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
var<workgroup> xs: array<f32, ${D}>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x; let r = ${compact ? 'b; _ = seqs[0]' : 'seqs[b].x'};
  for (var i = li; i < ${D}u; i += 128u) { xs[i] = X[r * ${D}u + i]; }
  workgroupBarrier();
  var acc = 0.0;
  for (var j = li; j < ${D}u; j += 128u) {
    var s = bp[j];
    for (var i = 0u; i < ${D}u; i++) { s += xs[i] * Wp[${tr ? `j * ${D}u + i` : `i * ${D}u + j`}]; }
    acc += tanh(s) * wc[j];
  }
  red[li] = acc;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  if (li == 0u) { score[b] = red[0] + bc[0]; }
}`;
