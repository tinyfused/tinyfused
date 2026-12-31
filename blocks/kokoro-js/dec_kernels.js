// dec_kernels.js — Kokoro decoder (AdainResBlk1d: encode, decode.0–3) kernels. Same activation layout as gen_kernels.js
// SPDX-License-Identifier: MIT
// (time-major [rows, C], data at rows OFF .. OFF+T−1). Channels padded to a multiple of 32 (514 → 544, 1090 → 1120);
// padded channels carry zeros (γ = β = 0 → AdaIN output 0; zero weight rows / columns).
// Block (from the ONNX graph, run 10): out = (conv2(lrelu0.2(AdaIN2(conv1(pool(lrelu0.2(AdaIN1(x))))))) + conv1x1(up(x))) / √2
// pool = depthwise ConvTranspose k3 s2 p1 op1 (decode.3 only), up = nearest ×2 (decode.3 only), conv1x1 without bias.
import { OFF, memo } from './gen_kernels.js'; // memo: run 14 (E075), see gen_kernels.js
const V = (t) => (t === 'f16' ? 'vec4<f16>' : 'vec4f');
const needF16 = (...ts) => (ts.some((t) => t === 'f16' || t === 'h16') ? 'enable f16;\n' : '');

// AdaIN normalise + LeakyReLU: z = lrelu(A x + B, slope) for t < T; zero for T ≤ t < rowsOut.
export const normLeaky = memo(normLeaky_);
function normLeaky_(C, st = 'f32', slope = 0.2) {
  const Q = C / 4;
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, rowsOut: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> AB: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(3) var<uniform> prm: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let t = i / ${Q}u; let q = i % ${Q}u;
  if (t >= prm.rowsOut) { return; }
  var z = vec4f(0.0);
  if (t < prm.T) { let y = AB[q] * vec4f(X[(${OFF}u + t) * ${Q}u + q]) + AB[${Q}u + q]; z = select(${slope} * y, y, y >= vec4f(0.0)); }
  Y[(${OFF}u + t) * ${Q}u + q] = ${V(st)}(z);
}`;
}
// leaky pass with tail zeroing (decode.3 output → generator input lr0 = lrelu 0.1)
export const leakyPass = memo(leakyPass_);
function leakyPass_(C, st = 'f32', slope = 0.1) {
  const Q = C / 4;
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, rowsOut: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(2) var<uniform> prm: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let t = i / ${Q}u; let q = i % ${Q}u;
  if (t >= prm.rowsOut) { return; }
  var z = vec4f(0.0); let o = (${OFF}u + t) * ${Q}u + q;
  if (t < prm.T) { let y = vec4f(X[o]); z = select(${slope} * y, y, y >= vec4f(0.0)); }
  Y[o] = ${V(st)}(z);
}`;
}
// depthwise ConvTranspose1d k3 s2 p1 op1 (pool): out[2j] = b + x[j]·w1; out[2j+1] = b + x[j+1]·w0 + x[j]·w2 (x[T] = 0).
// f32 math. W packed [C, 4] (w0, w1, w2, 0) f32, BIAS [C] f32. Rows 2T ≤ o < rowsOut zeroed.
export const dwUp = memo(dwUp_);
function dwUp_(C, st = 'f32') {
  const Q = C / 4;
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, rowsOut: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<vec4f>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(4) var<uniform> prm: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let o = i / ${Q}u; let q = i % ${Q}u;
  if (o >= prm.rowsOut) { return; }
  var z = vec4f(0.0);
  if (o < 2u * prm.T) {
    let c = q * 4u; let w0 = vec4f(W[c].x, W[c + 1u].x, W[c + 2u].x, W[c + 3u].x);
    let w1 = vec4f(W[c].y, W[c + 1u].y, W[c + 2u].y, W[c + 3u].y); let w2 = vec4f(W[c].z, W[c + 1u].z, W[c + 2u].z, W[c + 3u].z);
    let j = o / 2u; let xj = vec4f(X[(${OFF}u + j) * ${Q}u + q]);
    if (o % 2u == 0u) { z = xj * w1 + BIAS[q]; }
    else { var xn = vec4f(0.0); if (j + 1u < prm.T) { xn = vec4f(X[(${OFF}u + j + 1u) * ${Q}u + q]); } z = xn * w0 + xj * w2 + BIAS[q]; }
  }
  Y[(${OFF}u + o) * ${Q}u + q] = ${V(st)}(z);
}`;
}
// put F0c / Nc (FN = [T, 4] f32: F0c, Nc, 0, 0) into channels 1088 / 1089 of a concat buffer (stride CC), t < T.
export const putF0N = memo(putF0N_);
function putF0N_(CC, col, st = 'f32') {
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, rowsOut: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> FN: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(2) var<uniform> prm: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; if (t >= prm.T) { return; }
  Y[(${OFF}u + t) * ${CC / 4}u + ${col / 4}u] = ${V(st)}(FN[t]);
}`;
}
// conv1d implicit GEMM (same tile as gen_kernels.conv) with decoder epilogue options:
// YC = output row stride (channels), YO = output channel offset, RC = residual row stride, RUP = residual row divisor
// (2: residual row = t / 2, the ×2 nearest upsample of a 1×1 shortcut), DIV = divide after the residual add (√2).
// Y[OFF + t, YO + co] = ((Σ + bias) + R[OFF + t / RUP, co]) / DIV
export const convX = memo(convX_);
function convX_({ CIN, COUT, KS, D = 1, residual = false, st = 'f32', wt = 'f32', math = 'f32', flush = 32, ost, YC, YO = 0, RC, RUP = 1, DIV }) {
  ost = ost || st; YC = YC || COUT; RC = RC || COUT;
  const TMH = 64, TNW = 64, RM = 4, RN = 8, BK = 32, ku = 4;
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4, P = ((KS - 1) / 2) * D;
  if (CIN % BK || COUT % TNW || !Number.isInteger(P) || P > OFF || YC % 4 || YO % 4) throw new Error('convX shape');
  const h = math === 'h16', AT = h ? 'vec4<f16>' : 'vec4f', WV = V(wt);
  let s0 = `    let tap = k0 / ${CIN}u; let c0 = k0 % ${CIN}u; let cq = c0 / 4u + li % ${BK / 4}u;\n`;
  for (let j = 0; j < 4; j++) s0 += `    let xr${j} = ${AT}(X[(m0 + (li / ${BK / 4}u) * 4u + ${j}u + tap * ${D}u + ${OFF - P}u) * ${CIN / 4}u + cq]);\n`;
  for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `    let wb${i} = W[((k0 + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
  s0 += `    { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
      As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
      As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
  for (let i = 0; i < NB; i++) s0 += `    Bs[li + ${i * threads}u] = wb${i};\n`;
  let decl = ''; for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) { decl += `  var acc${i}_${c} = vec4f(0.0);\n`; if (h) decl += `  var hc${i}_${c} = vec4<f16>(0.0);\n`; }
  let body = '';
  for (let u = 0; u < ku; u++) {
    body += `      let a${u}_0 = As[(kk + ${u}u) * ${TMH / 4}u + ty];\n`;
    for (let c = 0; c < CG; c++) body += `      let b${u}_${c} = ${h ? 'vec4<f16>' : 'vec4f'}(Bs[(kk + ${u}u) * ${TNW / 4}u + tx + ${c * TX}u]);\n`;
    for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) body += h
      ? `      hc${i}_${c} = fma(vec4<f16>(a${u}_0[${i}]), b${u}_${c}, hc${i}_${c});\n`
      : `      acc${i}_${c} = fma(vec4f(a${u}_0[${i}]), b${u}_${c}, acc${i}_${c});\n`;
  }
  let flushCode = ''; if (h) for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) flushCode += `        acc${i}_${c} += vec4f(hc${i}_${c}); hc${i}_${c} = vec4<f16>(0.0);\n`;
  const inner = `    for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}${h ? `      if ((kk + ${ku}u) % ${flush}u == 0u) {\n${flushCode}      }\n` : ''}    }`;
  let out = '';
  for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) {
    const col = `n0 / 4u + tx + ${c * TX}u`, t = `(m0 + ty * ${RM}u + ${i}u)`;
    let v = `acc${i}_${c} + BIAS[${col}]`;
    if (residual) v = `(${v}) + vec4f(R[(${OFF}u + ${t}${RUP > 1 ? ` / ${RUP}u` : ''}) * ${RC / 4}u + ${col}])`;
    if (DIV) v = `(${v}) / ${DIV}`;
    out += `  Y[(${OFF}u + ${t}) * ${YC / 4}u + ${YO / 4}u + ${col}] = ${V(ost)}(${v});\n`;
  }
  return { TMH, TNW, threads, code: /* wgsl */ `${needF16(st, wt, math, ost)}
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(ost)}>;
${residual ? `@group(0) @binding(4) var<storage, read> R: array<${V(st)}>;` : ''}
var<workgroup> As: array<${AT}, ${(BK * TMH) / 4}>;
var<workgroup> Bs: array<${WV}, ${(BK * TNW) / 4}>;
@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * ${TMH}u; let n0 = wg.x * ${TNW}u;
  let tx = li % ${TX}u; let ty = li / ${TX}u;
${decl}  for (var k0 = 0u; k0 < ${KS * CIN}u; k0 += ${BK}u) {
${s0}    workgroupBarrier();
${inner}
    workgroupBarrier();
  }
${out}}` };
}
