// gen_kernels.js — Kokoro generator kernels (WGSL generators). Activation layout: time-major [rows, C] with the data at
// SPDX-License-Identifier: MIT
// rows OFF .. OFF+T−1; rows < OFF and ≥ OFF+T are zero (conv "same" padding). Buffer rows = OFF + Mp + OFF + 64,
// Mp = ceil(T / 64) · 64. OFF ≥ max conv padding ((k−1)/2 · d ≤ 25).
// Switches (run 8, E035): st = activation storage 'f32' | 'f16'; wt = conv weight storage 'f32' | 'f16';
// math = conv arithmetic 'f32' | 'h16' (f16 fma into f16 partials flushed to f32 every 32 k, as pk-gemm-r9 / kok-conv-r1).
// Statistics, normalisation, Snake, bias and residual are always computed in f32.
export const OFF = 32;
export const rowsFor = (T) => OFF + Math.ceil(T / 64) * 64 + OFF + 192; // +192: Winograd pair rows read ≤ 2·Mpair + k
const V = (t) => (t === 'f16' ? 'vec4<f16>' : 'vec4f');
const needF16 = (...ts) => (ts.some((t) => t === 'f16' || t === 'h16') ? 'enable f16;\n' : '');
// run 14 (E075): generator memo. With MEMO.on, each WGSL generator returns the SAME result object / string for the same
// scalar arguments (no generator takes T), so pipelines (keyed by code) are unchanged → bitwise by construction.
export const MEMO = { on: false, hits: 0, miss: 0, ms: 0 };
export const memo = (f) => { const c = new Map(); return (...a) => { if (!MEMO.on) return f(...a);
  const k = JSON.stringify(a); let v = c.get(k); if (v === undefined) { v = f(...a); c.set(k, v); MEMO.miss++; } else MEMO.hits++; return v; }; };

// AdaIN stats, pass 1: per-chunk shifted sums. Workgroup = 32 channel-quads × 8 time lanes; chunk = 256 rows.
export const statsPartial = memo(statsPartial_);
function statsPartial_(C, st = 'f32') {
  const Q = C / 4;
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, nChunks: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read_write> part: array<vec4f>;
@group(0) @binding(2) var<uniform> prm: P;
var<workgroup> s1: array<vec4f, 256>; var<workgroup> s2: array<vec4f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ql = li % 32u; let lane = li / 32u; let q = wg.y * 32u + ql; let chunk = wg.x;
  var a = vec4f(0.0); var b = vec4f(0.0);
  if (q < ${Q}u) {
    let sh = vec4f(X[${OFF}u * ${Q}u + q]);
    for (var r = lane; r < 256u; r += 8u) {
      let t = chunk * 256u + r;
      if (t < prm.T) { let v = vec4f(X[(${OFF}u + t) * ${Q}u + q]) - sh; a += v; b += v * v; }
    }
  }
  s1[li] = a; s2[li] = b; workgroupBarrier();
  for (var st = 4u; st > 0u; st >>= 1u) { if (lane < st) { s1[li] += s1[li + st * 32u]; s2[li] += s2[li + st * 32u]; } workgroupBarrier(); }
  if (lane == 0u && q < ${Q}u) { part[(chunk * 2u) * ${Q}u + q] = s1[li]; part[(chunk * 2u + 1u) * ${Q}u + q] = s2[li]; }
}`;
}
// AdaIN stats, pass 2: per channel A = (1+γ) / sqrt(var + eps), B = β − mean · A  (InstanceNorm1d eps 1e-5, biased var).
export const statsFinal = memo(statsFinal_);
function statsFinal_(C, st = 'f32') {
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, nChunks: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> X: array<${st}>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read> G1: array<f32>;
@group(0) @binding(3) var<storage, read> BETA: array<f32>;
@group(0) @binding(4) var<storage, read_write> AB: array<f32>;
@group(0) @binding(5) var<uniform> prm: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x; if (c >= ${C}u) { return; }
  var a = 0.0; var b = 0.0;
  for (var k = 0u; k < prm.nChunks; k++) { a += part[(k * 2u) * ${C}u + c]; b += part[(k * 2u + 1u) * ${C}u + c]; }
  let n = f32(prm.T); let m1 = a / n; let v = max(b / n - m1 * m1, 0.0);
  let mean = f32(X[${OFF}u * ${C}u + c]) + m1;
  let A = G1[c] / sqrt(v + 1e-5);
  AB[c] = A; AB[${C}u + c] = BETA[c] - mean * A;
}`;
}
// normalise + Snake: z = y + sin(α y)² / α, y = A x + B, for t < T; zero for T ≤ t < Mp + OFF (right padding).
export const normSnake = memo(normSnake_);
function normSnake_(C, st = 'f32') {
  const Q = C / 4;
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, rowsOut: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> AB: array<vec4f>;
@group(0) @binding(2) var<storage, read> AL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(4) var<uniform> prm: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let t = i / ${Q}u; let q = i % ${Q}u;
  if (t >= prm.rowsOut) { return; }
  var z = vec4f(0.0);
  if (t < prm.T) {
    let y = AB[q] * vec4f(X[(${OFF}u + t) * ${Q}u + q]) + AB[${Q}u + q];
    let al = AL[q]; let s = sin(al * y);
    z = y + s * s / al;
  }
  Y[(${OFF}u + t) * ${Q}u + q] = ${V(st)}(z);
}`;
}
// conv1d as implicit GEMM (kok-conv-r1 tile: 64×64, BK 32, 128 threads, r4×8, ku 4) + bias + optional residual.
// Y[OFF + t, co] = bias[co] + Σ_tap Σ_c X[OFF − P + t + tap·d, c] · W[tap·Cin + c, co] (+ R[OFF + t, co]).
// SX = input stride (output t reads X[t·SX + tap·D − P]); PX overrides the padding P (needed for even k).
export const conv = memo(conv_);
// run 15 (E081): TMH (64 default; 32 / 16 = same per-output fma order, fewer rows per WG) and mbase (row base from a
// uniform vec4u bound after Y / R: m0 = MB.x + wg.y · TMH) — for the tail tile of row-independent GEMMs.
function conv_({ CIN, COUT, KS, D, residual, st = 'f32', wt = 'f32', math = 'f32', flush = 32, ost, SX = 1, PX, TMH = 64, mbase = false, TNW = 64 }) {
  ost = ost || st; // run 15 (E092): TNW 32 (RN 4) for narrow outputs (conv_post 22 → 32 cols); same per-output fma order
  const RM = 4, RN = TNW === 32 ? 4 : 8, BK = 32, ku = 4;
  if (![32, 64].includes(TNW)) throw new Error('conv TNW');
  if (![16, 32, 64].includes(TMH)) throw new Error('conv TMH');
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4, P = PX !== undefined ? PX : ((KS - 1) / 2) * D;
  if (CIN % BK || COUT % TNW || !Number.isInteger(P) || P > OFF) throw new Error('conv shape');
  const h = math === 'h16', AT = h ? 'vec4<f16>' : 'vec4f', WV = V(wt);
  let s0 = `    let tap = k0 / ${CIN}u; let c0 = k0 % ${CIN}u; let cq = c0 / 4u + li % ${BK / 4}u;\n`;
  for (let j = 0; j < 4; j++) s0 += SX === 1
    ? `    let xr${j} = ${AT}(X[(m0 + (li / ${BK / 4}u) * 4u + ${j}u + tap * ${D}u + ${OFF - P}u) * ${CIN / 4}u + cq]);\n`
    : `    let xr${j} = ${AT}(X[((m0 + (li / ${BK / 4}u) * 4u + ${j}u) * ${SX}u + tap * ${D}u + ${OFF - P}u) * ${CIN / 4}u + cq]);\n`;
  for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `    let wb${i} = W[((k0 + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
  s0 += `    { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
      As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
      As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
  for (let i = 0; i < NB; i++) s0 += `    Bs[li + ${i * threads}u] = wb${i};\n`;
  let decl = ''; for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) { decl += `  var acc${i}_${c} = vec4f(0.0);\n`; if (h) decl += `  var hc${i}_${c} = vec4<f16>(0.0);\n`; }
  let body = '';
  for (let u = 0; u < ku; u++) {
    for (let q = 0; q < RM / 4; q++) body += `      let a${u}_${q} = As[(kk + ${u}u) * ${TMH / 4}u + ty * ${RM / 4}u + ${q}u];\n`;
    for (let c = 0; c < CG; c++) body += `      let b${u}_${c} = ${h ? 'vec4<f16>' : 'vec4f'}(Bs[(kk + ${u}u) * ${TNW / 4}u + tx + ${c * TX}u]);\n`;
    for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) body += h
      ? `      hc${i}_${c} = fma(vec4<f16>(a${u}_${i >> 2}[${i & 3}]), b${u}_${c}, hc${i}_${c});\n`
      : `      acc${i}_${c} = fma(vec4f(a${u}_${i >> 2}[${i & 3}]), b${u}_${c}, acc${i}_${c});\n`;
  }
  let flushCode = ''; if (h) for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) flushCode += `        acc${i}_${c} += vec4f(hc${i}_${c}); hc${i}_${c} = vec4<f16>(0.0);\n`;
  const inner = h ? `    for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}      if ((kk + ${ku}u) % ${flush}u == 0u) {
${flushCode}      }
    }` : `    for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}    }`;
  let out = '';
  for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) {
    const yi = `(${OFF}u + m0 + ty * ${RM}u + ${i}u) * ${COUT / 4}u + n0 / 4u + tx + ${c * TX}u`;
    out += `  { let o = ${yi}; Y[o] = ${V(ost)}(acc${i}_${c} + BIAS[n0 / 4u + tx + ${c * TX}u]${residual ? ' + vec4f(R[o])' : ''}); }\n`;
  }
  return { TMH, TNW, threads, code: /* wgsl */ `${needF16(st, wt, math, ost)}
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(ost)}>;
${residual ? `@group(0) @binding(4) var<storage, read> R: array<${V(st)}>;` : ''}
${mbase ? `@group(0) @binding(${residual ? 5 : 4}) var<uniform> MB: vec4u;` : ''}
var<workgroup> As: array<${AT}, ${(BK * TMH) / 4}>;
var<workgroup> Bs: array<${WV}, ${(BK * TNW) / 4}>;
@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = ${mbase ? 'MB.x + ' : ''}wg.y * ${TMH}u; let n0 = wg.x * ${TNW}u;
  let tx = li % ${TX}u; let ty = li / ${TX}u;
${decl}  for (var k0 = 0u; k0 < ${KS * CIN}u; k0 += ${BK}u) {
${s0}    workgroupBarrier();
${inner}
    workgroupBarrier();
  }
${out}}` };
}
// ---- Winograd (E037, d = 1): output pairs (2p, 2p+1); point GEMM M_i[p, co] = Σ_terms Σ_c V_term[p, c] · U_term[c, co],
// V_term = Σ_j coef_j · X[OFF − P + 2p + off_j, c] (formed in f32, one convert), U_term packed [(term, cin), cout].
// y0 = M0 + M1 + M2, y1 = M1 − M2 − M3 (combine pass, + bias + residual, f32).
// Groups: F(2,3) at tap offset o → terms per point i: V0 = d0 − d2 / U g0; V1 = d1 + d2 / (g0+g1+g2)/2;
// V2 = d2 − d1 / (g0−g1+g2)/2; V3 = d1 − d3 / g2 (d_j = x[2p + o + j]). F(2,2) (taps o, o+1): M0 (x0 − x1)·g0,
// M1 x1·(g0+g1), M3 (x1 − x2)·g1. Single tap: M0 x0·g, M3 (−x1)·g.
export const winoPlan = memo(winoPlan_);
function winoPlan_(KS) {
  const pts = [[], [], [], []]; let o = 0;
  while (KS - o >= 3) {
    pts[0].push({ rows: [[o, 1], [o + 2, -1]], u: [[o, 1]] });
    pts[1].push({ rows: [[o + 1, 1], [o + 2, 1]], u: [[o, 0.5], [o + 1, 0.5], [o + 2, 0.5]] });
    pts[2].push({ rows: [[o + 2, 1], [o + 1, -1]], u: [[o, 0.5], [o + 1, -0.5], [o + 2, 0.5]] });
    pts[3].push({ rows: [[o + 1, 1], [o + 3, -1]], u: [[o + 2, 1]] });
    o += 3;
  }
  if (KS - o === 2) {
    pts[0].push({ rows: [[o, 1], [o + 1, -1]], u: [[o, 1]] });
    pts[1].push({ rows: [[o + 1, 1]], u: [[o, 1], [o + 1, 1]] });
    pts[3].push({ rows: [[o + 1, 1], [o + 2, -1]], u: [[o + 1, 1]] });
  } else if (KS - o === 1) {
    pts[0].push({ rows: [[o, 1]], u: [[o, 1]] });
    pts[3].push({ rows: [[o + 1, -1]], u: [[o, 1]] });
  }
  return pts;
}
// U for one point: [(term, cin), cout] from ONNX W [Cout, Cin, k] (f32 arithmetic, then stored as wt)
export function packWinoU(W, Cout, Cin, k, terms, wt = 'f16') {
  const o = wt === 'f16' ? new Float16Array(terms.length * Cin * Cout) : new Float32Array(terms.length * Cin * Cout);
  terms.forEach((tm, ti) => { for (let co = 0; co < Cout; co++) for (let c = 0; c < Cin; c++) { let s = 0; for (const [tap, cf] of tm.u) s += cf * W[(co * Cin + c) * k + tap]; o[(ti * Cin + c) * Cout + co] = s; } });
  return o;
}
export const winoPoint = memo(winoPoint_);
function winoPoint_({ CIN, COUT, KS, terms, st = 'f16', wt = 'f16', math = 'h16', flush = 32 }) {
  const TMH = 64, TNW = 64, RM = 4, RN = 8, BK = 32, ku = 4;
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4, P = (KS - 1) / 2;
  const h = math === 'h16', AT = h ? 'vec4<f16>' : 'vec4f', WV = V(wt);
  let decl = ''; for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) { decl += `  var acc${i}_${c} = vec4f(0.0);\n`; if (h) decl += `  var hc${i}_${c} = vec4<f16>(0.0);\n`; }
  let body = '';
  for (let u = 0; u < ku; u++) {
    for (let q = 0; q < RM / 4; q++) body += `        let a${u}_${q} = As[(kk + ${u}u) * ${TMH / 4}u + ty * ${RM / 4}u + ${q}u];\n`;
    for (let c = 0; c < CG; c++) body += `        let b${u}_${c} = ${h ? 'vec4<f16>' : 'vec4f'}(Bs[(kk + ${u}u) * ${TNW / 4}u + tx + ${c * TX}u]);\n`;
    for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) body += h
      ? `        hc${i}_${c} = fma(vec4<f16>(a${u}_${i >> 2}[${i & 3}]), b${u}_${c}, hc${i}_${c});\n`
      : `        acc${i}_${c} = fma(vec4f(a${u}_${i >> 2}[${i & 3}]), b${u}_${c}, acc${i}_${c});\n`;
  }
  let flushCode = ''; if (h) for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) flushCode += `          acc${i}_${c} += vec4f(hc${i}_${c}); hc${i}_${c} = vec4<f16>(0.0);\n`;
  const inner = h ? `      for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}        if ((kk + ${ku}u) % ${flush}u == 0u) {
${flushCode}        }
      }` : `      for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}      }`;
  let loops = '';
  terms.forEach((tm, ti) => {
    let s0 = `      let cq = c0 / 4u + li % ${BK / 4}u; let kb = ${ti * CIN}u + c0;\n`;
    for (let j = 0; j < 4; j++) {
      const pr = `(m0 + (li / ${BK / 4}u) * 4u + ${j}u)`;
      const terms_ = tm.rows.map(([off, cf]) => `${cf === 1 ? '' : cf === -1 ? '-' : cf + ' * '}vec4f(X[(${OFF - P + off}u + 2u * ${pr}) * ${CIN / 4}u + cq])`).join(' + ');
      s0 += `      let xr${j} = ${AT}(${terms_});\n`;
    }
    for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `      let wb${i} = W[((kb + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
    s0 += `      { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
        As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
        As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
    for (let i = 0; i < NB; i++) s0 += `      Bs[li + ${i * threads}u] = wb${i};\n`;
    loops += `  for (var c0 = 0u; c0 < ${CIN}u; c0 += ${BK}u) {
${s0}      workgroupBarrier();
${inner}
      workgroupBarrier();
  }\n`;
  });
  let out = '';
  for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) out += `  M[(m0 + ty * ${RM}u + ${i}u) * ${COUT / 4}u + n0 / 4u + tx + ${c * TX}u] = acc${i}_${c};\n`;
  return { TMH, TNW, threads, code: /* wgsl */ `${needF16(st, wt, math)}
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read_write> M: array<vec4f>;
var<workgroup> As: array<${AT}, ${(BK * TMH) / 4}>;
var<workgroup> Bs: array<${WV}, ${(BK * TNW) / 4}>;
@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * ${TMH}u; let n0 = wg.x * ${TNW}u;
  let tx = li % ${TX}u; let ty = li / ${TX}u;
${decl}${loops}${out}}` };
}
// combine: Y[OFF + 2p] = M0 + M1 + M2 + bias (+ R), Y[OFF + 2p + 1] = M1 − M2 − M3 + bias (+ R); M_i = [Mpair, C] f32 each.
export const winoCombine = memo(winoCombine_);
function winoCombine_(C, Mpair, st = 'f16', residual = false) {
  const Q = C / 4, S = Mpair * Q;
  return /* wgsl */ `${needF16(st)}
@group(0) @binding(0) var<storage, read> M: array<vec4f>;
@group(0) @binding(1) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<${V(st)}>;
${residual ? `@group(0) @binding(3) var<storage, read> R: array<${V(st)}>;` : ''}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= ${S}u) { return; }
  let p = i / ${Q}u; let q = i % ${Q}u;
  let m0 = M[i]; let m1 = M[${S}u + i]; let m2 = M[${2 * S}u + i]; let m3 = M[${3 * S}u + i];
  let o0 = (${OFF}u + 2u * p) * ${Q}u + q; let o1 = o0 + ${Q}u;
  Y[o0] = ${V(st)}(m0 + m1 + m2 + BIAS[q]${residual ? ' + vec4f(R[o0])' : ''});
  Y[o1] = ${V(st)}(m1 - m2 - m3 + BIAS[q]${residual ? ' + vec4f(R[o1])' : ''});
}`;
}
// ---- Winograd with in-kernel combine (E038, d = 1): one dispatch, the 4 points run in sequence per workgroup; the
// per-point partials hc (f16 for h16, f32 otherwise) flush every 32 k straight into y0 / y1 with the point's signs
// (p0 → y0, p1 → y0 + y1, p2 → y0 − y1, p3 → −y1). y0 is stored after point 2, so two sets live only for points 1–2.
// U = all points' terms concatenated (packWinoU(W, …, plan.flat())) → one weight binding.
// Dilation D (E041): pair p ↦ t = 2D·⌊p / D⌋ + p mod D; inputs X[t − P + off·D], y0 → row t, y1 → row t + D.
export const winoFused = memo(winoFused_);
function winoFused_({ CIN, COUT, KS, plan, residual, st = 'f16', wt = 'f16', math = 'h16', RN = 8, D = 1 }) {
  const TMH = 64, RM = 4, BK = 32, ku = 4, TNW = RN * 8;
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4, P = ((KS - 1) / 2) * D;
  const h = math === 'h16', AT = h ? 'vec4<f16>' : 'vec4f', HT = h ? 'vec4<f16>' : 'vec4f', WV = V(wt);
  if (CIN % BK || COUT % TNW || !Number.isInteger(NB)) throw new Error('wino shape');
  const ij = []; for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) ij.push([i, c]);
  let body = '';
  for (let u = 0; u < ku; u++) {
    for (let q = 0; q < RM / 4; q++) body += `        let a${u}_${q} = As[(kk + ${u}u) * ${TMH / 4}u + ty * ${RM / 4}u + ${q}u];\n`;
    for (let c = 0; c < CG; c++) body += `        let b${u}_${c} = ${AT}(Bs[(kk + ${u}u) * ${TNW / 4}u + tx + ${c * TX}u]);\n`;
    for (const [i, c] of ij) body += `        hc${i}_${c} = fma(${AT}(a${u}_${i >> 2}[${i & 3}]), b${u}_${c}, hc${i}_${c});\n`;
  }
  const SG = [[1, 0], [1, 1], [1, -1], [0, -1]];
  const flushFor = (pt) => ij.map(([i, c]) => {
    const [s0, s1] = SG[pt], v = `vec4f(hc${i}_${c})`; let s = '';
    if (s0) s += `y0_${i}_${c} += ${v}; `;
    if (s1) s += `y1_${i}_${c} ${s1 > 0 ? '+' : '-'}= ${v}; `;
    return `          ${s}hc${i}_${c} = ${HT}(0.0);\n`;
  }).join('');
  const store = (y, par, bias) => ij.map(([i, c]) => {
    const o = `(${OFF}u + tpair(m0 + ty * ${RM}u + ${i}u) + ${par * D}u) * ${COUT / 4}u + n0 / 4u + tx + ${c * TX}u`;
    return `  { let o = ${o}; Y[o] = ${V(st)}(${y}_${i}_${c} + BIAS[n0 / 4u + tx + ${c * TX}u]${residual ? ' + vec4f(R[o])' : ''}); }\n`;
  }).join('');
  let code = ij.map(([i, c]) => `  var hc${i}_${c} = ${HT}(0.0);\n  var y0_${i}_${c} = vec4f(0.0);\n`).join('');
  let tb = 0;
  plan.forEach((terms, pt) => {
    if (pt === 1) code += ij.map(([i, c]) => `  var y1_${i}_${c} = vec4f(0.0);\n`).join('');
    terms.forEach((tm) => {
      let s0 = `      let cq = c0 / 4u + li % ${BK / 4}u; let kb = ${tb * CIN}u + c0;\n`;
      for (let j = 0; j < 4; j++) {
        const pr = `(m0 + (li / ${BK / 4}u) * 4u + ${j}u)`;
        const tt = tm.rows.map(([off, cf]) => `${cf === 1 ? '' : cf === -1 ? '-' : cf + ' * '}vec4f(X[(${OFF - P + off * D}u + tpair(${pr})) * ${CIN / 4}u + cq])`).join(' + ');
        s0 += `      let xr${j} = ${AT}(${tt});\n`;
      }
      for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `      let wb${i} = W[((kb + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
      s0 += `      { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
        As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
        As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
      for (let i = 0; i < NB; i++) s0 += `      Bs[li + ${i * threads}u] = wb${i};\n`;
      code += `  for (var c0 = 0u; c0 < ${CIN}u; c0 += ${BK}u) {
${s0}      workgroupBarrier();
      for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}      }
${flushFor(pt)}      workgroupBarrier();
  }\n`;
      tb++;
    });
    if (pt === 2) code += store('y0', 0);
  });
  code += store('y1', 1);
  return { TMH, TNW, threads, nTerms: tb, code: /* wgsl */ `${needF16(st, wt, math)}
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(st)}>;
${residual ? `@group(0) @binding(4) var<storage, read> R: array<${V(st)}>;` : ''}
var<workgroup> As: array<${AT}, ${(BK * TMH) / 4}>;
var<workgroup> Bs: array<${WV}, ${(BK * TNW) / 4}>;
fn tpair(p: u32) -> u32 { return ${D === 1 ? '2u * p' : `${2 * D}u * (p / ${D}u) + p % ${D}u`}; }
@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * ${TMH}u; let n0 = wg.x * ${TNW}u;
  let tx = li % ${TX}u; let ty = li / ${TX}u;
${code}}` };
}
export const convF32 = (o) => conv({ ...o, st: 'f32', wt: 'f32', math: 'f32' });
// ---- chain passes (step 4)
// resblock sum: Z = leaky_relu(((A + B) + C) / 3, 0.01) for t < T, 0 for T ≤ t < rowsOut (owns the tail zeroing)
export const sumLeaky = memo(sumLeaky_);
function sumLeaky_(C, st = 'f32', alpha = 0.01, div = 3) {
  const Q = C / 4;
  return /* wgsl */ `${needF16(st)}
struct P { T: u32, rowsOut: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> A: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> B: array<${V(st)}>;
@group(0) @binding(2) var<storage, read> Cc: array<${V(st)}>;
@group(0) @binding(3) var<storage, read_write> Z: array<${V(st)}>;
@group(0) @binding(4) var<uniform> prm: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let t = i / ${Q}u; let q = i % ${Q}u;
  if (t >= prm.rowsOut) { return; }
  let o = (${OFF}u + t) * ${Q}u + q;
  var z = vec4f(0.0);
  if (t < prm.T) { let s = ((vec4f(A[o]) + vec4f(B[o])) + vec4f(Cc[o])) / ${div.toFixed(1)}; z = select(${alpha} * s, s, s >= vec4f(0.0)); }
  Z[o] = ${V(st)}(z);
}`;
}
// iSTFT (n_fft 20, hop 5): S = conv_post output [rows, 64] f32 (ch 0..10 log-mag, 11..21 phase pre-sin);
// CT[j] = Σ_f Σ_c re_c(f) B[c, j − 5f] + im_c(f) B[11 + c, j − 5f]; wave[i] = CT[i + t0] / ws (if ws > thr) · scale.
export const istft = memo(istft_);
function istft_(stride = 64) { // run 15 (E092): row stride of the conv_post output (64 default)
  return /* wgsl */ `
struct P { T: u32, L: u32, t0: u32, a: u32, scale: f32, thr: f32, b: f32, c: f32 };
@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read> BAS: array<f32>;
@group(0) @binding(2) var<storage, read> WS: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(4) var<uniform> prm: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= prm.L) { return; }
  let j = i + prm.t0;
  var f0 = 0u; if (j >= 19u) { f0 = (j - 19u + 4u) / 5u; }
  let f1 = min(j / 5u, prm.T - 1u);
  var acc = 0.0;
  for (var f = f0; f <= f1; f++) {
    let k = j - 5u * f; let base = (${OFF}u + f) * ${stride}u;
    for (var c = 0u; c < 11u; c++) {
      let m = exp(S[base + c]); let ph = sin(S[base + 11u + c]);
      acc += m * cos(ph) * BAS[c * 20u + k] + m * sin(ph) * BAS[(11u + c) * 20u + k];
    }
  }
  // the export's window_sum has only prm.a (= 20) entries: ORT divides only there (Slice clamps), the rest is undivided
  if (j < prm.a) { let w = WS[j]; if (w > prm.thr) { acc = acc / w; } }
  OUT[i] = acc * prm.scale;
}`;
}
// ConvTranspose1d (k = 2·S, pad PT) as S phase GEMMs with 2 taps each, + left reflection pad 1 + optional residual:
// y[o] = b + x[q] · W[:, :, r] + x[q − 1] · W[:, :, r + S], o = S·q + r − PT, r = phase = wg.z, q = m (rows 0..T1).
// Output frame of Add_5-style tensors: row OFF + o + 1; o == 1 also writes row OFF (reflection: out[0] = y[1]).
// W packed per phase: [(r, tap, cin), cout], tap 0 ↔ x[q − 1] (k = r + S), tap 1 ↔ x[q] (k = r).
// reflect = false (ups.0): output row OFF + o, no duplicate row.
export const upsConv = memo(upsConv_);
function upsConv_({ CIN, COUT, S, PT, residual, st = 'f16', wt = 'f16', math = 'h16', flush = 32, reflect = true }) {
  const TMH = 64, TNW = 64, RM = 4, RN = 8, BK = 32, ku = 4, KS = 2;
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4;
  if (CIN % BK || COUT % TNW) throw new Error('ups shape');
  const h = math === 'h16', AT = h ? 'vec4<f16>' : 'vec4f', WV = V(wt);
  let s0 = `    let tap = k0 / ${CIN}u; let c0 = k0 % ${CIN}u; let cq = c0 / 4u + li % ${BK / 4}u;\n`;
  for (let j = 0; j < 4; j++) s0 += `    let xr${j} = ${AT}(X[(m0 + (li / ${BK / 4}u) * 4u + ${j}u + tap + ${OFF - 1}u) * ${CIN / 4}u + cq]);\n`;
  for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `    let wb${i} = W[((wbase + k0 + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
  s0 += `    { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
      As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
      As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
  for (let i = 0; i < NB; i++) s0 += `    Bs[li + ${i * threads}u] = wb${i};\n`;
  let decl = ''; for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) { decl += `  var acc${i}_${c} = vec4f(0.0);\n`; if (h) decl += `  var hc${i}_${c} = vec4<f16>(0.0);\n`; }
  let body = '';
  for (let u = 0; u < ku; u++) {
    body += `      let a${u}_0 = As[(kk + ${u}u) * ${TMH / 4}u + ty];\n`;
    for (let c = 0; c < CG; c++) body += `      let b${u}_${c} = ${AT}(Bs[(kk + ${u}u) * ${TNW / 4}u + tx + ${c * TX}u]);\n`;
    for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) body += h
      ? `      hc${i}_${c} = fma(vec4<f16>(a${u}_0[${i}]), b${u}_${c}, hc${i}_${c});\n`
      : `      acc${i}_${c} = fma(vec4f(a${u}_0[${i}]), b${u}_${c}, acc${i}_${c});\n`;
  }
  let flushCode = ''; if (h) for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) flushCode += `        acc${i}_${c} += vec4f(hc${i}_${c}); hc${i}_${c} = vec4<f16>(0.0);\n`;
  const inner = `    for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {
${body}${h ? `      if ((kk + ${ku}u) % ${flush}u == 0u) {\n${flushCode}      }\n` : ''}    }`;
  let out = '';
  for (let i = 0; i < RM; i++) {
    out += `  { let q = m0 + ty * ${RM}u + ${i}u; let oo = i32(${S}u * q + r) - ${PT};
    if (oo >= 0 && oo < i32(${S}u * prm.T1)) { let o = u32(oo);\n`;
    for (let c = 0; c < CG; c++) {
      const col = `n0 / 4u + tx + ${c * TX}u`;
      out += reflect
        ? `      { let v = acc${i}_${c} + BIAS[${col}]; let yo = (${OFF}u + o + 1u) * ${COUT / 4}u + ${col}; Y[yo] = ${V(st)}(v${residual ? ' + vec4f(R[yo])' : ''});
        if (o == 1u) { let y0 = ${OFF}u * ${COUT / 4}u + ${col}; Y[y0] = ${V(st)}(v${residual ? ' + vec4f(R[y0])' : ''}); } }\n`
        : `      { let v = acc${i}_${c} + BIAS[${col}]; let yo = (${OFF}u + o) * ${COUT / 4}u + ${col}; Y[yo] = ${V(st)}(v${residual ? ' + vec4f(R[yo])' : ''}); }\n`;
    }
    out += `    } }\n`;
  }
  return { TMH, TNW, threads, code: /* wgsl */ `${needF16(st, wt, math)}
struct P { T1: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(4) var<uniform> prm: P;
${residual ? `@group(0) @binding(5) var<storage, read> R: array<${V(st)}>;` : ''}
var<workgroup> As: array<${AT}, ${(BK * TMH) / 4}>;
var<workgroup> Bs: array<${WV}, ${(BK * TNW) / 4}>;
@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * ${TMH}u; let n0 = wg.x * ${TNW}u; let r = wg.z; let wbase = r * ${KS * CIN}u;
  let tx = li % ${TX}u; let ty = li / ${TX}u;
${decl}  for (var k0 = 0u; k0 < ${KS * CIN}u; k0 += ${BK}u) {
${s0}    workgroupBarrier();
${inner}
    workgroupBarrier();
  }
${out}}` };
}
// pack ONNX ConvTranspose weight [Cin, Cout, 2S] → [(r, tap, cin), cout]: tap 0 = W[:, :, r + S], tap 1 = W[:, :, r]
export function packUpsW(W, Cin, Cout, S, wt = 'f16') {
  const K = 2 * S, o = wt === 'f16' ? new Float16Array(S * 2 * Cin * Cout) : new Float32Array(S * 2 * Cin * Cout);
  for (let r = 0; r < S; r++) for (let tap = 0; tap < 2; tap++) { const k = tap === 0 ? r + S : r;
    for (let c = 0; c < Cin; c++) for (let co = 0; co < Cout; co++) o[((r * 2 + tap) * Cin + c) * Cout + co] = W[(c * Cout + co) * K + k]; }
  return o;
}
// pack ONNX conv weight [Cout, Cin, k] → [(tap, cinP), CoutP] with zero rows / columns for c ≥ Cin, co ≥ Cout
export function packConvWP(W, Cout, Cin, k, CinP, CoutP, wt = 'f32') {
  const o = wt === 'f16' ? new Float16Array(k * CinP * CoutP) : new Float32Array(k * CinP * CoutP);
  for (let co = 0; co < Cout; co++) for (let c = 0; c < Cin; c++) for (let t = 0; t < k; t++) o[(t * CinP + c) * CoutP + co] = W[(co * Cin + c) * k + t];
  return o;
}
// pack ONNX conv weight [Cout, Cin, k] → [(tap, cin), CoutP] with zero columns for co ≥ Cout
export function packConvWPad(W, Cout, Cin, k, CoutP, wt = 'f32') {
  const o = wt === 'f16' ? new Float16Array(k * Cin * CoutP) : new Float32Array(k * Cin * CoutP);
  for (let co = 0; co < Cout; co++) for (let c = 0; c < Cin; c++) for (let t = 0; t < k; t++) o[(t * Cin + c) * CoutP + co] = W[(co * Cin + c) * k + t];
  return o;
}
// pack ONNX conv weight [Cout, Cin, k] → [(tap, cin), cout] (Float32Array or Float16Array)
export function packConvW(W, Cout, Cin, k, wt = 'f32') {
  const o = wt === 'f16' ? new Float16Array(k * Cin * Cout) : new Float32Array(k * Cin * Cout);
  for (let co = 0; co < Cout; co++) for (let c = 0; c < Cin; c++) for (let t = 0; t < k; t++) o[(t * Cin + c) * Cout + co] = W[(co * Cin + c) * k + t];
  return o;
}
