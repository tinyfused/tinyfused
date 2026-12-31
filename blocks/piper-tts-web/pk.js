// pk.js — Piper (VITS medium) decoder kernels, WGSL generators. Derived from web/kok-gen-r1/gen_kernels.js (conv_, MIT,
// ours). Activation layout: time-major [rows, C], data at rows OFF .. OFF+T−1, every other row zero. OFF = 40 ≥ the
// largest Piper padding ((7−1)/2 · 12 = 36). Changes vs Kokoro: (1) `pre` = LeakyReLU slope applied to X on load
// (lrelu(0) = 0, so zero padding stays exact); (2) rows t ≥ T of the output are written as 0 (prm.T), so no separate
// padding pass is needed between convs; (3) up to two residual inputs and an output scale (ResBlock sums / 3).
// SPDX-License-Identifier: MIT
export const OFF = 40;
export const rowsFor = (T) => OFF + Math.ceil(T / 64) * 64 + OFF + 64;
const V = (t) => (t === 'f16' ? 'vec4<f16>' : 'vec4f');
const needF16 = (...ts) => (ts.some((t) => t === 'f16' || t === 'h16') ? 'enable f16;\n' : '');
const lr = (pre, e) => (pre === undefined ? e : `max(${e}, ${e} * ${pre.toFixed(6)})`); // slope < 1 → max(x, a·x) = lrelu

// conv1d as implicit GEMM (tile TMH × TNW, BK 32, r4 × RN) + bias (+ R1 + R2) · scale; Y rows t ≥ T are 0.
// Y[OFF + t, co] = scale · (bias[co] + Σ_tap Σ_c pre(X[OFF − P + t + tap·D, c]) · W[tap·Cin + c, co] + R1 + R2).
// E403 options (defaults = E402 code, unchanged): xs / xo = input row stride / column offset in vec4 units (default
// CIN / 4, 0); gate = WN epilogue: weight columns interleaved per 64-tile ([a 32 | b 32]), the thread's two col-quads
// c0 / c1 are a / b of the same channels → Y = tanh(a) · sigmoid(b), COUT / 2 channels, row stride ys, offset yo (vec4).
function splitKReduce(RM, CG) {
  let red = '  workgroupBarrier();\n  if (half == 1u) {\n';
  for (let i = 0; i < RM; i++) for (let g = 0; g < CG; g++) red += `    As[li * 8u + ${i * CG + g}u] = acc${i}_${g};\n`;
  red += '  }\n  workgroupBarrier();\n  if (half == 1u) { return; }\n';
  for (let i = 0; i < RM; i++) for (let g = 0; g < CG; g++) red += `  acc${i}_${g} += As[li * 8u + ${i * CG + g}u];\n`;
  return red;
}

function validateSplitK(o, TMH, TNW, BK) {
  if (o.math === 'h16' || (o.wt && o.wt !== 'f32') || TMH !== 64 || TNW !== 64) throw new Error('ksplit: f32 64×64 only');
  if (((o.KS * o.CIN) / BK) % 2) throw new Error('ksplit: odd chunk count');
}

export function conv(o) {
  if (!o.ksplit || o.ksplit === 1) return conv1(o);
  // E417 in-workgroup split-K by 2: two thread groups per tile take alternate BK chunks (own As / Bs halves), half 1
  // hands its accumulators to half 0 through As (reused, 1024 vec4 = 64 × 64 f32) and half 0 runs the epilogue.
  const k = conv1({ ...o, ksplit: 1 }); const { threads, TMH, TNW } = k; const BK = 32;
  validateSplitK(o, TMH, TNW, BK);
  const ASZ = (BK * TMH) / 4, BSZ = (BK * TNW) / 4;
  let c = k.code;
  c = c.replace(`var<workgroup> As: array<vec4f, ${ASZ}>;`, `var<workgroup> As: array<vec4f, ${2 * ASZ}>;`);
  c = c.replace(`var<workgroup> Bs: array<vec4f, ${BSZ}>;`, `var<workgroup> Bs: array<vec4f, ${2 * BSZ}>;`);
  c = c.replace(`@compute @workgroup_size(${threads})`, `@compute @workgroup_size(${2 * threads})`);
  c = c.replace('@builtin(local_invocation_index) li: u32) {', `@builtin(local_invocation_index) lid: u32) {\n  let li = lid % ${threads}u; let half = lid / ${threads}u; let ao = half * ${ASZ}u; let bo = half * ${BSZ}u;`);
  c = c.replace(/As\[/g, 'As[ao + ').replace(/Bs\[/g, 'Bs[bo + ');
  // uniform loop counter (barriers inside must stay in uniform control flow)
  c = c.replace(/for \(var k0 = 0u; k0 < (\d+)u; k0 \+= 32u\) \{/, (m, K) => `for (var kc = 0u; kc < ${K / 64}u; kc += 1u) { let k0 = kc * 64u + half * 32u;`);
  const at = c.indexOf('  { let t = m0 + ty * 4u + 0u;');
  if (at < 0) throw new Error('ksplit: epilogue anchor');
  c = c.slice(0, at) + splitKReduce(4, 2) + c.slice(at);
  return { ...k, threads: 2 * threads, code: c };
}
function convLoadTile({ CIN, COUT, D, P, XS, xo, pre, AT, TMH, TNW, BK, threads, NB }) {
  const xoPrefix = xo ? `${xo}u + ` : '';
  let s0 = `    let tap = k0 / ${CIN}u; let c0 = k0 % ${CIN}u; let cq = c0 / 4u + li % ${BK / 4}u;\n`;
  for (let j = 0; j < 4; j++) s0 += `    let xf${j} = vec4f(X[(m0 + (li / ${BK / 4}u) * 4u + ${j}u + tap * ${D}u + ${OFF - P}u) * ${XS}u + ${xoPrefix}cq]); let xr${j} = ${AT}(${lr(pre, `xf${j}`)});\n`;
  for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `    let wb${i} = W[((k0 + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
  s0 += `    { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
      As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
      As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
  for (let i = 0; i < NB; i++) s0 += `    Bs[li + ${i * threads}u] = wb${i};\n`;
  return s0;
}

function accumDecls(RM, CG, h) {
  let decl = '';
  for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++) {
    decl += `  var acc${i}_${c} = vec4f(0.0);\n`;
    if (h) decl += `  var hc${i}_${c} = vec4<f16>(0.0);\n`;
  }
  return decl;
}

function accumUnrollStep(u, { RM, CG, TMH, TNW, TX, AT, h }) {
  let body = `      let a${u}_0 = As[(kk + ${u}u) * ${TMH / 4}u + ty];\n`;
  for (let c = 0; c < CG; c++) body += `      let b${u}_${c} = ${AT}(Bs[(kk + ${u}u) * ${TNW / 4}u + tx + ${c * TX}u]);\n`;
  const lhs = h ? 'hc' : 'acc', cast = h ? 'vec4<f16>' : 'vec4f';
  for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++)
    body += `      ${lhs}${i}_${c} = fma(${cast}(a${u}_0[${i}]), b${u}_${c}, ${lhs}${i}_${c});\n`;
  return body;
}

function accumFlushCode(RM, CG, ku, flush) {
  let flushCode = '';
  for (let i = 0; i < RM; i++) for (let c = 0; c < CG; c++)
    flushCode += `        acc${i}_${c} += vec4f(hc${i}_${c}); hc${i}_${c} = vec4<f16>(0.0);\n`;
  return `      if ((kk + ${ku}u) % ${flush}u == 0u) {\n${flushCode}      }\n`;
}

function convAccumCode(spec) {
  const { RM, CG, BK, ku, h, flush } = spec;
  const decl = accumDecls(RM, CG, h);
  let body = '';
  for (let u = 0; u < ku; u++) body += accumUnrollStep(u, spec);
  const inner = `    for (var kk = 0u; kk < ${BK}u; kk += ${ku}u) {\n${body}${h ? accumFlushCode(RM, CG, ku, flush) : ''}    }`;
  return { decl, inner };
}

function convEpilogue({ RM, CG, TX, COUT, nres, scale, bias, ost, post, gate, ys, yo }) {
  let out = '';
  for (let i = 0; i < RM; i++) {
    out += `  { let t = m0 + ty * ${RM}u + ${i}u; let ok = t < prm.T;\n`;
    if (gate) {
      out += `    { let o = (${OFF}u + t) * ${ys}u + ${yo}u + wg.x * 8u + tx; var v = vec4f(0.0);
      if (ok) { let a = clamp(acc${i}_0 + BIAS[n0 / 4u + tx], vec4f(-15.0), vec4f(15.0)); let b = acc${i}_1 + BIAS[n0 / 4u + tx + 8u];
        v = tanh(a) * (1.0 / (1.0 + exp(-b))); }
      Y[o] = ${V(ost)}(v); }\n  }\n`;
      continue;
    }
    for (let c = 0; c < CG; c++) {
      const col = `n0 / 4u + tx + ${c * TX}u`;
      let v = `acc${i}_${c}${bias ? ` + BIAS[${col}]` : ''}`;
      for (let r = 0; r < nres; r++) v += ` + vec4f(R${r}[o])`;
      if (scale !== 1) v = `(${v}) * ${scale.toPrecision(9)}`;
      if (post) v = post(`(${v})`);
      out += `    { let o = (${OFF}u + t) * ${COUT / 4}u + ${col}; var v = vec4f(0.0); if (ok) { v = ${v}; } Y[o] = ${V(ost)}(v); }\n`;
    }
    out += `  }\n`;
  }
  return out;
}

function validateGateOpts(TNW, nres, post, scale) {
  if (TNW !== 64 || nres || post || scale !== 1) throw new Error('gate opts');
}

function validateConvShape(CIN, COUT, BK, TNW, P, gate, nres, post, scale) {
  if (gate) validateGateOpts(TNW, nres, post, scale);
  if (CIN % BK || COUT % TNW || !Number.isInteger(P) || P > OFF) throw new Error('conv shape');
}

function resolveConvDims({ CIN, COUT, KS, D, nres, scale, st, math, ost, TMH, TNW, post, xs, gate, ys }) {
  const RM = 4, RN = TNW === 32 ? 4 : 8, BK = 32, ku = 4;
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4, P = ((KS - 1) / 2) * D;
  validateConvShape(CIN, COUT, BK, TNW, P, gate, nres, post, scale);
  const h = math === 'h16', defaultYs = gate ? COUT / 8 : COUT / 4;
  return {
    ost: ost || st, XS: xs ?? CIN / 4, ys: ys ?? defaultYs,
    RM, BK, ku, TX, threads, NB, CG, P, h, AT: h ? 'vec4<f16>' : 'vec4f',
  };
}

function conv1(opts) {
  const o = { D: 1, nres: 0, scale: 1, bias: true, st: 'f32', wt: 'f32', math: 'f32', flush: 32, TMH: 64, TNW: 64, xo: 0, gate: false, yo: 0, ...opts };
  const { CIN, COUT, KS, D, nres, scale, pre, bias, st, wt, math, flush, TMH, TNW, post, xo, gate, yo } = o;
  const { ost, XS, ys, RM, BK, ku, TX, threads, NB, CG, P, h, AT } = resolveConvDims(o);
  const WV = V(wt);
  const s0 = convLoadTile({ CIN, COUT, D, P, XS, xo, pre, AT, TMH, TNW, BK, threads, NB });
  const { decl, inner } = convAccumCode({ RM, CG, BK, ku, TMH, TNW, TX, AT, h, flush });
  const out = convEpilogue({ RM, CG, TX, COUT, nres, scale, bias, ost, post, gate, ys, yo });
  let b = 4, rdecl = ''; for (let r = 0; r < nres; r++) rdecl += `@group(0) @binding(${b++}) var<storage, read> R${r}: array<${V(st)}>;\n`;
  return { TMH, TNW, threads, code: /* wgsl */ `${needF16(st, wt, math, ost)}
struct P { T: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(ost)}>;
${rdecl}@group(0) @binding(${b}) var<uniform> prm: P;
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
${out}}`, bindings: { nres, uniform: b } };
}
// ConvTranspose1d with k = 2·S, pad PT, as S phase GEMMs of 2 taps (from Kokoro upsConv_, reflect / residual removed,
// `pre` LReLU on load, TNW 32 option): y[o] = b + pre(x[q])·W[:, :, r] + pre(x[q − 1])·W[:, :, r + S], o = S·q + r − PT,
// r = wg.z. Output row OFF + o for 0 ≤ o < S·prm.T (input frames T); other rows are never written (keep them 0).
// W packed per phase [(r, tap, cin), cout], tap 0 ↔ x[q − 1], tap 1 ↔ x[q]. Dispatch y = ceil((T + 1) / 64).
function upsLoadTile({ CIN, COUT, pre, AT, TMH, TNW, BK, threads, NB }) {
  let s0 = `    let tap = k0 / ${CIN}u; let c0 = k0 % ${CIN}u; let cq = c0 / 4u + li % ${BK / 4}u;\n`;
  for (let j = 0; j < 4; j++) s0 += `    let xf${j} = vec4f(X[(m0 + (li / ${BK / 4}u) * 4u + ${j}u + tap + ${OFF - 1}u) * ${CIN / 4}u + cq]); let xr${j} = ${lr(pre, `xf${j}`)};\n`;
  for (let i = 0; i < NB; i++) { const e = `(li + ${i * threads}u)`; s0 += `    let wb${i} = W[((wbase + k0 + ${e} / ${TNW / 4}u) * ${COUT}u + n0) / 4u + ${e} % ${TNW / 4}u];\n`; }
  s0 += `    { let g = li / ${BK / 4}u; let k = (li % ${BK / 4}u) * 4u;
      As[k * ${TMH / 4}u + g] = ${AT}(xr0.x, xr1.x, xr2.x, xr3.x); As[(k + 1u) * ${TMH / 4}u + g] = ${AT}(xr0.y, xr1.y, xr2.y, xr3.y);
      As[(k + 2u) * ${TMH / 4}u + g] = ${AT}(xr0.z, xr1.z, xr2.z, xr3.z); As[(k + 3u) * ${TMH / 4}u + g] = ${AT}(xr0.w, xr1.w, xr2.w, xr3.w); }\n`;
  for (let i = 0; i < NB; i++) s0 += `    Bs[li + ${i * threads}u] = wb${i};\n`;
  return s0;
}

function upsEpilogue({ RM, CG, TX, COUT, S, PT, st }) {
  let out = '';
  for (let i = 0; i < RM; i++) {
    out += `  { let q = m0 + ty * ${RM}u + ${i}u; let oo = i32(${S}u * q + r) - ${PT};
    if (oo >= 0 && oo < i32(${S}u * prm.T)) { let o = u32(oo);\n`;
    for (let c = 0; c < CG; c++) { const col = `n0 / 4u + tx + ${c * TX}u`;
      out += `      Y[(${OFF}u + o) * ${COUT / 4}u + ${col}] = ${V(st)}(acc${i}_${c} + BIAS[${col}]);\n`; }
    out += `    } }\n`;
  }
  return out;
}

export function ups({ CIN, COUT, S, PT, pre, st = 'f32', wt = 'f32', TNW = 64 }) {
  const TMH = 64, RM = 4, RN = TNW === 32 ? 4 : 8, BK = 32, ku = 4, KS = 2;
  const TX = TNW / RN, threads = (TMH / RM) * TX, NB = (BK * TNW) / 4 / threads, CG = RN / 4;
  if (CIN % BK || COUT % TNW) throw new Error('ups shape');
  const AT = 'vec4f', WV = V(wt);
  const s0 = upsLoadTile({ CIN, COUT, pre, AT, TMH, TNW, BK, threads, NB });
  const { decl, inner } = convAccumCode({ RM, CG, BK, ku, TMH, TNW, TX, AT, h: false, flush: 32 });
  const out = upsEpilogue({ RM, CG, TX, COUT, S, PT, st });
  return { TMH, TNW, threads, code: /* wgsl */ `${needF16(st, wt)}
struct P { T: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> X: array<${V(st)}>;
@group(0) @binding(1) var<storage, read> W: array<${WV}>;
@group(0) @binding(2) var<storage, read> BIAS: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${V(st)}>;
@group(0) @binding(4) var<uniform> prm: P;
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
// conv_post (32 → 1, k7, no bias) with LReLU 0.01 on load and tanh: one thread per output sample, compact output.
// W = ONNX [1, 32, 7] repacked [k][c]. OUT[t] = tanh(Σ_k Σ_c W[k, c] · lrelu(X[OFF + t + k − 3, c])), t < T.
export function convPost() {
  return /* wgsl */ `
struct P { T: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> prm: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; if (t >= prm.T) { return; }
  var s = vec4f(0.0);
  for (var k = 0u; k < 7u; k++) { let rb = (${OFF - 3}u + t + k) * 8u;
    for (var q = 0u; q < 8u; q++) { let x = X[rb + q]; s = fma(W[k * 8u + q], max(x, x * 0.01), s); } }
  OUT[t] = tanh(clamp(s.x + s.y + s.z + s.w, -15.0, 15.0));
}`;
}
// pack ONNX ConvTranspose weight [Cin, Cout, 2S] → [(r, tap, cin), cout]: tap 0 = W[:, :, r + S], tap 1 = W[:, :, r]
export function packUpsW(W, Cin, Cout, S, wt = 'f32') {
  const K = 2 * S, o = wt === 'f16' ? new Float16Array(S * 2 * Cin * Cout) : new Float32Array(S * 2 * Cin * Cout);
  for (let r = 0; r < S; r++) for (let tap = 0; tap < 2; tap++) { const k = tap === 0 ? r + S : r;
    for (let c = 0; c < Cin; c++) for (let co = 0; co < Cout; co++) o[((r * 2 + tap) * Cin + c) * Cout + co] = W[(c * Cout + co) * K + k]; }
  return o;
}
// pack ONNX conv weight [Cout, Cin, k] → [(tap, cin), CoutP], zero columns for co ≥ Cout (conv_post 1 → 32)
export function packConvWPad(W, Cout, Cin, k, CoutP, wt = 'f32') {
  const o = wt === 'f16' ? new Float16Array(k * Cin * CoutP) : new Float32Array(k * Cin * CoutP);
  for (let co = 0; co < Cout; co++) for (let c = 0; c < Cin; c++) for (let t = 0; t < k; t++) o[(t * Cin + c) * CoutP + co] = W[(co * Cin + c) * k + t];
  return o;
}
// pack ONNX conv weight [Cout, Cin, k] → [(tap, cin), cout]
export function packConvW(W, Cout, Cin, k, wt = 'f32') {
  return packConvWPad(W, Cout, Cin, k, Cout, wt);
}
