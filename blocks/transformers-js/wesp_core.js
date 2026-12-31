// SPDX-License-Identifier: MIT
// WeSpeaker ResNet34-LM WebGPU core (tinyfused). One dynamic build for all lengths (E1102), E1095 pre-pack,
// E1100 activation pool, 5-s buffer buckets grown on demand (E1101). Storage type T = 'f16' (Apple, shader-f16;
// gated E1090) or 'f32' (adapters without shader-f16, e.g. Linux / NVIDIA Chrome; E1103). Math is f32 in both,
// except the f16 GEMM's 32-k inner accumulation (as gated on the M1).
// Drop-in additions (run 334, web/wesp-dropin-r1; kernels and the audio path unchanged from wesp-f32-m1):
//   parseOnnx() also returns the graph's output names; run(audio, { features: true }) also returns the
//   mean-normalised log-mel features [TF x 80] (f32, the processor's `input_features` contract) read back from the
//   same submit; runFeatures(feats, TF) runs the trunk from given features (model-only path; skips fbank and CMN).
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
export const SR = 16000, MAXF = 4000, BUCKET = 500;
const HS = [80, 40, 20, 10], CS = [32, 64, 128, 256], NF = 516, NF4 = 129;
export const framesOf = (n) => 1 + Math.floor((n - 400) / 160);
function dimsFor(TF) {
  const w = [TF], tw = [], tt = [], tp = [];
  for (let s = 1; s < 4; s++) w.push(Math.ceil(w[s - 1] / 2));
  for (let s = 0; s < 4; s++) { tw.push(Math.ceil(w[s] / 2)); tt.push(Math.ceil(HS[s] / 2) * tw[s]); tp.push(Math.ceil(tt[s] / 128) * 128); }
  return { TF, w, tw, tt, tp };
}

// ---------- ONNX parsing ----------
function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) { let p = 0; while (p < u8.length) { let key; [key, p] = varintAt(u8, p); const f = Math.floor(key / 8), w = key & 7;
  if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; } else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
  else if (w === 1) { yield [f, w, u8.subarray(p, p + 8)]; p += 8; } else if (w === 5) { yield [f, w, u8.subarray(p, p + 4)]; p += 4; } else throw new Error('wire ' + w); } }
const td = new TextDecoder();
const packed = (tv) => { const o = []; let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); o.push(d); } return o; };
export function parseOnnx(u8) {
  const inits = {}, nodes = [], outputs = [];
  for (const [f, , v] of fields(u8)) { if (f !== 7) continue;
    for (const [gf, , gv] of fields(v)) {
      if (gf === 12) { for (const [vf, , vv] of fields(gv)) if (vf === 1) outputs.push(td.decode(vv)); }
      else if (gf === 5) { const t = { dims: [], dtype: 0 }; let name = '', raw = null;
        for (const [tf, tw, tv] of fields(gv)) { if (tf === 1) { if (tw === 0) t.dims.push(tv); else t.dims.push(...packed(tv)); } else if (tf === 2) t.dtype = tv; else if (tf === 8) name = td.decode(tv); else if (tf === 9) raw = tv; }
        if (t.dtype === 1 && raw) t.f32 = new Float32Array(raw.slice().buffer); inits[name] = t; }
      else if (gf === 1) { const n = { op: '', in: [], out: [], attrs: {} };
        for (const [nf, , nv] of fields(gv)) {
          if (nf === 1) n.in.push(td.decode(nv)); else if (nf === 2) n.out.push(td.decode(nv)); else if (nf === 4) n.op = td.decode(nv);
          else if (nf === 5) { let an = '', ints = []; for (const [af, aw, avv] of fields(nv)) { if (af === 1) an = td.decode(avv); else if (af === 8) { if (aw === 2) ints.push(...packed(avv)); else ints.push(avv); } } n.attrs[an] = ints; } }
        nodes.push(n); }
    } }
  return { inits, nodes, outputs };
}

// ---------- WGSL generators, parametrised by storage type T ----------
function kernels(T) {
  const H16 = T === 'f16', V = `vec4<${T}>`;
  const DIMS = `struct Dims { w: vec4u, tw: vec4u, tt: vec4u, tp: vec4u, f: vec4u }
@group(1) @binding(0) var<uniform> D: Dims;
`;
  const hdr = () => (H16 ? 'enable f16;\n' : '') + DIMS;
  const lets = (s) => `let W = D.w[${s}]; let TW = D.tw[${s}]; let TT = D.tt[${s}]; let TP = D.tp[${s}];`;
  const wOf = (s) => `D.w[${s}]`;
  const inT = (s, C4) => {
    const Hh = HS[s];
    let src = `${hdr()}@group(0) @binding(0) var<storage, read> X: array<${V}>;
@group(0) @binding(1) var<storage, read_write> Vt: array<${V}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  ${lets(s)}
  let idx = g.x;
  if (idx >= TP * ${C4}u) { return; }
  let c = idx % ${C4}u; let t = idx / ${C4}u;
  var ty = 0u; var tx = 0u; let live = t < TT;
  if (live) { ty = t / TW; tx = t % TW; }
`;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      src += `  var d${i}${j} = vec4f(0.0);
  { let y = i32(2u * ty + ${i}u) - 1; let x = i32(2u * tx + ${j}u) - 1;
    if (live && y >= 0 && y < ${Hh} && x >= 0 && x < i32(W)) { d${i}${j} = vec4f(X[(u32(y) * W + u32(x)) * ${C4}u + c]); } }
`;
    }
    for (let j = 0; j < 4; j++) src += `  let e0${j} = d0${j} - d2${j}; let e1${j} = d1${j} + d2${j}; let e2${j} = d2${j} - d1${j}; let e3${j} = d1${j} - d3${j};\n`;
    for (let i = 0; i < 4; i++) {
      const v = [`e${i}0 - e${i}2`, `e${i}1 + e${i}2`, `e${i}2 - e${i}1`, `e${i}1 - e${i}3`];
      for (let j = 0; j < 4; j++) src += `  Vt[(${i * 4 + j}u * TP + t) * ${C4}u + c] = ${V}(${v[j]});\n`;
    }
    return src + '}';
  };
  const outT = (s, N4, res) => {
    const Hh = HS[s];
    let src = `${hdr()}@group(0) @binding(0) var<storage, read> M: array<${V}>;
@group(0) @binding(1) var<storage, read> Bi: array<vec4f>;
${res ? `@group(0) @binding(2) var<storage, read> Rs: array<${V}>;\n` : ''}@group(0) @binding(${res ? 3 : 2}) var<storage, read_write> Y: array<${V}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  ${lets(s)}
  let idx = g.x;
  if (idx >= TT * ${N4}u) { return; }
  let c = idx % ${N4}u; let t = idx / ${N4}u;
  let ty = t / TW; let tx = t % TW; let bias = Bi[c];
`;
    for (let p = 0; p < 16; p++) src += `  let m${p >> 2}${p & 3} = vec4f(M[(${p}u * TP + t) * ${N4}u + c]);\n`;
    for (let j = 0; j < 4; j++) src += `  let s0${j} = m0${j} + m1${j} + m2${j}; let s1${j} = m1${j} - m2${j} - m3${j};\n`;
    const ys = [['s00 + s01 + s02', 's01 - s02 - s03'], ['s10 + s11 + s12', 's11 - s12 - s13']];
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      src += `  { let oy = 2u * ty + ${a}u; let ox = 2u * tx + ${b}u; if (oy < ${Hh}u && ox < W) { let o = (oy * W + ox) * ${N4}u + c;
    var v = ${ys[a][b]} + bias;${res ? ' v += vec4f(Rs[o]);' : ''} Y[o] = ${V}(max(v, vec4f(0.0))); } }\n`;
    }
    return src + '}';
  };
  const gemmW = (s, K, N, RG, CG) => {
    const BM = 64 * RG, BN = 32 * CG, AM4 = BM / 4, BN4 = BN / 4;
    let decl = '', fma = '', flush = '', st = '', la = '', lb = '';
    for (let r = 0; r < RG; r++) for (let c = 0; c < CG; c++) for (let i = 0; i < 4; i++) {
      if (H16) {
        decl += `  var acc${r}${c}${i} = vec4f(0.0); var hc${r}${c}${i} = vec4<f16>(0.0);\n`;
        flush += `      acc${r}${c}${i} += vec4f(hc${r}${c}${i}); hc${r}${c}${i} = vec4<f16>(0.0);\n`;
      } else decl += `  var acc${r}${c}${i} = vec4f(0.0);\n`;
      st += `  Mo[oB + ((m0 + ty * 4u + ${r * 64 + i}u) * ${N}u + n0 + tx * 4u + ${c * 32}u) / 4u] = ${V}(acc${r}${c}${i});\n`;
    }
    for (let u = 0; u < 4; u++) {
      fma += `      {\n`;
      for (let r = 0; r < RG; r++) fma += `        let a${r} = As[(kk + ${u}u) * ${AM4}u + ty + ${r * 16}u];\n`;
      for (let c = 0; c < CG; c++) fma += `        let b${c} = Bs[(kk + ${u}u) * ${BN4}u + tx + ${c * 8}u];\n`;
      for (let r = 0; r < RG; r++) for (let c = 0; c < CG; c++) for (let i = 0; i < 4; i++)
        fma += H16 ? `        hc${r}${c}${i} = fma(vec4<f16>(a${r}[${i}]), b${c}, hc${r}${c}${i});\n`
          : `        acc${r}${c}${i} = fma(vec4f(a${r}[${i}]), b${c}, acc${r}${c}${i});\n`;
      fma += `      }\n`;
    }
    for (let q = 0; q < (AM4 * 8) / 128; q++) {
      const w = `(li + ${128 * q}u)`;
      la += `    { let g = ${w} / 8u; let kv = ${w} % 8u;
      let x0 = A[aB + ((m0 + g * 4u) * ${K}u + k0) / 4u + kv]; let x1 = A[aB + ((m0 + g * 4u + 1u) * ${K}u + k0) / 4u + kv];
      let x2 = A[aB + ((m0 + g * 4u + 2u) * ${K}u + k0) / 4u + kv]; let x3 = A[aB + ((m0 + g * 4u + 3u) * ${K}u + k0) / 4u + kv];
      let k = kv * 4u;
      As[k * ${AM4}u + g] = ${V}(x0.x, x1.x, x2.x, x3.x); As[(k + 1u) * ${AM4}u + g] = ${V}(x0.y, x1.y, x2.y, x3.y);
      As[(k + 2u) * ${AM4}u + g] = ${V}(x0.z, x1.z, x2.z, x3.z); As[(k + 3u) * ${AM4}u + g] = ${V}(x0.w, x1.w, x2.w, x3.w); }\n`;
    }
    for (let q = 0; q < (32 * BN4) / 128; q++) {
      const w = `(li + ${128 * q}u)`;
      lb += `    Bs[${w}] = B[bB + ((k0 + ${w} / ${BN4}u) * ${N}u + n0) / 4u + ${w} % ${BN4}u];\n`;
    }
    return `${hdr()}@group(0) @binding(0) var<storage, read> A: array<${V}>;
@group(0) @binding(1) var<storage, read> B: array<${V}>;
@group(0) @binding(2) var<storage, read_write> Mo: array<${V}>;
var<workgroup> As: array<${V}, ${32 * AM4}>;
var<workgroup> Bs: array<${V}, ${32 * BN4}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  ${lets(s)}
  let p = wg.z; let m0 = wg.y * ${BM}u; let n0 = wg.x * ${BN}u;
  let aB = p * (TP * ${K / 4}u); let bB = p * ${(K * N) / 4}u; let oB = p * (TP * ${N / 4}u);
  let tx = li % 8u; let ty = li / 8u;
${decl}  for (var k0 = 0u; k0 < ${K}u; k0 += 32u) {
${la}${lb}    workgroupBarrier();
    for (var kk = 0u; kk < 32u; kk += 4u) {
${fma}    }
${flush}    workgroupBarrier();
  }
${st}}`;
  };
  const dconv = ({ Hi, Ho, si, so, C, N, k, s, p, relu, res }) => {
    const C4 = C / 4, N4 = N / 4; let b = 0;
    return `${hdr()}@group(0) @binding(${b++}) var<storage, read> X: array<${V}>;
@group(0) @binding(${b++}) var<storage, read> Wt: array<${V}>;
@group(0) @binding(${b++}) var<storage, read> Bi: array<vec4f>;
${res ? `@group(0) @binding(${b++}) var<storage, read> Rs: array<${V}>;\n` : ''}@group(0) @binding(${b++}) var<storage, read_write> Y: array<${V}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let Wi = ${wOf(si)}; let Wo = ${wOf(so)};
  let idx = g.x;
  if (idx >= ${Ho}u * Wo * ${N4}u) { return; }
  let c = idx % ${N4}u; let pix = idx / ${N4}u; let oy = i32(pix / Wo); let ox = i32(pix % Wo);
  var acc = Bi[c];
  for (var ky = 0; ky < ${k}; ky++) { for (var kx = 0; kx < ${k}; kx++) {
    let y = oy * ${s} + ky - ${p}; let x = ox * ${s} + kx - ${p};
    if (y < 0 || y >= ${Hi} || x < 0 || x >= i32(Wi)) { continue; }
    for (var ci4 = 0u; ci4 < ${C4}u; ci4++) {
      let xv = vec4f(X[(u32(y) * Wi + u32(x)) * ${C4}u + ci4]);
      let wb = (u32(ky * ${k} + kx) * ${C}u + ci4 * 4u) * ${N4}u + c;
      acc += xv.x * vec4f(Wt[wb]) + xv.y * vec4f(Wt[wb + ${N4}u]) + xv.z * vec4f(Wt[wb + ${2 * N4}u]) + xv.w * vec4f(Wt[wb + ${3 * N4}u]);
    }
  } }
${res ? '  acc += vec4f(Rs[idx]);\n' : ''}${relu ? '  acc = max(acc, vec4f(0.0));\n' : ''}  Y[idx] = ${V}(acc);
}`;
  };
  const pool = `${hdr()}@group(0) @binding(0) var<storage, read> Y: array<${T}>;
@group(0) @binding(1) var<storage, read_write> Vp: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let Tp = ${wOf(3)};
  let idx = g.x; if (idx >= 2560u) { return; }
  let c = idx % 256u; let f = idx / 256u; let n = f32(Tp);
  var s = 0.0;
  for (var t = 0u; t < Tp; t++) { s += f32(Y[(f * Tp + t) * 256u + c]); }
  let m = s / n;
  var q = 0.0;
  for (var t = 0u; t < Tp; t++) { let d = f32(Y[(f * Tp + t) * 256u + c]) - m; q += d * d; }
  let v = (q / n) * n / (n - 1.0);
  Vp[c * 10u + f] = m; Vp[2560u + c * 10u + f] = sqrt(v + 1e-8);
}`;
  const head = `@group(0) @binding(0) var<storage, read> Vp: array<f32>;
@group(0) @binding(1) var<storage, read> Wh: array<f32>;
@group(0) @binding(2) var<storage, read> Bh: array<f32>;
@group(0) @binding(3) var<storage, read> Mv: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let o = wg.x; var s = 0.0;
  for (var j = li; j < 5120u; j += 64u) { s += Wh[o * 5120u + j] * Vp[j]; }
  sh[li] = s; workgroupBarrier();
  for (var w = 32u; w > 0u; w >>= 1u) { if (li < w) { sh[li] += sh[li + w]; } workgroupBarrier(); }
  if (li == 0u) { O[o] = (sh[0] + Bh[o]) - Mv[o]; }
}`;
  const fbGemm = `${DIMS}@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> M: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<vec4f>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let TF = D.f.x;
  let idx = g.x; if (idx >= TF * ${NF4}u) { return; }
  let n4 = idx % ${NF4}u; let m = idx / ${NF4}u; let base = m * 160u;
  var acc = vec4f(0.0);
  for (var k = 0u; k < 400u; k++) { acc += X[base + k] * M[k * ${NF4}u + n4]; }
  S[idx] = acc;
}`;
  const melLog = `@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read> Mel: array<f32>;
@group(0) @binding(2) var<storage, read_write> L: array<f32>;
@compute @workgroup_size(80)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) j: u32) {
  let m = wg.x; var s = 0.0;
  for (var f = 0u; f < 257u; f++) { let re = S[m * ${NF}u + f]; let im = S[m * ${NF}u + 257u + f]; s += (re * re + im * im) * Mel[f * 80u + j]; }
  L[m * 80u + j] = log(max(s, 1.192092955078125e-7));
}`;
  const cmnMean = `${DIMS}@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read_write> Mu: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let TF = D.f.x;
  let j = wg.x; var s = 0.0;
  for (var t = li; t < TF; t += 256u) { s += L[t * 80u + j]; }
  sh[li] = s; workgroupBarrier();
  for (var w = 128u; w > 0u; w >>= 1u) { if (li < w) { sh[li] += sh[li + w]; } workgroupBarrier(); }
  if (li == 0u) { Mu[j] = sh[0] / f32(TF); }
}`;
  const cmnPack = `${hdr()}@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read> Mu: array<f32>;
@group(0) @binding(2) var<storage, read_write> X: array<${V}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let TF = D.f.x;
  let idx = g.x; if (idx >= 80u * TF) { return; }
  let j = idx / TF; let t = idx % TF;
  X[idx] = ${V}(${T}(L[t * 80u + j] - Mu[j]), ${T}(0.0), ${T}(0.0), ${T}(0.0));
}`;
  return { inT, outT, gemmW, dconv, pool, head, fbGemm, melLog, cmnMean, cmnPack };
}

function fbMatrix(win) {
  const M = new Float32Array(400 * NF), pre = 0.97, cS = (1 - pre) / 400; const c = new Float64Array(400);
  for (const part of [0, 1]) for (let f = 0; f < 257; f++) {
    let sc = 0;
    for (let j = 0; j < 400; j++) { const a = 2 * Math.PI * f * j / 512; c[j] = (part ? -Math.sin(a) : Math.cos(a)) * win[j]; sc += c[j]; }
    for (let k = 0; k < 400; k++) { const pk = (k === 0 ? (1 - pre) * c[0] : c[k]) - (k + 1 < 400 ? pre * c[k + 1] : 0); M[k * NF + part * 257 + f] = 32768 * (pk - cS * sc); }
  }
  return M;
}
const reorder = (cv, Cp) => { const [N, C, k] = cv.W.dims; const g = new Float32Array(k * k * Cp * N);
  for (let co = 0; co < N; co++) for (let ci = 0; ci < C; ci++) for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) g[((ky * k + kx) * Cp + ci) * N + co] = cv.W.f32[((co * C + ci) * k + ky) * k + kx];
  return g; };
const winoU2 = (cv, C, N, Arr) => { const w = cv.W.f32, CN = C * N, U = new Float64Array(16 * CN);
  for (let ci = 0; ci < C; ci++) for (let co = 0; co < N; co++) {
    const p = (co * C + ci) * 9, o = ci * N + co;
    const g00 = w[p], g01 = w[p + 1], g02 = w[p + 2], g10 = w[p + 3], g11 = w[p + 4], g12 = w[p + 5], g20 = w[p + 6], g21 = w[p + 7], g22 = w[p + 8];
    const r = [g00, g01, g02, 0.5 * (g00 + g10 + g20), 0.5 * (g01 + g11 + g21), 0.5 * (g02 + g12 + g22),
      0.5 * (g00 - g10 + g20), 0.5 * (g01 - g11 + g21), 0.5 * (g02 - g12 + g22), g20, g21, g22];
    for (let a = 0; a < 4; a++) { const t0 = r[3 * a], t1 = r[3 * a + 1], t2 = r[3 * a + 2], q = 4 * a * CN + o;
      U[q] = t0; U[q + CN] = 0.5 * (t0 + t1 + t2); U[q + 2 * CN] = 0.5 * (t0 - t1 + t2); U[q + 3 * CN] = t2; }
  }
  return new Arr(U); };

// Mel filters (257 x 80, row f) and window from the transformers.js feature extractor.
export function frontendFrom(fe) {
  const melF = fe.mel_filters, mel = new Float32Array(257 * 80);
  if (melF.length === 257) { for (let f = 0; f < 257; f++) for (let j = 0; j < 80; j++) mel[f * 80 + j] = melF[f][j]; }
  else { for (let j = 0; j < 80; j++) for (let f = 0; f < 257; f++) mel[f * 80 + j] = melF[j][f]; }
  return { mel, FBM: fbMatrix(fe.window) };
}

// makeNet(dev, { inits, nodes }, frontend, { T: 'f16' | 'f32', firstTF }) -> { run(audio Float32Array 16 kHz) -> Float32Array(256), destroy, ... }
// dev must have shader-f16 for T = 'f16' and maxComputeWorkgroupStorageSize >= 20480 for T = 'f32'.
export async function makeNet(dev, graph, frontend, { T = 'f16', firstTF = 1000 } = {}) {
  const K = kernels(T), E = T === 'f16' ? 2 : 4, Arr = T === 'f16' ? Float16Array : Float32Array;
  const { inits, nodes } = graph;
  const convs = nodes.filter((n) => n.op === 'Conv').map((n) => ({ W: inits[n.in[1]], b: inits[n.in[2]], k: n.attrs.kernel_shape[0], s: n.attrs.strides[0], pad: n.attrs.pads[0] }));
  if (convs.length !== 36) throw new Error('expected 36 convs');
  const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const cache = new Map();
  // E1154: the cache holds the compile PROMISE per code, so every distinct pipeline compiles in parallel; build() awaits them at its end.
  const pipe = (code) => { if (cache.has(code)) return cache.get(code);
    const pr = (async () => { const m = dev.createShaderModule({ code }); const ci = await m.getCompilationInfo(); const bad = ci.messages.filter((x) => x.type === 'error');
      if (bad.length) throw new Error('WGSL: ' + bad.map((x) => `${x.lineNum}:${x.message}`).join(' | ').slice(0, 600));
      return dev.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'main' } }); })();
    cache.set(code, pr); return pr; };
  const bg = (p, bufs, g = 0) => bindGroup(dev, 'WeSpeaker', { layout: p.getBindGroupLayout(g), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
  const owned = [];
  const mk = (bytes, usage = SB) => { const b = dev.createBuffer({ size: Math.ceil(bytes / 16) * 16, usage }); owned.push(b); return b; };
  const up = (arr) => { const b = mk(arr.byteLength); dev.queue.writeBuffer(b, 0, arr); return b; };
  const W = convs.map((cv, i) => { const [N, C, k] = cv.W.dims; const o = { bB: up(cv.b.f32) };
    if (k === 3 && cv.s === 1 && i > 0) o.bU = up(winoU2(cv, C, N, Arr)); else o.bW = up(new Arr(reorder(cv, i === 0 ? 4 : C)));
    return o; });
  const bFBM = up(frontend.FBM), bMel = up(frontend.mel), segW = up(inits['model.seg_1.weight'].f32), segB = up(inits['model.seg_1.bias'].f32), mvB = up(inits['mean_vec'].f32);
  const bDims = mk(80, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const rb = mk(1024, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  let cap = 0, steps = null, act = [], nAlloc = 0;
  const freeAct = () => { for (const b of act) { b.destroy(); const i = owned.indexOf(b); if (i >= 0) owned.splice(i, 1); } act = []; };
  const mkA = (bytes, usage = SB) => { const b = mk(bytes, usage); act.push(b); return b; };
  async function build(capTF) {
    freeAct(); cap = capTF; const maxD = dimsFor(capTF); const st = [], pend = [];
    const add = (pP, bufs, disp, usesD) => { const i = st.length; st.push(null);
      pend.push(Promise.resolve(pP).then((p) => { st[i] = { p, b: bg(p, bufs), b1: usesD ? bg(p, [bDims], 1) : null, disp }; })); };
    const bAudio = mkA((400 + (capTF - 1) * 160) * 4), bS = mkA(capTF * NF * 4), bL = mkA(capTF * 80 * 4), bMu = mkA(320), bX0 = mkA(80 * capTF * 4 * E);
    add(pipe(K.fbGemm), [bAudio, bFBM, bS], (d) => [Math.ceil(d.TF * NF4 / 128), 1, 1], true);
    add(pipe(K.melLog), [bS, bMel, bL], (d) => [d.TF, 1, 1], false);
    add(pipe(K.cmnMean), [bL, bMu], () => [80, 1, 1], true);
    add(pipe(K.cmnPack), [bL, bMu, bX0], (d) => [Math.ceil(80 * d.TF / 256), 1, 1], true);
    let vMax = 0; for (let s = 0; s < 4; s++) vMax = Math.max(vMax, 16 * maxD.tp[s] * CS[s] * E);
    const bV = mkA(vMax), bM = mkA(vMax);
    const actPool = []; nAlloc = 0;
    const actSize = (s) => HS[s] * maxD.w[s] * CS[s] * E;
    const alloc = (s) => { const need = Math.ceil(actSize(s) / 16) * 16; let bi = -1;
      for (let i = 0; i < actPool.length; i++) if (actPool[i].size >= need && (bi < 0 || actPool[i].size < actPool[bi].size)) bi = i;
      if (bi >= 0) return actPool.splice(bi, 1)[0]; nAlloc++; return mkA(need); };
    const release = (b) => actPool.push(b);
    const direct = async (cvi, inBuf, si, so, Hi, Ho, C, relu, outBuf, resBuf) => {
      const cv = convs[cvi], [N, , k] = cv.W.dims;
      add(pipe(K.dconv({ Hi, Ho, si, so, C, N, k, s: cv.s, p: cv.pad, relu, res: !!resBuf })), [inBuf, W[cvi].bW, W[cvi].bB].concat(resBuf ? [resBuf] : [], [outBuf]), (d) => [Math.ceil(Ho * d.w[so] * N / 4 / 256), 1, 1], true);
    };
    const wino = async (cvi, s, inBuf, outBuf, resBuf) => {
      const cv = convs[cvi], [N, C] = cv.W.dims; const RG = N >= 64 ? 1 : 2, CG = N >= 64 ? 2 : 1;
      const pI = pipe(K.inT(s, C / 4)), pG = pipe(K.gemmW(s, C, N, RG, CG)), pO = pipe(K.outT(s, N / 4, !!resBuf));
      add(pI, [inBuf, bV], (d) => [Math.ceil(d.tp[s] * C / 4 / 256), 1, 1], true);
      add(pG, [bV, W[cvi].bU, bM], (d) => [N / (32 * CG), d.tp[s] / (64 * RG), 16], true);
      add(pO, [bM, W[cvi].bB].concat(resBuf ? [resBuf] : [], [outBuf]), (d) => [Math.ceil(d.tt[s] * N / 4 / 256), 1, 1], true);
    };
    let ci = 0; const idx = () => ci++;
    let cur = alloc(0);
    await direct(idx(), bX0, 0, 0, 80, 80, 4, true, cur, null);
    const NB = [3, 4, 6, 3];
    for (let s = 0; s < 4; s++) for (let b = 0; b < NB[s]; b++) {
      if (b === 0 && s > 0) {
        const i3 = [idx(), idx(), idx()], three = i3.map((i) => convs[i]);
        const j1 = i3[three.findIndex((c) => c.k === 3 && c.s === 2)], j2 = i3[three.findIndex((c) => c.k === 3 && c.s === 1)], js = i3[three.findIndex((c) => c.k === 1)];
        const a = alloc(s), r = alloc(s);
        await direct(j1, cur, s - 1, s, HS[s - 1], HS[s], CS[s - 1], true, a, null);
        await direct(js, cur, s - 1, s, HS[s - 1], HS[s], CS[s - 1], false, r, null);
        const o = alloc(s);
        await wino(j2, s, a, o, r);
        release(a); release(r); release(cur); cur = o;
      } else {
        const a = alloc(s);
        await wino(idx(), s, cur, a, null);
        const o = alloc(s);
        await wino(idx(), s, a, o, cur);
        release(a); release(cur); cur = o;
      }
    }
    const bPool = mkA(5120 * 4), bOut = mkA(1024);
    add(pipe(K.pool), [cur, bPool], () => [40, 1, 1], true);
    add(pipe(K.head), [bPool, segW, segB, mvB, bOut], () => [256, 1, 1], false);
    await Promise.all(pend);
    // features readback (drop-in processor): L [capTF x 80] f32 then Mu [80] f32, one MAP_READ buffer
    const bF = mkA(capTF * 80 * 4 + 320, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    steps = { st, bAudio, bOut, bL, bMu, bF };   // st[0..3] = fbGemm, melLog, cmnMean, cmnPack (runFeatures starts at 3)
  }
  const capFor = (TF) => Math.min(MAXF, Math.ceil(TF / BUCKET) * BUCKET);
  await build(capFor(firstTF));
  const encodeFrom = (first, d, withFeatures) => {
    const work = gpuWork(dev);
    const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass();
    for (let i = first; i < steps.st.length; i++) { const s = steps.st[i]; pass.setPipeline(s.p); pass.setBindGroup(0, s.b); if (s.b1) pass.setBindGroup(1, s.b1); const [x, y, z] = s.disp(d); pass.dispatchWorkgroups(x, y, z); }
    pass.end(); enc.copyBufferToBuffer(steps.bOut, 0, rb, 0, 1024);
    if (withFeatures) { enc.copyBufferToBuffer(steps.bL, 0, steps.bF, 0, d.TF * 320); enc.copyBufferToBuffer(steps.bMu, 0, steps.bF, cap * 320, 320); }
    work.submit(() => [enc.finish()]);
    return work;
  };
  const readEmb = async (work) => { await work.read(rb); const o = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return o; };
  const prep = async (TF) => {
    if (TF < 16 || TF > MAXF) throw new Error('frames out of range ' + TF);
    if (TF > cap) await build(capFor(TF));
    const d = dimsFor(TF);
    dev.queue.writeBuffer(bDims, 0, new Uint32Array([...d.w, ...d.tw, ...d.tt, ...d.tp, TF, 0, 0, 0]));
    return d;
  };
  // run(audio) -> Float32Array(256) (unchanged); run(audio, { features: true }) -> { emb, feats: Float32Array(TF * 80) }
  const run = async (audio, opt) => {
    const TF = framesOf(audio.length), d = await prep(TF), wf = !!(opt && opt.features);
    dev.queue.writeBuffer(steps.bAudio, 0, audio.buffer, audio.byteOffset, (400 + (TF - 1) * 160) * 4);
    const work = encodeFrom(0, d, wf);
    if (!wf) return readEmb(work);
    // allSettled: never leave a map pending when one side fails (a pending map poisons the next call)
    const st2 = await Promise.allSettled([readEmb(work), work.read(steps.bF)]);
    if (st2[1].status === 'fulfilled' && st2[0].status !== 'fulfilled') steps.bF.unmap();
    for (const s of st2) if (s.status === 'rejected') throw s.reason;
    const emb = st2[0].value;
    const L = new Float32Array(steps.bF.getMappedRange(0, TF * 320)), Mu = new Float32Array(steps.bF.getMappedRange(cap * 320, 320));
    const feats = new Float32Array(TF * 80);
    for (let t = 0, i = 0; t < TF; t++) for (let j = 0; j < 80; j++, i++) feats[i] = L[i] - Mu[j]; // f32 − f32, rounded to f32 as on the GPU
    steps.bF.unmap();
    return { emb, feats };
  };
  // runFeatures(feats [TF * 80] f32, already mean-normalised, row-major [t][j]) -> Float32Array(256)
  const zeros80 = new Float32Array(80);
  const runFeatures = async (feats, TF) => {
    if (!(feats instanceof Float32Array) || feats.length !== TF * 80) throw new Error('features must be Float32Array(TF * 80)');
    const d = await prep(TF);
    dev.queue.writeBuffer(steps.bL, 0, feats.buffer, feats.byteOffset, TF * 320);
    dev.queue.writeBuffer(steps.bMu, 0, zeros80);
    return readEmb(encodeFrom(3, d, false));
  };
  const destroy = () => { for (const b of owned) b.destroy(); owned.length = 0; act = []; };
  return { run, runFeatures, destroy, T, n: () => steps.st.length, cap: () => cap, nAlloc: () => nAlloc };
}
