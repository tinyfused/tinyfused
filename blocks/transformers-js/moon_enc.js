// tinyfused Moonshine base encoder on WebGPU (dev, E361).
// SPDX-License-Identifier: MIT
// Stem convs as GEMMs (im2col views in loadA), two-pass GroupNorm stats fused into conv2's loads, 8 pre-LN layers:
// LN → QKV GEMM → attention (RoPE from a CPU-f64 cos / sin table, online softmax) → dense GEMM + residual → LN →
// fc1 GEMM + bias + GELU(erf) → fc2 GEMM + bias + residual; final LN. Token-major activations [T][416].
// Shapes per clip come from small uniform buffers (one pipeline per kernel, any clip length ≤ maxSamples).
const H = 416, NH = 8, HD = 52, FF = 1664, QKVN = 1248;
const SCALE = (1 / Math.sqrt(HD)).toPrecision(9);
const ERF = `fn erf_(x: f32) -> f32 {
  let ax = abs(x); let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}`;
const PRM = `struct Pm { M: u32, L: u32, a: u32, b: u32 }
@group(0) @binding(5) var<uniform> P: Pm;`;
const rows = (R, f) => Array.from({ length: R }, (_, r) => f(r)).join('\n');
// GEMM: 128 threads, tile 64 × 64 (from the SlimSAM gemm3 layout); W K-major [KP][NP] (zero-padded); tiles and W in
// TY ('f32' | 'f16' storage), f32 FMAs. Out[m][n] = epi(Σ_k loadA(m, k) · W[k][n]); rows m ≥ P.M skipped.
// h16 (E381, needs TY f16; the Parakeet v0.3 recipe): f16 FMAs into f16 accumulators, flushed into the f32 ones every
// 4 K-stages (32 k) and after the loop.
export function gemm({ N, K, loadA, epi, TY = 'f32', KS = 8, h16 = false }) {
  const NP = Math.ceil(N / 64) * 64, KP = Math.ceil(K / KS) * KS;
  if (h16 && TY !== 'f16') throw new Error('h16 needs TY f16');
  let fma = ''; for (let r = 0; r < 4; r++) fma += h16
    ? `      h${r}0 = fma(vec4<f16>(a[${r}]), hb0, h${r}0); h${r}1 = fma(vec4<f16>(a[${r}]), hb1, h${r}1);\n`
    : `      c${r}0 = fma(vec4f(f32(a[${r}])), b0, c${r}0); c${r}1 = fma(vec4f(f32(a[${r}])), b1, c${r}1);\n`;
  const flush = h16 ? rows(4, (r) => `      c${r}0 += vec4f(h${r}0); c${r}1 += vec4f(h${r}1); h${r}0 = vec4<f16>(0.0); h${r}1 = vec4<f16>(0.0);`) : '';
  let out = '';
  for (let r = 0; r < 4; r++) for (let hh = 0; hh < 2; hh++) for (let q = 0; q < 4; q++)
    out += `  { let m = m0 + ty * 4u + ${r}u; let n = n0 + tx * 4u + ${hh * 32 + q}u; let v = c${r}${hh}.${'xyzw'[q]}; if (n < N && m < P.M) { ${epi} } }\n`;
  return { NP, KP, code: `
enable f16;
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<vec4<${TY}>>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
${PRM}
const N = ${N}u; const NP4 = ${NP / 4}u;
var<workgroup> As: array<vec4<${TY}>, ${KS * 16}>;
var<workgroup> Bs: array<vec4<${TY}>, ${KS * 16}>;
fn loadA(m: u32, k: u32) -> f32 { if (m >= P.M || k >= ${K}u) { return 0.0; } ${loadA} }
${ERF}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  _ = B[0]; _ = R[0];
  let tx = li % 8u; let ty = li / 8u;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
${rows(4, (r) => `  var c${r}0 = vec4f(0.0); var c${r}1 = vec4f(0.0);${h16 ? ` var h${r}0 = vec4<f16>(0.0); var h${r}1 = vec4<f16>(0.0);` : ''}`)}
  for (var k0 = 0u; k0 < ${KP}u; k0 += ${KS}u) {
${rows(KS / 8, (e) => `    { let g = li / 8u; let kv = li % 8u + ${8 * e}u; let mm = m0 + g * 4u;
      As[kv * 16u + g] = vec4<${TY}>(vec4f(loadA(mm, k0 + kv), loadA(mm + 1u, k0 + kv), loadA(mm + 2u, k0 + kv), loadA(mm + 3u, k0 + kv))); }`)}
${rows(KS / 8, (e) => `    { let t = li + ${128 * e}u; let kk = t / 16u; let cg = t % 16u; Bs[t] = W[(k0 + kk) * NP4 + n0 / 4u + cg]; }`)}
    workgroupBarrier();
    for (var kk = 0u; kk < ${KS}u; kk++) {
      let a = As[kk * 16u + ty]; ${h16 ? 'let hb0 = Bs[kk * 16u + tx]; let hb1 = Bs[kk * 16u + tx + 8u];' : 'let b0 = vec4f(Bs[kk * 16u + tx]); let b1 = vec4f(Bs[kk * 16u + tx + 8u]);'}
${fma}    }
    workgroupBarrier();
${h16 ? `    if ((k0 / ${KS}u) % 4u == 3u) {\n${flush}\n    }` : ''}
  }
${flush}
${out}}` };
}
export const EPI = {
  tanh: `Out[m * N + n] = tanh(v);`,
  geluB: `let x = v + B[n]; Out[m * N + n] = 0.5 * x * (1.0 + erf_(x * 0.70710678118654752));`,
  plain: `Out[m * N + n] = v;`,
  resid: `Out[m * N + n] = Out[m * N + n] + v;`,
  residB: `Out[m * N + n] = Out[m * N + n] + v + B[n];`,
};
const LOAD = {
  conv1: `return A[m * 64u + k];`,
  conv2: `let ci = k / 7u; let j = k % 7u; let x = A[(m * 3u + j) * 416u + ci]; return (x - R[0]) * R[1] * R[4u + ci] + R[420u + ci];`,
  conv3: `let ci = k / 3u; let j = k % 3u; return A[(m * 2u + j) * 832u + ci];`,
  row: (K) => `return A[m * ${K}u + k];`,
  // E365: K ordered j · Cin + ci → the im2col row of output m is the contiguous span A[m · stride · Cin + k]
  conv2jc: `let ci = k % 416u; let x = A[m * 1248u + k]; return (x - R[0]) * R[1] * R[4u + ci] + R[420u + ci];`,
  conv3jc: `return A[m * 1664u + k];`,
};
const packConvJC = (W, Cout, Cin, kw, KP, NP) => { const o = new Float32Array(KP * NP); for (let co = 0; co < Cout; co++) for (let ci = 0; ci < Cin; ci++) for (let j = 0; j < kw; j++) o[(j * Cin + ci) * NP + co] = W[(co * Cin + ci) * kw + j]; return o; };
// GroupNorm(1 group) statistics over X [P.M][416] (two-pass), writes R = [mean, rstd, 0, 0, g[416], b[416]].
const gnStats = (eps) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> Bv: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${PRM}
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let n = P.M * 416u;
  var s = 0.0; for (var i = li; i < n; i += 256u) { s += X[i]; } red[li] = s; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let mean = red[0] / f32(n); workgroupBarrier();
  var q = 0.0; for (var i = li; i < n; i += 256u) { let d = X[i] - mean; q += d * d; } red[li] = q; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  if (li == 0u) { Out[0] = mean; Out[1] = inverseSqrt(red[0] / f32(n) + ${eps.toExponential(6)}); Out[2] = 0.0; Out[3] = 0.0; }
  for (var c = li; c < 416u; c += 256u) { Out[4u + c] = G[c]; Out[420u + c] = Bv[c]; }
}`;
// E382 parallel GroupNorm stats: WG g owns elements [g·4096, (g+1)·4096) of X [P.M][416]; local two-pass (n, mean, M2)
// → GP[g]; then one WG combines with Chan's formula (M2 = Σ M2_g + Σ n_g (mean_g − mean)²) and writes R as gnStats.
const GNC = 4096;
const gnPart = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> GP: array<vec4f>;
${PRM}
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = P.M * 416u; let b = wg.x * ${GNC}u; let e = min(b + ${GNC}u, n); let cnt = f32(e - b);
  var s = 0.0; for (var i = b + li; i < e; i += 256u) { s += X[i]; } red[li] = s; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let mean = red[0] / cnt; workgroupBarrier();
  var q = 0.0; for (var i = b + li; i < e; i += 256u) { let d = X[i] - mean; q += d * d; } red[li] = q; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  if (li == 0u) { GP[wg.x] = vec4f(cnt, mean, red[0], 0.0); }
}`;
const gnFin = (eps) => `
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> Bv: array<f32>;
@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
${PRM}
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let n = P.M * 416u; let ng = (n + ${GNC - 1}u) / ${GNC}u;
  var s = 0.0; for (var g = li; g < ng; g += 256u) { let p = GP[g]; s += p.x * p.y; } red[li] = s; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let mean = red[0] / f32(n); workgroupBarrier();
  var q = 0.0; for (var g = li; g < ng; g += 256u) { let p = GP[g]; let d = p.y - mean; q += p.z + p.x * d * d; } red[li] = q; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  if (li == 0u) { Out[0] = mean; Out[1] = inverseSqrt(red[0] / f32(n) + ${eps.toExponential(6)}); Out[2] = 0.0; Out[3] = 0.0; }
  for (var c = li; c < 416u; c += 256u) { Out[4u + c] = G[c]; Out[420u + c] = Bv[c]; }
}`;
// LayerNorm (weight only) per row, 64 threads per row, two-pass.
const ln = (eps) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
${PRM}
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x; if (m >= P.M) { return; } let b = m * 416u;
  var s = 0.0; for (var c = li; c < 416u; c += 64u) { s += X[b + c]; } red[li] = s; workgroupBarrier();
  for (var r = 32u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let mean = red[0] / 416.0; workgroupBarrier();
  var q = 0.0; for (var c = li; c < 416u; c += 64u) { let d = X[b + c] - mean; q += d * d; } red[li] = q; workgroupBarrier();
  for (var r = 32u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let rs = inverseSqrt(red[0] / 416.0 + ${eps.toExponential(6)});
  for (var c = li; c < 416u; c += 64u) { Out[b + c] = (X[b + c] - mean) * rs * G[c]; }
}`;
// Self-attention (no mask): WG 64 = 64 query rows of one head; K / V tiles of 32 keys in shared memory; interleaved
// RoPE on dims 0..31 from CS [pos][16] (cos, sin); dispatch (ceil(T / 64), 8).
const attn = `
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read> CS: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
${PRM}
var<workgroup> Ks: array<f32, ${32 * HD}>;
var<workgroup> Vs: array<f32, ${32 * HD}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let T = P.M; let h = wg.y; let t = wg.x * 64u + li; let tq = min(t, T - 1u);
  var q: array<f32, ${HD}>; var acc: array<f32, ${HD}>;
  for (var d = 0u; d < ${HD}u; d++) { q[d] = QKV[tq * ${QKVN}u + h * ${HD}u + d]; acc[d] = 0.0; }
  for (var i = 0u; i < 16u; i++) { let cs = CS[tq * 16u + i]; let a = q[2u * i]; let b = q[2u * i + 1u]; q[2u * i] = a * cs.x - b * cs.y; q[2u * i + 1u] = b * cs.x + a * cs.y; }
  for (var d = 0u; d < ${HD}u; d++) { q[d] = q[d] * ${SCALE}; }
  var mx = -3.0e38; var l = 0.0;
  for (var j0 = 0u; j0 < T; j0 += 32u) {
    for (var e = li; e < ${32 * HD / 2}u; e += 64u) {
      let jj = e / ${HD / 2}u; let p = e % ${HD / 2}u; let j = j0 + jj;
      var k0 = 0.0; var k1 = 0.0; var v0 = 0.0; var v1 = 0.0;
      if (j < T) { let base = j * ${QKVN}u + h * ${HD}u + 2u * p;
        k0 = QKV[${H}u + base]; k1 = QKV[${H + 1}u + base]; v0 = QKV[${2 * H}u + base]; v1 = QKV[${2 * H + 1}u + base];
        if (p < 16u) { let cs = CS[j * 16u + p]; let a = k0; k0 = a * cs.x - k1 * cs.y; k1 = k1 * cs.x + a * cs.y; } }
      Ks[jj * ${HD}u + 2u * p] = k0; Ks[jj * ${HD}u + 2u * p + 1u] = k1; Vs[jj * ${HD}u + 2u * p] = v0; Vs[jj * ${HD}u + 2u * p + 1u] = v1;
    }
    workgroupBarrier();
    let n = min(32u, T - j0);
    for (var jj = 0u; jj < n; jj++) {
      var s = 0.0; for (var d = 0u; d < ${HD}u; d++) { s += q[d] * Ks[jj * ${HD}u + d]; }
      let mn = max(mx, s); let c = exp(mx - mn); let pp = exp(s - mn); l = l * c + pp;
      for (var d = 0u; d < ${HD}u; d++) { acc[d] = acc[d] * c + pp * Vs[jj * ${HD}u + d]; }
      mx = mn;
    }
    workgroupBarrier();
  }
  if (t < T) { for (var d = 0u; d < ${HD}u; d++) { O[t * ${H}u + h * ${HD}u + d] = acc[d] / l; } }
}`;

// --- host ----------------------------------------------------------------------------------------------------------
const packKN = (Wkn, K, N, KP, NP) => { const o = new Float32Array(KP * NP); for (let k = 0; k < K; k++) o.set(Wkn.subarray(k * N, k * N + N), k * NP); return o; };
const packConv = (W, Cout, Cin, kw, KP, NP) => { const o = new Float32Array(KP * NP); for (let co = 0; co < Cout; co++) for (let ci = 0; ci < Cin; ci++) for (let j = 0; j < kw; j++) o[(ci * kw + j) * NP + co] = W[(co * Cin + ci) * kw + j]; return o; };
export const frames = (L) => { const L1 = Math.floor((L - 127) / 64) + 1, L2 = Math.floor((L1 - 7) / 3) + 1, T = Math.floor((L2 - 3) / 2) + 1; return { L1, L2, T }; };

import { bindGroup } from './webgpu_core/gpu_work.mjs';
import { kvPack, attGemm, softmax } from './moon_att.js';
export function createEncoder(dev, WE, { TY = 'f32', maxSamples = 640000, eps = 1e-5, att = 'fused', convK = 'cj', maxRows = 0, maxClips = 16, h16 = false, gnPar = true } = {}) {   // gnPar default since E382   // h16: false | true (all GEMMs) | 'layers' (not the stem convs)
  const owned = [];   // E870: every buffer this encoder creates, for destroy()
  const U = GPUBufferUsage, mk = (size, extra = 0) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage: U.STORAGE | U.COPY_DST | U.COPY_SRC | extra }); owned.push(b); return b; };
  const up = (arr) => { const b = mk(arr.byteLength); dev.queue.writeBuffer(b, 0, arr); return b; };
  const wUp = (f32) => up(TY === 'f16' ? new Float16Array(f32) : f32);
  const pipes = new Map(), pipe = (code) => { if (!pipes.has(code)) pipes.set(code, dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } })); return pipes.get(code); };
  const { L1: L1m, L2: L2m, T: Tm } = frames(maxSamples);
  const pcmB = mk(maxSamples * 4), c1B = mk(L1m * H * 4), gnB = mk((4 + 2 * H) * 4), c2B = mk(L2m * 2 * H * 4);
  const RM = Math.max(Tm, maxRows);   // E376: layer buffers hold the stacked rows of several clips
  const x0B = mk(Tm * H * 4), xB = mk(RM * H * 4), hB = mk(RM * H * 4), qkvB = mk(RM * QKVN * 4), oB = mk(RM * H * 4), fB = mk(RM * FF * 4), outB = mk(RM * H * 4);
  const dummy = mk(16), dummy2 = mk(16);
  const uni = () => { const b = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }); owned.push(b); return b; };
  const u1 = uni(), u2 = uni(), u3s = uni(), u3 = uni(), ua = uni();
  const uas = Array.from({ length: maxClips }, (_, c) => c === 0 ? ua : uni());
  const Tpm = Math.ceil(Tm / 64) * 64;
  const ktB = att === 'gemm' ? mk(8 * 56 * Tpm * 4) : null, vpB = att === 'gemm' ? mk(8 * Tpm * 64 * 4) : null, sB = att === 'gemm' ? mk(8 * Tpm * Tpm * 4) : null;
  // RoPE table (f64 on the CPU): CS[pos][i] = (cos, sin)(pos · 10000^(−2i / 32))
  const cs = new Float32Array(Tm * 32); for (let p = 0; p < Tm; p++) for (let i = 0; i < 16; i++) { const f = p / Math.pow(10000, (2 * i) / 32); cs[(p * 16 + i) * 2] = Math.cos(f); cs[(p * 16 + i) * 2 + 1] = Math.sin(f); }
  const csB = up(cs);
  const steps = [];   // { pl, bg, grid: (M) => [x, y] , u }
  const bg = (pl, ents) => bindGroup(dev, 'Moonshine', { layout: pl.getBindGroupLayout(0), entries: ents.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
  const addGemm = (spec, wF32, b, A, R, Out, u) => { const g = gemm({ ...spec, h16: h16 && !(h16 === 'layers' && spec.loadA !== LOAD.row(spec.K)) }), pl = pipe(g.code), WB = wUp(wF32);
    steps.push({ pl, bg: bg(pl, [[0, A], [1, WB], [2, b || dummy], [3, R || dummy2], [4, Out], [5, u]]), grid: (M) => [g.NP / 64, Math.ceil(M / 64)], u }); return g; };
  const G = (n) => WE.get(n), mmW = (key) => WE.get(WE.mm[key].w), mmB = (key) => WE.mm[key].b ? WE.get(WE.mm[key].b) : null;
  // stem
  { const g = gemm({ N: H, K: 127, loadA: LOAD.conv1, epi: EPI.tanh, TY }); addGemm({ N: H, K: 127, loadA: LOAD.conv1, epi: EPI.tanh, TY }, packConv(G('conv1.weight'), H, 1, 127, g.KP, g.NP), null, pcmB, null, c1B, u1); }
  if (gnPar) { const pa = pipe(gnPart), fi = pipe(gnFin(eps)), gpB = mk(Math.ceil(L1m * H / GNC) * 16);
    steps.push({ pl: pa, bg: bg(pa, [[0, c1B], [3, gpB], [5, u1]]), grid: (M) => [Math.ceil(M * H / GNC), 1], u: u1 });
    steps.push({ pl: fi, bg: bg(fi, [[1, up(WE.gnMul)], [2, up(WE.gnAdd)], [3, gpB], [4, gnB], [5, u1]]), grid: () => [1, 1], u: u1 }); }
  else { const pl = pipe(gnStats(eps)); steps.push({ pl, bg: bg(pl, [[0, c1B], [1, up(WE.gnMul)], [2, up(WE.gnAdd)], [3, gnB], [5, u1]]), grid: () => [1, 1], u: u1 }); }
  const jc = convK === 'jc', pc = jc ? packConvJC : packConv;
  { const s = { N: 2 * H, K: H * 7, loadA: jc ? LOAD.conv2jc : LOAD.conv2, epi: EPI.geluB, TY }, g = gemm(s); addGemm(s, pc(G('conv2.weight'), 2 * H, H, 7, g.KP, g.NP), up(G('conv2.bias')), c1B, gnB, c2B, u2); }
  { const s = { N: H, K: 2 * H * 3, loadA: jc ? LOAD.conv3jc : LOAD.conv3, epi: EPI.geluB, TY }, g = gemm(s); addGemm(s, pc(G('conv3.weight'), H, 2 * H, 3, g.KP, g.NP), up(G('conv3.bias')), c2B, null, x0B, u3s); }
  const NSTEM = steps.length, PER = att === 'gemm' ? 10 : 7;
  const lnPl = pipe(ln(eps)), attnPl = pipe(attn);
  const addLN = (Xb, gamma, Out) => steps.push({ pl: lnPl, bg: bg(lnPl, [[0, Xb], [1, up(gamma)], [2, Out], [5, u3]]), grid: (M) => [M, 1], u: u3 });
  for (let l = 0; l < 8; l++) {
    const P = `layers.${l}/`;
    addLN(xB, G(`layers.${l}.input_layernorm.weight`), hB);
    { const s = { N: QKVN, K: H, loadA: LOAD.row(H), epi: EPI.plain, TY }, g = gemm(s), q = mmW(P + 'self_attn/q_proj'), k = mmW(P + 'self_attn/k_proj'), v = mmW(P + 'self_attn/v_proj');
      const cat = new Float32Array(H * QKVN); for (let r = 0; r < H; r++) { cat.set(q.subarray(r * H, r * H + H), r * QKVN); cat.set(k.subarray(r * H, r * H + H), r * QKVN + H); cat.set(v.subarray(r * H, r * H + H), r * QKVN + 2 * H); }
      addGemm(s, packKN(cat, H, QKVN, g.KP, g.NP), null, hB, null, qkvB, u3); }
    if (att === 'gemm') {
      const pk = pipe(kvPack), qk = pipe(attGemm('qk')), sm = pipe(softmax), pv = pipe(attGemm('pv'));
      const att = (pl, ents, grid) => { const bgs = uas.map((u) => bg(pl, [...ents, [5, u]])); steps.push({ pl, bg: bgs[0], bgs, grid, u: ua, att: true }); };
      att(pk, [[0, qkvB], [1, csB], [2, ktB], [3, vpB]], (T) => [Math.ceil(T * 208 / 64), 1]);
      att(qk, [[0, qkvB], [1, ktB], [2, csB], [4, sB]], (T) => [Math.ceil(T / 64), Math.ceil(T / 64), NH]);
      att(sm, [[0, sB]], (T) => [T, NH]);
      att(pv, [[0, sB], [1, vpB], [2, csB], [4, oB]], (T) => [1, Math.ceil(T / 64), NH]);
    } else steps.push({ pl: attnPl, bg: bg(attnPl, [[0, qkvB], [1, csB], [2, oB], [5, u3]]), grid: (M) => [Math.ceil(M / 64), NH], u: u3 });
    { const s = { N: H, K: H, loadA: LOAD.row(H), epi: EPI.resid, TY }, g = gemm(s); addGemm(s, packKN(mmW(P + 'self_attn/dense'), H, H, g.KP, g.NP), null, oB, null, xB, u3); }
    addLN(xB, G(`layers.${l}.post_attention_layernorm.weight`), hB);
    { const s = { N: FF, K: H, loadA: LOAD.row(H), epi: EPI.geluB, TY }, g = gemm(s); addGemm(s, packKN(mmW(P + 'mlp/fc1'), H, FF, g.KP, g.NP), up(mmB(P + 'mlp/fc1')), hB, null, fB, u3); }
    { const s = { N: H, K: FF, loadA: LOAD.row(FF), epi: EPI.residB, TY }, g = gemm(s); addGemm(s, packKN(mmW(P + 'mlp/fc2'), FF, H, g.KP, g.NP), up(mmB(P + 'mlp/fc2')), fB, null, xB, u3); }
  }
  addLN(xB, G(WE.encNorm), outB);
  const Mof = (u, f) => u === u1 ? f.L1 : u === u2 ? f.L2 : f.T;   // stem steps only (layers use the stacked rows)
  return {
    outB, dispatches: steps.length,
    // stem of one clip (writes the queue: submit `enc` before the next clip's stem is recorded) → x0B, copied to xB rows
    stem(enc, pcm, row = 0) {
      const L = pcm.length; if (L > maxSamples) throw new Error('clip longer than maxSamples'); const f = frames(L);
      if (row + f.T > RM) throw new Error('rows exceed maxRows');
      dev.queue.writeBuffer(pcmB, 0, pcm);
      dev.queue.writeBuffer(u1, 0, new Uint32Array([f.L1, L, 0, 0])); dev.queue.writeBuffer(u2, 0, new Uint32Array([f.L2, L, 0, 0])); dev.queue.writeBuffer(u3s, 0, new Uint32Array([f.T, L, 0, 0]));
      const ps = enc.beginComputePass({ label: 'Moonshine Base stem' });
      for (const s of steps.slice(0, NSTEM)) { ps.setPipeline(s.pl); ps.setBindGroup(0, s.bg); const [x, y, z = 1] = s.grid(Mof(s.u, f)); ps.dispatchWorkgroups(x, y, z); }
      ps.end(); enc.copyBufferToBuffer(x0B, 0, xB, row * H * 4, f.T * H * 4); return f;
    },
    // the 8 layers + final LN over stacked clips: Ts[c] rows starting at the running offset; attention per clip
    layers(enc, Ts, upto = Infinity, only = null) {   // only: profiling, run only within-layer step index `only` (0..9; 10 = final LN)
      if (Ts.length > maxClips) throw new Error('too many clips'); const rows = Ts.reduce((a, b) => a + b, 0);
      dev.queue.writeBuffer(u3, 0, new Uint32Array([rows, 0, 0, 0]));
      let off = 0; Ts.forEach((T, c) => { dev.queue.writeBuffer(uas[c], 0, new Uint32Array([T, Math.ceil(T / 64) * 64, Math.ceil(T / 8) * 8, off])); off += T; });
      const ps = enc.beginComputePass({ label: 'Moonshine Base encoder' }), L = steps.slice(NSTEM, upto);
      for (let i = 0; i < L.length; i++) {
        const s = L[i];
        if (only !== null && (i === L.length - 1 ? 10 : i % PER) !== only) continue;
        if (s.att && only !== null) { Ts.forEach((T, c) => { ps.setPipeline(s.pl); ps.setBindGroup(0, s.bgs[c]); const [x, y, z = 1] = s.grid(T); ps.dispatchWorkgroups(x, y, z); }); continue; }
        if (s.att) {   // a run of attention steps shares the KT / Vp / S scratch: clip-outer, step-inner
          let j = i; while (j < L.length && L[j].att) j++;
          Ts.forEach((T, c) => { for (let k = i; k < j; k++) { ps.setPipeline(L[k].pl); ps.setBindGroup(0, L[k].bgs[c]); const [x, y, z = 1] = L[k].grid(T); ps.dispatchWorkgroups(x, y, z); } });
          i = j - 1; continue;
        }
        ps.setPipeline(s.pl); ps.setBindGroup(0, s.bg); const [x, y, z = 1] = s.grid(rows); ps.dispatchWorkgroups(x, y, z);
      }
      ps.end(); return rows;
    },
    encode(enc, pcm, upto = Infinity) { const f = this.stem(enc, pcm, 0); if (upto > NSTEM) this.layers(enc, [f.T], upto); return f; },
    destroy() { for (const b of owned) b.destroy(); owned.length = 0; },   // E870: only when no submitted work uses it
  };
}
