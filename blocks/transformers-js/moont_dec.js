// tinyfused Moonshine decoder on WebGPU, M streams per step, PARAMETERISED by dims D (build #5, E437; from
// moon-dev-r1/moon_dec.js E368–E383).
// SPDX-License-Identifier: MIT
// D = { H, NH, HD, ROT, FF, L, V, KC, theta } (KC = K chunk staged in shared memory, must divide H and FF; base 208, tiny 144).
// With BASE_DEC_DIMS every generated kernel and host plan equals moon-dev-r1's (checked by output hashes, E437).
// One step = embed gather → L × [LN+QKV GEMM, RoPE + KV-cache write + causal self-attention, dense+resid, LN+cross-q,
// cross-attention over each stream's own encoder frames, cross-dense+resid, LN+up GEMM+bias+SwiGLU, down+bias+resid]
// → final LN + tied logits → argmax. Positions in a storage buffer (pos[m], bumped by argmax). Token history ids[pos][m].
import { bindGroup } from './webgpu_core/gpu_work.mjs';
import { gemm, EPI } from './moont_enc.js';
export const BASE_DEC_DIMS = { H: 416, NH: 8, HD: 52, ROT: 32, FF: 1664, L: 8, V: 32768, KC: 208, theta: 10000 };
export const TINY_DEC_DIMS = { H: 288, NH: 8, HD: 36, ROT: 32, FF: 1152, L: 6, V: 32768, KC: 144, theta: 10000 };
const scaleOf = (D) => (1 / Math.sqrt(D.HD)).toPrecision(9);
const writeEpi = (epi) => (m) => { const i = `${m}u * N4 + col4`;
  if (epi === 'plain') return `y[${i}] = v;`;
  if (epi === 'resid') return `y[${i}] = y[${i}] + v;`;
  if (epi === 'residB') return `y[${i}] = y[${i}] + v + Bv[col4];`;
  return `{ let u = v + Bv[col4]; y[${i}] = vec2f(u.x * silu(u.y), u.z * silu(u.w)); }`; };
const lnPro = (M, K, eps) => `  { let m = li / 16u; let j = li % 16u;
    var s = 0.0; if (m < ${M}u) { for (var k = j; k < ${K}u; k += 16u) { s += xin[m * ${K}u + k]; } } lr[li] = s; workgroupBarrier();
    for (var r = 8u; r > 0u; r >>= 1u) { if (j < r) { lr[li] += lr[li + r]; } workgroupBarrier(); }
    let mean = lr[m * 16u] / ${K}.0; workgroupBarrier();
    var q = 0.0; if (m < ${M}u) { for (var k = j; k < ${K}u; k += 16u) { let d = xin[m * ${K}u + k] - mean; q += d * d; } } lr[li] = q; workgroupBarrier();
    for (var r = 8u; r > 0u; r >>= 1u) { if (j < r) { lr[li] += lr[li + r]; } workgroupBarrier(); }
    if (j == 0u) { mr[m] = vec2f(mean, inverseSqrt(lr[m * 16u] / ${K}.0 + ${eps.toExponential(6)})); }
    workgroupBarrier(); }`;

// small-M GEMM (gemmK 'red'): WG 256 = C4 column-vec4 groups × KS k-slices; LN (weight only) of x rows fused.
export function smallGemm({ D, M, K, N, C4 = 8, TY = 'f16', ln = false, epi = 'plain', eps = 1e-5 }) {
  const KC = D.KC; if (M > 16) throw new Error('M ≤ 16'); if (K % KC) throw new Error('K % KC');
  const KS = 256 / C4, N4 = N / 4, ms = [...Array(M).keys()], write = writeEpi(epi);
  const yT = epi === 'swigluB' ? 'vec2f' : 'vec4f';
  return /* wgsl */ `
enable f16;
const N4: u32 = ${N4}u;
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<vec4<${TY}>>;
@group(0) @binding(2) var<storage, read_write> y: array<${yT}>;
${ln ? '@group(0) @binding(4) var<storage, read> LG: array<f32>;' : ''}
${epi.endsWith('B') ? '@group(0) @binding(5) var<storage, read> Bv: array<vec4f>;' : ''}
var<workgroup> xs: array<f32, ${M * KC}>;
var<workgroup> red: array<vec4f, 256>;
var<workgroup> lr: array<f32, 256>;
var<workgroup> mr: array<vec2f, 16>;
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
${ln ? lnPro(M, K, eps) : ''}
  let c = li % ${C4}u; let kg = li / ${C4}u; let col4 = wg.x * ${C4}u + c; let live = col4 < N4;
${ms.map((m) => `  var a${m} = vec4f(0.0);`).join('\n')}
  for (var k0 = 0u; k0 < ${K}u; k0 += ${KC}u) {
    for (var e = li; e < ${M * KC}u; e += 256u) { let m = e / ${KC}u; let k = k0 + e % ${KC}u; let x = xin[m * ${K}u + k];
      xs[e] = ${ln ? '(x - mr[m].x) * mr[m].y * LG[k]' : 'x'}; }
    workgroupBarrier();
    if (live) { for (var kk = kg; kk < ${KC}u; kk += ${KS}u) { let w = vec4f(W[(k0 + kk) * N4 + col4]);
${ms.map((m) => `      a${m} = fma(vec4f(xs[${m * KC}u + kk]), w, a${m});`).join('\n')}
    } }
    workgroupBarrier();
  }
${ms.map((m) => `  red[li] = a${m}; workgroupBarrier();
  for (var r = 128u; r >= ${C4}u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  if (li < ${C4}u && live) { let v = red[li]; ${write(m)} }
  workgroupBarrier();`).join('\n')}
}`;
}

// subgroup small-M GEMM (E370 / E371 / E372): subgroup s owns col4 = wg.x · nsg + s; lanes split K, subgroupAdd.
export function smallGemmSG({ D, M, K, N, TY = 'f16', ln = false, epi = 'plain', eps = 1e-5, SGS = 32, xg = false, fold = false }) {
  const KC = D.KC; if (M > 16) throw new Error('M ≤ 16'); if (K % KC) throw new Error('K % KC');
  fold = fold && xg && ln;
  const N4 = N / 4, NSG = 256 / SGS, ms = [...Array(M).keys()], XC = xg ? 1 : K === D.H ? D.H : KC, write = writeEpi(epi);
  const yT = epi === 'swigluB' ? 'vec2f' : 'vec4f';
  return /* wgsl */ `
enable f16;
enable subgroups;
const N4: u32 = ${N4}u;
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<vec4<${TY}>>;
@group(0) @binding(2) var<storage, read_write> y: array<${yT}>;
${ln && !fold ? '@group(0) @binding(4) var<storage, read> LG: array<f32>;' : ''}
${fold ? '@group(0) @binding(6) var<storage, read> Cs: array<vec4f>;' : ''}
${epi.endsWith('B') ? '@group(0) @binding(5) var<storage, read> Bv: array<vec4f>;' : ''}
var<workgroup> xs: array<f32, ${M * XC}>;
var<workgroup> lr: array<f32, 256>;
var<workgroup> mr: array<vec2f, 16>;
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) sgs: u32) {
${ln ? lnPro(M, K, eps) : ''}
  let sid = li / ${SGS}u; let col4 = wg.x * ${NSG}u + sid; let live = col4 < N4 && sgs == ${SGS}u;
${ms.map((m) => `  var a${m} = vec4f(0.0);`).join('\n')}
${xg ? `  if (live) { for (var k = lane; k < ${K}u; k += ${SGS}u) { let w = vec4f(W[col4 * ${K}u + k]);${ln && !fold ? ' let g = LG[k];' : ''}
${ms.map((m) => `      a${m} = fma(vec4f(${ln && !fold ? `(xin[${m * K}u + k] - mr[${m}].x) * (mr[${m}].y * g)` : `xin[${m * K}u + k]`}), w, a${m});`).join('\n')}
  } }` : ''}
  for (var k0 = 0u; k0 < ${xg ? 0 : K}u; k0 += ${XC}u) {
    for (var e = li; e < ${M * XC}u; e += 256u) { let m = e / ${XC}u; let k = k0 + e % ${XC}u; let x = xin[m * ${K}u + k];
      xs[e] = ${ln && !fold ? '(x - mr[m].x) * mr[m].y * LG[k]' : 'x'}; }
    workgroupBarrier();
    if (live) { for (var kk = lane; kk < ${XC}u; kk += ${SGS}u) { let w = vec4f(W[col4 * ${K}u + k0 + kk]);
${ms.map((m) => `      a${m} = fma(vec4f(xs[${m * XC}u + kk]), w, a${m});`).join('\n')}
    } }
    workgroupBarrier();
  }
${ms.map((m) => `  { let v = ${fold ? `(subgroupAdd(a${m}) - vec4f(mr[${m}].x) * Cs[min(col4, N4 - 1u)]) * mr[${m}].y` : `subgroupAdd(a${m})`}; if (lane == 0u && live) { ${write(m)} } }`).join('\n')}
}`;
}
// E377 vectorised-k subgroup GEMM (gemmK 'sgv'): lane owns k4 = lane + 32 i; W packed per col4 k-contiguous. Dims-free.
export function smallGemmV({ M, K, N, TY = 'f16', ln = false, epi = 'plain', eps = 1e-5 }) {
  const N4 = N / 4, K4 = K / 4, ms = [...Array(M).keys()], fold = ln, write = writeEpi(epi);
  if (K % 4) throw new Error('K % 4');
  const yT = epi === 'swigluB' ? 'vec2f' : 'vec4f';
  return /* wgsl */ `
enable f16;
enable subgroups;
const N4: u32 = ${N4}u;
@group(0) @binding(0) var<storage, read> xin: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<vec4<${TY}>>;
@group(0) @binding(2) var<storage, read_write> y: array<${yT}>;
${fold ? '@group(0) @binding(6) var<storage, read> Cs: array<vec4f>;' : ''}
${epi.endsWith('B') ? '@group(0) @binding(5) var<storage, read> Bv: array<vec4f>;' : ''}
var<workgroup> lr: array<f32, 256>;
var<workgroup> mr: array<vec2f, 16>;
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) sgs: u32) {
${fold ? `  { let m = li / 16u; let j = li % 16u;
    var s = 0.0; if (m < ${M}u) { for (var k = j; k < ${K4}u; k += 16u) { let v = xin[m * ${K4}u + k]; s += (v.x + v.y) + (v.z + v.w); } } lr[li] = s; workgroupBarrier();
    for (var r = 8u; r > 0u; r >>= 1u) { if (j < r) { lr[li] += lr[li + r]; } workgroupBarrier(); }
    let mean = lr[m * 16u] / ${K}.0; workgroupBarrier();
    var q = 0.0; if (m < ${M}u) { for (var k = j; k < ${K4}u; k += 16u) { let d = xin[m * ${K4}u + k] - vec4f(mean); q += dot(d, d); } } lr[li] = q; workgroupBarrier();
    for (var r = 8u; r > 0u; r >>= 1u) { if (j < r) { lr[li] += lr[li + r]; } workgroupBarrier(); }
    if (j == 0u) { mr[m] = vec2f(mean, inverseSqrt(lr[m * 16u] / ${K}.0 + ${eps.toExponential(6)})); }
    workgroupBarrier(); }` : ''}
  let sid = li / 32u; let col4 = wg.x * 8u + sid; let live = col4 < N4 && sgs == 32u;
${ms.map((m) => `  var a${m} = vec4f(0.0);`).join('\n')}
  if (live) { for (var k4 = lane; k4 < ${K4}u; k4 += 32u) { let wb = col4 * ${K}u + 4u * k4;
    let w0 = vec4f(W[wb]); let w1 = vec4f(W[wb + 1u]); let w2 = vec4f(W[wb + 2u]); let w3 = vec4f(W[wb + 3u]);
${ms.map((m) => `    { let xv = xin[${m * K4}u + k4]; a${m} = fma(vec4f(xv.x), w0, a${m}); a${m} = fma(vec4f(xv.y), w1, a${m}); a${m} = fma(vec4f(xv.z), w2, a${m}); a${m} = fma(vec4f(xv.w), w3, a${m}); }`).join('\n')}
  } }
${ms.map((m) => `  { let v = ${fold ? `(subgroupAdd(a${m}) - vec4f(mr[${m}].x) * Cs[min(col4, N4 - 1u)]) * mr[${m}].y` : `subgroupAdd(a${m})`}; if (lane == 0u && live) { ${write(m)} } }`).join('\n')}
}`;
}
const packSG = (Wkn, K, N) => { const N4 = N / 4, o = new Float32Array(K * N); for (let c = 0; c < N4; c++) for (let k = 0; k < K; k++) for (let q = 0; q < 4; q++) o[(c * K + k) * 4 + q] = Wkn[k * N + c * 4 + q]; return o; };

// RoPE + cache write + causal self-attention for one (head, stream); WG 64. QKV [M][3H]; caches [M][ML][H] per layer.
const selfAttn = (D, M, ML) => { const { H, HD, ROT } = D, QKVN = 3 * H, RP = ROT / 2, SCALE = scaleOf(D); return /* wgsl */ `
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read> CS: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> Kc: array<f32>;
@group(0) @binding(3) var<storage, read_write> Vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@group(0) @binding(5) var<storage, read> pos: array<u32>;
var<workgroup> qs: array<f32, ${HD}>;
var<workgroup> sc: array<f32, ${ML}>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; let m = wg.y; let p = pos[m]; let qb = m * ${QKVN}u + h * ${HD}u; let cb = m * ${ML}u * ${H}u + h * ${HD}u;
  if (li < ${HD / 2}u) {
    var q0 = QKV[qb + 2u * li]; var q1 = QKV[qb + 2u * li + 1u]; var k0 = QKV[qb + ${H}u + 2u * li]; var k1 = QKV[qb + ${H + 1}u + 2u * li];
    if (li < ${RP}u) { let cs = CS[p * ${RP}u + li]; let a = q0; q0 = a * cs.x - q1 * cs.y; q1 = q1 * cs.x + a * cs.y; let b = k0; k0 = b * cs.x - k1 * cs.y; k1 = k1 * cs.x + b * cs.y; }
    qs[2u * li] = q0 * ${SCALE}; qs[2u * li + 1u] = q1 * ${SCALE};
    let o = cb + p * ${H}u + 2u * li; Kc[o] = k0; Kc[o + 1u] = k1; Vc[o] = QKV[qb + ${2 * H}u + 2u * li]; Vc[o + 1u] = QKV[qb + ${2 * H + 1}u + 2u * li];
  }
  storageBarrier(); workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j <= p; j += 64u) { var s = 0.0; for (var d = 0u; d < ${HD}u; d++) { s += qs[d] * Kc[cb + j * ${H}u + d]; } sc[j] = s; mx = max(mx, s); }
  red[li] = mx; workgroupBarrier();
  for (var r = 32u; r > 0u; r >>= 1u) { if (li < r) { red[li] = max(red[li], red[li + r]); } workgroupBarrier(); }
  mx = red[0]; workgroupBarrier();
  var z = 0.0; for (var j = li; j <= p; j += 64u) { let e = exp(sc[j] - mx); sc[j] = e; z += e; }
  red[li] = z; workgroupBarrier();
  for (var r = 32u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  if (li < ${HD}u) { var a = 0.0; for (var j = 0u; j <= p; j++) { a += sc[j] * Vc[cb + j * ${H}u + li]; } O[m * ${H}u + h * ${HD}u + li] = a / red[0]; }
}`; };

// P · V tail shared by the cross-attention kernels: 4 key groups × HD dims (needs 4 · HD ≤ 256).
const pvTail = (D, vIndex) => { const { H, HD } = D; return `
  var a = 0.0; let g = li / ${HD}u; let d = li % ${HD}u;
  if (g < 4u) { for (var j = g; j < T; j += 4u) { a += sc[j] * f32(CKV[${vIndex}]); } }
  red[li] = a; workgroupBarrier();
  if (li < ${HD}u) { O[m * ${H}u + h * ${HD}u + li] = (red[li] + red[li + ${HD}u] + red[li + ${2 * HD}u] + red[li + ${3 * HD}u]) / zt; }`; };
const softTail = `
  red[li] = mx; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] = max(red[li], red[li + r]); } workgroupBarrier(); }
  mx = red[0]; workgroupBarrier();
  var z = 0.0; for (var j = li; j < T; j += 256u) { let e = exp(sc[j] - mx); sc[j] = e; z += e; }
  red[li] = z; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let zt = red[0]; workgroupBarrier();`;
// cross-attention, layout f32: CKV [M][TM][L · 2H] (k then v per layer). WG 256.
const crossAttn = (D, M, TM, LOFF, CT) => { const { H, HD } = D, CKVN = D.L * 2 * H, SCALE = scaleOf(D); return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> CKV: array<${CT}>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<storage, read> Tl: array<u32>;
var<workgroup> qs: array<f32, ${HD}>;
var<workgroup> sc: array<f32, ${TM}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; let m = wg.y; let T = Tl[m]; let kb = m * ${TM}u * ${CKVN}u + ${LOFF}u + h * ${HD}u;
  if (li < ${HD}u) { qs[li] = Q[m * ${H}u + h * ${HD}u + li] * ${SCALE}; }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < T; j += 256u) { var s = 0.0; let o = kb + j * ${CKVN}u; for (var d = 0u; d < ${HD}u; d++) { s += qs[d] * f32(CKV[o + d]); } sc[j] = s; mx = max(mx, s); }
${softTail}
${pvTail(D, `kb + ${H}u + j * ${CKVN}u + d`)}
}`; };
// E373 layout 'f16t': per (layer, stream, head) Kᵀ [HD][TM] then (after all K) V [TM][HD], f16.
const ckvRepack = (D, M, TM) => { const { H, NH, HD, L } = D, CKVN = L * 2 * H; return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read_write> D: array<f16>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 256u; if (i >= ${M * TM * CKVN}u) { return; }
  let r = i / ${CKVN}u; let c = i % ${CKVN}u; let m = r / ${TM}u; let j = r % ${TM}u;
  let l = c / ${2 * H}u; let w = c % ${2 * H}u; let h = (w % ${H}u) / ${HD}u; let d = w % ${HD}u; let blk = (l * ${M}u + m) * ${NH}u + h;
  if (w < ${H}u) { D[blk * ${HD * TM}u + d * ${TM}u + j] = f16(S[i]); } else { D[${L * M * NH * HD * TM}u + blk * ${HD * TM}u + j * ${HD}u + d] = f16(S[i]); }
}`; };
const crossAttnT = (D, M, TM, l) => { const { H, NH, HD, L } = D, SCALE = scaleOf(D); return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> CKV: array<f16>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<storage, read> Tl: array<u32>;
var<workgroup> qs: array<f32, ${HD}>;
var<workgroup> sc: array<f32, ${TM}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; let m = wg.y; let T = Tl[m]; let blk = (${l}u * ${M}u + m) * ${NH}u + h; let kb = blk * ${HD * TM}u; let vb = ${L * M * NH * HD * TM}u + kb;
  if (li < ${HD}u) { qs[li] = Q[m * ${H}u + h * ${HD}u + li] * ${SCALE}; }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < T; j += 256u) { var s = 0.0; for (var d = 0u; d < ${HD}u; d++) { s += qs[d] * f32(CKV[kb + d * ${TM}u + j]); } sc[j] = s; mx = max(mx, s); }
${softTail}
${pvTail(D, `vb + j * ${HD}u + d`)}
}`; };
// E374 layout 'dense': cross K / V written by the GEMM epilogue as f16: Kᵀ [l][h][d][RC], V [l][h][RC][d]; rows m + P.a.
// E880: CS = storage type of the dense cache ('f16' = rc; 'f32' = CT 'dense32')
const ckvEpiDense = (D, RC, CS = 'f16') => { const { H, NH, HD, L } = D; return `let l = n / ${2 * H}u; let w = n % ${2 * H}u; let h = (w % ${H}u) / ${HD}u; let d = w % ${HD}u; let mr = m + P.a;
      if (w < ${H}u) { Out[((l * ${NH}u + h) * ${HD}u + d) * ${RC}u + mr] = ${CS}(v); } else { Out[${L * NH * HD * RC}u + ((l * ${NH}u + h) * ${RC}u + mr) * ${HD}u + d] = ${CS}(v); }`; };
const crossAttnD = (D, RC, TMAX, l, CS = 'f16') => { const { H, NH, HD, L } = D, SCALE = scaleOf(D); return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> CKV: array<${CS}>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<storage, read> Tl: array<u32>;
@group(0) @binding(4) var<storage, read> Off: array<u32>;
var<workgroup> qs: array<f32, ${HD}>;
var<workgroup> sc: array<f32, ${TMAX}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; let m = wg.y; let T = Tl[m]; let off = Off[m];
  let kb = (${l}u * ${NH}u + h) * ${HD * RC}u + off; let vb = ${L * NH * HD * RC}u + ((${l}u * ${NH}u + h) * ${RC}u + off) * ${HD}u;
  if (li < ${HD}u) { qs[li] = Q[m * ${H}u + h * ${HD}u + li] * ${SCALE}; }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < T; j += 256u) { var s = 0.0; for (var d = 0u; d < ${HD}u; d++) { s += qs[d] * f32(CKV[kb + d * ${RC}u + j]); } sc[j] = s; mx = max(mx, s); }
${softTail}
${pvTail(D, `vb + j * ${HD}u + d`)}
}`; };

// final LN prologue + x staged as vec4 (H / 4 per row) for the logits kernels.
const logitsPro = (D, M, eps) => { const { H } = D, H4 = H / 4; return `
  { let m = li / 16u; let j = li % 16u;
    var s = 0.0; if (m < ${M}u) { for (var k = j; k < ${H}u; k += 16u) { s += xin[m * ${H}u + k]; } } lr[li] = s; workgroupBarrier();
    for (var r = 8u; r > 0u; r >>= 1u) { if (j < r) { lr[li] += lr[li + r]; } workgroupBarrier(); }
    let mean = lr[m * 16u] / ${H}.0; workgroupBarrier();
    var q = 0.0; if (m < ${M}u) { for (var k = j; k < ${H}u; k += 16u) { let d = xin[m * ${H}u + k] - mean; q += d * d; } } lr[li] = q; workgroupBarrier();
    for (var r = 8u; r > 0u; r >>= 1u) { if (j < r) { lr[li] += lr[li + r]; } workgroupBarrier(); }
    if (j == 0u) { mr[m] = vec2f(mean, inverseSqrt(lr[m * 16u] / ${H}.0 + ${eps.toExponential(6)})); }
    workgroupBarrier(); }
  for (var e = li; e < ${M * H4}u; e += 256u) { let m = e / ${H4}u; let b = (e % ${H4}u) * 4u; let o = m * ${H}u + b;
    xs[e] = (vec4f(xin[o], xin[o + 1u], xin[o + 2u], xin[o + 3u]) - vec4f(mr[m].x)) * mr[m].y * vec4f(LG[b], LG[b + 1u], LG[b + 2u], LG[b + 3u]); }
  workgroupBarrier();`; };
// tied logits for M rows: 64 tokens per WG, 4 threads per token (each H / 16 vec4).
const logitsM = (D, M, eps, ET) => { const ms = [...Array(M).keys()], H4 = D.H / 4, V = D.V; if (H4 % 4) throw new Error('H / 4 % 4'); const KQ = H4 / 4; return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read> E: array<vec4<${ET}>>;
@group(0) @binding(2) var<storage, read_write> lg: array<f32>;
@group(0) @binding(4) var<storage, read> LG: array<f32>;
var<workgroup> xs: array<vec4f, ${M * H4}>;
var<workgroup> lr: array<f32, 256>;
var<workgroup> mr: array<vec2f, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
${logitsPro(D, M, eps)}
  let tok = wg.x * 64u + li / 4u; let part = li % 4u;
${ms.map((m) => `  var d${m} = 0.0;`).join('\n')}
  for (var k = 0u; k < ${KQ}u; k++) { let c = part * ${KQ}u + k; let w = vec4f(E[tok * ${H4}u + c]);
${ms.map((m) => `    d${m} += dot(xs[${m * H4}u + c], w);`).join('\n')}
  }
${ms.map((m) => `  lr[li] = d${m}; workgroupBarrier();
  if (part == 0u) { lg[${m}u * ${V}u + tok] = lr[li] + lr[li + 1u] + lr[li + 2u] + lr[li + 3u]; }
  workgroupBarrier();`).join('\n')}
}`; };
// E383: TPT tokens per thread, PT lanes per token (interleaved chunks), subgroupShuffleXor sums.
const logitsG = (D, M, eps, ET, TPT, PT) => { const ms = [...Array(M).keys()], ts = [...Array(TPT).keys()], G = 256 / PT, TW = G * TPT, H4 = D.H / 4, KI = H4 / PT, V = D.V;
  if (H4 % PT || V % TW) throw new Error('logitsG shape'); return /* wgsl */ `
enable f16;
enable subgroups;
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read> E: array<vec4<${ET}>>;
@group(0) @binding(2) var<storage, read_write> lg: array<f32>;
@group(0) @binding(4) var<storage, read> LG: array<f32>;
var<workgroup> xs: array<vec4f, ${M * H4}>;
var<workgroup> lr: array<f32, 256>;
var<workgroup> mr: array<vec2f, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
${logitsPro(D, M, eps)}
  let part = li % ${PT}u; let grp = li / ${PT}u; let t0 = wg.x * ${TW}u + grp;
${ts.map((t) => ms.map((m) => `  var d${t}_${m} = 0.0;`).join(' ')).join('\n')}
  for (var k = 0u; k < ${KI}u; k++) { let c = k * ${PT}u + part;
${ts.map((t) => `    let w${t} = vec4f(E[(t0 + ${t * G}u) * ${H4}u + c]);`).join('\n')}
${ms.map((m) => `    { let xv = xs[${m * H4}u + c];${ts.map((t) => ` d${t}_${m} += dot(xv, w${t});`).join('')} }`).join('\n')}
  }
${ts.map((t) => ms.map((m) => { let s = `  { var v = d${t}_${m};`; for (let o = PT >> 1; o >= 1; o >>= 1) s += ` v += subgroupShuffleXor(v, ${o}u);`; return s + ` if (part == 0u) { lg[${m}u * ${V}u + t0 + ${t * G}u] = v; } }`; }).join('\n')).join('\n')}
}`; };
// argmax per stream (first maximum wins), writes ids[pos + 1][m], bumps pos[m]. WG 256 per stream.
const argmaxK = (D, M) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read_write> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> pos: array<u32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x; var v = -3.0e38; var ix = 0u;
  for (var t = li; t < ${D.V}u; t += 256u) { let x = lg[m * ${D.V}u + t]; if (x > v) { v = x; ix = t; } }
  bv[li] = v; bi[li] = ix; workgroupBarrier();
  for (var r = 128u; r > 0u; r >>= 1u) { if (li < r) { let ov = bv[li + r]; let oi = bi[li + r]; if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; } } workgroupBarrier(); }
  if (li == 0u) { let p = pos[m]; ids[(p + 1u) * ${M}u + m] = bi[0]; pos[m] = p + 1u; }
}`;
// X[m] = E[ids[pos[m]][m]] (f16 → f32). WG H / 4 per stream.
const embedK = (D, M, ET) => { const H4 = D.H / 4; return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> E: array<vec4<${ET}>>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> pos: array<u32>;
@group(0) @binding(3) var<storage, read_write> X: array<vec4f>;
@compute @workgroup_size(${H4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x; let t = ids[pos[m] * ${M}u + m]; X[m * ${H4}u + li] = vec4f(E[t * ${H4}u + li]);
}`; };

// --- host ----------------------------------------------------------------------------------------------------------
export function createDecoder(dev, WD, { dims = BASE_DEC_DIMS, M, ML, TM, TY = 'f16', CT = 'f32', eps = 1e-5, C4 = {}, gemmK = 'red', RC = 8192, TMAX = 1536, LG = M > 1 ? '4x4' : 'v0' } = {}) {
  const D = dims, { H, NH, HD, ROT, FF, L, V } = D, QKVN = 3 * H, CKVN = L * 2 * H, RP = ROT / 2;
  if (H !== NH * HD || H % D.KC || FF % D.KC || 4 * HD > 256 || HD > 64 || H / 4 > 256) throw new Error('decoder dims');
  const U = GPUBufferUsage, mk = (size) => dev.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage: U.STORAGE | U.COPY_DST | U.COPY_SRC });
  const up = (arr) => { const b = mk(arr.byteLength); dev.queue.writeBuffer(b, 0, arr); return b; };
  const wUp = (f32) => up(TY === 'f16' ? new Float16Array(f32) : f32);
  /* E882: as moont_enc.js — strip `enable f16;` when the device lacks shader-f16 (all-f32 configs only) */
  const noF16 = !dev.features.has('shader-f16'), src = (c) => noF16 ? c.replace(/enable f16;\n/g, '') : c;
  const pipes = new Map(), pipe = (code) => { if (!pipes.has(code)) pipes.set(code, dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: src(code) }), entryPoint: 'main' } })); return pipes.get(code); };
  const bg = (pl, ents) => bindGroup(dev, 'Moonshine', { layout: pl.getBindGroupLayout(0), entries: ents.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
  const G = (n) => WD.get(n), mmW = (k) => { const e = WD.mm[k]; if (!e) throw new Error('no matmul ' + k); return WD.get(e.w); }, mmB = (k) => WD.get(WD.mm[k].b);
  const xB = mk(M * H * 4), qkvB = mk(M * QKVN * 4), oB = mk(M * H * 4), qcB = mk(M * H * 4), fB = mk(M * FF * 4), lgB = mk(M * V * 4);
  const idsB = mk((ML + 1) * M * 4), posB = mk(M * 4), TlB = mk(M * 4);
  const dense = CT === 'dense' || CT === 'dense32', CS = CT === 'dense32' ? 'f32' : 'f16'; if (dense) TM = 0;
  const encB = mk((dense ? RC : M * TM) * H * 4), ckvB = dense ? null : mk(M * TM * CKVN * 4), ckvH = CT === 'f16t' ? mk(M * TM * CKVN * 2) : dense ? mk(RC * CKVN * (CS === 'f32' ? 4 : 2)) : null;
  const offB = mk(M * 4);
  const Kc = [], Vc = []; for (let l = 0; l < L; l++) { Kc.push(mk(M * ML * H * 4)); Vc.push(mk(M * ML * H * 4)); }
  const cs = new Float32Array(ML * ROT); for (let p = 0; p < ML; p++) for (let i = 0; i < RP; i++) { const f = p / Math.pow(D.theta, (2 * i) / ROT); cs[(p * RP + i) * 2] = Math.cos(f); cs[(p * RP + i) * 2 + 1] = Math.sin(f); }
  const csB = up(cs);
  const EB = wUp(G('model.decoder.embed_tokens.weight'));
  const cg = gemm({ N: CKVN, K: H, loadA: dense ? `return A[(m + P.a) * ${H}u + k];` : `return A[m * ${H}u + k];`, epi: dense ? ckvEpiDense(D, RC, CS) : EPI.plain, TY });
  if (dense && CS === 'f16') cg.code = cg.code.replace('Out: array<f32>', 'Out: array<f16>');
  if (CT !== 'f32' && CT !== 'f16t' && !dense) throw new Error('CT f32 | f16t | dense');
  const rpPl = CT === 'f16t' ? pipe(ckvRepack(D, M, TM)) : null, rpBg = rpPl ? bg(rpPl, [[0, ckvB], [1, ckvH]]) : null;
  const rpN = Math.ceil(M * TM * CKVN / 256), rpGrid = [Math.min(65535, rpN), Math.ceil(rpN / 65535)];
  const cw = new Float32Array(cg.KP * cg.NP);
  for (let l = 0; l < L; l++) { const k = mmW(`layers.${l}/encoder_attn/k_proj`), v = mmW(`layers.${l}/encoder_attn/v_proj`);
    for (let r = 0; r < H; r++) { cw.set(k.subarray(r * H, r * H + H), r * cg.NP + l * 2 * H); cw.set(v.subarray(r * H, r * H + H), r * cg.NP + l * 2 * H + H); } }
  const cPl = pipe(cg.code), cU = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }), dmy = mk(16), dmy2 = mk(16);
  const cwB = wUp(cw), cBg = bg(cPl, [[0, encB], [1, cwB], [2, dmy], [3, dmy2], [4, dense ? ckvH : ckvB], [5, cU]]);
  const SR = dense ? Math.floor(RC / M) : 0;
  const sU = dense ? Array.from({ length: M }, () => dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST })) : [];
  const sBg = sU.map((u) => bg(cPl, [[0, encB], [1, cwB], [2, dmy], [3, dmy2], [4, ckvH], [5, u]]));
  const steps = [], lnHost = new Map();
  const sg = (spec, Wf32, ents) => {
    if (gemmK === 'sgv' && !spec.ln) { const pl = pipe(smallGemmV({ M, TY, eps, ...spec })); steps.push({ pl, bg: bg(pl, [[1, wUp(packSG(Wf32, spec.K, spec.N))], ...ents]), grid: [Math.ceil(spec.N / 4 / 8), 1] }); return; }
    if ((gemmK === 'sgf' || gemmK === 'sgv') && spec.ln) {
      const gB = ents.find((e) => e[0] === 4)[1], g = lnHost.get(gB), Wf = new Float32Array(Wf32.length);
      for (let k = 0; k < spec.K; k++) for (let n = 0; n < spec.N; n++) Wf[k * spec.N + n] = Wf32[k * spec.N + n] * g[k];
      const Wr = TY === 'f16' ? Float32Array.from(new Float16Array(Wf)) : Wf, Cs = new Float64Array(spec.N);
      for (let k = 0; k < spec.K; k++) for (let n = 0; n < spec.N; n++) Cs[n] += Wr[k * spec.N + n];
      const pl = pipe(gemmK === 'sgv' ? smallGemmV({ M, TY, eps, ...spec }) : smallGemmSG({ D, M, TY, eps, xg: true, fold: true, ...spec }));
      steps.push({ pl, bg: bg(pl, [[1, wUp(packSG(Wf, spec.K, spec.N))], [6, up(Float32Array.from(Cs))], ...ents.filter((e) => e[0] !== 4)]), grid: [Math.ceil(spec.N / 4 / 8), 1] }); return; }
    if (gemmK === 'sg' || gemmK === 'sgx' || gemmK === 'sgf') { const pl = pipe(smallGemmSG({ D, M, TY, eps, xg: gemmK !== 'sg', ...spec })); steps.push({ pl, bg: bg(pl, [[1, wUp(packSG(Wf32, spec.K, spec.N))], ...ents]), grid: [Math.ceil(spec.N / 4 / 8), 1] }); return; }
    const c4 = C4[spec.kind] || 8, pl = pipe(smallGemm({ D, M, C4: c4, TY, eps, ...spec })); steps.push({ pl, bg: bg(pl, [[1, wUp(Wf32)], ...ents]), grid: [Math.ceil(spec.N / 4 / c4), 1] }); };
  { const pl = pipe(embedK(D, M, TY)); steps.push({ pl, bg: bg(pl, [[0, EB], [1, idsB], [2, posB], [3, xB]]), grid: [M, 1] }); }
  const saPl = pipe(selfAttn(D, M, ML));
  for (let l = 0; l < L; l++) {
    const P = `layers.${l}/`, LN = (n) => { const a = G(`model.decoder.layers.${l}.${n}.weight`), b = up(a); lnHost.set(b, a); return b; };
    const q = mmW(P + 'self_attn/q_proj'), k = mmW(P + 'self_attn/k_proj'), v = mmW(P + 'self_attn/v_proj'), cat = new Float32Array(H * QKVN);
    for (let r = 0; r < H; r++) { cat.set(q.subarray(r * H, r * H + H), r * QKVN); cat.set(k.subarray(r * H, r * H + H), r * QKVN + H); cat.set(v.subarray(r * H, r * H + H), r * QKVN + 2 * H); }
    sg({ kind: 'qkv', K: H, N: QKVN, ln: true }, cat, [[0, xB], [2, qkvB], [4, LN('input_layernorm')]]);
    steps.push({ pl: saPl, bg: bg(saPl, [[0, qkvB], [1, csB], [2, Kc[l]], [3, Vc[l]], [4, oB], [5, posB]]), grid: [NH, M] });
    sg({ kind: 'o', K: H, N: H, epi: 'resid' }, mmW(P + 'self_attn/dense'), [[0, oB], [2, xB]]);
    sg({ kind: 'cq', K: H, N: H, ln: true }, mmW(P + 'encoder_attn/q_proj'), [[0, xB], [2, qcB], [4, LN('post_attention_layernorm')]]);
    if (dense) { const pl = pipe(crossAttnD(D, RC, TMAX, l, CS)); steps.push({ pl, bg: bg(pl, [[0, qcB], [1, ckvH], [2, oB], [3, TlB], [4, offB]]), grid: [NH, M] }); }
    else { const pl = pipe(ckvH ? crossAttnT(D, M, TM, l) : crossAttn(D, M, TM, l * 2 * H, 'f32')); steps.push({ pl, bg: bg(pl, [[0, qcB], [1, ckvH || ckvB], [2, oB], [3, TlB]]), grid: [NH, M] }); }
    sg({ kind: 'co', K: H, N: H, epi: 'resid' }, mmW(P + 'encoder_attn/dense'), [[0, oB], [2, xB]]);
    { const W = mmW(P + 'mlp/up_proj'), b = mmB(P + 'mlp/up_proj'), Wi = new Float32Array(H * 2 * FF), bi = new Float32Array(2 * FF);
      for (let r = 0; r < H; r++) for (let i = 0; i < FF; i++) { Wi[r * 2 * FF + 2 * i] = W[r * 2 * FF + i]; Wi[r * 2 * FF + 2 * i + 1] = W[r * 2 * FF + FF + i]; }
      for (let i = 0; i < FF; i++) { bi[2 * i] = b[i]; bi[2 * i + 1] = b[FF + i]; }
      sg({ kind: 'up', K: H, N: 2 * FF, ln: true, epi: 'swigluB' }, Wi, [[0, xB], [2, fB], [4, LN('final_layernorm')], [5, up(bi)]]); }
    sg({ kind: 'down', K: FF, N: H, epi: 'residB' }, mmW(P + 'mlp/down_proj'), [[0, fB], [2, xB], [5, up(mmB(P + 'mlp/down_proj'))]]);
  }
  { const [lt, lp] = LG === 'v0' ? [0, 0] : LG.split('x').map(Number);
    const pl = pipe(LG === 'v0' ? logitsM(D, M, eps, TY) : logitsG(D, M, eps, TY, lt, lp));
    steps.push({ pl, bg: bg(pl, [[0, xB], [1, EB], [2, lgB], [4, up(G('model.decoder.norm.weight'))]]), grid: [LG === 'v0' ? V / 64 : V / (256 / lp * lt), 1] }); }
  { const pl = pipe(argmaxK(D, M)); steps.push({ pl, bg: bg(pl, [[0, lgB], [1, idsB], [2, posB]]), grid: [M, 1] }); }
  return {
    M, ML, TM, H, idsB, lgB, posB, dispatches: steps.length, ckvBytes: M * TM * CKVN * 4,
    setup(enc, srcs) {
      if (srcs.length > M) throw new Error('too many streams');
      const Tl = new Uint32Array(M), ids0 = new Uint32Array(M).fill(1);
      const Off = new Uint32Array(M); let rows = 0;
      for (const [m, s] of srcs.entries()) { if (dense ? s.T > TMAX : s.T > TM) throw new Error('T too long'); Tl[m] = s.T; Off[m] = dense ? rows : m * TM; rows += s.T; }
      if (dense && rows > RC) throw new Error(`batch rows ${rows} > RC ${RC}`);
      for (let m = srcs.length; m < M; m++) Tl[m] = 1;
      const R = dense ? rows : M * TM;
      dev.queue.writeBuffer(TlB, 0, Tl); dev.queue.writeBuffer(offB, 0, Off); dev.queue.writeBuffer(posB, 0, new Uint32Array(M)); dev.queue.writeBuffer(idsB, 0, ids0);
      dev.queue.writeBuffer(cU, 0, new Uint32Array([R, 0, 0, 0]));
      if (!dense) enc.clearBuffer(encB);
      for (const [m, s] of srcs.entries()) enc.copyBufferToBuffer(s.buf, s.off || 0, encB, Off[m] * H * 4, s.T * H * 4);
      const ps = enc.beginComputePass({ label: 'Moonshine Tiny cross KV' }); ps.setPipeline(cPl); ps.setBindGroup(0, cBg); ps.dispatchWorkgroups(cg.NP / 64, Math.ceil(R / 64));
      if (rpPl) { ps.setPipeline(rpPl); ps.setBindGroup(0, rpBg); ps.dispatchWorkgroups(rpGrid[0], rpGrid[1]); }
      ps.end();
    },
    SR,
    fillSlot(enc, s, src) {
      if (!dense) throw new Error('fillSlot needs CT dense'); if (src.T > SR || src.T > TMAX) throw new Error('T > slot rows');
      const r0 = s * SR, u32 = (v) => new Uint32Array([v]);
      dev.queue.writeBuffer(TlB, s * 4, u32(src.T)); dev.queue.writeBuffer(offB, s * 4, u32(r0));
      dev.queue.writeBuffer(posB, s * 4, u32(0)); dev.queue.writeBuffer(idsB, s * 4, u32(1));
      dev.queue.writeBuffer(sU[s], 0, new Uint32Array([src.T, 0, r0, 0]));
      enc.copyBufferToBuffer(src.buf, src.off || 0, encB, r0 * H * 4, src.T * H * 4);
      const ps = enc.beginComputePass({ label: 'Moonshine Tiny cross KV' }); ps.setPipeline(cPl); ps.setBindGroup(0, sBg[s]); ps.dispatchWorkgroups(cg.NP / 64, Math.ceil(src.T / 64)); ps.end();
    },
    idle(s) { dev.queue.writeBuffer(TlB, s * 4, new Uint32Array([1])); dev.queue.writeBuffer(offB, s * 4, new Uint32Array([s * SR])); dev.queue.writeBuffer(posB, s * 4, new Uint32Array([0])); },
    kinds: ['embed', ...Array(L).fill(['qkv', 'sattn', 'o', 'cq', 'cattn', 'co', 'up', 'down']).flat(), 'logits', 'argmax'],
    stepOnly(enc, n, kind) {
      const ks = this.kinds, ps = enc.beginComputePass();
      for (let i = 0; i < n; i++) for (const [j, s] of steps.entries()) if (ks[j] === kind) { ps.setPipeline(s.pl); ps.setBindGroup(0, s.bg); ps.dispatchWorkgroups(s.grid[0], s.grid[1]); }
      ps.end();
    },
    step(enc, n = 1) {
      const ps = enc.beginComputePass({ label: 'Moonshine Tiny decoder' });
      for (let i = 0; i < n; i++) for (const s of steps) { ps.setPipeline(s.pl); ps.setBindGroup(0, s.bg); ps.dispatchWorkgroups(s.grid[0], s.grid[1]); }
      ps.end();
    },
  };
}
