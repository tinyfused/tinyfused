// Moonshine encoder attention as GEMMs (E363): S = (RoPE(Q)·s) · RoPE(K)ᵀ per head, row softmax in place, O = P · V.
// Same 64×64 tile as moon_enc.js gemm; shapes from a uniform {T, Tp (T rounded up to 64), KPv (T rounded up to 8),
// x = the clip's first row in stacked QKV / O (E376; 0 for a single clip)}.
// Buffers: QKV [T][1248]; KT [8][56][Tp] (rows 52..55 stay zero); Vp [8][Tp][64] (cols 52..63 stay zero); S [8][Tp][Tp].
// SPDX-License-Identifier: MIT
const SCALE = (1 / Math.sqrt(52)).toPrecision(9);
const rows = (R, f) => Array.from({ length: R }, (_, r) => f(r)).join('\n');
const UNI = `struct Pa { T: u32, Tp: u32, KPv: u32, x: u32 }
@group(0) @binding(5) var<uniform> P: Pa;`;
// pack K (rotated) transposed and V padded. One thread per (j, h, pair p < 26). Dispatch ceil(T · 208 / 64).
export const kvPack = `
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read> CS: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> KT: array<f32>;
@group(0) @binding(3) var<storage, read_write> Vp: array<f32>;
${UNI}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= P.T * 208u) { return; }
  let j = i / 208u; let r = i % 208u; let h = r / 26u; let p = r % 26u; let base = (P.x + j) * 1248u + h * 52u + 2u * p;
  var k0 = QKV[416u + base]; var k1 = QKV[417u + base];
  if (p < 16u) { let cs = CS[j * 16u + p]; let a = k0; k0 = a * cs.x - k1 * cs.y; k1 = k1 * cs.x + a * cs.y; }
  KT[(h * 56u + 2u * p) * P.Tp + j] = k0; KT[(h * 56u + 2u * p + 1u) * P.Tp + j] = k1;
  Vp[(h * P.Tp + j) * 64u + 2u * p] = QKV[832u + base]; Vp[(h * P.Tp + j) * 64u + 2u * p + 1u] = QKV[833u + base];
}`;
// mode 'qk': A = rotated, scaled Q from QKV (loadA), W = KT[z] (NP4 = Tp / 4, 7 k-steps of 8), Out = S[z][m][n], n < T.
// mode 'pv': A = S[z] rows (k < T), W = Vp[z] (NP4 16), k-loop to KPv, Out = O[m][z · 52 + n], n < 52.
export function attGemm(mode) {
  const QK = mode === 'qk', KS = 8;
  let fma = ''; for (let r = 0; r < 4; r++) fma += `      c${r}0 = fma(vec4f(a[${r}]), b0, c${r}0); c${r}1 = fma(vec4f(a[${r}]), b1, c${r}1);\n`;
  let out = '';
  for (let r = 0; r < 4; r++) for (let hh = 0; hh < 2; hh++) for (let q = 0; q < 4; q++)
    out += `  { let m = m0 + ty * 4u + ${r}u; let n = n0 + tx * 4u + ${hh * 32 + q}u; let v = c${r}${hh}.${'xyzw'[q]}; if (m < P.T && n < ${QK ? 'P.T' : '52u'}) { ${QK ? 'Out[(z * P.Tp + m) * P.Tp + n] = v;' : 'Out[(P.x + m) * 416u + z * 52u + n] = v;'} } }\n`;
  return `
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<vec4f>;
@group(0) @binding(2) var<storage, read> CS: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
${UNI}
var<workgroup> As: array<vec4f, ${KS * 16}>;
var<workgroup> Bs: array<vec4f, ${KS * 16}>;
fn loadA(m: u32, k: u32, z: u32) -> f32 {
  ${QK ? `if (m >= P.T || k >= 52u) { return 0.0; }
  let x = A[(P.x + m) * 1248u + z * 52u + k];
  if (k >= 32u) { return x * ${SCALE}; }
  let xp = A[(P.x + m) * 1248u + z * 52u + (k ^ 1u)]; let cs = CS[m * 16u + k / 2u];
  return select(x * cs.x + xp * cs.y, x * cs.x - xp * cs.y, (k & 1u) == 0u) * ${SCALE};`
  : `if (m >= P.T || k >= P.T) { return 0.0; } return A[(z * P.Tp + m) * P.Tp + k];`}
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  _ = CS[0];
  let tx = li % 8u; let ty = li / 8u; let z = wg.z;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let NP4 = ${QK ? 'P.Tp / 4u' : '16u'}; let wOff = ${QK ? 'z * 56u * NP4' : 'z * P.Tp * 16u'}; let KP = ${QK ? '56u' : 'P.KPv'};
${rows(4, (r) => `  var c${r}0 = vec4f(0.0); var c${r}1 = vec4f(0.0);`)}
  for (var k0 = 0u; k0 < KP; k0 += ${KS}u) {
    { let g = li / 8u; let kv = li % 8u; let mm = m0 + g * 4u;
      As[kv * 16u + g] = vec4f(loadA(mm, k0 + kv, z), loadA(mm + 1u, k0 + kv, z), loadA(mm + 2u, k0 + kv, z), loadA(mm + 3u, k0 + kv, z)); }
    { let kk = li / 16u; let cg = li % 16u; Bs[li] = W[wOff + (k0 + kk) * NP4 + n0 / 4u + cg]; }
    workgroupBarrier();
    for (var kk = 0u; kk < ${KS}u; kk++) {
      let a = As[kk * 16u + ty]; let b0 = Bs[kk * 16u + tx]; let b1 = Bs[kk * 16u + tx + 8u];
${fma}    }
    workgroupBarrier();
  }
${out}}`;
}
// row softmax in place over j < T; WG 64 per (row t, head z). Dispatch (T, 8).
export const softmax = `
@group(0) @binding(0) var<storage, read_write> S: array<f32>;
${UNI}
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = (wg.y * P.Tp + wg.x) * P.Tp; let T = P.T;
  var m = -3.0e38; for (var j = li; j < T; j += 64u) { m = max(m, S[b + j]); } red[li] = m; workgroupBarrier();
  for (var r = 32u; r > 0u; r >>= 1u) { if (li < r) { red[li] = max(red[li], red[li + r]); } workgroupBarrier(); }
  let mx = red[0]; workgroupBarrier();
  var s = 0.0; for (var j = li; j < T; j += 64u) { let e = exp(S[b + j] - mx); S[b + j] = e; s += e; } red[li] = s; workgroupBarrier();
  for (var r = 32u; r > 0u; r >>= 1u) { if (li < r) { red[li] += red[li + r]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  for (var j = li; j < T; j += 64u) { S[b + j] = S[b + j] * inv; }
}`;
