// tinyfused Whisper (tiny.en) encoder kernels — WGSL generators.
// SPDX-License-Identifier: MIT
// GEMM = the embedders' gemmFallback (the lab's emb_kernels.js) with the inner loop byte-for-byte
// unchanged (E070: Tint / Apple are sensitive to loop shape); additions: `wf32` (W stored f32 — correctness arm F32X)
// and GELU in the epilogue. LayerNorm takes eps (Whisper 1e-5 read from the graph). Layouts: activations row-major
// [rows][channels] f32, rows padded to a multiple of 64 (dims.w = rows in use).

const sig = 'fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -80.0, 80.0))); }';
// erf by Abramowitz & Stegun 7.1.26 (|error| ≤ 1.5e-7); GELU(x) = x/2 · (1 + erf(x/√2)) (Whisper / HF "gelu").
const gelu = `fn erf_(x: f32) -> f32 {
  let s = sign(x); let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(a * a, 80.0));
  return s * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }`;

// fma GEMM Y = epi(X · W): X f32 [M][K], W [K][N] (f16, or f32 with wf32), 64×64 tile, K step 32, 128 threads.
// Dispatch (N/64, M/64, 1). Pt (binding 4) is referenced for split-K; bind any buffer when S = 1.
export function gemmFallback({ K, N, bias = false, act = 'none', resid = false, alpha = 1, h16 = false, wf32 = false }) {
  if (h16 && wf32) throw new Error('h16 needs f16 W');
  let decl = '', fma = '', flush = '';
  for (let i = 0; i < 8; i++) decl += `  var acc${i} = vec4f(0.0);\n`;
  if (h16) for (let i = 0; i < 8; i++) { decl += `  var hc${i} = vec4<f16>(0.0);\n`; flush += `      acc${i} += vec4f(hc${i}); hc${i} = vec4<f16>(0.0);\n`; }
  for (let u = 0; u < 4; u++) {
    const kr = `(kk + ${u}u) * 16u`;
    if (h16) {
      fma += `      { let a = As[${kr} + ty]; let b0 = Bs[${kr} + tx]; let b1 = Bs[${kr} + tx + 8u];\n`;
      for (let i = 0; i < 8; i++) fma += `        hc${i} = fma(vec4<f16>(a[${i >> 1}]), b${i & 1}, hc${i});\n`;
    } else {
      fma += `      { let a = As[${kr} + ty]; let b0 = vec4f(Bs[${kr} + tx]); let b1 = vec4f(Bs[${kr} + tx + 8u]);\n`;
      for (let i = 0; i < 8; i++) fma += `        acc${i} = fma(vec4f(a[${i >> 1}]), b${i & 1}, acc${i});\n`;
    }
    fma += '      }\n';
  }
  const AT = h16 ? 'vec4<f16>' : 'vec4f', WT = wf32 ? 'vec4f' : 'vec4<f16>', ac = (s) => (h16 ? `vec4<f16>(vec4f(${s}))` : `vec4f(${s})`);
  let wl = '', ws = '';
  for (let i = 0; i < 4; i++) { const e = `(li + ${128 * i}u)`; wl += `    let wb${i} = W[((k0 + ${e} / 16u) * N + n0) / 4u + ${e} % 16u];\n`; ws += `    Bs[${e}] = wb${i};\n`; }
  const actV = act === 'gelu' ? 'vec4f(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w))' : act === 'relu' ? 'max(v, vec4f(0.0))' : 'v';
  let epi = '', part = '';
  for (let i = 0; i < 8; i++) {
    const r = i >> 1, c = i & 1 ? '(c0 + 32u)' : 'c0';
    epi += `    if (m0 + r0 + ${r}u < rlim) { let idx = ((m0 + r0 + ${r}u) * N + ${c}) / 4u; var v = acc${i}${bias ? ` + B[${c} / 4u]` : ''}; v = ${actV}; ${resid ? `Y[idx] = Y[idx] + ${alpha.toFixed(6)} * v;` : 'Y[idx] = v;'} }\n`;
    part += `    if (m0 + r0 + ${r}u < rlim) { Pt[((base + m0 + r0 + ${r}u) * N + ${c}) / 4u] = acc${i}; }\n`;
  }
  return /* wgsl */ `
enable f16;
const K: u32 = ${K}u; const N: u32 = ${N}u;
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<${WT}>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<vec4f>;' : ''}
@group(0) @binding(4) var<storage, read_write> Pt: array<vec4f>;
@group(0) @binding(9) var<uniform> dims: vec4u;
var<workgroup> As: array<${AT}, 512>;
var<workgroup> Bs: array<${WT}, 512>;
${sig}
${gelu}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) nwg: vec3u) {
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let tx = li % 8u; let ty = li / 8u;
  let kPer = K / nwg.z; let kBeg = wg.z * kPer; let kEnd = kBeg + kPer;
  let rlim = dims.w;
  let r0 = ty * 4u; let live = m0 + r0 < rlim;
${decl}  for (var k0 = kBeg; k0 < kEnd; k0 += 32u) {
    let g = li / 8u; let kv = li % 8u;
    let x0 = X[((m0 + g * 4u) * K + k0) / 4u + kv]; let x1 = X[((m0 + g * 4u + 1u) * K + k0) / 4u + kv];
    let x2 = X[((m0 + g * 4u + 2u) * K + k0) / 4u + kv]; let x3 = X[((m0 + g * 4u + 3u) * K + k0) / 4u + kv];
${wl}    let k = kv * 4u;
    As[k * 16u + g] = ${ac('x0.x, x1.x, x2.x, x3.x')}; As[(k + 1u) * 16u + g] = ${ac('x0.y, x1.y, x2.y, x3.y')};
    As[(k + 2u) * 16u + g] = ${ac('x0.z, x1.z, x2.z, x3.z')}; As[(k + 3u) * 16u + g] = ${ac('x0.w, x1.w, x2.w, x3.w')};
${ws}    workgroupBarrier();
    if (live) {
      for (var kk = 0u; kk < 32u; kk += 4u) {
${fma}      }
${flush}    }
    workgroupBarrier();
  }
  let c0 = n0 + tx * 4u;
  if (nwg.z == 1u) {
${epi}  } else {
    let base = wg.z * nwg.y * 64u;
${part}  }
}`;
}

// LayerNorm over D channels into a separate output (pre-LN blocks keep the residual stream). Dispatch (rows).
const fold = (D4) => `if (li < 32u) { red[li] += ${Array.from({ length: D4 / 32 - 1 }, (_, k) => `red[li + ${32 * (k + 1)}u]`).join(' + ')}; }`;
export const layerNorm = (D, eps) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> G: array<vec4f>;
@group(0) @binding(2) var<storage, read> Bt: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4f>;
var<workgroup> red: array<f32, ${D / 4}>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x;
  let v = X[r * ${D / 4}u + li];
  red[li] = v.x + v.y + v.z + v.w;
  workgroupBarrier();
  ${fold(D / 4)}
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / ${D}.0;
  workgroupBarrier();
  let d = v - vec4f(mean);
  red[li] = dot(d, d);
  workgroupBarrier();
  ${fold(D / 4)}
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / ${D}.0 + ${eps.toExponential(8)});
  Y[r * ${D / 4}u + li] = d * inv * G[li] + Bt[li];
}`;

// conv1 im2col: mel [80][3000] (channel-major, the feature layout) → X1 [3000 (pad 3008)][256]:
// X1[t][c·3 + k] = mel[c][t + k − 1] (zero outside), columns 240..255 = 0. Dispatch (ceil(3000·256 / 256)).
export const im2col1 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> mel: array<f32>;
@group(0) @binding(1) var<storage, read_write> X1: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= 3000u * 256u) { return; }
  let t = i / 256u; let q = i % 256u;
  var v = 0.0;
  if (q < 240u) { let c = q / 3u; let k = q % 3u; let s = i32(t) + i32(k) - 1; if (s >= 0 && s < 3000) { v = mel[c * 3000u + u32(s)]; } }
  X1[i] = v;
}`;
// conv2 im2col (stride 2, pad 1): Y1 [3000][384] → X2 [1500 (pad 1536)][1152]: X2[t][c·3 + k] = Y1[2t + k − 1][c].
export const im2col2 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Y1: array<f32>;
@group(0) @binding(1) var<storage, read_write> X2: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= 1500u * 1152u) { return; }
  let t = i / 1152u; let q = i % 1152u; let c = q / 3u; let k = q % 3u;
  let s = i32(2u * t) + i32(k) - 1;
  var v = 0.0; if (s >= 0 && s < 3000) { v = Y1[u32(s) * 384u + c]; }
  X2[i] = v;
}`;
// copy (pos table → residual stream before the conv2 GEMM adds into it). Dispatch (ceil(n / 256)).
export const copy = /* wgsl */ `
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> Bo: array<f32>;
@group(0) @binding(2) var<uniform> P: vec4u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) { if (g.x < P.x) { Bo[g.x] = A[g.x]; } }`;

// encoder self-attention, f32 (correctness arm) or f16 operands (h16): E103 kernel F(BR, BC), one query row per thread,
// K / V tiles in workgroup memory, per-tile online softmax with exp2; scale = log2(e) · qscale (qscale read from the
// graph: the ONNX multiplies q_proj's output by it). qkv [rows][1152] = q | k | v (head h = cols 64h.. of each);
// out [rows][384]. Dispatch (ceil(T / BR), 6).
// E130 variants: refill = constant-trip K / V refill loop (same elements, bitwise); dot16 = score dot products summed
// by f16 dot() (h16 only; one conversion per 4 products; NOT bitwise — gated).
export function attention({ T = 1500, BR = 128, BC = 32, qscale, h16 = false, refill = false, dot16 = false }) {
  const ET = h16 ? 'vec4<f16>' : 'vec4f', cv = (s) => (h16 ? `vec4<f16>(${s})` : s);
  if (refill && (BC * 16) % BR) throw new Error('refill needs BC·16 % BR = 0');
  const loadBody = `let jj = j0 + e / 16u; let c = e % 16u; let jr = min(jj, ${T - 1}u);
      ks[e] = ${cv(`qkv[jr * 288u + 96u + h * 16u + c]`)};
      vs[e] = ${cv(`qkv[jr * 288u + 192u + h * 16u + c]`)};`;
  const load = refill ? `for (var r = 0u; r < ${(BC * 16) / BR}u; r++) { let e = li + ${BR}u * r;
      ${loadBody}
    }` : `for (var e = li; e < ${BC * 16}u; e += ${BR}u) {
      ${loadBody}
    }`;
  const score = dot16 && h16 ? `var sc = 0.0;
      for (var c = 0u; c < 16u; c++) { sc += f32(dot(qr[c], ks[jj * 16u + c])); }
      sc *= SC;` : `var d = vec4f(0.0);
      for (var c = 0u; c < 16u; c++) { d += vec4f(qr[c] * ks[jj * 16u + c]); }
      var sc = (d.x + d.y + d.z + d.w) * SC;`;
  return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
var<workgroup> ks: array<${ET}, ${BC * 16}>;
var<workgroup> vs: array<${ET}, ${BC * 16}>;
const SC: f32 = ${(Math.LOG2E * qscale).toPrecision(17)};
@compute @workgroup_size(${BR})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let i = wg.x * ${BR}u + li; let valid = i < ${T}u;
  var qr: array<${ET}, 16>;
  for (var c = 0u; c < 16u; c++) { qr[c] = ${cv(`qkv[min(i, ${T - 1}u) * 288u + h * 16u + c]`)}; }
  var acc: array<vec4f, 16>;
  for (var c = 0u; c < 16u; c++) { acc[c] = vec4f(0.0); }
  var m = -1.0e30; var l = 0.0;
  for (var j0 = 0u; j0 < ${T}u; j0 += ${BC}u) {
    workgroupBarrier();
    ${load}
    workgroupBarrier();
    var s: array<f32, ${BC}>;
    var tm = m;
    for (var jj = 0u; jj < ${BC}u; jj++) {
      ${score}
      if (j0 + jj >= ${T}u) { sc = -1.0e30; }
      s[jj] = sc; tm = max(tm, sc);
    }
    let alpha = exp2(m - tm); l *= alpha;
    for (var c = 0u; c < 16u; c++) { acc[c] *= alpha; }
    for (var jj = 0u; jj < ${BC}u; jj++) {
      let p = exp2(s[jj] - tm); l += p;
      for (var c = 0u; c < 16u; c++) { acc[c] += p * vec4f(vs[jj * 16u + c]); }
    }
    m = tm;
  }
  if (valid) { let inv = 1.0 / l; for (var c = 0u; c < 16u; c++) { o[i * 96u + h * 16u + c] = acc[c] * inv; } }
}`;
}
