// tinyfused — BERT-family sentence-embedding encoder on WebGPU: WGSL generators (packed batches).
// SPDX-License-Identifier: MIT
//
// Generated for width D and head size DH (bge-small-en-v1.5 / multilingual-e5-small: D 384, 12 heads × 32, FF 1536;
// bge-base-en-v1.5: D 768, 12 heads × 64, FF 3072). Activations f32, weights the fp16 initializers of the ONNX file.
// Matrix multiplies: subgroup matrices with f32 sums where the browser exposes chromium-experimental-subgroup-matrix
// ('mma'), else FMA kernels ('fma'); on the fma path the GEMMs multiply in f16 by default (h16: activation tile rounded
// to f16, 32-term partial sums in f16, added into f32 accumulators).
//
// Packed layout: the sequences of a call sit back to back, each padded to a multiple of G rows (G = 4), and the total
// is padded to a multiple of 32 with an all-masked tail. rowSeq[r] = sequence of row r; seqs[b] = (first row, padded
// length); pos[r] = position of row r inside its sequence. Row-wise kernels (GEMMs, LayerNorm) need no layout
// information; attention, embeddings and pooling read it from these buffers. dims = [M (rows rounded to 64), B,
// unused, rows in use].

const sig = 'fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -80.0, 80.0))); }';
// erf by Abramowitz & Stegun 7.1.26 (|error| ≤ 1.5e-7), GELU(x) = x/2 · (1 + erf(x/√2)) as in BERT's "gelu".
const gelu = `fn erf_(x: f32) -> f32 {
  let s = sign(x); let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(a * a, 80.0));
  return s * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }`;

const actScalar = (act) => act === 'gelu' ? 'gelu(v)' : act === 'relu' ? 'max(v, 0.0)' : 'v';
const epiCode = ({ bias, act, resid, alpha }, src) => `var v = ${src}${bias ? ' + B[col]' : ''};
    v = ${actScalar(act)};
    ${resid ? `Y[idx] = Y[idx] + ${alpha.toFixed(6)} * v;` : 'Y[idx] = v;'}`;

function stageLoads(shA) {
  let ld = '', st = '';
  for (let i = 0; i < 4; i++) {
    const e = `(li + ${128 * i}u)`;
    ld += `    let xa${i} = X[((m0 + ${e} / 8u) * K + k0) / 4u + ${e} % 8u];\n`;
    ld += `    let wb${i} = vec4f(W[((k0 + ${e} / 16u) * N + n0) / 4u + ${e} % 16u]);\n`;
    st += `    { let o = (${e} / 8u) * 32u + (${e} % 8u) * 4u; sh[o] = xa${i}.x; sh[o + 1u] = xa${i}.y; sh[o + 2u] = xa${i}.z; sh[o + 3u] = xa${i}.w; }\n`;
    st += `    { let o = ${shA}u + ${e} * 4u; sh[o] = wb${i}.x; sh[o + 1u] = wb${i}.y; sh[o + 2u] = wb${i}.z; sh[o + 3u] = wb${i}.w; }\n`;
  }
  return ld + st;
}

// wf32 (dtype 'fp32'): W is f32 instead of f16, every kernel that reads a weight matrix or the word table binds it as
// vec4f (the loads already widen through vec4f(...)); nothing else changes.
const wType = (wf32) => (wf32 ? 'vec4f' : 'vec4<f16>');

// mma GEMM: Y = epi(X · W), X f32 [M][K], W f16 (wf32: f32) [K][N] (K-major), tile 64×64 (2×2 subgroups × 4×4 blocks of 8×8),
// K step 32, split-K over grid z (z > 1 → partials to Pt, see gemmReduce). Rows ≥ dims.w are not computed (upper
// half-tile) or written. Dispatch (N/64, M/64, S).
export function gemm({ K, N, bias = false, act = 'none', resid = false, alpha = 1, wf32 = false }) {
  const BK = 32, TM = 4, TN = 4, shA = 64 * BK;
  let decl = '', loadA = '', loadB = '', mma = '', store = '';
  for (let i = 0; i < TM; i++) loadA += `      let a${i} = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>, row_major>(&sh, (sm * 32u + ${8 * i}u) * ${BK}u + kk, ${BK}u);\n`;
  for (let j = 0; j < TN; j++) loadB += `      let b${j} = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>, row_major>(&sh, ${shA}u + kk * 64u + sn * 32u + ${8 * j}u, 64u);\n`;
  for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) {
    decl += `  var c${i}_${j} = subgroup_matrix_result<f32, 8, 8>();\n`;
    mma += `      c${i}_${j} = subgroupMatrixMultiplyAccumulate(a${i}, b${j}, c${i}_${j});\n`;
    store += `  subgroupMatrixStore<row_major>(&sh, (sm * 32u + ${8 * i}u) * 64u + sn * 32u + ${8 * j}u, c${i}_${j}, 64u);\n`;
  }
  return /* wgsl */ `
enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
const K: u32 = ${K}u; const N: u32 = ${N}u;
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<${wType(wf32)}>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<f32>;' : ''}
@group(0) @binding(4) var<storage, read_write> Pt: array<f32>;
@group(0) @binding(9) var<uniform> dims: vec4u;
var<workgroup> sh: array<f32, 4096>;
${sig}
${gelu}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(subgroup_id) sgid: u32,
        @builtin(num_workgroups) nwg: vec3u) {
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let sm = sgid / 2u; let sn = sgid % 2u;
  let kPer = K / nwg.z; let kBeg = wg.z * kPer; let kEnd = kBeg + kPer;
  let rlim = dims.w;
  let live = !(sm == 1u && m0 + 32u >= rlim);  // upper 32-row half-tile all padding → skip its MMAs and stores
${decl}  for (var k0 = kBeg; k0 < kEnd; k0 += ${BK}u) {
${stageLoads(shA)}    workgroupBarrier();
    if (live) {
      for (var kk = 0u; kk < ${BK}u; kk += 8u) {
${loadA}${loadB}${mma}      }
    }
    workgroupBarrier();
  }
  if (live) {
${store}  }
  workgroupBarrier();
  if (nwg.z == 1u) {
    for (var e = li; e < 4096u; e += 128u) {
      if (m0 + e / 64u >= rlim) { continue; }
      let col = n0 + e % 64u; let idx = (m0 + e / 64u) * N + col;
      ${epiCode({ bias, act, resid, alpha }, 'sh[e]')}
    }
  } else {
    let base = wg.z * nwg.y * 64u;
    for (var e = li; e < 4096u; e += 128u) { if (m0 + e / 64u < rlim) { Pt[(base + m0 + e / 64u) * N + n0 + e % 64u] = sh[e]; } }
  }
}`;
}

// fma GEMM (no subgroup matrices; same tile / split-K / row limit as gemm()). Thread (ty = li/8, tx = li%8) owns rows
// ty·4..+3 × column groups tx and tx+8; k loop unrolled ×4; threads whose 4 rows are all ≥ the limit skip their FMAs.
// The X tile is stored transposed (As[k][row/4]); the W tile stays f16 (Bs[k][col/4]).
// h16 = false: f32 tile, f32 FMAs. h16 = true: f16 tile, f16 FMAs into f16 accumulators over each 32-k stage, then
// added into f32 accumulators (≈ 1.15x faster on the M1 in default Chrome; not bit-identical).
// wf32: W and its tile Bs are f32 (needs h16 = false).
export function gemmFallback({ K, N, bias = false, act = 'none', resid = false, alpha = 1, h16 = false, wf32 = false }) {
  if (wf32 && h16) throw new Error('gemmFallback: f32 weights need h16 = false');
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
  const AT = h16 ? 'vec4<f16>' : 'vec4f', ac = (s) => (h16 ? `vec4<f16>(vec4f(${s}))` : `vec4f(${s})`);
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
@group(0) @binding(1) var<storage, read> W: array<${wType(wf32)}>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<vec4f>;' : ''}
@group(0) @binding(4) var<storage, read_write> Pt: array<vec4f>;
@group(0) @binding(9) var<uniform> dims: vec4u;
var<workgroup> As: array<${AT}, 512>;
var<workgroup> Bs: array<${wType(wf32)}, 512>;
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

// split-K reduce + epilogue (partials laid out with dims.x rows; rows ≥ dims.w skipped). Dispatch (ceil(M·N/256), 1, S).
export function gemmReduce({ N, bias = false, act = 'none', resid = false, alpha = 1 }) {
  return /* wgsl */ `
const N: u32 = ${N}u;
@group(0) @binding(0) var<storage, read> Pt: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<f32>;' : ''}
@group(0) @binding(9) var<uniform> dims: vec4u;
${gelu}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  if (wg.z != 0u) { return; }
  let n = dims.x * N; let idx = g.x;
  if (idx >= dims.w * N) { return; }
  var acc = 0.0;
  for (var s = 0u; s < nwg.z; s++) { acc += Pt[s * n + idx]; }
  let col = idx % N;
  ${epiCode({ bias, act, resid, alpha }, 'acc')}
}`;
}

// Row kernels: one workgroup of D/4 threads (vec4 each) per row; fold() reduces into 32 lanes first.
const fold = (D4) => `if (li < 32u) { red[li] += ${Array.from({ length: D4 / 32 - 1 }, (_, k) => `red[li + ${32 * (k + 1)}u]`).join(' + ')}; }`;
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

const PACK_DECL = `@group(0) @binding(10) var<storage, read> rowSeq: array<u32>;
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;`;

// embeddings: x = word[id] + pos[position of the row] + type[0], then LayerNorm (eps 1e-12). Dispatch (rows).
// wf32: the word table is f32.
export const embedLN = (D, wf32 = false) => /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> wordE: array<${wType(wf32)}>;  // [vocab][D/4]
@group(0) @binding(2) var<storage, read> posE: array<vec4f>;       // [512][D/4]
@group(0) @binding(3) var<storage, read> typE: array<vec4f>;       // [2][D/4]
@group(0) @binding(4) var<storage, read> G: array<vec4f>;
@group(0) @binding(5) var<storage, read> Bt: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> Y: array<vec4f>;    // [M][D/4]
@group(0) @binding(7) var<storage, read> pos: array<u32>;          // [rows] position inside the sequence
var<workgroup> red: array<f32, ${D / 4}>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x; let t = pos[r];
  let v = vec4f(wordE[ids[r] * ${D / 4}u + li]) + posE[t * ${D / 4}u + li] + typE[li];
${rowMeanVar(D, 'v')}
  Y[r * ${D / 4}u + li] = d * inv * G[li] + Bt[li];
}`;

// in-place LayerNorm over D channels (eps 1e-12). Dispatch (M).
export const layerNorm = (D) => /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(1) var<storage, read> G: array<vec4f>;
@group(0) @binding(2) var<storage, read> Bt: array<vec4f>;
var<workgroup> red: array<f32, ${D / 4}>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x;
  let v = Y[r * ${D / 4}u + li];
${rowMeanVar(D, 'v')}
  Y[r * ${D / 4}u + li] = d * inv * G[li] + Bt[li];
}`;

// masked softmax attention over a packed batch (head size ≤ 32: 'v3'). Workgroup (128 threads) = one block of 32
// query rows × one head; a block may span several short sequences, so its keys are the rows from the first row of its
// first sequence to the last row of its last sequence, and a key counts only if it is unmasked and belongs to the
// query's own sequence. Keys in chunks of CH = 128·32/DH (K and V chunk in workgroup memory, 32 KB together) with an
// online softmax; thread t takes query t/4 and a quarter of each chunk's keys; max, sum and output partials are
// combined over the 4 threads of a query with subgroupShuffleXor. Rows with no valid key (the all-masked tail) get 0.
// qkv [M][3D] = q | k | v. Dispatch (rows/32, H).
// E1041 (run 281) noSG = true: the same kernel for adapters without `subgroups` (Safari 26.1). The two butterfly sites
// exchange through workgroup tiles that are free at that point (no extra workgroup memory: Ks + Vs already fill 32 KB):
//  - chunk max: after a barrier (every lane done reading Ks) lane li writes cm to Ks[li].x; max over the 4 lanes of its
//    query is exact in any order;
//  - final sum / acc: after the loop, per value, (v[l] + v[l^1]) + (v[l^2] + v[l^3]) — the order the xor-1 then xor-2
//    butterfly produces (fp add is commutative). Measured (E1041a / b): bitwise at short key ranges, NOT bitwise once a
//    lane has many keys — the compiler orders the accumulation loop differently in the two kernels; both kernels have
//    the same max error vs an f64 reference, and the noSG profile passes the E570 gate (E1041c).
// Requires CH·H4 ≥ 128 (true for every DH this kernel takes: CH·H4 = 1024).
// The 4-lane reductions of the v3 / v3s attention kernels, with or without subgroups (E1041; see attention() below).
export function laneReductions(noSG, H4) {
  const cmRed = noSG
    ? `workgroupBarrier(); Ks[li] = vec4f(cm, 0.0, 0.0, 0.0); workgroupBarrier();
    { let g = li & ~3u; cm = max(max(Ks[g].x, Ks[g + 1u].x), max(Ks[g + 2u].x, Ks[g + 3u].x)); }`
    : `cm = max(cm, subgroupShuffleXor(cm, 1u)); cm = max(cm, subgroupShuffleXor(cm, 2u));`;
  const endRed = noSG
    ? `workgroupBarrier(); Ks[li] = vec4f(sum, 0.0, 0.0, 0.0); workgroupBarrier();
  sum = (sum + Ks[li ^ 1u].x) + (Ks[li ^ 2u].x + Ks[li ^ 3u].x);
  for (var c = 0u; c < ${H4}u; c++) {
    workgroupBarrier(); Ks[li] = acc[c]; workgroupBarrier();
    acc[c] = (acc[c] + Ks[li ^ 1u]) + (Ks[li ^ 2u] + Ks[li ^ 3u]);
  }`
    : `sum += subgroupShuffleXor(sum, 1u); sum += subgroupShuffleXor(sum, 2u);
  for (var c = 0u; c < ${H4}u; c++) { acc[c] += subgroupShuffleXor(acc[c], 1u); acc[c] += subgroupShuffleXor(acc[c], 2u); }`;
  return { cmRed, endRed, enable: noSG ? '' : 'enable subgroups;' };
}

export const attention = ({ D, DH, noSG = false }) => {
  const R4 = (3 * D) / 4, D4 = D / 4, H4 = DH / 4, CH = (128 * 32) / DH, per = H4 / 4;
  if (noSG && CH * H4 < 128) throw new Error('attention noSG: K tile smaller than the workgroup');
  let outs = '';
  for (let i = 0; i < per; i++) outs += `  o[row * ${D4}u + h * ${H4}u + part * ${per}u + ${i}u] = acc[part * ${per}u + ${i}u] * inv;\n`;
  const { cmRed, endRed } = laneReductions(noSG, H4);
  return /* wgsl */ `
${noSG ? '' : 'enable subgroups;'}
${PACK_DECL}
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;  // [M][${R4}]
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>;  // [M][${D4}]
var<workgroup> Ks: array<vec4f, ${CH * H4}>;
var<workgroup> Vs: array<vec4f, ${CH * H4}>;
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
    workgroupBarrier();
    var s: array<f32, ${CH / 4}>;
    var cm = -3.0e38;
    for (var jj = 0u; jj < kp; jj++) {
      let j = part * kp + jj;
      var d = 0.0;
      for (var c = 0u; c < ${H4}u; c++) { d += dot(q[c], Ks[j * ${H4}u + c]); }
      if (mask[s0 + c0 + j] == 0u || rowSeq[s0 + c0 + j] != bq) { d = -3.0e38; }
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

// "dim-split" attention for head size 64 ('dk'; the v3 kernel above would hold 64 q + 64 accumulator floats per
// thread). Workgroup = 32 query rows × head, 128 threads; thread (qi = li/4, dq = li%4) holds dims dq·DH/4 .. +DH/4 of q
// and of the output accumulator. Keys in chunks of 32 (K / V chunk in workgroup memory): pass 1 — partial dot over the
// thread's dims, summed over the 4 lanes of the query with 2 shuffles, masked as in attention(); lane 0 writes the
// score; pass 2 (after a barrier) — online-softmax rescale, p = exp(s − m), acc += p·V. Same packed key range and
// sequence test as attention(). Dispatch (rows/32, H).
// E1041e (run 281) noSG: the per-key 4-lane sum of the partial dots goes through workgroup memory instead of shuffles:
// keys in half-chunks of 16, every lane writes its partial dots Pd[li][k], a barrier, then every lane forms
// (p[l] + p[l^1]) + (p[l^2] + p[l^3]) — the xor-1 / xor-2 butterfly's order. Pd = 128 × 16 f32 = 8 KB (Ks + Vs + Ss = 20 KB
// at DH 64 → 28 KB ≤ the 32 KB limit). The later steps are unchanged (all 4 lanes hold the same d, as with shuffles).
export const attentionDK = ({ D, DH, noSG = false }) => {
  const R4 = (3 * D) / 4, D4 = D / 4, H4 = DH / 4, QV = H4 / 4, CH = 32, HB = 16;
  const score = noSG
    ? `    for (var hb = 0u; hb < cl; hb += ${HB}u) {
      let hn = min(${HB}u, cl - hb);
      for (var k = 0u; k < hn; k++) {
        var d = 0.0;
        for (var c = 0u; c < ${QV}u; c++) { d += dot(q[c], Ks[(hb + k) * ${H4}u + dq * ${QV}u + c]); }
        Pd[li * ${HB}u + k] = d;
      }
      workgroupBarrier();
      for (var k = 0u; k < hn; k++) {
        let jj = hb + k;
        var d = (Pd[li * ${HB}u + k] + Pd[(li ^ 1u) * ${HB}u + k]) + (Pd[(li ^ 2u) * ${HB}u + k] + Pd[(li ^ 3u) * ${HB}u + k]);
        if (mask[s0 + c0 + jj] == 0u || rowSeq[s0 + c0 + jj] != bq) { d = -3.0e38; }
        if (dq == 0u) { Ss[qi * ${CH}u + jj] = d; }
        cm = max(cm, d);
      }
      workgroupBarrier();
    }`
    : `    for (var jj = 0u; jj < cl; jj++) {
      var d = 0.0;
      for (var c = 0u; c < ${QV}u; c++) { d += dot(q[c], Ks[jj * ${H4}u + dq * ${QV}u + c]); }
      d += subgroupShuffleXor(d, 1u); d += subgroupShuffleXor(d, 2u);
      if (mask[s0 + c0 + jj] == 0u || rowSeq[s0 + c0 + jj] != bq) { d = -3.0e38; }
      if (dq == 0u) { Ss[qi * ${CH}u + jj] = d; }
      cm = max(cm, d);
    }`;
  return /* wgsl */ `
${noSG ? '' : 'enable subgroups;'}
${PACK_DECL}
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;  // [M][${R4}]
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>;  // [M][${D4}]
var<workgroup> Ks: array<vec4f, ${CH * H4}>;
var<workgroup> Vs: array<vec4f, ${CH * H4}>;
var<workgroup> Ss: array<f32, ${32 * CH}>;
${noSG ? `var<workgroup> Pd: array<f32, ${128 * HB}>;` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let r0 = wg.x * 32u; let sA = seqs[rowSeq[r0]]; let sB = seqs[rowSeq[r0 + 31u]];
  let s0 = sA.x; let L = sB.x + sB.y - s0;
  let qi = li / 4u; let dq = li % 4u; let row = r0 + qi; let bq = rowSeq[row];
  let cb = h * ${H4}u + dq * ${QV}u;
  var q: array<vec4f, ${QV}>; var acc: array<vec4f, ${QV}>;
  for (var c = 0u; c < ${QV}u; c++) { q[c] = qkv[row * ${R4}u + cb + c] * ${(1 / Math.sqrt(DH)).toPrecision(17)}; acc[c] = vec4f(0.0); }
  var mx = -3.0e38; var sum = 0.0;
  for (var c0 = 0u; c0 < L; c0 += ${CH}u) {
    let cl = min(${CH}u, L - c0);
    workgroupBarrier();
    for (var e = li; e < cl * ${H4}u; e += 128u) {
      let j = c0 + e / ${H4}u; let c = e % ${H4}u; let r = (s0 + j) * ${R4}u + h * ${H4}u + c;
      Ks[e] = qkv[r + ${D4}u]; Vs[e] = qkv[r + ${2 * D4}u];
    }
    workgroupBarrier();
    var cm = -3.0e38;
${score}
    workgroupBarrier();
    let mn = max(mx, cm);
    var scale = 0.0; if (mx > -1.0e38) { scale = exp(mx - mn); }
    sum *= scale;
    for (var c = 0u; c < ${QV}u; c++) { acc[c] *= scale; }
    mx = mn;
    for (var jj = 0u; jj < cl; jj++) {
      let s = Ss[qi * ${CH}u + jj];
      var p = 0.0; if (s > -1.0e38) { p = exp(s - mx); }
      sum += p;
      for (var c = 0u; c < ${QV}u; c++) { acc[c] += p * Vs[jj * ${H4}u + dq * ${QV}u + c]; }
    }
  }
  let inv = select(0.0, 1.0 / sum, sum > 0.0);
  for (var c = 0u; c < ${QV}u; c++) { o[row * ${D4}u + cb + c] = acc[c] * inv; }
}`;
};

// mean pooling over the unmasked rows of each sequence + L2 normalisation. Dispatch (B).
export const poolMean = (D) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;  // [M][D/4]
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> E: array<vec4f>;  // [B][D/4]
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
var<workgroup> red: array<f32, ${D / 4}>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x; let s0 = seqs[b].x; let L = seqs[b].y;
  var s = vec4f(0.0); var n = 0.0;
  for (var t = 0u; t < L; t++) { if (mask[s0 + t] != 0u) { s += X[(s0 + t) * ${D / 4}u + li]; n += 1.0; } }
  s = s / max(n, 1.0);
  red[li] = dot(s, s);
  workgroupBarrier();
  ${fold(D / 4)}
  workgroupBarrier();
  for (var st = 16u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  E[b * ${D / 4}u + li] = s * inverseSqrt(max(red[0], 1e-24));
}`;

// CLS pooling (the first row of each sequence) + L2 normalisation (bge-*). Binds the same buffers as poolMean (the mask
// is unused but bound so both kernels share one bind-group layout shape). Dispatch (B).
export const poolCLS = (D) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> E: array<vec4f>;
@group(0) @binding(11) var<storage, read> seqs: array<vec2u>;
var<workgroup> red: array<f32, ${D / 4}>;
@compute @workgroup_size(${D / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x; _ = mask[0];
  let s = X[seqs[b].x * ${D / 4}u + li];
  red[li] = dot(s, s);
  workgroupBarrier();
  ${fold(D / 4)}
  workgroupBarrier();
  for (var st = 16u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  E[b * ${D / 4}u + li] = s * inverseSqrt(max(red[0], 1e-24));
}`;

// v0.6 (E515, copied verbatim from the lab's ce_kernels.js (MIT), the ms-marco kernel E503): attention ('v3s') =
// attention ('v3') with the key-validity test staged in workgroup memory and a key chunk CH (paraphrase-ML-L12 uses CH 32,
// +3.3 %). Different online-softmax chunking from v3 → NOT bitwise vs v3; gated per model. Dispatch (rows/32, H).
export const attentionV3S = ({ D, DH, CH = 96, staged = true, noSG = false }) => {
  const R4 = (3 * D) / 4, D4 = D / 4, H4 = DH / 4, per = H4 / 4;
  if (noSG && CH * H4 < 128) throw new Error('attentionV3S noSG: K tile smaller than the workgroup');
  let outs = '';
  for (let i = 0; i < per; i++) outs += `  o[row * ${D4}u + h * ${H4}u + part * ${per}u + ${i}u] = acc[part * ${per}u + ${i}u] * inv;\n`;
  const { cmRed, endRed, enable } = laneReductions(noSG, H4);   // E1041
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
