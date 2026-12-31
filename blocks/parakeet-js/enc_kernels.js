// tinyfused — parakeet-tdt-0.6b-v3 on WebGPU: WGSL generators for the audio front end and the FastConformer encoder.
// SPDX-License-Identifier: MIT
//
// Specialised for this one model: d 1024, 8 heads × 128, FF 4096, conv kernel 9, 8x dw-striding subsampling with 256
// channels, 128 mel bins. Activations are f32; weights are the fp16 initializers of the baseline's
// encoder-model.fp16.onnx. Matrix multiplies run on subgroup matrices where the browser exposes
// chromium-experimental-subgroup-matrix (f16 weights widened to f32 in workgroup memory, 8x8x8 f32 MMA, f32 sums), and
// on plain FMAs otherwise. v0.3: on the FMA path the 6 GEMMs inside each conformer layer multiply in f16 (activation
// tile rounded to f16, products and 32-term partial sums in f16, added into f32 accumulators) — about 1.15–1.2x faster
// on the M1; not bit-identical (rel. RMS error ≈ 8.5e-4 per GEMM on random data), checked end to end by WER.
// v0.4: packed-rows variants of the two sequence-aware layer kernels (attentionP, convMidP) for several utterances
// encoded back to back.
// Layouts: activations row-major [rows][C]; subsampling feature maps channel-last [t][f][256].
// tanh/exp arguments are clamped: Metal's fast tanh/exp return NaN/Inf for large |x|.

const sig = 'fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -80.0, 80.0))); }';

// ---- matrix multiply: Y = epi(X · W), X f32 [Mpad][K], W f16 [K][N] (K-major, as stored in the ONNX file).
// Tile 64×64 = 2×2 subgroups × 4×4 blocks of 8×8, K step 32; one workgroup array holds the X/W tiles and is reused
// for the output tile. Split-K over grid z: z = 1 → fused epilogue; z = S > 1 → raw partials to Pt [S][Mrows][N]
// (Mrows = grid y · 64) and gemmReduce applies the epilogue. Dispatch (N/64, Mpad/64, S).
// Epilogue: bias (+B[n]), act 'none' | 'relu' | 'swish', resid (Y = Y + alpha·v) or store (Y = v).
// lim.<rows> = valid rows rounded up (see GpuEncoder.encode): the upper subgroup row of a 64-row tile skips its MMAs
// when its 32 rows are all ≥ lim, and no row ≥ lim is written (bit-identical valid rows). Finer skipping inside the
// MMA loop (per 8-row block) was tried and made the encoder ~36% slower on the M1, so it is not done.
const epiCode = ({ bias, act, resid, alpha }, src) => {
  const actExpr = act === 'relu' ? 'max(v, 0.0)' : act === 'swish' ? 'v * sig(v)' : 'v';
  return `var v = ${src}${bias ? ' + B[col]' : ''};
    v = ${actExpr};
    ${resid ? `Y[idx] = Y[idx] + ${alpha.toFixed(6)} * v;` : 'Y[idx] = v;'}`;
};
// Stage loads, unrolled: thread li moves A elements e = li + 128i (row e/8, vec4 col e%8) and W elements e = li + 128i
// (row e/16, vec4 col e%16), i < 4; all 8 global loads are issued before the 32 workgroup stores. (A strided loop over
// the same elements ran ~20–25% slower on the M1.)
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
export function gemm({ K, N, bias = false, act = 'none', resid = false, alpha = 1, rows = 'x' }) {
  const BK = 32, TM = 4, TN = 4, threads = 128, shA = 64 * BK;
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
@group(0) @binding(1) var<storage, read> W: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<f32>;' : ''}
@group(0) @binding(4) var<storage, read_write> Pt: array<f32>;
@group(0) @binding(5) var<uniform> lim: vec4u;
var<workgroup> sh: array<f32, 4096>;
${sig}
@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(subgroup_id) sgid: u32,
        @builtin(num_workgroups) nwg: vec3u) {
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let sm = sgid / 2u; let sn = sgid % 2u;
  let kPer = K / nwg.z; let kBeg = wg.z * kPer; let kEnd = kBeg + kPer;
  let rlim = lim.${rows};
  let live = !(sm == 1u && m0 + 32u >= rlim);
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
    for (var e = li; e < 4096u; e += ${threads}u) {
      if (m0 + e / 64u >= rlim) { continue; }
      let col = n0 + e % 64u; let idx = (m0 + e / 64u) * N + col;
      ${epiCode({ bias, act, resid, alpha }, 'sh[e]')}
    }
  } else {
    let base = wg.z * nwg.y * 64u;
    for (var e = li; e < 4096u; e += ${threads}u) { if (m0 + e / 64u < rlim) { Pt[(base + m0 + e / 64u) * N + n0 + e % 64u] = sh[e]; } }
  }
}`;
}

// ---- fallback matrix multiply for browsers/GPUs without chromium-experimental-subgroup-matrix (Chrome exposes that
// feature only behind chrome://flags/#enable-unsafe-webgpu). Same interface, tile (64×64, K step 32, 128 threads),
// split-K and lim semantics as gemm(). Thread (ty = li / 8, tx = li % 8) owns rows ty·4 .. +3 × two 4-column groups
// (tx and tx + 8); the k loop is unrolled 4×; threads whose 4 rows are all ≥ lim skip their FMAs. The X tile is
// stored transposed (As[k][row/4], vec4 of 4 rows): each thread loads a 4-row × 4-k block and writes whole vec4s
// (writing single components of a shared vec4 from different threads races). The W tile stays f16 (Bs[k][col/4]).
// h16 = false: X tile f32, W widened at use, f32 FMAs in the same K order as gemm() (bit-identical to it on the M1).
// h16 = true (v0.3): X tile rounded to f16, f16 FMAs into f16 accumulators over each 32-k stage, then added into the
// f32 accumulators. On the M1 in default Chrome plain-WGSL f16 FMA loops ran ≈ 1.9x faster than f32 ones; this GEMM
// gains 1.15–1.2x (it becomes bound by workgroup-memory reads).
// u16x (E842, for adapters without shader-f16, e.g. Chrome on Linux / NVIDIA): the same f16 weight bytes are bound as
// array<vec2u> and widened with unpack2x16float (exact) into an f32 workgroup tile; h16 is forced off, no `enable f16`.
// The FMAs, their order and the epilogue are those of h16 = false, so the result is meant to be bitwise that path's.
export function gemmFallback({ K, N, bias = false, act = 'none', resid = false, alpha = 1, rows = 'x', h16 = false, u16x = false }) {
  if (u16x) h16 = false;
  let decl = '', fma = '', flush = '';
  for (let i = 0; i < 8; i++) decl += `  var acc${i} = vec4f(0.0);\n`;
  if (h16) for (let i = 0; i < 8; i++) { decl += `  var hc${i} = vec4<f16>(0.0);\n`; flush += `      acc${i} += vec4f(hc${i}); hc${i} = vec4<f16>(0.0);\n`; }
  for (let u = 0; u < 4; u++) {
    const kr = `(kk + ${u}u) * 16u`;
    if (h16) {
      fma += `      { let a = As[${kr} + ty]; let b0 = Bs[${kr} + tx]; let b1 = Bs[${kr} + tx + 8u];\n`;
      for (let i = 0; i < 8; i++) fma += `        hc${i} = fma(vec4<f16>(a[${i >> 1}]), b${i & 1}, hc${i});\n`;
    } else if (u16x) {
      fma += `      { let a = As[${kr} + ty]; let b0 = Bs[${kr} + tx]; let b1 = Bs[${kr} + tx + 8u];\n`;
      for (let i = 0; i < 8; i++) fma += `        acc${i} = fma(vec4f(a[${i >> 1}]), b${i & 1}, acc${i});\n`;
    } else {
      fma += `      { let a = As[${kr} + ty]; let b0 = vec4f(Bs[${kr} + tx]); let b1 = vec4f(Bs[${kr} + tx + 8u]);\n`;
      for (let i = 0; i < 8; i++) fma += `        acc${i} = fma(vec4f(a[${i >> 1}]), b${i & 1}, acc${i});\n`;
    }
    fma += '      }\n';
  }
  const AT = h16 ? 'vec4<f16>' : 'vec4f', ac = (s) => (h16 ? `vec4<f16>(vec4f(${s}))` : `vec4f(${s})`);
  let wl = '', ws = '';
  for (let i = 0; i < 4; i++) { const e = `(li + ${128 * i}u)`; wl += `    let wb${i} = W[((k0 + ${e} / 16u) * N + n0) / 4u + ${e} % 16u];\n`;
    ws += u16x ? `    Bs[${e}] = vec4f(unpack2x16float(wb${i}.x), unpack2x16float(wb${i}.y));\n` : `    Bs[${e}] = wb${i};\n`; }
  const actExpr = act === 'relu' ? 'max(v, vec4f(0.0))' : act === 'swish' ? 'v * vec4f(sig(v.x), sig(v.y), sig(v.z), sig(v.w))' : 'v';
  let epi = '', part = '';
  for (let i = 0; i < 8; i++) { // acc i: row r0 + i/2, column group c0 (even i) or c0 + 32 (odd i)
    const r = i >> 1, c = i & 1 ? '(c0 + 32u)' : 'c0';
    epi += `    if (m0 + r0 + ${r}u < rlim) { let idx = ((m0 + r0 + ${r}u) * N + ${c}) / 4u; var v = acc${i}${bias ? ` + B[${c} / 4u]` : ''}; v = ${actExpr}; ${resid ? `Y[idx] = Y[idx] + ${alpha.toFixed(6)} * v;` : 'Y[idx] = v;'} }\n`;
    part += `    if (m0 + r0 + ${r}u < rlim) { Pt[((base + m0 + r0 + ${r}u) * N + ${c}) / 4u] = acc${i}; }\n`;
  }
  return /* wgsl */ `
${u16x ? '' : 'enable f16;'}
const K: u32 = ${K}u; const N: u32 = ${N}u;
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<${u16x ? 'vec2u' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<vec4f>;' : ''}
@group(0) @binding(4) var<storage, read_write> Pt: array<vec4f>;
@group(0) @binding(5) var<uniform> lim: vec4u;
var<workgroup> As: array<${AT}, 512>;      // [32 k][16 row groups]
var<workgroup> Bs: array<${u16x ? 'vec4f' : 'vec4<f16>'}, 512>;  // [32 k][16 col groups]
${sig}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) nwg: vec3u) {
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let tx = li % 8u; let ty = li / 8u;
  let kPer = K / nwg.z; let kBeg = wg.z * kPer; let kEnd = kBeg + kPer;
  let rlim = lim.${rows};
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

// Split-K reduction + epilogue: Y[idx] = epi(Σ_s Pt[s][idx]). S = grid z (workgroups with z > 0 return at once);
// Mrows from gdims.<rows>. Dispatch (ceil(Mrows·N / 256), 1, S).
export function gemmReduce({ N, bias = false, act = 'none', resid = false, alpha = 1, rows = 'x' }) {
  return /* wgsl */ `
const N: u32 = ${N}u;
@group(0) @binding(0) var<storage, read> Pt: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${bias ? '@group(0) @binding(3) var<storage, read> B: array<f32>;' : ''}
@group(0) @binding(9) var<uniform> gdims: vec4u;
@group(0) @binding(5) var<uniform> lim: vec4u;
${sig}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  if (wg.z != 0u) { return; }
  let n = gdims.${rows} * N; let idx = g.x;
  if (idx >= lim.${rows} * N) { return; }
  var acc = 0.0;
  for (var s = 0u; s < nwg.z; s++) { acc += Pt[s * n + idx]; }
  let col = idx % N;
  ${epiCode({ bias, act, resid, alpha }, 'acc')}
}`;
}

// LayerNorm over 1024 channels, eps 1e-5; one workgroup of 256 threads per row. inplace: single read_write buffer.
export function layerNorm({ inplace = false }) {
  return /* wgsl */ `
const D: u32 = 1024u;
${inplace ? '@group(0) @binding(0) var<storage, read_write> Y: array<vec4f>;' : '@group(0) @binding(0) var<storage, read> X: array<vec4f>;\n@group(0) @binding(3) var<storage, read_write> Y: array<vec4f>;'}
@group(0) @binding(1) var<storage, read> G: array<vec4f>;
@group(0) @binding(2) var<storage, read> Bt: array<vec4f>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let base = wg.x * 256u;
  let v = ${inplace ? 'Y' : 'X'}[base + li];
  red[li] = v.x + v.y + v.z + v.w;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / f32(D);
  workgroupBarrier();
  let d = v - vec4f(mean);
  red[li] = dot(d, d);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / f32(D) + 1e-5);
  Y[base + li] = d * inv * G[li] + Bt[li];
}`;
}

// ---- mel front end, mirroring parakeet.js 1.4.4 JsPreprocessor (the baseline's 'js' preprocessor, itself matching
// NeMo's AudioToMelSpectrogramPreprocessor): preemphasis 0.97, 256 zero samples padded each side, frame t =
// padded[t·160 .. +512] × symmetric Hann(400) centred in 512 (table from parakeet.js), |rfft|² by direct DFT with an
// f64-computed twiddle table (index (k·n) mod 512), Slaney mel filterbank (table from parakeet.js), log(x + 2^-24);
// then per mel bin over Tm = ⌊N/160⌋ frames: (x − mean) / (std with N−1 + 1e-5). mdims: [N samples, Tm].
// v0.3: twiddles in workgroup memory; bins 0..255 one per thread (same serial n order → same values as v0.2); the
// Nyquist bin 256 = (Σ_n (−1)^n x[n])² by a tree reduction (v0.2 ran it as a second serial loop on one thread).
export const melSpec = (MAXTM) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> pcm: array<f32>;
@group(0) @binding(1) var<storage, read> win: array<f32>;   // [512]
@group(0) @binding(2) var<storage, read> fb: array<f32>;    // [128][257]
@group(0) @binding(3) var<storage, read> tw: array<vec2f>;  // [512] (cos, sin)(2πi/512)
@group(0) @binding(4) var<storage, read_write> raw: array<f32>;  // [128][MAXTM]
@group(0) @binding(8) var<uniform> mdims: vec4u;
var<workgroup> xs: array<f32, 512>;
var<workgroup> tws: array<vec2f, 512>;
var<workgroup> pw: array<f32, 257>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wg.x; let N = i32(mdims.x);
  for (var n = li; n < 512u; n += 256u) {
    let i = i32(t * 160u + n) - 256;
    var v = 0.0;
    if (i == 0) { v = pcm[0]; } else if (i > 0 && i < N) { v = pcm[i] - 0.97 * pcm[i - 1]; }
    xs[n] = v * win[n];
    tws[n] = tw[n];
  }
  workgroupBarrier();
  red[li] = xs[2u * li] - xs[2u * li + 1u];
  var re = 0.0; var im = 0.0;
  let k = li;
  for (var n = 0u; n < 512u; n++) { let w = tws[(k * n) & 511u]; re += xs[n] * w.x; im -= xs[n] * w.y; }
  pw[k] = re * re + im * im;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li == 0u) { pw[256] = red[0] * red[0]; }
  workgroupBarrier();
  if (li < 128u) {
    var acc = 0.0;
    for (var b = 0u; b < 257u; b++) { acc += fb[li * 257u + b] * pw[b]; }
    raw[li * ${MAXTM}u + t] = log(acc + 5.960464477539063e-8);
  }
}`;
export const melNorm = (MAXTM) => /* wgsl */ `
@group(0) @binding(4) var<storage, read> raw: array<f32>;
@group(0) @binding(5) var<storage, read_write> mel: array<f32>;  // [Tm][128]
@group(0) @binding(8) var<uniform> mdims: vec4u;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x; let Tm = mdims.y; let base = m * ${MAXTM}u;
  var s = 0.0;
  for (var t = li; t < Tm; t += 256u) { s += raw[base + t]; }
  red[li] = s;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  let mean = red[0] / f32(Tm);
  workgroupBarrier();
  var q = 0.0;
  for (var t = li; t < Tm; t += 256u) { let d = raw[base + t] - mean; q += d * d; }
  red[li] = q;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  var inv = 0.0;
  if (Tm > 1u) { inv = 1.0 / (sqrt(red[0] / f32(Tm - 1u)) + 1e-5); }
  for (var t = li; t < Tm; t += 256u) { mel[t * 128u + m] = (raw[base + t] - mean) * inv; }
}`;

// dims uniform: [0] Tm (mel frames), [1] T1, [2] T2, [3] T (encoder frames)
const DIMS = '@group(0) @binding(9) var<uniform> dims: vec4u;';

// subsampling conv 0: Conv2d(1→256, 3x3, stride 2, pad 1) + ReLU. mel [Tm][128] → [T1][64][256]. Dispatch (64, T1).
export const conv0 = /* wgsl */ `
${DIMS}
@group(0) @binding(0) var<storage, read> mel: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;  // [256][9]
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = li; let f = wg.x; let t = wg.y;
  if (t >= dims.y) { return; }
  var acc = b[c];
  for (var dt = 0u; dt < 3u; dt++) {
    let ti = i32(2u * t + dt) - 1;
    if (ti < 0 || ti >= i32(dims.x)) { continue; }
    for (var df = 0u; df < 3u; df++) {
      let fi = i32(2u * f + df) - 1;
      if (fi < 0 || fi >= 128) { continue; }
      acc += w[c * 9u + dt * 3u + df] * mel[u32(ti) * 128u + u32(fi)];
    }
  }
  o[(t * 64u + f) * 256u + c] = max(acc, 0.0);
}`;

// depthwise Conv2d(256, 3x3, stride 2, pad 1): [Ti][FI][256] → [To][FI/2][256]; which 0: T1 → T2, 1: T2 → T.
export const dwConv2d = (FI, which) => /* wgsl */ `
${DIMS}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;  // [256][9]
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = li; let f = wg.x; let t = wg.y;
  let Ti = ${which === 0 ? 'dims.y' : 'dims.z'}; let To = ${which === 0 ? 'dims.z' : 'dims.w'};
  if (t >= To) { return; }
  var acc = b[c];
  for (var dt = 0u; dt < 3u; dt++) {
    let ti = i32(2u * t + dt) - 1;
    if (ti < 0 || ti >= i32(Ti)) { continue; }
    for (var df = 0u; df < 3u; df++) {
      let fi = i32(2u * f + df) - 1;
      if (fi < 0 || fi >= ${FI}) { continue; }
      acc += w[c * 9u + dt * 3u + df] * x[(u32(ti) * ${FI}u + u32(fi)) * 256u + c];
    }
  }
  o[(t * ${FI / 2}u + f) * 256u + c] = acc;
}`;

// conformer conv module middle: GLU over pointwise_conv1 output h [Mpad][2048], depthwise conv k 9 pad 4/4 with
// BatchNorm folded (as in the ONNX file), swish. Frames t ≥ T count as zero (NeMo's pad mask). Dispatch (4, Mpad).
export const convMid = /* wgsl */ `
${DIMS}
@group(0) @binding(0) var<storage, read> h: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
${sig}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = wg.x * 256u + li; let t = wg.y;
  let T = dims.w;
  if (t >= T) { o[t * 1024u + c] = 0.0; return; }
  var acc = b[c];
  for (var k = 0u; k < 9u; k++) {
    let ti = i32(t + k) - 4;
    if (ti < 0 || ti >= i32(T)) { continue; }
    let r = u32(ti) * 2048u;
    acc += w[c * 9u + k] * (h[r + c] * sig(h[r + 1024u + c]));
  }
  o[t * 1024u + c] = acc * sig(acc);
}`;

// ---- v0.4 packed-rows variants: several utterances' frames back to back; seq[row] = (first row of its utterance, its
// frame count), (0, 0) for padding rows. Sequence-local indices everywhere, so a row's arithmetic is the same as when
// its utterance is encoded alone with the same GEMM split. v0.5: the split S follows the pack's row count (enc_gpu.js),
// so a row equals 'alone' when both calls choose the same S (always for transcribeMany([x]) vs transcribe(x)).
export const convMidP = /* wgsl */ `
@group(0) @binding(0) var<storage, read> h: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(5) var<storage, read> seq: array<vec2u>;
${sig}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = wg.x * 256u + li; let t = wg.y;
  let sq = seq[t]; let T = sq.y;
  if (T == 0u) { o[t * 1024u + c] = 0.0; return; }
  let tl = t - sq.x;
  var acc = b[c];
  for (var k = 0u; k < 9u; k++) {
    let ti = i32(tl + k) - 4;
    if (ti < 0 || ti >= i32(T)) { continue; }
    let r = (sq.x + u32(ti)) * 2048u;
    acc += w[c * 9u + k] * (h[r + c] * sig(h[r + 1024u + c]));
  }
  o[t * 1024u + c] = acc * sig(acc);
}`;
export const attentionP = (MAXT, PT) => /* wgsl */ `
enable subgroups;
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(1) var<storage, read> p: array<vec4f>;
@group(0) @binding(2) var<storage, read> bu: array<vec4f>;
@group(0) @binding(3) var<storage, read> bv: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;
@group(0) @binding(5) var<storage, read> seq: array<vec2u>;
@group(0) @binding(10) var<uniform> ptu: vec4u;   // E685: ptu.x = rows' centre PT (bucketed table), was the constant ${PT}
var<workgroup> s: array<f32, ${MAXT}>;
var<workgroup> red: array<f32, 128>;
var<workgroup> part: array<vec4f, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32, @builtin(subgroup_invocation_id) lane: u32) {
  let i = wg.x; let hd = wg.y; let sq = seq[i]; let s0 = sq.x; let T = sq.y;
  let c4 = hd * 32u + lane;
  if (T == 0u) { if (sg == 0u) { o[i * 256u + c4] = vec4f(0.0); } return; }
  let il = i - s0;
  let q = qkv[i * 768u + c4];
  let qu = q + bu[c4]; let qv = q + bv[c4];
  let scale = 0.08838834764831845;
  for (var j = sg; j < T; j += 4u) {
    let kk = qkv[(s0 + j) * 768u + 256u + c4];
    let pp = p[(ptu.x - 1u - il + j) * 256u + c4];
    let sc = subgroupAdd(dot(qu, kk) + dot(qv, pp)) * scale;
    if (lane == 0u) { s[j] = sc; }
  }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < T; j += 128u) { mx = max(mx, s[j]); }
  red[li] = mx;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] = max(red[li], red[li + st]); } workgroupBarrier(); }
  let m = red[0];
  workgroupBarrier();
  var sm = 0.0;
  for (var j = li; j < T; j += 128u) { let e = exp(s[j] - m); s[j] = e; sm += e; }
  red[li] = sm;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  var acc = vec4f(0.0);
  for (var j = sg; j < T; j += 4u) { acc += s[j] * qkv[(s0 + j) * 768u + 512u + c4]; }
  part[sg * 32u + lane] = acc;
  workgroupBarrier();
  if (sg == 0u) { o[i * 256u + c4] = (part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane]) * inv; }
}`;

// E1043 (run 282, Safari lever): no-subgroups variant of attention / attentionP. Same workgroup shape (128); sg / lane
// derived from local_invocation_index; the score s_j = Σ over the head's 32 vec4 lanes of dot(qu, k) + dot(qv, p) is
// computed by ONE thread per key (sequential over c = 0..31) from q stashed in workgroup memory, instead of a subgroupAdd.
// Softmax and the A·V half are unchanged. Not bitwise vs subgroupAdd (order differs) → transcript gate.
// E1043c tried V = 8 (8 threads per key, coalesced rows, workgroup-memory sum): 1.0008x, REVERTED; the parameter stays
// only so the e1043c page fails loudly if re-run.
export const toNoSG = (code, V = 1) => {
  let c = code.replace('enable subgroups;\n', '');
  c = c.replace(/,\s*@builtin\(subgroup_id\) sg: u32, @builtin\(subgroup_invocation_id\) lane: u32\) \{/, ') {\n  let sg = li / 32u; let lane = li % 32u;');
  c = c.replace('var<workgroup> red: array<f32, 128>;', 'var<workgroup> red: array<f32, 128>;\nvar<workgroup> qs: array<vec4f, 64>;');
  const re = /for \(var j = sg; j < T; j \+= 4u\) \{\s*let kk = qkv\[(.+?) \* 768u \+ 256u \+ c4\];\s*let pp = p\[(.+?) \* 256u \+ c4\];\s*let sc = subgroupAdd\(dot\(qu, kk\) \+ dot\(qv, pp\)\) \* scale;\s*if \(lane == 0u\) \{ s\[j\] = sc; \}\s*\}/;
  if (!re.test(c)) throw new Error('toNoSG: score loop not found');
  if (V !== 1) throw new Error('toNoSG: only V 1 (E1043c V 8 REVERTED: no gain, 1.0008x)');
  c = c.replace(re, (_, kr, pr) => `if (sg == 0u) { qs[lane] = qu; } if (sg == 1u) { qs[32u + lane] = qv; }
  workgroupBarrier();
  for (var j = li; j < T; j += 128u) {
    let kb = ${kr} * 768u + 256u + hd * 32u; let pb = ${pr} * 256u + hd * 32u;
    var a = 0.0;
    for (var cc = 0u; cc < 32u; cc++) { a += dot(qs[cc], qkv[kb + cc]) + dot(qs[32u + cc], p[pb + cc]); }
    s[j] = a * scale;
  }`);
  if (/subgroup/.test(c)) throw new Error('toNoSG: subgroup use left');
  return c;
};

// relative-position MHSA core (NeMo RelPositionMultiHeadAttention, full context):
//   s_ij = ((q_i + u)·k_j + (q_i + v)·p_{i−j}) / sqrt(128), softmax over j < T, out_i = Σ_j a_ij v_j.
// qkv [Mpad][3072] = q | k | v. v0.3: p = linear_pos(pos_emb) precomputed once per layer for PT = max frames (row
// n ↔ relative position PT−1−n; the sinusoidal row of a position does not depend on T), so the row for i − j is
// PT−1−i+j for every utterance length.
// One workgroup (4 subgroups) per (i, head): subgroup s takes keys j ≡ s (mod 4), lane l holds dims 4l..4l+3.
export const attention = (MAXT, PT) => /* wgsl */ `
enable subgroups;
${DIMS}
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(1) var<storage, read> p: array<vec4f>;
@group(0) @binding(2) var<storage, read> bu: array<vec4f>;
@group(0) @binding(3) var<storage, read> bv: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;
@group(0) @binding(10) var<uniform> ptu: vec4u;   // E685: bucketed table centre (was the constant ${PT})
var<workgroup> s: array<f32, ${MAXT}>;
var<workgroup> red: array<f32, 128>;
var<workgroup> part: array<vec4f, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32, @builtin(subgroup_invocation_id) lane: u32) {
  let i = wg.x; let hd = wg.y; let T = dims.w;
  let c4 = hd * 32u + lane;
  if (i >= T) { if (sg == 0u) { o[i * 256u + c4] = vec4f(0.0); } return; }
  let q = qkv[i * 768u + c4];
  let qu = q + bu[c4]; let qv = q + bv[c4];
  let scale = 0.08838834764831845;
  for (var j = sg; j < T; j += 4u) {
    let kk = qkv[j * 768u + 256u + c4];
    let pp = p[(ptu.x - 1u - i + j) * 256u + c4];
    let sc = subgroupAdd(dot(qu, kk) + dot(qv, pp)) * scale;
    if (lane == 0u) { s[j] = sc; }
  }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < T; j += 128u) { mx = max(mx, s[j]); }
  red[li] = mx;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] = max(red[li], red[li + st]); } workgroupBarrier(); }
  let m = red[0];
  workgroupBarrier();
  var sm = 0.0;
  for (var j = li; j < T; j += 128u) { let e = exp(s[j] - m); s[j] = e; sm += e; }
  red[li] = sm;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  var acc = vec4f(0.0);
  for (var j = sg; j < T; j += 4u) { acc += s[j] * qkv[j * 768u + 512u + c4]; }
  part[sg * 32u + lane] = acc;
  workgroupBarrier();
  if (sg == 0u) { o[i * 256u + c4] = (part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane]) * inv; }
}`;
