// SPDX-License-Identifier: MIT
// Tiled GEMM: C[b] = epilogue(A[b] · B[b]), A [M, K], B [K, N], C [M, N] row-major, batch b on workgroup z with
// element strides (0 = broadcast). Storage f16 or f32; accumulation in f32 on every path.
//
// Portable path (every WebGPU device): register-blocked tiles. 'large' BM = BN = 64, BK = 16 on 16 × 8 invocations,
// each an 8 × 4 register micro-tile; 'small' 32 × 32 × 16 on 8 × 8 invocations with 4 × 4 (better occupancy when M
// or N is small). Shared tiles are k-major vec4 of the storage type (f16 halves the shared traffic): per k step an
// invocation reads TM/4 + TN/4 vec4 and issues TM · TN/4 vec4 FMAs. Micro-tile rows / columns are interleaved by
// the invocation grid (vec4 group g of invocation x is x + g · WX), so neighbouring invocations read neighbouring
// vec4 (conflict-free) and store neighbouring columns (coalesced). The next K slab is fetched into registers while
// the current one is multiplied (software pipelining).
// Subgroup-matrix path (opt-in `subgroupMatrix: true`, device feature 'chromium-experimental-subgroup-matrix' with an
// f32 8×8×8 config): each subgroup owns a 32 × 32 (large) / 16 × 16 (small) block as 8×8 f32 result matrices; A / B
// stream through shared memory as f32, so f16 storage still multiplies and accumulates in f32.
// `aligned: true` binds A and B as vec4 arrays (needs K % 4 == 0 and N % 4 == 0): one 16-byte global load per
// element group; otherwise scalar, bounds-checked loads (any shape).
// Epilogues: NONE, BIAS, BIAS_GELU (exact erf GELU), BIAS_SILU, BIAS_RELU, BIAS_RESIDUAL_ADD (C = A·B + bias + R),
// BIAS_GELU_TANH (the tanh approximation, SigLIP / gelu_pytorch_tanh) and BIAS_QUICK_GELU (x · sigmoid(1.702 x), CLIP).
// The last two append their own WGSL helper, so the other variants' shader text is unchanged.
// Weight-only quantized B (`weights: 'q8_0' | 'q4_0'`, kernels gemm_q8_* / gemm_q4_*, also gemmQ8Kernel / gemmQ4Kernel):
// the weight is W [N, K] row-major (nn.Linear), C = epilogue(A · Wᵀ), packed exactly as the GEMV formats (gemv.mjs:
// group 32 along K per output row, one binary16 scale per group two per u32, Q8_0 int8 codes four per u32, Q4_0
// (q + 8) nibbles eight per u32, low nibble = even k; quantizeQ8_0 / quantizeQ4_0 produce them). The B operand goes
// through the matmul cores' 'nk' layout: each vec4 load reads one u32 (Q8_0) or half of one (Q4_0) plus the group
// scale and dequantises in registers with shifts, masks and a manual sign extension (no packed-integer builtins),
// then lands in the shared Bs tile in the tile's type, so the multiply-accumulate part is the dense one. f16
// storage rounds d · q to binary16 on the way into Bs (the subgroup-matrix path keeps f32 tiles). Needs K % 32 == 0;
// `aligned` vectorises only the A loads (K % 4 and strideA % 4); strideB counts weights and must be a multiple of
// 32 (0 shares one weight across the batch).
import { ACTIVATIONS, MAX_WG_PER_DIM, ceilDiv, header, kernel, scalar, uniformBlock } from '../common.mjs';
import { GEMM_SGMAT_TILES, GEMM_TILES, SGMAT_BUILTINS, sgmatHeader, subgroupMatrixMatmulWGSL, tiledMatmulWGSL, tileOf } from './matmul_core.mjs';

export const EPILOGUES = Object.freeze(['NONE', 'BIAS', 'BIAS_GELU', 'BIAS_SILU', 'BIAS_RELU', 'BIAS_RESIDUAL_ADD', 'BIAS_GELU_TANH', 'BIAS_QUICK_GELU']);
/** B operand storage: dense [K, N] in the storage type, or a quantized [N, K] weight. */
export const GEMM_WEIGHTS = Object.freeze(['dense', 'q8_0', 'q4_0']);
const QUANT_GROUP = 32;
export { GEMM_TILES, GEMM_SGMAT_TILES };
const FIELDS = [['M', 'u32'], ['N', 'u32'], ['K', 'u32'], ['batch', 'u32'],
  ['strideA', 'u32'], ['strideB', 'u32'], ['strideC', 'u32'], ['strideR', 'u32']];

/** The tile a shape should use: 'small' when either output side is below one large tile. */
export const pickGemmTile = (M, N) => (M <= 32 || N <= 32 ? 'small' : 'large');

const EPI = {
  NONE: (v) => v,
  BIAS: (v) => `${v} + f32(bias[col])`,
  BIAS_GELU: (v) => `tf_gelu(${v} + f32(bias[col]))`,
  BIAS_SILU: (v) => `tf_silu(${v} + f32(bias[col]))`,
  BIAS_RELU: (v) => `max(${v} + f32(bias[col]), 0.0)`,
  BIAS_RESIDUAL_ADD: (v) => `${v} + f32(bias[col]) + f32(resid[P.strideR * bz + row * P.N + col])`,
  BIAS_GELU_TANH: (v) => `tf_gelu_tanh(${v} + f32(bias[col]))`,
  BIAS_QUICK_GELU: (v) => `tf_quick_gelu(${v} + f32(bias[col]))`,
};
/* tanh(u) as 1 − 2 / (exp(2u) + 1): saturates to ±1 instead of inf / inf = NaN for large |u|; the constants are the
   f32 values the exports store (0.044715, √(2/π)). quick_gelu: x / (1 + exp(−1.702 x)) = x · sigmoid(1.702 x). */
export const EPILOGUE_HELPERS = Object.freeze({
  BIAS_GELU_TANH: `fn tf_gelu_tanh(x: f32) -> f32 {
  let u = 0.7978845834732056 * (x + 0.044714998453855515 * x * x * x);
  return 0.5 * x * (2.0 - 2.0 / (exp(2.0 * u) + 1.0));
}
`,
  BIAS_QUICK_GELU: `fn tf_quick_gelu(x: f32) -> f32 { return x / (1.0 + exp(-1.702 * x)); }
`,
});

/* Quantized B: W[n][k .. k+3] (k % 4 == 0, never crossing a group) as f32, zero outside the matrix. e is the element
   index of the packed [N, K] weight (+ the batch offset), g its group. */
const QUANT_LOADER = {
  q8_0: `  let q = qs[e >> 2u];
  return d * vec4<f32>(f32(i32(q << 24u) >> 24u), f32(i32(q << 16u) >> 24u), f32(i32(q << 8u) >> 24u), f32(i32(q) >> 24u));`,
  q4_0: `  let q = qs[e >> 3u] >> ((e & 4u) << 2u);
  return d * (vec4<f32>(f32(q & 15u), f32((q >> 4u) & 15u), f32((q >> 8u) & 15u), f32((q >> 12u) & 15u)) - 8.0);`,
};
const quantLoader = (weights) => `fn ld_qw4(n: u32, k: u32) -> vec4<f32> {
  if (n >= P.N || k >= P.K) { return vec4<f32>(); }
  let e = bbase + n * P.K + k;
  let g = e >> 5u;
  let sp = unpack2x16float(scales[g >> 1u]);
  let d = select(sp.x, sp.y, (g & 1u) == 1u);
${QUANT_LOADER[weights]}
}
`;

/**
 * @param {{ precision?: 'f16'|'f32', epilogue?: string, tile?: 'large'|'small'|object, aligned?: boolean, subgroupMatrix?: boolean, weights?: 'dense'|'q8_0'|'q4_0' }} o
 */
export function gemmKernel({ precision = 'f32', epilogue = 'NONE', tile = 'large', aligned = false, subgroupMatrix = false, weights = 'dense' } = {}) {
  const T = scalar(precision);
  if (!EPILOGUES.includes(epilogue)) throw new Error(`unknown epilogue ${epilogue}`);
  if (!GEMM_WEIGHTS.includes(weights)) throw new Error(`unknown gemm weights ${weights} (one of ${GEMM_WEIGHTS.join(', ')})`);
  const quant = weights !== 'dense';
  const hasBias = epilogue !== 'NONE', hasRes = epilogue === 'BIAS_RESIDUAL_ADD';
  const bindings = [{ name: 'a', kind: 'read' }, ...(quant ? [{ name: 'qs', kind: 'read' }, { name: 'scales', kind: 'read' }] : [{ name: 'b', kind: 'read' }]), { name: 'c', kind: 'storage' }];
  if (hasBias) bindings.push({ name: 'bias', kind: 'read' });
  if (hasRes) bindings.push({ name: 'resid', kind: 'read' });
  const elem = aligned ? `vec4<${T}>` : T, at = (name) => bindings.findIndex((b) => b.name === name) + 1;
  let decl = `@group(0) @binding(1) var<storage, read> a: array<${elem}>;\n` +
    (quant ? `@group(0) @binding(2) var<storage, read> qs: array<u32>;\n@group(0) @binding(3) var<storage, read> scales: array<u32>;\n`
      : `@group(0) @binding(2) var<storage, read> b: array<${elem}>;\n`) +
    `@group(0) @binding(${at('c')}) var<storage, read_write> c: array<${T}>;\n`;
  if (hasBias) decl += `@group(0) @binding(${at('bias')}) var<storage, read> bias: array<${T}>;\n`;
  if (hasRes) decl += `@group(0) @binding(${at('resid')}) var<storage, read> resid: array<${T}>;\n`;
  // operand loads in the storage type (W) or as f32 (the subgroup-matrix path's f32 tiles)
  const loads = (W) => ({
    rowA: (gm, gk) => (aligned
      ? `select(vec4<${W}>(), vec4<${W}>(a[(abase + (${gm}) * P.K + ${gk}) / 4u]), ${gm} < P.M && ${gk} < P.K)`
      : `vec4<${W}>(${W}(ldA(${gm}, ${gk})), ${W}(ldA(${gm}, ${gk} + 1u)), ${W}(ldA(${gm}, ${gk} + 2u)), ${W}(ldA(${gm}, ${gk} + 3u)))`),
    vecB: (gk, gn) => (aligned
      ? `select(vec4<${W}>(), vec4<${W}>(b[(bbase + (${gk}) * P.N + ${gn}) / 4u]), ${gk} < P.K && ${gn} < P.N)`
      : `vec4<${W}>(${W}(ldB(${gk}, ${gn})), ${W}(ldB(${gk}, ${gn} + 1u)), ${W}(ldB(${gk}, ${gn} + 2u)), ${W}(ldB(${gk}, ${gn} + 3u)))`),
  });
  // scalar loaders: the batch offset travels as a private (set once at entry)
  const ldAFn = `fn ldA(r: u32, k: u32) -> ${T} { if (r < P.M && k < P.K) { return a[abase + r * P.K + k]; } return ${T}(0.0); }\n`;
  let scalarLoads = aligned ? '' : `var<private> abase: u32;
var<private> bbase: u32;
${ldAFn}fn ldB(k: u32, n: u32) -> ${T} { if (k < P.K && n < P.N) { return b[bbase + k * P.N + n]; } return ${T}(0.0); }
`;
  let bases = aligned ? '  let abase = P.strideA * bz;\n  let bbase = P.strideB * bz;' : '  abase = P.strideA * bz;\n  bbase = P.strideB * bz;';
  if (quant) {
    // the weight loader is a function, so its batch offset is always a private
    scalarLoads = `${aligned ? '' : `var<private> abase: u32;\n`}var<private> bbase: u32;\n${aligned ? '' : ldAFn}${quantLoader(weights)}`;
    bases = `  ${aligned ? 'let ' : ''}abase = P.strideA * bz;\n  bbase = P.strideB * bz;`;
  }
  const bOperand = (W) => (quant ? { layout: 'nk', row: (gn, gk) => (W === 'f32' ? `ld_qw4(${gn}, ${gk})` : `vec4<${W}>(ld_qw4(${gn}, ${gk}))`) } : { layout: 'kn', vec: loads(W).vecB });
  const prefix = quant ? `gemm_${weights.slice(0, 2)}_` : 'gemm_';
  let core, entry, head, name, variantTile;
  if (subgroupMatrix) {
    const L = loads('f32');
    core = subgroupMatrixMatmulWGSL({ tile, ldA: L.rowA, b: bOperand('f32'), rows: 'P.M', cols: 'P.N',
      store: (row, col, v) => `c[P.strideC * bz + ${row} * P.N + ${col}] = ${T}(${EPI[epilogue](v)});` });
    head = sgmatHeader(T);
    entry = `fn main(@builtin(workgroup_id) wid: vec3<u32>, ${SGMAT_BUILTINS})`;
    name = `${prefix}${T}_sgmat_${core.label}_${epilogue.toLowerCase()}${aligned ? '_vec4' : ''}`;
    variantTile = core.label;
  } else {
    const t = tileOf(tile), L = loads(T);
    core = tiledMatmulWGSL({ T, tile: t, rowA: L.rowA, b: bOperand(T) });
    head = header({ precision: T });
    entry = 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) loc: vec3<u32>,\n        @builtin(local_invocation_index) lid: u32)';
    name = `${prefix}${T}_${t.label}_${epilogue.toLowerCase()}${aligned ? '_vec4' : ''}`;
    variantTile = t.label;
  }
  const st4 = subgroupMatrix ? '' : `
fn st1(bz: u32, row: u32, col: u32, v: f32) {
  if (col < P.N) { c[P.strideC * bz + row * P.N + col] = ${T}(${EPI[epilogue]('v')}); }
}
fn st4(row: u32, col: u32, v: vec4<f32>) {
  if (row >= P.M) { return; }
  st1(bz_g, row, col, v.x); st1(bz_g, row, col + 1u, v.y); st1(bz_g, row, col + 2u, v.z); st1(bz_g, row, col + 3u, v.w);
}
var<private> bz_g: u32;
`;
  const code = `${head}${uniformBlock(FIELDS)}${decl}${hasBias ? ACTIVATIONS : ''}${EPILOGUE_HELPERS[epilogue] ?? ''}
${core.shared}${scalarLoads}${st4}
@compute @workgroup_size(${core.workgroupSize.join(', ')})
${entry} {
  let bz = wid.z;
  let row0 = wid.y * ${core.BM}u;
  let col0 = wid.x * ${core.BN}u;
${bases}${subgroupMatrix ? '' : '\n  bz_g = bz;'}
${core.body}}
`;
  const { BM, BN } = core;
  const variant = subgroupMatrix ? { precision: T, epilogue, tile: variantTile, aligned, subgroupMatrix: true } : { precision: T, epilogue, tile: variantTile, aligned };
  if (quant) variant.weights = weights;
  return kernel({
    name, code, workgroupSize: core.workgroupSize, fields: FIELDS, bindings, variant,
    dispatch: (params) => {
      const { M, N, batch = 1 } = params;
      // vec4 operand loads on a misaligned shape would read across rows: fail loudly instead
      if (aligned && params.K !== undefined && !gemmAligned({ ...params, weights })) throw new Error(quant ? 'aligned quantized gemm needs K and strideA to be multiples of 4' : 'aligned gemm needs K, N and the A / B strides to be multiples of 4');
      if (quant && params.K !== undefined && (params.K % QUANT_GROUP || params.strideB % QUANT_GROUP)) throw new Error(`gemm ${weights} needs K % 32 == 0 and strideB % 32 == 0`);
      const x = ceilDiv(N, BN), y = ceilDiv(M, BM);
      if (x > MAX_WG_PER_DIM || y > MAX_WG_PER_DIM || batch > MAX_WG_PER_DIM) throw new Error('gemm grid exceeds 65535 per dimension');
      return [x, y, batch];
    },
  });
}

/** Uniform values for a call: M, N, K, batch and per-batch element strides (0 broadcasts that operand). With quantized
 *  `weights`, strideB counts weights of the packed [N, K] matrix (a multiple of 32) and K must be a multiple of 32. */
export function gemmParams({ M, N, K, batch = 1, strideA = M * K, strideB = K * N, strideC = M * N, strideR = M * N, aligned = false, weights = 'dense' }) {
  if (!GEMM_WEIGHTS.includes(weights)) throw new Error(`unknown gemm weights ${weights} (one of ${GEMM_WEIGHTS.join(', ')})`);
  if (weights !== 'dense') {
    if (K % QUANT_GROUP) throw new Error(`gemm ${weights} needs K % 32 == 0 (K = ${K})`);
    if (strideB % QUANT_GROUP) throw new Error(`gemm ${weights} needs strideB % 32 == 0 (whole groups; 0 shares the weight), got ${strideB}`);
    if (aligned && !gemmAligned({ M, N, K, strideA, weights })) throw new Error('aligned quantized gemm needs K and strideA to be multiples of 4');
  } else if (aligned && (K % 4 || N % 4 || strideA % 4 || strideB % 4)) throw new Error('aligned gemm needs K, N and the A / B strides to be multiples of 4');
  return { M, N, K, batch, strideA, strideB, strideC, strideR };
}

/** True when `gemmParams(shape)` may use `aligned: true` (vec4 operand loads; quantized weights: only A is vec4). */
export const gemmAligned = ({ M, N, K, strideA = M * K, strideB = K * N, weights = 'dense' }) =>
  (weights === 'dense' ? !(K % 4 || N % 4 || strideA % 4 || strideB % 4) : !(K % 4 || strideA % 4));

/** gemm_q8: C = epilogue(A · Wᵀ) with W a Q8_0 [N, K] weight (quantizeQ8_0); options as gemmKernel. */
export const gemmQ8Kernel = (o = {}) => gemmKernel({ ...o, weights: 'q8_0' });
/** gemm_q4: C = epilogue(A · Wᵀ) with W a Q4_0 [N, K] weight (quantizeQ4_0); options as gemmKernel. */
export const gemmQ4Kernel = (o = {}) => gemmKernel({ ...o, weights: 'q4_0' });
