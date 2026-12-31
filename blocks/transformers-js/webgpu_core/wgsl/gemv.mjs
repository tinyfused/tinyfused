// SPDX-License-Identifier: MIT
// Decode GEMV: y[n] = Σ_k W[n, k] · x[k] (+ bias[n]), W [N, K] row-major (the nn.Linear weight layout), batch 1.
// One workgroup of WG invocations computes ROWS rows: each invocation walks K in vec4 / 32-weight-block steps with
// stride WG for all ROWS rows at once (x is read once per step and reused ROWS times), so every row's loads are
// coalesced along K. Partial sums reduce through wg_sum (subgroupAdd fast path or shared-memory tree).
//
// Weight formats:
//   f32 / f16    W as vec4 storage (K % 4 == 0).
//   Q8_0         per row, K/32 blocks; block j of row n = 8 u32 at qs[(n·K/32 + j)·8 …]: u32 i holds weights 4i..4i+3
//                as two's-complement bytes, little-endian. Scale d (binary16) per block, two per u32 in `scales`
//                (block index g → u32 g/2, low half for even g). w = d · q.
//   Q4_0         per row, K/32 blocks; block = 4 u32 at qs[(n·K/32 + j)·4 …]: u32 i holds weights 8i..8i+7 as nibbles
//                (weight 8i+t at bits 4t..4t+3), w = d · (q − 8). Scales as Q8_0.
// Dequantisation happens in registers (shifts and masks), never in memory.
import { MAX_WG_PER_DIM, ceilDiv, foldGrid, f16BitsToF32, f32ToF16Bits, header, kernel, reduceBuiltins, reduceSnippet, scalar, sgLaneArg, uniformBlock } from '../common.mjs';

export const GEMV_FORMATS = Object.freeze(['f32', 'f16', 'q8_0', 'q4_0']);
export const QK = 32;
const FIELDS = [['N', 'u32'], ['K', 'u32'], ['rowsPerY', 'u32'], ['hasBias', 'u32']];

/**
 * @param {{ format?: 'f32'|'f16'|'q8_0'|'q4_0', subgroups?: boolean, wg?: number, rows?: number, precision?: 'f16'|'f32' }} o
 * `precision` is the storage type of x, y and bias (weights follow `format`).
 */
export function gemvKernel({ format = 'f32', subgroups = false, wg = 128, rows = 4, precision } = {}) {
  if (!GEMV_FORMATS.includes(format)) throw new Error(`unknown gemv format ${format}`);
  const T = scalar(precision ?? (format === 'f16' ? 'f16' : 'f32'));
  const quant = format === 'q8_0' || format === 'q4_0';
  const needF16 = T === 'f16' || format === 'f16';
  const W = format === 'f16' ? 'f16' : 'f32';
  let decl = `@group(0) @binding(1) var<storage, read> x: array<vec4<${T}>>;\n` +
    `@group(0) @binding(2) var<storage, read_write> y: array<${T}>;\n` +
    `@group(0) @binding(3) var<storage, read> bias: array<${T}>;\n`;
  const bindings = [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }, { name: 'bias', kind: 'read' }];
  if (quant) {
    decl += '@group(0) @binding(4) var<storage, read> qs: array<u32>;\n@group(0) @binding(5) var<storage, read> scales: array<u32>;\n';
    bindings.push({ name: 'qs', kind: 'read' }, { name: 'scales', kind: 'read' });
  } else {
    decl += `@group(0) @binding(4) var<storage, read> w: array<vec4<${W}>>;\n`;
    bindings.push({ name: 'w', kind: 'read' });
  }

  let body;
  if (!quant) {
    body = `
  let kv = P.K / 4u;
  for (var k = lid; k < kv; k += ${wg}u) {
    let xv = vec4<f32>(x[k]);
    for (var r = 0u; r < ${rows}u; r++) {
      let n = row0 + r;
      if (n < P.N) { part[r] += dot(vec4<f32>(w[n * kv + k]), xv); }
    }
  }`;
  } else {
    const words = format === 'q8_0' ? 8 : 4;
    const unpack = format === 'q8_0'
      ? `
        for (var i = 0u; i < 8u; i++) {
          let q = qs[qbase + i];
          let wq = vec4<f32>(f32((i32(q << 24u)) >> 24u), f32((i32(q << 16u)) >> 24u),
                             f32((i32(q << 8u)) >> 24u), f32(i32(q) >> 24u));
          s += dot(wq, vec4<f32>(x[xb + i]));
        }`
      : `
        for (var i = 0u; i < 4u; i++) {
          let q = qs[qbase + i];
          let lo = vec4<f32>(f32(q & 15u), f32((q >> 4u) & 15u), f32((q >> 8u) & 15u), f32((q >> 12u) & 15u)) - 8.0;
          let hi = vec4<f32>(f32((q >> 16u) & 15u), f32((q >> 20u) & 15u), f32((q >> 24u) & 15u), f32(q >> 28u)) - 8.0;
          s += dot(lo, vec4<f32>(x[xb + 2u * i])) + dot(hi, vec4<f32>(x[xb + 2u * i + 1u]));
        }`;
    body = `
  let nb = P.K / ${QK}u;
  for (var j = lid; j < nb; j += ${wg}u) {
    let xb = j * 8u;
    for (var r = 0u; r < ${rows}u; r++) {
      let n = row0 + r;
      if (n < P.N) {
        let g = n * nb + j;
        let qbase = g * ${words}u;
        let sp = unpack2x16float(scales[g >> 1u]);
        let d = select(sp.x, sp.y, (g & 1u) == 1u);
        var s = 0.0;${unpack}
        part[r] += d * s;
      }
    }
  }`;
  }
  const code = `${header({ precision: needF16 ? 'f16' : 'f32', subgroups })}${uniformBlock(FIELDS)}${decl}${reduceSnippet({ wg, n: rows, subgroups })}
@compute @workgroup_size(${wg}, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32${reduceBuiltins(subgroups)}) {
  let row0 = (wid.y * P.rowsPerY + wid.x) * ${rows}u;
  var part: array<f32, ${rows}>;${body}
  let tot = wg_sum${rows}(part, lid, ${sgLaneArg(subgroups)});
  if (lid < ${rows}u) {
    let n = row0 + lid;
    if (n < P.N) {
      var v = tot[lid];
      if (P.hasBias != 0u) { v += f32(bias[n]); }
      y[n] = ${T}(v);
    }
  }
}
`;
  return kernel({
    name: `gemv_${format}_${T}${subgroups ? '_sg' : '_tree'}`, code, workgroupSize: [wg, 1, 1], fields: FIELDS, bindings,
    variant: { format, precision: T, subgroups, wg, rows },
    dispatch: ({ N }) => foldGrid(ceilDiv(N, rows)),
  });
}

/** Uniform values for a gemv call. K must be a multiple of 4 (dense) or 32 (quantised). */
export function gemvParams({ N, K, format = 'f32', hasBias = false, rows = 4 }) {
  const q = format === 'q8_0' || format === 'q4_0';
  if (K % (q ? QK : 4)) throw new Error(`gemv ${format} needs K % ${q ? QK : 4} == 0 (K = ${K})`);
  const groups = ceilDiv(N, rows);
  return { N, K, rowsPerY: Math.min(groups, MAX_WG_PER_DIM), hasBias: hasBias ? 1 : 0 };
}

// ---------------------------------------------------------------- host-side packers (exact WGSL layout)

function packScales(d) {
  const out = new Uint32Array(Math.ceil(d.length / 2));
  for (let g = 0; g < d.length; g++) out[g >> 1] |= f32ToF16Bits(d[g]) << ((g & 1) * 16);
  return out;
}
const scaleAt = (scales, g) => f16BitsToF32((scales[g >> 1] >>> ((g & 1) * 16)) & 0xffff);

/**
 * Q8_0: per 32 weights d = max|w| / 127 (stored binary16), q = round(w / d) ∈ [−127, 127].
 * @param {Float32Array|number[]} w row-major [N, K] @param {number} N @param {number} K
 * @returns {{ qs: Uint32Array, scales: Uint32Array, N: number, K: number, format: 'q8_0' }}
 */
export function packQ8_0(w, N, K) {
  if (K % QK) throw new Error(`Q8_0 needs K % 32 == 0 (K = ${K})`);
  if (w.length !== N * K) throw new Error(`weight has ${w.length} values, expected ${N * K}`);
  const nb = (N * K) / QK, qs = new Uint32Array(nb * 8), d = new Float32Array(nb);
  for (let g = 0; g < nb; g++) {
    let amax = 0;
    for (let t = 0; t < QK; t++) amax = Math.max(amax, Math.abs(w[g * QK + t]));
    const dh = f16BitsToF32(f32ToF16Bits(amax / 127));
    d[g] = dh;
    const inv = dh ? 1 / dh : 0;
    for (let t = 0; t < QK; t++) {
      const q = Math.max(-127, Math.min(127, Math.round(w[g * QK + t] * inv)));
      qs[g * 8 + (t >> 2)] |= (q & 0xff) << ((t & 3) * 8);
    }
  }
  return { qs, scales: packScales(d), N, K, format: 'q8_0' };
}

/**
 * Q4_0: per 32 weights, m = the value of largest magnitude, d = m / −8 (binary16), q = clamp(round(w / d) + 8, 0, 15).
 * @returns {{ qs: Uint32Array, scales: Uint32Array, N: number, K: number, format: 'q4_0' }}
 */
export function packQ4_0(w, N, K) {
  if (K % QK) throw new Error(`Q4_0 needs K % 32 == 0 (K = ${K})`);
  if (w.length !== N * K) throw new Error(`weight has ${w.length} values, expected ${N * K}`);
  const nb = (N * K) / QK, qs = new Uint32Array(nb * 4), d = new Float32Array(nb);
  for (let g = 0; g < nb; g++) {
    let m = 0;
    for (let t = 0; t < QK; t++) { const v = w[g * QK + t]; if (Math.abs(v) > Math.abs(m)) m = v; }
    const dh = f16BitsToF32(f32ToF16Bits(m / -8));
    d[g] = dh;
    const inv = dh ? 1 / dh : 0;
    for (let t = 0; t < QK; t++) {
      const q = Math.max(0, Math.min(15, Math.round(w[g * QK + t] * inv) + 8));
      qs[g * 4 + (t >> 3)] |= q << ((t & 7) * 4);
    }
  }
  for (let i = 0; i < qs.length; i++) qs[i] >>>= 0;
  return { qs, scales: packScales(d), N, K, format: 'q4_0' };
}

function quantized(pack, w, N, K, name) {
  if (!(Number.isInteger(N) && Number.isInteger(K) && N > 0 && K > 0)) throw new Error(`${name}: N and K must be positive integers (N = ${N}, K = ${K})`);
  if (K % QK) throw new Error(`${name} needs K % 32 == 0 (K = ${K}): one scale per 32 consecutive K values per row`);
  const pk = pack(w, N, K);
  return { ...pk, bytes: new Uint8Array(pk.qs.buffer, pk.qs.byteOffset, pk.qs.byteLength), scaleBits: new Uint16Array(pk.scales.buffer, pk.scales.byteOffset, (N * K) / QK) };
}
/**
 * Q8_0 quantizer for the quantized GEMM / GEMV: W [N, K] row-major f32 → packQ8_0's words plus `bytes` (a little-endian
 * byte view of qs: byte n·K + k is the int8 code of W[n][k]) and `scaleBits` (the binary16 scale of each group of 32,
 * group g = (n·K + k) / 32). Throws unless K % 32 == 0.
 */
export const quantizeQ8_0 = (w, N, K) => quantized(packQ8_0, w, N, K, 'quantizeQ8_0');
/** Q4_0 quantizer: as quantizeQ8_0, byte (n·K + k) / 2 holds W[n][k] as q + 8, even k in the low nibble. */
export const quantizeQ4_0 = (w, N, K) => quantized(packQ4_0, w, N, K, 'quantizeQ4_0');

/** The weights a packed Q8_0 / Q4_0 matrix decodes to (exactly what the shader multiplies by). */
export function dequantize({ qs, scales, N, K, format }) {
  const out = new Float32Array(N * K), nb = (N * K) / QK;
  for (let g = 0; g < nb; g++) {
    const d = scaleAt(scales, g);
    for (let t = 0; t < QK; t++) {
      const q = format === 'q8_0'
        ? ((qs[g * 8 + (t >> 2)] >>> ((t & 3) * 8)) << 24) >> 24
        : ((qs[g * 4 + (t >> 3)] >>> ((t & 7) * 4)) & 15) - 8;
      out[g * QK + t] = d * q;
    }
  }
  return out;
}
