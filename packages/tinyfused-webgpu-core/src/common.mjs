// SPDX-License-Identifier: MIT
// Shared pieces of every WGSL generator: the shader header (f16 / subgroups), the uniform block every kernel reads at
// @binding(0), the kernel spec shape the runtime and the parity harness consume, half-precision conversion for the
// host side, and the one workgroup reduction (subgroup fast path, shared-memory tree fallback).

/** Storage scalar type for a precision. */
export const scalar = (precision) => {
  if (precision !== 'f16' && precision !== 'f32') throw new Error(`precision must be 'f16' or 'f32', got ${precision}`);
  return precision;
};

/** `enable` directives for a variant. Subgroup builtins need `enable subgroups;` (Chrome 134+). */
export function header({ precision = 'f32', subgroups = false } = {}) {
  const lines = [];
  if (scalar(precision) === 'f16') lines.push('enable f16;');
  if (subgroups) lines.push('enable subgroups;');
  return lines.join('\n') + (lines.length ? '\n' : '');
}

/** The `struct Params` declaration + binding(0) for a list of [name, 'u32' | 'f32' | 'i32'] fields. */
export function uniformBlock(fields) {
  const body = fields.map(([n, t]) => `  ${n}: ${t},`).join('\n');
  return `struct Params {\n${body}\n}\n@group(0) @binding(0) var<uniform> P: Params;\n`;
}

/** Pack a params object into the uniform buffer layout of `fields` (4 bytes each, padded to 16 bytes). */
export function packParams(fields, values) {
  const bytes = Math.max(16, Math.ceil((fields.length * 4) / 16) * 16);
  const buf = new ArrayBuffer(bytes), dv = new DataView(buf);
  fields.forEach(([name, type], i) => {
    const v = values[name];
    if (v === undefined || v === null || Number.isNaN(Number(v))) throw new Error(`uniform field ${name} is missing`);
    if (type === 'f32') dv.setFloat32(i * 4, Number(v), true);
    else if (type === 'i32') dv.setInt32(i * 4, Number(v), true);
    else {
      if (!Number.isInteger(Number(v)) || v < 0 || v > 0xffffffff) throw new Error(`uniform field ${name} = ${v} is not a u32`);
      dv.setUint32(i * 4, Number(v), true);
    }
  });
  return buf;
}

/**
 * A generated kernel. `bindings[i]` is @binding(i) of @group(0): binding 0 is always the uniform `params`.
 * `dispatch(values)` gives the workgroup counts for a call; `pack(values)` the uniform bytes.
 */
export function kernel({ name, code, workgroupSize, fields, bindings, dispatch, variant }) {
  const spec = {
    name, code, entryPoint: 'main', workgroupSize, fields,
    bindings: [{ name: 'params', kind: 'uniform' }, ...bindings],
    variant: Object.freeze({ ...variant }),
    dispatch, pack: (values) => packParams(fields, values),
  };
  return Object.freeze(spec);
}

export const ceilDiv = (a, b) => Math.floor((a + b - 1) / b);
export const ilog2 = (n) => 31 - Math.clz32(n);
export const isPow2 = (n) => Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;

/** Dispatch counts above the per-dimension limit fold into y (the shader recombines with `nwg`). */
export const MAX_WG_PER_DIM = 65535;

/** `groups` workgroups as an [x, y, 1] grid folded at MAX_WG_PER_DIM: [0, 0, 1] for an empty input (WebGPU accepts a
 *  zero-sized dispatch); throws when even the folded grid is over the limit. */
export function foldGrid(groups) {
  if (!(Number.isInteger(groups) && groups >= 0)) throw new Error(`workgroup count ${groups} must be a non-negative integer`);
  const x = Math.min(groups, MAX_WG_PER_DIM), y = x ? ceilDiv(groups, x) : 0;
  if (y > MAX_WG_PER_DIM) throw new Error(`grid of ${groups} workgroups exceeds 65535 per dimension`);
  return [x, y, 1];
}

// ---------------------------------------------------------------- half precision on the host

const f32buf = new Float32Array(1), u32buf = new Uint32Array(f32buf.buffer);
/** IEEE binary16 bits of a number, round-to-nearest-even (overflow → ±inf, NaN kept). */
export function f32ToF16Bits(value) {
  f32buf[0] = value;
  const x = u32buf[0], sign = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff, mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    const m = mant | 0x800000, shift = 14 - e;
    let h = m >>> shift;
    const rem = m & ((1 << shift) - 1), half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h += 1;
    return sign | h;
  }
  let h = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h += 1;
  return sign | h;
}
/** The number a binary16 bit pattern encodes. */
export function f16BitsToF32(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >>> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 0x1f) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}
/** Round a number to the nearest binary16 value. */
export const f16round = (v) => f16BitsToF32(f32ToF16Bits(v));
/** Float32 data → Uint16Array of binary16 bits (upload layout of an f16 storage buffer). */
export function toF16Array(data) {
  const out = new Uint16Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = f32ToF16Bits(data[i]);
  return out;
}
/** Uint16Array of binary16 bits → Float32Array. */
export function fromF16Array(bits) {
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i++) out[i] = f16BitsToF32(bits[i]);
  return out;
}

// ---------------------------------------------------------------- workgroup reduction

/**
 * WGSL for `fn wg_sum{N}(v: array<f32, N>, lid: u32, sg_lane: u32) -> array<f32, N>`: the sum over the whole
 * workgroup of each of N values, returned to every invocation. Call it from uniform control flow.
 *
 * Subgroup path: subgroupAdd inside each subgroup, then one leader per subgroup claims a slot with an atomic counter
 * and writes its partials there. It never assumes the subgroup size or that subgroups are contiguous ranges of
 * local_invocation_index (neither is guaranteed by WebGPU); slots are sized for the smallest legal subgroup (4).
 * The order of the per-subgroup partials follows the atomic order (the last bit may vary run to run).
 * Fallback: shared-memory tree over the workgroup (power-of-two size).
 */
export function reduceSnippet({ wg, n = 1, subgroups = false }) {
  if (!isPow2(wg)) throw new Error(`workgroup size ${wg} must be a power of two`);
  const A = `array<f32, ${n}>`;
  if (subgroups) {
    const slots = wg / 4;
    return `
var<workgroup> red_part: array<f32, ${slots * n}>;
var<workgroup> red_count: atomic<u32>;
fn wg_sum${n}(v: ${A}, lid: u32, sg_lane: u32) -> ${A} {
  workgroupBarrier();
  if (lid == 0u) { atomicStore(&red_count, 0u); }
  workgroupBarrier();
  var s: ${A};
  for (var r = 0u; r < ${n}u; r++) { s[r] = subgroupAdd(v[r]); }
  if (sg_lane == 0u) {
    let k = atomicAdd(&red_count, 1u);
    for (var r = 0u; r < ${n}u; r++) { red_part[k * ${n}u + r] = s[r]; }
  }
  workgroupBarrier();
  let count = atomicLoad(&red_count);
  var t: ${A};
  for (var i = 0u; i < count; i++) {
    for (var r = 0u; r < ${n}u; r++) { t[r] += red_part[i * ${n}u + r]; }
  }
  return t;
}
`;
  }
  return `
var<workgroup> red_tree: array<f32, ${wg * n}>;
fn wg_sum${n}(v: ${A}, lid: u32, sg_lane: u32) -> ${A} {
  workgroupBarrier();
  for (var r = 0u; r < ${n}u; r++) { red_tree[r * ${wg}u + lid] = v[r]; }
  workgroupBarrier();
  for (var stride = ${wg / 2}u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      for (var r = 0u; r < ${n}u; r++) { red_tree[r * ${wg}u + lid] += red_tree[r * ${wg}u + lid + stride]; }
    }
    workgroupBarrier();
  }
  var t: ${A};
  for (var r = 0u; r < ${n}u; r++) { t[r] = red_tree[r * ${wg}u]; }
  return t;
}
`;
}

/** Entry-point builtins for kernels that reduce: adds subgroup_invocation_id only when subgroups are on. */
export const reduceBuiltins = (subgroups) => (subgroups ? ', @builtin(subgroup_invocation_id) sg_lane: u32' : '');
/** The `sg_lane` argument to pass to wg_sumN (0 when subgroups are off; the tree ignores it). */
export const sgLaneArg = (subgroups) => (subgroups ? 'sg_lane' : '0u');

/** Exact-GELU in WGSL via erf (Abramowitz–Stegun 7.1.26, |err| ≤ 1.5e-7) and SiLU. */
export const ACTIVATIONS = `
fn tf_erf(x: f32) -> f32 {
  let s = sign(x);
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return s * y;
}
fn tf_gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + tf_erf(x * 0.7071067811865476)); }
fn tf_silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
`;
