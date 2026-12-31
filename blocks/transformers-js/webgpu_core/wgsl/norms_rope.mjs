// SPDX-License-Identifier: MIT
// Row-wise normalisation and position / gating kernels.
//   layerNormKernel  y = (h − mean) / sqrt(var + eps) · gamma + beta, h = x (+ residual). One workgroup per row; the
//                    mean and the centred variance are two workgroup reductions (centred: no E[x²] − E[x]²
//                    cancellation). With residual, h is also written to `hOut` (the pre-norm residual stream).
//   rmsNormKernel    y = h / sqrt(mean(h²) + eps) · gamma, same residual fusion.
//   ropeKernel       in-place rotary embedding on [tokens, heads, headDim]; 'half' pairs (i, i + rot/2) (rotate_half,
//                    NeoX / HF) or 'interleaved' pairs (2i, 2i + 1) (GPT-J); 1D: one position per token; 2D: the
//                    first headDim/2 dims rotate by the token's y position and the rest by its x position (ViT-style).
//   swigluKernel     out = silu(gate) · up, gate / up as two buffers or one [M, 2F] buffer (gate first).
//   Norms and SwiGLU take `vec4: true` (D / F % 4 == 0) for vec4 loads / stores; pickNormVec4 / pickSwigluVec4
//   say where that measured faster.
import { ACTIVATIONS, MAX_WG_PER_DIM, ceilDiv, foldGrid, header, kernel, reduceBuiltins, reduceSnippet, scalar, sgLaneArg, uniformBlock } from '../common.mjs';

const NORM_FIELDS = [['rows', 'u32'], ['D', 'u32'], ['eps', 'f32'], ['rowsPerY', 'u32']];
export const normParams = ({ rows, D, eps = 1e-5 }) => ({ rows, D, eps, rowsPerY: Math.min(rows, MAX_WG_PER_DIM) });

function normKernel(kind, { precision = 'f32', residual = false, subgroups = false, wg = 128, vec4 = false } = {}) {
  const T = scalar(precision), ln = kind === 'layernorm';
  // vec4: every buffer is read / written as vec4<T> (requires D % 4 == 0, checked by dispatch); the row loops run
  // over D / 4 vectors, the reductions still accumulate in f32
  const E = vec4 ? `vec4<${T}>` : T, F = vec4 ? 'vec4<f32>' : 'f32', S = vec4 ? 'P.D / 4u' : 'P.D';
  const bindings = [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }, { name: 'gamma', kind: 'read' }];
  let decl = `@group(0) @binding(1) var<storage, read> x: array<${E}>;\n@group(0) @binding(2) var<storage, read_write> y: array<${E}>;\n` +
    `@group(0) @binding(3) var<storage, read> gamma: array<${E}>;\n`;
  let n = 4;
  if (ln) { decl += `@group(0) @binding(${n}) var<storage, read> beta: array<${E}>;\n`; bindings.push({ name: 'beta', kind: 'read' }); n++; }
  if (residual) {
    decl += `@group(0) @binding(${n}) var<storage, read> resid: array<${E}>;\n@group(0) @binding(${n + 1}) var<storage, read_write> h_out: array<${E}>;\n`;
    bindings.push({ name: 'resid', kind: 'read' }, { name: 'hOut', kind: 'storage' });
  }
  const load = residual ? `${F}(x[base + c]) + ${F}(resid[base + c])` : `${F}(x[base + c])`;
  const sum = vec4 ? (v) => `dot(${v}, vec4<f32>(1.0))` : (v) => v;
  const sq = vec4 ? (v) => `dot(${v}, ${v})` : (v) => `${v} * ${v}`;
  const lane = sgLaneArg(subgroups);
  const stats = ln ? `
  var s1: array<f32, 1>;
  for (var c = lid; c < n_el; c += ${wg}u) { let hv = ${load};${residual ? ' h_out[base + c] = ' + E + '(hv);' : ''} s1[0] += ${sum('hv')}; }
  let mean = wg_sum1(s1, lid, ${lane})[0] / f32(P.D);
  var s2: array<f32, 1>;
  for (var c = lid; c < n_el; c += ${wg}u) { let dv = ${load} - mean; s2[0] += ${sq('dv')}; }
  let rstd = inverseSqrt(wg_sum1(s2, lid, ${lane})[0] / f32(P.D) + P.eps);
  for (var c = lid; c < n_el; c += ${wg}u) {
    y[base + c] = ${E}((${load} - mean) * rstd * ${F}(gamma[c]) + ${F}(beta[c]));
  }` : `
  var s2: array<f32, 1>;
  for (var c = lid; c < n_el; c += ${wg}u) { let hv = ${load};${residual ? ' h_out[base + c] = ' + E + '(hv);' : ''} s2[0] += ${sq('hv')}; }
  let rstd = inverseSqrt(wg_sum1(s2, lid, ${lane})[0] / f32(P.D) + P.eps);
  for (var c = lid; c < n_el; c += ${wg}u) {
    y[base + c] = ${E}((${load}) * rstd * ${F}(gamma[c]));
  }`;
  const code = `${header({ precision, subgroups })}${uniformBlock(NORM_FIELDS)}${decl}${reduceSnippet({ wg, n: 1, subgroups })}
@compute @workgroup_size(${wg}, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32${reduceBuiltins(subgroups)}) {
  let row = wid.y * P.rowsPerY + wid.x;
  if (row >= P.rows) { return; }
  let n_el = ${S};
  let base = row * n_el;${stats}
}
`;
  return kernel({
    name: `${kind}_${T}${residual ? '_residual' : ''}${subgroups ? '_sg' : '_tree'}${vec4 ? '_vec4' : ''}`, code, workgroupSize: [wg, 1, 1], fields: NORM_FIELDS, bindings,
    variant: { precision: T, residual, subgroups, wg, vec4 },
    dispatch: ({ rows, D }) => {
      if (vec4 && D % 4) throw new Error(`${kind} vec4 needs D % 4 == 0, got D=${D}`);
      return foldGrid(rows);
    },
  });
}

/**
 * Whether `vec4: true` measured faster for a norm shape (Apple M3 Pro, Chrome 158; needs D % 4 == 0). f16: 1.1-2.3×
 * on 197×384 .. 4096×1024, except the residual rmsnorm at 4096×1024 (0.95-1.04×). f32 below ~2M elements: 1.15-2.4×,
 * except the residual norms at 1024×768 (0.98-1.07×); at 4096×1024 f32 is bandwidth-bound (0.95-1.03×), so false.
 */
export const pickNormVec4 = ({ rows, D, precision = 'f32' }) => D % 4 === 0 && (precision === 'f16' || rows * D < 1 << 21);

/** LayerNorm over the last dimension; `residual` fuses h = x + residual (written to hOut) before the norm. */
export const layerNormKernel = (o) => normKernel('layernorm', o);
/** RMSNorm over the last dimension, same residual fusion. */
export const rmsNormKernel = (o) => normKernel('rmsnorm', o);

// ---------------------------------------------------------------- RoPE

export const ROPE_STYLES = Object.freeze(['half', 'interleaved']);
const ROPE_FIELDS = [['tokens', 'u32'], ['heads', 'u32'], ['headDim', 'u32'], ['rotDim', 'u32'], ['log2Theta', 'f32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];

/**
 * @param {{ precision?: 'f16'|'f32', style?: 'half'|'interleaved', dims?: 1|2 }} o
 * Buffers: x [tokens, heads, headDim] (in place), pos u32 [tokens] (1D) or [tokens, 2] = (y, x) (2D).
 * 1D rotates the first rotDim dims; 2D rotates dims [0, headDim/2) by y and [headDim/2, headDim) by x (rotDim
 * = headDim/2 per axis). Frequencies: theta^(−2i / rotDim), angle = pos · freq, computed in f32.
 */
export function ropeKernel({ precision = 'f32', style = 'half', dims = 1 } = {}) {
  const T = scalar(precision);
  if (!ROPE_STYLES.includes(style)) throw new Error(`unknown rope style ${style}`);
  if (dims !== 1 && dims !== 2) throw new Error('rope dims must be 1 or 2');
  // pair index p ∈ [0, rotDim/2) of section `sec` (2D: two sections of rotDim each)
  const pair = style === 'half'
    ? 'let i0 = off + p; let i1 = off + p + hr;'
    : 'let i0 = off + 2u * p; let i1 = off + 2u * p + 1u;';
  const code = `${header({ precision })}${uniformBlock(ROPE_FIELDS)}
@group(0) @binding(1) var<storage, read_write> x: array<${T}>;
@group(0) @binding(2) var<storage, read> pos: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let hr = P.rotDim / 2u;
  let per_head = hr * ${dims}u;
  let idx = gid.y * nwg.x * 64u + gid.x;
  if (idx >= P.tokens * P.heads * per_head) { return; }
  let t = idx / (P.heads * per_head);
  let rem = idx % (P.heads * per_head);
  let hh = rem / per_head;
  let sec = (rem % per_head) / hr;
  let p = rem % hr;
  let position = f32(pos[t * ${dims}u + sec]);
  let off = (t * P.heads + hh) * P.headDim + sec * P.rotDim;
  ${pair}
  let freq = exp2(-f32(2u * p) / f32(P.rotDim) * P.log2Theta);
  let ang = position * freq;
  let cs = cos(ang);
  let sn = sin(ang);
  let a = f32(x[i0]);
  let b = f32(x[i1]);
  x[i0] = ${T}(a * cs - b * sn);
  x[i1] = ${T}(b * cs + a * sn);
}
`;
  return kernel({
    name: `rope${dims}d_${style}_${T}`, code, workgroupSize: [64, 1, 1], fields: ROPE_FIELDS,
    bindings: [{ name: 'x', kind: 'storage' }, { name: 'pos', kind: 'read' }], variant: { precision: T, style, dims },
    dispatch: ({ tokens, heads, rotDim }) => foldGrid(ceilDiv(tokens * heads * (rotDim / 2) * dims, 64)),
  });
}

export function ropeParams({ tokens, heads, headDim, rotDim, theta = 10000, dims = 1 }) {
  const r = rotDim ?? (dims === 2 ? headDim / 2 : headDim);
  if (r % 2 || r * dims > headDim) throw new Error(`rotDim ${r} must be even and rotDim × dims ≤ headDim ${headDim}`);
  return { tokens, heads, headDim, rotDim: r, log2Theta: Math.log2(theta), pad0: 0, pad1: 0, pad2: 0 };
}

// ---------------------------------------------------------------- SwiGLU

const SWIGLU_FIELDS = [['M', 'u32'], ['F', 'u32'], ['pad0', 'u32'], ['pad1', 'u32']];
/**
 * @param {{ precision?: 'f16'|'f32', layout?: 'split'|'concat', vec4?: boolean, act?: 'silu'|'gelu' }} o
 * `vec4`: one invocation per 4 outputs with vec4 loads / stores (requires F % 4 == 0, checked by dispatch).
 * `act: 'gelu'` is GEGLU (exact erf GELU of the gate, GTE / arctic-embed v2); the default SiLU variants are unchanged.
 */
export function swigluKernel({ precision = 'f32', layout = 'split', vec4 = false, act = 'silu' } = {}) {
  const T = scalar(precision);
  if (layout !== 'split' && layout !== 'concat') throw new Error(`unknown swiglu layout ${layout}`);
  if (act !== 'silu' && act !== 'gelu') throw new Error(`unknown swiglu act ${act}`);
  const split = layout === 'split', gelu = act === 'gelu';
  const E = vec4 ? `vec4<${T}>` : T, F = vec4 ? 'vec4<f32>' : 'f32', w = vec4 ? 4 : 1;
  const silu = gelu ? (vec4 ? 'vec4<f32>(tf_gelu(gv.x), tf_gelu(gv.y), tf_gelu(gv.z), tf_gelu(gv.w))' : 'tf_gelu(gv)')
    : vec4 ? 'gv / (vec4<f32>(1.0) + exp(-gv))' : 'tf_silu(gv)';
  const code = `${header({ precision })}${uniformBlock(SWIGLU_FIELDS)}${ACTIVATIONS}
@group(0) @binding(1) var<storage, read> g: array<${E}>;
@group(0) @binding(2) var<storage, read_write> out: array<${E}>;
${split ? `@group(0) @binding(3) var<storage, read> u: array<${E}>;` : ''}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * nwg.x * 64u + gid.x;
  let f = P.F / ${w}u;
  if (i >= P.M * f) { return; }
  ${split ? `let gv = ${F}(g[i]); let uv = ${F}(u[i]);` : `let r = i / f; let c = i % f; let gv = ${F}(g[r * 2u * f + c]); let uv = ${F}(g[r * 2u * f + f + c]);`}
  out[i] = ${E}(${silu} * uv);
}
`;
  return kernel({
    name: `${gelu ? 'geglu' : 'swiglu'}_${layout}_${T}${vec4 ? '_vec4' : ''}`, code, workgroupSize: [64, 1, 1], fields: SWIGLU_FIELDS,
    bindings: split ? [{ name: 'gate', kind: 'read' }, { name: 'out', kind: 'storage' }, { name: 'up', kind: 'read' }] : [{ name: 'gateUp', kind: 'read' }, { name: 'out', kind: 'storage' }],
    variant: gelu ? { precision: T, layout, vec4, act } : { precision: T, layout, vec4 },
    dispatch: ({ M, F }) => {
      if (vec4 && F % 4) throw new Error(`swiglu vec4 needs F % 4 == 0, got F=${F}`);
      return foldGrid(ceilDiv(M * F, 64 * w));
    },
  });
}
export const swigluParams = ({ M, F }) => ({ M, F, pad0: 0, pad1: 0 });
/**
 * Whether `vec4: true` measured faster for a SwiGLU shape (Apple M3 Pro, Chrome 158; needs F % 4 == 0). Below ~1M
 * elements: 1.5-1.7× (197×1536, split). f16 concat at 1024×2816: 2.2-2.7×. Larger split shapes (1024×2816,
 * 4096×11008) and f32 concat at 1024×2816 are bandwidth-bound at 0.9-1.1×, so false.
 */
export const pickSwigluVec4 = ({ M, F, layout = 'split', precision = 'f32' }) =>
  F % 4 === 0 && (M * F < 1 << 20 || (layout === 'concat' && precision === 'f16'));
