// SPDX-License-Identifier: MIT
// rmbg_kernels.js — the WGSL kernels the RMBG-1.4 engine adds to webgpu_core (tinyfused, MIT); NCHW, batch 1:
//   dilatedConvKernel  3 × 3 conv, stride s, dilation d, zero padding d (the stem: s 2, d 1, padding 1) + bias
//                      (+ ReLU): the 24 convs Winograd F(4×4, 3×3) does not take (dilation 2 / 4 / 8, the stride-2 stem).
//                      One invocation per output element, four output channels per invocation (the input pixel is
//                      read once for all four).
//   convGemmKernel     the same conv as an implicit GEMM on the core register-tiled matmul: rows = output pixels,
//                      columns = Cout, K = C·9 (the im2col column of a pixel gathered on the fly, the OIHW weights
//                      as Bᵀ); exact summation (no transform), f32 accumulation, bias (+ ReLU) in the store.
//   maxPoolKernel      2 × 2, stride 2, floor, the window clipped at the bottom / right edge (ONNX end padding).
//   copyKernel         y[off + i] = x[i]: a channel Concat is the planes one after another.
//   addKernel          y = a + b.        sigmoidKernel  y = 1 / (1 + e^−x).
import { MAX_WG_PER_DIM, ceilDiv, foldGrid, header, kernel, scalar, uniformBlock } from './webgpu_core/common.mjs';
import { SGMAT_BUILTINS, sgmatHeader, subgroupMatrixMatmulWGSL, tiledMatmulWGSL } from './webgpu_core/wgsl/matmul_core.mjs';

const ENTRY = '@compute @workgroup_size(64, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>)';
const IDX = 'let idx = gid.y * nwg.x * 64u + gid.x;';
const grid = (n) => foldGrid(ceilDiv(n, 64));

const CONV_F = [['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['Cout', 'u32'], ['Ho', 'u32'], ['Wo', 'u32'], ['stride', 'u32'], ['dil', 'u32']];
export function dilatedConvKernel({ precision = 'f32', relu = false } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(CONV_F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${T}>;
@group(0) @binding(3) var<storage, read> bias: array<${T}>;
@group(0) @binding(4) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  let groups = (P.Cout + 3u) / 4u;
  if (idx >= groups * P.Ho * P.Wo) { return; }
  let ox = idx % P.Wo;
  let oy = (idx / P.Wo) % P.Ho;
  let co0 = (idx / (P.Wo * P.Ho)) * 4u;
  var acc = vec4<f32>(0.0);
  for (var j = 0u; j < 4u; j++) { if (co0 + j < P.Cout) { acc[j] = f32(bias[co0 + j]); } }
  let pad = i32(P.dil);
  let iy0 = i32(oy * P.stride) - pad;
  let ix0 = i32(ox * P.stride) - pad;
  let cs = P.C * 9u;
  for (var c = 0u; c < P.C; c++) {
    let xb = c * P.H;
    for (var ky = 0u; ky < 3u; ky++) {
      let iy = iy0 + i32(ky * P.dil);
      if (iy < 0 || iy >= i32(P.H)) { continue; }
      for (var kx = 0u; kx < 3u; kx++) {
        let ix = ix0 + i32(kx * P.dil);
        if (ix < 0 || ix >= i32(P.W)) { continue; }
        let xv = f32(x[(xb + u32(iy)) * P.W + u32(ix)]);
        let wo = c * 9u + ky * 3u + kx;
        for (var j = 0u; j < 4u; j++) { if (co0 + j < P.Cout) { acc[j] = fma(xv, f32(w[(co0 + j) * cs + wo]), acc[j]); } }
      }
    }
  }
  for (var j = 0u; j < 4u; j++) {
    if (co0 + j < P.Cout) { y[((co0 + j) * P.Ho + oy) * P.Wo + ox] = ${T}(${relu ? 'max(acc[j], 0.0)' : 'acc[j]'}); }
  }
}
`;
  return kernel({ name: `rmbg_conv3x3_dil_${T}${relu ? '_relu' : ''}`, code, workgroupSize: [64, 1, 1], fields: CONV_F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'y', kind: 'storage' }],
    variant: { precision: T, relu }, dispatch: ({ Cout, Ho, Wo }) => grid(ceilDiv(Cout, 4) * Ho * Wo) });
}
export const dilatedConvParams = ({ C, H, W, Cout, stride = 1, dil = 1 }) =>
  ({ C, H, W, Cout, Ho: Math.floor((H - 1) / stride) + 1, Wo: Math.floor((W - 1) / stride) + 1, stride, dil });

const NO_PX = 0xffffffff;
export function convGemmKernel({ precision = 'f32', relu = false, tile = 'large', subgroupMatrix = false, tapMajor = false } = {}) {
  const T = scalar(precision), V = subgroupMatrix ? 'f32' : T;
  // A row (output pixel m): the top-left input coordinate (oy·s, ox·s) before padding, packed 16 + 16 bits, once
  // per fetched row outside the K loop. OIHW weights (k = c·9 + tap): each k of a vec4 is located on its own (9 ∤ 4).
  // `tapMajor` (C % 4 == 0, the weights uploaded as [Cout][tap][C], see tapMajorWeights): k = tap·C + c, so a vec4
  // is 4 channels of one tap — one coordinate / bounds check per vec4, 4 plane-strided loads.
  const ldX = tapMajor ? `
fn ld_x4(ro: u32, k: u32) -> vec4<${V}> {
  if (ro == ${NO_PX}u || k >= g_k) { return vec4<${V}>(); }
  let tap = k / P.C;
  let c = k - tap * P.C;
  let ky = tap / 3u;
  let iy = i32(ro >> 16u) + i32(ky * P.dil) - i32(P.dil);
  let ix = i32(ro & 0xffffu) + i32((tap - ky * 3u) * P.dil) - i32(P.dil);
  if (iy < 0 || iy >= i32(P.H) || ix < 0 || ix >= i32(P.W)) { return vec4<${V}>(); }
  let hw = P.H * P.W;
  let o = c * hw + u32(iy) * P.W + u32(ix);
  return vec4<${V}>(${V}(x[o]), ${V}(x[o + hw]), ${V}(x[o + 2u * hw]), ${V}(x[o + 3u * hw]));
}` : `
fn px_at(ro: u32, k: u32) -> ${T} {
  if (ro == ${NO_PX}u || k >= g_k) { return ${T}(0.0); }
  let c = k / 9u;
  let r = k - c * 9u;
  let ky = r / 3u;
  let iy = i32(ro >> 16u) + i32((ky * P.dil)) - i32(P.dil);
  let ix = i32(ro & 0xffffu) + i32((r - ky * 3u) * P.dil) - i32(P.dil);
  if (iy < 0 || iy >= i32(P.H) || ix < 0 || ix >= i32(P.W)) { return ${T}(0.0); }
  return x[(c * P.H + u32(iy)) * P.W + u32(ix)];
}
fn ld_x4(ro: u32, k: u32) -> vec4<${V}> { return vec4<${V}>(${V}(px_at(ro, k)), ${V}(px_at(ro, k + 1u)), ${V}(px_at(ro, k + 2u)), ${V}(px_at(ro, k + 3u))); }`;
  const loaders = `
fn row_of(m: u32) -> u32 {
  if (m >= g_rows) { return ${NO_PX}u; }
  return (((m / P.Wo) * P.stride) << 16u) | ((m % P.Wo) * P.stride);
}
${ldX}
fn w_at(e: u32, k: u32) -> ${T} { if (e < P.Cout && k < g_k) { return w[e * g_k + k]; } return ${T}(0.0); }
fn ld_w4(e: u32, k: u32) -> vec4<${V}> { return vec4<${V}>(${V}(w_at(e, k)), ${V}(w_at(e, k + 1u)), ${V}(w_at(e, k + 2u)), ${V}(w_at(e, k + 3u))); }
fn put(m: u32, e: u32, v: f32) {
  if (e < P.Cout) { y[e * g_rows + m] = ${T}(${relu ? 'max(v + f32(bias[e]), 0.0)' : 'v + f32(bias[e])'}); }
}
fn st4(row: u32, col: u32, v: vec4<f32>) {
  if (row >= g_rows) { return; }
  put(row, col, v.x); put(row, col + 1u, v.y); put(row, col + 2u, v.z); put(row, col + 3u, v.w);
}`;
  const common = { K: 'k_len', rowSetup: (m) => `row_of(${m})`, b: { layout: 'nk', row: (e, k) => `ld_w4(${e}, ${k})` } };
  const core = subgroupMatrix
    ? subgroupMatrixMatmulWGSL({ ...common, tile, ldA: (m, k) => `ld_x4(${m}, ${k})`, rows: 'g_rows', cols: 'P.Cout', store: (r, c, v) => `put(${r}, ${c}, ${v});` })
    : tiledMatmulWGSL({ ...common, T, tile, rowA: (m, k) => `ld_x4(${m}, ${k})` });
  const entry = subgroupMatrix ? `fn main(@builtin(workgroup_id) wid: vec3<u32>, ${SGMAT_BUILTINS})`
    : 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) loc: vec3<u32>, @builtin(local_invocation_index) lid: u32)';
  const code = `${subgroupMatrix ? sgmatHeader(T) : header({ precision })}${uniformBlock(CONV_F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${T}>;
@group(0) @binding(3) var<storage, read> bias: array<${T}>;
@group(0) @binding(4) var<storage, read_write> y: array<${T}>;
${core.shared}var<private> g_k: u32;
var<private> g_rows: u32;
${loaders}

@compute @workgroup_size(${core.workgroupSize.join(', ')})
${entry} {
  g_k = P.C * 9u;
  g_rows = P.Ho * P.Wo;
  let k_len = P.C * 9u;
  let row0 = wid.y * ${core.BM}u;
  let col0 = wid.x * ${core.BN}u;
${core.body}}
`;
  const { BM, BN } = core;
  return kernel({ name: `rmbg_conv3x3_gemm_${T}_${subgroupMatrix ? 'sgmat_' : ''}${tapMajor ? 'tap_' : ''}${tile}${relu ? '_relu' : ''}`, code, workgroupSize: core.workgroupSize, fields: CONV_F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'y', kind: 'storage' }],
    variant: { precision: T, relu, tile, subgroupMatrix, tapMajor },
    dispatch: ({ Cout, Ho, Wo }) => {
      const gx = ceilDiv(Cout, BN), gy = ceilDiv(Ho * Wo, BM);
      if (gx > MAX_WG_PER_DIM || gy > MAX_WG_PER_DIM) throw new Error('conv gemm grid exceeds 65535 per dimension');
      return [gx, gy, 1];
    } });
}

/** OIHW 3 × 3 weights [Cout][C][9] → [Cout][9][C], the K order of convGemmKernel({ tapMajor: true }). */
export function tapMajorWeights(w, Cout, C) {
  const o = new Float32Array(w.length);
  for (let e = 0; e < Cout; e++) for (let c = 0; c < C; c++) for (let t = 0; t < 9; t++) o[(e * 9 + t) * C + c] = w[(e * C + c) * 9 + t];
  return o;
}

const POOL_F = [['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['Ho', 'u32'], ['Wo', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
export function maxPoolKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(POOL_F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.C * P.Ho * P.Wo) { return; }
  let ox = idx % P.Wo;
  let oy = (idx / P.Wo) % P.Ho;
  let c = idx / (P.Wo * P.Ho);
  let y0 = 2u * oy;
  let x0 = 2u * ox;
  let y1 = min(y0 + 1u, P.H - 1u);
  let x1 = min(x0 + 1u, P.W - 1u);
  let b = c * P.H;
  y[idx] = max(max(x[(b + y0) * P.W + x0], x[(b + y0) * P.W + x1]), max(x[(b + y1) * P.W + x0], x[(b + y1) * P.W + x1]));
}
`;
  return kernel({ name: `rmbg_maxpool2_${T}`, code, workgroupSize: [64, 1, 1], fields: POOL_F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T }, dispatch: ({ C, Ho, Wo }) => grid(C * Ho * Wo) });
}
/** Ho / Wo: the program's output size (rmbg_graph.js infers it from the node's end padding, 0 or 1). */
export const maxPoolParams = ({ C, H, W, Ho, Wo }) => ({ C, H, W, Ho, Wo, pad0: 0, pad1: 0, pad2: 0 });

const N_F = [['n', 'u32'], ['off', 'u32'], ['pad0', 'u32'], ['pad1', 'u32']];
export function copyKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(N_F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.n) { return; }
  y[P.off + idx] = x[idx];
}
`;
  return kernel({ name: `rmbg_copy_${T}`, code, workgroupSize: [64, 1, 1], fields: N_F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T }, dispatch: ({ n }) => grid(n) });
}
export function addKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(N_F)}
@group(0) @binding(1) var<storage, read> a: array<${T}>;
@group(0) @binding(2) var<storage, read> b: array<${T}>;
@group(0) @binding(3) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.n) { return; }
  y[idx] = ${T}(f32(a[idx]) + f32(b[idx]));
}
`;
  return kernel({ name: `rmbg_add_${T}`, code, workgroupSize: [64, 1, 1], fields: N_F,
    bindings: [{ name: 'a', kind: 'read' }, { name: 'b', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T }, dispatch: ({ n }) => grid(n) });
}
/** y = sigmoid(x), written as f32 whatever the precision (the output the caller reads). */
export function sigmoidKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(N_F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${ENTRY} {
  ${IDX}
  if (idx >= P.n) { return; }
  y[idx] = 1.0 / (1.0 + exp(-f32(x[idx])));
}
`;
  return kernel({ name: `rmbg_sigmoid_${T}`, code, workgroupSize: [64, 1, 1], fields: N_F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T }, dispatch: ({ n }) => grid(n) });
}
export const nParams = (n, off = 0) => ({ n, off, pad0: 0, pad1: 0 });
