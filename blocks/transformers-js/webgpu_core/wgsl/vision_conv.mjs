// SPDX-License-Identifier: MIT
// Vision kernels, NCHW. One invocation per output element unless stated; all reads are bounds-checked.
//   patchEmbedKernel        ViT patch projection: conv P×P stride P as an implicit GEMM on the shared matmul cores
//                           (im2col fused into the tile load), + bias, + optional position embedding [Np, E];
//                           output tokens [B, Np, E].
//   depthwiseConvKernel     per-channel K×K conv, stride / zero padding, + bias; opt-in 16 × 16 output tiles with
//                           the input halo in shared memory (stride 1, K ≤ 7).
//   resizeKernel            nearest (floor(dst · in / out), PyTorch 'nearest') or bilinear (align_corners false:
//                           half-pixel centres clamped at 0, or true).
//   winogradKernels         3×3 stride-1 pad-1 conv as Winograd F(4×4, 3×3): input transform V = Bᵀ d B per 6×6 tile
//                           → 36 batched GEMMs M = U · V (gemm.mjs) → output transform Y = Aᵀ M A (+ bias).
// Winograd balancing (from the native super-res engines): the shaders apply Bᵀ with rows scaled by
// (1/4, 1/4, 1/4, 1/2, 1/2, 1/4) and the host scales the rows of G by the reciprocals (4, 4, 4, 2, 2, 4) in FP64
// (winogradWeights), so the products cancel and the output transform uses the plain Aᵀ. The scaled Bᵀ keeps the
// transformed input within 1.5× of the input range (the unscaled one reaches 5×), which is what makes f16 viable.
import { MAX_WG_PER_DIM, ceilDiv, foldGrid, header, kernel, scalar, uniformBlock } from '../common.mjs';
import { gemmAligned, gemmKernel, gemmParams } from './gemm.mjs';
import { SGMAT_BUILTINS, sgmatHeader, subgroupMatrixMatmulWGSL, tiledMatmulWGSL, tileOf } from './matmul_core.mjs';

const grid = (n) => foldGrid(ceilDiv(n, 64));
const IDX = 'let idx = gid.y * nwg.x * 64u + gid.x;';
const ENTRY = '@compute @workgroup_size(64, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>)';

// ---------------------------------------------------------------- patch embedding

const PE_FIELDS = [['B', 'u32'], ['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['E', 'u32'], ['patchSize', 'u32'], ['hasPos', 'u32'], ['pad0', 'u32']];
/**
 * ViT patch projection as an implicit GEMM: out[t, e] = Σ_k X[t, k] · w[e, k] + bias[e] (+ pos[t % Np, e]), with
 * t = b · Np + token (M = B · Np rows), k = (c · P + ky) · P + kx (K = C · P · P) and X the patches gathered straight
 * from the NCHW image (im2col fused into the tile load; nothing is materialised). The weight [E, C, P, P] is the
 * transposed right operand as stored. Every image pixel is read once per E tile (E / BN times) instead of E times,
 * and the multiply runs on the gemm cores: the portable register-tiled one ('small' 32 × 32 by default: a ViT
 * image has few patches, so small tiles keep every core busy; 'large' 64 × 64) or, with `subgroupMatrix: true`
 * (device feature 'chromium-experimental-subgroup-matrix'), the f32 8×8×8 subgroup-matrix one.
 */
export function patchEmbedKernel({ precision = 'f32', tile = 'small', subgroupMatrix = false } = {}) {
  const T = scalar(precision);
  if (tile === 'direct') {
    if (subgroupMatrix) throw new Error("patch_embed tile 'direct' has no subgroup-matrix variant");
    return patchEmbedDirect(T);
  }
  const W4 = subgroupMatrix ? 'f32' : T;
  // A row: 4 consecutive k of token row m (zero outside M × K). One patch row holds P consecutive pixels, so when
  // P % 4 == 0 the 4 values come from one image row; otherwise each is located on its own.
  // A rows: the image offset of token row m's patch origin is computed once per fetched row outside the K loop
  // (row_off; NO_ROW past the last token). Per vec4 of k only k → (c, ky, kx) remains; when P % 4 == 0 the 4
  // values are 4 consecutive pixels of one image row (k % 4 == 0 and P % 4 == 0 keep kx + 3 < P).
  const loaders = `
const NO_ROW: u32 = 0xffffffffu;
fn row_off(m: u32) -> u32 {
  if (m >= g_rows) { return NO_ROW; }
  let tok = m % g_np;
  return ((m / g_np) * P.C * P.H + (tok / g_gw) * P.patchSize) * P.W + (tok % g_gw) * P.patchSize;
}
fn k_off(k: u32) -> u32 {
  let c = k / g_pp;
  let r = k - c * g_pp;
  let ky = r / P.patchSize;
  return (c * P.H + ky) * P.W + (r - ky * P.patchSize);
}
fn px_at(ro: u32, k: u32) -> ${T} {
  if (ro == NO_ROW || k >= g_k) { return ${T}(0.0); }
  return x[ro + k_off(k)];
}
fn ld_x4(ro: u32, k: u32) -> vec4<${W4}> {
  if (P.patchSize % 4u == 0u) {
    if (ro == NO_ROW || k >= g_k) { return vec4<${W4}>(); }
    let o = ro + k_off(k);
    return vec4<${W4}>(${W4}(x[o]), ${W4}(x[o + 1u]), ${W4}(x[o + 2u]), ${W4}(x[o + 3u]));
  }
  return vec4<${W4}>(${W4}(px_at(ro, k)), ${W4}(px_at(ro, k + 1u)), ${W4}(px_at(ro, k + 2u)), ${W4}(px_at(ro, k + 3u)));
}
fn w_at(e: u32, k: u32) -> ${T} { if (e < P.E && k < g_k) { return w[e * g_k + k]; } return ${T}(0.0); }
fn ld_w4(e: u32, k: u32) -> vec4<${W4}> {
  return vec4<${W4}>(${W4}(w_at(e, k)), ${W4}(w_at(e, k + 1u)), ${W4}(w_at(e, k + 2u)), ${W4}(w_at(e, k + 3u)));
}
fn pe_out(m: u32, e: u32, v: f32) {
  var acc = v + f32(bias[e]);
  if (P.hasPos != 0u) { acc += f32(pos_embed[(m % g_np) * P.E + e]); }
  out[m * P.E + e] = ${T}(acc);
}`;
  const geometry = `var<private> g_np: u32;
var<private> g_gw: u32;
var<private> g_pp: u32;
var<private> g_k: u32;
var<private> g_rows: u32;
`;
  const setGeometry = `  g_gw = P.W / P.patchSize;
  g_np = (P.H / P.patchSize) * g_gw;
  g_pp = P.patchSize * P.patchSize;
  g_k = P.C * g_pp;
  g_rows = P.B * g_np;
  let k_len = P.C * P.patchSize * P.patchSize;   // the K-loop bound must be uniform: a let of uniforms`;
  let core, head, entry, label;
  if (subgroupMatrix) {
    core = subgroupMatrixMatmulWGSL({ tile, K: 'k_len', rowSetup: (m) => `row_off(${m})`, ldA: (m, k) => `ld_x4(${m}, ${k})`, b: { layout: 'nk', row: (e, k) => `ld_w4(${e}, ${k})` },
      rows: 'g_rows', cols: 'P.E', store: (row, col, v) => `pe_out(${row}, ${col}, ${v});` });
    head = sgmatHeader(T);
    entry = `fn main(@builtin(workgroup_id) wid: vec3<u32>, ${SGMAT_BUILTINS})`;
    label = `sgmat_${core.label}`;
  } else {
    core = tiledMatmulWGSL({ T, tile, K: 'k_len', rowSetup: (m) => `row_off(${m})`, rowA: (m, k) => `ld_x4(${m}, ${k})`, b: { layout: 'nk', row: (e, k) => `ld_w4(${e}, ${k})` } });
    head = header({ precision });
    entry = 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) loc: vec3<u32>,\n        @builtin(local_invocation_index) lid: u32)';
    label = typeof tile === 'string' ? tile : tileOf(tile).label;
  }
  const st4 = subgroupMatrix ? '' : `
fn st4(row: u32, col: u32, v: vec4<f32>) {
  if (row >= g_rows) { return; }
  if (col < P.E) { pe_out(row, col, v.x); }
  if (col + 1u < P.E) { pe_out(row, col + 1u, v.y); }
  if (col + 2u < P.E) { pe_out(row, col + 2u, v.z); }
  if (col + 3u < P.E) { pe_out(row, col + 3u, v.w); }
}`;
  const code = `${head}${uniformBlock(PE_FIELDS)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${T}>;
@group(0) @binding(3) var<storage, read> bias: array<${T}>;
@group(0) @binding(4) var<storage, read> pos_embed: array<${T}>;
@group(0) @binding(5) var<storage, read_write> out: array<${T}>;
${core.shared}${geometry}${loaders}${st4}

@compute @workgroup_size(${core.workgroupSize.join(', ')})
${entry} {
${setGeometry}
  let row0 = wid.y * ${core.BM}u;
  let col0 = wid.x * ${core.BN}u;
${core.body}}
`;
  const { BM, BN } = core;
  return kernel({
    name: `patch_embed_conv2d_${T}_${label}`, code, workgroupSize: core.workgroupSize, fields: PE_FIELDS,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'posEmbed', kind: 'read' }, { name: 'out', kind: 'storage' }],
    variant: subgroupMatrix ? { precision: T, tile: label, subgroupMatrix: true } : { precision: T, tile: label },
    dispatch: ({ B, H, W, E, patchSize }) => {
      const rows = B * (H / patchSize) * (W / patchSize);
      const x = rows ? ceilDiv(E, BN) : 0, y = ceilDiv(rows, BM);
      if (x > MAX_WG_PER_DIM || y > MAX_WG_PER_DIM) throw new Error('patch_embed grid exceeds 65535 per dimension');
      return [x, y, 1];
    },
  });
}
/**
 * One invocation per output element, the whole C·P·P dot from global memory: best when the image has fewer tokens
 * than one GEMM tile (the tiled kernels would run a long K loop on one or two workgroups).
 */
function patchEmbedDirect(T) {
  const code = `${header({ precision: T })}${uniformBlock(PE_FIELDS)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${T}>;
@group(0) @binding(3) var<storage, read> bias: array<${T}>;
@group(0) @binding(4) var<storage, read> pos_embed: array<${T}>;
@group(0) @binding(5) var<storage, read_write> out: array<${T}>;
${ENTRY} {
  ${IDX}
  let gw = P.W / P.patchSize;
  let np = (P.H / P.patchSize) * gw;
  if (idx >= P.B * np * P.E) { return; }
  let e = idx % P.E;
  let tok = (idx / P.E) % np;
  let b = idx / (P.E * np);
  let py = (tok / gw) * P.patchSize;
  let px = (tok % gw) * P.patchSize;
  var acc = f32(bias[e]);
  for (var c = 0u; c < P.C; c++) {
    let xb = ((b * P.C + c) * P.H + py) * P.W + px;
    let wb = (e * P.C + c) * P.patchSize * P.patchSize;
    for (var ky = 0u; ky < P.patchSize; ky++) {
      for (var kx = 0u; kx < P.patchSize; kx++) {
        acc = fma(f32(x[xb + ky * P.W + kx]), f32(w[wb + ky * P.patchSize + kx]), acc);
      }
    }
  }
  if (P.hasPos != 0u) { acc += f32(pos_embed[tok * P.E + e]); }
  out[idx] = ${T}(acc);
}
`;
  return kernel({
    name: `patch_embed_conv2d_${T}_direct`, code, workgroupSize: [64, 1, 1], fields: PE_FIELDS,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'posEmbed', kind: 'read' }, { name: 'out', kind: 'storage' }],
    variant: { precision: T, tile: 'direct' }, dispatch: ({ B, H, W, E, patchSize }) => grid(B * (H / patchSize) * (W / patchSize) * E),
  });
}

/**
 * The patch-embedding tile for a shape (measured on Apple M3 Pro, Chrome 158): 'direct' below 64 tokens (16-32
 * tokens: the tiled kernels run a long K loop on two or three workgroups), 'large' (64 × 64) once there are at
 * least 32 large output tiles, 'small' (32 × 32) in between.
 */
export function pickPatchEmbedTile({ B = 1, H, W, E, patch }) {
  const tokens = B * (H / patch) * (W / patch);
  if (tokens < 64) return 'direct';
  return Math.ceil(tokens / 64) * Math.ceil(E / 64) >= 32 ? 'large' : 'small';
}

export function patchEmbedParams({ B = 1, C, H, W, E, patch, hasPos = false }) {
  if (H % patch || W % patch) throw new Error(`image ${H}×${W} is not a multiple of patch ${patch}`);
  // `patch` is a reserved word in WGSL: the uniform field is patchSize
  return { B, C, H, W, E, patchSize: patch, hasPos: hasPos ? 1 : 0, pad0: 0 };
}

// ---------------------------------------------------------------- depthwise conv

const DW_FIELDS = [['B', 'u32'], ['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['K', 'u32'], ['stride', 'u32'], ['pad', 'u32'], ['Ho', 'u32'], ['Wo', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
const DW_T = 16, DW_KMAX = 7, DW_TW = DW_T + DW_KMAX - 1;
/**
 * Depthwise K×K conv. Default: the flat one-invocation-per-output kernel. `tiled: true`: one workgroup per 16 × 16
 * output tile of one (batch, channel) plane; for stride 1 and K ≤ 7 the (16 + K − 1)² input halo and the K² weights
 * are staged once in shared memory, so each input pixel is read from memory once per tile instead of K² times;
 * other strides / sizes compute each output pixel straight from memory on the same grid. Measured on Apple M3 Pro
 * (Chrome 158): tiled is 1.2-1.27× faster at K = 7 and 1.07-1.17× at K = 5 (stride 1), but 0.85-1.05× at K = 3 and
 * 0.83× at stride 2, where the flat kernel's reads already hit the cache; pickDepthwiseTiled(shape) encodes that.
 */
export function depthwiseConvKernel({ precision = 'f32', tiled = false } = {}) {
  const T = scalar(precision);
  const binds = `
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${T}>;
@group(0) @binding(3) var<storage, read> bias: array<${T}>;
@group(0) @binding(4) var<storage, read_write> out: array<${T}>;`;
  const direct = (indent) => `${indent}var acc = f32(bias[c]);
${indent}for (var ky = 0u; ky < P.K; ky++) {
${indent}  let iy = i32(oy * P.stride + ky) - i32(P.pad);
${indent}  if (iy < 0 || iy >= i32(P.H)) { continue; }
${indent}  for (var kx = 0u; kx < P.K; kx++) {
${indent}    let ix = i32(ox * P.stride + kx) - i32(P.pad);
${indent}    if (ix < 0 || ix >= i32(P.W)) { continue; }
${indent}    acc = fma(f32(x[(plane * P.H + u32(iy)) * P.W + u32(ix)]), f32(w[(c * P.K + ky) * P.K + kx]), acc);
${indent}  }
${indent}}`;
  const bindings = [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'out', kind: 'storage' }];
  if (!tiled) {
    const code = `${header({ precision })}${uniformBlock(DW_FIELDS)}${binds}
${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.C * P.Ho * P.Wo) { return; }
  let ox = idx % P.Wo;
  let oy = (idx / P.Wo) % P.Ho;
  let plane = idx / (P.Wo * P.Ho);
  let c = plane % P.C;
${direct('  ')}
  out[idx] = ${T}(acc);
}
`;
    return kernel({
      name: `conv2d_depthwise_${T}`, code, workgroupSize: [64, 1, 1], fields: DW_FIELDS, bindings,
      variant: { precision: T, tiled: false }, dispatch: ({ B, C, Ho, Wo }) => grid(B * C * Ho * Wo),
    });
  }
  const code = `${header({ precision })}${uniformBlock(DW_FIELDS)}${binds}
var<workgroup> xs: array<f32, ${DW_TW * DW_TW}>;
var<workgroup> ws: array<f32, ${DW_KMAX * DW_KMAX}>;

@compute @workgroup_size(${DW_T}, ${DW_T}, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let plane = wid.z * 65535u + wid.y;
  if (plane >= P.B * P.C) { return; }   // uniform: the whole workgroup leaves
  let c = plane % P.C;
  let tiles_x = (P.Wo + ${DW_T - 1}u) / ${DW_T}u;
  let ty0 = (wid.x / tiles_x) * ${DW_T}u;
  let tx0 = (wid.x % tiles_x) * ${DW_T}u;
  let ox = tx0 + loc.x;
  let oy = ty0 + loc.y;
  let inside = ox < P.Wo && oy < P.Ho;
  if (P.stride == 1u && P.K <= ${DW_KMAX}u) {
    // stage the (16 + K − 1)² halo (zero outside the image) and the channel's K² weights once
    let tw = ${DW_T}u + P.K - 1u;
    let y0 = i32(ty0) - i32(P.pad);
    let x0 = i32(tx0) - i32(P.pad);
    for (var l = lid; l < tw * tw; l += ${DW_T * DW_T}u) {
      let iy = y0 + i32(l / tw);
      let ix = x0 + i32(l % tw);
      var v = 0.0;
      if (iy >= 0 && iy < i32(P.H) && ix >= 0 && ix < i32(P.W)) { v = f32(x[(plane * P.H + u32(iy)) * P.W + u32(ix)]); }
      xs[l] = v;
    }
    for (var l = lid; l < P.K * P.K; l += ${DW_T * DW_T}u) { ws[l] = f32(w[c * P.K * P.K + l]); }
    workgroupBarrier();
    if (inside) {
      var acc = f32(bias[c]);
      for (var ky = 0u; ky < P.K; ky++) {
        let row = (loc.y + ky) * tw + loc.x;
        for (var kx = 0u; kx < P.K; kx++) { acc = fma(xs[row + kx], ws[ky * P.K + kx], acc); }
      }
      out[(plane * P.Ho + oy) * P.Wo + ox] = ${T}(acc);
    }
  } else if (inside) {
${direct('    ')}
    out[(plane * P.Ho + oy) * P.Wo + ox] = ${T}(acc);
  }
}
`;
  return kernel({
    name: `conv2d_depthwise_${T}_tiled`, code, workgroupSize: [DW_T, DW_T, 1], fields: DW_FIELDS, bindings,
    variant: { precision: T, tiled: true },
    dispatch: ({ B, C, Ho, Wo }) => {
      const planes = B * C, tiles = ceilDiv(Ho, DW_T) * ceilDiv(Wo, DW_T);
      if (!planes || !tiles) return [0, 0, 1];
      const z = ceilDiv(planes, MAX_WG_PER_DIM);
      if (tiles > MAX_WG_PER_DIM || z > MAX_WG_PER_DIM) throw new Error('depthwise grid exceeds 65535 per dimension');
      return [tiles, Math.min(planes, MAX_WG_PER_DIM), z];
    },
  });
}
/** Whether `tiled: true` measured faster for a depthwise shape: stride 1 and K 5 or 7. */
export const pickDepthwiseTiled = ({ K = 3, stride = 1 }) => stride === 1 && K >= 5 && K <= DW_KMAX;

export function depthwiseConvParams({ B = 1, C, H, W, K = 3, stride = 1, pad = (K - 1) >> 1 }) {
  const Ho = Math.floor((H + 2 * pad - K) / stride) + 1, Wo = Math.floor((W + 2 * pad - K) / stride) + 1;
  return { B, C, H, W, K, stride, pad, Ho, Wo, pad0: 0, pad1: 0, pad2: 0 };
}

// ---------------------------------------------------------------- resize

export const RESIZE_MODES = Object.freeze(['nearest', 'bilinear', 'bilinear_align_corners']);
const RS_FIELDS = [['planes', 'u32'], ['H', 'u32'], ['W', 'u32'], ['Ho', 'u32'], ['Wo', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
export function resizeKernel({ precision = 'f32', mode = 'bilinear' } = {}) {
  const T = scalar(precision);
  if (!RESIZE_MODES.includes(mode)) throw new Error(`unknown resize mode ${mode}`);
  const sample = mode === 'nearest' ? `
  let sy = min(u32(floor(f32(oy) * f32(P.H) / f32(P.Ho))), P.H - 1u);
  let sx = min(u32(floor(f32(ox) * f32(P.W) / f32(P.Wo))), P.W - 1u);
  let v = f32(x[(plane * P.H + sy) * P.W + sx]);` : `
  ${mode === 'bilinear'
    ? 'let fy = max((f32(oy) + 0.5) * f32(P.H) / f32(P.Ho) - 0.5, 0.0);\n  let fx = max((f32(ox) + 0.5) * f32(P.W) / f32(P.Wo) - 0.5, 0.0);'
    : 'let fy = select(0.0, f32(oy) * f32(P.H - 1u) / f32(P.Ho - 1u), P.Ho > 1u);\n  let fx = select(0.0, f32(ox) * f32(P.W - 1u) / f32(P.Wo - 1u), P.Wo > 1u);'}
  let y0 = min(u32(fy), P.H - 1u);
  let x0 = min(u32(fx), P.W - 1u);
  let y1 = min(y0 + 1u, P.H - 1u);
  let x1 = min(x0 + 1u, P.W - 1u);
  let ly = fy - f32(y0);
  let lx = fx - f32(x0);
  let base = plane * P.H;
  let top = mix(f32(x[(base + y0) * P.W + x0]), f32(x[(base + y0) * P.W + x1]), lx);
  let bot = mix(f32(x[(base + y1) * P.W + x0]), f32(x[(base + y1) * P.W + x1]), lx);
  let v = mix(top, bot, ly);`;
  const code = `${header({ precision })}${uniformBlock(RS_FIELDS)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> out: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.planes * P.Ho * P.Wo) { return; }
  let ox = idx % P.Wo;
  let oy = (idx / P.Wo) % P.Ho;
  let plane = idx / (P.Wo * P.Ho);${sample}
  out[idx] = ${T}(v);
}
`;
  return kernel({
    name: `resize_${mode}_${T}`, code, workgroupSize: [64, 1, 1], fields: RS_FIELDS,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'out', kind: 'storage' }], variant: { precision: T, mode },
    dispatch: ({ planes, Ho, Wo }) => grid(planes * Ho * Wo),
  });
}
export const resizeParams = ({ planes, H, W, Ho, Wo }) => ({ planes, H, W, Ho, Wo, pad0: 0, pad1: 0, pad2: 0 });

// ---------------------------------------------------------------- Winograd F(4×4, 3×3)

/** Bᵀ of F(4, 3), rows scaled by (1/4, 1/4, 1/4, 1/2, 1/2, 1/4) (what the shader applies). */
export const WINOGRAD_BT = Object.freeze([
  [1, 0, -1.25, 0, 0.25, 0],
  [0, -1, -1, 0.25, 0.25, 0],
  [0, 1, -1, -0.25, 0.25, 0],
  [0, -1, -0.5, 1, 0.5, 0],
  [0, 1, -0.5, -1, 0.5, 0],
  [0, 1, 0, -1.25, 0, 0.25],
].map(Object.freeze));
/** G of F(4, 3) (unscaled). */
export const WINOGRAD_G = Object.freeze([
  [1 / 4, 0, 0], [-1 / 6, -1 / 6, -1 / 6], [-1 / 6, 1 / 6, -1 / 6],
  [1 / 24, 1 / 12, 1 / 6], [1 / 24, -1 / 12, 1 / 6], [0, 0, 1],
].map(Object.freeze));
/** Reciprocals of the Bᵀ row scales; G's rows are multiplied by these. */
export const WINOGRAD_G_SCALE = Object.freeze([4, 4, 4, 2, 2, 4]);
/** Aᵀ of F(4, 3). */
export const WINOGRAD_AT = Object.freeze([
  [1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1],
].map(Object.freeze));

/**
 * Transform 3×3 weights [Cout, Cin, 3, 3] into U [36][Cout][Cin] = G' g G'ᵀ with FP64 intermediates
 * (G' = diag(4, 4, 4, 2, 2, 4) · G). Returns a Float64Array; round to the intermediate type for upload.
 */
export function winogradWeights(w, Cout, Cin) {
  if (w.length !== Cout * Cin * 9) throw new Error(`weight has ${w.length} values, expected ${Cout * Cin * 9}`);
  const g = WINOGRAD_G.map((row, i) => row.map((v) => v * WINOGRAD_G_SCALE[i]));
  const U = new Float64Array(36 * Cout * Cin);
  for (let o = 0; o < Cout; o++) {
    for (let c = 0; c < Cin; c++) {
      const base = (o * Cin + c) * 9, left = [];
      for (let a = 0; a < 6; a++) {
        left.push([0, 1, 2].map((x) => g[a][0] * w[base + x] + g[a][1] * w[base + 3 + x] + g[a][2] * w[base + 6 + x]));
      }
      for (let a = 0; a < 6; a++) {
        for (let b = 0; b < 6; b++) {
          U[((a * 6 + b) * Cout + o) * Cin + c] = left[a][0] * g[b][0] + left[a][1] * g[b][1] + left[a][2] * g[b][2];
        }
      }
    }
  }
  return U;
}

/** The shapes of a Winograd 3×3 conv: tiles per image, total tiles T, and the buffer element counts. */
export function winogradPlan({ B = 1, C, H, W, Cout }) {
  const tilesY = ceilDiv(H, 4), tilesX = ceilDiv(W, 4), T = B * tilesY * tilesX;
  return {
    B, C, H, W, Cout, tilesY, tilesX, T,
    elements: { x: B * C * H * W, U: 36 * Cout * C, V: 36 * C * T, M: 36 * Cout * T, y: B * Cout * H * W },
    input: { B, C, H, W, Cout, T, tilesY, tilesX },
    gemm: gemmParams({ M: Cout, N: T, K: C, batch: 36, strideA: Cout * C, strideB: C * T, strideC: Cout * T }),
    // C % 4 == 0 and T % 4 == 0: the batched GEMM may use winogradKernels({ aligned: true }) (vec4 loads)
    aligned: gemmAligned({ M: Cout, N: T, K: C, strideA: Cout * C, strideB: C * T }),
    output: { B, C, H, W, Cout, T, tilesY, tilesX },
  };
}

const WG_FIELDS = [['B', 'u32'], ['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['Cout', 'u32'], ['T', 'u32'], ['tilesY', 'u32'], ['tilesX', 'u32']];
const bt6 = (src, dst) => `
  {
    let even = ${src}[4] - ${src}[2];
    let odd = 2.0 * (${src}[3] - ${src}[1]);
    ${dst}[0] = (${src}[0] - ${src}[2]) + 0.25 * even;
    ${dst}[1] = 0.25 * (${src}[4] + ${src}[3]) - (${src}[1] + ${src}[2]);
    ${dst}[2] = 0.25 * (${src}[4] - ${src}[3]) + (${src}[1] - ${src}[2]);
    ${dst}[3] = 0.5 * (even + odd);
    ${dst}[4] = 0.5 * (even - odd);
    ${dst}[5] = (${src}[1] - ${src}[3]) + 0.25 * (${src}[5] - ${src}[3]);
  }`;

/**
 * The three kernels of a Winograd 3×3 conv (stride 1, zero padding 1): `input` (x [B, C, H, W] → V [36][C][T]),
 * `gemm` (36 batched U [Cout, C] · V [C, T] → M [36][Cout][T]) and `output` (M → y [B, Cout, H, W] + bias).
 * Record all three in one CommandBatch; winogradPlan gives each one's params.
 *
 * `precision` is the type of x, bias and y; `intermediate` the type of U, V and M (default 'f32'). With f16
 * intermediates the rounding of U, V and M is amplified by the two Aᵀ passes (coefficients up to 8 each) and grows
 * with C: 1–1.5 % of max|ref| at C = 16..64 against ~0.03 % with f32 intermediates, so f16 intermediates are
 * opt-in (half the intermediate bandwidth) and f16 I/O keeps f32 U / V / M by default.
 * `aligned` (when winogradPlan(shape).aligned) and `subgroupMatrix` select those gemm variants for the batched GEMM.
 */
export function winogradKernels({ precision = 'f32', tile, intermediate = 'f32', aligned = false, subgroupMatrix = false } = {}) {
  const T = scalar(precision), I = scalar(intermediate);
  const hp = T === 'f16' || I === 'f16' ? 'f16' : 'f32';
  const input = `${header({ precision: hp })}${uniformBlock(WG_FIELDS)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> vt: array<${I}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.C * P.T) { return; }
  let tile = idx % P.T;
  let c = idx / P.T;
  let per = P.tilesY * P.tilesX;
  let b = tile / per;
  let ty = (tile % per) / P.tilesX;
  let tx = tile % P.tilesX;
  let y0 = i32(ty * 4u) - 1;
  let x0 = i32(tx * 4u) - 1;
  let plane = (b * P.C + c) * P.H;
  var rows: array<array<f32, 6>, 6>;
  for (var j = 0; j < 6; j++) {
    var d: array<f32, 6>;
    let sy = y0 + j;
    for (var i = 0; i < 6; i++) {
      let sx = x0 + i;
      if (sy >= 0 && sy < i32(P.H) && sx >= 0 && sx < i32(P.W)) { d[i] = f32(x[(plane + u32(sy)) * P.W + u32(sx)]); }
    }
    var r: array<f32, 6>;${bt6('d', 'r')}
    rows[j] = r;
  }
  for (var i = 0; i < 6; i++) {
    var col: array<f32, 6>;
    for (var j = 0; j < 6; j++) { col[j] = rows[j][i]; }
    var v: array<f32, 6>;${bt6('col', 'v')}
    for (var a = 0; a < 6; a++) { vt[((u32(a) * 6u + u32(i)) * P.C + c) * P.T + tile] = ${I}(v[a]); }
  }
}
`;
  const output = `${header({ precision: hp })}${uniformBlock(WG_FIELDS)}
@group(0) @binding(1) var<storage, read> m: array<${I}>;
@group(0) @binding(2) var<storage, read> bias: array<${T}>;
@group(0) @binding(3) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.Cout * P.T) { return; }
  let tile = idx % P.T;
  let o = idx / P.T;
  let per = P.tilesY * P.tilesX;
  let b = tile / per;
  let ty = (tile % per) / P.tilesX;
  let tx = tile % P.tilesX;
  var t: array<array<f32, 6>, 4>;
  for (var bb = 0u; bb < 6u; bb++) {
    var mm: array<f32, 6>;
    for (var a = 0u; a < 6u; a++) { mm[a] = f32(m[((a * 6u + bb) * P.Cout + o) * P.T + tile]); }
    t[0][bb] = mm[0] + mm[1] + mm[2] + mm[3] + mm[4];
    t[1][bb] = mm[1] - mm[2] + 2.0 * (mm[3] - mm[4]);
    t[2][bb] = mm[1] + mm[2] + 4.0 * (mm[3] + mm[4]);
    t[3][bb] = mm[1] - mm[2] + 8.0 * (mm[3] - mm[4]) + mm[5];
  }
  let bv = f32(bias[o]);
  for (var i = 0u; i < 4u; i++) {
    let r = t[i];
    var out4: array<f32, 4>;
    out4[0] = r[0] + r[1] + r[2] + r[3] + r[4];
    out4[1] = r[1] - r[2] + 2.0 * (r[3] - r[4]);
    out4[2] = r[1] + r[2] + 4.0 * (r[3] + r[4]);
    out4[3] = r[1] - r[2] + 8.0 * (r[3] - r[4]) + r[5];
    let oy = ty * 4u + i;
    if (oy >= P.H) { continue; }
    for (var j = 0u; j < 4u; j++) {
      let ox = tx * 4u + j;
      if (ox < P.W) { y[((b * P.Cout + o) * P.H + oy) * P.W + ox] = ${T}(out4[j] + bv); }
    }
  }
}
`;
  return {
    intermediate: I,
    input: kernel({ name: `winograd_input_${T}${I === T ? '' : '_' + I + 'mid'}`, code: input, workgroupSize: [64, 1, 1], fields: WG_FIELDS,
      bindings: [{ name: 'x', kind: 'read' }, { name: 'v', kind: 'storage' }], variant: { precision: T, intermediate: I }, dispatch: ({ C, T: n }) => grid(C * n) }),
    gemm: gemmKernel({ precision: I, epilogue: 'NONE', tile: tile ?? 'large', aligned, subgroupMatrix }),
    output: kernel({ name: `winograd_output_${T}${I === T ? '' : '_' + I + 'mid'}`, code: output, workgroupSize: [64, 1, 1], fields: WG_FIELDS,
      bindings: [{ name: 'm', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T, intermediate: I }, dispatch: ({ Cout, T: n }) => grid(Cout * n) }),
  };
}
