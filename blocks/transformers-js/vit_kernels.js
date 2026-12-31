// vit_kernels.js — the small layout / elementwise WGSL kernels the ViT and DPT engines add to webgpu_core (tinyfused,
// MIT): token assembly (class row + patch tokens + position table), head split / merge around FlashAttention, and the
// DPT head (token → plane reshape, direct K×K conv with fused ReLU / residual, direct ConvTranspose k = s). Same spec shape as webgpu_core
// (kernel(): code, bindings, uniform fields, dispatch), so the engines bind and dispatch them the same way.
// SPDX-License-Identifier: MIT
import { ceilDiv, foldGrid, header, kernel, scalar, uniformBlock } from './webgpu_core/common.mjs';

const ENTRY = '@compute @workgroup_size(64, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>)';
const IDX = 'let idx = gid.y * nwg.x * 64u + gid.x;';
const grid = (n) => foldGrid(ceilDiv(n, 64));

/** X[b, 0] = head[0]; X[b, 1 + t] = P[b, t] + pos[1 + t] (pos row 0 already holds class token + class position).
 *  `cls: false` (SigLIP, no class token): X[b, t] = P[b, t] + pos[t]. */
export function assembleKernel({ precision = 'f32', cls = true } = {}) {
  if (!cls) return assembleNoClsKernel({ precision });
  const T = scalar(precision), F = [['B', 'u32'], ['S', 'u32'], ['E', 'u32'], ['pad0', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> patches: array<${T}>;
@group(0) @binding(2) var<storage, read> pos: array<${T}>;
@group(0) @binding(3) var<storage, read_write> x: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.S * P.E) { return; }
  let e = idx % P.E;
  let s = (idx / P.E) % P.S;
  let b = idx / (P.E * P.S);
  var v = f32(pos[s * P.E + e]);
  if (s > 0u) { v += f32(patches[(b * (P.S - 1u) + s - 1u) * P.E + e]); }
  x[idx] = ${T}(v);
}
`;
  return kernel({ name: `vit_assemble_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'patches', kind: 'read' }, { name: 'pos', kind: 'read' }, { name: 'x', kind: 'storage' }],
    variant: { precision: T }, dispatch: ({ B, S, E }) => grid(B * S * E) });
}

/** qkv [B, S, 3E] → q, k, v [B, H, S, D] (vec4 granularity; D % 4 == 0). */
export function splitHeadsKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['B', 'u32'], ['S', 'u32'], ['H', 'u32'], ['D4', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> qkv: array<vec4<${T}>>;
@group(0) @binding(2) var<storage, read_write> q: array<vec4<${T}>>;
@group(0) @binding(3) var<storage, read_write> k: array<vec4<${T}>>;
@group(0) @binding(4) var<storage, read_write> v: array<vec4<${T}>>;
${ENTRY} {
  ${IDX}
  let E4 = P.H * P.D4;
  if (idx >= P.B * P.S * E4) { return; }
  let d = idx % P.D4;
  let s = (idx / P.D4) % P.S;
  let h = (idx / (P.D4 * P.S)) % P.H;
  let b = idx / (P.D4 * P.S * P.H);
  let src = (b * P.S + s) * 3u * E4 + h * P.D4 + d;
  q[idx] = qkv[src];
  k[idx] = qkv[src + E4];
  v[idx] = qkv[src + 2u * E4];
}
`;
  return kernel({ name: `vit_split_heads_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'qkv', kind: 'read' }, { name: 'q', kind: 'storage' }, { name: 'k', kind: 'storage' }, { name: 'v', kind: 'storage' }],
    variant: { precision: T }, dispatch: ({ B, S, H, D4 }) => grid(B * S * H * D4) });
}

/** o [B, H, S, D] → a [B, S, E] (vec4 granularity). */
export function mergeHeadsKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['B', 'u32'], ['S', 'u32'], ['H', 'u32'], ['D4', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> o: array<vec4<${T}>>;
@group(0) @binding(2) var<storage, read_write> a: array<vec4<${T}>>;
${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.S * P.H * P.D4) { return; }
  let d = idx % P.D4;
  let h = (idx / P.D4) % P.H;
  let s = (idx / (P.D4 * P.H)) % P.S;
  let b = idx / (P.D4 * P.H * P.S);
  a[idx] = o[((b * P.H + h) * P.S + s) * P.D4 + d];
}
`;
  return kernel({ name: `vit_merge_heads_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'o', kind: 'read' }, { name: 'a', kind: 'storage' }],
    variant: { precision: T }, dispatch: ({ B, S, H, D4 }) => grid(B * S * H * D4) });
}

/** Tokens [B, 1 + gh·gw, C] (class row dropped) → planes [B, C, gh, gw]: the DPT reassemble reshape. */
export function tokensToPlanesKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['B', 'u32'], ['C', 'u32'], ['HW', 'u32'], ['pad0', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.C * P.HW) { return; }
  let p = idx % P.HW;
  let c = (idx / P.HW) % P.C;
  let b = idx / (P.HW * P.C);
  y[idx] = x[(b * (P.HW + 1u) + 1u + p) * P.C + c];
}
`;
  return kernel({ name: `dpt_tokens_to_planes_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T },
    dispatch: ({ B, C, HW }) => grid(B * C * HW) });
}

/**
 * Direct convolution, NCHW, K×K, stride, zero padding, + bias, with a fused epilogue: `preRelu` applies ReLU to the
 * input as it is read (the DPT residual units' pre-activation), `relu` to the output, `residual` adds R (same shape as
 * the output) after the bias. One invocation per output element; Cout-tiled weights are read from global memory.
 */
export function convKernel({ precision = 'f32', K = 3, preRelu = false, relu = false, residual = false, bias = true } = {}) {
  const T = scalar(precision);
  const F = [['B', 'u32'], ['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['Cout', 'u32'], ['Ho', 'u32'], ['Wo', 'u32'], ['stride', 'u32'], ['pad', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
  const bindings = [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'y', kind: 'storage' }];
  let decl = `@group(0) @binding(1) var<storage, read> x: array<${T}>;\n@group(0) @binding(2) var<storage, read> w: array<${T}>;\n@group(0) @binding(3) var<storage, read_write> y: array<${T}>;\n`;
  let n = 4;
  if (bias) { decl += `@group(0) @binding(${n++}) var<storage, read> bias: array<${T}>;\n`; bindings.push({ name: 'bias', kind: 'read' }); }
  if (residual) { decl += `@group(0) @binding(${n++}) var<storage, read> resid: array<${T}>;\n`; bindings.push({ name: 'resid', kind: 'read' }); }
  const rd = (e) => (preRelu ? `max(f32(${e}), 0.0)` : `f32(${e})`);
  const code = `${header({ precision })}${uniformBlock(F)}${decl}${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.Cout * P.Ho * P.Wo) { return; }
  let ox = idx % P.Wo;
  let oy = (idx / P.Wo) % P.Ho;
  let co = (idx / (P.Wo * P.Ho)) % P.Cout;
  let b = idx / (P.Wo * P.Ho * P.Cout);
  var acc = ${bias ? 'f32(bias[co])' : '0.0'};
  let iy0 = i32(oy * P.stride) - i32(P.pad);
  let ix0 = i32(ox * P.stride) - i32(P.pad);
  for (var c = 0u; c < P.C; c++) {
    let xb = (b * P.C + c) * P.H;
    let wb = (co * P.C + c) * ${K * K}u;
    for (var ky = 0u; ky < ${K}u; ky++) {
      let iy = iy0 + i32(ky);
      if (iy < 0 || iy >= i32(P.H)) { continue; }
      for (var kx = 0u; kx < ${K}u; kx++) {
        let ix = ix0 + i32(kx);
        if (ix < 0 || ix >= i32(P.W)) { continue; }
        acc = fma(${rd('x[(xb + u32(iy)) * P.W + u32(ix)]')}, f32(w[wb + ky * ${K}u + kx]), acc);
      }
    }
  }
${residual ? '  acc += f32(resid[idx]);\n' : ''}${relu ? '  acc = max(acc, 0.0);\n' : ''}  y[idx] = ${T}(acc);
}
`;
  return kernel({ name: `dpt_conv${K}x${K}_${T}${preRelu ? '_prerelu' : ''}${bias ? '' : '_nobias'}${residual ? '_res' : ''}${relu ? '_relu' : ''}`, code,
    workgroupSize: [64, 1, 1], fields: F, bindings, variant: { precision: T, K, preRelu, relu, residual, bias },
    dispatch: ({ B, Cout, Ho, Wo }) => grid(B * Cout * Ho * Wo) });
}
export const convParams = ({ B = 1, C, H, W, Cout, K = 3, stride = 1, pad = (K - 1) >> 1 }) => {
  const Ho = Math.floor((H + 2 * pad - K) / stride) + 1, Wo = Math.floor((W + 2 * pad - K) / stride) + 1;
  return { B, C, H, W, Cout, Ho, Wo, stride, pad, pad0: 0, pad1: 0, pad2: 0 };
};

/** ConvTranspose with kernel = stride = s and no padding (DPT reassemble ×4 / ×2), direct: each output pixel reads one
 *  input pixel. x [B, C, H, W], w [C, Cout, s, s] → y [B, Cout, H·s, W·s] + bias. */
export function deconvKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['B', 'u32'], ['C', 'u32'], ['H', 'u32'], ['W', 'u32'], ['Cout', 'u32'], ['s', 'u32'], ['pad0', 'u32'], ['pad1', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${T}>;
@group(0) @binding(3) var<storage, read> bias: array<${T}>;
@group(0) @binding(4) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  let Wo = P.W * P.s;
  let Ho = P.H * P.s;
  if (idx >= P.B * P.Cout * Ho * Wo) { return; }
  let ox = idx % Wo;
  let oy = (idx / Wo) % Ho;
  let co = (idx / (Wo * Ho)) % P.Cout;
  let b = idx / (Wo * Ho * P.Cout);
  let pix = (oy / P.s) * P.W + ox / P.s;
  let kk = (oy % P.s) * P.s + ox % P.s;
  var acc = f32(bias[co]);
  for (var c = 0u; c < P.C; c++) {
    acc = fma(f32(x[(b * P.C + c) * P.H * P.W + pix]), f32(w[(c * P.Cout + co) * P.s * P.s + kk]), acc);
  }
  y[idx] = ${T}(acc);
}
`;
  return kernel({ name: `dpt_deconv_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'w', kind: 'read' }, { name: 'bias', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T },
    dispatch: ({ B, Cout, H, W, s }) => grid(B * Cout * H * W * s * s) });
}

/** y = max(x, 0) (a ReLU'd copy: the input of a residual unit's first conv, whose x the unit adds back later). */
export function reluCopyKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['n', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.n) { return; }
  y[idx] = max(x[idx], ${T}(0.0));
}
`;
  return kernel({ name: `dpt_relu_copy_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T }, dispatch: ({ n }) => grid(n) });
}

/** In place on planes y [B, C, HW]: y = act(y + bias[c] + r) — the epilogue of a conv computed as a plain GEMM
 *  (1×1) or by the Winograd kernels (which add their own bias): `bias`, `residual`, `relu` select the terms. */
export function planeEpilogueKernel({ precision = 'f32', bias = false, residual = false, relu = false } = {}) {
  const T = scalar(precision), F = [['n', 'u32'], ['C', 'u32'], ['HW', 'u32'], ['pad0', 'u32']];
  const bindings = [{ name: 'y', kind: 'storage' }];
  let decl = `@group(0) @binding(1) var<storage, read_write> y: array<${T}>;\n`, n = 2;
  if (bias) { decl += `@group(0) @binding(${n++}) var<storage, read> bias: array<${T}>;\n`; bindings.push({ name: 'bias', kind: 'read' }); }
  if (residual) { decl += `@group(0) @binding(${n++}) var<storage, read> resid: array<${T}>;\n`; bindings.push({ name: 'resid', kind: 'read' }); }
  const code = `${header({ precision })}${uniformBlock(F)}${decl}${ENTRY} {
  ${IDX}
  if (idx >= P.n) { return; }
  var v = f32(y[idx]);
${bias ? '  v += f32(bias[(idx / P.HW) % P.C]);\n' : ''}${residual ? '  v += f32(resid[idx]);\n' : ''}${relu ? '  v = max(v, 0.0);\n' : ''}  y[idx] = ${T}(v);
}
`;
  return kernel({ name: `dpt_epilogue_${T}${bias ? '_bias' : ''}${residual ? '_res' : ''}${relu ? '_relu' : ''}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings, variant: { precision: T, bias, residual, relu }, dispatch: ({ n }) => grid(n) });
}

function assembleNoClsKernel({ precision }) {
  const T = scalar(precision), F = [['B', 'u32'], ['S', 'u32'], ['E', 'u32'], ['pad0', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> patches: array<${T}>;
@group(0) @binding(2) var<storage, read> pos: array<${T}>;
@group(0) @binding(3) var<storage, read_write> x: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.S * P.E) { return; }
  x[idx] = ${T}(f32(patches[idx]) + f32(pos[idx % (P.S * P.E)]));
}
`;
  return kernel({ name: `vit_assemble_nocls_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'patches', kind: 'read' }, { name: 'pos', kind: 'read' }, { name: 'x', kind: 'storage' }],
    variant: { precision: T, cls: false }, dispatch: ({ B, S, E }) => grid(B * S * E) });
}

/** y[b, :] = x[b, row, :] — one token per image (CLIP's class row before post_layernorm). x [B, S, E] → y [B, E]. */
export function rowGatherKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['B', 'u32'], ['S', 'u32'], ['E', 'u32'], ['row', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
${ENTRY} {
  ${IDX}
  if (idx >= P.B * P.E) { return; }
  let b = idx / P.E;
  y[idx] = x[(b * P.S + P.row) * P.E + idx % P.E];
}
`;
  return kernel({ name: `vit_row_gather_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }], variant: { precision: T }, dispatch: ({ B, E }) => grid(B * E) });
}

/** kv [B, S, 2E] → k, v [B, H, S, D] (vec4; SigLIP's pooling head keys and values). */
export function splitKvKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision), F = [['B', 'u32'], ['S', 'u32'], ['H', 'u32'], ['D4', 'u32']];
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> kv: array<vec4<${T}>>;
@group(0) @binding(2) var<storage, read_write> k: array<vec4<${T}>>;
@group(0) @binding(3) var<storage, read_write> v: array<vec4<${T}>>;
${ENTRY} {
  ${IDX}
  let E4 = P.H * P.D4;
  if (idx >= P.B * P.S * E4) { return; }
  let d = idx % P.D4;
  let s = (idx / P.D4) % P.S;
  let h = (idx / (P.D4 * P.S)) % P.H;
  let b = idx / (P.D4 * P.S * P.H);
  let src = (b * P.S + s) * 2u * E4 + h * P.D4 + d;
  k[idx] = kv[src];
  v[idx] = kv[src + E4];
}
`;
  return kernel({ name: `vit_split_kv_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'kv', kind: 'read' }, { name: 'k', kind: 'storage' }, { name: 'v', kind: 'storage' }],
    variant: { precision: T }, dispatch: ({ B, S, H, D4 }) => grid(B * S * H * D4) });
}
