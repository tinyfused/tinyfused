// SPDX-License-Identifier: MIT
// SD 1.5 U-Net. By default a group computes 64 pixels by 64 output channels,
// using the packed [Co, ky, kx, Ci] weights without an im2col buffer.
import { GEMM_TILES, tiledMatmulWGSL } from './matmul_core.mjs';

// The caller supplies the existing NHWC conv2d uniform words and buffers.
// Only complete tiles with a bias and optional residual are supported.
export function sdConvPlan(words) {
  return makePlan(words, GEMM_TILES.large);
}

function makePlan(words, tile, spatialOp) {
  if (words.length !== 16) return null;
  const [B, H, W, Ci, Ho, Wo, Co, kh, kw, sh, sw, ph, pw, dh, dw, flags] = words;
  if (!Number.isInteger(B) || B < 1 || B > 32 || H !== W || Ho !== Wo ||
      ![8, 16, 32, 64].includes(Ho) || H !== Ho * sh || H > 64) return null;
  if (![320, 640, 960, 1280, 1920, 2560].includes(Ci) || ![320, 640, 1280].includes(Co)) return null;
  if (kw !== kh || sw !== sh || pw !== ph || dh !== 1 || dw !== 1 ||
      (flags !== 16 && flags !== 48)) return null;
  const pointwise = !spatialOp && kh === 1 && sh === 1 && ph === 0;
  const spatial = kh === 3 && (sh === 1 || sh === 2) && ph === 1;
  if (!pointwise && !spatial) return null;
  return { op: spatialOp ?? 'sdConv' + kh, grid: [Co / tile.BN, Ho * Wo / tile.BM, B] };
}

// Hoist output coordinates out of the reduction. x or y wraps to UINT_MAX
// in the top/left padding. The same unsigned comparison rejects both edges.
const spatialLoads = `
fn origin(row: u32) -> vec3<u32> {
  let ny = row / P.Wo;
  return vec3<u32>((row % P.Wo) * P.sw, (ny % P.Ho) * P.sh, (ny / P.Ho) * P.H);
}
fn read_x(pos: vec3<u32>, k: u32, width: u32) -> vec4<f32> {
  if (k >= width) { return vec4<f32>(0.0); }
  let tap = k / P.Ci;
  let x = pos.x + tap % 3u - 1u;
  let y = pos.y + tap / 3u - 1u;
  if (x >= P.W || y >= P.H) { return vec4<f32>(0.0); }
  let base = ((pos.z + y) * P.W + x) * P.Ci;
  return X[(base + (k - tap * P.Ci)) / 4u];
}
`;

const pointwiseLoads = `
fn read_x(row: u32, k: u32, width: u32) -> vec4<f32> {
  if (k >= width) { return vec4<f32>(0.0); }
  return X[(row * width + k) / 4u];
}
`;

export function sdConvSpec(kernel) {
  if (kernel !== 1 && kernel !== 3) throw new RangeError('Expected SD kernel 1 or 3');
  return makeSpec(kernel, GEMM_TILES.large, `p90_sd_conv${kernel}_f32`);
}

// Keep the generator and its grid together. Only complete tiles are valid.
// Each lane owns one bias vector, so TN must remain four.
const conv3Tiles = new Map([
  [64,16,32], [64,32,32], [32,64,32], [32,32,16], [64,64,16],
].map(([BM,BN,BK]) => [`${BM}x${BN}x${BK}`, { BM, BN, BK, TM: 4, TN: 4 }]));

export function sdConv3Variant(id) {
  const shape = conv3Tiles.get(id);
  if (!shape) throw new RangeError('Unknown SD conv3 tile');
  const op = 'sdConv3_' + id;
  const spec = { ...makeSpec(3, shape, `p90_sd_conv3_${id}_f32`), op };
  return { spec, plan: words => makePlan(words, shape, op) };
}

function makeSpec(kernel, tile, name) {
  const { shared, body, workgroupSize, BM, BN, workgroupBytes } = tiledMatmulWGSL({
    T: 'f32', tile, K: 'width',
    rowSetup: kernel === 3 ? row => `origin(${row})` : null,
    rowA: (row, k) => `read_x(${row}, ${k}, width)`,
    b: { layout: 'nk', row: (col, k) => `read_w(${col}, ${k}, width)` },
    seed: () => 'bias',
  });
  return {
    name, key: name, entryPoint: 'main', workgroupBytes,
    threadsX: workgroupSize[0], threadsY: workgroupSize[1],
    code: `
struct Params {
  B: u32, H: u32, W: u32, Ci: u32,
  Ho: u32, Wo: u32, Co: u32, kh: u32,
  kw: u32, sh: u32, sw: u32, ph: u32,
  pw: u32, dh: u32, dw: u32, flags: u32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Wt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> Res: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<vec4<f32>>;
${shared}
${kernel === 3 ? spatialLoads : pointwiseLoads}
// Both operand loaders reject the speculative fetch beyond the last K tile.
fn read_w(col: u32, k: u32, width: u32) -> vec4<f32> {
  if (k >= width) { return vec4<f32>(0.0); }
  return Wt[(col * width + k) / 4u];
}

fn st4(row: u32, col: u32, v: vec4<f32>) {
  let idx = (row * P.Co + col) / 4u;
  var out = v;
  if ((P.flags & 32u) != 0u) { out += Res[idx]; }
  Y[idx] = out;
}

@compute @workgroup_size(${workgroupSize.join(', ')})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let row0 = wg.z * P.Ho * P.Wo + wg.y * ${BM}u;
  let col0 = wg.x * ${BN}u;
  let width = P.Ci * ${kernel * kernel}u;
  let bias = B[col0 / 4u + loc.x];
${body}}
`,
  };
}
