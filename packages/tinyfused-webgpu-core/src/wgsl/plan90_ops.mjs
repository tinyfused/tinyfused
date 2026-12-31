// SPDX-License-Identifier: MIT
// Self-contained WebGPU WGSL compute shader suite for all 15 Plan-90 model families.
// Portable pure-f32 WGSL (zero required optional extensions), compatible with PipelineCache.
import { uniformBlock } from '../common.mjs';
import { faWorkgroupBytes, flashAttnKernel, flashAttnParams } from './flash_attn.mjs';
import { tiledMatmulWGSL } from './matmul_core.mjs';

import {
  ATTENTION_BINDINGS, CONV1D_PARAMS, HELPERS, LINEAR_PARAMS, SD_BROADCAST,
  TILED_CONV_BINDINGS, TILED_CONV_WRITE, linearVecBindings, linearVecStore, smemReduce256,
} from '../plan90/bolt_encoder_wgsl.mjs';

// The public key and the WebGPU trace label identify the same shader.
function shaderLabel(name) {
  return { name, key: name };
}

// FLAN short projections have very few rows, so split K over 16 lanes.
// One workgroup computes six complete rows and eight channels. A lane
// reuses each weight across all six rows. Only the final reduction needs
// shared storage. Pad the stride so adjacent lanes do not write to the
// same bank. The reduction order differs from the K-major tiled variant.
function flanShortSpec() {
  return {
    ...shaderLabel('p90_linear_flan_split_f32'),
    entryPoint: 'main', tileM: 6, tileN: 8, tileK: 64,
    workgroupBytes: 16 * 49 * 4, threadsX: 16, threadsY: 8,
    code: `
${LINEAR_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> partial: array<f32, 784>;

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let stride = P.K / 4u;
  let col0 = wg.x * 8u;
  let row0 = wg.y * 6u;
  let weight = (col0 + loc.y) * stride;
  let row = row0 * stride;
  var a0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  var a2 = vec4<f32>(0.0);
  var a3 = vec4<f32>(0.0);
  var a4 = vec4<f32>(0.0);
  var a5 = vec4<f32>(0.0);
  for (var k = loc.x; k < stride; k += 16u) {
    let w = W[weight + k];
    let start = row + k;
    a0 = fma(X[start], w, a0);
    a1 = fma(X[start + stride], w, a1);
    a2 = fma(X[start + 2u * stride], w, a2);
    a3 = fma(X[start + 3u * stride], w, a3);
    a4 = fma(X[start + 4u * stride], w, a4);
    a5 = fma(X[start + 5u * stride], w, a5);
  }
  let dst = loc.x * 49u + loc.y;
  let ones = vec4<f32>(1.0);
  partial[dst] = dot(a0, ones);
  partial[dst + 8u] = dot(a1, ones);
  partial[dst + 16u] = dot(a2, ones);
  partial[dst + 24u] = dot(a3, ones);
  partial[dst + 32u] = dot(a4, ones);
  partial[dst + 40u] = dot(a5, ones);
  workgroupBarrier();
  if (lane < 48u) {
    let col = col0 + lane % 8u;
    var sum = 0.0;
    if (P.hasBias != 0u) { sum = B[col]; }
    for (var s = 0u; s < 16u; s++) {
      sum += partial[s * 49u + lane];
    }
    Y[(row0 + lane / 8u) * P.N + col] = sum;
  }
}
`,
  };
}

// Wide projections use a dense [K,N] copy of W. N and K are exact tile
// multiples, but the last M tile and the speculative next K loads can be empty.
function wideLinearSpec(biasLast) {
  const { shared, body, workgroupSize, BM, BN, BK, workgroupBytes } = tiledMatmulWGSL({
    T: 'f32', tile: 'large',
    rowA: (m, k) => `read_x(${m}, ${k})`,
    b: { layout: 'kn', vec: (k, n) => `read_w(${k}, ${n})` },
    // Unseeded WGSL register arrays are zero-initialized. Wav adds its
    // bias after all K products, while ViT starts each chain with it.
    seed: biasLast ? null : () => 'bias',
  });
  return {
    ...shaderLabel(biasLast ? 'p90_linear_wav_wide_f32' : 'p90_linear_vit_wide_f32'),
    entryPoint: 'main', tileM: BM, tileN: BN, tileK: BK,
    threadsX: workgroupSize[0], threadsY: workgroupSize[1], workgroupBytes,
    code: `${linearVecBindings(false)}

${shared}
fn read_x(row: u32, k: u32) -> vec4<f32> {
  if (row >= P.M || k >= P.K) { return vec4<f32>(0.0); }
  return X[(row * P.K + k) / 4u];
}

fn read_w(k: u32, col: u32) -> vec4<f32> {
  if (k >= P.K) { return vec4<f32>(0.0); }
  return W[(k * P.N + col) / 4u];
}

fn st4(row: u32, col: u32, ${biasLast ? 'acc' : 'v'}: vec4<f32>) {
  if (row >= P.M) { return; }
  let dst = (row * P.outCols + col) / 4u;${biasLast ? '\n  let v = acc + B[col / 4u];' : ''}
  ${linearVecStore(false)}
}

@compute @workgroup_size(${workgroupSize.join(', ')})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let row0 = wg.y * ${BM}u;
  let col0 = wg.x * ${BN}u;${biasLast ? '' : `
  var bias = vec4<f32>(0.0);
  if (P.hasBias != 0u) { bias = B[col0 / 4u + loc.x]; }`}
${body}}
`,
  };
}

function tiledLinearVariant(small, flan, indexed) {
  if (indexed) return 'flan_indexed';
  if (flan) return 'flan';
  return small ? 'tiled_small' : 'tiled';
}

function tiledLinearName(small, flan, biasLast, indexed, residual) {
  const variant = tiledLinearVariant(small, flan, indexed);
  const parts = [variant];
  if (biasLast) parts.push('bias_last');
  if (residual) parts.push('res');
  return `p90_linear_${parts.join('_')}_f32`;
}

function tiledLinearConfig(small, flan, biasLast, indexed, residual) {
  const tileM = flan ? 48 : small ? 8 : 32;
  const tileK = flan ? 32 : 16;
  const name = tiledLinearName(small, flan, biasLast, indexed, residual);
  const zeroInit = biasLast || indexed;
  return {
    name, tileM, tileN: 64, tileK, k4: tileK / 4, rows4: tileM / 4,
    initial: zeroInit ? 'vec4<f32>(0.0)' : 'bias',
    after: biasLast ? ' + bias' : '',
    bound: indexed ? 'P.pad0' : 'P.M',
  };
}

function tiledLinearSnippets(indexed, small, cfg) {
  const { k4, rows4 } = cfg;
  const mapRow = indexed ? `// M counts unique changed positions. pad0 counts all positions in X and Y.
fn map_row(i: u32) -> u32 {
  if (i >= P.M || i >= arrayLength(&indices)) { return P.pad0; }
  return indices[i];
}

` : '';
  const initRows = indexed
    ? `let first = row0 + loc.y * 4u;\n  let rows = vec4<u32>(map_row(first), map_row(first + 1u), map_row(first + 2u), map_row(first + 3u));`
    : `var bias = vec4<f32>(0.0);\n  if (P.hasBias != 0u) { bias = B[col4]; }`;
  const loadHdr = indexed
    ? `if (loc.x < ${k4}u) {\n      let m4 = loc.y;\n      let k4 = loc.x;`
    : `if (lane < ${rows4 * k4}u) {\n      let m4 = lane / ${k4}u;\n      let k4 = lane % ${k4}u;\n      let row = row0 + m4 * 4u;`;
  const stageW = small
    ? 'stage_w(lane, col0, kb4); stage_w(lane + 32u, col0, kb4);'
    : `if (lane < ${16 * k4}u) { stage_w(lane, col0, kb4); }`;
  return { mapRow, initRows, loadHdr, stageW };
}

// One workgroup computes 32 (or 8 or 48) rows by 64 output channels. Each
// invocation accumulates a 4x4 rectangle. Both operands are row-major in
// the checkpoint, so transpose their 4x4 blocks into K-major shared tiles.
function tiledLinearSpec(small, flan, biasLast, indexed, residual = false) {
  if (flan && small) return flanShortSpec();
  const cfg = tiledLinearConfig(small, flan, biasLast, indexed, residual);
  const { tileM, tileN, tileK, k4, rows4, initial, after, bound } = cfg;
  const { mapRow, initRows, loadHdr, stageW } = tiledLinearSnippets(indexed, small, cfg);
  const row = i => indexed ? `rows[${i}]` : i ? `row + ${i}u` : 'row';
  const storeStmt = indexed ? 'Y[dst] = v;' : linearVecStore(residual);
  const rowPrefix = indexed ? '' : 'let row = row0 + loc.y * 4u;\n  ';
  return {
    ...shaderLabel(cfg.name),
    entryPoint: 'main',
    tileM, tileN, tileK,
    workgroupBytes: (tileM + tileN) * tileK * 4,
    code: `${linearVecBindings(indexed, residual)}

var<workgroup> tileX: array<vec4<f32>, ${tileK * rows4}>;
var<workgroup> tileW: array<vec4<f32>, ${tileK * 16}>;

${mapRow}fn read_x(row: u32, k4: u32) -> vec4<f32> {
  if (row >= ${bound}) { return vec4<f32>(0.0); }
  return X[row * (P.K / 4u) + k4];
}

fn stage_w(index: u32, col0: u32, kb4: u32) {
  let n4 = index / ${k4}u;
  let k4 = index % ${k4}u;
  let stride = P.wCols / 4u;
  let src = (col0 + n4 * 4u) * stride + kb4 + k4;
  let a = W[src];
  let b = W[src + stride];
  let c = W[src + 2u * stride];
  let d = W[src + 3u * stride];
  let dst = k4 * 64u + n4;
  tileW[dst]       = vec4<f32>(a.x, b.x, c.x, d.x);
  tileW[dst + 16u] = vec4<f32>(a.y, b.y, c.y, d.y);
  tileW[dst + 32u] = vec4<f32>(a.z, b.z, c.z, d.z);
  tileW[dst + 48u] = vec4<f32>(a.w, b.w, c.w, d.w);
}

fn store_y(row: u32, col4: u32, v: vec4<f32>) {
  if (row >= ${bound}) { return; }
  let dst = row * (P.outCols / 4u) + col4;
  ${storeStmt}
}

@compute @workgroup_size(16, ${rows4}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let row0 = wg.y * ${tileM}u;
  let col0 = wg.x * 64u;
  let col4 = col0 / 4u + loc.x;
  ${initRows}
  var acc0 = ${initial};
  var acc1 = ${initial};
  var acc2 = ${initial};
  var acc3 = ${initial};
  for (var kb4 = 0u; kb4 < P.K / 4u; kb4 += ${k4}u) {
    ${loadHdr}
      let a = read_x(${row(0)}, kb4 + k4);
      let b = read_x(${row(1)}, kb4 + k4);
      let c = read_x(${row(2)}, kb4 + k4);
      let d = read_x(${row(3)}, kb4 + k4);
      let dst = k4 * ${tileM}u + m4;
      tileX[dst] = vec4<f32>(a.x, b.x, c.x, d.x);
      tileX[dst + ${rows4}u] = vec4<f32>(a.y, b.y, c.y, d.y);
      tileX[dst + ${2 * rows4}u] = vec4<f32>(a.z, b.z, c.z, d.z);
      tileX[dst + ${3 * rows4}u] = vec4<f32>(a.w, b.w, c.w, d.w);
    }
    ${stageW}
    workgroupBarrier();
    for (var k = 0u; k < ${tileK}u; k++) {
      let x = tileX[k * ${rows4}u + loc.y];
      let w = tileW[k * 16u + loc.x];
      acc0 = fma(vec4<f32>(x.x), w, acc0);
      acc1 = fma(vec4<f32>(x.y), w, acc1);
      acc2 = fma(vec4<f32>(x.z), w, acc2);
      acc3 = fma(vec4<f32>(x.w), w, acc3);
    }
    workgroupBarrier();
  }
  ${rowPrefix}store_y(${row(0)}, col4, acc0${after});
  store_y(${row(1)}, col4, acc1${after});
  store_y(${row(2)}, col4, acc2${after});
  store_y(${row(3)}, col4, acc3${after});
}
`,
  };
}

function assertLinearFlag(flag, invalid, msg) {
  if (typeof flag !== 'boolean' || (flag && invalid)) throw new TypeError(msg);
}

function validateLinearOpts({ tiled, small, flan, biasLast, indexed, vitWide, wavWide }) {
  const plainTiled = tiled === true && !small && !flan;
  assertLinearFlag(indexed, !plainTiled || biasLast, 'Indexed FLAN logits require the regular tiled projection without bias');
  assertLinearFlag(vitWide, !plainTiled || biasLast || indexed, 'Wide ViT requires a dedicated tiled projection with KN-packed weights');
  assertLinearFlag(wavWide, !plainTiled || biasLast !== true || indexed || vitWide, 'Wide Wav requires a dedicated bias-last projection with KN-packed weights');
}

export function p90LinearSpec({
  tiled = false, small = false, flan = false, biasLast = false,
  indexed = false, vitWide = false, wavWide = false,
} = {}) {
  validateLinearOpts({ tiled, small, flan, biasLast, indexed, vitWide, wavWide });
  if (vitWide || wavWide) return wideLinearSpec(wavWide);
  return tiled ? tiledLinearSpec(small, flan, biasLast, indexed) : scalarLinearSpec(false);
}

function scalarLinearSpec(residual) {
  return {
    ...shaderLabel(residual ? 'p90_linear_res_f32' : 'p90_linear_f32'),
    entryPoint: 'main',
    code: `${HELPERS}
${LINEAR_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;${residual ? '\n@group(0) @binding(5) var<storage, read> R: array<f32>;' : ''}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let strideN = nwg.x * 16u;
  let strideM = nwg.y * 16u;
  for (var m: u32 = gid.y; m < P.M; m = m + strideM) {
    let xBase = m * P.K;
    for (var n: u32 = gid.x; n < P.outCols; n = n + strideN) {
      var acc: f32 = 0.0;
      if (P.hasBias != 0u) { acc = B[n]; }
      let wBase = n * P.wCols;
      for (var k: u32 = 0u; k < P.K; k = k + 1u) {
        acc = fma(X[xBase + k], W[wBase + k], acc);
      }
      Y[m * P.outCols + n] = ${residual ? 'R[m * P.outCols + n] + ' : ''}p90_act(acc, P.act);
    }
  }
}
`,
  };
}

export function p90NormSpec() {
  return {
    ...shaderLabel('p90_norm_f32'),
    entryPoint: 'main',
    code: `
struct Params {
  M: u32, D: u32, isRms: u32, hasWB: u32,
  eps: f32, pad0: f32, pad1: f32, pad2: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

var<workgroup> smem: array<f32, 256>;
var<workgroup> smem2: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let row = wid.y * nwg.x + wid.x;
  let tid = lid.x;
  let base = row * P.D;
  var s: f32 = 0.0;
  var s2: f32 = 0.0;
  if (row < P.M) {
    for (var d: u32 = tid; d < P.D; d = d + 256u) {
      let v = X[base + d];
      s += v;
      s2 += v * v;
    }
  }
  smem[tid] = s;
  smem2[tid] = s2;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) {
      smem[tid] += smem[tid + st];
      smem2[tid] += smem2[tid + st];
    }
    workgroupBarrier();
  }
  let mean = select(smem[0] / f32(P.D), 0.0, P.isRms != 0u);
  var sq: f32 = 0.0;
  if (row < P.M && P.isRms == 0u) {
    for (var d: u32 = tid; d < P.D; d = d + 256u) {
      let df = X[base + d] - mean;
      sq += df * df;
    }
  }
  // All lanes must consume the shared mean before lane zero overwrites it.
  workgroupBarrier();
  smem[tid] = sq;
  workgroupBarrier();
  ${smemReduce256()}
  let denom = select(smem[0], smem2[0], P.isRms != 0u);
  let inv = inverseSqrt(denom / f32(P.D) + P.eps);
  if (row < P.M) {
    for (var d: u32 = tid; d < P.D; d = d + 256u) {
      var v = (X[base + d] - mean) * inv;
      if ((P.hasWB & 1u) != 0u) { v = v * W[d]; }
      if ((P.hasWB & 2u) != 0u) { v = v + B[d]; }
      Y[base + d] = v;
    }
  }
}
`,
  };
}

export function p90GroupNormSpec({ ncl = false } = {}) {
  // The Wav front end has one channel per group. Keep the two 256-lane
  // reductions in time order and change only the storage addresses.
  const sample = ncl ? 'bg * P.spatial + i' : 'bOff + sp * P.C + c0 + c';
  const output = ncl ? sample : 'bOff + sp * P.C + ci';
  return {
    ...shaderLabel(ncl ? 'p90_groupnorm_ncl_f32' : 'p90_groupnorm_nhwc_f32'),
    entryPoint: 'main',
    code: `${HELPERS}
struct Params {
  B: u32, spatial: u32, C: u32, groups: u32,
  act: u32, pad0: u32, pad1: u32, eps: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let bg = wid.y * nwg.x + wid.x;
  let tid = lid.x;
  let b = bg / P.groups;
  let g = bg % P.groups;
  let cg = P.C / P.groups;
  let c0 = g * cg;
  let count = P.spatial * cg;
  let bOff = b * P.spatial * P.C;

  var s: f32 = 0.0;
  if (b < P.B) {
    for (var i: u32 = tid; i < count; i = i + 256u) {
      let sp = i / cg;
      let c = i % cg;
      s += X[${sample}];
    }
  }
  smem[tid] = s;
  workgroupBarrier();
  ${smemReduce256()}
  let mean = smem[0] / f32(count);
  var sq: f32 = 0.0;
  if (b < P.B) {
    for (var i: u32 = tid; i < count; i = i + 256u) {
      let sp = i / cg;
      let c = i % cg;
      let df = X[${sample}] - mean;
      sq += df * df;
    }
  }
  // All lanes must consume the shared mean before lane zero overwrites it.
  workgroupBarrier();
  smem[tid] = sq;
  workgroupBarrier();
  ${smemReduce256()}
  let inv = inverseSqrt(smem[0] / f32(count) + P.eps);
  if (b < P.B) {
    for (var i: u32 = tid; i < count; i = i + 256u) {
      let sp = i / cg;
      let c = i % cg;
      let ci = c0 + c;
      let idx = ${output};
      let v = (X[idx] - mean) * inv * W[ci] + B[ci];
      Y[idx] = p90_act(v, P.act);
    }
  }
}
`,
  };
}

function sharedAttentionParams(sd, packed, flanSix) {
  const width = flanSix ? 6 * 64 : 512;
  const offset = '((b * P.Sq + qi) * P.H + h) * P.Dh';
  const query = packed === 'qkv' ? `(b * P.Sq + qi) * ${3 * width}u + h * P.Dh` : 'outOff';
  const key = packed === 'qkv' ? `${3 * width}u + ${width}u` : packed === 'kv' ? `${2 * width}u` : 'Dkv';
  const maxKeys = sd ? 4096 : 2048;
  const name = packed
    ? `p90_${flanSix ? 'flan6' : 'bolt'}_${packed}_shared_f32`
    : sd ? 'p90_attention_sd_f32' : 'p90_attention_shared_f32';
  return { width, offset, query, key, maxKeys, name };
}

// One workgroup owns a query row. Only independent rows, keys and output
// dimensions run in parallel. Keep the legacy FMA, softmax and PV order.
// Packed Bolt and FLAN projections change row strides and K/V offsets only. Keep the
// output contiguous and the shared attention reduction identical to FP32.
function sharedAttentionSpec(sd, packed = null, flanSix = false) {
  const { width, offset, query, key, maxKeys, name } = sharedAttentionParams(sd, packed, flanSix);
  const broadcast = field => sd
    ? `stats.${field} = broadcastStat(lane, stats.${field});`
    : 'workgroupBarrier();';
  const lanes = 64;
  const statsDecl = sd ? SD_BROADCAST : 'var<workgroup> stats: vec2<f32>;';
  const localStats = sd ? 'var stats: vec2<f32>;\n  ' : '';
  const outDecl = packed ? `let outOff = ${offset};\n  ` : '';
  const qExpr = packed ? query : offset;
  const vOff = packed ? width + 'u + ' : '';
  const oExpr = packed ? 'outOff' : 'qOff';
  return {
    ...shaderLabel(name),
    entryPoint: 'main',
    maxKeys, lanes, workgroupBytes: maxKeys * 4 + (sd ? 0 : 16),
    code: `${ATTENTION_BINDINGS}
var<workgroup> scores: array<f32, ${maxKeys}>;
${statsDecl}

@compute @workgroup_size(${lanes}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  ${localStats}let bh = wg.z * nwg.y + wg.y;
  let b = bh / P.H;
  let h = bh % P.H;
  if (b >= P.B) { return; }
  let qi = wg.x;
  let hk = h / (P.H / P.Hkv);
  let Dkv = P.Hkv * P.Dh;
  ${outDecl}let qOff = ${qExpr};
  let kEnd = select(P.Sk, min(P.Sk, qi + 1u), P.causal != 0u);
  let bBase = b * P.biasBatchStride + (h * P.Sq + qi) * P.Sk;
  for (var ki = lane; ki < kEnd; ki += ${lanes}u) {
    let kOff = (b * P.Sk + ki) * ${key} + hk * P.Dh;
    var s = 0.0;
    for (var d = 0u; d < P.Dh; d++) {
      s = fma(Q[qOff + d], K[kOff + d], s);
    }
    s = s * P.scale;
    if (P.hasBias != 0u) { s += Bias[bBase + ki]; }
    scores[ki] = s;
  }
  workgroupBarrier();
  if (lane == 0u) {
    var mVal = -3.402823e38;
    for (var ki = 0u; ki < kEnd; ki++) {
      mVal = max(mVal, scores[ki]);
    }
    stats.x = mVal;
  }
  ${broadcast('x')}
  for (var ki = lane; ki < kEnd; ki += ${lanes}u) {
    scores[ki] = exp(clamp(scores[ki] - stats.x, -80.0, 0.0));
  }
  workgroupBarrier();
  if (lane == 0u) {
    var sumP = 0.0;
    for (var ki = 0u; ki < kEnd; ki++) {
      sumP += scores[ki];
    }
    stats.y = 1.0 / max(sumP, 1e-20);
  }
  ${broadcast('y')}
  for (var d = lane; d < P.Dh; d += ${lanes}u) {
    var acc = 0.0;
    for (var ki = 0u; ki < kEnd; ki++) {
      let kOff = (b * P.Sk + ki) * ${key} + hk * P.Dh;
      let p = scores[ki] * stats.y;
      acc = fma(p, V[kOff + ${vOff}d], acc);
    }
    O[${oExpr} + d] = acc;
  }
}
`,
  };
}

// Generated only on explicit opt-in. The residual is added after the last
// FMA and is never the bias or the initial accumulator.
export function p90BoltSpecs() {
  return {
    boltLinearRes: scalarLinearSpec(true),
    boltLinearTiledRes: tiledLinearSpec(false, false, false, false, true),
    boltQkvShared: sharedAttentionSpec(false, 'qkv'),
    boltKvShared: sharedAttentionSpec(false, 'kv'),
  };
}

// The pinned 164-frame CTC encoder needs the FP32 order of sharedAttentionSpec.
// Each lane owns one query. A vec4 of scores spans four keys, so FMA chains
// still run in ascending channel order. The same 4 KiB tile stages K then V.
function orderedWavAttention(fields) {
  return `${uniformBlock(fields)}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> O: array<vec4<f32>>;
var<workgroup> tile: array<vec4<f32>, 256>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let qi = wg.x * 64u + lane;
  let live = qi < 164u;
  let h = wg.y * 16u;
  let first = wg.z * 164u;
  let kvBase = first * P.kvRow + h;
  var qr: array<vec4<f32>, 16>;
  if (live) {
    let qBase = (first + qi) * P.qRow + P.qOff + h;
    for (var d = 0u; d < 16u; d++) { qr[d] = Q[qBase + d]; }
  }
  var scores: array<vec4<f32>, 41>;
  var rowMax = -3.402823e38;
  for (var j0 = 0u; j0 < 164u; j0 += 16u) {
    // Transpose groups of four keys once for all 64 queries. The last
    // tile has exactly four keys. All lanes participate in both barriers.
    let keyRow = j0 + (lane / 16u) * 4u;
    if (keyRow < 164u) {
      let off = kvBase + keyRow * P.kvRow + P.kOff + lane % 16u;
      let a = K[off];
      let b = K[off + P.kvRow];
      let c = K[off + 2u * P.kvRow];
      let d = K[off + 3u * P.kvRow];
      tile[4u * lane] = vec4<f32>(a.x, b.x, c.x, d.x);
      tile[4u * lane + 1u] = vec4<f32>(a.y, b.y, c.y, d.y);
      tile[4u * lane + 2u] = vec4<f32>(a.z, b.z, c.z, d.z);
      tile[4u * lane + 3u] = vec4<f32>(a.w, b.w, c.w, d.w);
    }
    workgroupBarrier();
    if (live) {
      for (var j = j0; j < min(j0 + 16u, 164u); j += 4u) {
        var s = vec4<f32>();
        for (var d = 0u; d < 16u; d++) {
          let k = (j - j0) * 16u + d * 4u;
          let qd = qr[d];
          s = fma(qd.xxxx, tile[k], s);
          s = fma(qd.yyyy, tile[k + 1u], s);
          s = fma(qd.zzzz, tile[k + 2u], s);
          s = fma(qd.wwww, tile[k + 3u], s);
        }
        // The layout is shared with the log2 kernel. Here the exact scale
        // is 1/sqrt(64) after the reduction and softmax uses natural exp.
        s *= 0.125;
        scores[j / 4u] = s;
        rowMax = max(max(max(max(rowMax, s.x), s.y), s.z), s.w);
      }
    }
    workgroupBarrier();
  }
  var sumP = 0.0;
  if (live) {
    for (var i = 0u; i < 41u; i++) {
      let e = exp(clamp(scores[i] - vec4<f32>(rowMax), vec4<f32>(-80.0), vec4<f32>(0.0)));
      scores[i] = e;
      sumP += e.x;
      sumP += e.y;
      sumP += e.z;
      sumP += e.w;
    }
  }
  let inv = 1.0 / max(sumP, 1e-20);
  var acc: array<vec4<f32>, 16>;
  for (var j0 = 0u; j0 < 164u; j0 += 16u) {
    for (var l = lane; l < 256u; l += 64u) {
      let vRow = j0 + l / 16u;
      if (vRow < 164u) { tile[l] = V[kvBase + vRow * P.kvRow + P.vOff + l % 16u]; }
    }
    workgroupBarrier();
    if (live) {
      for (var j = j0; j < min(j0 + 16u, 164u); j += 4u) {
        let p = scores[j / 4u] * inv;
        for (var d = 0u; d < 16u; d++) {
          let k = (j - j0) * 16u + d;
          var a = fma(p.xxxx, tile[k], acc[d]);
          a = fma(p.yyyy, tile[k + 16u], a);
          a = fma(p.zzzz, tile[k + 32u], a);
          acc[d] = fma(p.wwww, tile[k + 48u], a);
        }
      }
    }
    workgroupBarrier();
  }
  if (live) {
    let outBase = (first + qi) * P.oRow + h;
    for (var d = 0u; d < 16u; d++) { O[outBase + d] = acc[d]; }
  }
}
`;
}

function encoderAttentionMeta(ast, vit, wav) {
  if (wav) return [12, 164, 'wav_flash', 'attentionWav', 'Wav2Vec2 packed QKV'];
  if (vit) return [12, 197, 'vit', 'attentionVit', 'ViT packed QKV'];
  if (ast) return [12, 1214, 'ast', 'attentionAst', 'AudioSet AST encoder'];
  return [6, 1500, 'whisper', 'attentionWhisper', 'Whisper Tiny encoder'];
}

function encoderShapeOk(Sq, Sk, H, Hkv, Dh, scale, tokens, heads, headDim, expectedScale) {
  return Sq === tokens && Sk === tokens && H === heads && Hkv === heads && Dh === headDim && scale === expectedScale;
}

function encoderMatcher(ast, vit, wav, maxB, tokens, heads, headDim) {
  const expectedScale = 1 / Math.sqrt(headDim);
  return function matches(B, Sq, Sk, H, Hkv, Dh, scale, astInput = false, vitInput = false, wavInput = false) {
    // Whisper submits at most eight rows at a time, including a partial final chunk.
    const modeOk = astInput === ast && vitInput === vit && wavInput === wav;
    const batchOk = Number.isInteger(B) && B >= 1 && B <= maxB;
    return modeOk && batchOk && encoderShapeOk(Sq, Sk, H, Hkv, Dh, scale, tokens, heads, headDim, expectedScale);
  };
}

// ViT and Wav2Vec2 bind one [B,S,3D] projection at three column offsets.
// AST and Whisper use split token-major bindings.
function encoderAttentionSpec(ast, vit, wav) {
  const headDim = 64;
  const [heads, tokens, label, op, description] = encoderAttentionMeta(ast, vit, wav);
  const packed = vit || wav;
  const row = heads * headDim, stride = packed ? 3 * row : row;
  const kernel = flashAttnKernel({ headDim, layout: 'tokens', mask: false, br: 64, bc: 16 });
  const params = flashAttnParams({ S: tokens, Hq: heads, headDim,
    tokens: { qRow: stride, kvRow: stride, oRow: row, qOff: 0, kOff: packed ? row : 0, vOff: packed ? 2 * row : 0 } });
  const { precision, br, bc, mask } = kernel.variant;
  return {
    ...shaderLabel(`p90_attention_${label}_f32`), entryPoint: kernel.entryPoint, op,
    // Keep a distinct trace label even if the same core shader was cached.
    code: `// Plan-90 ${description}\n` + (wav ? orderedWavAttention(kernel.fields) : kernel.code),
    lanes: br, workgroupBytes: wav ? bc * headDim * 4 : faWorkgroupBytes(headDim, precision, bc, mask),
    grid: kernel.dispatch(params), words: new Uint32Array(kernel.pack(params)),
    matches: encoderMatcher(ast, vit, wav, ast || packed ? 32 : 8, tokens, heads, headDim),
  };
}

function checkFlanSixOpt({ shared, sd, flanSix }, encoders) {
  const validLayout = flanSix === 'qkv' || flanSix === 'kv';
  if (shared !== true || !validLayout || encoders > 0 || sd !== false)
    throw new TypeError('Expected a standalone FLAN S6 shared attention layout');
}

function checkSdOpt(shared, sd) {
  if (typeof sd !== 'boolean' || (sd && shared !== true)) throw new TypeError('SD requires shared attention');
}

function validateAttentionOpts(opts) {
  const { shared, whisper, ast, vit, wav, sd, flanSix } = opts;
  const encoders = [whisper, ast, vit, wav].filter(Boolean).length;
  if (flanSix !== undefined) {
    checkFlanSixOpt(opts, encoders);
    return 'flanSix';
  }
  checkSdOpt(shared, sd);
  if (whisper && ast) throw new TypeError('Choose one audio attention variant');
  if (encoders + Number(sd) > 1) throw new TypeError('Choose one encoder attention variant');
  if (!shared) return 'scalar';
  return encoders > 0 ? 'encoder' : 'shared';
}

const attentionScoreBody = (dimVar, indent) => `${indent}let kOff = (b * P.Sk + ki) * Dkv + hk * P.Dh;
${indent}var s: f32 = 0.0;
${indent}for (var ${dimVar}: u32 = 0u; ${dimVar} < P.Dh; ${dimVar} = ${dimVar} + 1u) {
${indent}  s = fma(Q[qOff + ${dimVar}], K[kOff + ${dimVar}], s);
${indent}}
${indent}s = s * P.scale;
${indent}if (P.hasBias != 0u) { s += Bias[bBase + ki]; }`;

export function p90AttentionSpec({
  shared = false, whisper = false, ast = false, vit = false, wav = false, sd = false, flanSix,
} = {}) {
  const mode = validateAttentionOpts({ shared, whisper, ast, vit, wav, sd, flanSix });
  if (mode === 'flanSix') return sharedAttentionSpec(false, flanSix, true);
  if (mode === 'encoder') return encoderAttentionSpec(ast, vit, wav);
  if (mode === 'shared') return sharedAttentionSpec(sd);
  return {
    ...shaderLabel('p90_attention_f32'),
    entryPoint: 'main',
    code: `${ATTENTION_BINDINGS}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let bh = gid.z * nwg.y + gid.y;
  let b = bh / P.H;
  let h = bh % P.H;
  if (b >= P.B) { return; }

  let grp = P.H / P.Hkv;
  let hk = h / grp;
  let D = P.H * P.Dh;
  let Dkv = P.Hkv * P.Dh;
  let strideQ = nwg.x * 64u;
  for (var qi: u32 = gid.x; qi < P.Sq; qi = qi + strideQ) {
    let qOff = (b * P.Sq + qi) * D + h * P.Dh;
    let kEnd = select(P.Sk, min(P.Sk, qi + 1u), P.causal != 0u);
    let bBase = b * P.biasBatchStride + (h * P.Sq + qi) * P.Sk;

    var mVal: f32 = -3.402823e38;
    for (var ki: u32 = 0u; ki < kEnd; ki = ki + 1u) {
${attentionScoreBody('d', '      ')}
      mVal = max(mVal, s);
    }
    var sumP: f32 = 0.0;
    for (var ki: u32 = 0u; ki < kEnd; ki = ki + 1u) {
${attentionScoreBody('d', '      ')}
      sumP += exp(clamp(s - mVal, -80.0, 0.0));
    }
    let inv = 1.0 / max(sumP, 1e-20);
    for (var d: u32 = 0u; d < P.Dh; d = d + 1u) {
      var acc: f32 = 0.0;
      for (var ki: u32 = 0u; ki < kEnd; ki = ki + 1u) {
${attentionScoreBody('dd', '        ')}
        let p = exp(clamp(s - mVal, -80.0, 0.0)) * inv;
        acc = fma(p, V[kOff + d], acc);
      }
      O[qOff + d] = acc;
    }
  }
}
`,
  };
}

export function p90Conv2dNhwcSpec() {
  return conv2dSpec(false);
}

export function p90CnnConv2dSpec() {
  return conv2dSpec(true);
}

function conv2dSpec(affine) {
  return {
    ...shaderLabel(affine ? 'p90_cnn_conv2d_nhwc_f32' : 'p90_conv2d_nhwc_f32'),
    entryPoint: 'main',
    code: `${HELPERS}
struct Params {
  B: u32, H: u32, W: u32, Ci: u32,
  Ho: u32, Wo: u32, Co: u32, kh: u32,
  kw: u32, sh: u32, sw: u32, ph: u32,
  pw: u32, dh: u32, dw: u32, flags: u32, // bits: 0..3 act, 4 hasBias, 5 hasRes, 6 isDw, 7 bnScale, 8 gamma
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wt: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> Res: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${affine ? `@group(0) @binding(6) var<storage, read> BnScale: array<f32>;
@group(0) @binding(7) var<storage, read> Gamma: array<f32>;` : ''}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  let total = P.B * P.Ho * P.Wo * P.Co;
  if (idx >= total) { return; }
  let co = idx % P.Co;
  let tmp = idx / P.Co;
  let ox = tmp % P.Wo;
  let tmp2 = tmp / P.Wo;
  let oy = tmp2 % P.Ho;
  let n = tmp2 / P.Ho;

  var acc: f32 = 0.0;
  ${affine ? `let scaled = (P.flags & 128u) != 0u;` : 'let scaled = false;'}
  if (!scaled && (P.flags & 16u) != 0u) { acc = B[co]; }
  let isDw = (P.flags & 64u) != 0u;
  if (isDw) {
    let wBase = co * P.kh * P.kw;
    for (var ky: u32 = 0u; ky < P.kh; ky = ky + 1u) {
      let iy = i32(oy * P.sh + ky * P.dh) - i32(P.ph);
      if (iy < 0 || iy >= i32(P.H)) { continue; }
      for (var kx: u32 = 0u; kx < P.kw; kx = kx + 1u) {
        let ix = i32(ox * P.sw + kx * P.dw) - i32(P.pw);
        if (ix < 0 || ix >= i32(P.W)) { continue; }
        let xIdx = ((n * P.H + u32(iy)) * P.W + u32(ix)) * P.Ci + co;
        acc = fma(X[xIdx], Wt[wBase + ky * P.kw + kx], acc);
      }
    }
  } else {
    let kSize = P.kh * P.kw * P.Ci;
    let wBase = co * kSize;
    for (var ky: u32 = 0u; ky < P.kh; ky = ky + 1u) {
      let iy = i32(oy * P.sh + ky * P.dh) - i32(P.ph);
      if (iy < 0 || iy >= i32(P.H)) { continue; }
      for (var kx: u32 = 0u; kx < P.kw; kx = kx + 1u) {
        let ix = i32(ox * P.sw + kx * P.dw) - i32(P.pw);
        if (ix < 0 || ix >= i32(P.W)) { continue; }
        let xBase = ((n * P.H + u32(iy)) * P.W + u32(ix)) * P.Ci;
        let tap = (ky * P.kw + kx) * P.Ci;
        for (var ci: u32 = 0u; ci < P.Ci; ci = ci + 1u) {
          acc = fma(X[xBase + ci], Wt[wBase + tap + ci], acc);
        }
      }
    }
  }
  ${affine ? `if (scaled) {
    acc *= BnScale[co];
    if ((P.flags & 16u) != 0u) { acc += B[co]; }
  }
  if ((P.flags & 256u) != 0u) { acc *= Gamma[co]; }` : ''}
  if ((P.flags & 32u) != 0u) { acc += Res[idx]; }
  Y[idx] = p90_act(acc, P.flags & 15u);
}
`,
  };
}

export function p90CnnPoolSpec() {
  return {
    ...shaderLabel('p90_cnn_pool_nhwc_f32'),
    entryPoint: 'main',
    code: `
struct Params {
  total: u32, H: u32, W: u32, C: u32,
  Ho: u32, Wo: u32, kh: u32, kw: u32,
  sh: u32, sw: u32, ph: u32, pw: u32, mode: u32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * nwg.x * 64u + gid.x;
  if (i >= P.total) { return; }
  let c = i % P.C;
  let t = i / P.C;
  let ox = t % P.Wo;
  let oy = (t / P.Wo) % P.Ho;
  let b = t / (P.Wo * P.Ho);
  // Exclude padding from the maximum and from the average divisor.
  let y0 = i32(oy * P.sh) - i32(P.ph);
  let x0 = i32(ox * P.sw) - i32(P.pw);
  let y1 = min(i32(P.H), y0 + i32(P.kh));
  let x1 = min(i32(P.W), x0 + i32(P.kw));
  var acc = 0.0;
  var count = 0u;
  for (var y = max(y0, 0); y < y1; y++) {
    for (var x = max(x0, 0); x < x1; x++) {
      let v = X[((b * P.H + u32(y)) * P.W + u32(x)) * P.C + c];
      if (P.mode == 0u) { acc = select(max(acc, v), v, count == 0u); }
      else { acc += v; }
      count++;
    }
  }
  if (P.mode == 1u) { acc /= f32(count); }
  Y[i] = acc;
}
`,
  };
}

// Reuse the prefetched GEMM tile with [Co, tap, Ci] weights as the
// left operand. Output rows include the batch, leaving NCL storage intact.
function wideWavConvSpec() {
  const { shared, body, workgroupSize, BM, BN, workgroupBytes } = tiledMatmulWGSL({
    T: 'f32', tile: 'large', K: 'width',
    rowA: (m, k) => `read_w(${m}, ${k}, width)`,
    b: { layout: 'kn', vec: (k, n) => `read_x(wg.z, ${k}, ${n}, width)` },
    seed: i => `vec4<f32>(bias${i >> 2}.${'xyzw'[i & 3]})`,
  });
  return {
    ...shaderLabel('p90_conv1d_wav_k23_wide_f32'),
    entryPoint: 'main', tileT: BN, tileCo: BM, workgroupBytes,
    threadsX: workgroupSize[0], threadsY: workgroupSize[1],
    code: `${TILED_CONV_BINDINGS}

${shared}
fn read_w(row: u32, k: u32, width: u32) -> vec4<f32> {
  if (k >= width) { return vec4<f32>(0.0); }
  return Wt[((row & 511u) * width + k) / 4u];
}

fn read_x(batch: u32, k: u32, t: u32, width: u32) -> vec4<f32> {
  if (k >= width || t >= P.To) { return vec4<f32>(0.0); }
  let base = (batch * 512u + (k & 511u)) * P.T + (k >> 9u) + 2u * t;
  if (t + 3u < P.To) {
    return vec4<f32>(X[base], X[base + 2u], X[base + 4u], X[base + 6u]);
  }
  var x = vec4<f32>(X[base], 0.0, 0.0, 0.0);
  if (t + 1u < P.To) { x.y = X[base + 2u]; }
  if (t + 2u < P.To) { x.z = X[base + 4u]; }
  return x;
}

${TILED_CONV_WRITE}

fn st4(row: u32, t: u32, v: vec4<f32>) {
  write_y(row * P.To, t, v);
}

@compute @workgroup_size(${workgroupSize.join(', ')})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let width = P.K * 512u;
  let row0 = wg.z * 512u + wg.y * ${BM}u;
  let col0 = wg.x * ${BN}u;
  var bias0: vec4<f32>;
  var bias1: vec4<f32>;
  if (P.hasBias != 0u) {
    let b = wg.y * ${BM / 4}u + loc.y;
    bias0 = B[b];
    bias1 = B[b + ${workgroupSize[1]}u];
  }
${body}}
`,
  };
}

function tiledConv1dInput(kernel, positional, wavOrder) {
  if (positional) {
    return `
    if (lane < 64u) {
      let ci = wg.y * 48u + kb / 128u;
      let t = i32(t0 + lane + kb % 128u) - 64;
      win[lane] = read_x((wg.z * P.Ci + ci) * P.T, t);
    }`;
  }
  if (wavOrder) {
    return `
    let cidx = kb % P.Ci + lane / 8u;
    let start = i32((t0 + (lane % 8u) * 4u) * 2u + kb / P.Ci);
    let base = (wg.z * P.Ci + cidx) * P.T;
    win[lane] = vec4<f32>(read_x(base, start), read_x(base, start + 2),
                          read_x(base, start + 4), read_x(base, start + 6));`;
  }
  return `
    if (lane < 64u) {
      let ic = lane / 8u;
      let q = lane % 8u;
      let base = (wg.z * P.Ci + kb / ${kernel}u + ic) * P.T;
      let start = i32((t0 + q * 4u) * 2u);
      let v0 = read_x(base, start);
      let v1 = read_x(base, start + 1);
      let v2 = read_x(base, start + 2);
      let v3 = read_x(base, start + 3);
      let v4 = read_x(base, start + 4);
      let v5 = read_x(base, start + 5);
      let v6 = read_x(base, start + 6);
      let v7 = read_x(base, start + 7);
      let dst = ic * ${8 * kernel}u + q;
      win[dst] = vec4<f32>(v0, v2, v4, v6);
      win[dst + 8u] = vec4<f32>(v1, v3, v5, v7);
      ${kernel === 3 ? 'win[dst + 16u] = vec4<f32>(v2, v4, v6, read_x(base, start + 8));' : ''}
    }`;
}

function tiledConv1dMeta(kernel, wavOrder) {
  const positional = kernel === 128;
  const channels = positional ? 48 : 64;
  const reduction = positional ? 32 : wavOrder ? 16 : 8 * kernel;
  const biasLast = positional && wavOrder;
  const wavVariant = positional ? 'wav_k128_bias_last' : 'wav_k23';
  const name = `p90_conv1d_${wavOrder ? wavVariant : 'tiled_k' + kernel}_f32`;
  const workgroupBytes = 4 * (channels * reduction + (positional ? 64 : 32 * reduction));
  return { positional, channels, reduction, biasLast, name, workgroupBytes };
}

// Wav2Vec2 NCL convolutions. Each lane accumulates four channels at
// four successive output times. Stage the input windows directly from X,
// without materializing im2col. The Wav2Vec2 option reads the checkpoint's
// [out, tap, in] weights directly and reduces 16 channels at one tap.
function tiledConv1dSpec(kernel, wavOrder) {
  if (![2, 3, 128].includes(kernel)) throw new RangeError('Unsupported temporal convolution tile');
  const { positional, channels, reduction, biasLast, name, workgroupBytes } = tiledConv1dMeta(kernel, wavOrder);
  const initial = component => biasLast ? '0.0' : 'bias.' + component;
  const after = component => biasLast ? ' + vec4<f32>(bias.' + component + ')' : '';
  const n4 = channels / 4, k4 = reduction / 4;
  const sharedInput = positional
    ? 'var<workgroup> win: array<f32, 64>;'
    : `var<workgroup> win: array<vec4<f32>, ${8 * reduction}>;`;
  const loadInput = tiledConv1dInput(kernel, positional, wavOrder);
  const readInput = positional ? `
      let t = loc.x * 4u + r;
      let x = vec4<f32>(win[t], win[t + 1u], win[t + 2u], win[t + 3u]);` : `
      let x = win[r * 8u + loc.x];`;
  return {
    ...shaderLabel(name),
    entryPoint: 'main',
    tileT: 32, tileCo: channels, workgroupBytes,
    code: `${TILED_CONV_BINDINGS}

${sharedInput}
var<workgroup> weights: array<vec4<f32>, ${n4 * reduction}>;

fn read_x(base: u32, t: i32) -> f32 {
  if (t < 0 || t >= i32(P.T)) { return 0.0; }
  return X[base + u32(t)];
}

${TILED_CONV_WRITE}

@compute @workgroup_size(8, ${n4}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let t0 = wg.x * 32u;
  let c0 = wg.y * ${channels}u;
  let co = c0 + loc.y * 4u;
  let width = P.Ci / P.groups * P.K;
  var bias = vec4<f32>(0.0);
  if (P.hasBias != 0u) { bias = B[co / 4u]; }
  var acc0 = vec4<f32>(${initial('x')});
  var acc1 = vec4<f32>(${initial('y')});
  var acc2 = vec4<f32>(${initial('z')});
  var acc3 = vec4<f32>(${initial('w')});
  for (var kb = 0u; kb < width; kb += ${reduction}u) {${loadInput}
    if (lane < ${n4 * k4}u) {
      let channel = lane / ${k4}u;
      let step = lane % ${k4}u;
      let stride = width / 4u;
      let src = (c0 + channel * 4u) * stride + kb / 4u + step;
      let a = Wt[src];
      let b = Wt[src + stride];
      let c = Wt[src + 2u * stride];
      let d = Wt[src + 3u * stride];
      let dst = step * ${channels}u + channel;
      weights[dst] = vec4<f32>(a.x, b.x, c.x, d.x);
      weights[dst + ${n4}u] = vec4<f32>(a.y, b.y, c.y, d.y);
      weights[dst + ${2 * n4}u] = vec4<f32>(a.z, b.z, c.z, d.z);
      weights[dst + ${3 * n4}u] = vec4<f32>(a.w, b.w, c.w, d.w);
    }
    workgroupBarrier();
    for (var r = 0u; r < ${reduction}u; r++) {${readInput}
      let w = weights[r * ${n4}u + loc.y];
      acc0 = fma(x, vec4<f32>(w.x), acc0);
      acc1 = fma(x, vec4<f32>(w.y), acc1);
      acc2 = fma(x, vec4<f32>(w.z), acc2);
      acc3 = fma(x, vec4<f32>(w.w), acc3);
    }
    workgroupBarrier();
  }
  let t = t0 + loc.x * 4u;
  let base = (wg.z * P.Co + co) * P.To;
  write_y(base, t, acc0${after('x')});
  write_y(base + P.To, t, acc1${after('y')});
  write_y(base + 2u * P.To, t, acc2${after('z')});
  write_y(base + 3u * P.To, t, acc3${after('w')});
}
`,
  };
}

export function p90Conv1dNclSpec({ tiled, wavOrder = false, wavK23 = false } = {}) {
  if (typeof wavK23 !== 'boolean' || (wavK23 && (wavOrder !== true || (tiled !== 2 && tiled !== 3))))
    throw new TypeError('Wide K2/K3 requires tap-major Wav weights and a 2- or 3-tap tile');
  if (wavK23) return wideWavConvSpec();
  if (tiled !== undefined) return tiledConv1dSpec(tiled, wavOrder);
  return {
    ...shaderLabel('p90_conv1d_ncl_f32'),
    entryPoint: 'main',
    code: `${HELPERS}
${CONV1D_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wt: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  let total = P.B * P.Co * P.To;
  if (idx >= total) { return; }
  let ot = idx % P.To;
  let tmp = idx / P.To;
  let co = tmp % P.Co;
  let n = tmp / P.Co;
  let ciG = P.Ci / P.groups;
  let coG = P.Co / P.groups;
  let g = co / coG;

  var acc: f32 = 0.0;
  if (P.hasBias != 0u) { acc = B[co]; }
  for (var ic: u32 = 0u; ic < ciG; ic = ic + 1u) {
    let ci = g * ciG + ic;
    let xBase = (n * P.Ci + ci) * P.T;
    let wBase = (co * ciG + ic) * P.K;
    for (var k: u32 = 0u; k < P.K; k = k + 1u) {
      let it = i32(ot * P.stride + k * P.dil) - i32(P.pad);
      if (it >= 0 && it < i32(P.T)) {
        acc = fma(X[xBase + u32(it)], Wt[wBase + k], acc);
      }
    }
  }
  Y[idx] = p90_act(acc, P.act);
}
`,
  };
}

export function p90ElemSpec() {
  return {
    ...shaderLabel('p90_elem_f32'),
    entryPoint: 'main',
    code: `${HELPERS}
// Universal GPU elementwise/fusion kernel:
//   op=0: Y[i] = p90_act(A[i], p0)
//   op=1: Y[i] = A[i] + alpha * B[i]
//   op=2: Y[i] = A[i] + B[i] * C[i % D]  (LayerScale residual)
//   op=3: SwiGLU  A[M, 2N] -> Y[M, N]
//   op=4: GeGLU_tanh A[M, 2N] -> Y[M, N]  (gelu_tanh(first) * second)
//   op=5: GEGLU_exact A[M, 2N] -> Y[M, N] (first * gelu_exact(second))
//   op=6: GLU A[M, 2N] -> Y[M, N] (first * sigmoid(second))
//   op=7: AdaLN-Zero mod: Y[b,s,d] = A[b,s,d] * (1 + B[b*stride + scOff + d]) + B[b*stride + shOff + d]
//   op=8: AdaLN-Zero gate add: Y[b,s,d] = A[b,s,d] + C[b,s,d] * B[b*stride + gOff + d]
//   op=9: Broadcast add over spatial: Y[b,sp,c] = A[b,sp,c] + B[b*C + c]
//   op=10: Broadcast mul over spatial: Y[b,sp,c] = A[b,sp,c] * B[b*C + c]
//   op=11: Transpose [B, C, T] <-> [B, T, C] (p0=B, p1=d1, p2=d2)
struct Params {
  total: u32, op: u32, p0: u32, p1: u32,
  p2: u32, p3: u32, p4: u32, alpha: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> C: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 64u) + gid.x;
  if (i >= P.total) { return; }
  switch (P.op) {
    case 0u: { Y[i] = p90_act(A[i], P.p0); }
    case 1u: { Y[i] = A[i] + P.alpha * B[i]; }
    case 2u: { Y[i] = A[i] + B[i] * C[i % P.p0]; }
    case 3u: {
      let m = i / P.p0; let n = i % P.p0;
      Y[i] = p90_silu(A[m * 2u * P.p0 + n]) * A[m * 2u * P.p0 + P.p0 + n];
    }
    case 4u: {
      let m = i / P.p0; let n = i % P.p0;
      Y[i] = p90_gelu_tanh(A[m * 2u * P.p0 + n]) * A[m * 2u * P.p0 + P.p0 + n];
    }
    case 5u: {
      let m = i / P.p0; let n = i % P.p0;
      Y[i] = A[m * 2u * P.p0 + n] * p90_gelu(A[m * 2u * P.p0 + P.p0 + n]);
    }
    case 6u: {
      let m = i / P.p0; let n = i % P.p0;
      Y[i] = A[m * 2u * P.p0 + n] * p90_sigmoid(A[m * 2u * P.p0 + P.p0 + n]);
    }
    case 7u: {
      let D = P.p0; let S = P.p1; let stride = P.p2; let shOff = P.p3; let scOff = P.p4;
      let d = i % D; let bs = i / D; let b = bs / S;
      Y[i] = A[i] * (1.0 + B[b * stride + scOff + d]) + B[b * stride + shOff + d];
    }
    case 8u: {
      let D = P.p0; let S = P.p1; let stride = P.p2; let gOff = P.p3;
      let d = i % D; let bs = i / D; let b = bs / S;
      Y[i] = A[i] + C[i] * B[b * stride + gOff + d];
    }
    case 9u: {
      let sp = P.p0; let Ch = P.p1;
      let c = i % Ch; let b = (i / Ch) / sp;
      Y[i] = A[i] + B[b * Ch + c];
    }
    case 10u: {
      let sp = P.p0; let Ch = P.p1;
      let c = i % Ch; let b = (i / Ch) / sp;
      Y[i] = A[i] * B[b * Ch + c];
    }
    case 11u: {
      let d1 = P.p0; let d2 = P.p1; // src [B, d1, d2] -> dst [B, d2, d1]
      let j = i % d1; let tmp = i / d1; let k = tmp % d2; let b = tmp / d2;
      Y[i] = A[(b * d1 + j) * d2 + k];
    }
    default: { Y[i] = A[i]; }
  }
}
`,
  };
}

export function p90RopeSpec() {
  return {
    ...shaderLabel('p90_rope_f32'),
    entryPoint: 'main',
    code: `
// Mode 0: 1D half-split RoPE (TimesFM/LLM-TTS/Voxtral)
// Mode 1: DINOv3 2D RoPE (half-split tiled cos/sin on patches >= nPref)
// Mode 2: SAM2 interleaved 2D RoPE (x on 0..Dh/2, y on Dh/2..Dh)
// Mode 3: TRELLIS 3D RoPE (interleaved from Coords [B, S, 3])
struct Params {
  B: u32, S: u32, H: u32, Dh: u32,
  mode: u32, p0: u32, p1: u32, theta: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Aux: array<f32>; // coords for mode 3
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  let D = P.H * P.Dh;
  let total = P.B * P.S * D;
  if (idx >= total) { return; }
  let d = idx % P.Dh;
  let tmp = idx / P.Dh;
  let h = tmp % P.H;
  let bs = tmp / P.H;
  let s = bs % P.S;
  let b = bs / P.S;
  let base = bs * D + h * P.Dh;

  if (P.mode == 0u) {
    let half = P.Dh >> 1u;
    let i = d % half;
    let pos = f32(P.p0 + s);
    let ang = pos / pow(P.theta, f32(2u * i) / f32(P.Dh));
    let cc = cos(ang); let sn = sin(ang);
    let x0 = X[base + i]; let x1 = X[base + half + i];
    Y[idx] = select(x1 * cc + x0 * sn, x0 * cc - x1 * sn, d < half);
  } else if (P.mode == 1u) {
    // DINOv3: p0 = nPref, p1 = Wp, Hp = (S - nPref) / Wp
    if (s < P.p0) { Y[idx] = X[idx]; return; }
    let pIdx = s - P.p0;
    let Wp = P.p1;
    let Hp = (P.S - P.p0) / Wp;
    let py = pIdx / Wp; let px = pIdx % Wp;
    let half = P.Dh >> 1u; let qtr = P.Dh >> 2u;
    let i = d % half;
    let isX = i >= qtr;
    let qi = i % qtr;
    let coord = select(2.0 * (f32(py) + 0.5) / f32(Hp) - 1.0, 2.0 * (f32(px) + 0.5) / f32(Wp) - 1.0, isX);
    let ang = 6.283185307179586 * coord / pow(P.theta, f32(4u * qi) / f32(P.Dh));
    let cc = cos(ang); let sn = sin(ang);
    let x0 = X[base + i]; let x1 = X[base + half + i];
    Y[idx] = select(x1 * cc + x0 * sn, x0 * cc - x1 * sn, d < half);
  } else if (P.mode == 2u) {
    // SAM2 interleaved 2D RoPE: p0 = Wsp
    let Wsp = P.p0;
    let py = s / Wsp; let px = s % Wsp;
    let half = P.Dh >> 1u;
    let isY = d >= half;
    let ld = d % half;
    let pair = ld >> 1u;
    let isOdd = (ld & 1u) == 1u;
    let coord = select(f32(px), f32(py), isY);
    let ang = coord / pow(P.theta, f32(2u * pair) / f32(half));
    let cc = cos(ang); let sn = sin(ang);
    let pBase = base + select(0u, half, isY) + 2u * pair;
    let v0 = X[pBase]; let v1 = X[pBase + 1u];
    Y[idx] = select(v0 * cc - v1 * sn, v0 * sn + v1 * cc, isOdd);
  } else {
    // TRELLIS 3D RoPE: 3 axes of 2*rp dims each
    let rp = P.Dh / 6u;
    let span = 2u * rp;
    let axis = d / span;
    if (axis >= 3u) { Y[idx] = X[idx]; return; }
    let ld = d - axis * span;
    let pair = ld >> 1u;
    let isOdd = (ld & 1u) == 1u;
    let coord = Aux[bs * 3u + axis];
    let ang = coord / pow(P.theta, f32(2u * pair) / f32(span));
    let cc = cos(ang); let sn = sin(ang);
    let pBase = base + axis * span + 2u * pair;
    let v0 = X[pBase]; let v1 = X[pBase + 1u];
    Y[idx] = select(v0 * cc - v1 * sn, v1 * cc + v0 * sn, isOdd);
  }
}
`,
  };
}

export function p90MsDeformSpec() {
  return {
    ...shaderLabel('p90_ms_deform_attn_f32'),
    entryPoint: 'main',
    code: `
struct Params {
  B: u32, Q: u32, S: u32, H: u32,
  Dh: u32, Lvl: u32, P: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> Pr: Params;
@group(0) @binding(1) var<storage, read> Val: array<f32>;
@group(0) @binding(2) var<storage, read> RefPts: array<f32>;
@group(0) @binding(3) var<storage, read> Offs: array<f32>;
@group(0) @binding(4) var<storage, read> Aw: array<f32>;
@group(0) @binding(5) var<storage, read> LvlMeta: array<u32>; // [Hl, Wl, start] * Lvl
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  let D = Pr.H * Pr.Dh;
  if (idx >= Pr.B * Pr.Q * D) { return; }
  let d = idx % Pr.Dh;
  let tmp = idx / Pr.Dh;
  let h = tmp % Pr.H;
  let mq = tmp / Pr.H;
  let b = mq / Pr.Q;
  let lpCnt = Pr.Lvl * Pr.P;
  let nAw = Pr.H * lpCnt;
  let nOff = nAw * 2u;
  let awBase = mq * nAw + h * lpCnt;

  var mx: f32 = -3.402823e38;
  for (var i: u32 = 0u; i < lpCnt; i = i + 1u) { mx = max(mx, Aw[awBase + i]); }
  var sm: f32 = 0.0;
  for (var i: u32 = 0u; i < lpCnt; i = i + 1u) { sm += exp(clamp(Aw[awBase + i] - mx, -80.0, 0.0)); }
  let invSm = 1.0 / max(sm, 1e-20);

  var acc: f32 = 0.0;
  for (var lv: u32 = 0u; lv < Pr.Lvl; lv = lv + 1u) {
    let Hl = LvlMeta[lv * 3u];
    let Wl = LvlMeta[lv * 3u + 1u];
    let st = LvlMeta[lv * 3u + 2u];
    let rx = RefPts[(mq * Pr.Lvl + lv) * 2u];
    let ry = RefPts[(mq * Pr.Lvl + lv) * 2u + 1u];
    for (var pt: u32 = 0u; pt < Pr.P; pt = pt + 1u) {
      let li = lv * Pr.P + pt;
      let wt = exp(clamp(Aw[awBase + li] - mx, -80.0, 0.0)) * invSm;
      let ox = Offs[mq * nOff + (h * lpCnt + li) * 2u];
      let oy = Offs[mq * nOff + (h * lpCnt + li) * 2u + 1u];
      let sx = (rx + ox / f32(Wl)) * f32(Wl) - 0.5;
      let sy = (ry + oy / f32(Hl)) * f32(Hl) - 0.5;
      let x0 = i32(floor(sx)); let y0 = i32(floor(sy));
      let lx = sx - f32(x0); let ly = sy - f32(y0);
      let base = b * Pr.S + st;
      let w00 = (1.0 - lx) * (1.0 - ly); let w01 = lx * (1.0 - ly);
      let w10 = (1.0 - lx) * ly; let w11 = lx * ly;
      var sv: f32 = 0.0;
      if (y0 >= 0 && y0 < i32(Hl) && x0 >= 0 && x0 < i32(Wl)) {
        sv += w00 * Val[(base + u32(y0) * Wl + u32(x0)) * D + h * Pr.Dh + d];
      }
      if (y0 >= 0 && y0 < i32(Hl) && (x0 + 1) >= 0 && (x0 + 1) < i32(Wl)) {
        sv += w01 * Val[(base + u32(y0) * Wl + u32(x0 + 1)) * D + h * Pr.Dh + d];
      }
      if ((y0 + 1) >= 0 && (y0 + 1) < i32(Hl) && x0 >= 0 && x0 < i32(Wl)) {
        sv += w10 * Val[(base + u32(y0 + 1) * Wl + u32(x0)) * D + h * Pr.Dh + d];
      }
      if ((y0 + 1) >= 0 && (y0 + 1) < i32(Hl) && (x0 + 1) >= 0 && (x0 + 1) < i32(Wl)) {
        sv += w11 * Val[(base + u32(y0 + 1) * Wl + u32(x0 + 1)) * D + h * Pr.Dh + d];
      }
      acc = fma(wt, sv, acc);
    }
  }
  Out[idx] = acc;
}
`,
  };
}

export function p90IstftSpec() {
  return {
    ...shaderLabel('p90_istft_f32'),
    entryPoint: 'main',
    code: `
struct Params {
  B: u32, T: u32, nFft: u32, hop: u32,
  audioLen: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> Spec: array<f32>;
@group(0) @binding(2) var<storage, read> Win: array<f32>;
@group(0) @binding(3) var<storage, read_write> Audio: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  if (idx >= P.B * P.audioLen) { return; }
  let b = idx / P.audioLen;
  let pos = idx % P.audioLen + (P.nFft >> 1u);
  let nFreq = (P.nFft >> 1u) + 1u;
  let invN = 1.0 / f32(P.nFft);
  let twoPiOverN = 6.283185307179586 * invN;

  var yAcc: f32 = 0.0;
  var eAcc: f32 = 0.0;
  let tMin = select(0u, (pos - P.nFft + P.hop) / P.hop, pos >= P.nFft);
  let tMax = min(P.T, pos / P.hop + 1u);
  for (var t: u32 = tMin; t < tMax; t = t + 1u) {
    let n = pos - t * P.hop;
    if (n >= P.nFft) { continue; }
    let sBase = (b * P.T + t) * (2u * nFreq);
    var sample: f32 = 0.0;
    for (var k: u32 = 0u; k < nFreq; k = k + 1u) {
      let mag = min(exp(Spec[sBase + k]), 100.0);
      let ph = Spec[sBase + nFreq + k];
      let ang = twoPiOverN * f32(k * n) + ph;
      let mult = select(2.0, 1.0, k == 0u || k == nFreq - 1u);
      sample += mult * mag * cos(ang);
    }
    let w = Win[n];
    yAcc += (sample * invN) * w;
    eAcc += w * w;
  }
  Audio[idx] = yAcc / max(eAcc, 1e-8);
}
`,
  };
}

export function p90SpatialMiscSpec() {
  return {
    ...shaderLabel('p90_spatial_misc_f32'),
    entryPoint: 'main',
    code: `
// Utility GPU layout/pooling/concat/windowing kernel so 100% of tensors stay GPU-resident!
//   op=0: splitQKV [M, D+2*Dkv] -> slice [M, outD] starting at colOff
//   op=1: GAP [B, sp, C] -> [B, C]
//   op=2: MaxPool2x2 [B, H, W, C] -> [B, H/2, W/2, C]
//   op=3: NearestUpsample2x [B, H, W, C] -> [B, 2H, 2W, C]
//   op=4: Concat2 last dim [M, C0] + [M, C1] -> [M, C0+C1]
//   op=5: Swin cyclic-roll + window partition [B, H, W, D] -> [B*nwy*nwx, ws*ws, D]
//   op=6: Swin unwindow + reverse cyclic-roll + residual add [B*nwy*nwx, ws*ws, D] + Res -> [B, H, W, D]
//   op=7: Swin patch merge 2x2 [B, H, W, D] -> [B, H/2, W/2, 4*D]
//   op=8: Gather rows by i32 index table / embed add (not needed if uploaded, see op=9)
//   op=9: Copy / slice subrange Y[i] = A[p0 + i]
struct Params {
  total: u32, op: u32, p0: u32, p1: u32,
  p2: u32, p3: u32, p4: u32, p5: u32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 64u) + gid.x;
  if (i >= P.total) { return; }
  switch (P.op) {
    case 0u: {
      // p0=strideIn, p1=colOff, p2=outD
      let m = i / P.p2; let c = i % P.p2;
      Y[i] = A[m * P.p0 + P.p1 + c];
    }
    case 1u: {
      // GAP: p0=sp, p1=C
      let b = i / P.p1; let c = i % P.p1;
      var sm: f32 = 0.0;
      for (var s: u32 = 0u; s < P.p0; s = s + 1u) { sm += A[(b * P.p0 + s) * P.p1 + c]; }
      Y[i] = sm / f32(P.p0);
    }
    case 2u: {
      // MaxPool2x2: p0=H, p1=W, p2=C
      let Hn = P.p0 >> 1u; let Wn = P.p1 >> 1u; let C = P.p2;
      let c = i % C; let t = i / C; let ox = t % Wn; let t2 = t / Wn; let oy = t2 % Hn; let b = t2 / Hn;
      var mx: f32 = -3.402823e38;
      for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
        for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
          mx = max(mx, A[((b * P.p0 + oy * 2u + dy) * P.p1 + ox * 2u + dx) * C + c]);
        }
      }
      Y[i] = mx;
    }
    case 3u: {
      // NearestUpsample2x: p0=H, p1=W, p2=C
      let Ho = P.p0 * 2u; let Wo = P.p1 * 2u; let C = P.p2;
      let c = i % C; let t = i / C; let ox = t % Wo; let t2 = t / Wo; let oy = t2 % Ho; let b = t2 / Ho;
      Y[i] = A[((b * P.p0 + (oy >> 1u)) * P.p1 + (ox >> 1u)) * C + c];
    }
    case 4u: {
      // Concat2: p0=C0, p1=C1
      let C = P.p0 + P.p1;
      let m = i / C; let c = i % C;
      if (c < P.p0) { Y[i] = A[m * P.p0 + c]; }
      else { Y[i] = B[m * P.p1 + (c - P.p0)]; }
    }
    case 5u: {
      // Swin roll + window partition: p0=H, p1=W, p2=D, p3=ws, p4=shift
      let H = P.p0; let W = P.p1; let D = P.p2; let ws = P.p3; let sh = P.p4;
      let wSq = ws * ws; let nwy = H / ws; let nwx = W / ws;
      let d = i % D; let t = i / D; let p = t % wSq; let wb = t / wSq;
      let y = p / ws; let x = p % ws;
      let wx = wb % nwx; let t2 = wb / nwx; let wy = t2 % nwy; let b = t2 / nwy;
      let sy = (wy * ws + y + sh) % H; let sx = (wx * ws + x + sh) % W;
      Y[i] = A[((b * H + sy) * W + sx) * D + d];
    }
    case 6u: {
      // Swin unwindow + reverse roll + residual add (A=winOut, B=res): p0=H, p1=W, p2=D, p3=ws, p4=shift
      let H = P.p0; let W = P.p1; let D = P.p2; let ws = P.p3; let sh = P.p4;
      let wSq = ws * ws; let nwy = H / ws; let nwx = W / ws;
      let d = i % D; let t = i / D; let sx = t % W; let t2 = t / W; let sy = t2 % H; let b = t2 / H;
      let ry = (sy + H - sh) % H; let rx = (sx + W - sh) % W;
      let wy = ry / ws; let y = ry % ws; let wx = rx / ws; let x = rx % ws;
      let wb = (b * nwy + wy) * nwx + wx;
      Y[i] = B[i] + A[(wb * wSq + y * ws + x) * D + d];
    }
    case 7u: {
      // Swin patch merge 2x2: p0=H, p1=W, p2=D
      let H = P.p0; let W = P.p1; let D = P.p2;
      let Hn = H >> 1u; let Wn = W >> 1u; let D4 = 4u * D;
      let c4 = i % D4; let t = i / D4; let ox = t % Wn; let t2 = t / Wn; let oy = t2 % Hn; let b = t2 / Hn;
      let q = c4 / D; let d = c4 % D;
      let dy = q & 1u; let dx = q >> 1u; // matches p00, p10, p01, p11 order!
      Y[i] = A[((b * H + 2u * oy + dy) * W + 2u * ox + dx) * D + d];
    }
    case 9u: {
      Y[i] = A[P.p0 + i];
    }
    case 10u: {
      // ECAPA ASP: A=h [B, T, C], B=attnLogits [B, T, C] -> Y [B, 2*C] (p0=T, p1=C)
      let T = P.p0; let C = P.p1;
      let isStd = (i % (2u * C)) >= C;
      let c = i % C;
      let b = i / (2u * C);
      var mx: f32 = -3.402823e38;
      for (var t: u32 = 0u; t < T; t = t + 1u) { mx = max(mx, B[(b * T + t) * C + c]); }
      var sm: f32 = 0.0;
      for (var t: u32 = 0u; t < T; t = t + 1u) { sm += exp(clamp(B[(b * T + t) * C + c] - mx, -80.0, 0.0)); }
      let inv = 1.0 / max(sm, 1e-20);
      var mn: f32 = 0.0; var sq: f32 = 0.0;
      for (var t: u32 = 0u; t < T; t = t + 1u) {
        let w = exp(clamp(B[(b * T + t) * C + c] - mx, -80.0, 0.0)) * inv;
        let hv = A[(b * T + t) * C + c];
        mn += w * hv;
        sq += w * hv * hv;
      }
      Y[i] = select(mn, sqrt(max(sq - mn * mn, 1e-12)), isStd);
    }
    case 11u: {
      // Gather token p1 from [B, S, D] -> [B, D] (p0=S, p1=tokIdx, p2=D)
      let d = i % P.p2; let b = i / P.p2;
      Y[i] = A[(b * P.p0 + P.p1) * P.p2 + d];
    }
    default: { Y[i] = A[i]; }
  }
}
`,
  };
}

export const PLAN90_WGSL_SPECS = Object.freeze({
  linear: p90LinearSpec,
  norm: p90NormSpec,
  groupNorm: p90GroupNormSpec,
  attention: p90AttentionSpec,
  conv2d: p90Conv2dNhwcSpec,
  cnnPool: p90CnnPoolSpec,
  cnnConv2d: p90CnnConv2dSpec,
  conv1d: p90Conv1dNclSpec,
  elem: p90ElemSpec,
  rope: p90RopeSpec,
  msDeform: p90MsDeformSpec,
  istft: p90IstftSpec,
  spatial: p90SpatialMiscSpec,
});
