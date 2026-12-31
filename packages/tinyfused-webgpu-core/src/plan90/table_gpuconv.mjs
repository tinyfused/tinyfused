// SPDX-License-Identifier: MIT
import { tiledMatmulWGSL } from '../wgsl/matmul_core.mjs';
import { TABLE_PRODUCTS, tableWinograd } from './table_gpu_winograd.mjs';

const BACKBONE = 'model.backbone.conv_encoder.model.';

function read(get, name, shape) {
  const x = get(name, shape);
  const n = shape.reduce((a, b) => a * b, 1);
  if (!(x instanceof Float32Array) || x.length !== n) throw Error('Invalid Table parameter ' + name);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(x[i])) throw Error('Nonfinite Table parameter ' + name);
  }
  return x;
}

// Preserve the frozen BN affine after accumulation. In particular its
// shift belongs before the residual add and before the block's final ReLU.
function affine(get, name, n) {
  const param = suffix => read(get, BACKBONE + name + '.' + suffix, [n]);
  const gamma = param('weight'), beta = param('bias');
  const mean = param('running_mean'), variance = param('running_var');
  const values = new Float32Array(2 * n);
  const f = Math.fround;
  for (let i = 0; i < n; i++) {
    if (variance[i] < 0) throw Error('Negative Table running variance');
    const inv = f(1 / Math.sqrt(f(variance[i] + f(1e-5))));
    values[i] = gamma[i] * inv;
    values[n + i] = beta[i] - f(mean[i] * values[i]);
    if (!Number.isFinite(values[i]) || !Number.isFinite(values[n + i])) throw Error('Invalid Table affine');
  }
  return values;
}

function pack(w, kernel, ci, co) {
  if (kernel === 1) return w;
  if (kernel === 7) {
    // Preserve CHW tap order for the RGB input, zero extend K to 10 tiles.
    const padded = new Float32Array(co * 160);
    for (let j = 0; j < co; j++) padded.set(w.subarray(j * 147, j * 147 + 147), j * 160);
    return padded;
  }
  // OIHW -> OHWI for contiguous four-channel gathers from NHWC states.
  const out = new Float32Array(w.length);
  for (let j = 0; j < co; j++) for (let tap = 0; tap < 9; tap++) {
    const src = j * ci * 9 + tap, dst = (j * 9 + tap) * ci;
    for (let i = 0; i < ci; i++) out[dst + i] = w[src + i * 9];
  }
  return out;
}

// The CHW 7x7 stride-2 stem is the only layer with an uneven input channel
// count. Padding coordinates wrap to high unsigned values at top and left.
const rgb = `
fn tableSample(p: vec3u, k: u32) -> f32 {
  if (k >= 147u) { return 0.0; }
  let x = p.x + k % 7u - 3u;
  let y = p.y + (k % 49u) / 7u - 3u;
  if (x >= 618u || y >= 800u) { return 0.0; }
  return X[((k / 49u) * 800u + y) * 618u + x];
}
fn tableLoad(p: vec3u, k: u32) -> vec4f {
  if (p.z >= 123600u || k >= 160u) { return vec4f(); }
  return vec4f(tableSample(p, k), tableSample(p, k + 1u),
               tableSample(p, k + 2u), tableSample(p, k + 3u));
}`;

function spatial(h, w, ci, kernel, rows) {
  const pad = kernel >> 1;
  return `
fn tableLoad(p: vec3u, k: u32) -> vec4f {
  if (p.z >= ${rows}u || k >= ${kernel * kernel * ci}u) { return vec4f(); }
  let tap = k / ${ci}u;
  let x = p.x + tap % ${kernel}u - ${pad}u;
  let y = p.y + tap / ${kernel}u - ${pad}u;
  if (x >= ${w}u || y >= ${h}u) { return vec4f(); }
  return X[((y * ${w}u + x) * ${ci}u + k % ${ci}u) / 4u];
}`;
}

// An implicit GEMM tile never materializes the overlapping image patches.
// Only rows can be partial. Every output width in channels is a multiple
// of 64. Both loaders guard the prefetch after the final reduction tile.
function convolution(g, get, name, bn, src, dest, h, w, ci, co, kernel, stride, residual = null, work = null) {
  const wo = Math.ceil(w / stride), rows = Math.ceil(h / stride) * wo;
  const filter = read(get, BACKBONE + name + '.weight', [co, ci, kernel, kernel]);
  const params = affine(get, bn, co);
  if (work && kernel === 3 && stride === 1 && ci === co)
    return tableWinograd(g, work.V, work.M, src, dest, filter, params, residual, h, w, ci);
  const weights = pack(filter, kernel, ci, co);
  const width = weights.length / co;
  const {shared, body, workgroupSize, BM, BN} = tiledMatmulWGSL({
    T: 'f32', tile: 'large', K: width + 'u',
    rowSetup: row => `tableOrigin(${row})`,
    rowA: (p, k) => `tableLoad(${p}, ${k})`,
    b: {layout:'nk', row: (n, k) => `tableWeight(${n}, ${k})`},
  });
  const bufs = [src, g.alloc(weights.length, weights), g.alloc(params.length, params)];
  if (residual) bufs.push(residual);
  const code = `
@group(0) @binding(0) var<storage, read> X: array<${kernel === 7 ? 'f32' : 'vec4f'}>;
@group(0) @binding(1) var<storage, read> W: array<vec4f>;
@group(0) @binding(2) var<storage, read> Aff: array<vec4f>;
${residual ? '@group(0) @binding(3) var<storage, read> Res: array<vec4f>;' : ''}
@group(0) @binding(${bufs.length}) var<storage, read_write> Y: array<vec4f>;
${shared}
fn tableOrigin(row: u32) -> vec3u {
  return vec3u((row % ${wo}u) * ${stride}u, (row / ${wo}u) * ${stride}u, row);
}
${kernel === 7 ? rgb : spatial(h, w, ci, kernel, rows)}
fn tableWeight(col: u32, k: u32) -> vec4f {
  if (k >= ${width}u) { return vec4f(); }
  return W[(col * ${width}u + k) / 4u];
}
fn st4(row: u32, col: u32, v: vec4f) {
  if (row >= ${rows}u) { return; }
  let j = col / 4u;
  let idx = row * ${co / 4}u + j;
  let z = v * Aff[j] + Aff[${co / 4}u + j];
  ${residual ? 'let combined = z + Res[idx];' : ''}
  Y[idx] = ${kernel === 1 ? 'z' : residual ? 'max(combined, vec4f())' : 'max(z, vec4f())'};
}
@compute @workgroup_size(${workgroupSize.join(', ')})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) loc: vec3u,
        @builtin(local_invocation_index) lid: u32) {
  let row0 = wg.y * ${BM}u;
  let col0 = wg.x * ${BN}u;
${body}}`;
  g.shader(code, [...bufs, dest], [co / BN, Math.ceil(rows / BM), 1]);
}

/** One normalized 3x800x618 CHW page to 500x256 NHWC tokens. */
export function tableGpuStem(g, get, input) {
  return buildStem(g, get, input, true);
}

// Keep the direct W79 implementation independently testable. Neither
// variant adds a public flag or a retry on failed recording or execution.
export function tableGpuDirectStem(g, get, input) {
  return buildStem(g, get, input, false);
}

function buildStem(g, get, input, winograd) {
  if (input?.size !== 3 * 800 * 618 * 4) throw Error('Invalid Table GPU image');
  const first = g.alloc(400 * 309 * 64), stateBuffer = () => g.alloc(200 * 155 * 64);
  const scratch = [winograd ? stateBuffer() : first, stateBuffer(), stateBuffer()];
  convolution(g, get, 'conv1', 'bn1', input, first, 800, 618, 3, 64, 7, 2);
  // 3x3 max pool, stride 2, pad 1. Zero is a valid lower bound after ReLU.
  g.point([first, scratch[1]], 200 * 155 * 16, `
    let row = i / 16u;
    var best = vec4f();
    for (var dy = 0u; dy < 3u; dy++) {
      let y = (row / 155u) * 2u + dy - 1u;
      for (var dx = 0u; dx < 3u; dx++) {
        let x = (row % 155u) * 2u + dx - 1u;
        if (x < 309u && y < 400u) {
          best = max(best, a[(y * 309u + x) * 16u + i % 16u]);
        }
      }
    }
    b[i] = best;`, ['vec4f', 'vec4f']);

  const work = winograd ? {V:first, M:g.alloc(TABLE_PRODUCTS)} : null;
  let h = 200, w = 155, ci = 64, index = 1;
  for (let layer = 1; layer <= 4; layer++) for (let block = 0; block < 2; block++) {
    const name = 'layer' + layer + '.' + block + '.';
    const stride = layer > 1 && block === 0 ? 2 : 1;
    const co = ci * stride;
    const state = scratch[index], hidden = scratch[(index + 1) % 3], other = scratch[(index + 2) % 3];
    convolution(g, get, name + 'conv1', name + 'bn1', state, hidden, h, w, ci, co, 3, stride, null, work);
    if (stride === 2) {
      // After both projections the old state can hold the block output.
      convolution(g, get, name + 'downsample.0', name + 'downsample.1', state, other, h, w, ci, co, 1, 2);
      h = Math.ceil(h / 2);
      w = Math.ceil(w / 2);
    } else index = (index + 2) % 3;
    const skip = stride === 2 ? other : state;
    convolution(g, get, name + 'conv2', name + 'bn2', hidden, scratch[index], h, w, co, co, 3, 1, skip, work);
    ci = co;
  }
  const weights = read(get, 'model.input_projection.weight', [256, 512, 1, 1]);
  const bias = read(get, 'model.input_projection.bias', [256]);
  return g.linear(scratch[index], weights, bias, 500, 512, 256);
}
