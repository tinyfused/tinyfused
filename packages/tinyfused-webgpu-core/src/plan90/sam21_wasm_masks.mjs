// SPDX-License-Identifier: MIT
import { geluExact, sigmoid } from './wasm_ops.mjs';

// Each of eight independent strips starts with 8x64 encoder pixels and
// ends with 32x256 logits. Neither stride-2, kernel-2 upsample needs a halo.
const STRIPS = 8;
const CELLS = 8 * 64;
const PIXELS = CELLS * 16;
const PLANE = STRIPS * PIXELS;

function check(x, length, name) {
  if (!(x instanceof Float32Array) || x.length !== length) throw Error('Invalid SAM 2.1 ' + name);
}

function finite(x, name) {
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(x[i])) throw Error('Nonfinite SAM 2.1 ' + name);
  }
}

function params(pair, name, k, n) {
  const values = pair('mask_decoder.' + name);
  if (!Array.isArray(values) || values.length !== 2) throw Error('Invalid SAM 2.1 ' + name);
  check(values[0], k * n, name);
  check(values[1], n, name);
  finite(values[0], name);
  finite(values[1], name);
  return values;
}

function completed(ops, before, calls, out, length) {
  if (!Number.isSafeInteger(before) || before < 0 || !Number.isSafeInteger(ops.totalDispatches) ||
      ops.totalDispatches - before !== calls) throw Error('Invalid SAM 2.1 mask dispatch count');
  check(out, length, 'mask operator result');
  return out;
}

// With batchedGemm each projection is one actual WASM call, including
// the single-row GEMVs used by the output heads.
function linear(ops, x, w, b, m, k, n) {
  const before = ops.totalDispatches;
  return completed(ops, before, 1, ops.linear(x, w, b, m, k, n), m * n);
}

function head(ops, pair, queries, token, name, n) {
  let x = queries.subarray(token * 256, (token + 1) * 256);
  for (const layer of ['proj_in', 'layers.0', 'proj_out']) {
    const out = layer === 'proj_out' ? n : 256;
    const [w, b] = params(pair, name + '.' + layer, 256, out);
    x = linear(ops, x, w, b, 1, 256, out);
    finite(x, name);
    if (layer !== 'proj_out') for (let i = 0; i < out; i++) x[i] = Math.max(x[i], 0);
  }
  return x;
}

// HF ConvTranspose2d stores [in,out,dy,dx]. Map each parent to
// [dy,dx,out] with a single projection, then add its children's NHWC skip.
function prepareUpscale(ops, pair, level, rows, width, k, n) {
  const [kernel, bias] = params(pair, 'upscale_conv' + level, k * 4, n);
  const w = new Float32Array(kernel.length);
  const b = new Float32Array(n * 4);
  for (let tap = 0; tap < 4; tap++) {
    b.set(bias, tap * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < k; i++) {
      w[(tap * n + j) * k + i] = kernel[(i * n + j) * 4 + tap];
    }
  }
  return (x, skip, dest) => {
    const packed = linear(ops, x, w, b, rows, k, 4 * n);
    for (let i = 0; i < rows; i++) {
      const first = Math.floor(i / width) * width * 4 + (i % width) * 2;
      for (let dy = 0; dy < 2; dy++) {
        const source = (4 * i + 2 * dy) * n;
        const at = (first + dy * 2 * width) * n;
        for (let j = 0; j < 2 * n; j++) dest[at + j] = packed[source + j] + skip[at + j];
      }
    }
  };
}

// Internal strip helper. Each photo gets new projections and scratch.
export function prepareMaskStrip(ops, pair, queries) {
  check(queries, 8 * 256, 'mask queries');
  finite(queries, 'mask queries');
  // Tokens [object, IoU, mask0, mask1, mask2, mask3, point, pad].
  const iou = head(ops, pair, queries, 1, 'iou_prediction_head', 4);
  const scores = iou.slice(1).map(sigmoid);
  // One zero row rounds N=3 up to the WASM GEMM's four-lane minimum.
  const vectors = new Float32Array(4 * 32);
  for (let i = 1; i <= 3; i++) {
    const name = 'output_hypernetworks_mlps.' + i;
    vectors.set(head(ops, pair, queries, 2 + i, name, 32), (i - 1) * 32);
  }

  const up1 = prepareUpscale(ops, pair, 1, CELLS, 64, 256, 64);
  const [gamma, beta] = params(pair, 'upscale_layer_norm', 1, 64);
  const up2 = prepareUpscale(ops, pair, 2, CELLS * 4, 128, 64, 32);
  // layerNorm returns an owned copy, so both upscales can share this MiB.
  const high = new Float32Array(PIXELS * 32);
  const low = high.subarray(0, CELLS * 4 * 64);

  function run(keys, s0, s1) {
    check(keys, CELLS * 256, 'mask keys strip');
    check(s0, high.length, 'mask s0 strip');
    check(s1, low.length, 'mask s1 strip');
    up1(keys, s1, low);
    const before = ops.totalDispatches;
    const norm = ops.layerNorm(low, gamma, beta, CELLS * 4, 64, 1e-6);
    completed(ops, before, CELLS * 4, norm, low.length);
    for (let i = 0; i < norm.length; i++) norm[i] = geluExact(norm[i]);
    up2(norm, s0, high);
    for (let i = 0; i < high.length; i++) high[i] = geluExact(high[i]);
    const logits = linear(ops, high, vectors, null, PIXELS, 32, 4);
    finite(logits, 'mask logits');
    const masks = new Float32Array(3 * PIXELS);
    for (let j = 0; j < 3; j++) {
      for (let i = 0; i < PIXELS; i++) masks[j * PIXELS + i] = logits[4 * i + j];
    }
    return masks;
  }
  return {scores, run};
}

/** B1, one fixed positive prompt, multimask_output=true, FP32 NHWC features. */
export function sam21WasmMasks(ops, pair, {queries, keys}, features) {
  check(keys, 4096 * 256, 'mask keys');
  if (!Array.isArray(features) || features.length !== 3) throw Error('Invalid SAM 2.1 features');
  const [s0, s1, neck] = features;
  check(s0, 256 * 256 * 32, 's0');
  check(s1, 128 * 128 * 64, 's1');
  check(neck, 64 * 64 * 256, 'neck');
  const {scores, run} = prepareMaskStrip(ops, pair, queries);
  const result = new Float32Array(3 + 3 * PLANE);
  result.set(scores);
  for (let i = 0; i < STRIPS; i++) {
    const strip = x => x.subarray(i * x.length / STRIPS, (i + 1) * x.length / STRIPS);
    const masks = run(strip(keys), strip(s0), strip(s1));
    for (let j = 0; j < 3; j++) {
      result.set(masks.subarray(j * PIXELS, (j + 1) * PIXELS), 3 + j * PLANE + i * PIXELS);
    }
  }
  return result;
}
