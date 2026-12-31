// SPDX-License-Identifier: MIT
// ViT projections use the 5 × 16 panel from web/w11/tiles.mjs. Assemble it
// directly with our WASM encoder. No WAT compiler or generated binary at runtime.
import { ADD, MUL, GEU, I32, V128, VADD, VMUL, get, set, i32, inc, loop, moduleBytes, vld, vst } from './webgpu_core/wasm/encoder.mjs';

const rows = 5, lanes = 4;
const panel = lanes * 4;
const each = (count, emit) => Array.from({ length: count }, (_, i) => emit(i)).flat();

// Parameters and locals of the exported function, in WASM index order.
const A = 0, W = 1, BIAS = 2, Y = 3, K = 4, N = 5;
const end = 6, scalar = 7, weights = 8, acc = weights + lanes;
const sum = (i, j) => acc + lanes * i + j;
const rowPtr = (base, stride, index) => [...get(base), ...get(stride), ...i32(4 * index), MUL, ADD];
const vectorPtr = (base, j) => [...get(base), ...i32(16 * j), ADD];

// The default keeps separate products and sums for ViT, T5 and BART.
// Only callers that explicitly qualify relaxed SIMD opt into this opcode.
function accumulate(i, j, relaxed) {
  const product = [...get(scalar), ...get(weights + j)];
  const acc = get(sum(i, j));
  return relaxed
    ? [...product, ...acc, 0xfd, 0x85, 0x02, ...set(sum(i, j))]
    : [...acc, ...product, ...VMUL, ...VADD, ...set(sum(i, j))];
}

function reduceColumn(relaxed) {
  const splat = [0xfd, 0x09, 0x02, 0x00]; // v128.load32_splat
  return [
    ...each(lanes, j => [...vectorPtr(W, j), ...vld, ...set(weights + j)]),
    ...each(rows, i => [
      ...rowPtr(A, K, i), ...splat, ...set(scalar),
      ...each(lanes, j => accumulate(i, j, relaxed)),
    ]),
    ...inc(A, 4), ...inc(W, 4 * panel),
  ];
}

export function tile({ relaxed = false } = {}) {
  return {
    name: 'tile', type: [Array(6).fill(I32), []],
    locals: [[1, I32], [1 + lanes + rows * lanes, V128]],
    body: [
      ...rowPtr(W, K, panel), ...set(end),
      ...each(rows, i => each(lanes, j => [...vectorPtr(BIAS, j), ...vld, ...set(sum(i, j))])),
      ...loop([...get(W), ...get(end), GEU], reduceColumn(relaxed)),
      ...each(rows, i => each(lanes, j => [...rowPtr(Y, N, i), ...i32(j * 16), ADD, ...get(sum(i, j)), ...vst])),
    ],
  };
}

// A weight panel contains all K rows of 16 adjacent output channels.
function pack(matrix, k, n) {
  const out = new Float32Array(matrix.length);
  for (let col = 0; col < n; col += panel) {
    for (let i = 0; i < k; ++i) {
      const start = i * n + col;
      out.set(matrix.subarray(start, start + panel), col * k + i * panel);
    }
  }
  return out;
}

function checkShape(x, m, k, w, n, bias) {
    if (n % panel || x.length !== m*k || w.length !== k*n || (bias && bias.length !== n)) {
      throw new RangeError('ViT projection shape');
    }
}

// A split product rounds to one before adding the bias. A fused tile
// retains the residual even though both operands are FP32.
export function usesFma(project) {
  const x = Float32Array.of(1 + 2 ** -23);
  const w = new Float32Array(16).fill(1 - 2 ** -23);
  const bias = new Float32Array(16).fill(-1);
  return project(x, 1, 1, w, 16, bias).every(y => y === -(2 ** -46));
}

export async function createProjection(options) {
  const { instance } = await WebAssembly.instantiate(moduleBytes([tile(options)]));
  const { memory, tile: multiply } = instance.exports;
  const panels = new WeakMap();
  return function project(x, m, k, w, n, bias) {
    checkShape(x, m, k, w, n, bias);
    const padded = Math.ceil(m / rows) * rows;
    const wp = padded*k, bp = wp + k*n, yp = bp + n;
    const extra = (yp + padded*n) * 4 - memory.buffer.byteLength;
    if (extra > 0) memory.grow(Math.ceil(extra / 65536));
    const heap = new Float32Array(memory.buffer);
    if (!panels.has(w)) panels.set(w, pack(w, k, n));
    heap.set(x);
    heap.set(panels.get(w), wp);
    if (bias) heap.set(bias, bp);
    else heap.fill(0, bp, yp);
    for (let col = 0; col < n; col += panel) {
      for (let r = 0; r < m; r += rows) {
        multiply(4*r*k, 4*(wp+col*k), 4*(bp+col), 4*(yp+r*n+col), k, n);
      }
    }
    return heap.slice(yp, yp + m*n);
  };
}
