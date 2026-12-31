// SPDX-License-Identifier: MIT
// SIMD lanes compute separate rows. Every row visits columns in order
// using either separate float32 products and sums or fused multiply-add.
// When emulating fused multiply-add, the scalar path uses
// float64 before demotion, which can differ by one ulp in halfway cases.
import {
  F32, FADD, FMUL, I32, V128, VADD, VMUL, addr, f32, get, i32, inc, ld, loop, moduleBytes, past, set,
  splat, st, vld, vst, vzero,
} from './encoder.mjs';

const RELAXED_MADD = [0xfd, 0x85, 0x02];
const PROMOTE = 0xbb, MUL64 = 0xa2, ADD64 = 0xa0, DEMOTE = 0xb6;

function accumulation(vector, split, weight, sample, sum) {
  if (vector) {
    const operands = [...get(weight), ...vld, ...sample, ...splat];
    return split
      ? [...operands, ...VMUL, ...get(sum), ...VADD]
      : [...operands, ...get(sum), ...RELAXED_MADD];
  }
  return split
    ? [...get(weight), ...ld, ...sample, FMUL, ...get(sum), FADD]
    : [...get(weight), ...ld, PROMOTE, ...sample, PROMOTE, MUL64, ...get(sum), PROMOTE, ADD64, DEMOTE];
}

function kernel(vector, split) {
  const w = 0, x = 1, y = 2, rows = 3, cols = 4;
  const row = 5, col = 6, sum = 7;
  const width = vector ? 4 : 1;
  const sample = [...addr(x, col), ...ld];
  const accumulate = accumulation(vector, split, w, sample, sum);
  return moduleBytes([{
    name: 'project',
    type: [[I32, I32, I32, I32, I32], []],
    locals: [[2, I32], [1, vector ? V128 : F32]],
    body: loop(past(row, rows, 1), [
      ...(vector ? vzero : f32(0)), ...set(sum), ...i32(0), ...set(col),
      ...loop(past(col, cols, 1), [
        ...accumulate, ...set(sum), ...inc(w, width * 4), ...inc(col, 1),
      ]),
      ...addr(y, row), ...get(sum), ...(vector ? vst : st), ...inc(row, width),
    ]),
  }]);
}

// The Moonshine dot8 schedule streams 32 output channels at a time.
// Reuse each input across eight accumulators, in the same column order
// as the four-output path. Only output channels are padded.
function panelKernel(split) {
  const w = 0, x = 1, y = 2, rows = 3, cols = 4;
  const row = 5, col = 6, sample = 7, sum = 8;
  const each = emit => Array.from({length: 8}, (_, i) => emit(sum + i, 16 * i)).flat();
  function accumulate(acc, offset) {
    const terms = [...get(w), ...vld.slice(0, -1), offset, ...get(sample)];
    return split
      ? [...terms, ...VMUL, ...get(acc), ...VADD, ...set(acc)]
      : [...terms, ...get(acc), ...RELAXED_MADD, ...set(acc)];
  }
  return moduleBytes([{
    name: 'project',
    type: [[I32, I32, I32, I32, I32], []],
    locals: [[2, I32], [9, V128]],
    body: loop(past(row, rows, 1), [
      ...each(acc => [...vzero, ...set(acc)]),
      ...i32(0), ...set(col),
      ...loop(past(col, cols, 1), [
        ...addr(x, col), ...ld, ...splat, ...set(sample),
        ...each(accumulate), ...inc(w, 128), ...inc(col, 1),
      ]),
      ...each((acc, offset) => [...get(y), ...get(acc), ...vst.slice(0, -1), offset]),
      ...inc(y, 128), ...inc(row, 32),
    ]),
  }]);
}

// A relaxed multiply-add may round twice. Check the actual operation before
// selecting it. With an intermediate float32 rounding the residual is zero.
function fused({ project, memory }, width) {
  const x = 2 * width, y = x + 2;
  const m = new Float32Array(memory.buffer, 0, y + width);
  m[0] = -1;
  m[width] = 1 + 2 ** -23;
  m[x] = 1;
  m[x + 1] = 1 - 2 ** -23;
  project(0, 4 * x, 4 * y, width, 2);
  return m[y] === -(2 ** -46);
}

function checkShape(weights, rows, cols) {
  if (!Number.isSafeInteger(rows) || !Number.isSafeInteger(cols) ||
      rows < 1 || cols < 1 || weights.length !== rows * cols) {
    throw new RangeError('Invalid projection shape');
  }
}

function projections({ project, memory }, width, split) {
  let top = 0;
  function reserve(length) {
    const start = top;
    top += 4 * length;
    const missing = top - memory.buffer.byteLength;
    if (missing > 0) memory.grow(Math.ceil(missing / 65536));
    return start;
  }

  // Each projection owns one output buffer, valid until the next call or
  // memory growth. Prepare every projection before starting inference.
  function prepare(weights, rows, cols, { inputMajor = false } = {}) {
    checkShape(weights, rows, cols);
    const padded = Math.ceil(rows / width) * width;
    const w = reserve(padded * cols), x = reserve(cols), y = reserve(padded);
    const packed = new Float32Array(memory.buffer, w, padded * cols);
    for (let start = 0; start < rows; start += width) {
      const count = Math.min(rows - start, width);
      for (let col = 0; col < cols; col++) {
        const base = start * cols + col * width;
        for (let lane = 0; lane < count; lane++) {
          const row = start + lane;
          packed[base + lane] = weights[inputMajor ? col * rows + row : row * cols + col];
        }
      }
    }
    return input => {
      if (input.length !== cols) throw new RangeError('Invalid projection input length');
      new Float32Array(memory.buffer, x, cols).set(input);
      project(w, x, y, padded, cols);
      return new Float32Array(memory.buffer, y, rows);
    };
  }
  return { prepare, split, width, path: width > 1 ? 'simd128' : 'scalar' };
}

export async function createOrderedGemv({ forceScalar = false, split = false, panel = false } = {}) {
  if (!forceScalar) {
    const width = panel ? 32 : 4;
    const bytes = panel ? panelKernel(split) : kernel(true, split);
    if (WebAssembly.validate(bytes)) {
      const { instance } = await WebAssembly.instantiate(bytes);
      if (split || fused(instance.exports, width)) return projections(instance.exports, width, split);
    }
  }
  const { instance } = await WebAssembly.instantiate(kernel(false, split));
  return projections(instance.exports, 1, split);
}
