// SPDX-License-Identifier: MIT
const f = Math.fround;
const reciprocal = Float32Array.from({ length: 16 }, (_, i) => 1 / (i + 1));
const separate = (x, y, z) => f(f(x * y) + z);
const fused = (x, y, z) => f(x * y + z);

function group(data, offset) {
  let mean = 0, squares = 0;
  for (let j = 0; j < 16; j++) {
    const value = data[offset + j * 4];
    const delta = f(value - mean);
    mean = separate(delta, reciprocal[j], mean);
    squares = separate(delta, f(value - mean), squares);
  }
  return { mean, squares, count: 16 };
}

function merge(a, b, addProduct) {
  const count = a.count + b.count;
  const delta = f(b.mean - a.mean);
  const fraction = f(b.count / count);
  const mean = addProduct(fraction, delta, a.mean);
  const correction = f(f(delta * delta) * fraction);
  const squares = f(a.squares + addProduct(correction, a.count, b.squares));
  return { mean, squares, count };
}

// The SDPA reference normalizes 384 channels as four interleaved Welford
// streams. Fold the last pair into the first four groups in stack order.
function lane(data, offset, width) {
  const pair = i => merge(group(data, i), group(data, i + 64), separate);
  const first = merge(pair(offset), pair(offset + 128), separate);
  const next = pair(offset + 256);
  if (width === 384) return merge(next, first, separate);
  return merge(first, merge(next, pair(offset + 384), separate), separate);
}

export function moments(data, offset, width = 384) {
  let row = lane(data, offset, width);
  for (let i = 1; i < 4; i++) row = merge(row, lane(data, offset + i, width), fused);
  const variance = f(row.squares / width);
  return [row.mean, f(1 / f(Math.sqrt(f(variance + f(width === 384 ? 1e-6 : 1e-5)))))];
}

export function normalize(data, x, y, gain, bias, rows = 580, width = 384) {
  for (let i = 0; i < rows * width; i += width) {
    const [mean, inverse] = moments(data, x + i, width);
    for (let j = 0; j < width; j++) {
      const centered = f(data[x + i + j] - mean);
      data[y + i + j] = f(f(centered * inverse) * gain[j]) + bias[j];
    }
  }
}
