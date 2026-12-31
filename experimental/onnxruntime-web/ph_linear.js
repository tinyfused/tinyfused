// SPDX-License-Identifier: MIT
import { multiply } from './simd_linear.js';

function vector(f, x, w, b, y, k, n, rows) {
  // For a column result the rows of the input are themselves the dot products.
  const swap = n === 1 && rows > 1;
  const kernel = swap || n === 32 ? f.dot16 : n === 1 ? f.eos : k === 32 ? f.latent : f.dot64;
  return () => kernel(4 * (swap ? w : x), 4 * (swap ? x : w), b * 4, y * 4, k * 4, n * rows);
}

// Pack transposed [out, in] weights directly into 16-channel panels.
export function pack(data, w, weight, k, n) {
  for (let j = 0; j < n; j++)
    for (let i = 0; i < k; i++)
      data[w + (j & ~15) * k + i * 16 + (j & 15)] = weight[j * k + i];
}

export function matrices(f, alloc) {
  const x = alloc(129 * 2048);
  return (weight, bias, k, n, rows) => {
    const w = alloc(k * n), b = alloc(n === 1 ? rows : n), y = alloc(rows * n);
    const data = new Float32Array(f.memory.buffer);
    if (n === 1) data.fill(bias?.[0] ?? 0, b, b + rows);
    else if (bias) data.set(bias, b);
    else data.fill(0, b, b + n);
    let run;
    if (rows > 1 && n > 1) {
      pack(data, w, weight, k, n);
      run = () => multiply(f, x, w, b, y, rows, k, n);
    } else {
      data.set(weight, w);
      run = vector(f, x, w, b, y, k, n, rows);
    }
    // Loading later layers can grow memory and detach earlier views.
    return input => {
      const memory = new Float32Array(f.memory.buffer);
      memory.set(input, x);
      run();
      return memory.subarray(y, y + rows * n);
    };
  };
}
