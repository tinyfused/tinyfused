// SPDX-License-Identifier: MIT
// FP32 operation order follows the ONNX Runtime 1.32 ARM64 MLAS
// SQ8BitGemm block sum path. See the Microsoft notice in LICENSE.
const f = Math.fround;
const size = 32;

export function nearestEven(x) {
  const low = Math.floor(x);
  return x === low + 0.5 ? low + (low & 1) : Math.round(x);
}

// Round 32 activations to signed integers in q. A block of zeros has scale 0.
function quantize(x, base, q, at) {
  let peak = 0;
  for (let j = 0; j < size; j++) peak = Math.max(peak, Math.abs(x[base + j]));
  if (peak === 0) {
    q.fill(0, at, at + size);
    return { scale: 0, correction: 0 };
  }
  const inv = f(127 / peak);
  let sum = 0;
  for (let j = 0; j < size; j++) sum += q[at + j] = nearestEven(f(x[base + j] * inv));
  const scale = f(peak / 127);
  return { scale, correction: f(sum * scale) };
}

// Integer products of `rows` blocks with the weights of inputs pos..pos+31.
function scalarProducts(weights, n) {
  return (q, rows, pos) => {
    const dot = new Float32Array(rows * n);
    for (let r = 0; r < rows; r++)
      for (let j = 0; j < size; j++)
        for (let i = 0; i < n; i++)
          dot[r * n + i] += q[r * size + j] * weights[(pos + j) * n + i];
    return dot;
  };
}

// Multiply signed activations by unsigned weights, then subtract the
// zero-point contribution. Combining the two sums earlier changes rounding.
// `products` may be a faster way to the same integers. They stay below
// 2^24, so 32-bit floats hold them exactly.
export function blockProjection(weights, scales, bias, products) {
  products ??= scalarProducts(weights, bias.length);
  const n = bias.length,
    k = weights.length / n;
  return (x) => {
    const rows = x.length / k;
    const result = new Float32Array(rows * n),
      adj = new Float32Array(rows * n),
      q = new Float32Array(rows * size);
    for (let pos = 0; pos < k; pos += size) {
      const blocks = Array.from({ length: rows }, (_, r) => quantize(x, r * k + pos, q, r * size));
      const dot = products(q, rows, pos);
      for (const [r, { scale, correction }] of blocks.entries())
        for (let i = 0, at = r * n; i < n; i++, at++) {
          result[at] += dot[at] * f(scale * scales[i]);
          adj[at] += correction * (-128 * scales[i]);
        }
    }
    for (let i = 0; i < result.length; i++) result[i] = f(result[i] + bias[i % n]) + adj[i];
    return result;
  };
}
