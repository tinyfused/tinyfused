// SPDX-License-Identifier: MIT
// erf(x/sqrt(2)) via Abramowitz and Stegun 7.1.26.
export function gelu(x) {
  const t = 1 / (1 + 0.231641886 * Math.abs(x));
  const tail =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const cdf = 0.5 * tail * Math.exp(-0.5 * x * x);
  return x * (x < 0 ? cdf : 1 - cdf);
}

// PyTorch's tanh approximation, written as a sigmoid.
export function smoothGelu(x) {
  return x / (1 + Math.exp(-1.5957691216 * x * (1 + 0.044715 * x * x)));
}

export const activations = { gelu, smoothGelu, tanh: Math.tanh, sigmoid: (x) => 1 / (1 + Math.exp(-x)) };

export function multiply(f, x, w, bias, y, rows, k, n, inputStride = k, outputStride = n) {
  if (rows < 5) throw new RangeError('SIMD matrix products require at least five rows');
  // Overlap the last tile to stay inside both the input and destination.
  for (let i = 0; i < rows; i += 5) {
    const r = Math.min(i, rows - 5);
    f.gemm(
      4 * (x + r * inputStride),
      4 * w,
      4 * bias,
      4 * (y + r * outputStride),
      k,
      n / 16,
      inputStride * 4,
      outputStride * 4,
    );
  }
}

export function panel(weights, k, n, out = new Float32Array(weights.length)) {
  // Read row by row. A walk down the columns of a large matrix misses the
  // cache at every step.
  for (let i = 0; i < k; i++)
    for (let j = 0; j < n; j++) out[(j & ~15) * k + i * 16 + (j & 15)] = weights[i * n + j];
  return out;
}

// Each block of columns stays in the cache across all rows. A complete
// matrix can exceed it and would be read from memory once per five rows.
export function blockColumns(k, n, cacheBytes) {
  return Math.min(n, Math.max(16, Math.floor(cacheBytes / (64 * k)) * 16));
}

export function sweep(f, { x, w, b, y, rows, k, n, stride = k }, cacheBytes) {
  const block = blockColumns(k, n, cacheBytes);
  for (let j = 0; j < n; j += block)
    multiply(f, x, w + j * k, b + j, y + j, rows, k, Math.min(block, n - j), stride, n);
}

export function projection(f, constant, emit, cacheBytes = Infinity) {
  return function linear(x, [weight, bias], rows, act) {
    const n = bias.length,
      k = weight.length / n;
    const w = constant(panel(weight, k, n)),
      b = constant(bias);
    const activate = activations[act];
    return emit(rows * n, (m, out) => {
      sweep(f, { x, w, b, y: out, rows, k, n }, cacheBytes);
      if (activate) for (let i = out; i < out + rows * n; i++) m[i] = activate(m[i]);
    });
  };
}

export function softmax(row) {
  let top = -Infinity,
    sum = 0;
  for (let j = 0; j < row.length; j++) top = Math.max(top, row[j]);
  for (let j = 0; j < row.length; j++) sum += row[j] = Math.exp(row[j] - top);
  for (let j = 0; j < row.length; j++) row[j] /= sum;
}
