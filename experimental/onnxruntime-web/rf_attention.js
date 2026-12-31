// SPDX-License-Identifier: MIT
import { multiply } from './simd_linear.js';
import { expf, fast } from './rf_exp.js';

const F = Math.fround;
const width = 384, depth = 64, scale = 1 / 8;
const block = 512, fullRows = 576;

// Abramowitz and Stegun 7.1.26 with the RF backbone's float32 rounding.
export function geluInPlace(a, offset, length) {
  for (let i = offset; i < offset + length; i++) {
    const x = a[i], z = F(Math.abs(x) * F(Math.SQRT1_2));
    const t = F(1 / F(1 + z * F(0.3275911)));
    let p = F(1.061405429);
    p = F(p * t + F(-1.453152027));
    p = F(p * t + F(1.421413741));
    p = F(p * t + F(-0.284496736));
    p = F(p * t + F(0.254829592));
    const tail = F(t * expf(-F(z * z)));
    const erf = F(1 - p * tail);
    a[i] = 0.5 * x * F(1 + (x < 0 ? -erf : erf));
  }
}

// The final 4 x 68 score tile of global attention uses a four-lane dot
// product followed by scaling. The main GEMM instead uses pre-scaled keys.
function finalScores(m, q, k, scores, stride, tokens) {
  for (let r = fullRows; r < tokens; r++) {
    const x = q + r * width;
    for (let j = block; j < tokens; j++) {
      const z = k + j * width;
      let a = 0, b = 0, c = 0, d = 0;
      for (let i = 0; i < depth; i += 4) {
        a = F(a + m[x + i] * m[z + i]);
        b = F(b + m[x + i + 1] * m[z + i + 1]);
        c = F(c + m[x + i + 2] * m[z + i + 2]);
        d = F(d + m[x + i + 3] * m[z + i + 3]);
      }
      m[scores + stride * r + j] = F(F(a + b) + F(c + d)) * scale;
    }
  }
}

function weights(m, pos, len, top) {
  let a = 0, b = 0, c = 0, d = 0;
  const end = pos + len;
  for (; pos + 3 < end; pos += 4) {
    a = F(a + (m[pos] = fast(F(m[pos] - top))));
    b = F(b + (m[pos + 1] = fast(F(m[pos + 1] - top))));
    c = F(c + (m[pos + 2] = fast(F(m[pos + 2] - top))));
    d = F(d + (m[pos + 3] = fast(F(m[pos + 3] - top))));
  }
  let sum = F(F(a + c) + F(b + d));
  // Local windows have one scalar remainder after 144 vectorized keys.
  if (pos < end) sum = F(sum + (m[pos] = expf(F(m[pos] - top))));
  return sum;
}

function packValues(m, v, packed, len) {
  for (let r = 0; r < len; r++)
    for (let j = 0; j < depth; j++)
      m[packed + (j & ~15) * len + r * 16 + (j & 15)] = m[v + r * width + j];
}

// Rows 0..575 accumulate into the rescaled output. For the last four
// queries the reference instead adds the separately rounded second product.
// The consumed first score block provides scratch space for that product.
function addBlock(f, m, scores, stride, packed, zero, out, tokens, len) {
  for (let r = 0; r < tokens; r++) {
    const row = scores + r * stride, y = out + r * width;
    const tail = r >= fullRows;
    f.one(4 * (row + block), 4 * packed, 4 * (tail ? zero : y), 4 * (tail ? row : y),
      len, depth / 16, 0, 0);
    if (tail) for (let j = 0; j < depth; j++) m[y + j] += m[row + j];
  }
}

function packKeys(m, k, packed, tokens) {
  for (let r = 0; r < tokens; r++)
    for (let j = 0; j < depth; j++)
      m[packed + (r & ~15) * depth + j * 16 + (r & 15)] = m[k + r * width + j] * scale;
}

// Online softmax. When a later block raises the maximum, rescale both
// the denominator and the unnormalized output before accumulating.
function updateRows(m, out, scores, stride, start, len, tops, sums) {
  for (let r = 0; r < sums.length; r++) {
    const y = out + r * width, pos = scores + r * stride + start;
    let top = start ? tops[r] : -Infinity;
    for (let j = pos; j < pos + len; j++) top = Math.max(top, m[j]);
    let sum = weights(m, pos, len, top);
    if (start) {
      const factor = expf(F(tops[r] - top));
      sum = F(sum + factor * sums[r]);
      for (let j = 0; j < depth; j++) m[y + j] *= factor;
    }
    tops[r] = top;
    sums[r] = sum;
  }
}

function scaleRows(m, out, sums) {
  for (let r = 0; r < sums.length; r++) {
    const y = out + r * width, inverse = F(1 / sums[r]);
    for (let j = 0; j < depth; j++) m[y + j] *= inverse;
  }
}

export function heads(f, alloc, { tokens }) {
  if (tokens !== 145 && tokens !== 580) throw new RangeError('RF attention requires 145 or 580 tokens');
  const stride = Math.ceil(tokens / 16) * 16;
  const scores = alloc(tokens * stride), packed = alloc(stride * depth), zero = alloc(stride);
  const sums = new Float32Array(tokens), tops = new Float32Array(tokens);

  return (m, q, k, v, out) => {
    for (let h = 0; h < width; h += depth) {
      packKeys(m, k + h, packed, tokens);
      multiply(f, q + h, packed, zero, scores, tokens, depth, stride, width);
      if (tokens > block) finalScores(m, q + h, k + h, scores, stride, tokens);
      for (let start = 0; start < tokens; start += block) {
        const len = Math.min(block, tokens - start);
        updateRows(m, out + h, scores, stride, start, len, tops, sums);
        packValues(m, v + start * width + h, packed, len);
        if (start) addBlock(f, m, scores, stride, packed, zero, out + h, tokens, len);
        else multiply(f, scores, packed, zero, out + h, tokens, len, depth, stride, width);
      }
      scaleRows(m, out + h, sums);
    }
  };
}
