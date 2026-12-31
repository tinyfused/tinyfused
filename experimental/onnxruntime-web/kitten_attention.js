// SPDX-License-Identifier: MIT
import { multiply } from './simd_linear.js';

const width = 384;
const depth = 64;
const scale = Math.fround(Math.sqrt(1 / 8));

// Transpose one head into the panels of 16 columns that the matrix kernel
// reads. The keys are the columns of the scores.
function packKeys(m, k, n, to) {
  for (let r = 0; r < n; r++)
    for (let t = 0; t < depth; t++)
      m[to + (r & ~15) * depth + t * 16 + (r & 15)] = m[k + r * width + t] * scale;
}

function packValues(m, v, n, to) {
  for (let r = 0; r < n; r++)
    for (let t = 0; t < depth; t++)
      m[to + (t & ~15) * n + r * 16 + (t & 15)] = m[v + r * width + t];
}

// Six heads for n tokens. The arguments are offsets into the memory `m` of
// the kernels `f`, and the queries are overwritten. The products and the
// softmax add in the order of the CPU backend. `free` is unused memory.
export function attention(f, m, { q, k, v, y, free }, n) {
  const stride = Math.ceil(n / 16) * 16;
  const packed = free + Math.max(stride, depth),
    scores = packed + stride * depth;
  m.fill(0, free, packed);
  for (let i = q; i < q + n * width; i++) m[i] *= scale;
  for (let head = 0; head < width; head += depth) {
    packKeys(m, k + head, n, packed);
    multiply(f, q + head, packed, free, scores, n, depth, stride, width);
    f.softmax(4 * scores, n, n, 4 * stride);
    packValues(m, v + head, n, packed);
    multiply(f, scores, packed, free, y + head, n, n, depth, stride, width);
  }
}

// The floats that `attention` uses from `free` on.
export function attentionSpace(n) {
  const stride = Math.ceil(n / 16) * 16;
  return Math.max(stride, depth) + stride * depth + n * stride;
}
