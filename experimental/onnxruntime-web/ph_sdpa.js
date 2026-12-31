// SPDX-License-Identifier: MIT
import { expf, fast } from './rf_exp.js';

const F = Math.fround;
const depth = 64, heads = 8;

// On Apple arm64 the final query runs through GEMV. Each lane rounds
// its final product before adding it. A lone last key pairs lanes 0+2
// and 1+3 instead of the adjacent pairs used for the other keys.
function singleDot(q, x, k, z, tail) {
  let a = 0, b = 0, c = 0, d = 0;
  for (let i = 0; i < depth - 4; i += 4) {
    a = F(a + q[x + i] * k[z + i]);
    b = F(b + q[x + i + 1] * k[z + i + 1]);
    c = F(c + q[x + i + 2] * k[z + i + 2]);
    d = F(d + q[x + i + 3] * k[z + i + 3]);
  }
  a = F(a + F(q[x + 60] * k[z + 60]));
  b = F(b + F(q[x + 61] * k[z + 61]));
  c = F(c + F(q[x + 62] * k[z + 62]));
  d = F(d + F(q[x + 63] * k[z + 63]));
  if (tail) return F(F(a + c) + F(b + d)) / 8;
  return F(F(a + b) + F(c + d)) / 8;
}

function dot(q, x, k, z) {
  let s = 0;
  for (let i = 0; i < depth; i++) s = F(s + q[x + i] * k[z + i]);
  return s / 8;
}

function weights(scores, top) {
  let a = 0, b = 0, c = 0, d = 0, i = 0;
  for (; i + 3 < scores.length; i += 4) {
    a = F(a + (scores[i] = fast(F(scores[i] - top))));
    b = F(b + (scores[i + 1] = fast(F(scores[i + 1] - top))));
    c = F(c + (scores[i + 2] = fast(F(scores[i + 2] - top))));
    d = F(d + (scores[i + 3] = fast(F(scores[i + 3] - top))));
  }
  let sum = F(F(a + c) + F(b + d));
  for (; i < scores.length; i++) sum = F(sum + (scores[i] = expf(F(scores[i] - top))));
  return F(1 / sum);
}

// The GEMV value product also accumulates even and odd keys separately.
function singleValues(v, base, scores, inverse, out, y) {
  for (let i = 0; i < depth; i++) {
    let even = 0, odd = 0;
    for (let j = 0; j < scores.length; j += 2) {
      const z = base + j * depth + i;
      even = F(even + scores[j] * v[z]);
      if (j + 1 < scores.length) odd = F(odd + scores[j + 1] * v[z + depth]);
    }
    out[y + i] = F(even + odd) * inverse;
  }
}

function promptValues(v, base, scores, inverse, out, y, n) {
  for (let j = 0; j < n; j++) {
    const z = base + j * depth, weight = scores[j];
    for (let i = 0; i < depth; i++) out[y + i] += weight * v[z + i];
  }
  for (let i = 0; i < depth; i++) out[y + i] *= inverse;
}

// Q, K, V are head-major. The 129-row prompt has a causal additive mask.
// A single new frame sees all cached keys. Return [rows, 8, 64].
export function attention(q, k, v, rows, tokens) {
  const out = new Float32Array(rows * heads * depth);
  const scores = new Float32Array(tokens);
  for (let h = 0; h < heads; h++) {
    const base = h * tokens * depth;
    for (let r = 0; r < rows; r++) {
      const x = (h * rows + r) * depth, y = (r * heads + h) * depth;
      const single = r === rows - 1;
      const n = single ? tokens : r + 1;
      let top = -Infinity;
      for (let j = 0; j < n; j++) {
        const z = base + j * depth;
        scores[j] = single ? singleDot(q, x, k, z, j === (tokens & ~1)) : dot(q, x, k, z);
        top = Math.max(top, scores[j]);
      }
      // Preserve the full key count for the vector and scalar exp split.
      scores.fill(-Infinity, n);
      const inverse = weights(scores, top);
      if (single) singleValues(v, base, scores, inverse, out, y);
      else promptValues(v, base, scores, inverse, out, y, n);
    }
  }
  return out;
}
