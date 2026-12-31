// SPDX-License-Identifier: MIT
// SSFlow uses full non-causal attention, 64 channels per head. The Q panel
// limits scratch only. Even the last panel sees every unpadded image key.
const HEAD = 64, f = Math.fround;
export const PANEL = 128;

// TRELLIS MultiHeadRMSNorm is normalize(x) * gamma * sqrt(64). Its floor
// applies to L2 length, not to the variance inside a square root.
function head(dst, at, src, start, gamma, h) {
  if (!gamma) {
    dst.set(src.subarray(start, start + HEAD), at);
    return;
  }
  let a = 0, b = 0, c = 0, d = 0;
  for (let i = start; i < start + HEAD; i += 4) {
    a = f(a + f(src[i] * src[i]));
    b = f(b + f(src[i + 1] * src[i + 1]));
    c = f(c + f(src[i + 2] * src[i + 2]));
    d = f(d + f(src[i + 3] * src[i + 3]));
  }
  const len = Math.max(f(1e-12), f(Math.sqrt(f(f(a + b) + f(c + d)))));
  for (let j = 0; j < HEAD; ++j)
    dst[at + j] = f(f(src[start + j] / len) * gamma[h + j]) * 8;
}

function softmax(scores, start, n, stride) {
  const end = start + n;
  let max = -Infinity;
  for (let i = start; i < end; ++i) max = Math.max(max, scores[i]);
  if (!Number.isFinite(max)) throw new RangeError('Nonfinite SSFlow attention');
  // Scale by 1/sqrt(64) before exp. Keep four FP32 reduction lanes.
  let a = 0, b = 0, c = 0, d = 0, i = start;
  for (; i + 3 < end; i += 4) {
    scores[i] = Math.exp(f((scores[i] - max) * 0.125));
    scores[i + 1] = Math.exp(f((scores[i + 1] - max) * 0.125));
    scores[i + 2] = Math.exp(f((scores[i + 2] - max) * 0.125));
    scores[i + 3] = Math.exp(f((scores[i + 3] - max) * 0.125));
    a = f(a + scores[i]);
    b = f(b + scores[i + 1]);
    c = f(c + scores[i + 2]);
    d = f(d + scores[i + 3]);
  }
  for (; i < end; ++i) {
    scores[i] = Math.exp(f((scores[i] - max) * 0.125));
    a = f(a + scores[i]);
  }
  const sum = f(f(a + b) + f(c + d));
  for (i = start; i < end; ++i) scores[i] /= sum;
  if (stride !== n) scores.fill(0, end, start + stride);
}

// The wide scratch contains [S,3,D] for self, or [S,D] then [C,2,D]
// for cross. K is [stride,64], transposed V [64,stride] for SIMD GEMM.
export function ssflowAttention(linear, { wide, z, q, k, v, scores }, s, n, d, self = null) {
  const stride = 4 * Math.ceil(n / 4), step = self ? 3 * d : d;
  const keyStart = self ? d : s * d, keyStep = self ? 3 * d : 2 * d;
  for (let h = 0; h < d; h += HEAD) {
    for (let t = 0; t < n; ++t) {
      const row = keyStart + t * keyStep + h;
      head(k, t * HEAD, wide, row, self?.k, h);
      for (let j = 0; j < HEAD; ++j) v[j * stride + t] = wide[row + d + j];
    }
    // The same buffers just held the longer self-attention sequence.
    if (stride !== n) {
      k.fill(0, n * HEAD, stride * HEAD);
      for (let j = 0; j < HEAD; ++j) v.fill(0, j * stride + n, (j + 1) * stride);
    }
    for (let start = 0; start < s; start += PANEL) {
      const rows = Math.min(s - start, PANEL);
      for (let t = 0; t < rows; ++t)
        head(q, t * HEAD, wide, (start + t) * step + h, self?.q, h);
      linear(k, q, scores, rows, HEAD, stride);
      for (let t = 0; t < rows; ++t) softmax(scores, t * stride, n, stride);
      linear(v, scores, q, rows, stride, HEAD);
      for (let t = 0; t < rows; ++t)
        z.set(q.subarray(t * HEAD, (t + 1) * HEAD), (start + t) * d + h);
    }
  }
}
