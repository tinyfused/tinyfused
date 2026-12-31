// SPDX-License-Identifier: MIT
export function softmax(p) {
  const max = Math.max(...p);
  let sum = 0;
  for (let i = 0; i < p.length; i++) sum += p[i] = Math.exp(p[i] - max);
  for (let i = 0; i < p.length; i++) p[i] /= sum;
}
function scores(q, k, rel, row, h, p, heads, scale) {
  const start = row * (64 * heads) + h * 64;
  for (let t = 0; t < p.length; t++) {
    const off = t * (64 * heads) + h * 64;
    let dot = 0;
    for (let j = 0; j < 64; j++) dot += q[start + j] * k[off + j];
    p[t] = dot * scale + rel[(row * p.length + t) * heads + h];
  }
  softmax(p);
}
export function attention(q, k, v, rel, heads = 8, scale = 1) {
  const out = new Float32Array(q.length),
    p = new Float32Array(k.length / (64 * heads));
  for (let row = 0; row < q.length / (64 * heads); row++)
    for (let h = 0; h < heads; h++) {
      scores(q, k, rel, row, h, p, heads, scale);
      for (let j = 0; j < 64; j++) {
        let sum = 0;
        for (let t = 0; t < p.length; t++) sum += p[t] * v[t * (64 * heads) + h * 64 + j];
        out[row * (64 * heads) + h * 64 + j] = sum;
      }
    }
  return out;
}
