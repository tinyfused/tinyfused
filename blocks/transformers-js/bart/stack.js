// SPDX-License-Identifier: MIT
// The SDK sends one unpadded premise/hypothesis pair per call.
const width = 1024;
export function embeddings(ids, table, position, decoder) {
  const x = new Float32Array(ids.length * width);
  for (let i = 0; i < ids.length; i++) {
    const token = decoder ? (i === 0 ? 2 : ids[i - 1]) : ids[i];
    const start = Number(token) * width;
    for (let j = 0; j < width; j++) x[i * width + j] = table[start + j] + position[(i + 2) * width + j];
  }
  return x;
}

export function causal(n) {
  const mask = new Float32Array(16 * n * n);
  for (let i = 0; i < n; i++) mask.fill(-1e20, 16 * (i * n + i + 1), 16 * (i + 1) * n);
  return mask;
}

function attend(ops, x, context, layer, mask) {
  const q = ops.linear(x, layer.q);
  const k = ops.linear(context, layer.k);
  const v = ops.linear(context, layer.v);
  const h = ops.attention(q, k, v, mask);
  return ops.norm(ops.linear(h, layer.out, 'residual', x), layer.norm);
}

export function classify(ops, weights, ids) {
  const full = ops.input(new Float32Array(16 * ids.length ** 2));
  const masked = ops.input(causal(ids.length));
  function run(stack, encoded) {
    const input = embeddings(ids, weights.table, stack.position, !!encoded);
    let x = ops.norm(ops.input(input), stack.norm);
    for (const layer of stack.layers) {
      x = attend(ops, x, x, layer.self, encoded ? masked : full);
      if (encoded) x = attend(ops, x, encoded, layer.cross, full);
      const z = ops.linear(x, layer.up, 'gelu');
      x = ops.norm(ops.linear(z, layer.down, 'residual', x), layer.norm);
    }
    return x;
  }
  const enc = run(weights.encoder);
  const x = run(weights.decoder, enc);
  const hidden = ops.head(x, weights.dense);
  return { logits: ops.head(hidden, weights.logits) };
}
