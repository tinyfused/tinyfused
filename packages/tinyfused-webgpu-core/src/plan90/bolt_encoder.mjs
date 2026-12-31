// SPDX-License-Identifier: MIT
// Six layers, each covering 32 series of seven tokens. Packed activations
// never escape an encoder sublayer. Its residual is always in row order.
const rows = 32 * 7;
const width = 512;
const hidden = 2048;

function buffer(t, n) {
  if (t?.len !== n || !(t.buf?.size >= 4 * n))
    throw new RangeError('Short Chronos Bolt encoder binding');
  return t.buf;
}

function output(g, len, inputs) {
  const y = g.pool.alloc(len);
  const buffers = [...inputs, buffer(y, len)];
  if (new Set(buffers).size !== buffers.length)
    throw new RangeError('Aliased Chronos Bolt encoder binding');
  return y;
}

function rms(g, x, scale) {
  const n = rows * width;
  const inputs = [buffer(x, n), buffer(scale, width), null];
  const y = output(g, n, inputs);
  g._dispatch('boltEncRms', [rows, width, 1, 1, 0, 0, 0, 0], [[4, 1e-6]],
    [...inputs, y.buf], [rows, 1, 1]);
  return y;
}

function project(g, key, x, w, k, n, residual = null) {
  const inputs = [buffer(x, rows*k), buffer(w, n*k), null];
  if (residual) inputs.push(buffer(residual, rows*n));
  const y = output(g, rows*n, inputs);
  inputs.splice(3, 0, y.buf);
  g._dispatch(key, [rows, k, n, n, k, 0, Number(key === 'boltEncWi'), 0], [],
    inputs, [n/64, rows/32, 1]);
  return y;
}

function attend(g, qkv, bias) {
  const x = buffer(qkv, rows*3*width), table = buffer(bias, 8*7*7);
  const y = output(g, rows*width, [x, table]);
  g._dispatch('boltEncSeven', [32, 7, 7, 8, 8, 64, 0, 1, 0, 0, 0, 0],
    [[11, 1]], [x, x, x, table, y.buf], [1, 256, 1]);
  return y;
}

export function boltEncoder32(g, tfw, enc, dec, bias, weight, joined) {
  if (!g.batch || !g.chronosBoltDirectReady || g.weights !== tfw ||
      g.scratchShape !== 'chronos-bolt-fused:32')
    throw new Error('Chronos Bolt encoder requires a direct B32 pass');
  for (let i = 0; i < 6; i++) {
    const prefix = 'encoder.block.' + i + '.layer.';
    const attn = prefix + '0.SelfAttention.';
    const dense = prefix + '1.DenseReluDense.';
    const x = rms(g, enc, weight(prefix + '0.layer_norm.weight'));
    const qkv = project(g, 'boltEncQkv', x, joined(attn, true), width, 3*width);
    const value = attend(g, qkv, bias);
    enc = project(g, 'boltEncO', value, weight(attn + 'o.weight'), width, width, enc);
    g.pool.releaseAll(enc, dec);
    const z = rms(g, enc, weight(prefix + '1.layer_norm.weight'));
    const a = project(g, 'boltEncWi', z, weight(dense + 'wi.weight'), width, hidden);
    enc = project(g, 'boltEncWo', a, weight(dense + 'wo.weight'), hidden, width, enc);
    g.pool.releaseAll(enc, dec);
  }
  return enc;
}
