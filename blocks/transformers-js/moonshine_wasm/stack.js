// SPDX-License-Identifier: MIT
import { attention, gelu, layerNorm, rope, silu } from '../moon_ref.js';
import { heads, tokens } from '../seq2seq/heads.js';
import { stem } from './stem.js';
function add(x, y) {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
}
function norm(x, scale) {
  return layerNorm(x, x.length / scale.length, scale.length, scale, 1e-5);
}
function rotate(x, offset, c) {
  rope(x, x.length / c.H, offset, 'il', c);
  return x;
}

export function encode({ project, linear, config: c, lanes, attend }, encoder, pcm) {
  let x = stem(project, encoder, pcm, lanes);
  for (const layer of encoder.layers) {
    const a = layer.self;
    const h = norm(x, layer.input);
    const q = rotate(linear(h, a.q), 0, c);
    const k = rotate(linear(h, a.k), 0, c);
    const ctx = attend(q, k, linear(h, a.v));
    add(x, linear(ctx, a.out));
    const hidden = linear(norm(x, layer.post), layer.up);
    for (let i = 0; i < hidden.length; i++) hidden[i] = gelu(hidden[i]);
    add(x, linear(hidden, layer.down));
  }
  return norm(x, encoder.norm);
}
function append(first, last) {
  const out = new Float32Array(first.length + last.length);
  out.set(first);
  out.set(last, first.length);
  return out;
}
// The SDK owns each generation's cache. Self K/V grow by one token,
// cross K/V are computed once and returned empty on subsequent steps.
function attend(backend, x, w, layer, state, source) {
  const { linear, config: c } = backend;
  const cross = source !== null;
  const { offset, cache, present } = state;
  function kv(name, projection) {
    const suffix = layer + (cross ? '.encoder.' : '.decoder.') + name;
    const previous = cache?.['past_key_values.' + suffix];
    const output = 'present.' + suffix;
    if (cross && previous) {
      present[output] = new Float32Array();
      return tokens(previous.data, c.HD);
    }
    let values = linear(source ?? x, projection);
    if (!cross && name === 'key') rotate(values, offset, c);
    if (previous) values = append(tokens(previous.data, c.HD), values);
    present[output] = heads(values, c.HD);
    return values;
  }
  const q = linear(x, w.q);
  if (!cross) rotate(q, offset, c);
  const k = kv('key', w.k),
    v = kv('value', w.v);
  return linear(attention(q, 1, k, v, k.length / c.H, false, c), w.out);
}
export function decode(backend, decoder, token, hidden, cache) {
  const { linear, head, config: c } = backend;
  if (!Number.isInteger(token) || token < 0 || token >= c.V) throw RangeError('Moonshine token');
  const offset = cache ? cache['past_key_values.0.decoder.key'].dims[2] : 0;
  const state = { cache, offset, present: {} };
  const x = decoder.table.slice(token * c.H, (token + 1) * c.H);
  for (const [i, l] of decoder.layers.entries()) {
    add(x, attend(backend, norm(x, l.input), l.self, i, state, null));
    add(x, attend(backend, norm(x, l.post), l.cross, i, state, hidden));
    const up = linear(norm(x, l.final), l.up);
    const gate = up.subarray(0, c.FF);
    for (let j = 0; j < c.FF; j++) gate[j] *= silu(up[c.FF + j]);
    add(x, linear(gate, l.down));
  }
  return { logits: head(norm(x, decoder.norm)).slice(), present: state.present };
}
