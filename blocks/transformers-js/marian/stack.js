// SPDX-License-Identifier: MIT
import { tokens } from '../seq2seq/heads.js';

export function embed({ table, position }, ids, offset) {
  const x = new Float32Array(ids.length * 512);
  for (const [i, id] of ids.entries()) {
    const start = Number(id) * 512;
    const pos = (offset + i) * 512;
    for (let j = 0; j < 512; j++) {
      x[i * 512 + j] =
        Math.fround(table[start + j] * Math.fround(Math.sqrt(512))) + position[pos + j];
    }
  }
  return x;
}

function attend(ops, x, w, mask, pair) {
  const q = ops.linear(x, w.q);
  const k = pair('key', w.k);
  const v = pair('value', w.v);
  const context = ops.attention(q, k, v, mask);
  return ops.norm(ops.linear(context, w.out, 'residual', x), w.norm);
}

function feedForward(ops, x, layer) {
  const up = ops.linear(x, layer.up, 'silu');
  return ops.norm(ops.linear(up, layer.down, 'residual', x), layer.norm);
}

export function encode(ops, stack, ids) {
  let x = ops.input(embed(stack, ids, 0));
  const mask = ops.input(new Float32Array(ids.length ** 2 * 8));
  for (const layer of stack.layers) {
    x = attend(ops, x, layer.self, mask, (_, w) => ops.linear(x, w));
    x = feedForward(ops, x, layer);
  }
  return { last_hidden_state: x };
}

export function decode(ops, stack, ids, hidden, cache) {
  const past = cache?.['past_key_values.0.decoder.key'].dims[2] ?? 0;
  let x = ops.input(embed(stack, ids, past));
  const self = ops.input(new Float32Array((past + 1) * 8));
  const cross = ops.input(new Float32Array(hidden.length / 64));
  const source = cache ? null : ops.input(hidden);
  const out = {};
  for (const [i, layer] of stack.layers.entries()) {
    function pair(side, input) {
      return (kind, weight) => {
        const name = i + '.' + side + '.' + kind;
        const previous = cache && tokens(cache['past_key_values.' + name].data);
        if (previous && side === 'encoder') return ops.input(previous);
        const next = ops.linear(input, weight);
        return (out['present.' + name] = previous ? ops.append(previous, next) : next);
      };
    }
    x = attend(ops, x, layer.self, self, pair('decoder', x));
    x = attend(ops, x, layer.cross, cross, pair('encoder', source));
    x = feedForward(ops, x, layer);
  }
  out.logits = ops.head(x, stack.table, stack.bias);
  return out;
}
