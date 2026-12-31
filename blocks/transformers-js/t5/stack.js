// SPDX-License-Identifier: MIT
import { tokens } from '../seq2seq/heads.js';
export { heads, tokens } from '../seq2seq/heads.js';

function bucket(delta, decoder) {
  const count = decoder ? 32 : 16,
    exact = count / 2;
  const d = Math.abs(delta);
  const index =
    d < exact ? d : exact + Math.floor((Math.log(d / exact) / Math.log(128 / exact)) * exact);
  return Math.min(count - 1, index) + (!decoder && delta > 0 ? 16 : 0);
}
export function bias(table, n, decoder) {
  const rows = decoder ? 1 : n;
  const out = new Float32Array(rows * n * 8);
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < n; j++) {
      const start = bucket(j - (decoder ? n - 1 : i), decoder) * 8;
      out.set(table.subarray(start, start + 8), (i * n + j) * 8);
    }
  return out;
}

function embed(table, ids) {
  const out = new Float32Array(ids.length * 512);
  for (let i = 0; i < ids.length; i++) {
    const offset = Number(ids[i]) * 512;
    out.set(table.subarray(offset, offset + 512), i * 512);
  }
  return out;
}

function attend(ops, x, w, rel, cache) {
  const norm = ops.norm(x, w.norm);
  const q = ops.linear(norm, w.q, 512);
  const [k, v] = cache ? cache(norm, w) : pair(ops, norm, w);
  const context = ops.attention(q, k, v, rel);
  return ops.add(x, ops.linear(context, w.o, 512));
}
function pair(ops, x, w) {
  return [ops.linear(x, w.k, 512), ops.linear(x, w.v, 512)];
}
function feedForward(ops, x, w) {
  const h = ops.linear(ops.norm(x, w.norm), w.wi, 512);
  return ops.add(x, ops.linear(ops.relu(h), w.wo, 2048));
}

export function encode(ops, stack, ids) {
  let x = ops.input(embed(stack.table, ids));
  const rel = ops.input(bias(stack.relative, ids.length, false));
  for (const layer of stack.layers) {
    x = attend(ops, x, layer.self, rel);
    x = feedForward(ops, x, layer.ff);
  }
  return { last_hidden_state: ops.norm(x, stack.norm) };
}

function cacheFor(ops, feeds, out, layer, source) {
  return (norm, w) => {
    const cached = !!feeds.cache;
    const cross = source !== null;
    const fresh = cross && cached ? null : pair(ops, source ?? norm, w);
    return ['key', 'value'].map((kind, i) => {
      const path = layer + '.' + (cross ? 'encoder' : 'decoder') + '.' + kind;
      const past = feeds.cache?.['past_key_values.' + path];
      if (cross && cached) return ops.input(tokens(past.data));
      const next = cached ? ops.append(tokens(past.data), fresh[i]) : fresh[i];
      out['present.' + path] = next;
      return next;
    });
  };
}

export function decode(ops, stack, feeds) {
  const steps = (feeds.cache?.['past_key_values.0.decoder.key'].dims[2] ?? 0) + 1;
  const rel = ops.input(bias(stack.relative, steps, true));
  const hidden = feeds.hidden.data;
  const source = ops.input(hidden);
  const zero = ops.input(new Float32Array(hidden.length / 64));
  let x = ops.input(embed(stack.table, feeds.ids.data));
  const out = {};
  for (const [i, layer] of stack.layers.entries()) {
    x = attend(ops, x, layer.self, rel, cacheFor(ops, feeds, out, i, null));
    x = attend(ops, x, layer.cross, zero, cacheFor(ops, feeds, out, i, source));
    x = feedForward(ops, x, layer.ff);
  }
  out.logits = ops.head(ops.norm(x, stack.norm), stack.table);
  return out;
}
