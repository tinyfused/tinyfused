// SPDX-License-Identifier: MIT
import { layerNormRows, geluRef } from '../vit_ref.js';
import { softmax } from '../seq2seq/attention.js';
import { heads, tokens } from '../seq2seq/heads.js';

const width = 512,
  vocab = 51865;
function norm(x, [scale, bias]) {
  return layerNormRows(x, x.length / width, width, scale, bias, 1e-5);
}
function add(x, y) {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
}
function activate(x) {
  for (let i = 0; i < x.length; i++) x[i] = geluRef(x[i]);
  return x;
}
function feed(linear, x, w) {
  const hidden = activate(linear(norm(x, w.norm), w.up));
  return add(linear(hidden, w.down), x);
}

// The first convolution reads [mel,time]. The second reads [time,channel].
export function windows(x, channels, stride) {
  const n = x.length / channels;
  const out = new Float32Array((n / stride) * 3 * channels);
  for (let t = 0; t < n; t += stride)
    for (let offset = -1; offset <= 1; offset++) {
      const j = t + offset;
      if (j < 0 || j >= n) continue;
      const dest = ((t / stride) * 3 + offset + 1) * channels;
      if (stride === 1) for (let c = 0; c < channels; c++) out[dest + c] = x[c * n + j];
      else out.set(x.subarray(j * channels, (j + 1) * channels), dest);
    }
  return out;
}
// A padded 30 s clip often has a constant suffix. Compare every bit in
// consecutive windows and always project the separate right boundary.
export function convolve(linear, x, w, k) {
  const rows = x.length / k;
  const bits = new Uint32Array(x.buffer, x.byteOffset, x.length);
  let last = rows - 2;
  while (last > 0) {
    const start = last * k;
    let i = 0;
    while (i < k && bits[start + i] === bits[start - k + i]) i++;
    if (i !== k) break;
    last--;
  }
  if (last === rows - 2) return activate(linear(x, w));
  const out = new Float32Array(rows * width);
  out.set(activate(linear(x.subarray(0, (last + 1) * k), w)));
  for (let r = last + 1; r < rows - 1; r++) out.copyWithin(r * width, last * width, (last + 1) * width);
  out.set(activate(linear(x.subarray(-k), w)), (rows - 1) * width);
  return out;
}

export function encode({ linear, attend }, w, features) {
  const conv1 = convolve(linear, windows(features, 80, 1), w.conv1, 3 * 80);
  const conv2 = convolve(linear, windows(conv1, width, 2), w.conv2, 3 * width);
  let x = add(conv2, w.positions);
  for (const layer of w.layers) {
    const a = layer.self;
    const h = norm(x, a.norm);
    const ctx = attend(linear(h, a.q), linear(h, a.k), linear(h, a.v));
    x = feed(linear, add(linear(ctx, a.out), x), layer);
  }
  return norm(x, w.norm);
}

// Keep K and V in SDK order [head, time, lane] even across cached steps.
// Sum each lane in increasing time order without striding across heads.
export function decoderAttention(q, k, v, causal) {
  const rows = q.length / width,
    cols = k.length / width;
  const scores = new Float32Array(cols);
  const sum = new Float64Array(64);
  const out = new Float32Array(q.length);
  for (let row = 0; row < rows; row++) {
    const limit = causal ? cols - rows + row + 1 : cols;
    const p = scores.subarray(0, limit);
    for (let h = 0; h < 8; h++) {
      const start = row * width + h * 64;
      const base = h * cols * 64;
      for (let t = 0; t < limit; t++) {
        let dot = 0;
        for (let j = 0; j < 64; j++) dot += q[start + j] * k[base + t * 64 + j];
        p[t] = dot / 8;
      }
      softmax(p);
      sum.fill(0);
      for (let t = 0; t < limit; t++) {
        const factor = p[t];
        for (let j = 0; j < 64; j++) sum[j] += factor * v[base + t * 64 + j];
      }
      out.set(sum, start);
    }
  }
  return out;
}
function append(past, next) {
  const out = new Float32Array(past.length + next.length);
  out.set(past);
  out.set(next, past.length);
  return out;
}
function attendDecoder(linear, x, w, layer, source, cache, present) {
  const h = norm(x, w.norm);
  const cross = source !== null;
  function project(key, weights) {
    const suffix = layer + (cross ? '.encoder.' : '.decoder.') + key;
    const previous = cache ? cache['past_key_values.' + suffix].data : null;
    if (cross && previous) {
      present['present.' + suffix] = new Float32Array();
      return previous;
    }
    const fresh = linear(source ?? h, weights);
    const values = heads(previous ? append(tokens(previous), fresh) : fresh);
    present['present.' + suffix] = values;
    return values;
  }
  const ctx = decoderAttention(linear(h, w.q), project('key', w.k), project('value', w.v), !cross);
  return add(linear(ctx, w.out), x);
}

export function decode({ linear, head }, w, ids, hidden, cache) {
  const offset = cache ? cache['past_key_values.0.decoder.key'].dims[2] : 0;
  if (offset + ids.length > 448) throw RangeError('Whisper position limit');
  let x = w.positions.slice(offset * width, (offset + ids.length) * width);
  for (let i = 0; i < ids.length; i++) {
    const id = Number(ids[i]);
    if (id < 0 || id >= vocab) throw RangeError('Invalid Whisper token');
    add(x.subarray(i * width, (i + 1) * width), w.table.subarray(id * width, (id + 1) * width));
  }
  const present = {};
  for (const [i, layer] of w.layers.entries()) {
    x = attendDecoder(linear, x, layer.self, i, null, cache, present);
    x = attendDecoder(linear, x, layer.cross, i, hidden, cache, present);
    x = feed(linear, x, layer);
  }
  const last = norm(x, w.norm);
  const logits = new Float32Array(ids.length * vocab);
  for (let i = 0; i < ids.length; i++) logits.set(head(last.subarray(i * width, (i + 1) * width)), i * vocab);
  return { logits, present };
}
