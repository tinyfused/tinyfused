// SPDX-License-Identifier: MIT
import { encoder } from './simd_encoder.js';
import { simdGraph } from './simd_graph.js';
import { convolution } from './vision_wasm.js';
import { lower, attentionLayout } from './yolo.js';

function expectation(m, start) {
  let top = -Infinity,
    den = 0,
    num = 0;
  for (let i = 0; i < 16; i++) top = Math.max(top, m[start + i]);
  for (let i = 0; i < 16; i++) {
    const w = Math.exp(m[start + i] - top);
    den += w;
    num += i * w;
  }
  return num / den;
}

export function decode(m, boxes, scores, out, side, base, stride) {
  for (let i = 0; i < side * side; i++) {
    const pos = out + base + i;
    for (let j = 0; j < 80; j++)
      m[pos + (4 + j) * 8400] = 1 / (1 + Math.exp(-m[scores + i * 80 + j]));
    for (let axis = 0; axis < 2; axis++) {
      const center = (axis ? Math.floor(i / side) : i % side) + 0.5;
      const start = boxes + i * 64 + axis * 16;
      const lo = center - expectation(m, start),
        hi = center + expectation(m, start + 32);
      m[pos + axis * 8400] = ((hi + lo) * stride) / 2;
      m[pos + (axis + 2) * 8400] = (hi - lo) * stride;
    }
  }
}

function window(m, src, dst, radius, combine) {
  const { side, channels } = src;
  for (let row = 0; row < side; row++)
    for (let col = 0; col < side; col++) {
      const out = dst.handle + (row * side + col) * channels;
      for (let i = Math.max(0, row - radius); i <= Math.min(side - 1, row + radius); i++) {
        for (let j = Math.max(0, col - radius); j <= Math.min(side - 1, col + radius); j++) {
          const at = src.handle + (i * side + j) * channels;
          const offset = (i - row + radius) * (2 * radius + 1) + j - col + radius;
          combine(out, at, offset);
        }
      }
    }
}

function depth(m, src, dst, w, b) {
  for (let i = 0; i < dst.count; i += dst.channels) m.set(b, dst.handle + i);
  window(m, src, dst, 1, (out, at, k) => {
    for (let j = 0; j < src.channels; j++) m[out + j] += m[at + j] * w[j * 9 + k];
  });
}
function pool(m, src, dst) {
  m.fill(-Infinity, dst.handle, dst.handle + dst.count);
  window(m, src, dst, 2, (out, at) => {
    for (let j = 0; j < src.channels; j++) m[out + j] = Math.max(m[out + j], m[at + j]);
  });
}
function concat(m, xs, dst) {
  let out = dst.handle;
  for (let i = 0; i < dst.side ** 2; i++) {
    for (const x of xs) {
      const p =
        x.side === dst.side
          ? i
          : Math.floor(i / (2 * dst.side)) * x.side + Math.floor((i % dst.side) / 2);
      const start = x.handle + p * x.channels;
      m.copyWithin(out, start, start + x.channels);
      out += x.channels;
    }
  }
}
function select(m, src, dst, start) {
  for (let i = 0; i < dst.side ** 2; i++) {
    const pos = src.handle + i * src.channels + start;
    m.copyWithin(dst.handle + i * dst.channels, pos, pos + dst.channels);
  }
}

// The shared attention kernel expects equal Q, K, V depths. Zero-pad Q and K
// to 64 and compensate for its scale of 1/sqrt(64) instead of 1/sqrt(32).
function separate(m, x, dst, offset) {
  for (let i = 0; i < 800; i++) {
    const pos = x.handle + i * 128 + offset,
      out = dst.handle + i * 64;
    if (offset === 64) m.copyWithin(out, pos, pos + 64);
    else {
      const scale = offset === 0 ? Math.SQRT2 : 1;
      for (let j = 0; j < 32; j++) m[out + j] = m[pos + j] * scale;
      m.fill(0, out + 32, out + 64);
    }
  }
}
function pad(values) {
  const full = new Float32Array(values.length * 2);
  full.set(values);
  return full;
}

function builder(f, allocate, steps) {
  const ctx = { f, allocate, scratch: allocate(2 ** 22) };
  const { attention } = encoder(f, allocate, steps, attentionLayout);
  return {
    allocate,
    attention,
    conv(x, dst, args) {
      if (dst.channels !== 8) return steps.push(convolution(ctx, x, dst, args));
      // Only the first bottleneck projects to half a SIMD output tile.
      const full = { ...dst, channels: 16, count: dst.count * 2, handle: allocate(dst.count * 2) };
      steps.push(convolution(ctx, x, full, args.map(pad)), (m) => select(m, full, dst, 0));
    },
    depth(x, dst, [w, b]) {
      steps.push((m) => depth(m, x, dst, w, b));
    },
    pool(x, dst) {
      steps.push((m) => pool(m, x, dst));
    },
    concat(xs, dst) {
      steps.push((m) => concat(m, xs, dst));
    },
    split(x, dst, start) {
      steps.push((m) => select(m, x, dst, start));
    },
    heads(x, dst, offset) {
      steps.push((m) => separate(m, x, dst, offset));
    },
    add(x, y, dst) {
      steps.push((m) => {
        for (let i = 0; i < dst.count; i++) m[dst.handle + i] = m[x.handle + i] + m[y.handle + i];
      });
    },
    silu(dst) {
      steps.push((m) => {
        for (let i = dst.handle; i < dst.handle + dst.count; i++) m[i] /= 1 + Math.exp(-m[i]);
      });
    },
    decode(boxes, scores, out, base, stride) {
      steps.push((m) => decode(m, boxes.handle, scores.handle, out, boxes.side, base, stride));
    },
  };
}

export function compile(bytes) {
  return simdGraph((...args) => lower(bytes, builder(...args)));
}
