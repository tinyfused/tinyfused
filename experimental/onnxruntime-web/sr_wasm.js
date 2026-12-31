// SPDX-License-Identifier: MIT
import { lower } from './sr.js';
import { convolution } from './vision_wasm.js';
import { simdGraph } from './simd_graph.js';

function append(m, dst, x, y) {
  let i = x.handle,
    j = y.handle;
  for (let t = dst.handle; t < dst.handle + dst.count; t += dst.channels) {
    m.copyWithin(t, i, i + x.channels);
    m.copyWithin(t + x.channels, j, j + y.channels);
    i += x.channels;
    j += y.channels;
  }
}

function upsample(m, dst, src) {
  const c = src.channels;
  for (let row = 0; row < dst.side; row += 2) {
    const from = src.handle + (row / 2) * src.side * c;
    const start = dst.handle + row * dst.side * c;
    for (let col = 0; col < src.side; col++) {
      const at = from + col * c,
        out = start + col * 2 * c;
      m.copyWithin(out, at, at + c);
      m.copyWithin(out + c, at, at + c);
    }
    m.copyWithin(start + dst.side * c, start, start + dst.side * c);
  }
}

export function builder(f, allocate, steps) {
  const ctx = { f, allocate, scratch: allocate(2 ** 22) };
  const slope = allocate(64, new Float32Array(64).fill(0.2));
  return {
    allocate,
    conv(dst, src, params) {
      steps.push(convolution(ctx, src, dst, params));
      if (dst.leaky)
        steps.push(() =>
          f.prelu(4 * dst.handle, 4 * slope, 4 * dst.handle, 4 * dst.count, 4 * dst.channels),
        );
    },
    append(dst, x, y) {
      steps.push((m) => append(m, dst, x, y));
    },
    up(dst, src) {
      steps.push((m) => upsample(m, dst, src));
    },
    add(dst, x, y, { scale }) {
      steps.push((m) => {
        for (let i = 0; i < dst.count; i++)
          m[dst.handle + i] = m[x.handle + i] + scale * m[y.handle + i];
      });
    },
    rgb(dst, src) {
      const area = dst.side ** 2;
      steps.push((m) => {
        for (let i = 0; i < area; i++)
          for (let c = 0; c < 3; c++)
            m[dst.handle + c * area + i] = m[src.handle + i * src.channels + c];
      });
    },
  };
}

export function compile(bytes) {
  return simdGraph((f, allocate, steps) => lower(bytes, builder(f, allocate, steps)));
}
