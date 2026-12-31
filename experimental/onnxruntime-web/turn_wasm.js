// SPDX-License-Identifier: MIT
import { layout, lower } from './turn.js';
import { simdGraph } from './simd_graph.js';

import { activations, softmax } from './simd_linear.js';
import { encoder } from './simd_encoder.js';

function pool(m, enc, hidden, out, w, b) {
  const scores = new Float32Array(400);
  for (let r = 0; r < 400; r++) {
    let v = b[0];
    for (let i = 0; i < 256; i++) v += m[hidden + r * 256 + i] * w[i];
    scores[r] = v;
  }
  softmax(scores);
  m.fill(0, out, out + 384);
  for (let r = 0; r < 400; r++)
    for (let i = 0; i < 384; i++) m[out + i] += scores[r] * m[enc + r * 384 + i];
}

// The first convolution reads channel-major features. The second reads
// time-major rows. Padding stays zero in each dedicated patch buffer.
function gather(m, x, out, rows, stride, depth) {
  for (let r = 0; r < rows; r++) {
    for (let u = 0; u < 3; u++) {
      const t = r * stride + u - 1;
      if (t < 0 || t >= 800) continue;
      const start = out + (r * 3 + u) * depth;
      for (let j = 0; j < depth; j++) {
        const offset = stride === 1 ? j * 800 + t : t * depth + j;
        m[start + j] = m[x + offset];
      }
    }
  }
}

function dense(m, x, out, w, b, activate) {
  const k = w.length / b.length;
  for (let i = 0; i < b.length; i++) {
    let z = b[i];
    for (let j = 0; j < k; j++) z += m[x + j] * w[i * k + j];
    m[out + i] = activate ? activate(z) : z;
  }
}

function builder(f, allocate, steps) {
  const ops = encoder(f, allocate, steps, layout);
  const { emit } = ops;
  return {
    ...ops,
    gather(x, stride, depth) {
      const rows = 800 / stride;
      return emit(rows * 3 * depth, (m, out) => gather(m, x, out, rows, stride, depth));
    },
    pool(enc, hidden, [w, b]) {
      return emit(384, (m, out) => pool(m, enc, hidden, out, w, b));
    },
    dense(x, [w, b], act) {
      return emit(b.length, (m, out) => dense(m, x, out, w, b, activations[act]));
    },
  };
}

export function compile(bytes) {
  return simdGraph((f, allocate, steps) => {
    const io = lower(bytes, builder(f, allocate, steps));
    return { ...io, count: 1 };
  });
}
