// SPDX-License-Identifier: MIT
import { checkedLayout } from './encoder_layout.js';
import { activations, multiply, projection, softmax } from './simd_linear.js';

export function heads(f, allocate, layout, scoreRows) {
  const { tokens, depth, width, keyWidth, causal, queries = tokens } = checkedLayout(layout);
  const scale = 1 / Math.sqrt(depth);
  // Pad only the score stride. The softmax and V product see exactly tokens keys.
  const stride = Math.ceil(tokens / 16) * 16;
  const scores = allocate(queries * stride);
  const packed = allocate(stride * depth);
  const zero = allocate(Math.max(stride, depth));
  return (m, q, k, v, out) => {
    for (let h = 0; h < width; h += depth) {
      const shared = Math.floor((h * keyWidth) / width / depth) * depth;
      for (let r = 0; r < tokens; r++)
        for (let j = 0; j < depth; j++)
          m[packed + (r & ~15) * depth + j * 16 + (r & 15)] = m[k + r * keyWidth + shared + j] * scale;
      multiply(f, q + h, packed, zero, scores, queries, depth, stride, width);
      if (scoreRows) scoreRows(scores, queries);
      else for (let r = 0; r < queries; r++) {
        const pos = scores + r * stride;
        const end = causal ? r + 1 : tokens;
        softmax(m.subarray(pos, pos + end));
        m.fill(0, pos + end, pos + tokens);
      }
      for (let r = 0; r < tokens; r++) {
        for (let j = 0; j < depth; j++)
          m[packed + (j & ~15) * tokens + r * 16 + (j & 15)] = m[v + r * keyWidth + shared + j];
      }
      multiply(f, scores, packed, zero, out + h, queries, tokens, depth, stride, width);
    }
  };
}

function normalize(x, y, w, b, activate, epsilon) {
  const d = w.length;
  let mean = 0,
    ss = 0;
  for (let i = 0; i < d; i++) mean += x[i];
  mean /= d;
  for (let i = 0; i < d; i++) ss += (x[i] - mean) ** 2;
  const scale = 1 / Math.sqrt(ss / d + epsilon);
  for (let i = 0; i < d; i++) {
    const z = (x[i] - mean) * scale * w[i] + b[i];
    y[i] = activate ? activate(z) : z;
  }
}

export function normalization(emit, epsilon) {
  return function norm(x, [w, b], rows, act) {
    const n = w.length;
    return emit(rows * n, (m, out) => {
      for (let i = 0; i < rows * n; i += n)
        normalize(
          m.subarray(x + i, x + i + n),
          m.subarray(out + i, out + i + n),
          w,
          b,
          activations[act],
          epsilon,
        );
    });
  };
}

export function encoder(f, allocate, steps, layout, scoreRows) {
  const { tokens, width, depth, epsilon, cacheBytes } = layout;
  const constant = (data) => allocate(data.length, data);
  const runHeads = heads(f, allocate, layout, scoreRows);
  function emit(count, run) {
    const out = allocate(count);
    steps.push((m) => run(m, out));
    return out;
  }
  return {
    allocate,
    constant,
    emit,
    // The residual stream can be narrower than the attention heads.
    add(a, b, n = width) {
      return emit(tokens * n, (m, out) => {
        for (let i = 0; i < tokens * n; i++) m[out + i] = m[a + i] + m[b + i];
      });
    },
    swiglu(gate, up, n = width) {
      return emit(tokens * n, (m, out) => {
        for (let i = 0; i < tokens * n; i++) m[out + i] = m[gate + i] / (1 + Math.exp(-m[gate + i])) * m[up + i];
      });
    },
    linear: projection(f, constant, emit, cacheBytes),
    norm: normalization(emit, epsilon),
    rms(x, gain, rows) {
      const n = gain.length, w = constant(gain);
      return emit(rows * n, (m, out) => {
        for (let i = 0; i < rows * n; i += n) {
          let ss = 0;
          for (let j = 0; j < n; j++) ss += m[x + i + j] ** 2;
          const scale = 1 / Math.sqrt(ss / n + epsilon);
          for (let j = 0; j < n; j++) m[out + i + j] = m[x + i + j] * scale * m[w + j];
        }
      });
    },
    // The tables hold one row of full head width per token.
    rotary(x, [cos, sin], n = width) {
      const half = depth / 2;
      return emit(tokens * n, (m, out) => {
        for (let i = 0; i < tokens * n; i += depth) {
          const angle = Math.floor(i / n) * depth;
          for (let j = 0; j < half; j++) {
            const a = m[x + i + j], b = m[x + i + j + half];
            const k = angle + j, l = k + half;
            m[out + i + j] = a * m[cos + k] - b * m[sin + k];
            m[out + i + j + half] = b * m[cos + l] + a * m[sin + l];
          }
        }
      });
    },
    attention(q, k, v) {
      return emit(tokens * width, (m, out) => runHeads(m, q, k, v, out));
    },
  };
}
