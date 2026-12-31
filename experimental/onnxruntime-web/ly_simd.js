// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { normalization } from './simd_encoder.js';
import { gelu, multiply, softmax } from './simd_linear.js';
import { binary } from './vg_kernel.js';

const tokens = 128, width = 1024, depth = 64, inner = 2624, size = tokens * width;
const stride = 3 * width, expanded = 2 * inner;
const normalize = normalization((_, run) => run, 1e-5);
const bias = new Float32Array(width);

// Write [input,output] weights directly into 16-column SIMD panels. Avoid
// retaining either the ONNX buffer or a second full set of packed weights.
function pack(f, alloc, weight, k, n) {
  const offset = alloc(k * n);
  const target = new Float32Array(f.memory.buffer, offset * 4, k * n);
  let dst = 0;
  for (let j = 0; j < n; j += 16) {
    for (let row = j; row < k * n; row += n)
      for (let i = 0; i < 16; i++) target[dst++] = weight[row + i];
  }
  return offset;
}

function prepareLayer(f, alloc, x, layer) {
  const norm = gain => normalize(x, [gain.slice(), bias], tokens);
  return {
    attnNorm: layer.attnNorm && norm(layer.attnNorm),
    mlpNorm: norm(layer.mlpNorm),
    cos: layer.cos.slice(), sin: layer.sin.slice(), local: layer.local,
    qkv: pack(f, alloc, layer.qkv, width, stride),
    out: pack(f, alloc, layer.out, width, width),
    up: pack(f, alloc, layer.up, width, expanded),
    down: pack(f, alloc, layer.down, inner, width),
  };
}

// Reuse each 1–1.3 MiB weight tile across all tokens. The final up-projection
// tile has 128 columns, and the gated down-projection reads every other half.
function project({ f, zero }, x, w, y, k, n) {
  const tile = k === inner ? 128 : 256;
  const step = k === inner ? expanded : k;
  for (let j = 0; j < n; j += tile)
    multiply(f, x, w + j * k, zero, y + j, tokens, k, Math.min(tile, n - j), step, n);
}

function rotate(m, start, { cos, sin }) {
  for (let r = 0; r < tokens; r++) {
    for (let h = 0; h < 2 * width; h += depth) {
      const row = start + r * stride + h;
      for (let i = 0; i < 32; i++) {
        const a = m[row + i], b = m[row + i + 32], pos = r * depth + i;
        m[row + i] = a * cos[pos] - b * sin[pos];
        m[row + i + 32] = b * cos[pos + 32] + a * sin[pos + 32];
      }
    }
  }
}

function probabilities(m, scores, local) {
  for (let r = 0; r < tokens; r++) {
    const start = scores + r * tokens;
    const row = m.subarray(start, start + tokens);
    if (local) {
      row.fill(-Infinity, 0, Math.max(0, r - 64));
      row.fill(-Infinity, r + 65);
    }
    softmax(row);
  }
}

// Keep Q, K and V in the projected row until the current head needs them.
// The shared softmax is unscaled, so K carries the full 1/sqrt(64) factor.
function attend({ f, m, hidden, tmp, k, v, zero, scores }, local) {
  for (let h = 0; h < width; h += depth) {
    const q = hidden + h;
    for (let r = 0; r < tokens; r++) {
      const src = q + r * stride;
      for (let i = 0; i < depth; i++) {
        m[k + (r & ~15) * depth + i * 16 + (r & 15)] = m[src + width + i] / 8;
        m[v + (i & ~15) * tokens + r * 16 + (i & 15)] = m[src + 2 * width + i];
      }
    }
    multiply(f, q, k, zero, scores, tokens, depth, tokens, stride);
    probabilities(m, scores, local);
    multiply(f, scores, v, zero, tmp + h, tokens, tokens, depth, tokens, width);
  }
}

function add(m, x, residual) {
  for (let i = 0; i < size; i++) m[x + i] += m[residual + i];
}

function gate(m, hidden) {
  for (let r = 0; r < tokens; r++) {
    const start = hidden + r * expanded;
    for (let i = start + inner - 1; i >= start; i--)
      m[i] = gelu(m[i]) * m[i + inner];
  }
}

function block(work, layer) {
  const { m, x, tmp, hidden } = work;
  // Only the first layer of the complete encoder omits its attention norm.
  if (layer.attnNorm) layer.attnNorm(m, tmp);
  project(work, layer.attnNorm ? tmp : x, layer.qkv, hidden, width, stride);
  rotate(m, hidden, layer);
  attend(work, layer.local);
  project(work, tmp, layer.out, hidden, width, width);
  add(m, x, hidden);
  layer.mlpNorm(m, tmp);
  project(work, tmp, layer.up, hidden, width, expanded);
  gate(m, hidden);
  project(work, hidden, layer.down, tmp, inner, width);
  add(m, x, tmp);
}

function prepare(f, layers) {
  const alloc = arena(f.memory), x = alloc(size);
  const blocks = layers.map(layer => prepareLayer(f, alloc, x, layer));
  // The attention projection and expanded MLP never overlap.
  const tmp = alloc(size), hidden = alloc(tokens * expanded), zero = alloc(256);
  const k = alloc(tokens * depth), v = alloc(tokens * depth), scores = alloc(tokens * tokens);
  const m = new Float32Array(f.memory.buffer);
  return { f, m, blocks, x, tmp, hidden, zero, k, v, scores };
}

export async function stage(layers) {
  if (layers.length !== 7) throw Error('Laya stage requires seven layers');
  const { instance } = await WebAssembly.instantiate(binary);
  let work = prepare(instance.exports, layers);
  return {
    predict(input) {
      if (!work) throw Error('Laya stage disposed');
      const data = input instanceof Float32Array && new Float32Array(input);
      if (!data || data.length !== size) throw Error('Laya input shape');
      const { m, x, blocks } = work;
      m.set(data, x);
      for (const layer of blocks) block(work, layer);
      return m.slice(x, x + size);
    },
    dispose() { work = undefined; },
  };
}
