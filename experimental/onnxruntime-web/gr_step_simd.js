// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { binary } from './gr_step_kernel.js';
import { softmax } from './simd_linear.js';

const width = 576, hidden = 1536, vocab = 100352;
const depth = 64, capacity = 352, head = capacity * depth, plane = 3 * head;

function checkId(id) {
  if (!Number.isInteger(id) || id < 0 || id >= vocab) throw Error('Granite token id');
}

function position({id,cos,sin,past,mask,slot}){
  checkId(id);
  for (const [data, length] of [
    [cos, depth], [sin, depth], [past, 60 * plane], [mask, capacity], [slot, capacity],
  ]) {
    if (!(data instanceof Float32Array) || data.length !== length) throw Error('Granite input shape');
  }
  const pos = slot.indexOf(1);
  if (pos < 0 || slot.some((v, i) => i !== pos && v !== 0)) throw Error('Granite one-hot slot');
  return pos;
}

// Pack the tied embedding directly from [vocab, width]. The other projections
// arrive in ONNX MatMul order [input, output]. All share one 32-column layout.
function pack(f, alloc, weight, key, n, d = width) {
  const src = weight(key, n, d), w = alloc(n * d);
  const m = new Float32Array(f.memory.buffer);
  const tied = typeof key === 'string';
  let dst = w;
  for (let col = 0; col < n; col += 32) {
    for (let j = 0; j < d; j++) {
      const row = tied ? col * d + j : j * n + col;
      for (let lane = 0; lane < 32; lane++) m[dst++] = src[row + lane * (tied ? d : 1)];
    }
  }
  return w;
}

function rms(m, x, y, weight) {
  let sum = 0;
  for (let j = 0; j < width; j++) sum += m[x + j] ** 2;
  const scale = 1 / Math.sqrt(sum / width + 1e-5);
  for (let j = 0; j < width; j++) m[y + j] = m[x + j] * scale * weight[j];
}

function rotate(m, start, count, cos, sin) {
  for (let i = start; i < start + count; i += depth) {
    for (let j = 0; j < 32; j++) {
      const a = m[i + j], b = m[i + j + 32];
      m[i + j] = a * cos[j] + b * sin[j];
      m[i + j + 32] = b * cos[j + 32] + a * sin[j + 32];
    }
  }
}

// Each KV head serves three query heads. A single head of WASM scratch is
// overwritten from this call's present tensor before any attention reads.
function attend(work, base, present, pos, mask) {
  const { f, m, q, k, v, tmp, kv, scores } = work;
  for (let h = 0; h < 3; h++) {
    const key = base + h * head, value = key + plane;
    for (let j = 0; j < depth; j++) {
      present[key + pos * depth + j] += m[k + h * depth + j];
      present[value + pos * depth + j] += m[v + h * depth + j];
    }
    m.set(present.subarray(key, key + head), kv);
    m.set(present.subarray(value, value + head), kv + head);
    for (let i = 0; i < 3; i++) {
      const offset = (3 * h + i) * depth;
      f.keys(4 * (q + offset), 4 * kv, scores.byteOffset);
      for (let t = 0; t < capacity; t++) scores[t] = scores[t] * 0.125 + mask[t];
      softmax(scores);
      f.values(scores.byteOffset, 4 * (kv + head), 4 * (tmp + offset), capacity, 1);
    }
  }
}

function layer(work, block, feeds, present, pos) {
  const { m, x, tmp, q, k, v, gate, up, mv } = work;
  const { matrices, inputNorm, postNorm, base } = block;
  rms(m, x, tmp, inputNorm);
  mv(tmp, matrices[0], q, width);
  mv(tmp, matrices[1], k, 192);
  mv(tmp, matrices[2], v, 192);
  rotate(m, q, width, feeds.cos, feeds.sin);
  rotate(m, k, 192, feeds.cos, feeds.sin);
  attend(work, base, present, pos, feeds.mask);
  mv(tmp, matrices[3], q, width);
  for (let j = 0; j < width; j++) m[x + j] += m[q + j];
  rms(m, x, tmp, postNorm);
  mv(tmp, matrices[4], gate, hidden);
  mv(tmp, matrices[5], up, hidden);
  for (let j = 0; j < hidden; j++) {
    const a = m[gate + j];
    m[gate + j] = a / (1 + Math.exp(-a)) * m[up + j];
  }
  mv(gate, matrices[6], tmp, width, hidden);
  for (let j = 0; j < width; j++) m[x + j] += m[tmp + j];
}

// Keep the ONNX reader out of the prediction closure once packing is complete.
function prepare(f, alloc, weight) {
  const norm = key => weight(key + '.weight', width, 1).slice();
  const blocks = Array.from({ length: 30 }, (_, i) => {
    const prefix = 'dec.layers.' + i + '.';
    return {
      base: 2 * plane * i,
      inputNorm: norm(prefix + 'input_layernorm'),
      postNorm: norm(prefix + 'post_attention_layernorm'),
      matrices: [width, 192, 192, width, hidden, hidden, width].map((n, j) =>
        pack(f, alloc, weight, 7 * i + j, n, j === 6 ? hidden : width)),
    };
  });
  const finalNorm = norm('dec.norm');
  const table = pack(f, alloc, weight, 'dec.embed_tokens.weight', vocab);
  return { blocks, finalNorm, table };
}

export async function decoder(weight) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, alloc = arena(f.memory);
  const { blocks, finalNorm, table } = prepare(f, alloc, weight);
  const x = alloc(width), tmp = alloc(width), logits = alloc(vocab);
  const q = alloc(width), k = alloc(192), v = alloc(192), kv = alloc(2 * head);
  const gate = alloc(hidden), up = alloc(hidden), score = alloc(capacity);
  const m = new Float32Array(f.memory.buffer);
  const scores = m.subarray(score, score + capacity);
  const mv = (src, w, dst, n, d = width) => f.mv(4 * src, 4 * w, 4 * dst, d, n / 32);
  const work = { f, m, x, tmp, q, k, v, kv, gate, up, scores, mv };
  return {
    predict(feeds) {
      const pos = position(feeds);
      const present = new Float32Array(feeds.past);
      if (present.length !== 60 * plane) throw Error('Granite input shape');
      const row = table + (feeds.id & ~31) * width + (feeds.id & 31);
      for (let j = 0; j < width; j++) m[x + j] = m[row + j * 32];
      for (const block of blocks) layer(work, block, feeds, present, pos);
      rms(m, x, tmp, finalNorm);
      mv(tmp, table, logits, vocab);
      return { logits: m.slice(logits, logits + vocab), present };
    },
  };
}
