// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { binary } from './cn_step_kernel.js';
import { softmax } from './simd_linear.js';

const width = 1024, inner = 3072, depth = 128, vocab = 16384, layers = 4;
const capacity = 64, frames = 126, kvWidth = width / 2;
const historySize = 2 * layers * capacity * kvWidth, crossSize = 2 * layers * frames * width;
const epsilon = 2.44140625e-10;

// MatMul initializers are [input,output]. Only the tied vocabulary table
// arrives as [output,input]. Pack both directly into 32-column SIMD panels.
function pack(memory, alloc, read, key, n, d) {
  const src = read(key, n, d), offset = alloc(n * d);
  const dst = new Float32Array(memory.buffer, 4 * offset, n * d);
  const tied = key === 'emb', stride = tied ? d : 1;
  let index = 0;
  for (let j = 0; j < n; j += 32) {
    for (let i = 0; i < d; i++) {
      const row = tied ? j * d + i : i * n + j;
      for (let lane = 0; lane < 32; lane++) dst[index++] = src[row + lane * stride];
    }
  }
  return { offset, n, d };
}

function weights(memory, alloc, read) {
  const matrix = (key, n = width, d = width) => pack(memory, alloc, read, key, n, d);
  const norm = (key, n = width) => read(key, n).slice();
  const blocks = Array.from({ length: layers }, (_, i) => ({
    ln1: norm(i + 'ln1'), ln2: norm(i + 'ln2'), ln3: norm(i + 'ln3'),
    sq: norm(i + 'sq', depth), sk: norm(i + 'sk', depth), cn: norm(i + 'cn', depth),
    q: matrix(i + 'q'), k: matrix(i + 'k', kvWidth), v: matrix(i + 'v', kvWidth),
    so: matrix(i + 'so'), cq: matrix(i + 'cq'), co: matrix(i + 'co'),
    gate: matrix(i + 'gate', inner), up: matrix(i + 'up', inner), down: matrix(i + 'down', width, inner),
  }));
  return {
    blocks, final: norm('final'), table: matrix('emb', vocab),
    cos: read('cos', capacity, depth).slice(), sin: read('sin', capacity, depth).slice(),
  };
}

function rms(m, src, dst, weight) {
  let ss = 0;
  for (let j = 0; j < weight.length; j++) ss += m[src + j] ** 2;
  const scale = 1 / Math.sqrt(ss / weight.length + epsilon);
  for (let j = 0; j < weight.length; j++) m[dst + j] = m[src + j] * scale * weight[j];
}

function rotate({ m, cos, sin }, start, position) {
  const half = depth / 2;
  for (let j = 0; j < half; j++) {
    const p = position * depth + j, a = m[start + j], b = m[start + j + half];
    m[start + j] = a * cos[p] - b * sin[p];
    m[start + j + half] = b * cos[p + half] + a * sin[p + half];
  }
}

function replace(work, layer, base, position) {
  const { m, k, v } = work;
  for (let h = 0; h < kvWidth; h += depth) {
    rms(m, k + h, k + h, layer.sk);
    rotate(work, k + h, position);
    const key = base + h * capacity + position * depth, value = key + capacity * kvWidth;
    m.copyWithin(key, k + h, k + h + depth);
    m.copyWithin(value, v + h, v + h + depth);
  }
}

// Self attention shares each history head across a pair of queries. The
// encoder exposes all eight heads and uses its own additive mask.
function attend(work, base, norm, count, mask, position) {
  const { m, f, q, tmp, score } = work;
  const self = position !== undefined;
  const row = m.subarray(score, score + count);
  const plane = count * (self ? kvWidth : width);
  for (let h = 0; h < width / depth; h++) {
    const start = q + h * depth;
    rms(m, start, start, norm);
    if (self) rotate(work, start, position);
    const key = base + (self ? h >> 1 : h) * count * depth;
    f.keys(4 * start, 4 * key, 4 * score, count);
    for (let i = 0; i < count; i++) row[i] += mask[i];
    softmax(row);
    f.values(4 * score, 4 * (key + plane), 4 * (tmp + h * depth), count);
  }
}

function residual({ m, x, q, mv }, src, matrix) {
  mv(src, matrix, q);
  for (let i = 0; i < width; i++) m[x + i] += m[q + i];
}

function layer(work, i, position, cm) {
  const { blocks, m, x, tmp, q, k, v, gate, up, history, cross, causal, mv } = work;
  const block = blocks[i], base = history + i * 2 * capacity * kvWidth;
  rms(m, x, tmp, block.ln1);
  mv(tmp, block.q, q);
  mv(tmp, block.k, k);
  mv(tmp, block.v, v);
  replace(work, block, base, position);
  attend(work, base, block.sq, capacity, causal, position);
  residual(work, tmp, block.so);
  rms(m, x, tmp, block.ln2);
  mv(tmp, block.cq, q);
  attend(work, cross + i * 2 * frames * width, block.cn, frames, cm);
  residual(work, tmp, block.co);
  rms(m, x, tmp, block.ln3);
  mv(tmp, block.gate, gate);
  mv(tmp, block.up, up);
  for (let j = 0; j < inner; j++) {
    const a = m[gate + j];
    m[gate + j] = a / (1 + Math.exp(-a)) * m[up + j];
  }
  residual(work, gate, block.down);
}

function prepare(f, read) {
  const alloc = arena(f.memory), params = weights(f.memory, alloc, read);
  const zero = alloc(vocab), causal = new Float32Array(capacity);
  const mv = (src, { offset, n, d }, dst) => f.mv(4 * src, 4 * offset, 4 * zero, 4 * dst, n, d);
  return {
    ...params, f, mv, causal,
    x: alloc(width), tmp: alloc(width), logits: alloc(vocab),
    q: alloc(width), k: alloc(kvWidth), v: alloc(kvWidth), score: alloc(frames),
    gate: alloc(inner), up: alloc(inner), history: alloc(historySize), cross: alloc(crossSize),
    m: new Float32Array(f.memory.buffer),
  };
}

function predict(work, feeds) {
  const { token, position, cm } = feeds;
  const { m, table, x, tmp, logits, history, cross, causal, final, mv } = work;
  m.set(feeds.history, history);
  m.set(feeds.cross, cross);
  causal.fill(0).fill(-10000, position + 1);
  const row = table.offset + (token & ~31) * width + (token & 31);
  for (let i = 0; i < width; i++) m[x + i] = m[row + i * 32];
  for (let i = 0; i < layers; i++) layer(work, i, position, cm);
  rms(m, x, tmp, final);
  mv(tmp, table, logits);
  return { logits: m.slice(logits, logits + vocab), next: m.slice(history, history + historySize) };
}

export async function decoder(read) {
  const { instance } = await WebAssembly.instantiate(binary);
  let work = prepare(instance.exports, read);
  return {
    predict(feeds) {
      if (!work) throw Error('Cohere decoder disposed');
      return predict(work, feeds);
    },
    dispose() { work = undefined; },
  };
}
