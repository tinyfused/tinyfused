// SPDX-License-Identifier: MIT
// One token of the Nemotron Parse decoder in single-threaded WASM.
import { arena } from './arena.js';
import { longest, width, heads, depth, embedding } from './nemotron.js';
import { binary } from './nm_kernel.js';
import { gelu, softmax } from './simd_linear.js';

const columns = 32;

// Pack [outputs, inputs] into panels of 32 outputs. The outputs of a last
// partial panel are followed by up to 31 meaningless ones.
function matrix(f, allocate, weight, bias) {
  const outputs = bias.length, inputs = weight.length / outputs, n = Math.ceil(outputs / columns) * columns;
  const w = allocate(n * inputs), b = allocate(n), m = new Float32Array(f.memory.buffer);
  m.set(bias, b);
  for (let j = 0; j < outputs; j += columns) {
    const lanes = Math.min(columns, outputs - j);
    for (let i = 0; i < inputs; i++) {
      const panel = w + j * inputs + i * columns;
      for (let lane = 0; lane < lanes; lane++) m[panel + lane] = weight[(j + lane) * inputs + i];
    }
  }
  return (x, y) => f.mv(4 * x, 4 * w, 4 * b, 4 * y, n, inputs);
}

function normalize(m, x, [weight, bias], y) {
  let mean = 0, variance = 0;
  for (let i = 0; i < width; i++) mean += m[x + i];
  mean /= width;
  for (let i = 0; i < width; i++) variance += (m[x + i] - mean) ** 2;
  const scale = 1 / Math.sqrt(variance / width + 1e-5);
  for (let i = 0; i < width; i++) m[y + i] = (m[x + i] - mean) * scale * weight[i] + bias[i];
}

function parameters(f, allocate, get, { layers, inner, columns: scores, parts }) {
  const norm = (name) => [get(name + '.weight', width).slice(), get(name + '.bias', width).slice()];
  const project = (name, outputs = width, inputs = width, bias = name) =>
    matrix(f, allocate, get(name + '.weight', outputs, inputs), get(bias + '.bias', outputs));
  const blocks = Array.from({ length: layers }, (_, i) => {
    const layer = `layers.${i}.`, self = layer + 'self_attn', other = layer + 'encoder_attn';
    return {
      norms: [self + '_layer_norm', other + '_layer_norm', layer + 'final_layer_norm'].map(norm),
      self: ['q', 'k', 'v', 'out'].map((name) => project(`${self}.${name}_proj`)),
      cross: ['q', 'out'].map((name) => project(`${other}.${name}_proj`)),
      up: project(layer + 'fc1', inner), down: project(layer + 'fc2', width, inner),
    };
  });
  // The export stores the zero bias of the four vocabulary parts once.
  const table = Array.from({ length: parts }, (_, i) => project('parts.' + i, scores, width, 'parts.0'));
  return { blocks, table, first: norm('first'), last: norm('norm') };
}

function weigh({ m, weight }, tokens, mask) {
  const row = m.subarray(weight, weight + tokens);
  if (mask) for (let t = 0; t < tokens; t++) row[t] += mask[t];
  softmax(row);
}

// Collect the layer's keys and values of all earlier tokens, then its own.
function selfAttention(work, i, { named: { past }, mask }) {
  const { f, m, model, query, row, history, weight, read } = work;
  const tokens = mask.length, pair = 2 * width, stride = model.layers * pair;
  for (let t = 0; t < tokens - 1; t++)
    m.set(past.subarray(t * stride + i * pair, t * stride + (i + 1) * pair), history + t * pair);
  m.copyWithin(history + (tokens - 1) * pair, row + i * pair, row + (i + 1) * pair);
  for (let h = 0; h < width; h += depth) {
    f.keys(4 * (query + h), 4 * (history + h), 4 * weight, tokens, 4 * pair);
    weigh(work, tokens, mask);
    f.values(4 * weight, 4 * (history + width + h), 4 * (read + h), tokens, 4 * pair);
  }
}

// The page has 273 MB of keys and values. Bringing in one head at a time
// keeps them in the cache and out of the memory of the module.
function crossAttention(work, i, { named }) {
  const { f, m, model: { page }, query, head, weight, read } = work, size = depth * page;
  for (let h = 0; h < heads; h++) {
    m.set(named['k' + i].subarray(h * size, (h + 1) * size), head);
    f.scores(4 * (query + h * depth), 4 * head, 4 * weight);
    weigh(work, page);
    m.set(named['v' + i].subarray(h * size, (h + 1) * size), head);
    f.values(4 * weight, 4 * head, 4 * (read + h * depth), page, 4 * depth);
  }
}

function add({ m, x, normed }) {
  for (let i = 0; i < width; i++) m[x + i] += m[normed + i];
}

function layer(work, block, i, inputs) {
  const { m, model, x, normed, query, row, read, hidden } = work;
  const { norms, self, cross, up, down } = block;
  normalize(m, x, norms[0], normed);
  self[0](normed, query);
  self[1](normed, row + 2 * i * width);
  self[2](normed, row + (2 * i + 1) * width);
  selfAttention(work, i, inputs);
  self[3](read, normed);
  add(work);
  normalize(m, x, norms[1], normed);
  cross[0](normed, query);
  crossAttention(work, i, inputs);
  cross[1](read, normed);
  add(work);
  normalize(m, x, norms[2], normed);
  up(normed, hidden);
  for (let j = hidden; j < hidden + model.inner; j++) m[j] = gelu(m[j]);
  down(hidden, normed);
  add(work);
}

// Reads all inputs before it returns, so the caller may then change them.
function predict(work, inputs) {
  const { m, model: { layers, columns: scores, parts }, blocks, table, first, last, x, normed, row, logits } = work;
  for (let i = 0; i < width; i++) m[normed + i] = inputs.x[i] * embedding;
  normalize(m, normed, first, x);
  for (const [i, block] of blocks.entries()) layer(work, block, i, inputs);
  normalize(m, x, last, normed);
  for (const [i, part] of table.entries()) part(normed, logits + i * scores);
  return {
    y: m.slice(normed, normed + width),
    logits: m.slice(logits, logits + parts * scores),
    row: m.slice(row, row + 2 * layers * width),
  };
}

export async function decoder(get, model) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, allocate = arena(f.memory);
  let work = {
    ...parameters(f, allocate, get, model), f, model,
    x: allocate(width), normed: allocate(width), query: allocate(width), read: allocate(width),
    row: allocate(2 * model.layers * width), hidden: allocate(model.inner), history: allocate(longest * 2 * width),
    // Three floats beyond the last token, which the last vector covers.
    head: allocate(depth * model.page + 3), weight: allocate(model.page + 3),
    logits: allocate(model.parts * model.columns + columns),
  };
  work.m = new Float32Array(f.memory.buffer);
  return { predict: (inputs) => predict(work, inputs), dispose() { work = undefined; } };
}
