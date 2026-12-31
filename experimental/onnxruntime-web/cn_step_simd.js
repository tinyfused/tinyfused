// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { binary } from './cn_step_kernel.js';
import { normalization } from './simd_encoder.js';
import { softmax } from './simd_linear.js';

const width = 1024, inner = 4096, depth = 128, vocab = 16384;
const capacity = 64, context = 128, layers = 8;

// Read ONNX [output,input] directly into the final allocation. The second
// FFN projection streams entire rows, all other matrices use 32-output panels.
function pack(memory, alloc, src, n, k, columns) {
  const offset = alloc(n * k);
  const m = new Float32Array(memory.buffer, offset * 4, n * k);
  for (let j = 0; j < n; j++) {
    let dst = (j - j % columns) * k + j % columns;
    for (let i = 0; i < k; i++, dst += columns) m[dst] = src[j * k + i];
  }
  return offset;
}

function update(m, base, vector, head, slot) {
  for (let t = 0; t < capacity; t++) {
    const scale = slot[t];
    if (scale === 0) continue;
    const dest = base + t * depth;
    for (let j = 0; j < depth; j++)
      m[dest + j] += Math.fround(m[vector + head + j] * scale);
  }
}

// The graph supplies a full additive mask and a broadcast multiplier per
// position. Neither the active positions nor the previous cache are implicit.
function attention(f, scores, q, base, count, kv) {
  return (m, y, { mask, slot }) => {
    const row = m.subarray(scores, scores + count);
    for (let h = 0; h < width; h += depth) {
      const key = base + h * count, value = key + width * count;
      if (kv) {
        update(m, key, kv.k, h, slot);
        update(m, value, kv.v, h, slot);
      }
      f.keys(4 * (q + h), 4 * key, 4 * scores, count);
      if (kv) for (let t = 0; t < count; t++) row[t] += mask[t];
      softmax(row);
      f.values(4 * scores, 4 * value, 4 * (y + h), count);
    }
  };
}

function product(f, x, w, b, n, k, residual) {
  return (m, y) => {
    if (k === inner) f.sparse(4 * x, 4 * w, 4 * b, 4 * y);
    else f.mv(4 * x, 4 * w, 4 * b, 4 * y, n, k);
    if (residual !== undefined)
      for (let j = 0; j < n; j++) m[y + j] += m[residual + j];
  };
}

function operations(f, alloc, read, steps) {
  function emit(count, run) {
    const out = alloc(count);
    steps.push({ out, run });
    return out;
  }
  const scores = alloc(context);
  const norm = normalization(emit, 1e-5);
  const table = pack(f.memory, alloc, read('dec.embed_tokens.weight', vocab, width), vocab, width, 32);
  return {
    table,
    normalize(x, key) {
      const pair = ['weight', 'bias'].map(part => read(key + '.' + part, width).slice());
      return norm(x, pair, 1);
    },
    linear(x, key, residual, n = width, k = width) {
      const w = key === 'out' ? table :
        pack(f.memory, alloc, read(key + '.weight', n, k), n, k, k === inner ? n : 32);
      const b = alloc(n, read(key + '.bias', n));
      return emit(n, product(f, x, w, b, n, k, residual));
    },
    attend(q, base, count, kv) {
      return emit(width, attention(f, scores, q, base, count, kv));
    },
  };
}

function block({ normalize, linear, attend }, x, i, past, cross) {
  const prefix = 'dec.layers.' + i + '.';
  const self = prefix + 'self_attn.', encoder = prefix + 'encoder_attn.';
  const a = normalize(x, prefix + 'input_layernorm');
  const q = linear(a, self + 'q_proj');
  const kv = { k: linear(a, self + 'k_proj'), v: linear(a, self + 'v_proj') };
  const joined = attend(q, past + 2 * i * capacity * width, capacity, kv);
  const y = linear(joined, self + 'o_proj', x);
  const b = normalize(y, prefix + 'post_attention_layernorm');
  const query = linear(b, encoder + 'q_proj');
  const memory = attend(query, cross + 2 * i * context * width, context);
  const z = linear(memory, encoder + 'o_proj', y);
  const hidden = linear(normalize(z, prefix + 'final_layernorm'), prefix + 'mlp.fc1', undefined, inner);
  return linear(hidden, prefix + 'mlp.fc2', z, width, inner);
}

function prepare(f, read) {
  const alloc = arena(f.memory), steps = [];
  const input = alloc(width), past = alloc(2 * layers * capacity * width);
  const cross = alloc(2 * layers * context * width);
  const op = operations(f, alloc, read, steps);
  let x = op.normalize(input, 'dec.embedding_layernorm');
  for (let i = 0; i < layers; i++) x = block(op, x, i, past, cross);
  const logits = op.linear(op.normalize(x, 'dec.norm'), 'out', undefined, vocab);
  return { input, past, cross, logits, steps, table: op.table };
}

export async function decoder(read) {
  const { instance } = await WebAssembly.instantiate(binary);
  const { input, past, cross, logits, steps, table } = prepare(instance.exports, read);
  const m = new Float32Array(instance.exports.memory.buffer);
  return {
    predict(feeds) {
      m.set(feeds.past, past);
      m.set(feeds.cross, cross);
      const row = table + (feeds.token & ~31) * width + (feeds.token & 31);
      for (let j = 0; j < width; j++) m[input + j] = m[row + j * 32] + feeds.pos[j];
      for (const { out, run } of steps) run(m, out, feeds);
      return {
        logits: m.slice(logits, logits + vocab),
        present: m.slice(past, past + 2 * layers * capacity * width),
      };
    },
  };
}
