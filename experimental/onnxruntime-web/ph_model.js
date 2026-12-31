// SPDX-License-Identifier: MIT
import { attention } from './ph_sdpa.js';
import { flowHead } from './ph_flow.js';
import { geluInPlace } from './rf_attention.js';
import { normalize } from './rf_norm.js';

const f = Math.fround;
const add = (x, y) => x.map((v, i) => v + y[i]);

function insertHead(out, offset, x, start, rot, row, rows) {
  if (!rot) {
    out.set(x.subarray(start, start + 64), offset);
    return;
  }
  for (let i = 0; i < 64; i++) {
    const j = row * 64 + i;
    const rotated = i < 32 ? -x[start + i + 32] : x[start + i - 32];
    out[offset + i] = f(x[start + i] * rot[j]) + f(rotated * rot[rows * 64 + j]);
  }
}

// Transpose the new rows into a fresh [8, past + rows, 64] cache. Previous
// keys are already rotated and must never be modified in the caller's tensor.
export function heads(x, rows, rot, past) {
  const prior = (past?.length ?? 0) / 8;
  const stride = prior + rows * 64;
  const out = new Float32Array(8 * stride);
  for (let h = 0; h < 8; h++) {
    for (let j = 0; j < prior; j++) out[h * stride + j] = past[h * prior + j];
    for (let r = 0; r < rows; r++)
      insertHead(out, h * stride + prior + r * 64, x, r * 512 + h * 64, rot, r, rows);
  }
  return out;
}

function norm(get, name) {
  const weight = get(name + '.weight'), bias = get(name + '.bias');
  return x => {
    const out = x.slice();
    normalize(out, 0, 0, weight, bias, out.length / 512, 512);
    return out;
  };
}

function block({ get, linear }, i, rows) {
  const id = 'model.layers.' + i;
  const input = norm(get, id + '.input_layernorm');
  const post = norm(get, id + '.post_attention_layernorm');
  const [q, k, v, o] = ['q', 'k', 'v', 'o'].map(p => linear(id + '.self_attn.' + p + '_proj', rows));
  const fc1 = linear(id + '.mlp.fc1', rows), fc2 = linear(id + '.mlp.fc2', rows);
  return (x, rot, past, cache) => {
    const u = input(x);
    const query = heads(q(u), rows, rot);
    const key = heads(k(u), rows, rot, past[2 * i]);
    const value = heads(v(u), rows, null, past[2 * i + 1]);
    cache.push(key, value);
    const context = attention(query, key, value, rows, key.length / 512);
    const residual = add(x, o(context));
    const hidden = fc1(post(residual));
    geluInPlace(hidden, 0, hidden.length);
    return add(residual, fc2(hidden));
  };
}

function prompt({ get, linear, rotation }) {
  const project = linear('model.audio_prompt_proj', 125);
  const words = get('model.embed_tokens.weight'), bos = get('bos'), rot = rotation();
  return (voice, ids) => {
    const x = new Float32Array(129 * 512);
    x.set(project(voice));
    for (let j = 0; j < 3; j++) {
      const start = ids[j] * 512;
      x.set(words.subarray(start, start + 512), (125 + j) * 512);
    }
    x.set(bos, 128 * 512);
    return { x, rot };
  };
}

function frame({ get, linear }) {
  const project = linear('model.audio_latent_proj'), condition = get('condition');
  return (last, rot) => ({ x: add(project(last), condition), rot });
}

export function generator(params, isPrompt) {
  const embed = isPrompt ? prompt(params) : frame(params);
  const layers = Array.from({ length: 6 }, (_, i) => block(params, i, isPrompt ? 129 : 1));
  const final = norm(params.get, 'model.norm');
  const score = params.linear('eos_head'), flow = flowHead(params.get, params.linear);
  return ([input, positions, past = []]) => {
    const { x, rot } = embed(input, positions);
    const cache = [];
    const hidden = layers.reduce((state, layer) => layer(state, rot, past, cache), x);
    const c = final(hidden.subarray(-512));
    // Projections reuse linear memory. Return independent results for every call.
    return { z: flow(c).slice(), eos: score(c).slice(), cache };
  };
}
