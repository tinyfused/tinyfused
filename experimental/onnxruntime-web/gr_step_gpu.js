// SPDX-License-Identifier: MIT
// One-token FP32 decoder for Granite Docling.
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import {
  attend, cache, cos, embed, mask, matrix, plane, positions, rms, rotate, sin, slot, swiglu, token, vocab,
} from './gr_step_gpu_shaders.js';

function snapshot({ id, past, cos: c, sin: s, mask: bias, slot: update }) {
  if (!Number.isInteger(id) || id < 0 || id >= vocab) throw Error('Granite token id');
  const data = new Float32Array(token + 4);
  function put(x, start, size) {
    if (!(x instanceof Float32Array) || x.byteLength !== size * 4) throw Error('Granite step shape');
    data.set(x, start);
  }
  put(past, 0, cache);
  put(c, cos, 64);
  put(s, sin, 64);
  put(bias, mask, positions);
  put(update, slot, positions);
  data[token] = id;
  return data;
}

// MatMul weights are [input, output]. Concatenate Q/K/V and gate/up
// projections as adjacent rows, transposing in cache-sized strips.
function pack(weight, key, depth, widths) {
  const packed = new Float32Array(depth * widths.reduce((a, b) => a + b));
  let base = 0;
  for (const [j, width] of widths.entries()) {
    const src = weight(key + j, width, depth);
    for (let p = 0; p < depth; p += 32)
      for (let i = 0; i < width; i++)
        for (let d = p; d < p + 32; d++) packed[base + i * depth + d] = src[d * width + i];
    base += width * depth;
  }
  return packed;
}

function build(weight, { allocate, dispatch, constant }) {
  const input = allocate(token + 4), output = allocate(cache + vocab);
  const x = allocate(576), residual = allocate(576), norm = allocate(576);
  const q = allocate(576), hidden = allocate(1536), projections = allocate(3072);
  const table = weight('dec.embed_tokens.weight', vocab, 576);
  const half = vocab / 2 * 576;
  const left = constant(table.subarray(0, half)), right = constant(table.subarray(half));
  dispatch(embed, [input, left, right, x], 3, 1);

  function normalize(src, name) {
    dispatch(rms, [src, weight(name + '.weight', 576, 1), norm], 1, 1);
  }
  function project(src, key, depth, widths, dest, skip) {
    const w = pack(weight, key, depth, widths);
    const args = [src, w, dest];
    if (skip) args.push(skip);
    dispatch(matrix(depth, !!skip), args, w.length / depth / 4, 1);
  }

  for (let i = 0; i < 30; i++) {
    const name = 'dec.layers.' + i + '.', k = i * 7;
    // Layer base in vec4s. Both shaders share it across all three KV heads.
    const offset = constant(Float32Array.of(i * 2 * plane / 4));
    normalize(x, name + 'input_layernorm');
    project(norm, k, 576, [576, 192, 192], projections);
    dispatch(rotate, [input, projections, offset, output, q], plane / 256, 1);
    dispatch(attend, [input, q, offset, output, norm], 9, 1);
    project(norm, k + 3, 576, [576], residual, x);
    normalize(residual, name + 'post_attention_layernorm');
    project(norm, k + 4, 576, [1536, 1536], projections);
    dispatch(swiglu, [projections, hidden], 6, 1);
    project(hidden, k + 6, 1536, [576], x, residual);
  }
  normalize(x, 'dec.norm');
  dispatch(matrix(576, false, true), [norm, left, output, right], vocab / 4, 1);
  return { input, output };
}

export async function decoder(weight, device) {
  return managed(device, async () => {
    const plan = await graph(device, ctx => build(weight, ctx));
    weight = undefined;
    return {
      async predict(step) {
        const data = await plan.predict(snapshot(step));
        return { logits: data.slice(cache), present: data.subarray(0, cache) };
      },
      dispose: plan.dispose,
    };
  });
}
