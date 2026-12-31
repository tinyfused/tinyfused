// SPDX-License-Identifier: MIT
import { decoder } from './gd_layout.js';
import { recycled } from './recycled.js';
import { encoder } from './simd_encoder.js';
import { simdSession } from './simd_graph.js';
import { activations } from './simd_linear.js';
import { binary } from './vg_kernel.js';

const { sigmoid } = activations;

const softplus = (v) => Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v)));

function dot(m, a, b, depth) {
  let sum = 0;
  for (let j = 0; j < depth; j++) sum += m[a + j] * m[b + j];
  return sum;
}

// The recurrent state is a sum over earlier tokens of key times update. Its
// decay between two tokens is the product of the rates in between. For a
// short prompt it is cheaper to keep the updates than the square state.
function readHead(m, { q, k, v, out }, erased, written, { layout: { tokens, width, epsilon }, recurrent: { depth, mixed } }) {
  const updates = new Float64Array(tokens * depth), read = new Float64Array(depth);
  const norms = Array.from({ length: tokens }, (_, t) => Math.sqrt(dot(m, k + t * mixed, k + t * mixed, depth) + epsilon));
  for (let t = 0; t < tokens; t++) {
    const query = q + t * mixed, key = k + t * mixed, update = updates.subarray(t * depth, (t + 1) * depth);
    const scale = 1 / Math.sqrt((dot(m, query, query, depth) + epsilon) * depth);
    for (let j = 0; j < depth; j++) update[j] = m[v + t * mixed + j];
    read.fill(0);
    for (let s = 0; s < t; s++) {
      const decay = Math.exp(erased[t] - erased[s]) / norms[s];
      const known = dot(m, key, k + s * mixed, depth) * decay / norms[t], wanted = dot(m, query, k + s * mixed, depth) * decay;
      for (let j = 0; j < depth; j++) {
        update[j] -= known * updates[s * depth + j];
        read[j] += wanted * updates[s * depth + j];
      }
    }
    const wanted = dot(m, query, key, depth) / norms[t];
    for (let j = 0; j < depth; j++) {
      update[j] *= written[t];
      m[out + t * width + j] = (read[j] + wanted * update[j]) * scale;
    }
  }
}

function gatedOps({ emit }, model) {
  const { tokens, width } = model.layout;
  const { heads, shared, keys, depth, mixed, taps: reach } = model.recurrent;
  return {
    // A causal filter over the last tokens of each channel, then SiLU.
    convolve(x, taps) {
      return emit(tokens * mixed, (m, out) => {
        for (let i = 0; i < tokens * mixed; i++) {
          let sum = 0;
          for (let j = Math.max(0, reach - 1 - Math.floor(i / mixed)); j < reach; j++)
            sum += m[x + i - (reach - 1 - j) * mixed] * taps[j * mixed + i % mixed];
          m[out + i] = sum * sigmoid(sum);
        }
      });
    },
    delta(x, erase, write, rate) {
      return emit(tokens * width, (m, out) => {
        for (let h = 0; h < heads; h++) {
          const at = (start) => Array.from({ length: tokens }, (_, t) => m[start + t * heads + h]);
          let log = 0;
          const erased = at(erase).map((v) => (log -= rate[h] * softplus(v)));
          const q = x + Math.floor(h / shared) * depth, v = x + 2 * keys + h * depth;
          readHead(m, { q, k: q + keys, v, out: out + h * depth }, erased, at(write).map(sigmoid), model);
        }
      });
    },
    sigmoidGate(x, gate) {
      return emit(tokens * width, (m, out) => {
        for (let i = 0; i < tokens * width; i++) m[out + i] = m[x + i] * sigmoid(m[gate + i]);
      });
    },
  };
}

// A session for the layers that `decode` composes.
export function decoderSession(model, decode) {
  const { layout, size } = model;
  function build(f, reserve, steps, weights) {
    const { allocate, repeat } = recycled(reserve);
    const ops = encoder(f, allocate, steps, layout);
    const input = reserve(size);
    const layers = decoder({ ...ops, ...gatedOps(ops, model) }, model);
    return { input, output: decode(layers, repeat, input, weights), count: size };
  }
  return simdSession(build, model.snapshot, binary);
}
