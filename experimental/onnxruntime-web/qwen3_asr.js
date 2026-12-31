// SPDX-License-Identifier: MIT
import { matrixFamily } from './matrix_plan.js';
import { reader, transpose } from './onnx.js';

// The audio tower uses transB=1 Gemms. Both backends consume K by N.
export function audioWeights(graph) {
  const param = reader(graph);
  function norm(key) {
    return [param(key + '.weight', 896), param(key + '.bias', 896)];
  }
  function linear(key, k = 896, n = 896) {
    return [transpose(param(key + '.weight', n, k), n, k), param(key + '.bias', n)];
  }
  function layer(_, i) {
    const name = 'layers.' + i + '.';
    const att = name + 'self_attn.';
    return {
      first: norm(name + 'self_attn_layer_norm'),
      q: linear(att + 'q_proj'),
      k: linear(att + 'k_proj'),
      v: linear(att + 'v_proj'),
      out: linear(att + 'out_proj'),
      second: norm(name + 'final_layer_norm'),
      expand: linear(name + 'fc1', 896, 3584),
      reduce: linear(name + 'fc2', 3584, 896),
    };
  }
  return {
    layers: Array.from({ length: 18 }, layer),
    final: norm('ln_post'),
    proj1: linear('proj1'),
    proj2: linear('proj2', 896, 1024),
  };
}

export function shards(graph) {
  const products = graph.node.filter((n) => n.opType === 'MatMul');
  if (products.length !== 8) throw Error('Qwen3 ASR vocabulary shards');
  const param = reader(graph);
  return products.map((n) => param(n.input[1], 1024, 18992));
}

export const stages = {
  audio: {
    input: [96, 896], output: [96, 1024], limit: 1024, weights: audioWeights,
    wasm: async () => (await import('./qa_simd.js')).audio,
    webgpu: async () => (await import('./qa_gpu.js')).audio,
  },
  head: {
    input: [1, 1024], output: [1, 151936], limit: 1024, weights: shards,
    wasm: async () => (await import('./qa_head.js')).simd,
    webgpu: async () => (await import('./qa_head.js')).gpu,
  },
};

export const { plan, compile } = matrixFamily('Qwen3 ASR', stages);
