// SPDX-License-Identifier: MIT
import { matrixFamily } from './matrix_plan.js';
import { reader, transpose, withConstants } from './onnx.js';
import { shapes } from './qv_layout.js';

const columns = 31040;

export function headShards(graph) {
  const products = graph.node.filter((n) => n.opType === 'MatMul');
  if (products.length !== 2) throw Error('Qwen3.5 vocabulary shards');
  const param = reader(graph);
  return products.map((n) => param(n.input[1], 1024, columns));
}

export function visionWeights(graph) {
  const param = reader(withConstants(graph));
  const norm = (key) => [param(key + '.weight', 768), param(key + '.bias', 768)];
  // Gemm stores [output, input]. Both backends consume [input, output].
  function linear(key, k, n, weight = key + '.weight') {
    return [transpose(param(weight, n, k), n, k), param(key + '.bias', n)];
  }
  function qkv(key) {
    const w = param(key + '.weight', 2304, 768), b = param(key + '.bias', 2304);
    return [0, 1, 2].map((i) => [
      transpose(w.subarray(i * 768 * 768, (i + 1) * 768 * 768), 768, 768), b.slice(i * 768, (i + 1) * 768),
    ]);
  }
  function layer(_, i) {
    const key = 'model.blocks.' + i + '.';
    const [q, k, v] = qkv(key + 'attn.qkv');
    return {
      first: norm(key + 'norm1'), q, k, v, out: linear(key + 'attn.proj', 768, 768),
      second: norm(key + 'norm2'),
      expand: linear(key + 'mlp.linear_fc1', 768, 3072), reduce: linear(key + 'mlp.linear_fc2', 3072, 768),
    };
  }
  const [embed] = graph.node.filter((n) => n.opType === 'Gemm');
  return {
    patch: linear('model.patch_embed.proj', 1536, 768, embed.input[1]),
    // The fixed image grid folds the positions into constants.
    pos: param('/Constant_output_0', 256, 768),
    cos: param('/blocks.0/attn/Constant_5_output_0', 256, 1, 64),
    sin: param('/blocks.0/attn/Constant_14_output_0', 256, 1, 64),
    layers: Array.from({ length: 12 }, layer),
    final: norm('model.merger.norm'),
    merge1: linear('model.merger.linear_fc1', 3072, 3072),
    merge2: linear('model.merger.linear_fc2', 3072, 1024),
  };
}

const vocabulary = async () => (await import('./qa_head.js')).vocabulary(columns, 2);

export const stages = {
  vision: {
    input: shapes.x, output: shapes.y, limit: 1, weights: visionWeights,
    wasm: async () => (await import('./qv_simd.js')).vision,
    webgpu: async () => (await import('./qv_gpu.js')).vision,
  },
  head: {
    input: [1, 1024], output: [1, 2 * columns], limit: 1024, weights: headShards,
    wasm: async () => (await vocabulary()).simd,
    webgpu: async () => (await vocabulary()).gpu,
  },
};

export const { plan, compile } = matrixFamily('Qwen3.5', stages);
