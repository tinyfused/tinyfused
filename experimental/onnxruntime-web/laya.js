// SPDX-License-Identifier: MIT
import { matrixFamily } from './matrix_plan.js';
import { reader, withConstants } from './onnx.js';

const shape = [1, 128, 1024];

export function layerWeights(nodes, lookup, block, i) {
  const prefix = 'layers.' + i;
  const position = 7 * block + i;
  const weight = (op, ...dims) => lookup(nodes.get('/' + prefix + '/' + op).input[1], ...dims);
  return {
    attnNorm: position === 0 ? null : lookup(prefix + '.attn_norm.weight', 1024),
    mlpNorm: lookup(prefix + '.mlp_norm.weight', 1024),
    qkv: weight('attn/Wqkv/MatMul', 1024, 3072),
    out: weight('attn/Wo/MatMul', 1024, 1024),
    up: weight('mlp/Wi/MatMul', 1024, 5248),
    down: weight('mlp/Wo/MatMul', 2624, 1024),
    cos: weight('attn/Mul', 1, 1, 128, 64),
    sin: weight('attn/Mul_1', 1, 1, 128, 64),
    local: position % 3 !== 0,
  };
}

export function blockWeights(graph, block) {
  const nodes = new Map(graph.node.map((n) => [n.name, n]));
  const lookup = reader(withConstants(graph));
  return Array.from({ length: 7 }, (_, i) => layerWeights(nodes, lookup, block, i));
}

// The four graphs share a contract. The block number selects local attention.
export const stages = [0, 1, 2, 3].map((block) => ({
  input: shape, output: shape, limit: 32768, weights: (graph) => blockWeights(graph, block),
  wasm: async () => (await import('./ly_simd.js')).stage,
  webgpu: async () => (await import('./ly_gpu.js')).stage,
}));

export const { plan, compile } = matrixFamily('Laya', stages);
