// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { reader } from './onnx.js';
import { read, bounded, tensor } from './tensor_data.js';

const history = [4, 2, 4, 64, 128];
const shapes = { token: [1], position: [1], cross: [4, 2, 8, 126, 128], cm: [126], history };
const projections = ['q', 'k', 'v', 'so', 'cq', 'co', 'gate', 'up', 'down'];
const norms = {
  ln1: 'input_layernorm',
  ln2: 'post_attention_layernorm',
  ln3: 'final_layernorm',
  sq: 'self_attn.q_norm',
  sk: 'self_attn.k_norm',
  cn: 'encoder_attn.q_norm',
};

// For this pinned export the last MatMul is the transposed tied embedding.
// Read the embedding once in lookup order for both the input and the head.
function parameters(graph) {
  const names = new Map([
    ['emb', 'd.embed_tokens.weight'],
    ['final', 'd.norm.weight'],
  ]);
  const matrices = graph.node.filter(
    (n) => n.opType === 'MatMul' && n.input[1].startsWith('onnx::MatMul_'),
  );
  if (matrices.length !== 4 * projections.length + 1) throw Error('Cohere projections');
  for (let i = 0; i < 4; i++) {
    projections.forEach((key, j) => names.set(i + key, matrices[i * projections.length + j].input[1]));
    for (const [key, path] of Object.entries(norms))
      names.set(i + key, 'd.layers.' + i + '.' + path + '.weight');
  }
  return names;
}

function weights(graph) {
  const names = parameters(graph);
  const get = reader(graph);
  const rotary = graph.node
    .filter((n) => n.opType === 'Constant' && ['/Constant', '/Constant_2'].includes(n.name))
    .map((n) => ({ ...n.attribute[0].t, name: n.name }));
  const table = reader({ initializer: rotary });
  return (key, n, d) => {
    if (key === 'cos' || key === 'sin')
      return table(key === 'cos' ? '/Constant' : '/Constant_2', 1, n, d);
    if (key === 'emb') return get(names.get(key), n, d);
    return d === undefined ? get(names.get(key), n) : get(names.get(key), d, n);
  };
}

function indices(state) {
  const token = state.token[0],
    position = state.position[0];
  if (token < 0 || token >= 16384 || position < 0 || position >= 64) return;
  return { ...state, token, position };
}

export function stepInputs(Tensor, feeds) {
  const state = read(Tensor, feeds, shapes, 'token', 'position');
  if (!state || !bounded(state.cross, 1024) || !bounded(state.history, 1024)) return;
  if (!state.cm.includes(0) || !state.cm.every((v) => v === 0 || v === -10000)) return;
  return indices(state);
}

export function stepPlan(Tensor, backend, kernel) {
  return {
    backend,
    readInputs: stepInputs.bind(null, Tensor),
    dispose: kernel.dispose,
    async run(state) {
      const { logits, next } = await kernel.predict(state);
      return {
        logits: tensor(Tensor, 'Cohere logits', logits, [16384]),
        next: tensor(Tensor, 'Cohere next', next, history),
      };
    },
  };
}

export async function compile(Tensor, bytes, backend, env) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const gpu = backend === 'webgpu';
  const module = gpu ? await import('./co_step_gpu.js') : await import('./co_step_simd.js');
  const device = gpu ? await env.webgpu.device : undefined;
  return stepPlan(Tensor, backend, await module.decoder(weights(graph), device));
}
