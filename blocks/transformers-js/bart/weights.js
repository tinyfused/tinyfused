// SPDX-License-Identifier: MIT
import { readModel } from '../onnx_graph.js';

const digest = '13076f39cd0ff9c61aa05977097fda4815f90681f57fdc71a6e8c69e425b303f';

function stack(names, tensor, side) {
  const base = 'model.' + side;
  const pair = (name) => [tensor(name + '.weight'), tensor(name + '.bias')];
  const layers = Array.from({ length: 12 }, (_, i) => {
    const prefix = base + '.layers.' + i + '.';
    const path = '/model/' + side + '/layers.' + i + '/';
    // The ONNX export gives anonymous MatMul tensors generated names.
    // Use the projection's incoming edge to find its [in, out] matrix.
    const linear = (key) => [
      tensor(names.get(path + key.replaceAll('.', '/') + '/MatMul')),
      tensor(prefix + key + '.bias'),
    ];
    const norm = (key) => pair(prefix + key);
    const attention = (key) => ({
      q: linear(key + '.q_proj'),
      k: linear(key + '.k_proj'),
      v: linear(key + '.v_proj'),
      out: linear(key + '.out_proj'),
      norm: norm(key + '_layer_norm'),
    });
    return {
      self: attention('self_attn'),
      cross: side === 'decoder' ? attention('encoder_attn') : null,
      up: linear('fc1'),
      down: linear('fc2'),
      norm: norm('final_layer_norm'),
    };
  });
  return {
    layers,
    position: tensor(base + '.embed_positions.weight'),
    norm: pair(base + '.layernorm_embedding'),
  };
}

export async function readWeights(bytes) {
  if (bytes.byteLength !== 1630252125) throw Error('BART export size');
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('') !== digest)
    throw Error('BART export digest');
  const graph = readModel(bytes);
  const names = new Map(graph.nodes.filter((n) => n.op === 'MatMul').map((n) => [n.name, n.in[1]]));
  const tensor = (key) => graph.inits.get(key).data;
  const head = (key) =>
    ['weight', 'bias'].map((part) => tensor('classification_head.' + key + '.' + part));
  return {
    table: tensor('model.shared.weight'),
    encoder: stack(names, tensor, 'encoder'),
    decoder: stack(names, tensor, 'decoder'),
    dense: head('dense'),
    logits: head('out_proj'),
  };
}
