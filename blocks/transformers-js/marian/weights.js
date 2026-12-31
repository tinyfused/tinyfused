// SPDX-License-Identifier: MIT
import { readModel } from '../onnx_graph.js';

const digests = {
  encoder_model: '21bd75239e95412a523b993467781d902d4b14e86e49422ffabfe48e15ed3ca1',
  decoder_model_merged: 'bea9bca485118db5f5300bd1c77e8e07c9163215b9b5e1cf36d1e81b39cb57cb',
};

// The decoder's full branch projects the encoder K/V. Follow that branch
// to the shared initializer names instead of relying on MatMul numbering.
function stack(graph, decoder) {
  const branch = decoder ? graph.nodes.find((n) => n.op === 'If').attrs.else_branch : graph;
  const key = name => graph.inits.get(name + (decoder ? '_merged_0' : '')).data;
  const tensor = name => key((decoder ? 'model.decoder.' : '') + name);
  function layer(i) {
    const base = 'layers.' + i + '.';
    const norm = (name) => [tensor(base + name + '.weight'), tensor(base + name + '.bias')];
    const linear = (name) => {
      const path = '/layers.' + i + '/' + name.replace('.', '/') + '/MatMul';
      const node = branch.nodes.find((n) => n.name.endsWith(path));
      return [graph.inits.get(node.in[1]).data, tensor(base + name + '.bias')];
    };
    const attention = (name) => ({
      q: linear(name + '.q_proj'),
      k: linear(name + '.k_proj'),
      v: linear(name + '.v_proj'),
      out: linear(name + '.out_proj'),
      norm: norm(name + '_layer_norm'),
    });
    return {
      self: attention('self_attn'),
      cross: decoder ? attention('encoder_attn') : null,
      up: linear('fc1'),
      down: linear('fc2'),
      norm: norm('final_layer_norm'),
    };
  }
  return {
    table: key(decoder ? 'model.shared.weight' : 'embed_tokens.weight'),
    position: tensor('embed_positions.weight'),
    bias: decoder ? key('final_logits_bias') : null,
    layers: Array.from({ length: 6 }, (_, i) => layer(i)),
  };
}

export async function loadStack(file, bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('') !== digests[file])
    throw Error('Unqualified MarianMT export ' + file);
  return stack(readModel(bytes), file === 'decoder_model_merged');
}
