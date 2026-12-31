// SPDX-License-Identifier: MIT
import { readModel } from '../onnx_graph.js';

const digests = {
  encoder_model: 'd5024b9140abf1acae1f14621a1dedac8d780e3ecb5ff35abf547e7804135109',
  decoder_model_merged: 'e7366705cc2418efb8211fce9aea2050845edff8c74066903d608c024e54fa6d',
};

// The merged decoder shares and renames tensors between its two If branches.
// Follow edges in the full branch, never initializer order or numeric suffixes.
function stack(graph, decoder) {
  const path = decoder ? '/decoder/' : '/',
    prefix = decoder ? 'decoder.' : '',
    suffix = decoder ? '_merged_0' : '';
  const branch = decoder ? graph.nodes.find((n) => n.op === 'If').attrs.else_branch : graph;
  const byName = new Map(branch.nodes.map((n) => [n.name, n]));
  const weight = (name) => graph.inits.get(name).data;
  const vector = (name) => weight(prefix + name + '.weight' + suffix);
  function block(i, j, kind, keys) {
    const layer = 'block.' + i + '.layer.' + j;
    const out = { norm: vector(layer + '.layer_norm') };
    const base = path + layer.replace('.layer.', '/layer.') + '/' + kind + '/';
    for (const key of keys) out[key] = weight(byName.get(base + key + '/MatMul').in[1]);
    return out;
  }
  const projections = ['q', 'k', 'v', 'o'];
  const layers = Array.from({ length: 6 }, (_, i) => ({
    self: block(i, 0, 'SelfAttention', projections),
    cross: decoder ? block(i, 1, 'EncDecAttention', projections) : null,
    ff: block(i, decoder ? 2 : 1, 'DenseReluDense', ['wi', 'wo']),
  }));
  return {
    layers,
    table: weight(decoder ? 'shared.weight_merged_0' : 'embed_tokens.weight'),
    norm: vector('final_layer_norm'),
    relative: vector('block.0.layer.0.SelfAttention.relative_attention_bias'),
  };
}

export async function loadStack(file, bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const digest = Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('');
  if (digest !== digests[file]) throw Error('Unqualified T5 export ' + file);
  return stack(readModel(bytes), file === 'decoder_model_merged');
}
