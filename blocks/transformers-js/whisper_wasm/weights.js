// SPDX-License-Identifier: MIT
import { readModel } from '../onnx_graph.js';

const digests = {
  encoder_model: 'a9f3b752833b49e880dec91ee5b6d936112be7c3ea07c221024ba493439f46fe',
  decoder_model_merged: '514903744bb1b45803ec571af99b31110491c6f77b0a154825866995fb124b73',
};

// ONNX stores convolution filters [out, in, time]. Our SIMD tile consumes
// a flattened [time, in] window and a [time * in, out] matrix.
function convolution(read, name, channels) {
  const src = read(name + '.weight');
  const matrix = new Float32Array(src.length);
  for (let o = 0; o < 512; o++)
    for (let c = 0; c < channels; c++)
      for (let t = 0; t < 3; t++) matrix[(t * channels + c) * 512 + o] = src[(o * channels + c) * 3 + t];
  return { matrix, bias: read(name + '.bias') };
}
function unpack(graph, decoder) {
  const branch = decoder ? graph.nodes.find((n) => n.op === 'If').attrs.else_branch : graph;
  const byName = new Map(branch.nodes.map((n) => [n.name, n]));
  const prefix = decoder ? 'model.decoder.' : '';
  const suffix = decoder ? '_merged_0' : '';
  const read = (name) => graph.inits.get(prefix + name + suffix).data;
  const norm = (name) => [read(name + '.weight'), read(name + '.bias')];
  function layer(i) {
    const base = 'layers.' + i;
    function projection(name) {
      const path = (decoder ? '/model/decoder/' : '/') + base + '/' + name + '/MatMul';
      const matrix = graph.inits.get(byName.get(path).in[1]).data;
      const bias = name.endsWith('/k_proj') ? null : read(base + '.' + name.replace('/', '.') + '.bias');
      return { matrix, bias };
    }
    function attention(name) {
      const proj = (key) => projection(name + '/' + key + '_proj');
      return {
        norm: norm(base + '.' + name + '_layer_norm'),
        q: proj('q'),
        k: proj('k'),
        v: proj('v'),
        out: proj('out'),
      };
    }
    return {
      self: attention('self_attn'),
      cross: decoder ? attention('encoder_attn') : null,
      norm: norm(base + '.final_layer_norm'),
      up: projection('fc1'),
      down: projection('fc2'),
    };
  }
  const stack = {
    layers: Array.from({ length: 6 }, (_, i) => layer(i)),
    positions: read('embed_positions.weight'),
    norm: norm('layer_norm'),
  };
  return decoder
    ? { ...stack, table: read('embed_tokens.weight') }
    : { ...stack, conv1: convolution(read, 'conv1', 80), conv2: convolution(read, 'conv2', 512) };
}

export async function weights(name, bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (v) => v.toString(16).padStart(2, '0')).join('') !== digests[name])
    throw Error('Whisper Base digest mismatch for ' + name);
  return unpack(readModel(bytes), name === 'decoder_model_merged');
}
