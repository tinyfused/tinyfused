// SPDX-License-Identifier: MIT
import { readModel } from '../onnx_graph.js';
import { prepareToken } from './token.js';
import { kernel } from './stem.js';

export async function graphs(name, bytes, digest) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (v) => v.toString(16).padStart(2, '0')).join('') !== digest)
    throw Error('Moonshine digest mismatch for ' + name);
  return readModel(bytes);
}

// The merged decoder keeps its first-step cross K/V in the no-cache branch.
// Shared matrices live on the outer graph. Resolve both by node, never by ordinal.
export function unpack(graph, decoder, config, gemv) {
  const branch = decoder ? graph.nodes.find((n) => n.op === 'If').attrs.else_branch : graph;
  const nodes = new Map(branch.nodes.map((n) => [n.name, n]));
  const prefix = decoder ? 'model.decoder.' : '';
  const suffix = decoder ? '_merged_0' : '';
  const init = (name) => branch.inits.get(name) ?? graph.inits.get(name);
  const read = (name) => init(prefix + name + suffix).data;
  const input = (path) => init(nodes.get(path).in[1]);
  function layer(i) {
    const base = 'layers.' + i;
    const norm = (name) => read(base + '.' + name + '.weight');
    function projection(name) {
      const path = (decoder ? '/model/decoder/' : '/') + base + '/' + name + '/MatMul';
      const { data: matrix, dims } = input(path);
      const bias = name.startsWith('mlp/') ? read(base + '.' + name.replace('/', '.') + '.bias') : null;
      const weights = { matrix, bias, cols: dims[1] };
      if (!decoder || name === 'encoder_attn/k_proj' || name === 'encoder_attn/v_proj') return weights;
      return { token: prepareToken(gemv, weights) };
    }
    function attention(name) {
      const proj = (key) => projection(name + '/' + key);
      return { q: proj('q_proj'), k: proj('k_proj'), v: proj('v_proj'), out: proj('dense') };
    }
    return {
      self: attention('self_attn'),
      cross: decoder ? attention('encoder_attn') : null,
      input: norm('input_layernorm'),
      post: norm('post_attention_layernorm'),
      final: decoder ? norm('final_layernorm') : null,
      up: projection(decoder ? 'mlp/up_proj' : 'mlp/fc1'),
      down: projection(decoder ? 'mlp/down_proj' : 'mlp/fc2'),
    };
  }
  function conv(name, channels, taps, stride) {
    return {
      channels,
      taps,
      stride,
      matrix: kernel(read(name + '.weight'), channels, taps),
      bias: name === 'conv1' ? null : read(name + '.bias'),
    };
  }
  const stack = {
    layers: Array.from({ length: config.L }, (_, i) => layer(i)),
    norm: read(decoder ? 'norm.weight' : 'layer_norm.weight'),
  };
  if (decoder) return { ...stack, table: read('embed_tokens.weight') };
  return {
    ...stack,
    scale: input('/groupnorm/Mul').data,
    bias: input('/groupnorm/Add').data,
    conv1: conv('conv1', 1, 127, 64),
    conv2: conv('conv2', config.H, 7, 3),
    conv3: conv('conv3', 2 * config.H, 3, 2),
  };
}
