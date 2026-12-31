// SPDX-License-Identifier: MIT
import { linearWeights, reader } from './onnx.js';

// Read on demand. The decoder contains a second, transposed copy of the
// tied embedding that the token kernels do not need to materialize.
export function decoderWeights(graph) {
  const read = reader(graph);
  const matrices = graph.initializer
    .map((t) => t.name)
    .filter((k) => /^onnx::MatMul_\d+$/.test(k))
    .sort((a, b) => Number(a.split('_')[1]) - Number(b.split('_')[1]));
  if (matrices.length !== 211) throw Error('Granite decoder projections');
  return (key, n, d) => {
    if (typeof key === 'number') return read(matrices[key], d, n);
    return d === 1 ? read(key, n) : read(key, n, d);
  };
}

function patches(read) {
  const name = 'model.embeddings.patch_embedding';
  const conv = read(name + '.weight', 768, 3, 16, 16);
  const matrix = new Float32Array(conv.length);
  for (let column = 0; column < 768; column++)
    for (let row = 0; row < 768; row++) matrix[row * 768 + column] = conv[column * 768 + row];
  return [matrix, read(name + '.bias', 768)];
}

export function visionWeights(graph) {
  const read = reader(graph);
  const { weights } = linearWeights(graph.node);
  const norm = (key) => [read(key + '.weight', 768), read(key + '.bias', 768)];
  function affine(key, k = 768, n = 768) {
    const bias = key + '.bias';
    return [read(weights.get(bias), k, n), read(bias, n)];
  }
  function layer(_, i) {
    const name = 'model.encoder.layers.' + i + '.';
    const attention = name + 'self_attn.';
    return {
      first: norm(name + 'layer_norm1'),
      q: affine(attention + 'q_proj'),
      k: affine(attention + 'k_proj'),
      v: affine(attention + 'v_proj'),
      out: affine(attention + 'out_proj'),
      second: norm(name + 'layer_norm2'),
      expand: affine(name + 'mlp.fc1', 768, 3072),
      reduce: affine(name + 'mlp.fc2', 3072, 768),
    };
  }
  return {
    patch: patches(read),
    pos: read('pos', 1, 1024, 768),
    layers: Array.from({ length: 12 }, layer),
    final: norm('model.post_layernorm'),
  };
}
