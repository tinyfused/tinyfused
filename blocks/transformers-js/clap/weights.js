// SPDX-License-Identifier: MIT
import { readModel } from '../onnx_graph.js';

const digest = 'a8cbfb96dda10259964e678c1557466f925001f66b8cd1b24c84bd88b0f84345';
const audio = 'audio_model.audio_encoder.';

// Recover anonymous MatMul weights from their consumers' named biases.
// Gemm and Conv weights instead use an output-major layout in this export.
function projections(graph) {
  const sources = new Map(
    graph.nodes.filter((n) => n.op === 'MatMul').map((n) => [n.out[0], n.in[1]]),
  );
  const names = new Map();
  for (const node of graph.nodes) {
    if (node.op !== 'Add') continue;
    const bias = node.in.find((key) => key.endsWith('.bias'));
    const output = node.in.find((key) => sources.has(key));
    if (bias && output) names.set(bias.slice(0, -5), sources.get(output));
  }
  return names;
}

function transpose(w, n) {
  const k = w.length / n,
    result = new Float32Array(w.length);
  for (let i = 0; i < k; i++) for (let j = 0; j < n; j++) result[i * n + j] = w[j * k + i];
  return result;
}

export async function readWeights(bytes) {
  if (bytes.byteLength !== 619128635) throw Error('CLAP export size');
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('') !== digest)
    throw Error('CLAP export digest');
  const graph = readModel(bytes);
  const names = projections(graph);
  function tensor(key) {
    const t = graph.inits.get(key);
    if (!(t?.data instanceof Float32Array)) throw Error('CLAP tensor ' + key);
    return t.data;
  }
  const pair = (key) => [tensor(key + '.weight'), tensor(key + '.bias')];
  function linear(key) {
    if (names.has(key)) return [tensor(names.get(key)), tensor(key + '.bias')];
    const [w, b] = pair(key);
    return [transpose(w, b.length), b];
  }
  function block(prefix) {
    const map = (key) => linear(prefix + key);
    return {
      qkv: ['query', 'key', 'value'].map((key) => map('attention.self.' + key)),
      out: map('attention.output.dense'),
      up: map('intermediate.dense'),
      down: map('output.dense'),
    };
  }
  const text = Array.from({ length: 12 }, (_, i) => {
    const prefix = 'text_model.encoder.layer.' + i + '.';
    return {
      ...block(prefix),
      attNorm: pair(prefix + 'attention.output.LayerNorm'),
      norm: pair(prefix + 'output.LayerNorm'),
    };
  });
  // This digest fixes the twelve relative biases and the three patch
  // reductions in stage order. Only reductions lack a named bias.
  const entries = [...graph.inits.keys()];
  const relative = entries.filter((k) => k.startsWith('onnx::Add_'));
  const named = new Set(names.values());
  const reductions = entries.filter((k) => k.startsWith('onnx::MatMul_') && !named.has(k));
  if (relative.length !== 12 || reductions.length !== 3)
    throw Error('CLAP projection count ' + reductions.length);
  const stages = [2, 2, 6, 2].map((depth, i) => {
    const prefix = audio + 'layers.' + i + '.';
    const layers = Array.from({ length: depth }, (_, j) => {
      const key = prefix + 'blocks.' + j + '.';
      return {
        ...block(key),
        before: pair(key + 'layernorm_before'),
        after: pair(key + 'layernorm_after'),
        relative: tensor(relative.shift()),
      };
    });
    const merge =
      i === 3
        ? null
        : {
            norm: pair(prefix + 'downsample.norm'),
            reduction: [tensor(reductions[i]), new Float32Array(192 << i)],
          };
    return { layers, merge };
  });
  const embedding = 'text_model.embeddings.';
  const head = (key) => [linear(key + '_projection.linear1'), linear(key + '_projection.linear2')];
  return {
    scales: ['a', 't'].map((k) => Math.exp(tensor('logit_scale_' + k)[0])),
    text,
    word: tensor(embedding + 'word_embeddings.weight'),
    position: tensor(embedding + 'position_embeddings.weight'),
    type: tensor(embedding + 'token_type_embeddings.weight'),
    embedNorm: pair(embedding + 'LayerNorm'),
    pool: linear('text_model.pooler.dense'),
    textHead: head('text'),
    batch: [
      ...pair(audio + 'batch_norm'),
      tensor(audio + 'batch_norm.running_mean'),
      tensor(audio + 'batch_norm.running_var'),
    ],
    patch: linear(audio + 'patch_embed.proj'),
    patchNorm: pair(audio + 'patch_embed.norm'),
    stages,
    norm: pair(audio + 'norm'),
    audioHead: head('audio'),
  };
}
