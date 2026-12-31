// SPDX-License-Identifier: MIT
import { resizeAxis } from '../vit_ref.js';

// BatchNorm operates on mel bins. The SDK arranges four consecutive
// 256-frame segments along the frequency axis before 4x4 patch projection.
export function patches(features, [gamma, beta, mean, variance]) {
  const scale = gamma.map((g, i) => g / Math.sqrt(variance[i] + 1e-5));
  const spec = features.map((x, i) => (x - mean[i % 64]) * scale[i % 64] + beta[i % 64]);
  const { idx, w } = resizeAxis(1001, 1024, { mode: 'cubic', ctm: 'align_corners' });
  const out = new Float32Array(65536);
  for (let t = 0; t < 1024; t++)
    for (let c = 0; c < 64; c++) {
      let value = 0;
      for (let j = t * 4; j < t * 4 + 4; j++) value += w[j] * spec[idx[j] * 64 + c];
      const row = (t >> 8) * 64 + c,
        col = t & 255;
      const patch = (row >> 2) * 64 + (col >> 2);
      out[patch * 16 + (row & 3) * 4 + (col & 3)] = value;
    }
  return out;
}

function embeddings(ids, weights) {
  const out = new Float32Array(ids.length * 768);
  for (let i = 0; i < ids.length; i++) {
    const word = Number(ids[i]) * 768;
    for (let j = 0; j < 768; j++)
      out[i * 768 + j] =
        weights.word[word + j] + weights.type[j] + weights.position[(i + 2) * 768 + j];
  }
  return out;
}

function text(ops, weights, ids) {
  let x = ops.norm(ops.input(embeddings(ids, weights)), weights.embedNorm, 1e-12);
  for (const layer of weights.text) {
    const qkv = layer.qkv.map((pair) => ops.linear(x, pair));
    const a = ops.textAttention(...qkv);
    const r = ops.norm(ops.linear(a, layer.out, x), layer.attNorm, 1e-12);
    x = ops.norm(
      ops.linear(ops.linear(r, layer.up, null, 'gelu'), layer.down, r),
      layer.norm,
      1e-12,
    );
  }
  return ops.first(x);
}

function audio(ops, weights, features) {
  const input = ops.input(patches(features, weights.batch));
  let x = ops.norm(ops.linear(input, weights.patch), weights.patchNorm);
  for (const [i, stage] of weights.stages.entries()) {
    const size = 64 >> i;
    for (const [j, layer] of stage.layers.entries()) {
      const z = ops.norm(x, layer.before);
      const qkv = layer.qkv.map((pair) => ops.linear(z, pair));
      const a = ops.windows(...qkv, layer.relative, size, j % 2 === 1);
      const r = ops.linear(a, layer.out, x);
      const h = ops.linear(ops.norm(r, layer.after), layer.up, null, 'gelu');
      x = ops.linear(h, layer.down, r);
    }
    if (stage.merge) {
      const combined = ops.merge(x, size, 96 << i);
      x = ops.linear(ops.norm(combined, stage.merge.norm), stage.merge.reduction);
    }
  }
  return ops.mean(ops.norm(x, weights.norm));
}

function project(ops, x, [one, two]) {
  return ops.linear(ops.linear(x, one, null, 'relu'), two);
}

export function encode(ops, weights, features, ids) {
  const outputs = { audio: project(ops, audio(ops, weights, features), weights.audioHead) };
  for (const [i, tokens] of ids.entries()) {
    const cls = text(ops, weights, tokens);
    outputs[i] = project(ops, ops.tanh(ops.linear(cls, weights.pool)), weights.textHead);
  }
  return outputs;
}

function normalize(x) {
  let sum = 0;
  for (const n of x) sum += n * n;
  if (!Number.isFinite(sum) || sum === 0 || x.length !== 512) throw Error('invalid CLAP embedding');
  return x.map((n) => n / Math.sqrt(sum));
}

export function results(Tensor, audio, rows, [scaleA, scaleT]) {
  const sound = normalize(audio),
    texts = new Float32Array(rows.length * 512);
  const scores = Float32Array.from(rows, (x, i) => {
    const row = normalize(x);
    texts.set(row, 512 * i);
    return row.reduce((sum, n, j) => sum + n * sound[j], 0);
  });
  return {
    logits_per_audio: new Tensor(
      'float32',
      scores.map((n) => n * scaleA),
      [1, rows.length],
    ),
    logits_per_text: new Tensor(
      'float32',
      scores.map((n) => n * scaleT),
      [rows.length, 1],
    ),
    text_embeds: new Tensor('float32', texts, [rows.length, 512]),
    audio_embeds: new Tensor('float32', sound, [1, 512]),
  };
}
