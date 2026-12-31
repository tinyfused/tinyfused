// SPDX-License-Identifier: MIT
// W12 Wav2Vec2 Base 960h. All dimensions and parameter names are fixed by the ONNX digest.
import proto from 'onnx-proto';
import { floats, linearWeights } from './onnx.js';

export const layout = { tokens: 164, width: 768, depth: 64, epsilon: 1e-5 };

function parameters(bytes) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const { weights } = linearWeights(graph.node);
  const tensors = new Map(graph.initializer.map((t) => [t.name, t]));
  const read = (name) => floats(tensors.get(name));
  const get = (name) => read('net.wav2vec2.' + name);
  function projection(key) {
    const bias = key === 'lm_head' ? 'net.lm_head.bias' : 'net.wav2vec2.' + key + '.bias';
    return [read(weights.get(bias)), read(bias)];
  }
  return {
    projection,
    get,
    pair: (key) => [get(key + '.weight'), get(key + '.bias')],
    scale: [read('onnx::Mul_1280'), read('onnx::Add_1281')],
  };
}

// [out, in, time] to [time, in, out]. The first window pads 10 taps to 12.
export function filters(raw, outputs, inputs, taps, stride = taps) {
  const packed = new Float32Array(stride * inputs * outputs);
  for (let o = 0; o < outputs; o++)
    for (let d = 0; d < inputs; d++)
      for (let t = 0; t < taps; t++)
        packed[(t * inputs + d) * outputs + o] = raw[(o * inputs + d) * taps + t];
  return packed;
}

// Weight norm is over every channel in all groups, separately for each tap.
export function positionWeights(raw, gain, depth) {
  const taps = gain.length;
  const ss = new Float64Array(taps);
  for (let i = 0; i < raw.length; i++) ss[i % taps] += raw[i] * raw[i];
  for (let t = 0; t < taps; t++) ss[t] = gain[t] / Math.sqrt(ss[t]);
  const size = depth * depth * taps;
  const result = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i += size) {
    const group = filters(raw.subarray(i, i + size), depth, depth, taps);
    for (let j = 0; j < size; j++)
      result[i + j] = group[j] * ss[Math.floor(j / (depth * depth))];
  }
  return result;
}

export function features(g, p, input) {
  const conv = (i) => p.get('feature_extractor.conv_layers.' + i + '.conv.weight');
  const first = filters(conv(0), 512, 1, 10, 12);
  const stem = g.linear(g.windows(input), [first, new Float32Array(512)], 10559);
  let x = g.standardize(stem, p.scale);
  let rows = 10559;
  for (let i = 1; i <= 6; i++) {
    const taps = i <= 4 ? 3 : 2;
    rows = Math.floor((rows - taps) / 2) + 1;
    const raw = conv(i);
    x = Object.hasOwn(g, 'rawConvolve')
      ? g.rawConvolve(x, raw, rows, taps)
      : g.convolve(x, filters(raw, 512, 512, taps), rows, taps);
  }
  const normalized = g.norm(x, p.pair('feature_projection.layer_norm'), rows);
  return g.linear(normalized, p.projection('feature_projection.projection'), rows);
}

function position(g, p, x) {
  const key = 'encoder.pos_conv_embed.conv.';
  const raw = (i) => p.get(key + 'parametrizations.weight.original' + i);
  const bias = p.get(key + 'bias');
  const embedding = Object.hasOwn(g, 'rawPosition')
    ? g.rawPosition(x, raw(1), raw(0), bias)
    : g.position(x, positionWeights(raw(1), raw(0), 48), bias);
  return g.norm(g.add(x, embedding), p.pair('encoder.layer_norm'), 164);
}

function layer(g, p, x, i) {
  const prefix = 'encoder.layers.' + i + '.';
  const project = (v, name, act) => g.linear(v, p.projection(prefix + name), 164, act);
  const head = (name) => project(x, 'attention.' + name + '_proj');
  const context = g.attention(head('q'), head('k'), head('v'));
  const residual = g.add(x, project(context, 'attention.out_proj'));
  const skip = g.norm(residual, p.pair(prefix + 'layer_norm'), 164);
  const hidden = project(skip, 'feed_forward.intermediate_dense', 'gelu');
  const output = g.add(skip, project(hidden, 'feed_forward.output_dense'));
  return g.norm(output, p.pair(prefix + 'final_layer_norm'), 164);
}

export function lower(bytes, g) {
  const p = parameters(bytes);
  const input = g.allocate(52800);
  let x = position(g, p, features(g, p, input));
  for (let i = 0; i < 12; i++) {
    if (Object.hasOwn(g, 'beginLayer')) g.beginLayer(i);
    x = layer(g, p, x, i);
  }
  return { input, output: g.linear(x, p.projection('lm_head'), 164), count: 164 * 32 };
}
