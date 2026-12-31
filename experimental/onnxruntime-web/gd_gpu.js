// SPDX-License-Identifier: MIT
import { decoder } from './gd_layout.js';
import { encoder } from './gpu_encoder.js';
import { point, sums } from './gpu_matrix.js';
import { matrixSession } from './gpu_session.js';
import { recycled } from './recycled.js';

// Bounding the exponent avoids nonfinite results on Metal at large magnitude.
const sigmoid = (v) => `1.0 / (1.0 + exp(clamp(-${v}, -80.0, 80.0)))`;

// A causal filter over the last tokens of each channel, then SiLU.
const convolution = (tokens, { mixed, taps }) => point(['x', 'taps'], tokens * mixed, `
  var sum = 0.0;
  for (var j = 0u; j < ${taps}u; j++) {
    let back = (${taps - 1}u - j) * ${mixed}u;
    if (i >= back) { sum += x[i - back] * taps[j * ${mixed}u + i % ${mixed}u]; }
  }
  y[i] = sum * ${sigmoid('sum')};`);

// The recurrent state is a sum over earlier tokens of key times update. Its
// decay between two tokens is the product of the rates in between. Each pair
// of tokens gets two weights: how much of the earlier update the later key
// already knows, and how much its query reads.
function pairing({ tokens, epsilon, blocks }, { heads, shared, keys, depth, mixed }) {
  const keyHead = shared > 1 ? `h / ${shared}u` : 'h';
  return point(['x', 'erase', 'rate'], heads * tokens * tokens, `
  let h = i / ${tokens * tokens}u;
  let t = i / ${tokens}u % ${tokens}u;
  let s = i % ${tokens}u;
  if (s > t) { return; }
  let q = t * ${mixed}u + ${keyHead} * ${depth}u;
  let k = q + ${keys}u;
  let past = s * ${mixed}u + ${keyHead} * ${depth}u + ${keys}u;
  var qq = ${epsilon}; var kk = ${epsilon}; var pp = ${epsilon};
  var known = 0.0; var wanted = 0.0;
  ${sums(depth, {
    qq: '+= x[q + j] * x[q + j]', kk: '+= x[k + j] * x[k + j]', pp: '+= x[past + j] * x[past + j]',
    known: '+= x[k + j] * x[past + j]', wanted: '+= x[q + j] * x[past + j]',
  }, blocks)}
  var gone = 0.0;
  for (var j = s + 1u; j <= t; j++) {
    let v = erase[j * ${heads}u + h];
    gone += max(v, 0.0) + log(1.0 + exp(-abs(v)));
  }
  let decay = exp(-gone * rate[h]) * inverseSqrt(pp);
  y[2u * i] = known * decay * inverseSqrt(kk);
  y[2u * i + 1u] = wanted * decay * inverseSqrt(qq * ${depth}.0);`);
}

// One value channel of one head, over all tokens.
const reading = ({ tokens, width, blocks }, { heads, keys, depth, mixed }) => point(['x', 'write', 'weights'], width, `
  let h = i / ${depth}u;
  var updates: array<f32, ${tokens}>;
  for (var t = 0u; t < ${tokens}u; t++) {
    let row = 2u * (h * ${tokens}u + t) * ${tokens}u;
    var fresh = x[t * ${mixed}u + ${2 * keys}u + i];
    var read = 0.0;
    ${sums(tokens, {
      fresh: '-= weights[row + 2u * j] * updates[j]', read: '+= weights[row + 2u * j + 1u] * updates[j]',
    }, blocks, 't')}
    updates[t] = fresh * ${sigmoid(`write[t * ${heads}u + h]`)};
    y[t * ${width}u + i] = read + weights[row + 2u * t + 1u] * updates[t];
  }`);

const gating = (size) => point(['x', 'gate'], size, `y[i] = x[i] * ${sigmoid('gate[i]')};`);

function gatedOps({ emit }, { layout, recurrent }) {
  const { tokens, width } = layout, { heads, mixed } = recurrent;
  const pairs = heads * tokens * tokens;
  return {
    convolve: (x, taps) => emit(tokens * mixed, convolution(tokens, recurrent), [x, taps]),
    delta(x, erase, write, rate) {
      const weights = emit(2 * pairs, pairing(layout, recurrent), [x, erase, rate], Math.ceil(pairs / 64));
      return emit(tokens * width, reading(layout, recurrent), [x, write, weights], width / 64);
    },
    sigmoidGate: (x, gate) => emit(tokens * width, gating(tokens * width), [x, gate]),
  };
}

// A session for the layers that `decode` composes.
export function decoderSession(model, decode) {
  function build(ctx, weights) {
    const { allocate, repeat } = recycled(ctx.allocate);
    const ops = encoder({ ...ctx, allocate }, model.layout);
    const input = ctx.allocate(model.size);
    const layers = decoder({ ...ops, ...gatedOps(ops, model) }, model);
    return { input, output: decode(layers, repeat, input, weights) };
  }
  return matrixSession(build, model.snapshot);
}
