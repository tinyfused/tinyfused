// SPDX-License-Identifier: MIT
import {createSam21Graph} from './sam21_graph.mjs';
import {encodeSam21} from './sam21_encoder.mjs';

// Layout offsets are FP32 elements, not bytes. Never accept truncated
// subarrays. The public ORT adapter pins the four input files separately.
function parameters(weights, layout) {
  if (!(weights instanceof Float32Array) || !layout || typeof layout !== 'object')
    throw Error('Invalid SAM pack');
  function values(key) {
    const entry = Object.hasOwn(layout, key) && layout[key];
    if (!Array.isArray(entry) || entry.length !== 2) throw Error('Missing SAM parameter ' + key);
    const [start, shape] = entry;
    if (!Number.isSafeInteger(start) || start < 0 || !Array.isArray(shape) || !shape.length ||
        !shape.every(d => Number.isSafeInteger(d) && d > 0)) throw Error('Invalid SAM layout ' + key);
    const end = start + shape.reduce((a,b) => a*b, 1);
    if (!Number.isSafeInteger(end) || end > weights.length) throw Error('Truncated SAM pack ' + key);
    return weights.subarray(start, end);
  }
  const pair = key => [values(key + '.weight'), values(key + '.bias')];
  return {values, pair};
}

export async function createSam21Neck(device, weights, layout, position) {
  const {pair} = parameters(weights, layout);
  return createSam21Graph(device, graph => encodeSam21(graph, pair, position));
}

// Keep the decoder off the encoder-only path. Load it before opening WebGPU
// error scopes, then record all stages synchronously into a single graph.
export async function createSam21Complete(device, weights, layout, position) {
  const {values, pair} = parameters(weights, layout);
  const [{sam21Tokens}, {sam21TwoWay}, {sam21Masks}] = await Promise.all([
    import('./sam21_tokens.mjs'),
    import('./sam21_two_way.mjs'),
    import('./sam21_masks.mjs'),
  ]);
  return createSam21Graph(device, graph => {
    const {input, outputs} = encodeSam21(graph, pair, position);
    const tokens = sam21Tokens(graph, values, outputs);
    const attention = sam21TwoWay(graph, pair, tokens);
    const result = sam21Masks(graph, pair, attention, outputs);
    return {input, outputs, result};
  }, true);
}
