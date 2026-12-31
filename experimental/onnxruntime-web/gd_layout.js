// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';

// The decoder of the Qwen3.5 family mixes gated delta layers and attention
// layers. Heads of both kinds have fixed sizes. A model chooses the prompt
// length, the widths and the number of heads.
const depth = 256, step = 128, taps = 4;

// `keyHeads` query and key heads serve `heads` value heads of the recurrence.
// The attention heads have as many channels in total as the value heads.
// `blocks` makes the WebGPU kernels add up their long sums in blocks.
export function decoderModel(label, { tokens, width, inner, heads, keyHeads = heads, keyWidth, blocks }) {
  const channels = heads * step, keys = keyHeads * step, size = tokens * width;
  return {
    width, inner, size, snapshot: snapshots(size, label),
    layout: { tokens, width: channels, depth, keyWidth, causal: true, epsilon: 1e-6, cacheBytes: 1.5 * 2 ** 20, blocks },
    recurrent: { heads, shared: heads / keyHeads, keys, depth: step, mixed: 2 * keys + channels, taps },
  };
}

// The backends supply the operations. Each layer adds a mixer and a gated MLP
// to the residual stream.
export function decoder(ops, { layout, width, inner, recurrent: { heads } }) {
  const { tokens, width: channels, keyWidth } = layout;
  const project = (a, pair) => ops.linear(a, pair, tokens);

  function block(state, layer, mix) {
    const mixed = project(mix(ops.rms(state, layer.first, tokens), layer), layer.out);
    const residual = ops.add(state, mixed, width);
    const hidden = ops.rms(residual, layer.second, tokens);
    const gated = ops.swiglu(project(hidden, layer.gate), project(hidden, layer.up), inner);
    return ops.add(residual, project(gated, layer.down), width);
  }

  function remember(z, { qkv, taps, erase, write, turn, rate, norm }) {
    const mixed = ops.convolve(project(z, qkv), taps);
    const read = ops.delta(mixed, project(z, erase), project(z, write), rate);
    return ops.swiglu(project(z, turn), ops.rms(read, norm, tokens * heads));
  }

  const attend = (tables) => (z, { q, queryNorm, open, k, keyNorm, v }) => {
    const query = ops.rotary(ops.rms(project(z, q), queryNorm, tokens * channels / depth), tables);
    const key = ops.rotary(ops.rms(project(z, k), keyNorm, tokens * keyWidth / depth), tables, keyWidth);
    return ops.sigmoidGate(ops.attention(query, key, project(z, v)), project(z, open));
  };

  return {
    recurrent: (state, layer) => block(state, layer, remember),
    attention({ cos, sin }) {
      const mix = attend([cos, sin].map(ops.constant));
      return (state, layer) => block(state, layer, mix);
    },
  };
}
