// SPDX-License-Identifier: MIT
// PatchTST with channel-independent patches, pre-BatchNorm folded into the
// projections, and a shared CLS forecast head. Input layout is [batch, time, channel].
export function preparePatchTst(tfw, inputs) {
  const c = tfw.config;
  const { B: batch, S: time, x } = inputs;
  const C = c.num_input_channels, K = c.in_dim, stride = c.patch_stride;
  if (inputs.past_observed_mask != null || inputs.pastObservedMask != null ||
      !Number.isSafeInteger(batch) || batch < 1 || time !== c.context_length ||
      !(x instanceof Float32Array) || x.length !== batch * time * C || !x.every(Number.isFinite)) {
    throw new RangeError('PatchTST requires a complete finite [batch, context_length, channels] history');
  }
  const B = batch * C, count = 1 + Math.floor((time - K) / stride), S = count + 1;
  // Standardize over the entire history, then align patches to its right edge.
  const start = time - K - (count - 1) * stride;
  const patches = new Float32Array(B * count * K);
  const loc = new Float32Array(B), scale = new Float32Array(B);
  const cls = new Float32Array(B * c.d_model);
  const token = tfw.f32('cls_token', c.d_model);
  for (let b = 0; b < B; b++) {
    const base = Math.floor(b / C) * time * C + b % C;
    let sum = 0, variance = 0;
    for (let t = 0; t < time; t++) sum += x[base + t * C];
    loc[b] = sum / time;
    for (let t = 0; t < time; t++) variance += (x[base + t * C] - loc[b]) ** 2;
    scale[b] = Math.sqrt(variance / time + c.minimum_scale);
    cls.set(token, b * c.d_model);
    for (let p = 0; p < count; p++) {
      for (let k = 0; k < K; k++) {
        const v = x[base + (start + p * stride + k) * C];
        patches[(b * count + p) * K + k] = (v - loc[b]) / scale[b];
      }
    }
  }
  function restore(prediction) {
    const horizon = c.out_dim;
    const result = new Float32Array(B * horizon);
    for (let b = 0; b < B; b++) {
      const base = Math.floor(b / C) * horizon * C + b % C;
      for (let t = 0; t < horizon; t++) {
        result[base + t * C] = prediction[b * horizon + t] * scale[b] + loc[b];
      }
    }
    return result;
  }
  return { B, S, patches, cls, restore };
}
