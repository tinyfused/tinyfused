// SPDX-License-Identifier: MIT
import { fast } from './rf_exp.js';

const f = Math.fround;
const width = 512;
const silu = (x) => f(x / f(1 + fast(-x)));

// Torch CPU arm64 sums each half-row into four NEON accumulators, combines
// the halves, then folds the accumulators before adding their four lanes.
function mean(x) {
  const sums = new Float32Array(32);
  for (let i = 0; i < width; i += 16) {
    const offset = i < 256 ? 0 : 16;
    for (let j = 0; j < 16; j++) sums[offset + j] += x[i + j];
  }
  for (let i = 0; i < 16; i++) sums[i] += sums[i + 16];
  for (let i = 4; i < 16; i++) sums[i % 4] += sums[i];
  return f(f(f(sums[0] + sums[1]) + sums[2]) + sums[3]) / width;
}

// Torch var(unbiased=False) uses its own double-precision running mean.
function inverseStd(x) {
  let m = 0, squares = 0;
  for (let i = 0; i < width; i++) {
    const delta = x[i] - m;
    m += delta / (i + 1);
    squares += delta * (x[i] - m);
  }
  const variance = f(squares / width);
  return f(1 / f(Math.sqrt(f(variance + f(1e-6)))));
}

export function modulate(x, params, weight, bias) {
  const m = mean(x), inv = inverseStd(x);
  const out = new Float32Array(width);
  for (let i = 0; i < width; i++) {
    let v = f(f(x[i] - m) * inv);
    if (weight) v = f(f(v * weight[i]) + bias[i]);
    out[i] = f(v * f(1 + params[width + i])) + params[i];
  }
  return out;
}

function block(name, get, linear) {
  const weight = get(name + '.norm.weight'), bias = get(name + '.norm.bias');
  const adaln = linear(name + '.adaln_proj');
  const fc1 = linear(name + '.fc1'), fc2 = linear(name + '.fc2');
  return (x, condition) => {
    const params = adaln(condition);
    const y = fc2(fc1(modulate(x, params, weight, bias)).map(silu));
    for (let i = 0; i < width; i++) x[i] += f(params[2 * width + i] * y[i]);
  };
}

// The fixed one-step, zero-noise sampler precomputes the initial projection
// and average of both time embeddings. All seven blocks share SiLU(condition).
export function flowHead(get, linear) {
  const initial = get('flow_head.initial'), time = get('flow_head.time');
  const project = linear('flow_head.cond_proj');
  const blocks = Array.from({ length: 6 }, (_, i) => block(`flow_head.layers.${i}`, get, linear));
  const adaln = linear('flow_head.final_layer.adaln_proj');
  const output = linear('flow_head.final_layer.proj');
  return (condition) => {
    const c = project(condition).map((v, i) => silu(f(v + time[i])));
    const x = initial.slice();
    for (const apply of blocks) apply(x, c);
    return output(modulate(x, adaln(c)));
  };
}
