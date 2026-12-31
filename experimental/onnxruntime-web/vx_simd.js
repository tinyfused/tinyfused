// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { panel, sweep } from './simd_linear.js';
import { binary } from './vx_kernel.js';
import { byFrame, capacity, placed, program, samples } from './vx_layout.js';

// Weights of one block of columns that stay in the cache across all rows.
const cacheBytes = 1.5 * 2 ** 20;

// `x` and `y` are word offsets of the two registers, `frames` the length.
const kernels = {
  snake(f, { x, y, rate, width, lead, alpha, inverse, gain, offset }, frames, m) {
    m.fill(0, y, y + lead * width);
    const args = [x, y + lead * width, alpha, inverse, gain, offset, width, frames * rate * width];
    f.snake(...args.map((words) => 4 * words));
  },
  depthwise(f, { x, y, rate, width, dilation, weight, bias }, frames) {
    const args = [x, y, weight, bias, dilation * width, width, frames * rate * width];
    f.depthwise(...args.map((words) => 4 * words));
  },
  linear(f, { x, y, rate, width, span, out, weight, bias }, frames) {
    sweep(f, { x, w: weight, b: bias, y, rows: frames * rate, k: span * width, n: out, stride: width }, cacheBytes);
  },
  add(f, { x, y, rate, width }, frames) {
    f.add(4 * x, 4 * y, 4 * frames * rate * width);
  },
  sum(f, { x, y, rate, width }, frames, m) {
    for (let t = 0; t < frames * rate; t++) {
      let sum = 0;
      for (let c = 0; c < width; c++) sum += m[x + t * width + c];
      m[y + t] = Math.tanh(sum);
    }
  },
};

export async function decoder(weights) {
  const { instance } = await WebAssembly.instantiate(binary);
  let f = instance.exports, reserve = arena(f.memory);
  const constant = (data, key, { op, span, width, out }) =>
    reserve(data.length, op === 'linear' && key === 'weight' ? panel(data, span * width, out) : data);
  const steps = program(weights).map((step) => placed(step, constant));
  // Registers follow the weights and grow with the longest latent so far.
  let size = 0;
  const base = reserve(0);
  function registers(frames) {
    const needed = capacity(steps, frames);
    if (needed > size) {
      reserve(3 * (needed - size));
      size = needed;
    }
    return { latent: base, x: base, y: base + size, z: base + 2 * size, pcm: base };
  }
  return {
    predict(latent) {
      if (!f) throw Error('VoxCPM2 decoder disposed');
      const frames = latent.length / 64, at = registers(frames);
      const m = new Float32Array(f.memory.buffer);
      m.set(byFrame(latent), at.latent);
      for (const step of steps) kernels[step.op](f, { ...step, x: at[step.from], y: at[step.to] }, frames, m);
      return m.slice(at.pcm, at.pcm + frames * samples);
    },
    // The exports and the arena both hold the module's memory.
    dispose() {
      f = reserve = undefined;
    },
  };
}
