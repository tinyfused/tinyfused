// SPDX-License-Identifier: MIT
import { latent, snapshot, taps } from './ac_sound.js';
import { matrixSession } from './gpu_session.js';

const declare = (names) => names.map((name, i) =>
  `@group(0) @binding(${i}) var<storage,${name === 'y' ? 'read_write' : 'read'}> ${name}:array<vec4f>;`).join('\n');

// x + sin(rate * x)^2 * gain
const snake = `
fn snake(v:vec4f, c:u32) -> vec4f {
  let s = sin(v * rate[c]);
  return v + gain[c] * s * s;
}`;

// Sixteen frames per workgroup in every shader keep the dispatch of the
// longest state, 491,520 frames, below the limit of 65,535 per dimension.
function bent(frames, width) {
  return `${declare(['x', 'rate', 'gain', 'y'])}
    ${snake}
    @compute @workgroup_size(8,16)
    fn main(@builtin(global_invocation_id) id:vec3u) {
      if (id.x >= ${width / 4}u || id.y >= ${frames}u) { return; }
      let i = id.y * ${width / 4}u + id.x;
      y[i] = snake(x[i], id.x);
    }`;
}

// A thread owns four frames of four output channels. Frames beyond the ends
// of the song count as zeros.
function convolution({ frames, inputs, outputs, size, dilation = 1, bend, residual }) {
  const names = ['x', 'w', 'b', ...(bend ? ['rate', 'gain'] : []), ...(residual ? ['z'] : []), 'y'];
  const i = inputs / 4, o = outputs / 4;
  const value = (bend ? 'snake(acc[r] + b[id.x], id.x)' : 'acc[r] + b[id.x]') + (residual ? ' + z[at]' : '');
  return `${declare(names)}
    ${bend ? snake : ''}
    @compute @workgroup_size(4,4)
    fn main(@builtin(global_invocation_id) id:vec3u) {
      if (id.x >= ${o}u || id.y * 4u >= ${frames}u) { return; }
      var acc:array<vec4f,4>;
      for (var tap = 0u; tap < ${size}u; tap++) {
        var start:array<u32,4>;
        var inside:array<f32,4>;
        for (var r = 0u; r < 4u; r++) {
          let t = i32(id.y * 4u + r + tap * ${dilation}u) - ${((size - 1) / 2) * dilation};
          let valid = t >= 0 && t < ${frames};
          start[r] = select(0u, u32(t), valid) * ${i}u;
          inside[r] = select(0., 1., valid);
        }
        for (var c = 0u; c < ${i}u; c++) {
          let row = (tap * ${inputs}u + c * 4u) * ${o}u + id.x;
          let m = mat4x4f(w[row], w[row + ${o}u], w[row + ${2 * o}u], w[row + ${3 * o}u]);
          for (var r = 0u; r < 4u; r++) { acc[r] += m * (x[start[r] + c] * inside[r]); }
        }
      }
      for (var r = 0u; r < 4u; r++) {
        let at = (id.y * 4u + r) * ${o}u + id.x;
        y[at] = ${value};
      }
    }`;
}

// Output frame n lies in stride g and joins input frames g - 1 and g.
function upsampling({ frames, inputs, outputs, stride }) {
  const i = inputs / 4, o = outputs / 4, columns = stride * o;
  return `${declare(['x', 'w', 'b', 'y'])}
    @compute @workgroup_size(4,16)
    fn main(@builtin(global_invocation_id) id:vec3u) {
      if (id.x >= ${o}u || id.y >= ${frames * stride}u) { return; }
      let n = id.y + ${stride / 2}u;
      let g = n / ${stride}u;
      let column = (n % ${stride}u) * ${o}u + id.x;
      var acc = b[column];
      for (var half = 0u; half < 2u; half++) {
        let t = g + half;
        if (t == 0u || t > ${frames}u) { continue; }
        for (var c = 0u; c < ${i}u; c++) {
          let row = (half * ${inputs}u + c * 4u) * ${columns}u + column;
          acc += mat4x4f(w[row], w[row + ${columns}u], w[row + ${2 * columns}u], w[row + ${3 * columns}u]) * x[(t - 1u) * ${i}u + c];
        }
      }
      y[id.y * ${o}u + id.x] = acc;
    }`;
}

// The song leaves as two planes. Its length is a multiple of four samples.
function closing({ frames, inputs }) {
  const i = inputs / 4;
  return `${declare(['x', 'w', 'y'])}
    @compute @workgroup_size(2,16)
    fn main(@builtin(global_invocation_id) id:vec3u) {
      if (id.y * 4u >= ${frames}u) { return; }
      var acc = vec4f();
      for (var r = 0u; r < 4u; r++) {
        for (var tap = 0u; tap < ${taps}u; tap++) {
          let t = i32(id.y * 4u + r + tap) - ${(taps - 1) / 2};
          if (t < 0 || t >= ${frames}) { continue; }
          for (var c = 0u; c < ${i}u; c++) {
            acc[r] += dot(x[u32(t) * ${i}u + c], w[(id.x * ${taps}u + tap) * ${i}u + c]);
          }
        }
      }
      y[id.x * ${frames / 4}u + id.y] = acc;
    }`;
}

// Weights of one output channel side by side, for the dot products above.
const columns = (w) => Float32Array.from(w, (_, i) => w[(i % (w.length / 2)) * 2 + Math.floor(i / (w.length / 2))]);

const groups = (count, size) => Math.ceil(count / size);

function build({ allocate, dispatch }, { frames, first, blocks, bend, last }) {
  const widths = [first[1].length, ...blocks.map(({ units }) => units[0].before.rate.length)];
  const counts = blocks.reduce((all, { stride }) => [...all, all.at(-1) * stride], [frames]);
  const largest = Math.max(...widths.map((n, i) => n * counts[i]));
  // Two states take turns. Two more hold a unit's activations.
  let [x, y, a, h] = Array.from({ length: 4 }, () => allocate(largest));
  const input = allocate(frames * latent), output = allocate(2 * counts.at(-1));
  function convolve(from, to, [w, b], shape, bend, residual) {
    const outputs = b.length, inputs = w.length / outputs / shape.size;
    const code = convolution({ ...shape, inputs, outputs, bend, residual });
    const extra = [...(bend ? [bend.rate, bend.gain] : []), ...(residual ? [residual] : [])];
    dispatch(code, [from, w, b, ...extra, to], groups(outputs, 16), groups(shape.frames, 16));
  }
  const curve = (from, to, count, { rate, gain }) =>
    dispatch(bent(count, rate.length), [from, rate, gain, to], groups(rate.length, 32), groups(count, 16));
  convolve(input, x, first, { frames, size: taps });
  for (const [i, { stride, before, up, units }] of blocks.entries()) {
    const shape = { frames: counts[i], inputs: widths[i], outputs: widths[i + 1], stride };
    curve(x, a, counts[i], before);
    dispatch(upsampling(shape), [a, ...up, y], groups(shape.outputs, 16), groups(counts[i + 1], 16));
    [x, y] = [y, x];
    for (const { dilation, before, wide, between, narrow } of units) {
      curve(x, a, counts[i + 1], before);
      convolve(a, h, wide, { frames: counts[i + 1], size: taps, dilation }, between);
      convolve(h, y, narrow, { frames: counts[i + 1], size: 1 }, undefined, x);
      [x, y] = [y, x];
    }
  }
  curve(x, a, counts.at(-1), bend);
  dispatch(closing({ frames: counts.at(-1), inputs: widths.at(-1) }), [a, columns(last), output], 1, groups(counts.at(-1), 64));
  return { input, output };
}

export const sound = (weights, device) => matrixSession(build, snapshot(weights.frames))(weights, device);
