// SPDX-License-Identifier: MIT
import { latent, margin, snapshot, taps } from './ac_sound.js';
import { simdSession } from './simd_graph.js';
import { blockColumns, multiply, panel } from './simd_linear.js';
import { binary } from './vg_kernel.js';

// Frames per tile. Each dilation divides it, and its windows fit the cache.
const tile = 360;
const cacheBytes = 1.5 * 2 ** 20;
const reach = (taps - 1) / 2;

// Cover `count` rows with tiles of one size. The last overlaps its neighbour.
function tiles(count, size, run) {
  size = Math.min(count, size);
  for (let i = 0; i < count; i += size) run(Math.min(i, count - size), size);
}

function snake(m, from, to, count, { rate, gain }) {
  const n = rate.length;
  for (let i = 0; i < count; i++) {
    const v = m[from + i], s = Math.sin(v * rate[i % n]);
    m[to + i] = v + gain[i % n] * s * s;
  }
}

// The SIMD kernel writes 16 columns. The song has two channels.
function widened(w) {
  const wide = new Float32Array(w.length * 8);
  for (let i = 0; i < w.length; i++) wide[Math.floor(i / 2) * 16 + (i % 2)] = w[i];
  return [wide, new Float32Array(16)];
}

// Frames beyond the ends of a song are zeros, which a snake keeps. Windows
// at the ends can then be read like all others.
function seal(m, { start, count, width }) {
  const end = start + count * width;
  m.fill(0, start - margin * width, start);
  m.fill(0, end, end + margin * width);
}

// A state is a run of frames with zero margins. Every stage reads one state
// and writes the next. Their two buffers take turns.
function alternating(reserve, sizes) {
  const span = Math.max(...sizes.map(([count, width]) => (count + 2 * margin) * width));
  const buffers = [reserve(span), reserve(span)];
  return sizes.map(([count, width], i) => ({ start: buffers[i % 2] + margin * width, count, width }));
}

function kit(f, reserve) {
  function matrix([w, b]) {
    const n = b.length, k = w.length / n;
    return { n, k, w: reserve(w.length, panel(w, k, n)), b: reserve(n, b) };
  }
  // Consecutive windows start `from` values apart and results `to` values.
  function apply({ n, k, w, b }, x, y, rows, from, to) {
    const block = blockColumns(k, n, cacheBytes);
    for (let j = 0; j < n; j += block)
      multiply(f, x, w + j * k, b + j, y + j, rows, k, Math.min(block, n - j), from, to);
  }
  return { reserve, matrix, apply };
}

// The latents of a whole song fit one tile.
function opening({ matrix, apply }, pair, x, y) {
  const wide = matrix(pair);
  return () => apply(wide, x.start - reach * x.width, y.start, y.count, x.width, y.width);
}

// Row i joins frames i - 1 and i. Half a stride is cropped at both ends, so
// the first and last rows reach into the margins.
function raise({ reserve, matrix, apply }, { stride, before, up }, x, y) {
  const size = 64, wide = matrix(up), bent = reserve((size + 1) * x.width);
  return (m) => tiles(x.count + 1, size, (i, rows) => {
    snake(m, x.start + (i - 1) * x.width, bent, (rows + 1) * x.width, before);
    apply(wide, bent, y.start + (i - 0.5) * stride * y.width, rows, x.width, wide.n);
  });
}

// Frames one dilation apart become neighbours, so each phase is an ordinary
// convolution. Its results go straight back to their places.
function residual({ reserve, matrix, apply }, { dilation, before, wide, between, narrow }, x, y) {
  const n = x.width, rows = tile / dilation, phase = (rows + 2 * reach) * n;
  const outer = matrix(wide), inner = matrix(narrow);
  const bent = reserve(dilation * phase), hidden = reserve(tile * n);
  function gather(m, i, p) {
    for (let r = 0; r < rows + 2 * reach; r++)
      snake(m, x.start + (i + p + (r - reach) * dilation) * n, bent + p * phase + r * n, n, before);
    apply(outer, bent + p * phase, hidden + p * n, rows, n, dilation * n);
  }
  return (m) => tiles(x.count, tile, (i) => {
    const from = x.start + i * n, to = y.start + i * n;
    for (let p = 0; p < dilation; p++) gather(m, i, p);
    snake(m, hidden, hidden, tile * n, between);
    apply(inner, hidden, to, tile, n, n);
    for (let j = 0; j < tile * n; j++) m[to + j] += m[from + j];
  });
}

// The song leaves as two planes of samples.
function closing({ reserve, matrix, apply }, { bend, last }, x, song) {
  const wide = matrix(widened(last)), n = x.width;
  const bent = reserve((tile + 2 * reach) * n), mixed = reserve(tile * wide.n);
  return (m) => tiles(x.count, tile, (i, rows) => {
    snake(m, x.start + (i - reach) * n, bent, (rows + 2 * reach) * n, bend);
    apply(wide, bent, mixed, rows, n, wide.n);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < 2; c++) m[song + c * x.count + i + r] = m[mixed + r * wide.n + c];
  });
}

function build(f, reserve, steps, { frames, first, blocks, ...end }) {
  const tools = kit(f, reserve), sizes = [[frames, first[1].length]], plan = [];
  for (const block of blocks) {
    const size = [sizes.at(-1)[0] * block.stride, block.units[0].before.rate.length];
    plan.push([raise, block], ...block.units.map((unit) => [residual, unit]));
    sizes.push(...Array(1 + block.units.length).fill(size));
  }
  const input = { start: reserve((frames + 2 * margin) * latent) + margin * latent, count: frames, width: latent };
  const states = alternating(reserve, sizes), last = states.at(-1);
  const add = (step, state) => steps.push(step, (m) => seal(m, state));
  add(opening(tools, first, input, states[0]), states[0]);
  for (const [i, [stage, weights]] of plan.entries()) add(stage(tools, weights, states[i], states[i + 1]), states[i + 1]);
  const count = 2 * last.count, output = reserve(count);
  steps.push(closing(tools, end, last, output));
  return { input: input.start, output, count };
}

export const sound = (weights) => simdSession(build, snapshot(weights.frames), binary)(weights);
