// SPDX-License-Identifier: MIT
import { encoder } from './simd_encoder.js';
import { gelu, multiply, panel } from './simd_linear.js';
import { simdGraph } from './simd_graph.js';
import { layout, lower } from './wav.js';
import { binary as wavModule } from './wav_kernel.js';
export { wavModule };

const channels = 512;

function normalize(f, m, x, p, out, scale, bias) {
  f.stats(4 * x, 4 * p, 10559 * 2048);
  for (let j = 0; j < channels; j++) {
    const a = scale[j] / Math.sqrt(m[p + channels + j] / 10559 + 1e-5);
    m[p + j] = bias[j] - m[p + j] * a;
    m[p + channels + j] = a;
  }
  f.affine(4 * x, 4 * p, 10559 * 2048);
  for (let i = 0; i < 10559 * channels; i++) m[out + i] = gelu(m[x + i]);
}

// Adjacent stride-two windows (A,B,C) and (C,D,E) share C. Multiply
// C by (w0+w2) once, then add [A-C,B] and [E-C,D] corrections.
function paired(f, ops, x, w, rows, zero) {
  const n = channels * channels;
  const sum = new Float32Array(n);
  for (let i = 0; i < n; i++) sum[i] = w[i] + w[2 * n + i];
  const shared = ops.constant(panel(sum, channels, channels));
  const left = ops.constant(panel(w.subarray(0, 2 * n), 1024, channels));
  const reversed = new Float32Array(2 * n);
  reversed.set(w.subarray(2 * n));
  reversed.set(w.subarray(n, 2 * n), n);
  const right = ops.constant(panel(reversed, 1024, channels));
  const a = ops.allocate(10 * channels);
  const b = ops.allocate(10 * channels);
  const middle = ops.allocate(5 * channels);
  return ops.emit(rows * channels, (m, dest) => {
    for (let i = 0; i < rows; i += 10) {
      const row = Math.min(i, rows - 10);
      const src = x + row * 1024;
      const out = dest + row * channels;
      for (let j = 0; j < 5; j++)
        f.delta(4 * (src + j * 2048), 4 * (a + j * 1024), 4 * (b + j * 1024));
      multiply(f, src + 1024, shared, zero, middle, 5, 512, 512, 2048);
      multiply(f, a, left, zero, out, 5, 1024, 512, 1024, 1024);
      multiply(f, b, right, zero, out + 512, 5, 1024, 512, 1024, 1024);
      for (let j = 0; j < 5; j++) f.combine(4 * (out + j * 1024), 4 * (middle + j * 512));
    }
    for (let i = dest; i < dest + rows * channels; i++) m[i] = gelu(m[i]);
  });
}

function position(f, ops, x, w, b) {
  const packed = ops.allocate(292 * 48);
  const kernel = 128 * 48;
  const weights = new Float32Array(w.length);
  for (let i = 0; i < w.length; i += 48 * kernel)
    weights.set(panel(w.subarray(i, i + 48 * kernel), kernel, 48), i);
  const weight = ops.constant(weights);
  const bias = ops.constant(b);
  return ops.emit(164 * 768, (m, out) => {
    for (let group = 0; group < 16; group++) {
      const channel = group * 48;
      for (let i = 0; i < 164; i++) {
        const src = x + i * 768 + channel;
        m.copyWithin(packed + (i + 64) * 48, src, src + 48);
      }
      multiply(
        f,
        packed,
        weight + channel * kernel,
        bias + channel,
        out + channel,
        164,
        kernel,
        48,
        48,
        768,
      );
    }
    for (let i = out; i < out + 164 * 768; i++) m[i] = gelu(m[i]);
  });
}

function legacyBuilder(f, allocate, steps) {
  const ops = encoder(f, allocate, steps, layout);
  const zero = allocate(512);
  return {
    ...ops,
    windows(x) {
      return ops.emit(10559 * 12, (m, y) => {
        for (let i = 0; i < 10559; i++) m.copyWithin(y + i * 12, x + i * 5, x + i * 5 + 10);
      });
    },
    standardize(x, [scale, bias]) {
      const p = allocate(1024);
      return ops.emit(10559 * 512, (m, y) => normalize(f, m, x, p, y, scale, bias));
    },
    convolve(x, w, rows, taps) {
      if (taps === 3) return paired(f, ops, x, w, rows, zero);
      return ops.linear(x, [w, new Float32Array(512)], rows, 'gelu');
    },
    position: (x, w, b) => position(f, ops, x, w, b),
  };
}
// The first convolution's 10559 x 512 buffer is dead after feature projection.
// Each encoder layer needs 14 token matrices. Alternate banks to preserve
// the incoming residual. Weights, the audio and attention scratch never alias it.
function workspace(reserve) {
  const bank = 16 * layout.tokens * layout.width;
  let stem, cursor, end;
  return {
    save(x) { stem = x; },
    beginLayer(i) {
      if (stem === undefined || 2 * bank > 10559 * channels) throw Error('W12 workspace');
      cursor = stem + (i % 2) * bank;
      end = cursor + bank;
    },
    allocate(size, data) {
      if (data !== undefined || cursor === undefined) return reserve(size, data);
      if (cursor + size > end) throw RangeError('W12 layer workspace exceeded');
      const start = cursor;
      cursor += size;
      return start;
    },
  };
}

// Projections begin with the bias, then add FP32 subtotals of 256 inputs.
// The 12-wide stem and the QK / AV products keep their direct reductions.
function projections(f, g, reserve) {
  return (x, [weight, bias], rows, act) => {
    const n = bias.length, k = weight.length / n;
    const w = reserve(weight.length);
    panel(weight, k, n, new Float32Array(f.memory.buffer, 4 * w, weight.length));
    const b = g.constant(bias);
    const kernel = k === 12 ? f : { gemm: f.gemm256 };
    return g.emit(rows * n, (_, out) => {
      multiply(kernel, x, w, b, out, rows, k, n);
      if (act === 'gelu') f.wavGelu(4 * out, 4 * out, rows * n * 4);
    });
  };
}

// The exported graph has two separate FP32 affine steps. Folding their
// coefficients loses the rounding between normalization and learned gain.
function standardize(f, m, x, p, scale, bias) {
  const bytes = 10559 * channels * 4;
  f.stats(4 * x, 4 * p, bytes);
  const fp = Math.fround;
  for (let i = 0; i < channels; i++) {
    const variance = fp(m[p + channels + i] / 10559);
    const inv = fp(1 / fp(Math.sqrt(fp(variance + fp(1e-5)))));
    m[p + i] = -m[p + i] * inv;
    m[p + channels + i] = inv;
  }
  f.affine(4 * x, 4 * p, bytes);
  m.set(bias, p);
  m.set(scale, p + channels);
  f.affine(4 * x, 4 * p, bytes);
  f.wavGelu(4 * x, 4 * x, bytes);
}

const tile = 20;

// The ONNX filter reduces channels before taps. Read an entire tile before
// writing it in place. Stride two leaves the next tile's input untouched,
// including the overlapping last tile for every supported frame count.
function convolve(f, m, x, w, rows, taps, packed, zero) {
  const k = channels * taps;
  const kernel = { gemm: f.gemm128 };
  for (let i = 0; i < rows; i += tile) {
    const start = Math.min(i, rows - tile);
    let dest = packed;
    for (let r = start; r < start + tile; r++) {
      const src = x + 2 * r * channels;
      for (let j = 0; j < channels; j++)
        for (let t = 0; t < taps; t++) m[dest++] = m[src + t * channels + j];
    }
    multiply(kernel, packed, w, zero, x + start * channels, tile, k, channels);
  }
  f.wavGelu(4 * x, 4 * x, rows * channels * 4);
}

function packFilter(f, reserve, raw, k) {
  const w = reserve(raw.length);
  const dst = new Float32Array(f.memory.buffer, 4 * w, raw.length);
  for (let o = 0; o < channels; o++)
    for (let j = 0; j < k; j++)
      dst[(o & ~15) * k + j * 16 + (o & 15)] = raw[o * k + j];
  return w;
}

function positionNorm(raw) {
  const norm = new Float32Array(128);
  for (let i = 0; i < raw.length; i++) norm[i & 127] += Math.fround(raw[i] * raw[i]);
  for (let i = 0; i < norm.length; i++) {
    norm[i] = Math.sqrt(norm[i]);
    if (!(Number.isFinite(norm[i]) && norm[i] > 0)) throw RangeError('W12 position norm');
  }
  return norm;
}

function positionalFilter(f, reserve, raw, gain) {
  const norm = positionNorm(raw);
  const w = reserve(raw.length);
  const dst = new Float32Array(f.memory.buffer, 4 * w, raw.length);
  for (let o = 0; o < 768; o++) {
    const offset = (o & ~15) * 6144 + (o & 15);
    for (let j = 0; j < 6144; j++) {
      const tap = j & 127;
      dst[offset + j * 16] = Math.fround(raw[o * 6144 + j] / norm[tap]) * gain[tap];
    }
  }
  return w;
}

function positionGroups(f, m, x, w, b, packed, out) {
  m.fill(0, packed, packed + 292 * 48);
  for (let c = 0; c < 768; c += 48) {
    for (let i = 0; i < 164; i++) {
      const src = x + i * 768 + c;
      m.copyWithin(packed + (i + 64) * 48, src, src + 48);
    }
    f.wavPosition(4 * packed, 4 * (w + c * 6144), 4 * (b + c), 4 * (out + c));
  }
  f.wavGelu(4 * out, 4 * out, 164 * 768 * 4);
}

const required = [
  'gemm', 'gemm128', 'gemm256', 'stats', 'affine', 'norm', 'wavSoftmax', 'wavGelu', 'wavPosition',
];

export function builder(f, allocate, steps, strict = Object.hasOwn(f, 'wavSoftmax')) {
  if (!strict) return legacyBuilder(f, allocate, steps);
  if (!(f.memory instanceof WebAssembly.Memory) ||
      required.some(name => !Object.hasOwn(f, name) || typeof f[name] !== 'function'))
    throw new TypeError('Incomplete W12 module');
  const scoreRows = (scores, count) => f.wavSoftmax(4 * scores, count);
  const buffers = workspace(allocate);
  const g = encoder(f, buffers.allocate, steps, layout, scoreRows);
  const zero = allocate(channels), p = allocate(1024);
  const packed = allocate(10559 * 12);
  return {
    ...g,
    beginLayer: buffers.beginLayer,
    linear: projections(f, g, allocate),
    windows(x) {
      steps.push(m => {
        m.fill(0, packed, packed + 10559 * 12);
        for (let i = 0; i < 10559; i++)
          m.copyWithin(packed + i * 12, x + i * 5, x + i * 5 + 10);
      });
      return packed;
    },
    standardize(x, [scale, bias]) {
      buffers.save(x);
      steps.push(m => standardize(f, m, x, p, scale, bias));
      return x;
    },
    rawConvolve(x, raw, rows, taps) {
      if (rows < 2 * tile || (taps !== 2 && taps !== 3)) throw RangeError('W12 convolution shape');
      const w = packFilter(f, allocate, raw, taps * channels);
      steps.push(m => convolve(f, m, x, w, rows, taps, packed, zero));
      return x;
    },
    rawPosition(x, raw, gain, bias) {
      const w = positionalFilter(f, allocate, raw, gain), b = g.constant(bias);
      return g.emit(164 * 768, (m, y) => positionGroups(f, m, x, w, b, packed, y));
    },
    norm(x, [gain, bias], rows) {
      const width = gain.length;
      const a = g.constant(gain), b = g.constant(bias);
      return g.emit(rows * width, (_, y) => f.norm(4 * x, 4 * a, 4 * b, 4 * y, rows, width));
    },
  };
}

export function compile(bytes) {
  return simdGraph((...args) => lower(bytes, builder(...args, true)), wavModule);
}
