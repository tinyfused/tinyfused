// SPDX-License-Identifier: MIT

export function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

const udpGaussian = [0.498674597, 0.228309867, 0.021910233, 0.000440741727, 1.85838727e-6, 1.64249156e-9];
const reflect = (i, n) => {
  const pos = (i + 2 * n * 5) % (2 * n);
  return Math.min(pos, 2 * n - 1 - pos);
};

function udpLog(heatmap, row, col, height, width, channels, channel) {
  // Gaussian modulation uses reflected samples. The derivative stencil
  // repeats the outermost filtered pixel when it crosses an edge.
  const y = Math.max(0, Math.min(height - 1, row));
  const x = Math.max(0, Math.min(width - 1, col));
  let sum = 0;
  for (let dx = -5; dx <= 5; dx++) {
    let vertical = 0;
    for (let dy = -5; dy <= 5; dy++) {
      const i = reflect(y + dy, height) * width + reflect(x + dx, width);
      vertical += udpGaussian[Math.abs(dy)] * heatmap[i * channels + channel];
    }
    sum += udpGaussian[Math.abs(dx)] * Math.fround(vertical);
  }
  return Math.log(Math.max(.001, Math.min(50, Math.fround(sum))));
}

export function udp(heatmaps, height, width, channels) {
  const size = height * width;
  const output = new Float32Array(3 * channels);
  for (let c = 0; c < channels; c++) {
    let peak = 0, score = -Infinity, flat = true;
    const first = heatmaps[c];
    for (let i = 0; i < size; i++) {
      const sample = heatmaps[i * channels + c];
      if (!Number.isFinite(sample)) { score = NaN; break; }
      if (sample > score) { peak = i; score = sample; }
      flat &&= sample === first;
    }
    let x = -1, y = -1;
    if (score > 0) {
      x = peak % width;
      y = Math.floor(peak / width);
      if (!flat) {
        const log = (dy, dx) => udpLog(heatmaps, y + dy, x + dx, height, width, channels, c);
        const mid = log(0, 0);
        const left = log(0, -1), right = log(0, 1), top = log(-1, 0), bottom = log(1, 0);
        const dx = (right - left) * .5, dy = (bottom - top) * .5;
        const xx = right + left - 2 * mid + 2 ** -23;
        const yy = bottom + top - 2 * mid + 2 ** -23;
        const xy = ((log(1, 1) - right - bottom + mid) + (log(-1, -1) - left - top + mid)) * .5;
        const det = xx * yy - xy * xy;
        if (det !== 0) {
          x += (xy * dy - yy * dx) / det;
          y += (xy * dx - xx * dy) / det;
        }
      }
    }
    output.set([x, y, score], c * 3);
  }
  return output;
}

export function runReference(op, inputs, params) {
  const [x, w, b] = inputs;
  const [m, d, c] = params;
  if (op === 'udp') return udp(x, m, d, c);
  if (op === 'l2') {
    const norm = Math.sqrt(x.reduce((sum, value) => sum + value * value, 0));
    return x.map(value => value / Math.max(1e-12, norm));
  }
  if (op === 'turn_mean') {
    let score = 0;
    for (let i = 0; i < x.length; i++) score += x[i] * w[i % d];
    return Float32Array.of(sigmoid(b[0] + score / m));
  }
  throw new RangeError(`Unknown reference operation: ${op}`);
}

export function decodeScrfd(raw, [height, width], anchors, threshold = 0.5, iouThreshold = 0.4) {
  if (anchors.length !== 3 || !(threshold >= 0 && threshold <= 1 && iouThreshold >= 0 && iouThreshold <= 1)) {
    throw new RangeError('Invalid SCRFD decode parameters');
  }
  const strides = [8, 16, 32];
  const sizes = strides.map((s, i) => height / s * (width / s) * anchors[i]);
  if (raw.length !== 15 * sizes.reduce((n, size) => n + size, 0)) throw new RangeError('Invalid SCRFD output layout');
  const offsets = [0];
  for (const columns of [1, 4, 10]) for (const n of sizes) offsets.push(offsets.at(-1) + n * columns);
  const candidates = [];
  for (let level = 0; level < 3; level++) {
    const stride = strides[level], gridWidth = width / stride;
    for (let j = 0; j < sizes[level]; j++) {
      const score = raw[offsets[level] + j];
      if (!(score >= threshold)) continue;
      const cell = Math.floor(j / anchors[level]);
      const x = cell % gridWidth * stride;
      const y = Math.floor(cell / gridWidth) * stride;
      const box = offsets[level + 3] + j * 4;
      const points = offsets[level + 6] + j * 10;
      const row = Float32Array.of(x - raw[box] * stride, y - raw[box + 1] * stride,
        x + raw[box + 2] * stride, y + raw[box + 3] * stride, score, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
      for (let k = 0; k < 10; k++) row[5 + k] = raw[points + k] * stride + (k % 2 ? y : x);
      if (row.every(Number.isFinite)) candidates.push(row);
    }
  }
  candidates.sort((a, b) => b[4] - a[4]);
  const area = a => Math.max(0, a[2] - a[0] + 1) * Math.max(0, a[3] - a[1] + 1);
  const selected = [];
  for (const a of candidates) {
    const suppressed = selected.some(b => {
      const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]) + 1);
      const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]) + 1);
      const overlap = iw * ih;
      return overlap > iouThreshold * (area(a) + area(b) - overlap);
    });
    if (!suppressed) selected.push(a);
  }
  return selected;
}

export const planOps = [
  'turn_mean', 'udp', 'l2', 'linear', 'norm', 'add', 'activation', 'conv',
  'resize', 'attention', 'rope', 'embedding', 'slice', 'softmax', 'pool',
  'to_nchw', 'affine', 'last', 'time_norm', 'to_nhwc', 'concat', 'token_probability',
  'max_pool', 'qkv_attention', 'audio_length', 'mask_tail',
];

function operandSizes(op, count, p) {
  const [m, d, c, e, f, g, h] = p;
  switch (op) {
    case 'turn_mean': if (count === 1) return [m * d, d, 1]; break;
    case 'udp': if (count === c) return [m * d * c]; break;
    case 'l2': if (count === m) return [m]; break;
    case 'linear': if (count === m * c) return [m * d, c * d, c]; break;
    case 'norm':
      if (count === m * d && c <= 1 && e <= 1 && f) return e ? [count, d, d, count] : [count, d, d];
      break;
    case 'add': if (count % m === 0) return [count, m]; break;
    case 'activation':
      if (m === 2) return [count, count];
      if (m === 3 && count % d === 0) return [count, d];
      if (m <= 5 && m !== 3) return [count];
      break;
    case 'conv': {
      const [ci, co, kh, kw, sy, sx, , , groups, transpose] = p.slice(4);
      if (sy && sx && ci % groups === 0 && co % groups === 0 && transpose <= 1 && count === c * e * co) {
        return [m * d * ci, co * kh * kw * (ci / groups), co];
      }
      break;
    }
    case 'resize': if (g <= 2 && count === c * e * f) return [m * d * f]; break;
    case 'attention':
      if (c % e === 0 && g <= 1 && (!g || m === d) && h <= 1 && count === m * c * f) {
        return h ? [count, d * e * f, d * e * f, 1] : [count, d * e * f, d * e * f];
      }
      break;
    case 'rope': if (count === m * d * c && e > 0 && e <= c && e % 2 === 0) return [count, m * e]; break;
    case 'embedding': if (count === m * d) return [m, d * c]; break;
    case 'slice': if (count === m * d && e + d <= c) return [m * c]; break;
    case 'softmax': if (count % m === 0) return [count]; break;
    case 'pool': if (count === d && c <= 1) return c ? [m * d, m] : [m * d]; break;
    case 'to_nchw': case 'to_nhwc': if (count === m * d * c) return [count]; break;
    case 'affine': if (count % m === 0) return [count, m, m]; break;
    case 'last': if (count === d) return [m * d]; break;
    case 'time_norm': if (count === m * d) return [count, d, d]; break;
    case 'concat': if (count === m + d) return [m, d]; break;
    case 'token_probability': if (count === 1 && d < m) return [m]; break;
    case 'max_pool': if (p.slice(0, 9).every(Boolean) && count === c * e * f) return [m * d * f]; break;
    case 'qkv_attention':
      if (m === d && c % e === 0 && f >= 1 && f <= 128 && g <= 1 && h > 0 &&
          h <= f && h % 2 === 0 && count === m * c * f) return [m * (c + 2 * e) * f, m * h];
      break;
    case 'audio_length':
      if (count === 1 && (m === 0 && d && c || m === 1 && p.slice(2).every(Boolean))) return [1];
      break;
    case 'mask_tail': if (count % m === 0 && d <= 1) return [count, 1]; break;
    default: break;
  }
  throw new RangeError(`Invalid operation shape for ${op}`);
}

export function validatePlan(manifest, weights) {
  const { arena_bytes: arena, total_bytes: size, input_shape: shape, output_count: outputs, steps } = manifest;
  const integer = n => Number.isSafeInteger(n) && n > 0;
  const aligned = n => Number.isSafeInteger(n) && n >= 0 && n % 4 === 0;
  const inputCount = shape?.reduce((a, b) => a * b, 1);
  if (manifest.format !== 'tinyfused-v02-plan' || manifest.version !== 1 || !Array.isArray(steps) ||
      !steps.length || !(weights instanceof Uint8Array) || !aligned(size) || size !== weights.byteLength ||
      !aligned(arena) || arena >= 2 ** 32 || !shape?.length || !shape.every(integer) ||
      !integer(inputCount) || inputCount * 4 > arena || !integer(outputs)) {
    throw new TypeError('Invalid voice/pose/face execution plan');
  }
  let live = [[0, inputCount * 4]];
  const packed = manifest.tensors == null ? [[0, size]] : Object.values(manifest.tensors)
    .map(({ offset, nbytes }) => {
      if (!aligned(offset) || !aligned(nbytes) || !nbytes || offset + nbytes > size) {
        throw new RangeError('Invalid packed operand extent');
      }
      return [offset, offset + nbytes];
    });
  const layouts = [];
  const validated = steps.map(([op, work, params, refs, dest]) => {
    if (!integer(work) || work > 2 ** 29 || params.length > 16 ||
        params.some(n => !Number.isInteger(n) || n < 0 || n >= 2 ** 31)) {
      throw new RangeError(`Invalid operation parameters for ${op}`);
    }
    const p = Array.from({ length: 16 }, (_, i) => params[i] ?? 0);
    const sizes = operandSizes(op, work, p);
    const output = work * (op === 'udp' ? 3 : 1);
    const end = dest + output * 4;
    if (refs.length !== sizes.length) throw new RangeError('Invalid operation operands');
    if (!aligned(dest) || end > arena) throw new RangeError('Invalid operation destination');
    const sources = refs.map(([at, weight], i) => {
      const stop = at + sizes[i] * 4;
      if (typeof weight !== 'boolean' || !aligned(at) || !integer(sizes[i]) ||
          !(weight ? packed : live).some(([start, limit]) => at >= start && stop <= limit)) {
        throw new RangeError('Invalid operation source extent');
      }
      if (!weight && at < end && dest < stop) throw new RangeError('Operation source and destination overlap');
      return [at, weight];
    });
    live = live.filter(([start, stop]) => stop <= dest || start >= end);
    live.push([dest, end]);
    layouts.push({ sizes, output });
    return [op, work, p, sources, dest];
  });
  if (layouts.at(-1).output !== outputs) throw new RangeError('Invalid operation output count');
  return { inputCount, layouts, steps: validated, variant: manifest.variant, arena, size, outputs };
}

export function validateAudioLength(input, variant) {
  if (variant !== 'smart-turn-v2') return;
  const length = input[input.length - 1];
  if (!Number.isInteger(length) || length < 400 || length >= input.length) {
    throw new RangeError('Invalid Smart-Turn v2 audio length');
  }
}
