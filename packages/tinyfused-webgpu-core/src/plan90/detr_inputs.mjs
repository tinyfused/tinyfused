// SPDX-License-Identifier: MIT
// Snapshot each call before GPU initialization. Geometry belongs to the input,
// so it must never be cached with the model's weights.
const typed = Object.getPrototypeOf(Float32Array.prototype);
const viewType = Object.getOwnPropertyDescriptor(typed, Symbol.toStringTag).get;
const viewLength = Object.getOwnPropertyDescriptor(typed, 'length').get;

function requireDetr(ok, field) {
  if (!ok) throw new RangeError('Invalid Plan-90 DETR ' + field);
}

function size(n) {
  requireDetr(Number.isSafeInteger(n) && n > 0 && n <= 0xffffffff, 'dimension');
  return n;
}

// Both packers branch on int(config.get(...)) but retain the input JSON.
function packedFlag(value, fallback) {
  if (value === undefined) return fallback;
  if ([true, 1, '1'].includes(value)) return true;
  if ([false, 0, '0'].includes(value)) return false;
  throw new RangeError('Invalid Plan-90 DETR flag');
}

function decoderConfig(config) {
  const c = { ...config };
  c.use_deform = packedFlag(c.use_deform, true);
  c.has_text_ca = packedFlag(c.has_text_ca, false);
  requireDetr(c.heads_only === undefined || typeof c.heads_only === 'boolean', 'heads_only');
  return c;
}

function tensor(view, count, field) {
  requireDetr(viewType.call(view) === 'Float32Array' && viewLength.call(view) === size(count), field);
  const copy = new Float32Array(view);
  for (let i = 0; i < count; i++) requireDetr(Number.isFinite(copy[i]), field);
  return copy;
}

function geometry(shapes, levels, S) {
  requireDetr(Array.isArray(shapes) && shapes.length === levels && levels <= S, 'level count');
  const meta = new Uint32Array(size(3 * levels));
  let start = 0;
  for (let i = 0; i < levels; i++) {
    const pair = shapes[i];
    requireDetr(Array.isArray(pair) && pair.length === 2, 'level shape');
    const height = size(pair[0]), width = size(pair[1]);
    meta.set([height, width, start], 3 * i);
    start += size(height * width);
    requireDetr(start <= S, 'level extent');
  }
  requireDetr(start === S, 'level extent');
  return meta;
}

function checkDecoder(c, M, gpu) {
  const D = c.d_model;
  requireDetr(D % size(c.num_heads) === 0, 'head width');
  size(Math.max(M, D) * size(c.mlp_dim));
  size(Math.max(M, D) * 3 * D);
  if (gpu) {
    requireDetr(c.use_deform, 'WebGPU dense decoder');
    requireDetr(!c.has_text_ca, 'WebGPU text attention');
  }
  if (gpu || c.use_deform) {
    const offsets = 2 * c.num_heads * size(c.num_levels) * size(c.num_points);
    size(Math.max(M, D) * Math.ceil(offsets / 8) * 8);
  }
}

function decoderInputs(frame, x, gpu) {
  const { config: c, B, Q } = frame;
  const S = size(x.S);
  frame.S = S;
  frame.memory = tensor(x.memory, B * S * c.d_model, 'memory');
  if (gpu || c.use_deform) {
    const levels = size(c.num_levels);
    frame.ref_pts = tensor(x.ref_pts, B * Q * levels * 2, 'reference points');
    frame.meta = geometry(x.level_shapes, levels, S);
  }
  if (c.has_text_ca) {
    const text = x.text;
    if (text !== undefined) {
      frame.St = size(x.St);
      frame.text = tensor(text, B * frame.St * c.d_model, 'text');
    }
  }
}

export function prepareDetr(config, x, gpu) {
  const c = decoderConfig(config);
  const B = size(x?.B), Q = size(x.Q), D = size(c.d_model), M = B * Q;
  if (c.num_layers !== 0) size(c.num_layers);
  requireDetr(size(c.num_classes) <= size(c.num_classes_pad), 'class padding');
  size(Math.max(M, D) * Math.max(c.num_classes_pad, c.num_classes + 4, D, 8));
  const frame = { config: c, B, Q, queries: tensor(x.queries, M * D, 'queries') };
  if (c.heads_only === true) {
    requireDetr(c.num_layers === 0 && [x.S, x.memory, x.level_shapes, x.ref_pts].every(v => v === undefined), 'heads input');
    return frame;
  }
  if (c.num_layers) checkDecoder(c, M, gpu);
  decoderInputs(frame, x, gpu);
  return frame;
}
