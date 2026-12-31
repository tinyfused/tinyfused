// SPDX-License-Identifier: MIT
import { fields, varintAt } from '../onnx.js';
import { uleb } from './encoder.mjs';

const encoderHash = '6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09';
const text = new TextDecoder();
const bytes = (s) => new TextEncoder().encode(s);
const field = (id, payload) => [...uleb(id * 8 + 2), ...uleb(payload.length), ...payload];
const scalar = (id, n) => [...uleb(id * 8), ...uleb(n)];
const get = (data, id) => [...fields(data)].find(([f]) => f === id)?.[2];
const name = (data, id) => text.decode(get(data, id));
const frames = '/Gather_output_0';
const slice = '/pos_enc/Slice_output_0';
export const input = frames,
  output = slice + '_quantized',
  offset = slice + '_zero_point';
export const width = 1024;
const dims = [1, 'positions', width];

function tensor(id, key, type, shape) {
  const axes = shape.flatMap((d) => field(1, typeof d === 'string' ? field(2, bytes(d)) : scalar(1, d)));
  const spec = field(1, [...scalar(1, type), ...field(2, axes)]);
  return Uint8Array.from(field(id, [...field(1, bytes(key)), ...field(2, spec)]));
}

// Reuse untouched serialized fields. Never spread a large weight tensor onto the stack.
function graphBlob(header, content) {
  const size = content.reduce((n, part) => n + part.length, 0);
  return new Blob([...header, Uint8Array.of(58, ...uleb(size)), ...content]);
}

function projection(node) {
  const [, weight, , zero] = [...fields(node)].filter(([id]) => id === 1).map(([, , v]) => text.decode(v));
  return { weight, zero, result: name(node, 2) };
}

function readProjection({ weight, zero, result }, tensors) {
  const w = get(tensors.get(weight), 9);
  const z = get(tensors.get(zero), 5);
  const zp = typeof z === 'number' ? z : varintAt(z, 0)[0];
  if (w.length !== width * width || zp > 255) throw Error('Invalid position projection');
  return { result, w: new Uint8Array(w), zp };
}

export async function splitEncoder(data) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  if (Array.from(digest, (v) => v.toString(16).padStart(2, '0')).join('') !== encoderHash) return null;
  const header = [],
    body = [],
    positions = [],
    products = [],
    tensors = new Map();
  for (const [id, , v, raw] of fields(data)) {
    if (id !== 7) {
      header.push(raw);
      continue;
    }
    for (const entry of fields(v)) {
      const [tag, , node, source] = entry;
      if (tag === 1) {
        const result = name(node, 2);
        if (result.startsWith('/pos_enc/') || result === 'onnx::Slice_780') positions.push(source);
        if (name(node, 4) === 'MatMulInteger' && name(node, 1) === output) {
          products.push(projection(node));
          continue;
        }
      }
      if (tag === 5) tensors.set(name(node, 8), node);
      if (tag === 2) positions.push(source);
      body.push(entry);
    }
  }
  if (products.length !== 24) throw Error('Unexpected Parakeet layer count');
  const removed = new Set(products.flatMap((p) => [p.weight, p.zero]));
  const main = body.filter(([tag, , v]) => tag !== 5 || !removed.has(name(v, 8))).map(([, , , raw]) => raw);
  for (const p of products) main.push(tensor(11, p.result, 6, dims));
  positions.push(tensor(11, frames, 7, []), tensor(12, output, 2, dims), tensor(12, offset, 2, []));
  return {
    encoder: graphBlob(header, main),
    positions: graphBlob(header, positions),
    layers: products.map((p) => readProjection(p, tensors)),
  };
}
