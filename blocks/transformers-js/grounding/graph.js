// SPDX-License-Identifier: MIT
import { readGraph } from '../onnx_graph.js';

const digest = '267c8b00d269dc2dda0d8592812d3027abd5fb59f1cabf8e3d56f8fdf07f68ec';

// This export stacks predictions for all six layers, then gathers index -1.
// Keep the full decoder, including layer 4's reference boxes for layer 5.
// ReduceMax before TopK can consume the masked scores directly, since every
// other entry in the scatter target is -Infinity. Keep the final logit padding.
const aliases = new Map([
  ['logits', '/class_embed.0_5/ScatterND_output_0'],
  ['pred_boxes', '/Sigmoid_5_output_0'],
  ['/Gather_10_output_0', '/model/decoder/layer_norm_5/Add_1_output_0'],
  ['/Gather_9_output_0', '/model/decoder/Sigmoid_4_output_0'],
  ['/model/encoder_output_class_embed/ScatterND_output_0', '/model/encoder_output_class_embed/Where_output_0'],
]);

// All strings and the complete NodeProto are shorter than 128 bytes.
function identity(input, output) {
  const encode = (field, s) => [field, s.length, ...new TextEncoder().encode(s)];
  const node = [...encode(10, input), ...encode(18, output), ...encode(34, 'Identity')];
  return Uint8Array.of(10, node.length, ...node);
}

// The digest pins GraphProto's five-byte length and its contiguous NodeProto
// fields. Keep the initializers, graph IO and opset bytes verbatim.
const start = 24, end = 1245229;
function spans(bytes, nodes) {
  let pos = start;
  return nodes.map(() => {
    const from = pos++;
    let length = 0, scale = 1;
    do {
      length += (bytes[pos] & 127) * scale;
      scale *= 128;
    } while (bytes[pos++] & 128);
    pos += length;
    return bytes.subarray(from, pos);
  });
}

function liveNodes(bytes) {
  const { nodes } = readGraph(bytes, start, end);
  const fields = spans(bytes, nodes);
  const required = new Set(['logits', 'pred_boxes']);
  for (let i = nodes.length - 1; i >= 0; --i) {
    const node = nodes[i];
    if (!node.out.some((key) => required.has(key))) {
      fields[i] = null;
      continue;
    }
    const input = aliases.get(node.out[0]);
    if (input) fields[i] = identity(input, node.out[0]);
    for (const key of input ? [input] : node.in) required.add(key);
  }
  return fields.filter(Boolean);
}

export async function optimize(bytes) {
  if (bytes.byteLength !== 718761381) throw Error('Grounding DINO graph size');
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('') !== digest)
    throw Error('Grounding DINO graph digest');
  const fields = liveNodes(bytes);
  const size = fields.reduce((n, field) => n + field.length, 0);
  const removed = end - start - size;
  const out = new Uint8Array(bytes.length - removed);
  out.set(bytes.subarray(0, start));
  let length = 718761353 - removed;
  for (let i = 0; i < 5; i++) {
    out[19 + i] = (length & 127) | (i < 4 ? 128 : 0);
    length >>>= 7;
  }
  let pos = start;
  for (const field of fields) {
    out.set(field, pos);
    pos += field.length;
  }
  out.set(bytes.subarray(end), pos);
  return out;
}
