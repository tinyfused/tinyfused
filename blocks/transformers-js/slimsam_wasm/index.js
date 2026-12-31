// SPDX-License-Identifier: MIT
import { createProjection } from '../vit_projection.js';
import { DECODER, WEIGHTS, positionalEmbedding } from '../slimsam.js';
import { decoderInits, decoderWeights, decodeRef } from '../sam_dec_ref.js';
import { createSpatialAttention } from './attention.js';
import { createEncoder } from './encoder.js';

async function verified(get, url, expected) {
  const response = await get(url);
  if (!response.ok) throw Error('SlimSAM HTTP ' + response.status);
  const bytes = await response.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== expected)
    throw Error('SlimSAM checksum mismatch ' + url);
  return bytes;
}

// Both files are pinned. The encoder reads the vision tensors and Fourier
// matrix only, the decoder consumes the same ONNX initializers as WebGPU.
async function encoderWeights(get) {
  const bytes = await verified(get, WEIGHTS, 'b0ee221e3d33935807a820c157fec81a537b3b9979edc88b148a8dae8bbdd5d2');
  const length = Number(new DataView(bytes).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, length)));
  const read = ({ data_offsets: [start, end] }) => new Float32Array(bytes, 8 + length + start, (end - start) / 4);
  const w = {};
  for (const [name, data] of Object.entries(header)) {
    if (name.startsWith('vision_encoder.')) w[name.slice(15)] = read(data);
  }
  return { w, positional: positionalEmbedding(read(header['shared_image_embedding.positional_embedding'])) };
}

export async function createWasm(get) {
  const project = await createProjection();
  const attention = await createSpatialAttention();
  const { w, positional } = await encoderWeights(get);
  const bytes = await verified(get, DECODER, 'f4514391764fbd56e08e119060d874ecd7d52994bfb1968af159e12d4943b5bb');
  const weights = decoderWeights(decoderInits(new Uint8Array(bytes)));
  const encode = createEncoder(w, project, attention);
  return {
    backend: 'wasm', kernels: 'simd128', positional, encode,
    decode: (image, points, labels) => decodeRef(weights, image, positional, points, labels, project),
  };
}
