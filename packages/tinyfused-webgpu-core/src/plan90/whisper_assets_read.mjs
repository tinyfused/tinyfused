// SPDX-License-Identifier: MIT
// Internal to the Whisper loader. Never take a layout or a digest from a caller's file.
import {
  assertFiniteF32, decodeUtf8Strict, isLittleEndian, sha256Hex, shapeMatches, u8ByteLength,
} from './bark_assets_read.mjs';

export function whisperLayout() {
  const shapes = new Map();
  function affine(name,outputs,...inputs) {
    shapes.set(name+'.weight',[outputs,...inputs]);
    shapes.set(name+'.bias',[outputs]);
  }
  affine('model.encoder.conv1',384,80,3);
  affine('model.encoder.conv2',384,384,3);
  shapes.set('model.encoder.embed_positions.weight',[1500,384]);
  shapes.set('model.decoder.embed_positions.weight',[448,384]);
  // The token embedding is also the logits head. There is no separate proj_out.
  shapes.set('model.decoder.embed_tokens.weight',[51865,384]);
  for (const side of ['model.encoder','model.decoder']) {
    affine(side+'.layer_norm',384);
    const attention = side === 'model.encoder' ? ['self_attn'] : ['self_attn','encoder_attn'];
    for (let i=0; i<4; i++) {
      const prefix = side+'.layers.'+i+'.';
      for (const kind of attention) {
        const name = prefix+kind;
        shapes.set(name+'.k_proj.weight',[384,384]);
        for (const key of ['q_proj','v_proj','out_proj']) affine(name+'.'+key,384,384);
        affine(name+'_layer_norm',384);
      }
      affine(prefix+'fc1',1536,384);
      affine(prefix+'fc2',384,1536);
      affine(prefix+'final_layer_norm',384);
    }
  }
  return shapes;
}

function requireLayout(ok) {
  if (!ok) throw Error('Invalid Whisper checkpoint layout');
}

function parseWhisperTensors(bytes, start, size, layout, header) {
  const tensors = new Map();
  let end = 0;
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const dims = layout.get(name);
    requireLayout(dims && info?.dtype === 'F32' && Object.keys(info).length === 3 && shapeMatches(info.shape, dims));
    const count = dims.reduce((a, b) => a * b);
    const next = end + count * 4;
    requireLayout(shapeMatches(info.data_offsets, [end, next]) && start + next <= size);
    const data = new Float32Array(bytes.buffer, start + end, count);
    assertFiniteF32(data, 'Whisper nonfinite tensor ' + name);
    tensors.set(name, data);
    end = next;
  }
  requireLayout(start + end === size && tensors.size === layout.size);
  return tensors;
}

function parseWhisperHeader(bytes, headerSize, size, layoutSize) {
  const start = 8 + headerSize;
  const headerLenOk = new DataView(bytes.buffer).getBigUint64(0, true) === BigInt(headerSize);
  requireLayout(headerLenOk && start % 4 === 0 && start <= size && isLittleEndian());
  const header = JSON.parse(decodeUtf8Strict(bytes.subarray(8, start)));
  const metaOk = header?.__metadata__?.format === 'pt' && Object.keys(header.__metadata__).length === 1;
  requireLayout(metaOk && Object.keys(header).length === layoutSize + 1);
  return { start, header };
}

export async function readCheckpoint(source, { size, headerSize, digest, layout }) {
  if (u8ByteLength(source) !== size) throw Error('Expected Whisper checkpoint bytes');
  // Copy exactly the supplied view, including when source is a Node Buffer.
  const bytes = new Uint8Array(source);
  if (await sha256Hex(bytes) !== digest) throw Error('Whisper checkpoint SHA-256 mismatch');

  const { start, header } = parseWhisperHeader(bytes, headerSize, size, layout.size);
  const tensors = parseWhisperTensors(bytes, start, size, layout, header);
  return (name, shape) => {
    const data = tensors.get(name);
    if (!data || !shapeMatches(shape, layout.get(name))) throw Error('Wrong Whisper tensor or shape');
    return data;
  };
}
