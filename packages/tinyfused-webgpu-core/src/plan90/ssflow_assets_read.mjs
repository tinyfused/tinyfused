// SPDX-License-Identifier: MIT
import { f16ArrayToF32 } from './tfw_loader.mjs';
import {
  assertFiniteF32, decodeUtf8Strict, isLittleEndian, sha256Hex, shapeMatches, u8ByteLength,
} from './bark_assets_read.mjs';

// Internal to ssflowAssets. Use checkpoint order [out,in] for every projection.
export function ssflowLayout() {
  const layout = new Map();
  function linear(name,output,input,dtype='F32') {
    layout.set(name+'.weight',[dtype,[output,input]]);
    layout.set(name+'.bias',[dtype,[output]]);
  }
  linear('input_layer',1024,8);
  linear('out_layer',8,1024);
  linear('t_embedder.mlp.0',1024,256);
  linear('t_embedder.mlp.2',1024,1024);
  layout.set('pos_emb',['F32',[4096,1024]]);
  for (let i=0; i<24; i++) {
    const p='blocks.'+i+'.';
    for (const key of ['weight','bias']) layout.set(p+'norm2.'+key,['F32',[1024]]);
    for (const key of ['q','k']) layout.set(p+'self_attn.'+key+'_rms_norm.gamma',['F32',[16,64]]);
    linear(p+'adaLN_modulation.1',6144,1024,'F16');
    linear(p+'self_attn.to_qkv',3072,1024,'F16');
    linear(p+'self_attn.to_out',1024,1024,'F16');
    linear(p+'cross_attn.to_q',1024,1024,'F16');
    linear(p+'cross_attn.to_kv',2048,1024,'F16');
    linear(p+'cross_attn.to_out',1024,1024,'F16');
    linear(p+'mlp.mlp.0',4096,1024,'F16');
    linear(p+'mlp.mlp.2',1024,4096,'F16');
  }
  return layout;
}

function check(ok) {
  if (!ok) throw Error('Invalid SSFlow checkpoint layout');
}

const finite = values => assertFiniteF32(values, 'Nonfinite SSFlow parameter');

function parseSsflowTensors(bytes, start, size, layout, meta) {
  const tensors = new Map();
  let end = 0;
  for (const [name, info] of Object.entries(meta)) {
    const schema = layout.get(name);
    check(schema && info?.dtype === schema[0] && Object.keys(info).length === 3 && shapeMatches(info.shape, schema[1]));
    const count = schema[1].reduce((a, b) => a * b);
    const Type = info.dtype === 'F16' ? Uint16Array : Float32Array;
    const next = end + count * Type.BYTES_PER_ELEMENT;
    check(shapeMatches(info.data_offsets, [end, next]) && start + next <= size);
    tensors.set(name, new Type(bytes.buffer, start + end, count));
    end = next;
  }
  check(start + end === size && tensors.size === layout.size);
  return tensors;
}

function reader(bytes, { header, size, layout }) {
  const start = header + 8;
  check(start <= size && start % 8 === 0 && new DataView(bytes.buffer).getBigUint64(0, true) === BigInt(header));
  const meta = JSON.parse(decodeUtf8Strict(bytes.subarray(8, start)));
  const tensors = parseSsflowTensors(bytes, start, size, layout, meta);
  const checked = new Set();
  return (name, shape) => {
    const data = tensors.get(name);
    if (!data || !shapeMatches(shape, layout.get(name)[1])) throw Error('Wrong SSFlow tensor or shape');
    // Keep only borrowed, aligned views. Caching all widened tensors would exceed 2 GiB.
    const values = data instanceof Uint16Array ? f16ArrayToF32(data) : data;
    if (!checked.has(name)) {
      finite(values);
      checked.add(name);
    }
    return values;
  };
}

export async function readSsflow(graphSource, weightSource, spec) {
  const size = u8ByteLength(graphSource);
  const digest = spec.graphs.get(size);
  if (!digest) throw Error('Expected SSFlow graph bytes');
  if (u8ByteLength(weightSource) !== spec.size) throw Error('Expected SSFlow weights bytes');
  // Own both byte ranges before the first await, including offset Node Buffer slices.
  const graph = new Uint8Array(graphSource);
  const weights = new Uint8Array(weightSource);
  if (await sha256Hex(graph) !== digest) throw Error('SSFlow graph SHA-256 mismatch');
  check(isLittleEndian());
  // c4 is unaligned in both graphs. Copy its 512 raw bytes into aligned storage.
  const c4 = graph.slice(spec.offset, spec.offset + 512);
  if (c4.length !== 512 || await sha256Hex(c4) !== spec.freqHash) throw Error('SSFlow c4 SHA-256 mismatch');
  const freqs = new Float32Array(c4.buffer);
  finite(freqs);
  if (await sha256Hex(weights) !== spec.digest) throw Error('SSFlow weights SHA-256 mismatch');
  return { get: reader(weights, spec), freqs, dynamic: size === spec.dynamicSize };
}
