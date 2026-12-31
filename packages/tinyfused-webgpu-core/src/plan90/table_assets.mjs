// SPDX-License-Identifier: MIT
// microsoft/table-transformer-detection at 2357cbe2b5a5d1c03e54f32764f06058933b65ab.
const checkpoint = '8f1aa73170102c038d40155e2734b343bf07e0fe12594228a8590943b01dccf7';

export async function tableAssets(weights) {
  if (!(weights instanceof Uint8Array) || weights.byteLength !== 115317516)
    throw Error('expected Table Transformer safetensors');
  // Own the exact bytes that are hashed, even for Buffer or a subarray.
  const bytes = new Uint8Array(weights);
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(digest, x => x.toString(16).padStart(2, '0')).join('') !== checkpoint)
    throw Error('unexpected Table Transformer checkpoint');
  const start = 8 + Number(new DataView(bytes.buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, start)));
  delete header.__metadata__;
  const tensors = new Map();
  let end = 0;
  for (const [key, spec] of Object.entries(header).sort((a,b) => a[1].data_offsets[0] - b[1].data_offsets[0])) {
    const {shape, dtype, data_offsets:[lo, hi]} = spec;
    const size = shape.reduce((a,b) => a * b, 1);
    const counter = dtype === 'I64' && key.endsWith('.num_batches_tracked') && !shape.length;
    if (lo !== end || (!counter && dtype !== 'F32') || hi - lo !== size * (counter ? 8 : 4))
      throw Error('invalid Table Transformer tensor ' + key);
    end = hi;
    if (!counter) tensors.set(key, {shape, data:new Float32Array(bytes.buffer, start + lo, size)});
  }
  if (start + end !== bytes.byteLength || tensors.size !== 367) throw Error('incomplete Table Transformer');
  return (key, shape) => {
    const tensor = tensors.get(key);
    if (!tensor || !Array.isArray(shape) || tensor.shape.length !== shape.length ||
        !tensor.shape.every((dim,i) => dim === shape[i])) throw Error('wrong Table Transformer tensor ' + key);
    return tensor.data;
  };
}

// The registered mask has no padding. Use the same FP32 rounding boundaries
// as cumsum, normalization and temperature scaling in TableTransformerSinePositionEmbedding.
export function tablePosition() {
  const f = Math.fround;
  function axis(length) {
    return Array.from({length}, (_,i) => {
      const row = new Float32Array(128);
      const coord = f(f((i+1) / f(length + 1e-6)) * f(2 * Math.PI));
      for (let j = 0; j < 128; j += 2) {
        const angle = f(coord / f(10000 ** (j/128)));
        row[j] = Math.sin(angle);
        row[j+1] = Math.cos(angle);
      }
      return row;
    });
  }
  const y = axis(25), x = axis(20);
  const grid = new Float32Array(500 * 256);
  for (let i = 0; i < 500; i++) {
    grid.set(y[Math.floor(i/20)], i*256);
    grid.set(x[i%20], i*256 + 128);
  }
  return grid;
}
