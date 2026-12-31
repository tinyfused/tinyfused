// SPDX-License-Identifier: MIT
export function markSamBlock0(engine) {
  return Object.defineProperty(engine, 'samBlock0', { value: true });
}

// The ONNX tail consumes the first Hiera residual in NHWC order. Its
// separate FP32 pack ends before the lateral projection or video memory.
const block0 = { dim_in: 96, dim_out: 96, heads: 1, mlp_dim: 384, win_size: 8, q_pool: 0 };
const frame = { samBlock0: true, image_matrix_dtype: 'float32', mem_layers: 0, in_c: 3, stem_dim: 96 };
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const typeOfView = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;
const lengthOfView = Object.getOwnPropertyDescriptor(typedArray, 'length').get;
const elements = {
  pos2d: 256 * 256 * 96, 'fp32.stem.w': 7 * 7 * 3 * 96, 'stem.b': 96,
  'fp32.B0.qkv.w': 96 * 288, 'B0.qkv.b': 288,
  'fp32.B0.proj.w': 96 * 96, 'B0.proj.b': 96,
  'fp32.B0.fc1.w': 96 * 384, 'B0.fc1.b': 384,
  'fp32.B0.fc2.w': 384 * 96, 'B0.fc2.b': 96,
  'B0.ln1.w': 96, 'B0.ln1.b': 96, 'B0.ln2.w': 96, 'B0.ln2.b': 96,
};

function exactFields(record, fields) {
  return record && Object.keys(record).length === Object.keys(fields).length &&
    Object.entries(fields).every(([key, value]) => Object.hasOwn(record, key) && record[key] === value);
}

function blockLayout({ tensors, bytes, manifest }) {
  if (!tensors || Object.keys(tensors).length !== Object.keys(elements).length) return false;
  let end = 0;
  for (const [name, count] of Object.entries(elements)) {
    if (!Object.hasOwn(tensors, name) || tensors[name] !== end) return false;
    end += 4 * count;
  }
  // Every tensor in this pack is already 64-byte aligned.
  return bytes?.byteLength === Math.ceil(end / 4096) * 4096 && manifest.total_bytes === bytes.byteLength;
}

export function checkSamBlock0(tfw, inputs) {
  const c = tfw.config;
  if (!('samBlock0' in c)) return false;
  if (tfw.arch !== 'sam23' || tfw.manifest?.version !== 1 || 'format' in tfw.manifest ||
      !exactFields(c, { ...frame, blocks: c.blocks }) || !Array.isArray(c.blocks) ||
      c.blocks.length !== 1 || !exactFields(c.blocks[0], block0) || !blockLayout(tfw)) {
    throw Error('Unsupported SAM block 0 pack');
  }
  const img = inputs?.img;
  if (!exactFields(inputs, { B: 1, H: 1024, W: 1024, img }) ||
      !(img instanceof Float32Array) || typeOfView.call(img) !== 'Float32Array' ||
      lengthOfView.call(img) !== 1024 * 1024 * 3 || img.length !== lengthOfView.call(img))
    throw Error('Expected SAM block 0 NHWC FP32 image');
  for (let i = 0; i < img.length; i++) {
    if (!Number.isFinite(img[i])) throw Error('Nonfinite SAM block 0 input');
  }
  return true;
}

// Native SAM packs store FP16 matrices. The optional all-FP32 image export
// uses distinct tensor names so neither format is read as the other.
export function samImageMatrix(tfw, gpu) {
  const dtype = tfw.config.image_matrix_dtype;
  if (dtype === undefined) {
    return {
      has: name => tfw.has(name),
      matrix: (name, count) => gpu ? gpu.wF16(tfw, name, count) : tfw.f16(name, count),
    };
  }
  if (dtype !== 'float32' || tfw.config.mem_layers !== 0) {
    throw Error('Unsupported SAM image weight format');
  }
  const offsets = Object.values(tfw.tensors);
  function matrix(name, count) {
    const key = 'fp32.' + name;
    const start = tfw.tensors[key];
    const end = start + count * 4;
    if (!Number.isSafeInteger(start) || start < 0 || start % 4 ||
        !Number.isSafeInteger(count) || count <= 0 || end > tfw.bytes.byteLength ||
        offsets.some(off => off > start && off < end)) {
      throw Error('Invalid SAM image matrix layout: ' + key);
    }
    return gpu ? gpu.wF32(tfw, key, count) : tfw.f32(key, count);
  }
  return { has: name => tfw.has('fp32.' + name), matrix };
}
