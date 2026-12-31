// SPDX-License-Identifier: MIT
// Internal to barkAssets. The four pinned exports use unpacked dimensions,
// raw_data and only varint / length-delimited fields at the levels visited.
const typedArray = Object.getPrototypeOf(Uint8Array.prototype);
const viewTag = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;
const viewByteLength = Object.getOwnPropertyDescriptor(typedArray, 'byteLength').get;

export function u8ByteLength(x) {
  if (ArrayBuffer.isView(x) && viewTag.call(x) === 'Uint8Array') return viewByteLength.call(x);
}

export function isLittleEndian() {
  return new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;
}

export function shapeMatches(actual, expected) {
  return Array.isArray(actual) && actual.length === expected.length &&
    expected.every((d, i) => actual[i] === d);
}

export function assertFiniteF32(values, message) {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw Error(message);
  }
}

export async function sha256Hex(bytes) {
  // Avoid a second checkpoint-sized WebCrypto snapshot on Node; no static Node imports in browser bundles.
  const node = globalThis.process;
  const createHash = node?.getBuiltinModule?.('node:crypto')?.createHash;
  if (createHash) {
    const hash = createHash('sha256');
    const yieldTask = node.getBuiltinModule('node:timers/promises')?.setImmediate;
    const chunk = 4 * 1024 * 1024;
    for (let i = 0; i < bytes.length; i += chunk) {
      if (i && yieldTask) await yieldTask();
      hash.update(bytes.subarray(i, i + chunk));
    }
    return hash.digest('hex');
  }
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, x => x.toString(16).padStart(2, '0')).join('');
}

export function decodeUtf8Strict(bytes) {
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

function check(ok) {
  if (!ok) throw Error('Invalid Bark ONNX layout');
}

// Skip opaque messages (in particular every NodeProto) and raw payloads.
// Field numbers, sizes, dtypes and dimensions all fit a positive int32.
function* fields(bytes,start,end,limit) {
  let pos = start;
  function read() {
    let n = 0;
    for (let shift=0; shift<=28; shift+=7) {
      check(pos < end);
      const b = bytes[pos++];
      check(shift < 28 || b < 8);
      n |= (b & 127) << shift;
      if (b < 128) return n;
    }
  }
  while (pos < end) {
    check(limit-- > 0);
    const key = read(), n = read();
    check(key >= 8 && (key % 8 === 0 || key % 8 === 2));
    if (key % 8 === 0) {
      yield {key,n};
    } else {
      const start = pos;
      pos += n;
      check(pos <= end);
      yield {key,n,start,end:pos};
    }
  }
}

function parseTensorHeader(bytes, field) {
  const parts = [...fields(bytes, field.start, field.end, 6)];
  const raw = parts.pop(), name = parts.pop(), type = parts.pop();
  check(Boolean(type && name && raw));
  check(type.key === 16 && [1, 6, 7].includes(type.n));
  check(name.key === 66 && name.n > 0 && name.n <= 128 && raw.key === 74);
  const dims = parts.map(({ key, n }) => {
    check(key === 8 && n > 0);
    return n;
  });
  return { raw, name, type, dims };
}

function tensor(bytes, field) {
  const { raw, name, type, dims } = parseTensorHeader(bytes, field);
  const count = dims.reduce((a, b) => a * b, 1);
  check(raw.n === count * (type.n === 7 ? 8 : 4));
  const key = decodeUtf8Strict(bytes.subarray(name.start, name.end));
  // Once verified, reclaim up to three bytes of this TensorProto's own
  // header. Moving within our snapshot avoids a second 398 MB embedding.
  const offset = raw.start - raw.start % 4;
  check(offset >= field.start);
  if (type.n !== 1) return { key };
  if (offset !== raw.start) bytes.copyWithin(offset, raw.start, raw.end);
  const data = new Float32Array(bytes.buffer, offset, count);
  for (let i = 0; i < count; i++) check(Number.isFinite(data[i]));
  return { key, dims, data };
}

export async function readBark(source, { size, digest, count, floats }) {
  if (u8ByteLength(source) !== size) throw Error('Expected Bark ONNX bytes');
  // Copy precisely the typed view (including Node Buffer slices) before awaiting.
  const bytes = new Uint8Array(source);
  if (await sha256Hex(bytes) !== digest) throw Error('Bark ONNX SHA-256 mismatch');
  check(isLittleEndian());
  // Wire keys include both the field number and its encoding. In particular
  // ModelProto.graph (7) and GraphProto.initializer (5) are embedded messages.
  const model = [...fields(bytes, 0, size, 8)];
  check(model.every(f => [8, 18, 26, 58, 66].includes(f.key)));
  const graphs = model.filter(f => f.key === 58);
  check(graphs.length === 1);
  const tensors = readBarkInitializers(bytes, graphs[0], count, floats);
  return (name, shape) => {
    const t = tensors.get(name);
    if (!t?.data || !shapeMatches(shape, t.dims)) throw Error('Wrong Bark FP32 tensor or shape');
    return t.data;
  };
}

function readBarkInitializers(bytes, graph, count, floats) {
  const tensors = new Map();
  let fp32 = 0;
  for (const field of fields(bytes, graph.start, graph.end, 640)) {
    check([10, 18, 42, 90, 98].includes(field.key));
    if (field.key !== 42) continue;
    const t = tensor(bytes, field);
    check(tensors.size < count && !tensors.has(t.key));
    tensors.set(t.key, t);
    if (t.data) fp32++;
  }
  check(tensors.size === count && fp32 === floats);
  return tensors;
}
