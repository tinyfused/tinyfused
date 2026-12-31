// SPDX-License-Identifier: MIT

function matches(Tensor, tensor, dims) {
  if (
    !(tensor instanceof Tensor) ||
    Object.getPrototypeOf(tensor) !== Tensor.prototype ||
    Object.hasOwn(tensor, 'data') ||
    tensor.location !== 'cpu' ||
    tensor.dims.length !== dims.length ||
    dims.some((size, i) => tensor.dims[i] !== size)
  )
    return false;
  return true;
}

const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const tag = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;
const viewLength = Object.getOwnPropertyDescriptor(typedArray, 'length').get;

// ORT reads the underlying bytes. A numeric copy of a disguised view may
// instead convert them, or ignore a shadowed offset used by the peer.
function unmodified(view) {
  for (let proto = view; proto !== typedArray; proto = Object.getPrototypeOf(proto)) {
    if (
      !proto ||
      ['buffer', 'byteOffset', 'byteLength', 'length'].some((key) => Object.hasOwn(proto, key))
    )
      return false;
  }
  return true;
}

function storage(data, Type) {
  return (
    ArrayBuffer.isView(data) &&
    data instanceof Type &&
    tag.call(data) === Type.name &&
    unmodified(data) &&
    data.byteLength > 0
  );
}

// The caller's own FP32 array, for inputs too large to copy. The kernel must
// read it before it first waits, and has no guarantee about its values.
export function borrowed(Tensor, tensor, dims) {
  const data = own(Tensor, tensor, dims, 'float32', Float32Array);
  if (data?.length === dims.reduce((a, b) => a * b)) return data;
}

function own(Tensor, tensor, dims, type, ArrayType) {
  if (!matches(Tensor, tensor, dims) || tensor.type !== type) return;
  const data = tensor.data;
  if (storage(data, ArrayType)) return data;
}

// Returns a copy, so that later writes by the caller or another thread cannot
// change values that were already checked.
export function snapshot(Tensor, tensor, dims, integer) {
  const ArrayType = integer ? Int32Array : Float32Array;
  const data = own(Tensor, tensor, dims, integer ? 'int32' : 'float32', ArrayType);
  if (!data) return;
  // A length-tracking view may already have grown past the declared shape.
  // Check again on the private copy in case it changed during construction.
  const length = dims.reduce((a, b) => a * b);
  if (viewLength.call(data) !== length) return;
  const copy = new ArrayType(data);
  if (viewLength.call(copy) === length) return copy;
}

export function read(Tensor, feeds, shapes, ...integers) {
  if (
    !feeds ||
    Object.getPrototypeOf(feeds) !== Object.prototype ||
    Reflect.ownKeys(feeds).length !== Object.keys(shapes).length
  )
    return;
  const values = {};
  for (const [name, dims] of Object.entries(shapes)) {
    const entry = Object.getOwnPropertyDescriptor(feeds, name);
    if (!entry?.enumerable) return;
    const data = snapshot(Tensor, entry.value, dims, integers.includes(name));
    if (!data) return;
    values[name] = data;
  }
  return values;
}

export function bounded(array, limit) {
  for (let i = 0; i < array.length; i++) if (!(Math.abs(array[i]) <= limit)) return false;
  return true;
}

// Each finite FP32 term has magnitude below 2^128, so even 2^53
// terms cannot overflow a JS Number. A NaN or infinity makes the final
// sum non-finite, including opposite infinities. Visit all eight lanes
// and the tail without trusting a user-overridden iterator or callback.
export function finiteBlock(view, length) {
  let a = 0, b = 0, c = 0, d = 0, i = 0;
  for (; i + 7 < length; i += 8) {
    a += view[i] + view[i + 4];
    b += view[i + 1] + view[i + 5];
    c += view[i + 2] + view[i + 6];
    d += view[i + 3] + view[i + 7];
  }
  for (; i < length; ++i) a += view[i];
  return Number.isFinite(a + b + c + d);
}

export function tensor(Tensor, name, data, dims) {
  const length = dims.reduce((a, b) => a * b);
  if (
    !(data instanceof Float32Array) ||
    tag.call(data) !== 'Float32Array' ||
    viewLength.call(data) !== length || data.length !== length ||
    !finiteBlock(data, length)
  )
    throw Error('Invalid ' + name);
  return new Tensor('float32', data, dims.slice());
}

export function validSlot({ mask, slot }) {
  const pos = slot.indexOf(1);
  if (pos < 0 || !slot.every((v, i) => i === pos || v === 0)) return false;
  if (!mask.includes(0) || !mask.every((v) => v === 0 || v === -1e9)) return false;
  return true;
}
