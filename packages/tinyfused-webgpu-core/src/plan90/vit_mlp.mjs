// SPDX-License-Identifier: MIT
// Internal only. No model or activation is retained between calls.

const registered = new WeakMap(), active = new WeakSet();
const VIT_WIDTH = 768, VIT_HIDDEN = 3072;

export function registerVitPair(proto, activate, completed, tokenKernel) {
  registered.set(proto, {
    linear: proto.linear, alloc: proto._alloc, reserve: proto._ensureBytes, activate, completed, tokenKernel,
  });
}

export function assertVitIdle(ops) {
  if (active.has(ops)) throw Error('ViT scratch in use');
}

// The class hint routes verified adapter packs. A second, core-private
// identity check runs first so foreign instances never enter reflection.
const readerHint = Symbol.for('@tinyfused/plan90/vit-wasm-fp32-reader-v2');
const readers = new WeakMap();
const cacheMethods = ['get', 'set', 'has'].map(name => [name, Map.prototype[name]]);

export function createVitRecorder(base) {
  const methods = ['f32', 'offset', 'has'].map(name => [name, base[name]]);
  return (reader, origin) => {
    const fields = new WeakMap();
    for (const [name, d] of Object.entries(Object.getOwnPropertyDescriptors(reader))) {
      if (d.value && typeof d.value === 'object') fields.set(d.value, name);
    }
    readers.set(reader, { base, methods, origin, fields });
  };
}

function standardMethod(proto, name, fn) {
  const d = Object.getOwnPropertyDescriptor(proto, name);
  return d?.value === fn && d.writable && d.configurable && !d.enumerable;
}

function standardReader(tfw, tag, record) {
  const proto = tag.proto;
  if (proto !== Object.getPrototypeOf(tfw) || Object.getPrototypeOf(proto) !== record.base ||
      Object.hasOwn(tfw, 'f16') || !standardMethod(proto, 'f16', tag.f16)) return false;
  return record.methods.every(([name, fn]) => !Object.hasOwn(tfw, name) &&
    !Object.hasOwn(proto, name) && standardMethod(record.base, name, fn));
}

function storedValue(object, name) {
  const d = Object.getOwnPropertyDescriptor(object, name);
  return d?.writable && d.configurable && d.enumerable ? d.value : undefined;
}

function standardStorage(tfw, fields) {
  for (const name of ['bytes', 'buffer', 'manifest', 'tensors', '_cache']) {
    if (fields.get(storedValue(tfw, name)) !== name) return false;
  }
  const cache = tfw._cache;
  return storedValue(tfw, 'byteOffset') === 0 && Object.getPrototypeOf(cache) === Map.prototype &&
    cacheMethods.every(([name, fn]) => !Object.hasOwn(cache, name) && standardMethod(Map.prototype, name, fn));
}

function knownLayout(tfw, prefix) {
  if (storedValue(tfw.manifest, 'version') !== 1 ||
      storedValue(tfw.manifest, 'format') !== 'plan90_vit_fp32' ||
      Object.hasOwn(tfw.bytes, 'byteLength') || tfw.bytes.byteLength !== 346275840) return false;
  return ['fc1.w', 'fc1.b', 'fc2.w', 'fc2.b'].every(key =>
    Number.isSafeInteger(storedValue(tfw.tensors, prefix + key)));
}

function fullPrecisionPair(tfw, prefix) {
  try {
    const record = readers.get(tfw);
    if (!record) return false;
    const hint = Object.getOwnPropertyDescriptor(record.origin, readerHint)?.value;
    if (!hint) return false;
    const tag = WeakMap.prototype.get.call(hint, tfw);
    return !!tag && standardReader(tfw, tag, record) && standardStorage(tfw, record.fields) &&
      knownLayout(tfw, prefix);
  } catch {
    // Refusal must precede all reads and work, even for an opaque proxy.
    return false;
  }
}

function route(ops, tfw, prefix) {
  if (!fullPrecisionPair(tfw, prefix)) return null;
  // A client may expose the public operations through an opaque proxy.
  // Only inspection is optional. Errors from either projection must escape.
  try {
    const path = registered.get(Object.getPrototypeOf(ops));
    if (!path || path.linear !== ops.linear || path.alloc !== ops._alloc || path.reserve !== ops._ensureBytes) return null;
    if (!ops.vitFmaReady || ops.e !== ops.core?.exports) return null;
    const packed = Object.getOwnPropertyDescriptor(ops.e, 'gemm_packed_f32')?.value;
    return typeof packed === 'function' ? { path, packed } : null;
  } catch {
    return null;
  }
}

export function vitLayout(m, cls, prefix) {
  const batch = cls ? m : m / 197;
  if (!Number.isInteger(batch) || batch < 1 || batch > 32) throw RangeError('ViT MLP rows');
  // Both projections use a 9 MiB W. FC1 writes its result at FC2's X.
  // The narrow X of FC1 is dead when FC2 overwrites it with Y.
  const wide = 4 * VIT_WIDTH * VIT_HIDDEN;
  const narrow = wide + 4 * m * VIT_HIDDEN;
  const panel = narrow + 4 * m * VIT_WIDTH;
  // The token MLP uses the same reduction for each image at every batch.
  const tokens = cls === false && typeof prefix === 'string' && /^L(?:[0-9]|10)\.$/.test(prefix);
  return { wide, narrow, panel, bytes: panel + 64 * VIT_HIDDEN, tokens };
}

function checkSource(v, count, buffer) {
  if (!(v instanceof Float32Array) || Object.getPrototypeOf(v) !== Float32Array.prototype ||
      v.length !== count || !(v.buffer instanceof ArrayBuffer) || v.buffer.resizable ||
      v.buffer === buffer) throw RangeError('Unexpected ViT MLP input or scratch alias');
}

function assertLive(ops, e, buffer, length, packed) {
  if (Object.getOwnPropertyDescriptor(e, 'gemm_packed_f32')?.value !== packed ||
      !ops.vitFmaReady || ops.e !== e || ops.core?.exports !== e ||
      ops.mem?.buffer !== buffer || buffer.byteLength < length)
    throw Error('ViT scratch lost');
}

function biasActivate(h, bias, activate) {
  for (let base = 0; base < h.length; base += VIT_HIDDEN) {
    for (let j = 0; j < VIT_HIDDEN; ++j) {
      // Preserve the FP32 store after bias in linear, before geluExact.
      const v = Math.fround(h[base + j] + bias[j]);
      if (!Number.isFinite(v)) throw Error('ViT FC1 nonfinite');
      h[base + j] = activate(v);
    }
  }
}

function finishVit(y, bias) {
  const out = new Float32Array(y.length);
  for (let base = 0; base < y.length; base += VIT_WIDTH) {
    for (let j = 0; j < VIT_WIDTH; ++j) {
      const v = Math.fround(y[base + j] + bias[j]);
      if (!Number.isFinite(v)) throw Error('ViT FC2 nonfinite');
      out[base + j] = v;
    }
  }
  return out;
}

export function tryVitPair(ops, tfw, x, prefix, m, cls) {
  assertVitIdle(ops);
  const pair = route(ops, tfw, prefix);
  if (!pair) return null;
  const { path, packed } = pair;
  const { wide, narrow, panel, bytes, tokens } = vitLayout(m, cls, prefix);
  const count = VIT_WIDTH * VIT_HIDDEN;
  // Resolve every weight before claiming the scratch. FC2 consumes the
  // result synchronously, with no pending hand-off on an ops instance.
  const w1 = tfw.f16(prefix + 'fc1.w', count), b1 = tfw.f32(prefix + 'fc1.b', VIT_HIDDEN);
  const w2 = tfw.f16(prefix + 'fc2.w', count), b2 = tfw.f32(prefix + 'fc2.b', VIT_WIDTH);
  const e = ops.e, prior = ops.mem.buffer;
  if (!(prior instanceof ArrayBuffer) || prior.resizable) throw Error('Unsupported ViT scratch');
  checkSource(w1, count, prior);
  checkSource(w2, count, prior);
  checkSource(b1, VIT_HIDDEN, prior);
  checkSource(b2, VIT_WIDTH, prior);
  checkSource(x, m * VIT_WIDTH, prior);
  path.reserve.call(ops, bytes);
  const buffer = ops.mem.buffer;
  assertLive(ops, e, buffer, bytes, packed);
  const four = tokens && path.tokenKernel(ops, e);
  const weight = new Float32Array(buffer, 0, count);
  const h = new Float32Array(buffer, wide, m * VIT_HIDDEN);
  const io = new Float32Array(buffer, narrow, m * VIT_WIDTH);
  active.add(ops);
  try {
    weight.set(w1);
    io.set(x);
    const fc1 = e.gemm_packed_f32;
    if (fc1 !== packed) throw Error('ViT FC1 export changed');
    if (four) four(0, narrow, wide, m, VIT_WIDTH, VIT_HIDDEN);
    else Reflect.apply(fc1, e, [0, narrow, wide, m, VIT_WIDTH, VIT_HIDDEN, panel]);
    path.completed(ops, !!four, m, VIT_WIDTH, VIT_HIDDEN);
    assertLive(ops, e, buffer, bytes, packed);
    biasActivate(h, b1, path.activate);
    assertLive(ops, e, buffer, bytes, packed);
    weight.set(w2);
    const fc2 = e.gemm_packed_f32;
    if (fc2 !== packed) throw Error('ViT FC2 export changed');
    if (four) four(0, wide, narrow, m, VIT_HIDDEN, VIT_WIDTH);
    else Reflect.apply(fc2, e, [0, wide, narrow, m, VIT_HIDDEN, VIT_WIDTH, panel]);
    path.completed(ops, !!four, m, VIT_HIDDEN, VIT_WIDTH);
    assertLive(ops, e, buffer, bytes, packed);
    return finishVit(io, b2);
  } finally {
    active.delete(ops);
  }
}
