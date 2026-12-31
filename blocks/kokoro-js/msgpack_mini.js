// msgpack_mini.js — minimal MessagePack decoder for spaCy / thinc / srsly files.
// SPDX-License-Identifier: MIT
// Maps decode to JS Map (keys may be BigInt for uint64 / int64, or strings; bin keys become strings);
// uint64 / int64 decode to BigInt; bin decodes to Uint8Array; ext decodes to {ext: type, data}.
// msgpack-numpy arrays ({nd: true, type, shape, data}) are turned into {dtype, shape, data: TypedArray}.
const td = new TextDecoder();
export function unpack(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let p = 0;
  const str = n => { const s = td.decode(u8.subarray(p, p + n)); p += n; return s; };
  const bin = n => { const b = u8.subarray(p, p + n); p += n; return b; };
  const arr = n => { const a = new Array(n); for (let i = 0; i < n; i++) a[i] = read(); return a; };
  const map = n => {
    const m = new Map();
    for (let i = 0; i < n; i++) { let k = read(); if (k instanceof Uint8Array) k = td.decode(k); const v = read(); m.set(k, v); }
    return numpyFix(m);
  };
  const ext = (n) => { const t = dv.getInt8(p); p += 1; return { ext: t, data: bin(n) }; };
  function read() {
    const b = u8[p++];
    if (b <= 0x7f) return b;
    if (b >= 0xe0) return b - 0x100;
    if ((b & 0xf0) === 0x80) return map(b & 0x0f);
    if ((b & 0xf0) === 0x90) return arr(b & 0x0f);
    if ((b & 0xe0) === 0xa0) return str(b & 0x1f);
    let v;
    switch (b) {
      case 0xc0: return null;
      case 0xc2: return false;
      case 0xc3: return true;
      case 0xc4: v = u8[p]; p += 1; return bin(v);
      case 0xc5: v = dv.getUint16(p); p += 2; return bin(v);
      case 0xc6: v = dv.getUint32(p); p += 4; return bin(v);
      case 0xc7: v = u8[p]; p += 1; return ext(v);
      case 0xc8: v = dv.getUint16(p); p += 2; return ext(v);
      case 0xc9: v = dv.getUint32(p); p += 4; return ext(v);
      case 0xca: v = dv.getFloat32(p); p += 4; return v;
      case 0xcb: v = dv.getFloat64(p); p += 8; return v;
      case 0xcc: v = u8[p]; p += 1; return v;
      case 0xcd: v = dv.getUint16(p); p += 2; return v;
      case 0xce: v = dv.getUint32(p); p += 4; return v;
      case 0xcf: v = dv.getBigUint64(p); p += 8; return v;
      case 0xd0: v = dv.getInt8(p); p += 1; return v;
      case 0xd1: v = dv.getInt16(p); p += 2; return v;
      case 0xd2: v = dv.getInt32(p); p += 4; return v;
      case 0xd3: v = dv.getBigInt64(p); p += 8; return v;
      case 0xd4: return ext(1);
      case 0xd5: return ext(2);
      case 0xd6: return ext(4);
      case 0xd7: return ext(8);
      case 0xd8: return ext(16);
      case 0xd9: v = u8[p]; p += 1; return str(v);
      case 0xda: v = dv.getUint16(p); p += 2; return str(v);
      case 0xdb: v = dv.getUint32(p); p += 4; return str(v);
      case 0xdc: v = dv.getUint16(p); p += 2; return arr(v);
      case 0xdd: v = dv.getUint32(p); p += 4; return arr(v);
      case 0xde: v = dv.getUint16(p); p += 2; return map(v);
      case 0xdf: v = dv.getUint32(p); p += 4; return map(v);
    }
    throw new Error('msgpack: bad byte 0x' + b.toString(16) + ' at ' + (p - 1));
  }
  const out = read();
  return out;
}
const DT = { '<f4': Float32Array, '<f8': Float64Array, '<i4': Int32Array, '<u4': Uint32Array, '<i8': BigInt64Array, '<u8': BigUint64Array, '|u1': Uint8Array, '<i2': Int16Array };
function numpyFix(m) {
  if (m.get('nd') !== true || !m.has('data')) return m;
  let type = m.get('type'); if (type instanceof Uint8Array) type = td.decode(type);
  const shape = m.get('shape');
  const data = m.get('data');
  const T = DT[type];
  if (!T) return { dtype: type, shape, raw: data };
  const copy = data.slice(); // align
  return { dtype: type, shape, data: new T(copy.buffer, 0, copy.byteLength / T.BYTES_PER_ELEMENT) };
}
// helpers
export const get = (m, k) => (m instanceof Map ? m.get(k) : m?.[k]);
export function describe(v, depth = 0) {
  if (v === null || typeof v !== 'object') return typeof v === 'bigint' ? v.toString() + 'n' : v;
  if (v instanceof Uint8Array) return `bin(${v.length})`;
  if (v.dtype) return `ndarray(${v.dtype}, [${v.shape}])`;
  if (v.ext !== undefined) return `ext(${v.ext}, ${v.data.length} B)`;
  if (Array.isArray(v)) return depth > 8 ? `[…${v.length}]` : v.map(x => describe(x, depth + 1));
  if (v instanceof Map) {
    if (v.size > 40) return `Map(${v.size}) first keys ${[...v.keys()].slice(0, 5).map(String)}`;
    const o = {};
    for (const [k, x] of v) o[String(k)] = describe(x, depth + 1);
    return o;
  }
  return String(v);
}
