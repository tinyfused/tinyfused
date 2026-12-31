// onnx_graph.js — a small reader for the ONNX protobuf (tinyfused, MIT): initializers, nodes with typed attributes,
// Constant values, graph inputs / outputs, and subgraphs (If / Loop branches) read recursively. Field numbers from
// onnx.proto: ModelProto.graph 7; GraphProto node 1, name 2, initializer 5, input 11, output 12; NodeProto input 1,
// output 2, name 3, op_type 4, attribute 5; AttributeProto name 1, f 2, i 3, s 4, t 5, g 6, floats 7, ints 8,
// strings 9, type 20; TensorProto dims 1, data_type 2, float_data 4, int32_data 5, int64_data 7, name 8, raw_data 9,
// external_data 13 (key / value entries: location, offset, length), data_location 14 (1 = EXTERNAL).
// SPDX-License-Identifier: MIT
const td = new TextDecoder();
function varint(u8, p) {   // unsigned, up to 2^53 exactly; callers that need signed 64-bit use varint64
  let r = 0, s = 1, b;
  do { b = u8[p.i++]; r += (b & 0x7f) * s; s *= 128; } while (b & 0x80);
  return r;
}
function varint64(u8, p) {   // two's complement int64 (negative ints are 10-byte varints)
  let r = 0n, s = 0n, b;
  do { b = u8[p.i++]; r |= BigInt(b & 0x7f) << s; s += 7n; } while (b & 0x80);
  return Number(BigInt.asIntN(64, r));
}
/** Calls cb(field, wireType, start, end, value?) for every field of the message u8[s, e). */
function fields(u8, s, e, cb) {
  const p = { i: s };
  while (p.i < e) {
    const key = varint(u8, p), f = Math.floor(key / 8), wt = key & 7;
    if (wt === 0) { const q = p.i; const v = varint64(u8, p); cb(f, 0, q, p.i, v); }
    else if (wt === 2) { const n = varint(u8, p); cb(f, 2, p.i, p.i + n); p.i += n; }
    else if (wt === 5) { cb(f, 5, p.i, p.i + 4); p.i += 4; }
    else if (wt === 1) { cb(f, 1, p.i, p.i + 8); p.i += 8; }
    else throw new Error(`onnx: wire type ${wt}`);
  }
}
const packed = (u8, s, e) => { const p = { i: s }, out = []; while (p.i < e) out.push(varint64(u8, p)); return out; };
// aligned copy (typed views need 2 / 4 / 8-byte alignment); Uint8Array.prototype.slice, because a Node Buffer's own
// slice() is a view of its (pooled) ArrayBuffer
const copy = (u8, s, e) => Uint8Array.prototype.slice.call(u8, s, e).buffer;

// element type → [typed array, bytes per element] (anything else: Uint8Array of the raw bytes)
const ELEM = { 1: [Float32Array, 4], 10: [Uint16Array, 2], 6: [Int32Array, 4], 7: [BigInt64Array, 8], 11: [Float64Array, 8] };
/** The raw little-endian bytes u8[s, e) as the tensor's typed array: a view when the absolute offset is aligned,
 *  else an aligned copy. */
function typed(dtype, u8, s, e) {
  const [C, size] = ELEM[dtype] ?? [Uint8Array, 1];
  if ((u8.byteOffset + s) % size === 0) return new C(u8.buffer, u8.byteOffset + s, (e - s) / size);
  return new C(copy(u8, s, e));
}

/** An external_data entry (offset / length): a decimal u64 string within 2^53, else null when absent; anything else
 *  ('1e1', '1.5', '-2', 'abc', '') throws. */
function u64(t, ext, k) {
  const v = ext[k];
  if (v === undefined) return null;
  if (!/^(0|[1-9]\d*)$/.test(v) || !Number.isSafeInteger(Number(v))) throw new Error(`onnx: tensor ${t.name}: external ${k} ${JSON.stringify(v)}`);
  return Number(v);
}

/** TensorProto → { name, dims, dtype, data }: data is Float32Array (1), Uint16Array of f16 bits (10), Int32Array
 *  (6), BigInt64Array (7), Float64Array (11) or Uint8Array (anything else). A tensor in external data (data_location
 *  EXTERNAL) is { …, data: null, ext: { location, offset, length } } until readModel resolves it. */
export function readTensor(u8, s, e) {
  const t = { name: '', dims: [], dtype: 0, data: null };
  let raw = null, location = 0; const fl = [], i32 = [], i64 = [], ext = {};
  fields(u8, s, e, (f, wt, a, b, v) => {
    if (f === 1) { if (wt === 0) t.dims.push(v); else t.dims.push(...packed(u8, a, b)); }
    else if (f === 2) t.dtype = v;
    else if (f === 8) t.name = td.decode(u8.subarray(a, b));
    else if (f === 9) raw = [a, b];
    else if (f === 4) { if (wt === 2) fl.push(...new Float32Array(copy(u8, a, b))); else fl.push(new Float32Array(copy(u8, a, b))[0]); }
    else if (f === 5) { if (wt === 2) i32.push(...packed(u8, a, b)); else i32.push(v); }
    else if (f === 7) { if (wt === 2) i64.push(...packed(u8, a, b)); else i64.push(v); }
    else if (f === 13) {   // StringStringEntryProto { key 1, value 2 }
      let k = '', val = '';
      fields(u8, a, b, (g, _w, x, y) => { if (g === 1) k = td.decode(u8.subarray(x, y)); else if (g === 2) val = td.decode(u8.subarray(x, y)); });
      ext[k] = val;
    } else if (f === 14) location = v;
  });
  const n = t.dims.reduce((x, y) => x * y, 1);
  if (location === 1) {   // EXTERNAL
    if (!ext.location) throw new Error(`onnx: tensor ${t.name} is external without a location`);
    t.ext = { location: ext.location, offset: u64(t, ext, 'offset') ?? 0, length: u64(t, ext, 'length') };
    return t;
  }
  if (raw) {
    const buf = copy(u8, raw[0], raw[1]);
    t.data = typed(t.dtype, new Uint8Array(buf), 0, buf.byteLength);
  } else if (t.dtype === 1) t.data = Float32Array.from(fl);
  else if (t.dtype === 7) t.data = BigInt64Array.from(i64.map(BigInt));
  else if (t.dtype === 10) t.data = Uint16Array.from(i32);   // f16 bits travel in int32_data
  else t.data = Int32Array.from(i32);
  if (t.data.length !== n && !(n === 1 && t.dims.length === 0 && t.data.length === 1)) {
    if (!(t.data.length === 0 && n === 0)) throw new Error(`onnx: tensor ${t.name} has ${t.data.length} values for dims [${t.dims}] (dtype ${t.dtype}, bytes ${s}..${e})`);
  }
  return t;
}

/** An external tensor's values from its data file (`external`: Map location → Uint8Array): bounds and length checked. */
function resolveExternal(t, external) {
  const { location, offset } = t.ext, src = external?.get(location);
  if (!src) throw new Error(`onnx: external data ${location} missing (tensor ${t.name})`);
  const size = ELEM[t.dtype]?.[1] ?? 1, n = t.dims.reduce((x, y) => x * y, 1), length = t.ext.length ?? n * size;
  if (length !== n * size) throw new Error(`onnx: tensor ${t.name}: external length ${length} B for ${n} values of ${size} B`);
  if (offset + length > src.byteLength) throw new Error(`onnx: tensor ${t.name}: external bytes ${offset}..${offset + length} past the end of ${location} (${src.byteLength} B)`);
  t.data = typed(t.dtype, src, offset, offset + length);
  delete t.ext;
}

// readModel resolves external data for the main graph's initializers only: one anywhere else (a Constant value, a
// subgraph's initializer) is refused by name here, not left as data null
const inline = (t) => { if (t.ext) throw new Error(`onnx: external tensor ${t.name} outside the initializers`); return t; };
function readAttr(u8, s, e) {
  const a = { name: '', value: undefined };
  const ints = [], floats = [], strings = [];
  let type = 0;
  fields(u8, s, e, (f, wt, x, y, v) => {
    if (f === 1) a.name = td.decode(u8.subarray(x, y));
    else if (f === 2) a.value = new Float32Array(copy(u8, x, y))[0];
    else if (f === 3) a.value = v;
    else if (f === 4) a.value = td.decode(u8.subarray(x, y));
    else if (f === 5) a.value = inline(readTensor(u8, x, y));
    else if (f === 6) { a.value = readGraph(u8, x, y); for (const t of a.value.inits.values()) inline(t); }
    else if (f === 7) { if (wt === 2) floats.push(...new Float32Array(copy(u8, x, y))); else floats.push(new Float32Array(copy(u8, x, y))[0]); }
    else if (f === 8) { if (wt === 2) ints.push(...packed(u8, x, y)); else ints.push(v); }
    else if (f === 9) strings.push(td.decode(u8.subarray(x, y)));
    else if (f === 20) type = v;
  });
  if (type === 6 || (a.value === undefined && floats.length)) a.value = floats;
  else if (type === 7 || (a.value === undefined && ints.length)) a.value = ints;
  else if (type === 8 || (a.value === undefined && strings.length)) a.value = strings;
  return a;
}

function readNode(u8, s, e) {
  const n = { op: '', name: '', in: [], out: [], attrs: {} };
  fields(u8, s, e, (f, wt, a, b) => {
    if (wt !== 2) return;
    if (f === 1) n.in.push(td.decode(u8.subarray(a, b)));
    else if (f === 2) n.out.push(td.decode(u8.subarray(a, b)));
    else if (f === 3) n.name = td.decode(u8.subarray(a, b));
    else if (f === 4) n.op = td.decode(u8.subarray(a, b));
    else if (f === 5) { const at = readAttr(u8, a, b); n.attrs[at.name] = at.value; }
  });
  return n;
}
const valueName = (u8, s, e) => { let name = ''; fields(u8, s, e, (f, wt, a, b) => { if (f === 1 && wt === 2) name = td.decode(u8.subarray(a, b)); }); return name; };

/** GraphProto → { name, inits: Map<name, tensor>, nodes, inputs, outputs, consts: Map<output name, tensor> }. */
export function readGraph(u8, s, e) {
  const g = { name: '', inits: new Map(), nodes: [], inputs: [], outputs: [], consts: new Map() };
  fields(u8, s, e, (f, wt, a, b) => {
    if (wt !== 2) return;
    if (f === 1) g.nodes.push(readNode(u8, a, b));
    else if (f === 2) g.name = td.decode(u8.subarray(a, b));
    else if (f === 5) { const t = readTensor(u8, a, b); g.inits.set(t.name, t); }
    else if (f === 11) g.inputs.push(valueName(u8, a, b));
    else if (f === 12) g.outputs.push(valueName(u8, a, b));
  });
  for (const n of g.nodes) if (n.op === 'Constant' && n.attrs.value) g.consts.set(n.out[0], n.attrs.value);
  return g;
}

/** ModelProto bytes → its main graph. `external`: Map of data-file name (a tensor's `location`, e.g. 'model.onnx_data')
 *  → its bytes; every external initializer is resolved from it (a view when aligned), or the read throws. */
export function readModel(bytes, { external = null } = {}) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let g = null;
  fields(u8, 0, u8.length, (f, wt, a, b) => { if (f === 7 && wt === 2) g = readGraph(u8, a, b); });
  if (!g) throw new Error('onnx: no graph');
  for (const t of g.inits.values()) if (t.ext) resolveExternal(t, external);
  return g;
}

/** f32 values of a tensor (f32 as is, f16 widened, f64 narrowed). */
/** An integer tensor (int32 / int64) as Numbers. */
export function intsOf(t) {
  if (t.dtype === 7) return Array.from(t.data, Number);
  if (t.dtype === 6) return Array.from(t.data);
  throw new Error(`onnx: tensor ${t.name} has dtype ${t.dtype}, not an integer type`);
}
export function f32Of(t) {
  if (t.dtype === 1) return t.data;
  if (t.dtype === 11) return Float32Array.from(t.data);
  if (t.dtype === 10) {
    const out = new Float32Array(t.data.length);
    for (let i = 0; i < out.length; i++) {
      const h = t.data[i], s = h & 0x8000 ? -1 : 1, x = (h >> 10) & 31, m = h & 1023;
      out[i] = s * (x === 0 ? m * 2 ** -24 : x === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (x - 15));
    }
    return out;
  }
  throw new Error(`onnx: tensor ${t.name} has dtype ${t.dtype}, not a float type`);
}
