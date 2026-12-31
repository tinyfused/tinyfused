// SPDX-License-Identifier: MIT
// The WebAssembly binary encoder the WASM cores assemble their modules with, at load (no wabt / no build step; the
// bytes are deterministic). A module is a list of functions { type: [[params], [results]], name, locals: [[count,
// type]], body: bytes }, every one exported, plus one exported memory ("memory", min 1 page).

export const uleb = (n) => { const o = []; do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; o.push(b); } while (n); return o; };
export const sleb = (n) => { const o = []; for (;;) { const b = n & 0x7f; n >>= 7; if ((n === 0 && !(b & 0x40)) || (n === -1 && (b & 0x40))) { o.push(b); return o; } o.push(b | 0x80); } };
export const f32bytes = (v) => [...new Uint8Array(new Float32Array([v]).buffer)];
export const vec = (items) => [...uleb(items.length), ...items.flat()];
export const section = (id, bytes) => [id, ...uleb(bytes.length), ...bytes];
export const str = (s) => vec([...new TextEncoder().encode(s)].map((b) => [b]));
export const I32 = 0x7f, F32 = 0x7d, V128 = 0x7b, EMPTY = 0x40;

export const get = (i) => [0x20, i], set = (i) => [0x21, i], tee = (i) => [0x22, i];
export const i32 = (v) => [0x41, ...sleb(v)], f32 = (v) => [0x43, ...f32bytes(v)];
export const ADD = 0x6a, SUB = 0x6b, MUL = 0x6c, AND = 0x71, XOR = 0x73, SHL = 0x74, SHRU = 0x76, GEU = 0x4f, GTU = 0x4b, LTU = 0x49, EQZ = 0x45;
export const FADD = 0x92, FSUB = 0x93, FMUL = 0x94, FDIV = 0x95, FSQRT = 0x91, FCVT_U = 0xb3;
export const ld = [0x2a, 2, 0], st = [0x38, 2, 0];
export const vld = [0xfd, 0x00, 0, 0], vst = [0xfd, 0x0b, 0, 0];
export const splat = [0xfd, 0x13], lane = (l) => [0xfd, 0x1f, l];
export const VADD = [0xfd, 0xe4, 0x01], VSUB = [0xfd, 0xe5, 0x01], VMUL = [0xfd, 0xe6, 0x01];
export const vzero = [0xfd, 0x0c, ...new Array(16).fill(0)];
/** byte address base + (idx << 2) */
export const addr = (base, idx) => [...get(base), ...get(idx), ...i32(2), SHL, ADD];
/** while (!(exit)) { body; } — `exit` leaves an i32 condition; br_if 1 leaves the block */
export const loop = (exit, body) => [0x02, EMPTY, 0x03, EMPTY, ...exit, 0x0d, 1, ...body, 0x0c, 0, 0x0b, 0x0b];
export const inc = (l, by) => [...get(l), ...i32(by), ADD, ...set(l)];
/** exit when idx + w > limit (w = 4 for SIMD, 1 for scalar) */
export const past = (idx, limit, w) => (w === 1 ? [...get(idx), ...get(limit), GEU] : [...get(idx), ...i32(w), ADD, ...get(limit), GTU]);

// Internal binding for the private S16 options and their verified operator.
// No public option, exported WASM flag or word in graph/scratch memory.
export const flan16Options = new WeakMap();
export const flan16Batches = new WeakMap();

// The diagnostic harness attaches to a fresh operator after its feature
// probes. This internal binding keeps the original WASM exports intact.
export const dispatchObservers = new WeakMap();

/** The module bytes: one type and one export per function, in order, and the exported memory. */
export function moduleBytes(fns, importMemory = false, importBatch = false) {
  if (typeof importMemory !== 'boolean') throw new TypeError('Expected boolean memory import flag');
  if (typeof importBatch !== 'boolean') throw new TypeError('Expected boolean batch import flag');
  const imports = [];
  if (importMemory) imports.push([...str('env'), ...str('memory'), 0x02, 0x00, 1]);
  if (importBatch) imports.push([...str('env'), ...str('flan16Batch'), 0x03, I32, 1]);
  const types = fns.map((f) => [0x60, ...vec(f.type[0].map((t) => [t])), ...vec(f.type[1].map((t) => [t]))]);
  const code = fns.map((f) => {
    const body = [...vec(f.locals.map(([c, t]) => [...uleb(c), t])), ...f.body, 0x0b];
    return [...uleb(body.length), ...body];
  });
  const exports = [[...str('memory'), 0x02, 0], ...fns.map((f, i) => [...str(f.name), 0x00, ...uleb(i)])];
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec(types)),
    // Memory and global imports consume no function indices.
    ...(imports.length ? section(2, vec(imports)) : []),
    ...section(3, vec(fns.map((_, i) => uleb(i)))),
    ...(importMemory ? [] : section(5, vec([[0x00, ...uleb(1)]]))),
    ...section(7, vec(exports)),
    ...section(10, vec(code)),
  ]);
}
