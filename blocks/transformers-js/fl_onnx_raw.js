// E1116 (run 346): ONNX initializer reader that keeps f16 tensors raw (MIT, tinyfused lab). Same records as
// fl_onnx_inits.js parseOnnx(u8, f16patch) — { named, anon, order, map, unmapped } — but every type-10 record carries
// raw16 (Uint16Array, a view when 2-aligned) and fix (the patch list), and its .data (f32, widened + patched exactly as
// parseOnnx does) is computed lazily on first access, so only the small tensors (biases, LN, positions) are widened on
// the CPU.
// SPDX-License-Identifier: MIT
function varint(u8, p) { let r = 0, s = 0, b; do { b = u8[p.i++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return r; }
function fields(u8, s, e, cb) {
  const p = { i: s };
  while (p.i < e) {
    const key = varint(u8, p), f = Math.floor(key / 8), wt = key & 7;
    if (wt === 0) cb(f, 0, varint(u8, p));
    else if (wt === 1) { cb(f, 1, p.i); p.i += 8; }
    else if (wt === 2) { const n = varint(u8, p); cb(f, 2, p.i, n); p.i += n; }
    else if (wt === 5) { cb(f, 5, p.i); p.i += 4; }
    else throw new Error('wire type ' + wt);
  }
}
const td = new TextDecoder();
let W16 = null;
function widenRaw(v, fix) {
  if (!W16) { const u = new Uint16Array(65536); for (let i = 0; i < 65536; i++) u[i] = i; W16 = new Uint32Array(new Float32Array(new Float16Array(u.buffer)).buffer); }
  const out = new Uint32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = W16[v[i]];
  if (fix) for (const [i, b] of fix) out[i] = b >>> 0;
  return new Float32Array(out.buffer);
}
export function parseOnnxRaw(u8, f16patch) {
  let gS = -1, gN = 0;
  fields(u8, 0, u8.length, (f, wt, a, n) => { if (f === 7 && wt === 2) { gS = a; gN = n; } });
  if (gS < 0) throw new Error('no graph');
  const named = {}, anon = [], order = [];
  let rawViews = 0, rawCopies = 0;
  fields(u8, gS, gS + gN, (f, wt, a, n) => {
    if (f !== 5 || wt !== 2) return;
    const t = { dims: [], type: 0, name: '', raw: null, fl: null };
    fields(u8, a, a + n, (f2, wt2, a2, n2) => {
      if (f2 === 1) { if (wt2 === 2) { const p = { i: a2 }; while (p.i < a2 + n2) t.dims.push(varint(u8, p)); } else t.dims.push(a2); }
      else if (f2 === 2) t.type = a2;
      else if (f2 === 8) t.name = td.decode(u8.subarray(a2, a2 + n2));
      else if (f2 === 9) t.raw = [a2, n2];
      else if (f2 === 4 && wt2 === 2) t.fl = [a2, n2];
    });
    let rec;
    if (t.type === 10 && t.raw) {
      const off = u8.byteOffset + t.raw[0];
      let raw16;
      if (off % 2 === 0) { raw16 = new Uint16Array(u8.buffer, off, t.raw[1] / 2); rawViews++; }
      else { raw16 = new Uint16Array(u8.slice(t.raw[0], t.raw[0] + t.raw[1]).buffer); rawCopies++; }
      const fix = (f16patch && f16patch[t.name]) || null;
      rec = { name: t.name, dims: t.dims, raw16, fix, _d: null };
      Object.defineProperty(rec, 'data', { get() { return this._d || (this._d = widenRaw(this.raw16, this.fix)); } });
    } else {
      if (t.type !== 1) return;
      const src = t.raw || t.fl; if (!src) return;
      rec = { name: t.name, dims: t.dims, data: new Float32Array(u8.slice(src[0], src[0] + src[1]).buffer) };
    }
    order.push(t.name);
    if (t.name.startsWith('onnx::')) anon.push(rec); else named[t.name] = rec;
  });
  const pending = []; const map = [];
  for (const nm of order) {
    if (nm.startsWith('onnx::')) { pending.push(anon.find((r) => r.name === nm)); continue; }
    const m = nm.match(/\.(qkv|proj|fc1|fc2)\.bias$/); if (!m) continue;
    const len = named[nm].data.length;
    for (let k = pending.length - 1; k >= 0; k--) if (pending[k].dims.length === 2 && pending[k].dims[1] === len) {
      const w = pending.splice(k, 1)[0]; const wn = nm.replace(/\.bias$/, '.weight_kn'); named[wn] = w; map.push([wn, w.name, w.dims.join('x')]); break; }
  }
  return { named, anon, order, map, unmapped: pending.map((r) => [r.name, r.dims.join('x')]), rawViews, rawCopies };
}
