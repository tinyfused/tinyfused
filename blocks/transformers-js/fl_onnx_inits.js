// Minimal ONNX initializer reader (MIT, tinyfused lab, run 273). Returns fp32 initializers in file order:
// SPDX-License-Identifier: MIT
// { named: { name: { dims, data } }, anon: [ { name, dims, data } ], order: [names] }.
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
// E1038 (run 281): f16patch = { tensorName: [[index, fp32 bits], …] } for an `_fp16` file of the same export. Type-10
// tensors are widened to f32 exactly and the patch restores the elements the fp16 converter changed (its 1e-7 clamp and
// the non-f16-exact scalar constants; E1037b / E1037c: 0 differing bits over all 270,957,983 elements).
let W16 = null;
function widen16(u8, a, n, fix) {
  if (!W16) { const u = new Uint16Array(65536); for (let i = 0; i < 65536; i++) u[i] = i; W16 = new Uint32Array(new Float32Array(new Float16Array(u.buffer)).buffer); }
  const v = new Uint16Array(u8.slice(a, a + n).buffer), out = new Uint32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = W16[v[i]];
  if (fix) for (const [i, b] of fix) out[i] = b >>> 0;
  return new Float32Array(out.buffer);
}
export function parseOnnx(u8, f16patch = null) {
  let gS = -1, gN = 0;
  fields(u8, 0, u8.length, (f, wt, a, n) => { if (f === 7 && wt === 2) { gS = a; gN = n; } });
  if (gS < 0) throw new Error('no graph');
  const named = {}, anon = [], order = [];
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
    let data;
    if (t.type === 10 && f16patch && t.raw) data = widen16(u8, t.raw[0], t.raw[1], f16patch[t.name]);
    else {
      if (t.type !== 1) return; // fp32 only (int64 shape constants etc. are skipped)
      const src = t.raw || t.fl; if (!src) return;
      data = new Float32Array(u8.slice(src[0], src[0] + src[1]).buffer);
    }
    const rec = { name: t.name, dims: t.dims, data };
    order.push(t.name);
    if (t.name.startsWith('onnx::')) anon.push(rec); else named[t.name] = rec;
  });
  // map anonymous MatMul weights ([K][N], N = out) to the next named linear bias in file order
  const pending = []; const map = [];
  for (const nm of order) {
    if (nm.startsWith('onnx::')) { pending.push(anon.find((r) => r.name === nm)); continue; }
    const m = nm.match(/\.(qkv|proj|fc1|fc2)\.bias$/); if (!m) continue;
    const len = named[nm].data.length;
    for (let k = pending.length - 1; k >= 0; k--) if (pending[k].dims.length === 2 && pending[k].dims[1] === len) {
      const w = pending.splice(k, 1)[0]; const wn = nm.replace(/\.bias$/, '.weight_kn'); named[wn] = w; map.push([wn, w.name, w.dims.join('x')]); break; }
  }
  return { named, anon, order, map, unmapped: pending.map((r) => [r.name, r.dims.join('x')]) };
}
