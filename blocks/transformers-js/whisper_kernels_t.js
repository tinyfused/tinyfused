// tinyfused Whisper encoder kernels, TEMPLATED on the width D (DH = 64). Whisper family member 2+ (E478).
// SPDX-License-Identifier: MIT
// Only the two kernels of whisper_kernels.js that bake tiny's width are generated here (im2col2: 384 / 1152;
// attention: qkv row 288 = 3D/4 vec4s, k / v offsets 96 / 192, o row 96). gemmFallback, layerNorm (takes D), im2col1
// and copy are width-independent and re-exported unchanged. Gate T0 (tmplchk.js): byte-identical strings at D 384.
export { gemmFallback, layerNorm, im2col1, copy } from './whisper_kernels.js';
export function makeEncKernels({ D }) {
  if (D % 64 !== 0) throw new Error('whisper_kernels_t: D % 64 must be 0');
  const D4 = D / 4, R4 = 3 * D4, K2 = 3 * D;
  const im2col2 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Y1: array<f32>;
@group(0) @binding(1) var<storage, read_write> X2: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= 1500u * ${K2}u) { return; }
  let t = i / ${K2}u; let q = i % ${K2}u; let c = q / 3u; let k = q % 3u;
  let s = i32(2u * t) + i32(k) - 1;
  var v = 0.0; if (s >= 0 && s < 3000) { v = Y1[u32(s) * ${D}u + c]; }
  X2[i] = v;
}`;
  function attention({ T = 1500, BR = 128, BC = 32, qscale, h16 = false, refill = false, dot16 = false, pv16 = false }) {
    if (pv16 && !h16) throw new Error('pv16 needs h16');
    const ET = h16 ? 'vec4<f16>' : 'vec4f', cv = (s) => (h16 ? `vec4<f16>(${s})` : s);
    // E486 pv16: P·V of one BC tile accumulated in f16 (f16 FMA, no per-element f16 → f32 conversion of V), then
    // acc = acc · alpha + f32(tile sum) once per tile (the GEMM h16 flush pattern). Approximate → gate.
    const pvBody = pv16 ? `var a16: array<vec4<f16>, 16>;
    for (var c = 0u; c < 16u; c++) { a16[c] = vec4<f16>(0.0); }
    for (var jj = 0u; jj < ${BC}u; jj++) {
      let p = exp2(s[jj] - tm); l += p; let p16 = vec4<f16>(f16(p));
      for (var c = 0u; c < 16u; c++) { a16[c] = fma(p16, vs[jj * 16u + c], a16[c]); }
    }
    for (var c = 0u; c < 16u; c++) { acc[c] = acc[c] * alpha + vec4f(a16[c]); }` : `for (var c = 0u; c < 16u; c++) { acc[c] *= alpha; }
    for (var jj = 0u; jj < ${BC}u; jj++) {
      let p = exp2(s[jj] - tm); l += p;
      for (var c = 0u; c < 16u; c++) { acc[c] += p * vec4f(vs[jj * 16u + c]); }
    }`;
    if (refill && (BC * 16) % BR) throw new Error('refill needs BC·16 % BR = 0');
    const loadBody = `let jj = j0 + e / 16u; let c = e % 16u; let jr = min(jj, ${T - 1}u);
      ks[e] = ${cv(`qkv[jr * ${R4}u + ${D4}u + h * 16u + c]`)};
      vs[e] = ${cv(`qkv[jr * ${R4}u + ${2 * D4}u + h * 16u + c]`)};`;
    const load = refill ? `for (var r = 0u; r < ${(BC * 16) / BR}u; r++) { let e = li + ${BR}u * r;
      ${loadBody}
    }` : `for (var e = li; e < ${BC * 16}u; e += ${BR}u) {
      ${loadBody}
    }`;
    const score = dot16 && h16 ? `var sc = 0.0;
      for (var c = 0u; c < 16u; c++) { sc += f32(dot(qr[c], ks[jj * 16u + c])); }
      sc *= SC;` : `var d = vec4f(0.0);
      for (var c = 0u; c < 16u; c++) { d += vec4f(qr[c] * ks[jj * 16u + c]); }
      var sc = (d.x + d.y + d.z + d.w) * SC;`;
    return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
var<workgroup> ks: array<${ET}, ${BC * 16}>;
var<workgroup> vs: array<${ET}, ${BC * 16}>;
const SC: f32 = ${(Math.LOG2E * qscale).toPrecision(17)};
@compute @workgroup_size(${BR})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let i = wg.x * ${BR}u + li; let valid = i < ${T}u;
  var qr: array<${ET}, 16>;
  for (var c = 0u; c < 16u; c++) { qr[c] = ${cv(`qkv[min(i, ${T - 1}u) * ${R4}u + h * 16u + c]`)}; }
  var acc: array<vec4f, 16>;
  for (var c = 0u; c < 16u; c++) { acc[c] = vec4f(0.0); }
  var m = -1.0e30; var l = 0.0;
  for (var j0 = 0u; j0 < ${T}u; j0 += ${BC}u) {
    workgroupBarrier();
    ${load}
    workgroupBarrier();
    var s: array<f32, ${BC}>;
    var tm = m;
    for (var jj = 0u; jj < ${BC}u; jj++) {
      ${score}
      if (j0 + jj >= ${T}u) { sc = -1.0e30; }
      s[jj] = sc; tm = max(tm, sc);
    }
    let alpha = exp2(m - tm); l *= alpha;
    ${pvBody}
    m = tm;
  }
  if (valid) { let inv = 1.0 / l; for (var c = 0u; c < 16u; c++) { o[i * ${D4}u + h * 16u + c] = acc[c] * inv; } }
}`;
  }
  return { D, im2col2, attention };
}
