// tinyfused SlimSAM-77 encoder kernels (WGSL generators) — rc v0.2 (2026-11-22 run 47). rc v0.1's generators verbatim
// SPDX-License-Identifier: MIT
// (gemm3, ln, globalAttnP0 = v0.1 globalAttnP, windowAttnH / windowAttn) plus the dev kernels of the gated E342 config,
// copied verbatim from the lab's sam_kernels.js (MIT) and trimmed to that one path:
//   globalAttnU8: global attention, 1 query row per thread, 8 keys per online-softmax step (E338 / E339), rel_h read
//     from a global scratch filled by relHPre (E332); windowAttnHRV: window attention with one rescale per 14-key row
//     (E329) and padded query positions packed into whole SIMD groups with an early return (E342).
// Shapes baked in: 64×64 tokens (M 4096), hidden 168, 12 heads × head_dim 14, MLP 696, window 14 (64 → 70 padded,
// 5 × 5 windows), neck 256. Layouts: hidden [4096][C] token-major; QKV [3][12][4096][14]; attention output [4096][168].
// Needs 'shader-f16'. No subgroup assumptions (SIMD-group packing in windowAttnHRV only affects speed). MIT.
export const M = 4096, C = 168, NH = 12, HD = 14, MLP = 696, NECK = 256;
const SCALE = (1 / Math.sqrt(HD)).toPrecision(9);
const rows = (R, f) => Array.from({ length: R }, (_, r) => f(r)).join('\n');

// GEMM v3: 128 threads, tile 64 × 64, thread (ty = li / 8, tx = li % 8) owns rows ty·4 .. +3 × column groups tx·4 and
// 32 + tx·4; f16 W in global memory (array<vec4<f16>>, K-major [K][Npad / 4], zero-padded to Npad = ceil(N / 64)·64);
// f16 A / W tiles in shared memory. mode 'f32': f32 FMAs (storage-only f16). Out[m][n] = epi(sum_k loadA(m, k)·W[n][k]).
// E749 (0.3-dev): st 'f32' = f32 W in global memory (array<vec4f>, same K-major layout) and f32 A / W tiles in shared
// memory → no f16 rounding anywhere in the GEMM (default st 'f16' = the 0.2 rc kernel, unchanged).
export function gemm3({ N, K, loadA, epi, KS = 8, mode = 'f32', st = 'f16' }) {
  if (K % KS || KS % 8) throw new Error('K % KS');
  // E1025 (Florence, run 277): st 'w16' = f16 W (global + shared tiles), f32 A tiles, f32 FMAs. For weights that are exactly
  // f16-representable (E1024: all Florence-2 matrices) every product and the summation order equal st 'f32' → bitwise equal.
  if (st === 'w16') return gemm3({ N, K, loadA, epi, KS, mode })
    .replace(`var<workgroup> As: array<vec4<f16>, ${KS * 16}>;`, `var<workgroup> As: array<vec4f, ${KS * 16}>;`)
    .replaceAll('] = vec4<f16>(vec4f(loadA(', '] = (vec4f(loadA(');
  if (st === 'f32') return gemm3({ N, K, loadA, epi, KS, mode })
    .replace('var<storage, read> W: array<vec4<f16>>;', 'var<storage, read> W: array<vec4f>;')
    .replace(`var<workgroup> As: array<vec4<f16>, ${KS * 16}>;`, `var<workgroup> As: array<vec4f, ${KS * 16}>;`)
    .replace(`var<workgroup> Bs: array<vec4<f16>, ${KS * 16}>;`, `var<workgroup> Bs: array<vec4f, ${KS * 16}>;`)
    .replaceAll('] = vec4<f16>(vec4f(loadA(', '] = (vec4f(loadA(');
  const NP = Math.ceil(N / 64) * 64;
  const H = mode === 'h';
  let fma = '';
  for (let r = 0; r < 4; r++) fma += H
    ? `      h${r}0 = fma(vec4<f16>(a[${r}]), b0, h${r}0); h${r}1 = fma(vec4<f16>(a[${r}]), b1, h${r}1);\n`
    : `      c${r}0 = fma(vec4f(f32(a[${r}])), b0, c${r}0); c${r}1 = fma(vec4f(f32(a[${r}])), b1, c${r}1);\n`;
  let out = '';
  for (let r = 0; r < 4; r++) for (let hh = 0; hh < 2; hh++) for (let q = 0; q < 4; q++)
    out += `  { let m = m0 + ty * 4u + ${r}u; let n = n0 + tx * 4u + ${hh * 32 + q}u; let v = c${r}${hh}.${'xyzw'[q]}; if (n < N) { ${epi} } }\n`;
  return `
enable f16;
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
const N = ${N}u; const K = ${K}u; const NP4 = ${NP / 4}u;
var<workgroup> As: array<vec4<f16>, ${KS * 16}>;
var<workgroup> Bs: array<vec4<f16>, ${KS * 16}>;
fn loadA(m: u32, k: u32) -> f32 { ${loadA} }
fn r16(x: f32) -> f32 { return unpack2x16float(pack2x16float(vec2f(x, 0.0))).x; }
fn erf_(x: f32) -> f32 {
  let ax = abs(x); let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let tx = li % 8u; let ty = li / 8u;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
${rows(4, (r) => `  var c${r}0 = vec4f(0.0); var c${r}1 = vec4f(0.0);`)}
  for (var k0 = 0u; k0 < K; k0 += ${KS}u) {
${rows(KS / 8, (e) => `    { let g = li / 8u; let kv = li % 8u + ${8 * e}u; let mm = m0 + g * 4u;
      As[kv * 16u + g] = vec4<f16>(vec4f(loadA(mm, k0 + kv), loadA(mm + 1u, k0 + kv), loadA(mm + 2u, k0 + kv), loadA(mm + 3u, k0 + kv))); }`)}
${rows(KS / 8, (e) => `    { let t = li + ${128 * e}u; let kk = t / 16u; let cg = t % 16u; Bs[t] = W[(k0 + kk) * NP4 + n0 / 4u + cg]; }`)}
    workgroupBarrier();
${H ? rows(4, (r) => `    var h${r}0 = vec4<f16>(0.0); var h${r}1 = vec4<f16>(0.0);`) : ''}
    for (var kk = 0u; kk < ${KS}u; kk++) {
      let a = As[kk * 16u + ty]; let b0 = ${H ? '' : 'vec4f'}(Bs[kk * 16u + tx]); let b1 = ${H ? '' : 'vec4f'}(Bs[kk * 16u + tx + 8u]);
${fma}    }
${H ? rows(4, (r) => `    c${r}0 += vec4f(h${r}0); c${r}1 += vec4f(h${r}1);`) : ''}
    workgroupBarrier();
  }
${out}}`;
}
// E757 (U16X, run 145): the encoder's f16 is STORAGE only (shared K / V tiles, the rel_w tile, GEMM tiles; math is
// f32). On adapters without 'shader-f16' (Chrome on Linux / NVIDIA today) the same halves are stored in u32 with the
// core builtins pack2x16float / unpack2x16float, so every stored value is the same half → expected bit-identical to the
// f16 path (WGSL leaves the f32 → f16 rounding to the implementation; the gate decides, not this comment).
// Input: a kernel source of this file built with GEMM st 'f32'. Throws if any f16 use is left.
const U16H = `fn p4_(v: vec4f) -> vec2u { return vec2u(pack2x16float(v.xy), pack2x16float(v.zw)); }
fn u4_(x: vec2u) -> vec4f { return vec4f(unpack2x16float(x.x), unpack2x16float(x.y)); }
fn h1_(x: f32) -> f32 { return unpack2x16float(pack2x16float(vec2f(x, 0.0))).x; }
`;
export function u16x(src) {
  let s = src.replace(/enable f16;\n?/g, '');
  s = s.replace(/vec4f\(bitcast<vec4<f16>>\(([A-Za-z0-9_]+\.(?:xy|zw))\)\)/g, 'u4_($1)');   // packed K / V reads (global attention)
  s = s.replace(/array<vec4<f16>, (\d+)>/g, 'array<vec2u, $1>');                           // vec4 half tiles → 2 × u32
  s = s.replace(/vec4<f16>\(/g, 'p4_(');                                                    // tile writes
  s = s.replace(/vec4f\((kt|vt)\[/g, 'u4_($1[');                                            // tile reads (window attention)
  s = s.replace(/array<f16, (\d+)>/g, 'array<f32, $1>');                                    // scalar half tile (rel_w) held as f32 …
  s = s.replace(/\bf16\(/g, 'h1_(');                                                        // … rounded to half on write
  if (/f16/.test(s.replace(/u?n?pack2x16float/g, ''))) throw new Error('u16x: f16 use left in kernel');
  return U16H + s;
}

// pre-pack torch [N][K] → K-major [K][Npad] zero-padded
export function packKN(Wt, N, K) { const NP = Math.ceil(N / 64) * 64; const o = new Float32Array(K * NP); for (let n = 0; n < N; n++) for (let k = 0; k < K; k++) o[k * NP + n] = Wt[n * K + k]; return o; }
export const LOAD_ROW = (K) => `return A[m * ${K}u + k];`;
// patch embed: pixel_values [3][1024][1024], k = c·256 + ky·16 + kx (conv weight [168][3][16][16] flattened)
export const LOAD_PATCH = `let c = k / 256u; let r = k % 256u; let ky = r / 16u; let kx = r % 16u; let py = m / 64u; let px = m % 64u;
  return A[c * 1048576u + (py * 16u + ky) * 1024u + px * 16u + kx];`;
// neck 3×3 conv, pad 1, input [4096][256] token-major, k = c·9 + ky·3 + kx
export const LOAD_3X3 = `let c = k / 9u; let r = k % 9u; let y = i32(m / 64u) + i32(r / 3u) - 1; let x = i32(m % 64u) + i32(r % 3u) - 1;
  if (y < 0 || y >= 64 || x < 0 || x >= 64) { return 0.0; } return A[u32(y * 64 + x) * 256u + c];`;
export const EPI = {
  patch: `Out[m * N + n] = v + B[n] + R[m * N + n];`,
  qkv: `let s = n / 168u; let h = (n % 168u) / 14u; let d = n % 14u; Out[((s * 12u + h) * 4096u + m) * 14u + d] = v + B[n];`,
  resid: `Out[m * N + n] = Out[m * N + n] + v + B[n];`,
  gelu: `let x = v + B[n]; Out[m * N + n] = 0.5 * x * (1.0 + erf_(x * 0.70710678118654752));`,
  plain: `Out[m * N + n] = v;`,
};

// LayerNorm over C per token (eps 1e-6, two-pass), one workgroup of 64 per token; trans → Out[c][m] (NCHW output)
export function ln(Cn, trans = false) {
  const red = (v) => `red[li] = ${v}; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }`;
  return `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> Bt: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
const C = ${Cn}u;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x + wg.y * 1024u; let b = m * C;
  var s0 = 0.0; for (var c = li; c < C; c += 64u) { s0 += X[b + c]; }
  ${red('s0')}
  let mean = red[0] / f32(C); workgroupBarrier();
  var s1 = 0.0; for (var c = li; c < C; c += 64u) { let d = X[b + c] - mean; s1 += d * d; }
  ${red('s1')}
  let rs = inverseSqrt(red[0] / f32(C) + 1e-6);
  for (var c = li; c < C; c += 64u) { let y = (X[b + c] - mean) * rs * G[c] + Bt[c]; ${trans ? 'Out[c * 4096u + m] = y;' : 'Out[b + c] = y;'} }
}`;
}

// rc v0.1 global attention template (globalAttnP there; layers 2 / 5 / 8 / 11; 4096 tokens, decomposed rel-pos 127 × 14),
// R query rows per thread, online softmax, q and all math f32. pk: K and V of a key stored as 4 × vec4u (8 halves each,
// via pack2x16float), read back with unpack2x16float (kvh_). rw16: the rel_w tile (R·16·64) stored f16.
function globalAttnP0(R = 2, { pk = false, rw16 = false } = {}) {
  const RWT = rw16 ? 'f16' : 'f32';
  const kload = pk ? `
      { let kk = array<f32, 16>(K[kb], K[kb + 1u], K[kb + 2u], K[kb + 3u], K[kb + 4u], K[kb + 5u], K[kb + 6u], K[kb + 7u], K[kb + 8u], K[kb + 9u], K[kb + 10u], K[kb + 11u], K[kb + 12u], K[kb + 13u], 0.0, 0.0);
        let vv = array<f32, 16>(V[kb], V[kb + 1u], V[kb + 2u], V[kb + 3u], V[kb + 4u], V[kb + 5u], V[kb + 6u], V[kb + 7u], V[kb + 8u], V[kb + 9u], V[kb + 10u], V[kb + 11u], V[kb + 12u], V[kb + 13u], 0.0, 0.0);
        kv[li * 4u] = vec4u(pack2x16float(vec2f(kk[0], kk[1]) * SCALE), pack2x16float(vec2f(kk[2], kk[3]) * SCALE), pack2x16float(vec2f(kk[4], kk[5]) * SCALE), pack2x16float(vec2f(kk[6], kk[7]) * SCALE));
        kv[li * 4u + 1u] = vec4u(pack2x16float(vec2f(kk[8], kk[9]) * SCALE), pack2x16float(vec2f(kk[10], kk[11]) * SCALE), pack2x16float(vec2f(kk[12], kk[13]) * SCALE), 0u);
        kv[li * 4u + 2u] = vec4u(pack2x16float(vec2f(vv[0], vv[1])), pack2x16float(vec2f(vv[2], vv[3])), pack2x16float(vec2f(vv[4], vv[5])), pack2x16float(vec2f(vv[6], vv[7])));
        kv[li * 4u + 3u] = vec4u(pack2x16float(vec2f(vv[8], vv[9])), pack2x16float(vec2f(vv[10], vv[11])), pack2x16float(vec2f(vv[12], vv[13])), 0u); }` : `
      kt[li * 4u] = vec4<f16>(vec4f(K[kb], K[kb + 1u], K[kb + 2u], K[kb + 3u]) * SCALE); kt[li * 4u + 1u] = vec4<f16>(vec4f(K[kb + 4u], K[kb + 5u], K[kb + 6u], K[kb + 7u]) * SCALE);
      kt[li * 4u + 2u] = vec4<f16>(vec4f(K[kb + 8u], K[kb + 9u], K[kb + 10u], K[kb + 11u]) * SCALE); kt[li * 4u + 3u] = vec4<f16>(vec4f(K[kb + 12u], K[kb + 13u], 0.0, 0.0) * SCALE);
      vt[li * 4u] = vec4<f16>(vec4f(V[kb], V[kb + 1u], V[kb + 2u], V[kb + 3u])); vt[li * 4u + 1u] = vec4<f16>(vec4f(V[kb + 4u], V[kb + 5u], V[kb + 6u], V[kb + 7u]));
      vt[li * 4u + 2u] = vec4<f16>(vec4f(V[kb + 8u], V[kb + 9u], V[kb + 10u], V[kb + 11u])); vt[li * 4u + 3u] = vec4<f16>(vec4f(V[kb + 12u], V[kb + 13u], 0.0, 0.0));`;
  const kread = pk ? `
          let ka = kv[t]; let kb2 = kv[t + 1u]; let va = kv[t + 2u]; let vb = kv[t + 3u];
          let k0 = kvh_(ka.xy); let k1 = kvh_(ka.zw); let k2 = kvh_(kb2.xy); let k3 = kvh_(kb2.zw);
          let v0 = kvh_(va.xy); let v1 = kvh_(va.zw); let v2 = kvh_(vb.xy); let v3 = kvh_(vb.zw);` : `
          let k0 = vec4f(kt[t]); let k1 = vec4f(kt[t + 1u]); let k2 = vec4f(kt[t + 2u]); let k3 = vec4f(kt[t + 3u]);
          let v0 = vec4f(vt[t]); let v1 = vec4f(vt[t + 1u]); let v2 = vec4f(vt[t + 2u]); let v3 = vec4f(vt[t + 3u]);`;
  // E1168 C2: packed halves are read with the core builtin unpack2x16float (exact f16 → f32 widening) instead of
  // bitcast<vec4<f16>>(vec2u), which naga (wgpu / Deno) rejects (E1167 V6).
  const shared = pk ? `var<workgroup> kv: array<vec4u, 256>;\nfn kvh_(x: vec2u) -> vec4f { return vec4f(unpack2x16float(x.x), unpack2x16float(x.y)); }` : `var<workgroup> kt: array<vec4<f16>, 256>;\nvar<workgroup> vt: array<vec4<f16>, 256>;`;
  return `
enable f16;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read> RH: array<f32>;
@group(0) @binding(4) var<storage, read> RW: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
const N = 4096u; const SCALE = ${SCALE};
${shared}
var<workgroup> rw: array<${RWT}, ${R * 16 * 64}>;
fn rel(T: u32, b: u32, a: vec4f, c: vec4f, e: vec4f, f: vec4f) -> f32 {
  if (T == 0u) { return dot(a, vec4f(RW[b], RW[b + 1u], RW[b + 2u], RW[b + 3u])) + dot(c, vec4f(RW[b + 4u], RW[b + 5u], RW[b + 6u], RW[b + 7u]))
    + dot(e, vec4f(RW[b + 8u], RW[b + 9u], RW[b + 10u], RW[b + 11u])) + dot(f.xy, vec2f(RW[b + 12u], RW[b + 13u])); }
  return dot(a, vec4f(RH[b], RH[b + 1u], RH[b + 2u], RH[b + 3u])) + dot(c, vec4f(RH[b + 4u], RH[b + 5u], RH[b + 6u], RH[b + 7u]))
    + dot(e, vec4f(RH[b + 8u], RH[b + 9u], RH[b + 10u], RH[b + 11u])) + dot(f.xy, vec2f(RH[b + 12u], RH[b + 13u]));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let qw = li; let qh0 = wg.x * ${R}u;
${rows(R, (r) => `  let qb${r} = (h * N + (qh0 + ${r}u) * 64u + qw) * 14u;
  let q${r}a = vec4f(Q[qb${r}], Q[qb${r} + 1u], Q[qb${r} + 2u], Q[qb${r} + 3u]); let q${r}b = vec4f(Q[qb${r} + 4u], Q[qb${r} + 5u], Q[qb${r} + 6u], Q[qb${r} + 7u]);
  let q${r}c = vec4f(Q[qb${r} + 8u], Q[qb${r} + 9u], Q[qb${r} + 10u], Q[qb${r} + 11u]); let q${r}d = vec4f(Q[qb${r} + 12u], Q[qb${r} + 13u], 0.0, 0.0);
  var m${r} = -1e30; var l${r} = 0.0; var a${r}a = vec4f(0.0); var a${r}b = vec4f(0.0); var a${r}c = vec4f(0.0); var a${r}d = vec4f(0.0);`)}
  for (var c = 0u; c < 4u; c++) {
    for (var j = 0u; j < 16u; j++) {
      let b = (qw + 63u - (c * 16u + j)) * 14u;
${rows(R, (r) => `      rw[(${r}u * 16u + j) * 64u + li] = ${RWT}(rel(0u, b, q${r}a, q${r}b, q${r}c, q${r}d));`)}
    }
    for (var g = 0u; g < 16u; g++) {
      workgroupBarrier();
      let kj = (g * 4u + li / 16u) * 64u + c * 16u + (li % 16u); let kb = (h * N + kj) * 14u;${kload}
      workgroupBarrier();
      for (var a = 0u; a < 4u; a++) {
        let kh = g * 4u + a;
${rows(R, (r) => `        let rh${r} = rel(1u, (qh0 + ${r}u + 63u - kh) * 14u, q${r}a, q${r}b, q${r}c, q${r}d);`)}
        for (var j = 0u; j < 16u; j++) {
          let t = (a * 16u + j) * 4u;${kread}
${rows(R, (r) => `          {
            let s = rh${r} + f32(rw[(${r}u * 16u + j) * 64u + li]) + dot(q${r}a, k0) + dot(q${r}b, k1) + dot(q${r}c, k2) + dot(q${r}d, k3);
            if (s > m${r}) { let cc = exp(m${r} - s); l${r} *= cc; a${r}a *= cc; a${r}b *= cc; a${r}c *= cc; a${r}d *= cc; m${r} = s; }
            let p = exp(s - m${r}); l${r} += p; a${r}a += p * v0; a${r}b += p * v1; a${r}c += p * v2; a${r}d += p * v3;
          }`)}
        }
      }
    }
  }
${rows(R, (r) => `  { let il = 1.0 / l${r}; let ob = ((qh0 + ${r}u) * 64u + qw) * 168u + h * 14u;
    let x = a${r}a * il; let y = a${r}b * il; let z = a${r}c * il; let w = a${r}d * il;
    O[ob] = x.x; O[ob + 1u] = x.y; O[ob + 2u] = x.z; O[ob + 3u] = x.w; O[ob + 4u] = y.x; O[ob + 5u] = y.y; O[ob + 6u] = y.z; O[ob + 7u] = y.w;
    O[ob + 8u] = z.x; O[ob + 9u] = z.y; O[ob + 10u] = z.z; O[ob + 11u] = z.w; O[ob + 12u] = w.x; O[ob + 13u] = w.y; }`)}
}`;
}

// rel_h scores precomputed into a GLOBAL scratch RHS[h][kh][q] (f32), read once per (c, a) per row by globalAttnU8.
export function relHPre(T = 'f32') {
  return `
enable f16;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> RH: array<f32>;
@group(0) @binding(2) var<storage, read_write> RHS: array<${T}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let q = wg.x * 64u + li; let qh = wg.x; let qb = (h * 4096u + q) * 14u;
  let a = vec4f(Q[qb], Q[qb + 1u], Q[qb + 2u], Q[qb + 3u]); let c = vec4f(Q[qb + 4u], Q[qb + 5u], Q[qb + 6u], Q[qb + 7u]);
  let e = vec4f(Q[qb + 8u], Q[qb + 9u], Q[qb + 10u], Q[qb + 11u]); let f = vec2f(Q[qb + 12u], Q[qb + 13u]);
  for (var kh = 0u; kh < 64u; kh++) {
    let b = (qh + 63u - kh) * 14u;
    let v = dot(a, vec4f(RH[b], RH[b + 1u], RH[b + 2u], RH[b + 3u])) + dot(c, vec4f(RH[b + 4u], RH[b + 5u], RH[b + 6u], RH[b + 7u]))
      + dot(e, vec4f(RH[b + 8u], RH[b + 9u], RH[b + 10u], RH[b + 11u])) + dot(f, vec2f(RH[b + 12u], RH[b + 13u]));
    RHS[(h * 64u + kh) * 4096u + q] = ${T}(v);
  }
}`;
}
function rhGlobal(src, T) {
  const s = src.replace('@group(0) @binding(5) var<storage, read_write> O: array<f32>;', `@group(0) @binding(5) var<storage, read_write> O: array<f32>;\n@group(0) @binding(6) var<storage, read> RHS: array<${T}>;`)
    .replace(/let rh(\d) = rel\(1u,[^;]*;/g, (m, r) => `let rh${r} = f32(RHS[(h * 64u + kh) * 4096u + (qh0 + ${r}u) * 64u + qw]);`);
  if (!s.includes('binding(6)') || !s.includes('let rh0 = f32(RHS[')) throw new Error('rhGlobal: edit failed');
  return s;
}
// Global attention v0.2 = dev globalAttnU(R, { rw16: true, u2: 8, rhg: 'f32' }) (pairwise trees over 8 keys per max /
// rescale step). Bindings: Q, K, V, RH, RW, O, RHS. Dispatch [64 / R, 12, 1]. Gated with R = 1 (E339g).
export function globalAttnU8(R = 1) {
  const src = rhGlobal(globalAttnP0(R, { pk: true, rw16: true }), 'f32');
  const KR = (t, s) => `
          let ka${s} = kv[${t}]; let kb2${s} = kv[${t} + 1u]; let va${s} = kv[${t} + 2u]; let vb${s} = kv[${t} + 3u];
          let k0${s} = kvh_(ka${s}.xy); let k1${s} = kvh_(ka${s}.zw); let k2${s} = kvh_(kb2${s}.xy); let k3${s} = kvh_(kb2${s}.zw);
          let v0${s} = kvh_(va${s}.xy); let v1${s} = kvh_(va${s}.zw); let v2${s} = kvh_(vb${s}.xy); let v3${s} = kvh_(vb${s}.zw);`;
  const sc = (r, s, j) => `rh${r} + f32(rw[(${r}u * 16u + ${j}) * 64u + li]) + ((dot(q${r}a, k0${s}) + dot(q${r}b, k1${s})) + (dot(q${r}c, k2${s}) + dot(q${r}d, k3${s})))`;
  const U = 8;
  const S = Array.from({ length: U }, (_, i) => '_'.repeat(i) + 'z');
  const tree = (a) => a.length === 1 ? a[0] : `(${tree(a.slice(0, a.length / 2))} + ${tree(a.slice(a.length / 2))})`;
  const mtree = (a) => a.length === 1 ? a[0] : `max(${mtree(a.slice(0, a.length / 2))}, ${mtree(a.slice(a.length / 2))})`;
  const bodyU = `
        for (var j = 0u; j < 16u; j += ${U}u) {${S.map((s, i) => KR(`(a * 16u + j) * 4u + ${4 * i}u`, s)).join('')}
${rows(R, (r) => `          {
${S.map((s, i) => `            let s${s}x = ${sc(r, s, `(j + ${i}u)`)};`).join('\n')}
            let mx = ${mtree(S.map((s) => `s${s}x`))};
            if (mx > m${r}) { let cc = exp(m${r} - mx); l${r} *= cc; a${r}a *= cc; a${r}b *= cc; a${r}c *= cc; a${r}d *= cc; m${r} = mx; }
${S.map((s) => `            let p${s} = exp(s${s}x - m${r});`).join('\n')}
            l${r} += ${tree(S.map((s) => `p${s}`))};
${['a', 'b', 'c', 'd'].map((c, ci) => `            a${r}${c} += ${tree(S.map((s) => `p${s} * v${ci}${s}`))};`).join('\n')}
          }`)}
        }`;
  const i0 = src.indexOf('        for (var j = 0u; j < 16u; j++) {\n          let t = ');
  const i1 = src.indexOf('\n      }\n    }\n  }\n', i0);
  if (i0 < 0 || i1 < 0) throw new Error('globalAttnU8: anchor not found');
  return src.slice(0, i0) + bodyU.slice(1) + src.slice(i1);
}

// Windowed attention with K / V tiles stored f16 in shared memory (12.5 KB); q and all math f32 (E311).
export function windowAttnH() {
  return 'enable f16;\n' + windowAttn()
    .replace('var<workgroup> kt: array<vec4f, 784>;', 'var<workgroup> kt: array<vec4<f16>, 784>;')
    .replace('var<workgroup> vt: array<vec4f, 784>;', 'var<workgroup> vt: array<vec4<f16>, 784>;')
    .replace(/kt\[li \* 4u( \+ \du)?\] = (v4|v2t)\(([^;]*?)\)( \* SCALE)?;/g, (m, o, f, a, s) => `kt[li * 4u${o || ''}] = vec4<f16>(${f}(${a})${s || ''});`)
    .replace(/vt\[li \* 4u( \+ \du)?\] = (v4|v2t)\(([^;]*?)\);/g, (m, o, f, a) => `vt[li * 4u${o || ''}] = vec4<f16>(${f}(${a}));`)
    .replace(/kt\[t( \+ \du)?\]/g, (m) => `vec4f(${m})`).replace(/vt\[t( \+ \du)?\]/g, (m) => `vec4f(${m})`);
}
// E329: windowAttnH with one online-softmax rescale per key ROW (14 scores, one max, one rescale).
export function windowAttnHR() {
  const src = windowAttnH();
  const sc = rows(14, (j) => `      let s${j} = rh + rw${j} + dot(qa, vec4f(kt[t + ${4 * j}u])) + dot(qb, vec4f(kt[t + ${4 * j + 1}u])) + dot(qc, vec4f(kt[t + ${4 * j + 2}u])) + dot(qd, vec4f(kt[t + ${4 * j + 3}u]));`);
  const mx = 'max(max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7))), max(max(max(s8, s9), max(s10, s11)), max(s12, s13)))';
  const ps = rows(14, (j) => `      let p${j} = exp(s${j} - m);`);
  const acc = (c, o) => `      ${c} += ${Array.from({ length: 14 }, (_, j) => `p${j} * vec4f(vt[t + ${4 * j + o}u])`).join(' + ')};`;
  const body = `    let t = ki * 56u;
${sc}
    { let mx = ${mx};
      if (mx > m) { let cc = exp(m - mx); l *= cc; aa *= cc; ab *= cc; ac *= cc; ad *= cc; m = mx; } }
${ps}
      l += ${Array.from({ length: 14 }, (_, j) => `p${j}`).join(' + ')};
${acc('aa', 0)}
${acc('ab', 1)}
${acc('ac', 2)}
${acc('ad', 3)}`;
  const i0 = src.indexOf('    let rh = dot(qa, rH(hb, 0u))');
  const i1 = src.indexOf('\n  }\n  if (valid) {', i0);
  if (i0 < 0 || i1 < 0) throw new Error('windowAttnHR: anchor not found');
  const rhl = src.slice(i0, src.indexOf('\n', i0) + 1);
  return src.slice(0, i0) + rhl + body + src.slice(i1);
}
// E342: windowAttnHR with padded query positions packed into whole SIMD groups (transposed lane mapping in the
// right-column windows, wx == 4) and an early return after the only barrier. Key tiles keep position order → bitwise.
export function windowAttnHRV() {
  const s = windowAttnHR()
    .replace('let iq = li / 14u; let jq = li % 14u;', 'let tr = wx == 4u && wy != 4u; let iq = select(li / 14u, li % 14u, tr); let jq = select(li % 14u, li / 14u, tr); let p = iq * 14u + jq;')
    .replace(/kt\[li \* 4u/g, 'kt[p * 4u').replace(/vt\[li \* 4u/g, 'vt[p * 4u')
    .replace('  workgroupBarrier();\n', '  workgroupBarrier();\n  if (!valid) { return; }\n');
  if (!s.includes('let p = iq * 14u + jq;') || s.includes('kt[li * 4u') || !s.includes('if (!valid) { return; }')) throw new Error('windowAttnHRV: edit failed');
  return s;
}
// Windowed attention, f32 template (window 14 on the 70 × 70 zero-padded grid, 25 windows): one workgroup per (window,
// head), one thread per window position. Padded positions (outside 64 × 64) have q / k / v = qkv bias (HF pads the LN1
// output with zeros before qkv; padded keys are NOT masked). Rel tables 27 × 14, index qi - ki + 13.
function windowAttn() {
  const rwl = rows(14, (j) => `  let rw${j} = dot(qa, rW((jq + 13u - ${j}u) * 14u, 0u)) + dot(qb, rW((jq + 13u - ${j}u) * 14u, 4u)) + dot(qc, rW((jq + 13u - ${j}u) * 14u, 8u)) + dot(qd.xy, rW((jq + 13u - ${j}u) * 14u, 12u).xy);`);
  const body = rows(14, (j) => `    {
      let t = (ki * 14u + ${j}u) * 4u;
      let s = rh + rw${j} + dot(qa, kt[t]) + dot(qb, kt[t + 1u]) + dot(qc, kt[t + 2u]) + dot(qd, kt[t + 3u]);
      if (s > m) { let cc = exp(m - s); l *= cc; aa *= cc; ab *= cc; ac *= cc; ad *= cc; m = s; }
      let p = exp(s - m); l += p; aa += p * vt[t]; ab += p * vt[t + 1u]; ac += p * vt[t + 2u]; ad += p * vt[t + 3u];
    }`);
  return `
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read> BQ: array<f32>;
@group(0) @binding(2) var<storage, read> RH: array<f32>;
@group(0) @binding(3) var<storage, read> RW: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
const SCALE = ${SCALE};
var<workgroup> kt: array<vec4f, 784>;
var<workgroup> vt: array<vec4f, 784>;
fn ld(s: u32, h: u32, tok: u32, valid: bool, d: u32) -> f32 {
  if (valid) { return QKV[((s * 12u + h) * 4096u + tok) * 14u + d]; } return BQ[s * 168u + h * 14u + d];
}
fn v4(s: u32, h: u32, tok: u32, valid: bool, d: u32) -> vec4f { return vec4f(ld(s, h, tok, valid, d), ld(s, h, tok, valid, d + 1u), ld(s, h, tok, valid, d + 2u), ld(s, h, tok, valid, d + 3u)); }
fn v2t(s: u32, h: u32, tok: u32, valid: bool) -> vec4f { return vec4f(ld(s, h, tok, valid, 12u), ld(s, h, tok, valid, 13u), 0.0, 0.0); }
fn rW(b: u32, o: u32) -> vec4f { if (o == 12u) { return vec4f(RW[b + 12u], RW[b + 13u], 0.0, 0.0); } return vec4f(RW[b + o], RW[b + o + 1u], RW[b + o + 2u], RW[b + o + 3u]); }
fn rH(b: u32, o: u32) -> vec4f { if (o == 12u) { return vec4f(RH[b + 12u], RH[b + 13u], 0.0, 0.0); } return vec4f(RH[b + o], RH[b + o + 1u], RH[b + o + 2u], RH[b + o + 3u]); }
@compute @workgroup_size(196)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let win = wg.x; let h = wg.y; let wy = win / 5u; let wx = win % 5u;
  let iq = li / 14u; let jq = li % 14u; let gy = wy * 14u + iq; let gx = wx * 14u + jq;
  let valid = gy < 64u && gx < 64u; let tok = select(0u, gy * 64u + gx, valid);
  kt[li * 4u] = v4(1u, h, tok, valid, 0u) * SCALE; kt[li * 4u + 1u] = v4(1u, h, tok, valid, 4u) * SCALE;
  kt[li * 4u + 2u] = v4(1u, h, tok, valid, 8u) * SCALE; kt[li * 4u + 3u] = v2t(1u, h, tok, valid) * SCALE;
  vt[li * 4u] = v4(2u, h, tok, valid, 0u); vt[li * 4u + 1u] = v4(2u, h, tok, valid, 4u);
  vt[li * 4u + 2u] = v4(2u, h, tok, valid, 8u); vt[li * 4u + 3u] = v2t(2u, h, tok, valid);
  let qa = v4(0u, h, tok, valid, 0u); let qb = v4(0u, h, tok, valid, 4u); let qc = v4(0u, h, tok, valid, 8u); let qd = v2t(0u, h, tok, valid);
  workgroupBarrier();
${rwl}
  var m = -1e30; var l = 0.0; var aa = vec4f(0.0); var ab = vec4f(0.0); var ac = vec4f(0.0); var ad = vec4f(0.0);
  for (var ki = 0u; ki < 14u; ki++) {
    let hb = (iq + 13u - ki) * 14u;
    let rh = dot(qa, rH(hb, 0u)) + dot(qb, rH(hb, 4u)) + dot(qc, rH(hb, 8u)) + dot(qd.xy, rH(hb, 12u).xy);
${body}
  }
  if (valid) {
    let il = 1.0 / l; let ob = tok * 168u + h * 14u;
    let x = aa * il; let y = ab * il; let z = ac * il; let w = ad * il;
    O[ob] = x.x; O[ob + 1u] = x.y; O[ob + 2u] = x.z; O[ob + 3u] = x.w; O[ob + 4u] = y.x; O[ob + 5u] = y.y; O[ob + 6u] = y.z; O[ob + 7u] = y.w;
    O[ob + 8u] = z.x; O[ob + 9u] = z.y; O[ob + 10u] = z.z; O[ob + 11u] = z.w; O[ob + 12u] = w.x; O[ob + 13u] = w.y;
  }
}`;
}
