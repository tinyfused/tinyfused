// tinyfused — mxbai-rerank-xsmall-v1 (DeBERTa-v2 cross-encoder) WGSL kernels, rc v0.1. Constants baked for this model:
// D 384, 6 heads × 64, FF 1536, 512 relative positions (256 log buckets), LayerNorm eps 1e-7.
// Frozen from the dev config { h16, att2: { CH2 8, posF16, RS 17 }, packed, cls } (experiments E448–E454); the rc gate
// checks these kernels bitwise against the dev module.
// SPDX-License-Identifier: MIT
//
// Row layout: a call scores B pairs of one query; packed rows: pair b owns rows offs[b] .. offs[b+1) (no padding).

export const D = 384, NH = 6, DH = 64, FF = 1536, NPOS = 512, EPS = 1e-7;
const D4 = D / 4;
const CH0 = 8, RS = 17; // attention key chunk, staged band row stride (vec4); band rows NR = 32 + CH − 1 (per variant)

// erf by Abramowitz & Stegun 7.1.26 (|error| ≤ 1.5e-7); GELU(x) = x/2 · (1 + erf(x/√2)) (HF "gelu").
const gelu = `fn erf_(x: f32) -> f32 {
  let s = sign(x); let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(a * a, 80.0));
  return s * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }`;

// GEMM Y = act(X · W + B), X f32 [Mp][K], W f16 [K][N] (input-major), tile 64 × 64, k step 32, 128 threads × (4 rows ×
// 8 cols). f16 tile, f16 FMAs into f16 partials over each 32-k stage, added into f32 accumulators (h16; gated E448).
// Bindings: 0 X, 1 W, 2 Y, 3 B, 9 dims (w = rows in use). Dispatch (N/64, ceil(rows/64)).
// E769: f32w = W stored as f32 (array<vec4f>, Bs f32 tile; implies f32 math). As + Bs = 16 KB (the default limit).
export function gemm({ K, N, act = 'none', f32math = false, f32w = false }) {
  if (f32w) f32math = true;
  const h16 = !f32math, WT = f32w ? 'vec4f' : 'vec4<f16>';
  let decl = '', fma = '', flush = '';
  for (let i = 0; i < 8; i++) decl += `  var acc${i} = vec4f(0.0);\n`;
  if (h16) for (let i = 0; i < 8; i++) { decl += `  var hc${i} = vec4<f16>(0.0);\n`; flush += `      acc${i} += vec4f(hc${i}); hc${i} = vec4<f16>(0.0);\n`; }
  for (let u = 0; u < 4; u++) {
    const kr = `(kk + ${u}u) * 16u`;
    if (h16) {
      fma += `      { let a = As[${kr} + ty]; let b0 = Bs[${kr} + tx]; let b1 = Bs[${kr} + tx + 8u];\n`;
      for (let i = 0; i < 8; i++) fma += `        hc${i} = fma(vec4<f16>(a[${i >> 1}]), b${i & 1}, hc${i});\n`;
    } else {
      fma += `      { let a = As[${kr} + ty]; let b0 = vec4f(Bs[${kr} + tx]); let b1 = vec4f(Bs[${kr} + tx + 8u]);\n`;
      for (let i = 0; i < 8; i++) fma += `        acc${i} = fma(vec4f(a[${i >> 1}]), b${i & 1}, acc${i});\n`;
    }
    fma += '      }\n';
  }
  const AT = h16 ? 'vec4<f16>' : 'vec4f', ac = (s) => (h16 ? `vec4<f16>(vec4f(${s}))` : `vec4f(${s})`);
  let wl = '', ws = '';
  for (let i = 0; i < 4; i++) { const e = `(li + ${128 * i}u)`; wl += `    let wb${i} = W[((k0 + ${e} / 16u) * N + n0) / 4u + ${e} % 16u];\n`; ws += `    Bs[${e}] = wb${i};\n`; }
  const actV = act === 'gelu' ? 'vec4f(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w))' : 'v';
  let epi = '';
  for (let i = 0; i < 8; i++) {
    const r = i >> 1, c = i & 1 ? '(c0 + 32u)' : 'c0';
    epi += `  if (m0 + r0 + ${r}u < rlim) { let idx = ((m0 + r0 + ${r}u) * N + ${c}) / 4u; var v = acc${i} + B[${c} / 4u]; v = ${actV}; Y[idx] = v; }\n`;
  }
  return /* wgsl */ `
enable f16;
const K: u32 = ${K}u; const N: u32 = ${N}u;
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<${WT}>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<storage, read> B: array<vec4f>;
@group(0) @binding(9) var<uniform> dims: vec4u;
var<workgroup> As: array<${AT}, 512>;
var<workgroup> Bs: array<${WT}, 512>;
${gelu}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let tx = li % 8u; let ty = li / 8u;
  let rlim = dims.w;
  let r0 = ty * 4u; let live = m0 + r0 < rlim;
${decl}  for (var k0 = 0u; k0 < K; k0 += 32u) {
    let g = li / 8u; let kv = li % 8u;
    let x0 = X[((m0 + g * 4u) * K + k0) / 4u + kv]; let x1 = X[((m0 + g * 4u + 1u) * K + k0) / 4u + kv];
    let x2 = X[((m0 + g * 4u + 2u) * K + k0) / 4u + kv]; let x3 = X[((m0 + g * 4u + 3u) * K + k0) / 4u + kv];
${wl}    let k = kv * 4u;
    As[k * 16u + g] = ${ac('x0.x, x1.x, x2.x, x3.x')}; As[(k + 1u) * 16u + g] = ${ac('x0.y, x1.y, x2.y, x3.y')};
    As[(k + 2u) * 16u + g] = ${ac('x0.z, x1.z, x2.z, x3.z')}; As[(k + 3u) * 16u + g] = ${ac('x0.w, x1.w, x2.w, x3.w')};
${ws}    workgroupBarrier();
    if (live) {
      for (var kk = 0u; kk < 32u; kk += 4u) {
${fma}      }
${flush}    }
    workgroupBarrier();
  }
  let c0 = n0 + tx * 4u;
${epi}}`;
}

// Row mean / variance over D channels, one workgroup of D/4 = 96 threads (vec4 each). ONNX decomposition:
// mean, d = x − mean, var = mean(d²), y = d / sqrt(var + eps) · g + b.
const rowLN = (src) => `  red[li] = ${src}.x + ${src}.y + ${src}.z + ${src}.w;
  workgroupBarrier();
  if (li < 32u) { red[li] += red[li + 32u] + red[li + 64u]; }
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / ${D}.0;
  workgroupBarrier();
  let d = ${src} - vec4f(mean);
  red[li] = dot(d, d);
  workgroupBarrier();
  if (li < 32u) { red[li] += red[li + 32u] + red[li + 64u]; }
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let den = sqrt(red[0] / ${D}.0 + ${EPS.toExponential()});`;

// embeddings: x = LN(word[id]) · mask (no positions, no token types; packed rows → mask 1). Dispatch (rows).
export const embedLN = embedLNv(false);
export function embedLNv(f32w) { return /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> wordE: array<${f32w ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> G: array<vec4f>;
@group(0) @binding(3) var<storage, read> Bt: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(5) var<storage, read> mask: array<u32>;
var<workgroup> red: array<f32, ${D4}>;
@compute @workgroup_size(${D4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x;
  let v = vec4f(wordE[ids[r] * ${D4}u + li]);
${rowLN('v')}
  Y[r * ${D4}u + li] = (d / den * G[li] + Bt[li]) * f32(mask[r]);
}`; }

// R = LN(T + R) in place (resid = true) or R = LN(T) (resid = false). Dispatch (rows).
export const addLN = (resid) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> T: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> R: array<vec4f>;
@group(0) @binding(2) var<storage, read> G: array<vec4f>;
@group(0) @binding(3) var<storage, read> Bt: array<vec4f>;
var<workgroup> red: array<f32, ${D4}>;
@compute @workgroup_size(${D4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x;
  let v = T[r * ${D4}u + li]${resid ? ` + R[r * ${D4}u + li]` : ''};
${rowLN('v')}
  R[r * ${D4}u + li] = d / den * G[li] + Bt[li];
}`;

// DeBERTa-v2 disentangled attention on packed rows. score(q, k) = (Q_q·K_k + Q_q·posK[i] + K_k·posQ[i]) / sqrt(3·64),
// i = idxT[q − k + 511] = clamp(bucket(q − k) + 256, 0, 511) (c2p and p2c share i: bucket is odd). Workgroup = 32 query
// rows × head × pair; thread (qi = li/4, dq = li%4) holds 16 of the 64 dims; keys in chunks of 8 in workgroup memory;
// the 39 relative-position rows a (32 queries × 8 keys) block needs are staged per chunk as f16 (Toeplitz band, E450),
// row stride 17 vec4 (E454); online softmax. posQK [12 layers][512][768] = posQ | posK (offset dims.z rows).
// clsOnly (last layer, E453): only query row 0 of each pair, written to compact row b.
// Bindings: 0 qkv [rows][1152], 1 offs [B+1], 2 o, 3 pqk, 4 idxT, 9 dims (z = layer row offset).
// Dispatch (ceil(Smax/32), 6, B), clsOnly (1, 6, B).
// E769: f32pos = no f16 band staging; the f32 posQ / posK rows are read from global memory per (query, key).
// E775 (lever 2): f32stage = the f32 band staged in workgroup memory like the f16 one (values identical to f32pos's
// global reads; ≈ 25 KB of workgroup memory → the device must be created with maxComputeWorkgroupStorageSize ≥ 26 KB).
// E777: ch / rs = key chunk and band row stride for the f32stage variant only (the f16 / f32pos text is unchanged).
// E1041f (run 281) noSG: adapters without `subgroups` (Safari 26.1). The per-key 4-lane sum of the partial dots goes
// through workgroup memory: every lane writes its partials for the chunk's ≤ CH keys to Pd[li][jj], a barrier, then
// (p[l] + p[l^1]) + (p[l^2] + p[l^3]) — the xor-1 / xor-2 butterfly's order — then the unchanged scale / Ss / max steps.
// Pd = 128 × CH f32 (4 KB at CH 8; the f32stage variant at ≈ 25 KB + 4 KB stays under 32 KB).
export function attention({ clsOnly = false, f32pos = false, f32stage = false, ch, rs, noSG = false } = {}) {
  if (f32stage) f32pos = false;
  const CH = f32stage && ch ? ch : CH0, NR = 32 + CH - 1;
  const PT = f32stage ? 'vec4f' : 'vec4<f16>', PRS = f32stage ? (rs || 16) : RS;
  const stage = f32pos ? '' : `    for (var e = li; e < ${NR * 16}u; e += 128u) {
      let t = e / 16u; let c = e % 16u;
      let rr = clamp(rr0 + i32(t), -511, 511);
      let pi = (prow + idxT[u32(rr + 511)]) * 192u + h * 16u + c;
      Pq[t * ${PRS}u + c] = ${PT}(pqk[pi]); Pk[t * ${PRS}u + c] = ${PT}(pqk[pi + 96u]);
    }
`;
  const pre = f32pos ? `      let pb = (prow + idxT[u32(clamp(rr0 + i32(t), -511, 511) + 511)]) * 192u + h * 16u + dq * 4u;\n` : '';
  const pk = (c) => (f32pos ? `pqk[pb + 96u + ${c}]` : `vec4f(Pk[t * ${PRS}u + dq * 4u + ${c}])`);
  const pq = (c) => (f32pos ? `pqk[pb + ${c}]` : `vec4f(Pq[t * ${PRS}u + dq * 4u + ${c}])`);
  const scale = (1 / Math.sqrt(3 * DH)).toPrecision(17);
  const score = noSG
    ? `    for (var jj = 0u; jj < cl; jj++) {
      let t = (qrc - q0) + ${CH - 1}u - jj;
${pre}      var d = 0.0;
      for (var c = 0u; c < 4u; c++) {
        let kv = Ks[jj * 16u + dq * 4u + c];
        d += dot(q[c], kv) + dot(q[c], ${pk('c')}) + dot(kv, ${pq('c')});
      }
      Pd[li * ${CH}u + jj] = d;
    }
    workgroupBarrier();
    var cm = -3.0e38;
    for (var jj = 0u; jj < cl; jj++) {
      var d = (Pd[li * ${CH}u + jj] + Pd[(li ^ 1u) * ${CH}u + jj]) + (Pd[(li ^ 2u) * ${CH}u + jj] + Pd[(li ^ 3u) * ${CH}u + jj]);
      d = d * ${scale};
      if (dq == 0u) { Ss[qi * ${CH}u + jj] = d; }
      cm = max(cm, d);
    }`
    : `    var cm = -3.0e38;
    for (var jj = 0u; jj < cl; jj++) {
      let t = (qrc - q0) + ${CH - 1}u - jj;
${pre}      var d = 0.0;
      for (var c = 0u; c < 4u; c++) {
        let kv = Ks[jj * 16u + dq * 4u + c];
        d += dot(q[c], kv) + dot(q[c], ${pk('c')}) + dot(kv, ${pq('c')});
      }
      d += subgroupShuffleXor(d, 1u); d += subgroupShuffleXor(d, 2u);
      d = d * ${scale};
      if (dq == 0u) { Ss[qi * ${CH}u + jj] = d; }
      cm = max(cm, d);
    }`;
  return /* wgsl */ `
enable f16;
${noSG ? '' : 'enable subgroups;'}
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(1) var<storage, read> offs: array<u32>;
var<workgroup> segw: vec2u;
${noSG ? `var<workgroup> Pd: array<f32, ${128 * CH}>;` : ''}
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>;
@group(0) @binding(3) var<storage, read> pqk: array<vec4f>;
@group(0) @binding(4) var<storage, read> idxT: array<u32>;
@group(0) @binding(9) var<uniform> dims: vec4u;
var<workgroup> Ks: array<vec4f, ${CH * 16}>;
var<workgroup> Vs: array<vec4f, ${CH * 16}>;
${f32pos ? '' : `var<workgroup> Pq: array<${PT}, ${NR * PRS}>;
var<workgroup> Pk: array<${PT}, ${NR * PRS}>;`}
var<workgroup> Ss: array<f32, ${32 * CH}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let b = wg.z; let q0 = wg.x * 32u;
  if (li == 0u) { segw = vec2u(offs[b], offs[b + 1u]); }
  let seg = workgroupUniformLoad(&segw);
  let base = seg.x; let S = seg.y - seg.x;
  if (q0 >= S) { return; }
  let qi = li / 4u; let dq = li % 4u; let qr = q0 + qi; let valid = qr < S; let qrc = min(qr, S - 1u);
  let cb = h * 16u + dq * 4u;
  let prow = dims.z;
  var q: array<vec4f, 4>; var acc: array<vec4f, 4>;
  for (var c = 0u; c < 4u; c++) { q[c] = qkv[(base + qrc) * 288u + cb + c]; acc[c] = vec4f(0.0); }
  var mx = -3.0e38; var sum = 0.0;
  for (var c0 = 0u; c0 < S; c0 += ${CH}u) {
    let cl = min(${CH}u, S - c0);
    // band origin: row t holds relative position rr = q0 − c0 − (CH − 1) + t
    let rr0 = i32(q0) - i32(c0) - ${CH - 1};
    workgroupBarrier();
    for (var e = li; e < cl * 16u; e += 128u) {
      let j = c0 + e / 16u; let c = e % 16u; let r = (base + j) * 288u + h * 16u + c;
      Ks[e] = qkv[r + 96u]; Vs[e] = qkv[r + 192u];
    }
${stage}    workgroupBarrier();
${score}
    workgroupBarrier();
    let mn = max(mx, cm);
    var scale = 0.0; if (mx > -1.0e38) { scale = exp(mx - mn); }
    sum *= scale;
    for (var c = 0u; c < 4u; c++) { acc[c] *= scale; }
    mx = mn;
    for (var jj = 0u; jj < cl; jj++) {
      let s = Ss[qi * ${CH}u + jj];
      var p = 0.0; if (s > -1.0e38) { p = exp(s - mx); }
      sum += p;
      for (var c = 0u; c < 4u; c++) { acc[c] += p * Vs[jj * 16u + dq * 4u + c]; }
    }
  }
  let inv = select(0.0, 1.0 / sum, sum > 0.0 && valid);
  ${clsOnly ? 'if (qr == 0u) { for (var c = 0u; c < 4u; c++) { o[b * 96u + cb + c] = acc[c] * inv; } }'
    : 'if (valid) { for (var c = 0u; c < 4u; c++) { o[(base + qr) * 96u + cb + c] = acc[c] * inv; } }'}
}`;
}

// Y[b] = X[offs[b]] (CLS rows into a compact [B][D] buffer). Bindings 0 X, 1 Y, 2 offs. Dispatch (B).
export const gatherRows = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(2) var<storage, read> offs: array<u32>;
@compute @workgroup_size(${D4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  Y[wg.x * ${D4}u + li] = X[offs[wg.x] * ${D4}u + li];
}`;

// pooler + head on the compact CLS rows: logit[b] = cls_w · gelu(Wp · x_b + bp) + cls_b. Wp f32 [out][in] (Gemm,
// transB). 128 threads × 3 outputs. Bindings: 0 X [B][D], 1 Wp, 2 bp, 3 cw, 4 out, 5 cb. Dispatch (B).
export const pool = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wp: array<f32>;
@group(0) @binding(2) var<storage, read> bp: array<f32>;
@group(0) @binding(3) var<storage, read> cw: array<f32>;
@group(0) @binding(4) var<storage, read_write> outL: array<f32>;
@group(0) @binding(5) var<storage, read> cbias: array<f32>;
var<workgroup> xs: array<f32, ${D}>;
var<workgroup> red: array<f32, 128>;
${gelu}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x; let r = b;
  for (var i = li; i < ${D}u; i += 128u) { xs[i] = X[r * ${D}u + i]; }
  workgroupBarrier();
  var part = 0.0;
  for (var j = li; j < ${D}u; j += 128u) {
    var y = bp[j];
    for (var i = 0u; i < ${D}u; i++) { y = fma(Wp[j * ${D}u + i], xs[i], y); }
    part += gelu(y) * cw[j];
  }
  red[li] = part;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li == 0u) { outL[b] = red[0] + cbias[0]; }
}`;

// E780 (U16X, as SlimSAM's E757): in the gated f32 config (gemm32 + pos32s) f16 is STORAGE only (W, word table, Bs
// tile; all math f32). Without 'shader-f16' (Chrome on Linux / NVIDIA) the same halves live in u32 pairs and are read
// with the core builtin unpack2x16float — the buffers are byte-identical (Float16Array = packed little-endian halves).
// Only for kernels built with f32 math; throws if any f16 use is left.
const U16H = `fn u4_(x: vec2u) -> vec4f { return vec4f(unpack2x16float(x.x), unpack2x16float(x.y)); }\n`;
export function u16x(src) {
  let s = src.replace(/enable f16;\n?/g, '');
  s = s.replace(/array<vec4<f16>>/g, 'array<vec2u>').replace(/array<vec4<f16>, (\d+)>/g, 'array<vec2u, $1>');
  s = s.replace(/vec4f\((Bs|wordE)\[/g, 'u4_($1[');
  if (/f16/.test(s)) throw new Error('u16x: f16 use left in kernel');
  const dir = (s.match(/^\s*(?:enable [a-z0-9_]+;\s*)*/) || [''])[0]; // directives must stay first (enable subgroups)
  return dir + U16H + s.slice(dir.length);
}

// relative-position bucket table, as the ONNX graph computes it (make_log_bucket_position, bucket 256, max 512):
// idxT[r + 511] = clamp(bucket(r) + 256, 0, 511), r ∈ [−511, 511]. f32-emulated ln / div / mul before ceil; the
// double-precision result is compared and disagreements are returned (expected 0).
export function bucketTable() {
  const f = Math.fround, mid = 128, maxp = 512, out = new Uint32Array(1023); let disagree = 0;
  const l2 = f(Math.log(f((maxp - 1) / mid)));
  for (let r = -511; r <= 511; r++) {
    const a = Math.abs(r), sg = Math.sign(r);
    const absPos = (r < mid && r > -mid) ? mid - 1 : a;
    const lf = Math.ceil(f(f(f(Math.log(f(absPos / mid))) / l2) * (mid - 1))) + mid;
    const ld = Math.ceil(Math.log(absPos / mid) / Math.log((maxp - 1) / mid) * (mid - 1)) + mid;
    if (lf !== ld && absPos > mid) disagree++;
    const bk = absPos <= mid ? r : lf * sg;
    out[r + 511] = Math.min(511, Math.max(0, bk + 256));
  }
  return { idxT: out, disagree };
}
