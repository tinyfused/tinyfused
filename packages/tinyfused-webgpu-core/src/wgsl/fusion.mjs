// SPDX-License-Identifier: MIT
// Fused single-pass kernels that replace multi-dispatch chains of the transformer / vision front ends.
//   imagePreprocessKernel   texture_2d<f32> (an RGBA image from copyExternalImageToTexture / writeTexture) ->
//                           bilinear resize (half-pixel centres, PyTorch align_corners=False, antialias=False) ->
//                           (rgb · valueScale − mean) / std, optional BGR -> NCHW planes [3, outH, outW] in f16 / f32.
//                           The source extent comes from textureDimensions (the texture owns its shape); the host
//                           only precomputes 1 / outW, 1 / outH and 1 / std.
//   fusedResidualNormKernel h = x (+ bias) (+ residual); y = LayerNorm / RMSNorm(h) · gamma (+ beta), optional hOut.
//                           One workgroup per row; rows up to maxD wide stay in registers (x / bias / residual read
//                           once), wider rows stream the rest. LayerNorm statistics are taken in coordinates shifted
//                           by the row's first element and the output subtracts in those coordinates,
//                           ((h − shift) − shiftedMean), so a large DC offset does not cancel the centring.
//                           vectorized (vec4 bindings, D % 4 == 0) or scalar bindings for any D.
//   fusedQkvRopeKernel      packed QKV [B·S, (Hq + 2·Hkv)·D] -> Q [B, Hq, S, D] rotated, K / V written straight into
//                           the caches [B, Hkv, maxSeq, D] at slot posOffset + s (K rotated). 1D or 2D RoPE, 'half'
//                           (rotate_half) or 'interleaved' pairs, angles in f32, rotation positions from a pos
//                           buffer; any head width (an odd D has a bounded last element).
import { MAX_WG_PER_DIM, ceilDiv, foldGrid, header, kernel, reduceBuiltins, reduceSnippet, scalar, sgLaneArg, uniformBlock } from '../common.mjs';
import { ROPE_STYLES } from './norms_rope.mjs';

const U32_MAX = 0xffffffff;
const isCount = (v) => Number.isSafeInteger(v) && v >= 0;

// ---------------------------------------------------------------- image preprocess

const IMG_FIELDS = [
  ['outW', 'u32'], ['outH', 'u32'], ['invOutW', 'f32'], ['invOutH', 'f32'],
  ['valueScale', 'f32'], ['bgr', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'],
  ['mean0', 'f32'], ['mean1', 'f32'], ['mean2', 'f32'], ['pad2', 'u32'],
  ['invStd0', 'f32'], ['invStd1', 'f32'], ['invStd2', 'f32'], ['pad3', 'u32'],
];
const IMG_WG = 16;

/**
 * @param {{ precision?: 'f16'|'f32' }} o  storage type of the NCHW output.
 * Bindings: src (texture_2d<f32>, e.g. rgba8unorm: texels in [0, 1]), out [3, outH, outW].
 */
export function imagePreprocessKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(IMG_FIELDS)}
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<${T}>;

@compute @workgroup_size(${IMG_WG}, ${IMG_WG}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.outW || gid.y >= P.outH) { return; }
  let size = textureDimensions(src_tex);
  let edge = vec2<f32>(size - vec2<u32>(1u));
  // half-pixel centres, clamped to the texture (PyTorch bilinear, align_corners=False)
  let scale = vec2<f32>(size) * vec2<f32>(P.invOutW, P.invOutH);
  let f = clamp((vec2<f32>(gid.xy) + vec2<f32>(0.5)) * scale - vec2<f32>(0.5), vec2<f32>(0.0), edge);
  let lo = vec2<u32>(f);
  let hi = min(lo + vec2<u32>(1u), size - vec2<u32>(1u));
  let w = f - vec2<f32>(lo);
  let top = mix(textureLoad(src_tex, lo, 0).rgb, textureLoad(src_tex, vec2<u32>(hi.x, lo.y), 0).rgb, w.x);
  let bot = mix(textureLoad(src_tex, vec2<u32>(lo.x, hi.y), 0).rgb, textureLoad(src_tex, hi, 0).rgb, w.x);
  var rgb = mix(top, bot, w.y) * P.valueScale;
  if (P.bgr != 0u) { rgb = rgb.bgr; }
  let o = (rgb - vec3<f32>(P.mean0, P.mean1, P.mean2)) * vec3<f32>(P.invStd0, P.invStd1, P.invStd2);
  let plane = P.outW * P.outH;
  let i = gid.y * P.outW + gid.x;
  dst[i] = ${T}(o.x);
  dst[plane + i] = ${T}(o.y);
  dst[2u * plane + i] = ${T}(o.z);
}
`;
  return kernel({
    name: `image_preprocess_${T}`, code, workgroupSize: [IMG_WG, IMG_WG, 1], fields: IMG_FIELDS,
    bindings: [{ name: 'src', kind: 'texture' }, { name: 'out', kind: 'storage' }], variant: { precision: T },
    dispatch: ({ outW, outH }) => {
      const gx = ceilDiv(outW, IMG_WG), gy = ceilDiv(outH, IMG_WG);
      if (gx > MAX_WG_PER_DIM || gy > MAX_WG_PER_DIM) throw new RangeError(`output ${outW}x${outH} exceeds the dispatch limit`);
      return [gx, gy, 1];
    },
  });
}

/**
 * Uniforms for imagePreprocessKernel. `valueScale` multiplies the texel value before normalisation (1 for
 * normalized textures with mean / std in [0, 1] units, 255 for mean / std in byte units). The source extent is the
 * bound texture's own (textureDimensions), so it is not a parameter.
 */
export function imagePreprocessParams({ outW, outH, mean = [0, 0, 0], std = [1, 1, 1], valueScale = 1, bgr = false }) {
  if (![outW, outH].every((v) => Number.isSafeInteger(v) && v > 0) || 3 * outW * outH > U32_MAX) {
    throw new RangeError(`output ${outW}x${outH} must be positive integers with 3·outW·outH <= 2^32 − 1`);
  }
  if (!Number.isFinite(valueScale) || mean.length !== 3 || !mean.every(Number.isFinite) || std.length !== 3 ||
      !std.every((s) => Number.isFinite(s) && s > 0 && Number.isFinite(Math.fround(1 / s)))) {
    throw new RangeError('valueScale and mean must be finite, std 3 positive finite values');
  }
  return {
    outW, outH, invOutW: 1 / outW, invOutH: 1 / outH, valueScale, bgr: bgr ? 1 : 0, pad0: 0, pad1: 0,
    mean0: mean[0], mean1: mean[1], mean2: mean[2], pad2: 0, invStd0: 1 / std[0], invStd1: 1 / std[1], invStd2: 1 / std[2], pad3: 0,
  };
}

// ---------------------------------------------------------------- residual + norm

export const NORM_KINDS = Object.freeze(['layernorm', 'rmsnorm']);
const FNORM_FIELDS = [['rows', 'u32'], ['D', 'u32'], ['eps', 'f32'], ['rowsPerY', 'u32']];
const FNORM_WG = [32, 64, 128, 256];

/**
 * Defaults wg 64, maxD 1024 (4 vec4 per invocation): measured best of wg 64 / 128 / 256 × maxD 1024 / 2048 on
 * Apple M3 Pro / Chrome 158 for 197..1370 × 384..1024 rows (more registers per invocation cost occupancy).
 * @param {{ precision?: 'f16'|'f32', norm?: 'layernorm'|'rmsnorm', residual?: boolean, bias?: boolean, beta?: boolean,
 *           hOut?: boolean, vectorized?: boolean, subgroups?: boolean, wg?: number, maxD?: number }} o
 * Bindings (in order, present ones only): x, y, gamma, beta, resid, bias, hOut — the names and order of
 * layerNormKernel / rmsNormKernel({ residual }), so a bind group built for those fits.
 * h = (x + bias) + resid in f32, y = norm(h) · gamma (+ beta), hOut = h. `vectorized` binds every buffer as vec4
 * (needs D % 4 == 0, checked by dispatch and in the kernel); `vectorized: false` takes any D.
 */
export function fusedResidualNormKernel({
  precision = 'f32', norm = 'layernorm', residual = true, bias = false, beta = norm === 'layernorm', hOut = residual,
  vectorized = true, subgroups = false, wg = 64, maxD = 1024,
} = {}) {
  const T = scalar(precision);
  if (!NORM_KINDS.includes(norm)) throw new Error(`unknown norm ${norm}`);
  if (!FNORM_WG.includes(wg)) throw new Error(`workgroup size ${wg} must be one of ${FNORM_WG.join(', ')}`);
  if (!(Number.isInteger(maxD) && maxD >= 4 && maxD % 4 === 0)) throw new Error(`maxD ${maxD} must be a positive multiple of 4`);
  const ln = norm === 'layernorm', NV = ceilDiv(maxD / 4, wg), E = vectorized ? `vec4<${T}>` : T;
  const bindings = [];
  const decl = [];
  const buffer = (name, wgslName, writable = false) => {
    bindings.push({ name, kind: writable ? 'storage' : 'read' });
    decl.push(`@group(0) @binding(${bindings.length}) var<storage, ${writable ? 'read_write' : 'read'}> ${wgslName}: array<${E}>;`);
  };
  buffer('x', 'x'); buffer('y', 'y', true); buffer('gamma', 'gamma');
  if (beta) buffer('beta', 'beta');
  if (residual) buffer('resid', 'resid');
  if (bias) buffer('bias', 'bias_v');
  if (hOut) buffer('hOut', 'h_out', true);
  // ld_<buf>(off): the 4 elements at element offset `off` (a multiple of 4) as vec4<f32>; the scalar layout zero-fills
  // past the row end. st_<buf>(off, v) stores the in-row part.
  const rowBufs = ['x', ...(residual ? ['resid'] : [])], colBufs = ['gamma', ...(beta ? ['beta'] : []), ...(bias ? ['bias_v'] : [])];
  const loaders = [...rowBufs, ...colBufs].map((b) => (vectorized
    ? `fn ld_${b}(off: u32) -> vec4<f32> { return vec4<f32>(${b}[off / 4u]); }`
    : `fn ld_${b}(off: u32, n: u32) -> vec4<f32> {
  var v = vec4<f32>(0.0);
  for (var j = 0u; j < n; j++) { v[j] = f32(${b}[off + j]); }
  return v;
}`)).join('\n');
  const stores = ['y', ...(hOut ? ['h_out'] : [])].map((b) => (vectorized
    ? `fn st_${b}(off: u32, v: vec4<f32>) { ${b}[off / 4u] = ${E}(v); }`
    : `fn st_${b}(off: u32, n: u32, v: vec4<f32>) { for (var j = 0u; j < n; j++) { ${b}[off + j] = ${T}(v[j]); } }`)).join('\n');
  const n = vectorized ? '' : ', n';
  const ld = (b, off) => `ld_${b}(${off}${n})`;
  // h at column c of the row: (x + bias) + resid, left to right (the reference pins the same order)
  const hExpr = [ld('x', 'base + c'), bias ? ld('bias_v', 'c') : '', residual ? ld('resid', 'base + c') : ''].filter(Boolean)
    .reduce((acc, t) => (acc ? `(${acc} + ${t})` : t), '');
  const live = vectorized ? '' : '\n      let n = min(4u, P.D - c);';
  const lane = sgLaneArg(subgroups);
  // LayerNorm: z = h − shift (shift = h[0] of the row); statistics of z; y = (z − mean_z) · rstd. RMSNorm: z = h.
  const zOf = ln ? '(hv - vec4<f32>(shift))' : 'hv';
  const mask = vectorized ? (z) => z : (z) => `select(vec4<f32>(0.0), ${z}, vec4<u32>(c) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(P.D))`;
  const stat = ln ? `{ let z = ${mask(zOf)}; part += vec2<f32>(dot(z, vec4<f32>(1.0)), dot(z, z)); }` : `{ let z = ${mask(zOf)}; part.y += dot(z, z); }`;
  // (z − mean_z) · rstd as one fma: a fast-math compiler (Dawn's MSL) may reassociate a subtract chain
  // (h − shift) − mean_z into h − (shift + mean_z), which rounds the mean away; it does not rewrite through fma
  const out = `(${ln ? `fma(${zOf}, vec4<f32>(rstd), vec4<f32>(neg_mean_rstd))` : 'hv * rstd'} * ${ld('gamma', 'c')}${beta ? ` + ${ld('beta', 'c')}` : ''})`;
  // the register cache is NV explicit vec4 (h0, h1, ...): no indexed private array the compiler might spill
  const slots = Array.from({ length: NV }, (_, k) => k);
  const visit = (body) => `${slots.map((k) => `
  if (c${k} < P.D) {
    let c = c${k};${live}
    let hv = h${k};
${body}
  }`).join('')}
  for (var c = (lid + ${NV * wg}u) * 4u; c < P.D; c += ${wg * 4}u) {${live}
    let hv = h_at(base, c${n});
${body}
  }`;
  const code = `${header({ precision, subgroups })}${uniformBlock(FNORM_FIELDS)}${decl.join('\n')}
${reduceSnippet({ wg, n: ln ? 2 : 1, subgroups })}${loaders}
${stores}
fn h_at(base: u32, c: u32${vectorized ? '' : ', n: u32'}) -> vec4<f32> { return ${hExpr}; }

@compute @workgroup_size(${wg}, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32${reduceBuiltins(subgroups)}) {
  let row = wid.y * P.rowsPerY + wid.x;
  // workgroup-uniform: a row past the end, an empty row${vectorized ? ' or a D the vec4 bindings cannot address' : ''}
  if (row >= P.rows || P.D == 0u${vectorized ? ' || P.D % 4u != 0u' : ''}) { return; }
  let base = row * P.D;
  // the row is read once: up to ${NV} vec4 per invocation stay in registers${slots.map((k) => `
  let c${k} = (lid + ${k * wg}u) * 4u;
  var h${k} = vec4<f32>(0.0);
  if (c${k} < P.D) {${live.replace('P.D - c', `P.D - c${k}`)}
    h${k} = h_at(base, c${k}${n});
  }`).join('')}
${ln ? `  // every invocation reads h[0] itself (one broadcast address): the shift needs no barrier
  let shift = h_at(base, 0u${vectorized ? '' : ', 1u'}).x;
` : ''}  var part = vec2<f32>(0.0);${visit(`      ${hOut ? `st_h_out(base + c${n}, hv); ` : ''}${stat}`)}
${ln ? `  let sums = wg_sum2(array<f32, 2>(part.x, part.y), lid, ${lane});
  let mean_z = sums[0] / f32(P.D);
  let rstd = inverseSqrt(max(sums[1] / f32(P.D) - mean_z * mean_z, 0.0) + P.eps);
  let neg_mean_rstd = -mean_z * rstd;` : `  let rstd = inverseSqrt(wg_sum1(array<f32, 1>(part.y), lid, ${lane})[0] / f32(P.D) + P.eps);`}${visit(`      st_y(base + c${n}, ${out});`)}
}
`;
  const tag = [residual ? 'res' : '', bias ? 'bias' : '', beta ? 'beta' : '', hOut ? 'h' : ''].filter(Boolean).join('_');
  return kernel({
    name: `fused_${norm}_${T}${tag ? `_${tag}` : ''}_d${maxD}${vectorized ? '_vec4' : ''}_wg${wg}${subgroups ? '_sg' : '_tree'}`,
    code, workgroupSize: [wg, 1, 1], fields: FNORM_FIELDS, bindings,
    variant: { precision: T, norm, residual, bias, beta, hOut, vectorized, subgroups, wg, maxD },
    dispatch: ({ rows, D }) => {
      if (vectorized && D % 4) throw new RangeError(`vectorized fused norm needs D % 4 == 0, got D=${D}`);
      return foldGrid(rows);
    },
  });
}

/** Uniforms for fusedResidualNormKernel (any D >= 1; vectorized kernels check D % 4 at dispatch). */
export function fusedResidualNormParams({ rows, D, eps = 1e-5 }) {
  if (!isCount(rows) || !(Number.isSafeInteger(D) && D >= 1) || rows * D > U32_MAX) throw new RangeError(`rows ${rows} × D ${D} must be integers (D >= 1) with rows·D <= 2^32 − 1`);
  if (!(Number.isFinite(eps) && eps >= 0)) throw new RangeError(`eps ${eps} must be finite and >= 0`);
  return { rows, D, eps, rowsPerY: Math.max(1, Math.min(rows, MAX_WG_PER_DIM)) };
}

// ---------------------------------------------------------------- QKV + RoPE + KV-cache scatter

const QKV_FIELDS = [
  ['tokens', 'u32'], ['S', 'u32'], ['Hq', 'u32'], ['Hkv', 'u32'], ['headDim', 'u32'], ['rotDim', 'u32'],
  ['maxSeq', 'u32'], ['posOffset', 'u32'], ['log2Theta', 'f32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32'],
];
const QKV_WG = 64;

/**
 * @param {{ precision?: 'f16'|'f32', style?: 'half'|'interleaved', dims?: 1|2 }} o
 * Buffers: qkv [B·S, (Hq + 2·Hkv)·headDim], q [B, Hq, S, headDim], kCache / vCache [B, Hkv, maxSeq, headDim],
 * pos u32 [B·S] (1D) or [B·S, 2] = (y, x) (2D): the rotation positions. Token t = b·S + s goes to cache slot
 * posOffset + s. Rotation as ropeKernel: 1D rotates the first rotDim dims; 2D rotates [0, rotDim) by y and
 * [rotDim, 2·rotDim) by x; the remaining dims are copied. One invocation per element pair (64 per workgroup).
 */
export function fusedQkvRopeKernel({ precision = 'f32', style = 'half', dims = 1 } = {}) {
  const T = scalar(precision);
  if (!ROPE_STYLES.includes(style)) throw new Error(`unknown rope style ${style}`);
  if (dims !== 1 && dims !== 2) throw new Error('rope dims must be 1 or 2');
  const pair = style === 'half' ? 'let i0 = off + p; let i1 = off + p + hr;' : 'let i0 = off + 2u * p; let i1 = off + 2u * p + 1u;';
  const code = `${header({ precision })}${uniformBlock(QKV_FIELDS)}
@group(0) @binding(1) var<storage, read> qkv: array<${T}>;
@group(0) @binding(2) var<storage, read_write> q_out: array<${T}>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<${T}>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<${T}>;
@group(0) @binding(5) var<storage, read> pos: array<u32>;

fn put(target_buf: u32, i: u32, v: ${T}) {
  if (target_buf == 0u) { q_out[i] = v; } else if (target_buf == 1u) { k_cache[i] = v; } else { v_cache[i] = v; }
}

@compute @workgroup_size(${QKV_WG}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  // uniform: the compiled ${dims}D layout must fit the head (else a rotated pair would land in the next head)
  if (P.rotDim % 2u != 0u || P.rotDim * ${dims}u > P.headDim) { return; }
  let heads = P.Hq + 2u * P.Hkv;
  let pairs = (P.headDim + 1u) / 2u;
  let idx = gid.y * nwg.x * ${QKV_WG}u + gid.x;
  if (idx >= P.tokens * heads * pairs) { return; }
  let t = idx / (heads * pairs);
  let rem = idx % (heads * pairs);
  let head = rem / pairs;
  let j = rem % pairs;
  let b = t / P.S;
  let s = t % P.S;
  let slot = P.posOffset + s;
  if (slot >= P.maxSeq) { return; }
  let src = (t * heads + head) * P.headDim;
  var which = 0u;
  var dst = 0u;
  if (head < P.Hq) {
    dst = ((b * P.Hq + head) * P.S + s) * P.headDim;
  } else if (head < P.Hq + P.Hkv) {
    which = 1u;
    dst = ((b * P.Hkv + head - P.Hq) * P.maxSeq + slot) * P.headDim;
  } else {
    which = 2u;
    dst = ((b * P.Hkv + head - P.Hq - P.Hkv) * P.maxSeq + slot) * P.headDim;
  }
  let hr = P.rotDim / 2u;
  let nrot = select(0u, hr * ${dims}u, which < 2u);   // rotated pairs of this head (V: none)
  if (j < nrot) {
    let sec = j / hr;
    let p = j % hr;
    let off = sec * P.rotDim;
    ${pair}
    let ang = f32(pos[t * ${dims}u + sec]) * exp2(-f32(2u * p) / f32(P.rotDim) * P.log2Theta);
    let cs = cos(ang);
    let sn = sin(ang);
    let a = f32(qkv[src + i0]);
    let bv = f32(qkv[src + i1]);
    put(which, dst + i0, ${T}(a * cs - bv * sn));
    put(which, dst + i1, ${T}(bv * cs + a * sn));
  } else {
    let e = 2u * j;   // the un-rotated tail (all of V); an odd head width ends on one element
    put(which, dst + e, qkv[src + e]);
    if (e + 1u < P.headDim) { put(which, dst + e + 1u, qkv[src + e + 1u]); }
  }
}
`;
  return kernel({
    name: `qkv_rope${dims}d_${style}_${T}`, code, workgroupSize: [QKV_WG, 1, 1], fields: QKV_FIELDS,
    bindings: [{ name: 'qkv', kind: 'read' }, { name: 'q', kind: 'storage' }, { name: 'kCache', kind: 'storage' },
      { name: 'vCache', kind: 'storage' }, { name: 'pos', kind: 'read' }],
    variant: { precision: T, style, dims },
    dispatch: ({ tokens, Hq, Hkv, headDim, rotDim }) => {
      if (rotDim % 2 || rotDim * dims > headDim) throw new RangeError(`rotDim ${rotDim} × ${dims}D must be even and fit headDim ${headDim}`);
      return foldGrid(ceilDiv(tokens * (Hq + 2 * Hkv) * ceilDiv(headDim, 2), QKV_WG));
    },
  });
}

/** Uniforms for fusedQkvRopeKernel; validates the shape, the u32 extents and that every written slot fits the cache. */
export function fusedQkvRopeParams({ B = 1, S, Hq, Hkv = Hq, headDim, rotDim, maxSeq, posOffset = 0, theta = 10000, dims = 1 }) {
  if (dims !== 1 && dims !== 2) throw new RangeError('rope dims must be 1 or 2');
  if (![B, S, maxSeq, posOffset].every(isCount) || ![Hq, Hkv, headDim].every((v) => Number.isSafeInteger(v) && v >= 1)) {
    throw new RangeError('B, S, maxSeq, posOffset must be integers >= 0; Hq, Hkv, headDim integers >= 1');
  }
  if (Hq % Hkv) throw new RangeError(`Hkv ${Hkv} must divide Hq ${Hq}`);
  const r = rotDim ?? 2 * Math.floor(headDim / dims / 2);
  if (!(Number.isSafeInteger(r) && r >= 2 && r % 2 === 0 && r * dims <= headDim)) throw new RangeError(`rotDim ${r} must be even, >= 2, and rotDim × ${dims} ≤ headDim ${headDim}`);
  if (posOffset + S > maxSeq) throw new RangeError(`slots ${posOffset}..${posOffset + S - 1} exceed maxSeq ${maxSeq}`);
  if (!(Number.isFinite(theta) && theta > 0)) throw new RangeError(`theta ${theta} must be finite and > 0`);
  if (B * S * (Hq + 2 * Hkv) * headDim > U32_MAX || B * Hkv * maxSeq * headDim > U32_MAX) throw new RangeError('QKV or cache extent exceeds 2^32 − 1 elements');
  return { tokens: B * S, S, Hq, Hkv, headDim, rotDim: r, maxSeq, posOffset, log2Theta: Math.log2(theta), pad0: 0, pad1: 0, pad2: 0 };
}
