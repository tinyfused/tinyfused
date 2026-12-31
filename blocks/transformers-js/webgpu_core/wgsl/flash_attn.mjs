// SPDX-License-Identifier: MIT
// Tiled FlashAttention-2 (forward), no S × S matrix anywhere. Q [B, Hq, S, D], K / V [B, Hkv, Skv, D], O like Q
// (contiguous, [batch, head, token, dim]). GQA: query head h reads kv head h / (Hq / Hkv).
//
// One workgroup = Br query rows of one (batch, head); each invocation owns one row: q, the running max m_i, the
// running sum l_i and the accumulator O_i live in registers. K / V tiles of Bc keys stream through shared memory.
// Scores are kept in log2 units (q·k · scale · log2 e) so every exponential is exp2. The online-softmax invariants of
// the native kernels (tf_vggt_flash_m4.h, tf_acestep_htdemucs_flash.h) carry over:
//   - O_i starts at zero, m_i at a finite sentinel (WGSL has no −inf literal), l_i at zero;
//   - the rescale factor alpha is 0 while m_i is still the sentinel (nothing accumulated yet);
//   - a key that is masked contributes exactly nothing (no exp of a sentinel difference);
//   - the output is O_i · select(0, 1 / l_i, l_i > 0): a fully masked row is exactly 0, never NaN.
// Masks: causal (key j visible to query i iff j ≤ i + Skv − S, so decode with a KV cache works), optional key padding
// mask (u32 per [batch, key], 0 = padded), both combinable; bidirectional otherwise.
// Optional additive score bias (`bias: true`): f32 [Hq, S, Skv], shared by every batch (MPNet's relative-position
// bucket bias, ALiBi-style tables), added to the scaled score before the softmax; a masked key stays excluded.
// Bc is chosen so the K + V tiles fit the device's maxComputeWorkgroupStorageSize (default 16 KiB).
// `layout: 'tokens'` (opt-in; the default layout's code is unchanged): Q, K, V token-major — row b·S + s of a
// [B·S, qRow] / [B·Skv, kvRow] matrix, each tensor a column block at qOff / kOff / vOff with its heads inside it
// (head h at h·D), so one fused-QKV projection output [B, S, (Hq + 2·Hkv)·D] binds as q, k and v without a head
// split; O is written token-major [B, S, oRow] (head h at h·D: the next projection's input, no head merge). Strides
// and offsets are uniforms in elements, multiples of 4.
import { MAX_WG_PER_DIM, header, kernel, scalar, uniformBlock } from '../common.mjs';

export const HEAD_DIMS = Object.freeze([32, 48, 64, 80, 96, 128]);
export const FA_SENTINEL = -3.0e38;
const FIELDS = [['S', 'u32'], ['Skv', 'u32'], ['Hq', 'u32'], ['Hkv', 'u32'], ['scaleLog2', 'f32'], ['causal', 'u32'], ['hasMask', 'u32'], ['pad0', 'u32']];
/** the token-major layout's strides / offsets, in vec4 units */
const TOK_FIELDS = [...FIELDS, ['qRow', 'u32'], ['kvRow', 'u32'], ['oRow', 'u32'], ['qOff', 'u32'], ['kOff', 'u32'], ['vOff', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
export const FA_LAYOUTS = Object.freeze(['heads', 'tokens']);

/** Workgroup bytes of one variant: the K and V tiles, plus the per-tile key-mask slots of a masked variant. */
export const faWorkgroupBytes = (headDim, precision, bc, mask = true) => 2 * bc * headDim * (precision === 'f16' ? 2 : 4) + (mask ? 4 * bc : 0);

/** K + V tile bytes the default Bc aims for. Measured on Apple M3 Pro / Chrome 158 (S 50…1370, head_dim 64 and 128):
 *  8 KiB tiles beat 16 KiB ones by up to 1.6× in f32 (more workgroups resident), and tie in f16. */
export const FA_TILE_TARGET = 8192;
/** Largest power-of-two Bc ≤ 32 (and ≥ 4: the score loop takes keys four at a time) whose K + V tiles stay within
 *  FA_TILE_TARGET and whose whole workgroup footprint (with the mask slots of a masked variant) fits `storage`. */
export function pickBc(headDim, precision, storage = 16384, mask = true) {
  let bc = 32;
  while (bc > 4 && (faWorkgroupBytes(headDim, precision, bc, false) > FA_TILE_TARGET || faWorkgroupBytes(headDim, precision, bc, mask) > storage)) bc >>= 1;
  return bc;
}

/**
 * @param {{ headDim: number, precision?: 'f16'|'f32', br?: number, bc?: number, maxWorkgroupStorage?: number, mask?: boolean, bias?: boolean }} o
 * `mask: false` builds a variant without the key-padding mask (no mask tile, no per-key mask test); its dispatch()
 * refuses params with hasMask set, so a mask can never be dropped silently. `bias: true` adds the `attnBias` binding
 * (the variants without it are unchanged). `layout: 'tokens'`: token-major Q / K / V / O (see the header; its params
 * need flashAttnParams({ tokens })).
 */
export function flashAttnKernel({ headDim, precision = 'f32', br = 64, bc, maxWorkgroupStorage = 16384, mask = true, bias = false, layout = 'heads' } = {}) {
  const T = scalar(precision), D = headDim;
  if (!FA_LAYOUTS.includes(layout)) throw new Error(`layout ${layout} is not one of ${FA_LAYOUTS.join(', ')}`);
  const tok = layout === 'tokens';
  if (!HEAD_DIMS.includes(D)) throw new Error(`head_dim ${D} is not one of ${HEAD_DIMS.join(', ')}`);
  if (![16, 32, 64, 128].includes(br)) throw new Error(`br ${br} must be 16, 32, 64 or 128`);
  const Bc = bc ?? pickBc(D, T, maxWorkgroupStorage, mask);
  if (!(Number.isInteger(Bc) && Bc >= 4 && Bc % 4 === 0)) throw new Error(`Bc ${Bc} must be a positive multiple of 4`);
  const D4 = D / 4, f16 = T === 'f16';
  if (faWorkgroupBytes(D, T, Bc, mask) > maxWorkgroupStorage) throw new Error(`Bc ${Bc} × head_dim ${D} exceeds ${maxWorkgroupStorage} B of workgroup storage`);
  // f16: q stays in f16 registers, unscaled (half the registers of an f32 copy); each 4-wide product is taken in f32
  // and the log2 scale is applied to the f32 score. f32: q is pre-scaled once.
  const QT = f16 ? 'f16' : 'f32';
  const kdot = (b) => `dot(vec4<f32>(qd), vec4<f32>(Ks[${b}]))`;
  // index expressions (vec4 units) of the two layouts; the default ('heads') ones are the original code
  const qBase = tok ? `(bz * P.S + min(i, P.S - 1u)) * P.qRow + P.qOff + h * ${D4}u` : `((bz * P.Hq + h) * P.S + min(i, P.S - 1u)) * ${D4}u`;
  const kvBase = tok ? `bz * P.Skv * P.kvRow + hk * ${D4}u` : `(bz * P.Hkv + hk) * P.Skv * ${D4}u`;
  const kvRow = tok ? 'P.kvRow' : `${D4}u`;
  const [kOff, vOff] = tok ? [' + P.kOff', ' + P.vOff'] : ['', ''];
  const oAt = tok ? `(bz * P.S + i) * P.oRow + h * ${D4}u + d` : 'qbase + d';
  const code = `${header({ precision })}${uniformBlock(tok ? TOK_FIELDS : FIELDS)}
@group(0) @binding(1) var<storage, read> q: array<vec4<${T}>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<${T}>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<${T}>>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4<${T}>>;
${mask ? '@group(0) @binding(5) var<storage, read> key_mask: array<u32>;\n' : ''}${bias ? `@group(0) @binding(${mask ? 6 : 5}) var<storage, read> attn_bias: array<f32>;\n` : ''}
const SENTINEL: f32 = ${FA_SENTINEL.toExponential()};
var<workgroup> Ks: array<vec4<${T}>, ${Bc * D4}>;
var<workgroup> Vs: array<vec4<${T}>, ${Bc * D4}>;
${mask ? `var<workgroup> Ms: array<u32, ${Bc}>;\n` : ''}
@compute @workgroup_size(${br}, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let h = wid.y;
  let bz = wid.z;
  let i = wid.x * ${br}u + lid;
  let live = i < P.S;
  let hk = h / (P.Hq / P.Hkv);
  let qbase = ${qBase};
  let kvbase = ${kvBase};
  var qr: array<vec4<${QT}>, ${D4}>;
  for (var d = 0u; d < ${D4}u; d++) { qr[d] = ${f16 ? 'q[qbase + d]' : 'q[qbase + d] * P.scaleLog2'}; }
  var acc: array<vec4<f32>, ${D4}>;
  var m_i = SENTINEL;
  var l_i = 0.0;
  // last visible key for this row (exclusive bound), causal offset Skv − S
  var kv_end = P.Skv;
  if (P.causal != 0u) { kv_end = min(P.Skv, i + 1u + (P.Skv - P.S)); }
  let wg_rows_end = min(P.S, wid.x * ${br}u + ${br}u);
  var tile_end = P.Skv;
  if (P.causal != 0u) { tile_end = min(P.Skv, wg_rows_end + (P.Skv - P.S)); }

  for (var j0 = 0u; j0 < tile_end; j0 += ${Bc}u) {
    for (var l = lid; l < ${Bc * D4}u; l += ${br}u) {
      let jj = j0 + l / ${D4}u;
      var kv = vec4<${T}>();
      var vv = vec4<${T}>();
      if (jj < P.Skv) { kv = k[kvbase + jj * ${kvRow}${kOff} + l % ${D4}u]; vv = v[kvbase + jj * ${kvRow}${vOff} + l % ${D4}u]; }
      Ks[l] = kv;
      Vs[l] = vv;
    }
${mask ? `    // the tile's key mask, read from global memory once per workgroup (not once per row)
    for (var l = lid; l < ${Bc}u; l += ${br}u) {
      var mv = 1u;
      if (P.hasMask != 0u && j0 + l < P.Skv) { mv = key_mask[bz * P.Skv + j0 + l]; }
      Ms[l] = mv;
    }
` : ''}    workgroupBarrier();
    if (live) {
      // four keys per step: one pass over q scores them all; the running max moves (and O_i, l_i are rescaled) only
      // when a step raises it
      for (var c = 0u; c < ${Bc}u; c += 4u) {
        let j = j0 + c;
        var ok = vec4<u32>(j, j + 1u, j + 2u, j + 3u) < vec4<u32>(kv_end);
${mask ? `        ok = ok & (vec4<u32>(Ms[c], Ms[c + 1u], Ms[c + 2u], Ms[c + 3u]) != vec4<u32>(0u));\n` : ''}        if (any(ok)) {
          var s4 = vec4<f32>();
          for (var d = 0u; d < ${D4}u; d++) {
            let qd = qr[d];
            let b = c * ${D4}u + d;
            s4 += vec4<f32>(${kdot('b')}, ${kdot(`b + ${D4}u`)}, ${kdot(`b + ${2 * D4}u`)}, ${kdot(`b + ${3 * D4}u`)});
          }
${f16 ? '          s4 *= P.scaleLog2;\n' : ''}${bias ? `          let brow = (h * P.S + min(i, P.S - 1u)) * P.Skv;
          let jl = vec4<u32>(min(j, P.Skv - 1u), min(j + 1u, P.Skv - 1u), min(j + 2u, P.Skv - 1u), min(j + 3u, P.Skv - 1u));
          s4 += vec4<f32>(attn_bias[brow + jl.x], attn_bias[brow + jl.y], attn_bias[brow + jl.z], attn_bias[brow + jl.w]) * ${Math.LOG2E};
` : ''}          s4 = select(vec4<f32>(SENTINEL), s4, ok);
          let tmax = max(max(s4.x, s4.y), max(s4.z, s4.w));
          if (tmax > m_i) {
            let m_new = tmax;
            let alpha = select(exp2(m_i - m_new), 0.0, m_i == SENTINEL);
            for (var d = 0u; d < ${D4}u; d++) { acc[d] *= alpha; }
            l_i *= alpha;
            m_i = m_new;
          }
          // a masked key contributes exactly nothing: its weight is selected to 0, never exp2 of a sentinel gap
          let p4 = select(vec4<f32>(), exp2(s4 - vec4<f32>(m_i)), ok);
          l_i += dot(p4, vec4<f32>(1.0));
          for (var d = 0u; d < ${D4}u; d++) {
            let b = c * ${D4}u + d;
            var a = fma(vec4<f32>(p4.x), vec4<f32>(Vs[b]), acc[d]);
            a = fma(vec4<f32>(p4.y), vec4<f32>(Vs[b + ${D4}u]), a);
            a = fma(vec4<f32>(p4.z), vec4<f32>(Vs[b + ${2 * D4}u]), a);
            acc[d] = fma(vec4<f32>(p4.w), vec4<f32>(Vs[b + ${3 * D4}u]), a);
          }
        }
      }
    }
    workgroupBarrier();
  }
  if (live) {
    let inv = select(0.0, 1.0 / l_i, l_i > 0.0);
    for (var d = 0u; d < ${D4}u; d++) { o[${oAt}] = vec4<${T}>(acc[d] * inv); }
  }
}
`;
  return kernel({
    name: `flash_attn_${T}_d${D}_br${br}_bc${Bc}${mask ? '' : '_nomask'}${bias ? '_bias' : ''}${tok ? '_tok' : ''}`, code, workgroupSize: [br, 1, 1], fields: tok ? TOK_FIELDS : FIELDS,
    // an unmasked variant has no keyMask binding at all (layout 'auto' would drop an unused one, and a bind group
    // that still passed it would fail validation)
    bindings: [{ name: 'q', kind: 'read' }, { name: 'k', kind: 'read' }, { name: 'v', kind: 'read' }, { name: 'o', kind: 'storage' }, ...(mask ? [{ name: 'keyMask', kind: 'read' }] : []), ...(bias ? [{ name: 'attnBias', kind: 'read' }] : [])],
    variant: { ...(bias ? { precision: T, headDim: D, br, bc: Bc, mask, bias: true } : { precision: T, headDim: D, br, bc: Bc, mask }), ...(tok ? { layout } : {}) },
    dispatch: ({ S, Hq, batch = 1, hasMask = 0 }) => {
      if (hasMask && !mask) throw new Error('flash_attn: this variant was built with mask: false; params with hasMask need a masked variant');
      const g = [Math.ceil(S / br), Hq, batch];
      if (g.some((v) => v > MAX_WG_PER_DIM)) throw new Error(`flash_attn grid [${g}] exceeds 65535 per dimension`);
      return g;
    },
  });
}

/**
 * Uniform values. `scale` defaults to 1/sqrt(D); it is folded with log2(e) for the exp2 softmax. `batch` is not a
 * uniform (the shader reads it from workgroup_id.z) but `dispatch` needs it, so it travels with the params.
 * `tokens` (the 'tokens' layout): { qRow, kvRow, oRow, qOff, kOff, vOff } in elements, each a multiple of 4.
 */
export function flashAttnParams({ S, Skv = S, Hq, Hkv = Hq, headDim, batch = 1, scale = 1 / Math.sqrt(headDim), causal = false, hasMask = false, tokens = null }) {
  if (!(Number.isInteger(Hq) && Hq >= 1)) throw new Error(`Hq ${Hq} must be an integer >= 1`);
  if (!(Number.isInteger(Hkv) && Hkv >= 1)) throw new Error(`Hkv ${Hkv} must be an integer >= 1`);
  if (Hq % Hkv) throw new Error(`Hq ${Hq} must be a multiple of Hkv ${Hkv}`);
  if (causal && Skv < S) throw new Error('causal attention needs Skv >= S');
  if (!(Number.isInteger(batch) && batch >= 1 && batch <= 65535)) throw new Error(`batch ${batch} must be an integer in [1, 65535]`);
  const p = { S, Skv, Hq, Hkv, scaleLog2: scale * Math.LOG2E, causal: causal ? 1 : 0, hasMask: hasMask ? 1 : 0, pad0: 0, batch };
  if (!tokens) return p;
  const t = {};
  for (const n of ['qRow', 'kvRow', 'oRow', 'qOff', 'kOff', 'vOff']) {
    const v = tokens[n];
    if (!(Number.isInteger(v) && v >= 0 && v % 4 === 0)) throw new Error(`tokens.${n} ${v} must be a non-negative multiple of 4`);
    t[n] = v / 4;
  }
  if (tokens.qRow < Hq * headDim || tokens.oRow < Hq * headDim || tokens.kvRow < Hkv * headDim) throw new Error('tokens: a row is narrower than its heads');
  return { ...p, ...t, pad1: 0, pad2: 0 };
}
