// SPDX-License-Identifier: MIT
// Token-major SD 1.5 self-attention. One query per lane, eight keys per
// online update. QK keeps ascending FP32 FMA order. Rescaling unnormalised
// PV and applying the reciprocal at the end can change FP32 rounding.
const LANES = 64;
const TILE_VECTORS = 320;
const HEAD = new Map([[4096,40], [1024,80], [256,160], [64,160]]);

export function sdOnlinePlan(words, floats) {
  if (words.length !== 12 || floats.length !== 1 || floats[0]?.length !== 2) return null;
  const [B, Sq, Sk, H, Hkv, Dh] = words;
  if (!Number.isInteger(B) || B < 1 || B > 32 || H !== 8 || Hkv !== H || Sq !== Sk) return null;
  if (!HEAD.has(Sq) || HEAD.get(Sq) !== Dh || words.slice(6).some(x => x !== 0)) return null;
  if (floats[0][0] !== 11 || floats[0][1] !== 1 / Math.sqrt(Dh)) return null;
  return { op:'attentionSdOnline'+Dh, grid:[Sq / LANES,H,B] };
}

const lines = (n, fn) => Array.from({length:n}, (_, i) => fn(i)).join('\n');
const swizzle = i => 'xyzw'[i % 4].repeat(4);

export function sdOnlineSpec(dh) {
  if (![...HEAD.values()].includes(dh)) throw new RangeError('Expected SD head width 40, 80 or 160');
  const name = `p90_attention_sd_online${dh}_f32`;
  const width = dh / 4;
  const tile = TILE_VECTORS / width;
  // Constant register indices, two independent chains across the same query.
  const scores = lines(dh, d => lines(2, g =>
    `      s${g} = fma(q${d >> 2}.${swizzle(d)}, keys[k + ${g * dh + d}u], s${g});`));
  const values = lines(width, i => lines(8, j =>
    `      out${i} = fma(p${j >> 2}.${swizzle(j)}, vals[k + ${j * width + i}u], out${i});`));
  return {
    name, key:name, op:'attentionSdOnline'+dh, entryPoint:'main',
    lanes:LANES, workgroupBytes:2 * TILE_VECTORS * 16,
    code: `
struct Params {
  B: u32, Sq: u32, Sk: u32, H: u32,
  Hkv: u32, Dh: u32, causal: u32, hasBias: u32,
  biasBatchStride: u32, pad0: u32, pad1: u32, scale: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<vec4<f32>>;

var<workgroup> keys: array<vec4<f32>, ${TILE_VECTORS}>;
var<workgroup> vals: array<vec4<f32>, ${TILE_VECTORS}>;

@compute @workgroup_size(${LANES}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  _ = Bias[0];
  let stride = P.H * ${width}u;
  let base = wg.z * P.Sq * stride + wg.y * ${width}u;
  let qBase = base + (wg.x * ${LANES}u + lane) * stride;
${lines(width, i => `  let q${i} = Q[qBase + ${i}u];`)}
${lines(width, i => `  var out${i} = vec4<f32>();`)}
  var rowMax = -3.402823e38;
  var sumP = 0.0;
  for (var first = 0u; first < P.Sk; first += ${tile}u) {
    let start = base + first * stride;
    // Each lane transposes a 4x4 patch of keys for all queries in the group.
    for (var i = lane; i < ${TILE_VECTORS / 4}u; i += ${LANES}u) {
      let off = start + (i / ${width}u) * 4u * stride + i % ${width}u;
      let a = K[off];
      let b = K[off + stride];
      let c = K[off + 2u * stride];
      let d = K[off + 3u * stride];
      keys[4u * i] = vec4<f32>(a.x, b.x, c.x, d.x);
      keys[4u * i + 1u] = vec4<f32>(a.y, b.y, c.y, d.y);
      keys[4u * i + 2u] = vec4<f32>(a.z, b.z, c.z, d.z);
      keys[4u * i + 3u] = vec4<f32>(a.w, b.w, c.w, d.w);
    }
    for (var i = lane; i < ${TILE_VECTORS}u; i += ${LANES}u) {
      vals[i] = V[start + (i / ${width}u) * stride + i % ${width}u];
    }
    workgroupBarrier();
    for (var k = 0u; k < ${TILE_VECTORS}u; k += ${8 * width}u) {
      var s0 = vec4<f32>();
      var s1 = vec4<f32>();
${scores}
      s0 *= P.scale;
      s1 *= P.scale;
      let m = max(s0, s1);
      let nextMax = max(max(m.x, m.y), max(m.z, m.w));
      if (nextMax > rowMax) {
        let alpha = exp(clamp(rowMax - nextMax, -80.0, 0.0));
        sumP *= alpha;
${lines(width, i => `        out${i} *= vec4<f32>(alpha);`)}
        rowMax = nextMax;
      }
      let p0 = exp(clamp(s0 - vec4<f32>(rowMax), vec4<f32>(-80.0), vec4<f32>(0.0)));
      let p1 = exp(clamp(s1 - vec4<f32>(rowMax), vec4<f32>(-80.0), vec4<f32>(0.0)));
${lines(8, j => `      sumP += p${j >> 2}.${'xyzw'[j % 4]};`)}
${values}
    }
    workgroupBarrier();
  }
  let inv = vec4<f32>(1.0 / max(sumP, 1e-20));
${lines(width, i => `  O[qBase + ${i}u] = out${i} * inv;`)}
}
`,
  };
}
