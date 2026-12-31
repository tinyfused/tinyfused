// SPDX-License-Identifier: MIT
// SD 1.5 U-Net cross attention. Each lane owns one query and its 77 scores.
// The same workgroup storage holds transposed K and then token-major V.
const LANES = 64;
const KEYS_PER_TILE = 20;

export function sdCrossPlan(words, floats) {
  if (words.length !== 12 || floats.length !== 1) return null;
  const [B, Sq, Sk, H, Hkv, Dh] = words;
  if (!Number.isInteger(B) || B < 1 || B > 32 || H !== 8 || Hkv !== H || Sk !== 77) return null;
  if (!((Sq === 4096 && Dh === 40) || (Sq === 1024 && Dh === 80) ||
      ((Sq === 256 || Sq === 64) && Dh === 160))) return null;
  if (words.slice(6).some(x => x !== 0) || floats[0]?.[0] !== 11 || floats[0][1] !== 1 / Math.sqrt(Dh)) return null;
  return { op:'attentionSdCross' + Dh, grid:[Sq / LANES, H, B] };
}

export function sdCrossSpec(dh) {
  if (![40, 80, 160].includes(dh)) throw new RangeError('Expected SD head width 40, 80 or 160');
  const name = `p90_attention_sd_cross${dh}_f32`;
  const width = dh / 4;
  const vectors = KEYS_PER_TILE * width;
  const each = (count, fn) => Array.from({length:count}, (_, i) => fn(i)).join('\n');
  const component = d => 'xyzw'[d % 4].repeat(4);
  const pv = j => each(width, i =>
    `        out${i} = fma(p.${component(j)}, tile[v + ${i + j * width}u], out${i});`);
  return {
    name, key:name, op:'attentionSdCross' + dh, entryPoint:'main',
    lanes:LANES, workgroupBytes:vectors * 16,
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
var<workgroup> tile: array<vec4<f32>, ${vectors}>;

@compute @workgroup_size(${LANES}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  _ = Bias[0];
  let stride = P.H * ${width}u;
  let base = wg.z * P.Sk * stride + wg.y * ${width}u;
  let qBase = wg.z * P.Sq * stride + wg.y * ${width}u + (wg.x * ${LANES}u + lane) * stride;
${each(width, i => `  let q${i} = Q[qBase + ${i}u];`)}
  var scores: array<vec4<f32>, 20>;
  var rowMax = -3.402823e38;
  for (var first = 0u; first < 77u; first += ${KEYS_PER_TILE}u) {
    for (var i = lane; i < ${vectors / 4}u; i += ${LANES}u) {
      let key = first + (i / ${width}u) * 4u;
      let off = base + key * stride + i % ${width}u;
      let a = K[off];
      // Only x is live in the final group. Replicate key 76 so padding
      // cannot change the maximum, even for an all-negative score row.
      var b = a;
      var c = a;
      var d = a;
      if (key < 76u) {
        b = K[off + stride];
        c = K[off + 2u * stride];
        d = K[off + 3u * stride];
      }
      tile[4u * i] = vec4<f32>(a.x, b.x, c.x, d.x);
      tile[4u * i + 1u] = vec4<f32>(a.y, b.y, c.y, d.y);
      tile[4u * i + 2u] = vec4<f32>(a.z, b.z, c.z, d.z);
      tile[4u * i + 3u] = vec4<f32>(a.w, b.w, c.w, d.w);
    }
    workgroupBarrier();
    for (var j = first; j < first + ${KEYS_PER_TILE}u; j += 4u) {
      let k = (j - first) * ${width}u;
      var s = vec4<f32>();
${each(dh, d => `      s = fma(q${d >> 2}.${component(d)}, tile[k + ${d}u], s);`)}
      s *= P.scale;
      scores[j / 4u] = s;
      rowMax = max(max(max(max(rowMax, s.x), s.y), s.z), s.w);
    }
    workgroupBarrier();
  }
  var sumP = 0.0;
  for (var i = 0u; i < 20u; i++) {
    let e = exp(clamp(scores[i] - vec4<f32>(rowMax), vec4<f32>(-80.0), vec4<f32>(0.0)));
    scores[i] = e;
    sumP += e.x;
    if (i < 19u) {
      sumP += e.y;
      sumP += e.z;
      sumP += e.w;
    }
  }
  let inv = 1.0 / max(sumP, 1e-20);
${each(width, i => `  var out${i} = vec4<f32>();`)}
  for (var first = 0u; first < 77u; first += ${KEYS_PER_TILE}u) {
    for (var i = lane; i < ${vectors}u; i += ${LANES}u) {
      let row = first + i / ${width}u;
      if (row < 77u) { tile[i] = V[base + row * stride + i % ${width}u]; }
    }
    workgroupBarrier();
    for (var j = first; j < first + ${KEYS_PER_TILE}u; j += 4u) {
      let v = (j - first) * ${width}u;
      let p = scores[j / 4u] * inv;
${pv(0)}
      if (j < 76u) {
${pv(1)}
${pv(2)}
${pv(3)}
      }
    }
    workgroupBarrier();
  }
${each(width, i => `  O[qBase + ${i}u] = out${i};`)}
}
`,
  };
}
