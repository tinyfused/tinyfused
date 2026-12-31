// SPDX-License-Identifier: MIT
// SD 1.5 U-Net self attention. A lane owns one query and all 64 lanes
// reuse each K and V tile. Recompute the logits for the three reductions
// to keep the FP32 order without a private 4096-element array per lane.
const LANES = 64;
const TILE_VECTORS = 320;

export function sdAttentionPlan(words, floats) {
  if (words.length !== 12 || floats.length !== 1) return null;
  const [B, Sq, Sk, H, Hkv, Dh] = words;
  if (!Number.isInteger(B) || B < 1 || B > 32 || H !== 8 || Hkv !== H || Sq !== Sk) return null;
  if (!((Sq === 4096 && Dh === 40) || (Sq === 1024 && Dh === 80))) return null;
  if (words.slice(6).some(x => x !== 0) || floats[0][0] !== 11 || floats[0][1] !== 1 / Math.sqrt(Dh)) return null;
  return { op: 'attentionSdTile' + Dh, grid: [Sq / LANES, H, B] };
}

export function sdAttentionSpec(dh) {
  if (dh !== 40 && dh !== 80) throw new RangeError('Expected SD head width 40 or 80');
  const name = `p90_attention_sd_tile${dh}_f32`;
  const width = dh / 4;
  const tile = TILE_VECTORS / width;
  // Emit constant register accesses. Each component of s is the dot
  // product for a distinct key, accumulated along d in the original order.
  const vectors = fn => Array.from({ length: width }, (_, i) => fn(i)).join('\n  ');
  const fmas = fn => Array.from({ length: dh }, (_, d) =>
    fn(d >> 2, 'xyzw'[d % 4].repeat(4), d)).join('\n        ');
  return {
    name, key: name, op: 'attentionSdTile' + dh, entryPoint: 'main',
    lanes: LANES, workgroupBytes: 2 * TILE_VECTORS * 16,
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
  // Keep the original attention bind group, including its dummy bias.
  _ = Bias[0];
  let stride = P.H * ${width}u;
  let base = wg.z * P.Sq * stride + wg.y * ${width}u;
  let qBase = base + (wg.x * ${LANES}u + lane) * stride;
  ${vectors(i => `let q${i} = Q[qBase + ${i}u];`)}
  ${vectors(i => `var out${i} = vec4<f32>();`)}
  var rowMax = -3.402823e38;
  var sumP = 0.0;
  for (var phase = 0u; phase < 3u; phase++) {
    let inv = 1.0 / max(sumP, 1e-20);
    for (var first = 0u; first < P.Sk; first += ${tile}u) {
      let start = base + first * stride;
      // Transpose each 4x4 K block once across the workgroup.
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
      if (phase == 2u) {
        for (var i = lane; i < ${TILE_VECTORS}u; i += ${LANES}u) {
          vals[i] = V[start + (i / ${width}u) * stride + i % ${width}u];
        }
      }
      workgroupBarrier();
      for (var j = 0u; j < ${tile}u; j += 4u) {
        let k = j * ${width}u;
        var s = vec4<f32>();
        ${fmas((i, sw, d) => `s = fma(q${i}.${sw}, keys[k + ${d}u], s);`)}
        s *= P.scale;
        if (phase == 0u) {
          rowMax = max(max(max(max(rowMax, s.x), s.y), s.z), s.w);
        } else {
          let e = exp(clamp(s - vec4<f32>(rowMax), vec4<f32>(-80.0), vec4<f32>(0.0)));
          if (phase == 1u) {
            sumP += e.x;
            sumP += e.y;
            sumP += e.z;
            sumP += e.w;
          } else {
            let p = e * inv;
            let v = j * ${width}u;
            ${fmas((i, sw, d) => `out${i} = fma(p.${sw}, vals[v + ${i + d % 4 * width}u], out${i});`).replaceAll('\n', '\n    ')}
          }
        }
      }
      workgroupBarrier();
    }
  }
  ${vectors(i => `O[qBase + ${i}u] = out${i};`)}
}
`,
  };
}
