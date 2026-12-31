// SPDX-License-Identifier: MIT
import { ACTIVATIONS } from '../common.mjs';

// The fixed multimask export discards mask 0 and the object score. Hidden
// token rows are [object, IoU, mask0, mask1, mask2, mask3, point, pad].
const HEADS = ['iou_prediction_head', ...[1, 2, 3].map(i => 'output_hypernetworks_mlps.' + i)];

function parameters(pair, name, width, count) {
  const values = pair('mask_decoder.' + name);
  const valid = (v, size) => v instanceof Float32Array && v.length === size && v.every(Number.isFinite);
  if (!Array.isArray(values) || values.length !== 2 ||
      !valid(values[0], count * width) || !valid(values[1], count)) {
    throw Error('Invalid SAM 2.1 mask parameters for ' + name);
  }
  return values;
}

// Four independent MLPs share a dispatch per layer. Store each [N,256]
// source as [256,N] for contiguous loads across output lanes. The last
// IoU projection has four outputs. Zero pad its private row to 32 channels.
function heads(g, pair, queries) {
  function project(x, layer, n) {
    const w = new Float32Array(4 * 256 * n);
    const bias = new Float32Array(4 * n);
    const last = layer === 'proj_out';
    for (const [h, prefix] of HEADS.entries()) {
      const count = last && h === 0 ? 4 : n;
      const [weight, b] = parameters(pair, prefix + '.' + layer, 256, count);
      bias.set(b, h * n);
      for (let j = 0; j < count; j++) for (let k = 0; k < 256; k++) {
        w[(h * 256 + k) * n + j] = weight[j * 256 + k];
      }
    }
    const y = g.alloc(4 * n);
    const row = layer === 'proj_in' ? 'select(h + 2u, 1u, h == 0u)' : 'h';
    g.point([x, g.alloc(w.length, w), g.alloc(bias.length, bias), y], 4 * n, `
      let h = i / ${n}u;
      let r = ${row};
      let col = i % ${n}u;
      var acc = 0.0;
      for (var k = 0u; k < 256u; k++) {
        acc += a[r * 256u + k] * b[(h * 256u + k) * ${n}u + col];
      }
      let z = acc + c[i];
      ${last ? 'if (h == 0u) { d[i] = 1.0 / (1.0 + exp(-z)); } else { d[i] = z; }'
            : 'd[i] = max(z, 0.0);'}`);
    return y;
  }
  const first = project(queries, 'proj_in', 256);
  const hidden = project(first, 'layers.0', 256);
  return project(hidden, 'proj_out', 32);
}

// Stride and kernel size are both two with no padding or overlap. Each
// parent pixel produces four children. Map HF [in,out,dy,dx] to the linear
// layer's [dy,dx,out,in], then gather the child in the next shader.
function upscale(g, pair, x, level, rows, k, n) {
  const [weight, bias] = parameters(pair, 'upscale_conv' + level, k * 4, n);
  const w = new Float32Array(weight.length);
  const b = new Float32Array(n * 4);
  for (let tap = 0; tap < 4; tap++) {
    b.set(bias, tap * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < k; i++) {
      w[(tap * n + j) * k + i] = weight[(i * n + j) * 4 + tap];
    }
  }
  return g.linear(x, w, b, rows, k, n * 4);
}

function normalize(g, pair, x, s1) {
  const [gamma, beta] = parameters(pair, 'upscale_layer_norm', 1, 64);
  const y = g.alloc(128 * 128 * 64);
  // One 32-lane subgroup owns a full pixel. Normalize the sum with the
  // NCHW skip, then emit contiguous HWC rows for the second projection.
  g.shader(`enable subgroups;
    ${ACTIVATIONS}
    @group(0) @binding(0) var<storage, read> x: array<f32>;
    @group(0) @binding(1) var<storage, read> s: array<f32>;
    @group(0) @binding(2) var<storage, read> w: array<f32>;
    @group(0) @binding(3) var<storage, read> b: array<f32>;
    @group(0) @binding(4) var<storage, read_write> y: array<f32>;
    @compute @workgroup_size(32)
    fn main(@builtin(subgroup_invocation_id) l: u32, @builtin(workgroup_id) p: vec3u) {
      let i = p.y * 128u + p.x;
      let cell = (p.y / 2u) * 64u + p.x / 2u;
      let tap = (p.y % 2u) * 2u + p.x % 2u;
      let base = (cell * 4u + tap) * 64u + l;
      let u = x[base] + s[l * 16384u + i];
      let v = x[base + 32u] + s[(l + 32u) * 16384u + i];
      let mean = subgroupAdd(u + v) / 64.0;
      let du = u - mean;
      let dv = v - mean;
      let inv = inverseSqrt(subgroupAdd(du * du + dv * dv) / 64.0 + 1e-6);
      y[i * 64u + l] = tf_gelu(du * inv * w[l] + b[l]);
      y[i * 64u + l + 32u] = tf_gelu(dv * inv * w[l + 32u] + b[l + 32u]);
    }`, [x, s1, g.alloc(64, gamma), g.alloc(64, beta), y], [128, 128, 1]);
  return y;
}

/** Fixed SAM 2.1 Hiera Tiny export, B=1, multimask_output=true. */
export function sam21Masks(g, pair, {queries, keys}, features) {
  const sizes = [32 * 65536, 64 * 16384, 256 * 4096];
  if (g?.gpu !== true || !Array.isArray(features) || features.length !== 3 ||
      !sizes.every((n, i) => features[i]?.size === n * 4) ||
      queries?.size !== 8 * 256 * 4 || keys?.size !== 4096 * 256 * 4 ||
      new Set([queries, keys, ...features]).size !== 5) {
    throw Error('Invalid SAM 2.1 mask inputs');
  }
  const [s0, s1] = features;
  const vectors = heads(g, pair, queries);
  const first = upscale(g, pair, keys, 1, 4096, 256, 64);
  const second = upscale(g, pair, normalize(g, pair, first, s1), 2, 16384, 64, 32);
  const result = g.alloc(196611);
  // Reuse each activated channel across all three masks and avoid a
  // 32x256x256 intermediate. Only IoU scores pass through the sigmoid.
  g.point([second, s0, vectors, result], 65536, `
    let x = i % 256u;
    let y = i / 256u;
    let cell = (y / 2u) * 128u + x / 2u;
    let tap = (y % 2u) * 2u + x % 2u;
    var logits = vec3f();
    for (var j = 0u; j < 32u; j++) {
      let z = a[(cell * 4u + tap) * 32u + j] + b[j * 65536u + i];
      logits += tf_gelu(z) * vec3f(c[32u + j], c[64u + j], c[96u + j]);
    }
    if (i < 3u) { d[i] = c[i + 1u]; }
    d[3u + i] = logits.x;
    d[65539u + i] = logits.y;
    d[131075u + i] = logits.z;`, undefined, ACTIVATIONS);
  return result;
}
