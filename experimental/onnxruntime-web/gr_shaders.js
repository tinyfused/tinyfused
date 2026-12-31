// SPDX-License-Identifier: MIT
import { point, product, smoothGelu } from './gpu_matrix.js';
import { softmax } from './vg_gpu_shaders.js';

// Each NCHW patch row is 16 pixels or four vec4s. The patch projection
// expects 768 values in channel, row, column order.
export const patches = point(['x'], 1024 * 192, `
  let p = i / 192u;
  let channel = i / 64u % 3u;
  let row = p / 32u * 16u + i / 4u % 16u;
  let col = p % 32u * 4u + i % 4u;
  y[i] = x[(channel * 512u + row) * 128u + col];`, true);

const layout = { tokens: 1024, width: 768, depth: 64 };
export const transpose = point(['x'], 1024 * 768, 'y[i] = x[i % 1024u * 768u + i / 1024u];');
export const scores = product(64, 1024, null, { ...layout, mode: 'scores' });
export const probabilities = softmax(1024);
export const context = product(1024, 64, null, { ...layout, mode: 'context' });

// SigLIP uses PyTorch's tanh approximation, applied to all 3072 channels.
export const gelu = `
@group(0) @binding(0) var<storage,read_write> x:array<vec4f>;
${smoothGelu}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) { x[id.x] = smoothGelu(x[id.x]); }`;

// One token per workgroup, three vec4s per lane. Center the values before
// summing their squares to avoid cancellation on nearly constant tokens.
export const norm = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
var<workgroup> part:array<f32,64>;
fn sum(lane:u32, value:f32) -> f32 {
  part[lane] = value;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lane < s) { part[lane] += part[lane + s]; }
    workgroupBarrier();
  }
  let total = part[0];
  workgroupBarrier();
  return total;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
  let base = g.x * 192u + lane;
  let x0 = x[base];
  let x1 = x[base + 64u];
  let x2 = x[base + 128u];
  let mean = vec4f(sum(lane, dot(x0 + x1 + x2, vec4f(1.))) / 768.);
  let u = x0 - mean;
  let v = x1 - mean;
  let z = x2 - mean;
  let ss = sum(lane, dot(u,u) + dot(v,v) + dot(z,z));
  let inv = inverseSqrt(ss / 768. + 1e-6);
  y[base] = u * inv * w[lane] + b[lane];
  y[base + 64u] = v * inv * w[lane + 64u] + b[lane + 64u];
  y[base + 128u] = z * inv * w[lane + 128u] + b[lane + 128u];
}`;
