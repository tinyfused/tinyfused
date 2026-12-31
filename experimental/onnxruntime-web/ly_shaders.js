// SPDX-License-Identifier: MIT
import { point, product } from './gpu_matrix.js';
import { softmax } from './vg_gpu_shaders.js';

// Rotate Q and K within each 64-wide head. Q and V keep interleaved
// tokens, while K is transposed to [head, channel, token] for Q @ K.
export const rotary = `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> cs:array<f32>;
@group(0) @binding(2) var<storage,read> sn:array<f32>;
@group(0) @binding(3) var<storage,read_write> q:array<f32>;
@group(0) @binding(4) var<storage,read_write> k:array<f32>;
@group(0) @binding(5) var<storage,read_write> v:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
  let base = g.x * 3072u + g.y * 64u;
  let src = base + lane;
  let dst = g.x * 1024u + g.y * 64u + lane;
  let pos = g.x * 64u + lane;
  let other = base + (lane ^ 32u);
  let pair = vec2f(x[other], x[other + 1024u]);
  let z = vec2f(x[src], x[src + 1024u]) * cs[pos] + select(-pair, pair, lane >= 32u) * sn[pos];
  q[dst] = z.x;
  k[(g.y * 64u + lane) * 128u + g.x] = z.y;
  v[dst] = x[src + 2048u];
}`;

const layout = { tokens: 128, width: 1024, depth: 64 };
export const scores = product(64, 128, null, { ...layout, mode: 'scores' });
export const probabilities = softmax(128);
export const context = product(128, 64, null, { ...layout, mode: 'context' });

export const mask = `
@group(0) @binding(0) var<storage,read_write> scores:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let row = i32(id.x / 128u % 128u);
  let col = i32(id.x % 128u);
  if (abs(row - col) > 64) { scores[id.x] = -1e30; }
}`;

export const geglu = point(['x'], 128 * 2624, `
  let j = i / 2624u * 5248u + i % 2624u;
  y[i] = gelu(x[j]) * x[j + 2624u];`);
