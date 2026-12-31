// SPDX-License-Identifier: MIT
import { managed } from './gpu_lifetime.js';
import { snapshot } from './surya.js';
import { graph } from './gpu_graph.js';

const rows = 65792, width = 512, split = rows / 2;

// The FP32 matrix exceeds a 128 MiB binding by 512 KiB. Each half fits
// separately and the split falls between workgroups, so all lanes agree
// on which buffer to read. Four rows share a workgroup, 32 lanes per row.
const shader = `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w1: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;
var<workgroup> partial: array<f32, 128>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) id: vec3<u32>) {
  let row = group.x * 4u + id.y;
  let base = (row % ${split}u) * ${width / 4}u;
  var acc = 0.0;
  for (var k = id.x; k < ${width / 4}u; k += 32u) {
    if (row < ${split}u) {
      acc += dot(x[k], w0[base + k]);
    } else {
      acc += dot(x[k], w1[base + k]);
    }
  }
  let i = id.y * 32u + id.x;
  partial[i] = acc;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (id.x < s) { partial[i] += partial[i + s]; }
    workgroupBarrier();
  }
  if (id.x == 0u) { logits[row] = partial[i]; }
}`;

function build(weights, { allocate, dispatch }) {
  const input = allocate(width), output = allocate(rows);
  const a = weights.subarray(0, split * width), b = weights.subarray(split * width);
  dispatch(shader, [input, a, b, output], rows / 4, 1);
  return { input, output };
}

export async function project(weights, device) {
  if (!(weights instanceof Float32Array) || weights.length !== rows * width)
    throw new Error('Surya weights must be Float32Array[65792,512]');

  const plan = await managed(device, () => graph(device, ctx => build(weights, ctx)));
  return {
    async predict(data) {
      const out = await plan.predict(snapshot(data));
      if (!out.every(Number.isFinite)) throw new Error('Surya projection returned non-finite logits');
      return out;
    },
    dispose: plan.dispose,
  };
}
