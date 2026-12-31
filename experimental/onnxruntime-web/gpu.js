// SPDX-License-Identifier: MIT
import { GpuRefusal, accepted } from './gpu_refusal.js';

// Traverse trees in parallel, then accumulate in ONNX tree order.
const shader = `
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> nodes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
var<workgroup> partial: array<f32, 128>;

fn key(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits >> 31u) != 0u);
}

@compute @workgroup_size(32)
fn predict(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
  let row = group.x;
  for (var t = lane; t < 128u; t += 32u) {
    var path = 1u;
    for (var depth = 0u; depth < 6u; depth++) {
      let node = nodes[t * 64u + path];
      let bits = x[row * 32u + (node.x & 31u)];
      let missing = (bits & 0x7fffffffu) > 0x7f800000u;
      let right = select(u32(key(bits) > key(node.y)), node.x >> 5u, missing);
      path = 2u * path + right;
    }
    partial[t] = bitcast<f32>(nodes[t * 64u + path - 64u].z);
  }
  workgroupBarrier();
  if (lane == 0u) {
    var sum = 0.0;
    for (var t = 0u; t < 128u; t++) { sum += partial[t]; }
    scores[row] = sum + bitcast<f32>(nodes[8192].x);
  }
}`;

const pipelines = new WeakMap();

function pipeline(device) {
  if (!pipelines.has(device)) {
    const module = device.createShaderModule({ code: shader });
    const compute = { module, entryPoint: 'predict' };
    const pending = accepted(device.createComputePipelineAsync({ layout: 'auto', compute }));
    pipelines.set(device, pending);
    // A later session tries again instead of inheriting this failure.
    pending.catch(() => pipelines.delete(device));
  }
  return pipelines.get(device);
}

export function bind(device, program, buffers) {
  const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
  return device.createBindGroup({ layout: program.getBindGroupLayout(0), entries });
}

// Pop synchronously so concurrent sessions never see another call's scope.
export async function checked(device, submit) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  try {
    return submit();
  } finally {
    const [validation, memory] = await accepted(Promise.all([device.popErrorScope(), device.popErrorScope()]));
    const error = validation ?? memory;
    if (error) throw new GpuRefusal(error);
  }
}

// Read the FP32 values of a buffer after the submission that fills it.
export async function readBack(buffer) {
  await accepted(buffer.mapAsync(GPUMapMode.READ));
  return new Float32Array(buffer.getMappedRange()).slice();
}

async function predict(device, program, weights, data) {
  const rows = data.length / 32;
  const size = rows * 4;
  const buffers = [];
  function allocate(bytes, usage) {
    const buffer = device.createBuffer({ size: bytes, usage });
    buffers.push(buffer);
    return buffer;
  }
  try {
    const readback = await checked(device, () => {
      const input = allocate(data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const output = allocate(size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const readback = allocate(size, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(input, 0, data);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(program);
      pass.setBindGroup(0, bind(device, program, [input, weights, output]));
      pass.dispatchWorkgroups(rows);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, size);
      device.queue.submit([encoder.finish()]);
      return readback;
    });
    return await readBack(readback);
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

export async function compile({ nodes, bias }, device) {
  const program = await pipeline(device);
  let weights;
  try {
    await checked(device, () => {
      weights = device.createBuffer({
        size: nodes.byteLength + 16,
        usage: GPUBufferUsage.STORAGE,
        mappedAtCreation: true,
      });
      const bytes = weights.getMappedRange();
      new Uint32Array(bytes).set(nodes);
      new Float32Array(bytes, nodes.byteLength)[0] = bias;
      weights.unmap();
    });
  } catch (error) {
    weights?.destroy();
    throw error;
  }
  return {
    predict: (data) => predict(device, program, weights, data),
    dispose: () => weights.destroy(),
  };
}
