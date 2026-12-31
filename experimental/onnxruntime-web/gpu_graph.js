// SPDX-License-Identifier: MIT
import { bind, checked, readBack } from './gpu.js';

function commands(device, allocate, steps) {
  const programs = new Map();
  function constant(data) {
    if (!(data instanceof Float32Array)) return data;
    const handle = allocate(data.length);
    device.queue.writeBuffer(handle, 0, data);
    return handle;
  }
  function dispatch(code, args, x, y, z = 1) {
    if (!programs.has(code)) {
      const module = device.createShaderModule({ code });
      programs.set(
        code,
        device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } }),
      );
    }
    const program = programs.get(code);
    const buffers = args.map(constant);
    // A string names a buffer that each prediction supplies itself.
    const late = buffers.some((b) => typeof b === 'string');
    steps.push({ program, x, y, z, ...(late ? { buffers } : { group: bind(device, program, buffers) }) });
  }
  return { allocate, constant, dispatch };
}

export function encode(device, encoder, steps, named) {
  const pass = encoder.beginComputePass();
  for (const { program, buffers, group, x, y, z } of steps) {
    pass.setPipeline(program);
    pass.setBindGroup(0, buffers ? bind(device, program, buffers.map((b) => named[b] ?? b)) : group);
    pass.dispatchWorkgroups(x, y, z);
  }
  pass.end();
}

function submit(device, { input, output, steps }, data, readback) {
  device.queue.writeBuffer(input, 0, data);
  const encoder = device.createCommandEncoder();
  encode(device, encoder, steps);
  encoder.copyBufferToBuffer(output, 0, readback, 0, output.size);
  device.queue.submit([encoder.finish()]);
}

// Upload, execute, and copy together before the first await. Concurrent
// predictions share scratch buffers but each owns its result until mapped.
async function predict(device, graph, data) {
  let readback;
  try {
    await checked(device, () => {
      readback = device.createBuffer({
        size: graph.output.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      submit(device, graph, data, readback);
    });
    return await readBack(readback);
  } finally {
    readback?.destroy();
  }
}

// Compile the steps once. The caller owns all buffers until dispose().
export async function compiled(device, build) {
  const buffers = [],
    steps = [];
  function allocate(count) {
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const handle = device.createBuffer({ size: count * 4, usage });
    buffers.push(handle);
    return handle;
  }
  function dispose() {
    for (const handle of buffers) handle.destroy();
    buffers.length = steps.length = 0;
  }
  try {
    const context = commands(device, allocate, steps);
    const io = await checked(device, () => build(context));
    return { ...io, steps, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}

export async function graph(device, build) {
  const { dispose, ...plan } = await compiled(device, build);
  return { predict: (data) => predict(device, plan, data), dispose };
}
