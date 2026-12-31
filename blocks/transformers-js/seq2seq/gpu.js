// SPDX-License-Identifier: MIT
import { ownDevice } from '../tf_status.js';
async function compile(device, kernels, label) {
  const entries = await Promise.all(
    Object.entries(kernels).map(async ([name, { code }]) => {
      const module = device.createShaderModule({ code, label: label + ' ' + name });
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      return [name, pipeline];
    }),
  );
  return Object.fromEntries(entries);
}

function buffer(device, size, usage, data) {
  const b = device.createBuffer({ size, usage, mappedAtCreation: !!data });
  if (data) {
    try {
      new Uint8Array(b.getMappedRange()).set(
        new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength),
      );
      b.unmap();
    } catch (error) {
      b.destroy();
      throw error;
    }
  }
  return b;
}

function operations(kernels, device, pipelines, weight, temp, encoder) {
  const usage = GPUBufferUsage;
  const alloc = (size) => temp(size, usage.STORAGE | usage.COPY_SRC | usage.COPY_DST);
  const input = (data) => temp(data.byteLength, usage.STORAGE, data);
  function dispatch(name, args, groups) {
    const p = pipelines[name];
    const entries = args.map((b, binding) => ({ binding, resource: { buffer: b } }));
    const group = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries });
    const pass = encoder.beginComputePass();
    pass.setPipeline(p);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...groups);
    pass.end();
  }
  function dense(name, params, args) {
    const kernel = kernels[name];
    const data = kernel.pack(params);
    dispatch(name, [temp(data.byteLength, usage.UNIFORM, data), ...args], kernel.dispatch(params));
  }
  function point(name, x, ...params) {
    const out = alloc(x.size);
    dispatch(name, [x, ...params, out], [x.size / 256]);
    return out;
  }
  return { input, weight, alloc, point, dense, dispatch, encoder, device };
}

function collect(temp, encoder, results) {
  const size = Object.values(results).reduce((sum, b) => sum + b.size, 0);
  const staging = temp(size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  let offset = 0;
  const slices = Object.entries(results).map(([name, b]) => {
    encoder.copyBufferToBuffer(b, 0, staging, offset, b.size);
    offset += b.size;
    return [name, offset - b.size, b.size / 4];
  });
  return async () => {
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = staging.getMappedRange();
    const arrays = slices.map(([name, start, n]) => [name, new Float32Array(bytes, start, n).slice()]);
    staging.unmap();
    return Object.fromEntries(arrays);
  };
}

function submit(device, encode) {
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  const scopes = [];
  let read;
  try {
    const encoder = device.createCommandEncoder();
    read = encode(encoder);
    device.queue.submit([encoder.finish()]);
  } finally {
    scopes.push(device.popErrorScope(), device.popErrorScope());
  }
  return Promise.all(scopes).then((errors) => {
    for (const error of errors) if (error) throw Error(error.message);
    return read();
  });
}

export function engine(device, pipelines, kernels, customize) {
  const constants = new WeakMap();
  let uploading;
  return {
    device,
    async run(build) {
      // Only a cold call owns the upload. A failed owner releases waiters
      // so they can retry without reusing unvalidated GPU buffers.
      while (uploading) await uploading;
      const resources = [];
      // An allocation can fail asynchronously. Publish only validated weights.
      const pending = new Map();
      let owner;
      function weight(w) {
        if (constants.has(w)) return constants.get(w);
        if (!pending.has(w)) pending.set(w, buffer(device, w.byteLength, GPUBufferUsage.STORAGE, w));
        return pending.get(w);
      }
      function temp(...args) {
        const b = buffer(device, ...args);
        resources.push(b);
        return b;
      }
      try {
        const completion = submit(device, (encoder) => {
          const ops = operations(kernels, device, pipelines, weight, temp, encoder);
          return collect(temp, encoder, build(customize(ops)));
        });
        if (pending.size) {
          owner = completion.then(
            () => {},
            () => {},
          );
          uploading = owner;
        }
        const result = await completion;
        for (const [w, b] of pending) constants.set(w, b);
        pending.clear();
        return result;
      } finally {
        if (owner === uploading) uploading = undefined;
        for (const b of pending.values()) b.destroy();
        for (const b of resources) b.destroy();
      }
    },
    dispose: () => device.destroy(),
  };
}
export async function createGpu(label, kernels, customize) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw Error('No GPU adapter for ' + label);
  return ownDevice(adapter, {}, async (device) =>
    engine(device, await compile(device, kernels, label), kernels, customize),
  );
}
