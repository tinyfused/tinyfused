// SPDX-License-Identifier: MIT
// WebGPU throws nothing when it refuses a dispatch or a binding, or when memory runs out: the buffers keep zeros or an
// earlier result, and the readback succeeds. gpuWork() makes that readback reject, so the caller can replay the call.
// The `uncapturederror` event cannot do this: it may arrive after the readback, and it does not say whose work failed.

const ends = new WeakMap(); // device -> { ended: Promise<GpuWorkError>, end(error) }

export class GpuWorkError extends Error {
  name = 'GpuWorkError';
}

function endOf(device) {
  if (!ends.has(device)) {
    const entry = {};
    entry.ended = new Promise((resolve) => { entry.end = resolve; });
    ends.set(device, entry);
  }
  return ends.get(device);
}

/** Resolves when our work on `device` cannot go on: the device was lost, or a gpuWork() on it failed. */
export const deviceEnd = (device) => Promise.race([device.lost, endOf(device).ended]);

/**
 * The reason a status gives for what deviceEnd() resolved to. A refused call ends every engine on the device, and an
 * engine cannot tell whose call it was, so the text is true for all of them. The refused call itself throws the error.
 */
export function lostReason(info) {
  if (info instanceof GpuWorkError) return `${info.message.trimEnd()} (WebGPU refused a call of this engine, or of another one on the same GPUDevice)`;
  const message = info?.message ? ': ' + String(info.message).slice(0, 160) : '';
  return `GPU device lost (${info?.reason || 'unknown'}${message})`;
}

/**
 * The GPU work of one call. Each scope opens and closes around our own synchronous commands, so this is safe on a
 * device that a page or another engine shares, and calls that overlap never see each other's errors.
 */
export function gpuWork(device) {
  let checks = Promise.resolve(null); // the first error of all commands so far

  function run(commands) {
    device.pushErrorScope('validation');
    try {
      return commands();
    } finally {
      // a lost device may reject here; its readbacks reject by themselves
      const scope = device.popErrorScope().catch(() => null);
      checks = Promise.all([checks, scope]).then(([first, error]) => first ?? error);
    }
  }

  function assertValid(error) {
    if (!error) return;
    const failure = new GpuWorkError(`GPU error: ${error.message}`);
    endOf(device).end(failure);
    throw failure;
  }

  return {
    run,
    /** `encode` returns the command buffers. It runs inside the scope, because finish() reports its errors too. */
    submit: (encode) => run(() => device.queue.submit(encode())),
    /** Maps `buffer` for reading once everything submitted so far proved valid. */
    async read(buffer, ...range) {
      const mapping = buffer.mapAsync(GPUMapMode.READ, ...range);
      const [error, mapped] = await Promise.all([checks, mapping.then(() => true, () => false)]);
      if (error && mapped) buffer.unmap(); // a mapped buffer would break the next call
      assertValid(error);
      return mapping;
    },
    /** Rejects if anything submitted so far was refused. For work whose result stays on the device. */
    async valid() {
      assertValid(await checks);
    },
  };
}

/** device.createBindGroup() that rejects a storage buffer over the device's limit with its size, by name. */
export function bindGroup(device, name, descriptor) {
  const max = device.limits.maxStorageBufferBindingSize;
  for (const { resource: { buffer, offset = 0, size } } of descriptor.entries) {
    const bytes = size ?? buffer.size - offset;
    if (bytes > max && buffer.usage & GPUBufferUsage.STORAGE) {
      throw new GpuWorkError(`${name}: a storage buffer of ${bytes} bytes exceeds this GPU device's limit of ${max} bytes`);
    }
  }
  return device.createBindGroup(descriptor);
}
