// SPDX-License-Identifier: MIT
import { checked, readBack } from './gpu.js';

async function download(device, buffer) {
  const copy = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    await checked(device, () => {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, copy, 0, buffer.size);
      device.queue.submit([encoder.finish()]);
    });
    return await readBack(copy);
  } finally {
    copy.destroy();
  }
}

// A result that stays on the device. Disposing the tensor frees its buffer.
export function resident(Tensor, device, buffer, dims) {
  return Tensor.fromGpuBuffer(buffer, {
    dataType: 'float32',
    dims,
    download: () => download(device, buffer),
    dispose: () => buffer.destroy(),
  });
}
