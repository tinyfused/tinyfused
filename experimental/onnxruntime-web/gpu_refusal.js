// SPDX-License-Identifier: MIT
// The GPU did not accept or finish work of a TinyFused kernel: a validation
// error, no memory left, a result that could not be read back, or a lost device.
// ORT runs such a session, unless the device is lost. Every other error means
// that the kernel or its result is wrong, and the caller has to see it.
export class GpuRefusal extends Error {
  constructor(cause) {
    super(cause.message, { cause });
    this.name = 'GpuRefusal';
  }
}

// Wait for a promise of the GPU. It rejects only for one of these reasons.
export async function accepted(promise) {
  try {
    return await promise;
  } catch (cause) {
    throw new GpuRefusal(cause);
  }
}
