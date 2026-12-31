// SPDX-License-Identifier: MIT
import { requested } from './ld_pin.js';
import { matchesDigest } from './onnx.js';

// The split Phonon export folds the zero-noise sampler's two constants.
// The first file is the prompt and the second is the incremental step.
export const generators = [
  [120530688, '636fa83c6805970d49730c44f346a71bf0215ba9b3f08cc183c276b745435085'],
  [110494136, 'b7ae25126d11d9ffac25ae167299de5bb9421d061a6ea7e6bcb20dbb2da7bea2'],
];

// The WebGPU generator leaves its attention cache on the device, so it only
// replaces sessions that request exactly this placement from ORT.
function options() {
  const cache = Array.from({ length: 12 }, (_, i) => ['out' + i, 'gpu-buffer']);
  return {
    executionProviders: ['webgpu'],
    preferredOutputLocation: { z: 'cpu', eos: 'cpu', ...Object.fromEntries(cache) },
  };
}
const resident = requested(options);

export function residentCache(ort, size, wanted) {
  const digest = new Map(generators).get(size);
  if (!digest || ort.env.versions.web !== '1.31.1') return;
  if (!resident(wanted)) return;
  return {
    backend: 'webgpu',
    async compile(bytes, session, backend, env) {
      if (!(await matchesDigest(bytes, digest))) return;
      const { compile } = await import('./ph_gpu.js');
      return compile(bytes, session, backend, env);
    },
  };
}
