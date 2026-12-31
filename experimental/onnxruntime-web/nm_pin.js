// SPDX-License-Identifier: MIT
import { requested } from './ld_pin.js';
import { matchesDigest } from './onnx.js';

const size = 884027434, digest = '28acaa677c18ea9243ab9340fc47b5883dadf39e5344b0ce5741da2ce8817db9';
const load = () => import('./nemotron.js');

export const hostDecoder = { size, digest, load };

// An application that keeps the page and the history on the device copies
// nothing but one token per call. The kernel replaces only such a session.
const resident = requested(() => ({
  executionProviders: ['webgpu'],
  extra: { session: { disable_cpu_ep_fallback: '1' } },
  preferredOutputLocation: { logits: 'cpu', y: 'cpu', row: 'gpu-buffer' },
}));

export function residentDecoder(ort, length, options) {
  if (length !== size || ort.env.versions.web !== '1.31.1' || !resident(options)) return;
  return {
    backend: 'webgpu',
    async compile(bytes, ...context) {
      if (await matchesDigest(bytes, digest)) return (await load()).compile(bytes, ...context);
    },
  };
}
