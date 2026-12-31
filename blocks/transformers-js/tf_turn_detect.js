// SPDX-License-Identifier: MIT
import { GpuPlan } from './v02_turn_gpu.js';
import { createWasmPlan } from './v02_turn_wasm.js';

export async function fetchPlan(url, fetcher = globalThis.fetch) {
  const binaryUrl = new URL(url, globalThis.location?.href);
  const manifestUrl = new URL(binaryUrl);
  manifestUrl.pathname += '.json';
  const [binary, manifest] = await Promise.all([fetcher(binaryUrl), fetcher(manifestUrl)]);
  if (!binary.ok || !manifest.ok) throw new Error(`Could not load pack ${binaryUrl}`);
  const [buffer, description] = await Promise.all([binary.arrayBuffer(), manifest.json()]);
  return { manifest: description, weights: new Uint8Array(buffer) };
}

export async function createTurnDetector({ manifest, weights, device, precision, forceScalar }) {
  if (manifest.engine !== 'turn_detect' || manifest.output_count !== 1) {
    throw new TypeError('Expected an end-of-turn probability pack');
  }
  const inputShape = manifest.input_shape?.slice();
  const plan = device ? await GpuPlan.create(device, manifest, weights, { precision })
    : createWasmPlan(manifest, weights, { forceScalar });
  return Object.freeze({
    path: device ? `webgpu-${plan.precision}` : plan.path,
    inputShape: Object.freeze(inputShape),
    async score(input) { return (await plan.forward(input))[0]; },
    destroy() { plan.destroy(); },
    dispose() { plan.destroy(); },
  });
}
