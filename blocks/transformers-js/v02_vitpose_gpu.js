// SPDX-License-Identifier: MIT
import { GpuPlan } from './v02_turn_gpu.js';

export function createVitPoseGpu(device, manifest, weights, options) {
  if (manifest.engine !== 'vitpose') throw new TypeError('Expected a ViTPose pack');
  return GpuPlan.create(device, manifest, weights, options);
}
