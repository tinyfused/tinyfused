// SPDX-License-Identifier: MIT
import { GpuPlan } from './v02_turn_gpu.js';

export function createInsightFaceGpu(device, manifest, weights, options) {
  if (manifest.engine !== 'insightface') throw new TypeError('Expected an InsightFace pack');
  return GpuPlan.create(device, manifest, weights, options);
}
