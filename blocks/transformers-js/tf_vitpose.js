// SPDX-License-Identifier: MIT
import { createVitPoseGpu } from './v02_vitpose_gpu.js';

export async function createVitPose({ device, manifest, weights, precision }) {
  const inputShape = manifest.input_shape?.slice();
  const heatmapShape = manifest.config?.heatmap_shape?.slice();
  const decode = manifest.config?.decode;
  const plan = await createVitPoseGpu(device, manifest, weights, { precision });
  const [height, width, channels] = heatmapShape;
  return Object.freeze({
    inputShape: Object.freeze(inputShape),
    outputShape: Object.freeze(decode ? [channels, 3] : [height, width, channels]),
    forward: input => plan.forward(input),
    destroy: () => plan.destroy(),
    dispose: () => plan.destroy(),
  });
}
