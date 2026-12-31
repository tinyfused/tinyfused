// SPDX-License-Identifier: MIT
import { createInsightFaceGpu } from './v02_insightface_gpu.js';
import { createWasmPlan } from './v02_turn_wasm.js';
import { decodeScrfd } from './v02_voice_pose_face_ref.js';

export async function createInsightFace({ device, manifest, weights, precision, forceScalar }) {
  if (manifest.engine !== 'insightface') throw new TypeError('Expected an InsightFace pack');
  const detector = manifest.variant === 'scrfd';
  const inputShape = Object.freeze(manifest.input_shape?.slice());
  const anchors = detector ? manifest.config?.anchors?.slice() : null;
  const plan = device ? await createInsightFaceGpu(device, manifest, weights, { precision })
    : createWasmPlan(manifest, weights, { forceScalar });
  return Object.freeze({
    inputShape,
    async detect(image, { threshold = 0.5, iouThreshold = 0.4 } = {}) {
      if (!detector) throw new Error('Detection requires a SCRFD pack');
      const raw = await plan.forward(image);
      return decodeScrfd(raw, inputShape, anchors, threshold, iouThreshold);
    },
    async embed(crop) {
      if (detector) throw new Error('Embedding requires an ArcFace pack');
      return plan.forward(crop);
    },
    destroy: () => plan.destroy(),
    dispose: () => plan.destroy(),
  });
}
