// SPDX-License-Identifier: MIT
import { createProjection, usesFma } from '../vit_projection.js';
import { createOrderedGemv } from '../webgpu_core/wasm/ordered_gemv.mjs';

export async function projections({ panel = false } = {}) {
  const fused = await createOrderedGemv({ panel });
  if (fused.path === 'simd128') {
    const project = await createProjection({ relaxed: true });
    if (usesFma(project)) return { gemv: fused, project, relaxed: true };
  }
  const gemv = await createOrderedGemv({ split: true, panel });
  if (gemv.path !== 'simd128') throw Error('Speech projections require SIMD128');
  return { gemv, project: await createProjection(), relaxed: false };
}
