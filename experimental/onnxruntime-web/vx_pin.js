// SPDX-License-Identifier: MIT
import { pinned } from './pins.js';

// The language models, the diffusion model and the feature encoder feed their
// own output back into speech and stay with ORT.
export const entries = [
  [183153614, () => import('./voxcpm2.js'), 'decoder', '89480c22cf7901ee08663015f33ab38dd58c500e4a0b4865ff83b1482e409dde', { threads: 'any' }],
];

export const voxcpm2Compiler = pinned(entries);
