// SPDX-License-Identifier: MIT
import { cookToom } from './cook_toom.js';
// Six outputs per tile. The same interpolation points drive the build-time
// SIMD transforms and the run-time filter packer.
const points = {
  3: [0, 1, -1, 0.5, -0.5, 2, -2],
  4: [0, 0.375, -0.375, 1, -1, 1.5, -1.5, 4],
  7: [0, 0.5, -0.5, 0.75, -0.75, 1, -1, 1.5, -1.5, 3, -3],
};
export function matrices(width) {
  return cookToom(width, 6, points[width]);
}
