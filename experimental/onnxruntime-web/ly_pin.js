// SPDX-License-Identifier: MIT
import { pinned } from './pins.js';

const load = () => import('./laya.js');

// Blocks 1 and 2 share a serialized size, but their sliding masks and weights differ.
export const entries = [
  [344520639, load, 0, 'e04dda93144cad4bde252b2ac3ad0d4c07b689978fb7ce07ba19abae7cc6f3c4'],
  [344595021, load, 1, '07a59881ddbaa9dc44a4343f471b56fab1d90159f32f27df063f8663d1ef5341'],
  [344595021, load, 2, 'c919ad7dbe5a34f9bf10ecab25f8078145354a298fc3db9715e3e2c9338f2ffa'],
  [344529244, load, 3, '9a77a0648b46936249db8c29bccb49347a272324c1adc596b300c1f25696bf3c'],
];

export const layaCompiler = pinned(entries);
