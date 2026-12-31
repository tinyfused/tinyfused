// SPDX-License-Identifier: MIT
import { pinned } from './pins.js';

const load = () => import('./zonos3.js');

export const entries = [
  [410871484, load, 'codec', 'ba71023bd4c68264a649dd16a0d7aca4a00d9f90880d60cd2736e4ffa4d8f456'],
  [167854529, load, 'head', '887fe641a0397baeb06c68d6789bfdaab915e8794b4cffc073f6452450bf20bc'],
];

export const zonos3Compiler = pinned(entries);
