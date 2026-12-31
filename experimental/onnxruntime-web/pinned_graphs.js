// SPDX-License-Identifier: MIT
import { aceCompiler } from './ac_pin.js';
import { basalCompiler } from './bs_pin.js';
import { clefCompiler } from './cf_pin.js';
import { cohereCompiler } from './co_pin.js';
import { kevCompiler } from './kv_pin.js';
import { pinned } from './pins.js';
import { qwen35Compiler } from './qv_pin.js';
import { voxcpm2Compiler } from './vx_pin.js';
import { zonos3Compiler } from './z3_pin.js';

// Small registry for graph families with the same provider contract.
const granite = () => import('./granite.js');
const qwen = () => import('./qwen3_asr.js');
const canary = () => import('./canary.js');

export const entries = [
  [67186541, canary, 'cross', '047db17a3e19b753ddc4f9e63cf7814fafd8e0f1b8f40f1471e9b6422553af78'],
  [537574039, canary, 'step', 'b523c6543cf47efe264405d802a95093f2287733b9a9629170cb54327ecd831c'],
  [345846340, granite, 'vision', '4704e1b3bd073b16b9384815aac384062cef92aa3044ebf95d24120721d0e41f'],
  [887516676, granite, 'step', '95198ceb2bd6ee2869d39fa36705e2e6c04d4a812ffb313b9f0d14afebf01934'],
  [701518745, qwen, 'audio', '628e6c32e4c0c1c89f16b168ae15851ccc519f9a140a237fd6d2314e12e5b6d0'],
  [622331066, qwen, 'head', '8ad91581b00f6c3b1931db8136183a8739ac4f98076c409f648eb3a3470b681f'],
];

const local = pinned(entries);

export const pinnedCompiler = (size) =>
  local(size) ?? qwen35Compiler(size) ?? cohereCompiler(size) ?? basalCompiler(size) ??
  kevCompiler(size) ?? voxcpm2Compiler(size) ?? aceCompiler(size) ?? zonos3Compiler(size) ??
  clefCompiler(size);
