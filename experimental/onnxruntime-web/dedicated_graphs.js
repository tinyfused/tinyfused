// SPDX-License-Identifier: MIT
import { aceCompiler } from './ac_pin.js';
import { basalCompiler } from './bs_pin.js';
import { clefCompiler } from './cf_pin.js';
import { cohereCompiler } from './co_pin.js';
import { kevCompiler } from './kv_pin.js';
import { layaCompiler } from './ly_pin.js';
import { qwen35Compiler } from './qv_pin.js';
import { voxcpm2Compiler } from './vx_pin.js';
import { zonos3Compiler } from './z3_pin.js';

// Families for the /webgpu entry. They must build their results from the
// Tensor class they are given and never import the default ORT entry, which
// would load a second runtime.
export const dedicatedCompiler = (size) =>
  cohereCompiler(size) ?? layaCompiler(size) ?? qwen35Compiler(size) ?? basalCompiler(size) ??
  kevCompiler(size) ?? voxcpm2Compiler(size) ?? aceCompiler(size) ?? zonos3Compiler(size) ??
  clefCompiler(size);
