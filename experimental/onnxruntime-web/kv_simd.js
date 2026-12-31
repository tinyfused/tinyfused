// SPDX-License-Identifier: MIT
import { decoderSession } from './gd_simd.js';
import { decode, model } from './kv_layout.js';

export const group = decoderSession(model, decode);
