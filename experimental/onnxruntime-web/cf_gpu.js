// SPDX-License-Identifier: MIT
import { decode, model } from './cf_layout.js';
import { decoderSession } from './gd_gpu.js';

export const recurrent = decoderSession(model, decode.recurrent);
export const attention = decoderSession(model, decode.attention);
