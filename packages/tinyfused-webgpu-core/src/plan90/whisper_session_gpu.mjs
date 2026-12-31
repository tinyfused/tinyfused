// SPDX-License-Identifier: MIT
import { createSession } from './whisper_session.mjs';
import { createWhisperGpuEncoder } from './whisper_genc.mjs';
import { createWhisperGpuDecoder } from './whisper_gdec.mjs';

export function createWhisperTinyWebGpu(device,weights,stage) {
  return createSession(weights,stage,true,
    get=>createWhisperGpuEncoder(device,get),get=>createWhisperGpuDecoder(device,get));
}
