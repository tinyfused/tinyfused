// SPDX-License-Identifier: MIT
import { createSession } from './whisper_session.mjs';
import { createWhisperWasmEncoder } from './whisper_wenc.mjs';
import { createWhisperWasmDecoder } from './whisper_wdec.mjs';

export function createWhisperTinyWasm(weights,stage) {
  return createSession(weights,stage,false,createWhisperWasmEncoder,createWhisperWasmDecoder);
}
