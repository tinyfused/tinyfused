// SPDX-License-Identifier: MIT
import { createSession } from './bark_session.mjs';
import { createBarkTransformerWasm } from './bark_wasm.mjs';
import { createBarkCodecWasm } from './bark_codec_wasm.mjs';

export function createBarkSmallWasm(bytes,stage) {
  return createSession(bytes,stage,false,createBarkTransformerWasm,createBarkCodecWasm);
}
