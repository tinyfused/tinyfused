// SPDX-License-Identifier: MIT
import { createSession } from './bark_session.mjs';
import { createBarkTransformerGpu } from './bark_gpu.mjs';
import { createBarkCodecGpu } from './bark_codec_gpu.mjs';

export function createBarkSmallWebGpu(device,bytes,stage) {
  return createSession(bytes,stage,true,
    (get,s)=>createBarkTransformerGpu(device,get,s),
    get=>createBarkCodecGpu(device,get));
}
