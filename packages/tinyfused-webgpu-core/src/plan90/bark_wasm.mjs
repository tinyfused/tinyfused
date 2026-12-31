// SPDX-License-Identifier: MIT
import { createSimdCore } from '../wasm/simd_core.mjs';
import { barkTransformer } from './bark_wasm_core.mjs';

// Dimensions of the pinned FP32 ONNX graphs. The original, narrower
// coarse-only TFW generator has its own layout and entry point.
export async function createBarkTransformerWasm(get,stage) {
  const size={heads:12,context:1024};
  if(stage==='semantic')Object.assign(size,{input:129600,vocab:10048});
  else if(stage==='coarse')Object.assign(size,{input:12096,vocab:12096});
  else if(stage==='fine')Object.assign(size,{input:1056,vocab:1056});
  else throw Error('Unsupported Bark transformer stage');
  const core=createSimdCore({batchedGemm:true,packedGemm:true});
  return barkTransformer(core,get,stage,size);
}
