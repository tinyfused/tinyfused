// SPDX-License-Identifier: MIT
import { WasmPlan90Ops } from './wasm_ops.mjs';
import { decoderStage } from './whisper_wdec_core.mjs';

// The caller owns greedy selection and the 4-token English prefix. The
// multilingual tied projection has 51,865 rows including the final token.
export function createWhisperWasmDecoder(get) {
  const ops = new WasmPlan90Ops({batchedGemm:true, packedGemm:true});
  return decoderStage(ops, get, {heads:6, frames:1500, vocab:51865});
}
