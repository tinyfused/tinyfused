// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/plan90/wasm: DOM-free Plan-90 .tfw loader and WASM SIMD128 + scalar engines.
export * from './plan90/tfw_loader.mjs';
export * from './plan90/wasm_ops.mjs';
export * from './plan90/wasm_engines.mjs';
export {createSam21CompleteWasm} from './plan90/sam21_wasm.mjs';
export { createTableTransformerWasm } from './plan90/table_wasm.mjs';
export { createWhisperTinyWasm } from './plan90/whisper_session_wasm.mjs';
export { createBarkSmallWasm } from './plan90/bark_session_wasm.mjs';
export { createTrellisSsflowWasm } from './plan90/ssflow_session_wasm.mjs';

// An older core can silently ignore returnFeatures. Let SDK adapters check
// the dual-output contract before allocating resources or dispatching work.
export const WAV2VEC2_BASE_OUTPUTS = true;
