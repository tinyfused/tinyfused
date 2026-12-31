// SPDX-License-Identifier: MIT
// Keep the dedicated peer's device, tensors and session constructor together.
import * as ort from 'onnxruntime-web/webgpu';
import { defaultAdapter, flanCompiler } from './session_adapter.js';
import { nchw } from './ld_pin.js';
import { residentDecoder } from './nm_pin.js';
import { dedicatedCompiler } from './dedicated_graphs.js';
import { vitCompiler } from './vit_entry.js';
export * from 'onnxruntime-web/webgpu';
export { reason, status } from './session_adapter.js';

function lookup(size, env, backend, strict) {
  if (env.versions.web === '1.31.1' && backend === 'webgpu') return dedicatedCompiler(size) ??
    vitCompiler(ort, 'onnxruntime-web/webgpu', size, env, backend, strict) ??
    flanCompiler(ort, 'onnxruntime-web/webgpu', size, env, backend, strict);
}

const special = (...args) => nchw(...args) ?? residentDecoder(...args);

export const InferenceSession = defaultAdapter(ort, 'onnxruntime-web/webgpu', lookup, special);
export default { ...ort.default, InferenceSession };
