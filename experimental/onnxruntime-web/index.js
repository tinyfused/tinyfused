// SPDX-License-Identifier: MIT
import { loudCompiler } from './ld_pin.js';
import { residentCache } from './ph_pin.js';
import { pinnedCompiler } from './pinned_graphs.js';
import { vggtCompiler } from './vg_pins.js';
import { vitCompiler } from './vit_entry.js';
import { compilerFor } from './plans.js';
import { rewritten, structuralCompiler } from './structural.js';
import * as ort from 'onnxruntime-web';
export * from 'onnxruntime-web';

import { defaultAdapter, flanCompiler } from './session_adapter.js';
export { reason, status } from './session_adapter.js';

function ordinary(size, env, backend) {
  const loud = backend === 'wasm' && loudCompiler(ort, size);
  if (loud) return loud;
  const version = env.versions.web;
  return compilerFor(size, version, backend, env) ?? (version === '1.31.1' ? structuralCompiler(size, backend) : undefined);
}

function lookup(size, env, backend, strict) {
  if (!strict) return ordinary(size, env, backend) ??
    vitCompiler(ort, 'onnxruntime-web', size, env, backend, strict) ??
    flanCompiler(ort, 'onnxruntime-web', size, env, backend, strict);
  if (env.versions.web === '1.31.1') return vggtCompiler(size, backend) ?? pinnedCompiler(size);
}

const rewrite = (model, backend) => (ort.env.versions.web === '1.31.1' ? rewritten(model, backend) : undefined);

export const InferenceSession = defaultAdapter(ort, 'onnxruntime-web', lookup, residentCache, rewrite);
export default { ...ort.default, InferenceSession };
