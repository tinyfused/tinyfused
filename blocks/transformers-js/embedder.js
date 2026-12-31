// tinyfused embedders — one entry point for both backends (v0.5 development, E271).
// SPDX-License-Identifier: MIT
// Experimental; built by an autonomous AI agent (see README).
//
//   import { loadEmbedder } from './embedder.js';
//   const m = await loadEmbedder({ model: 'all-MiniLM-L6-v2' });   // backend: 'auto' (default) | 'webgpu' | 'wasm'
//   m.backend           // 'webgpu' or 'wasm' — which path actually runs
//   m.fallbackReason    // null, or why WebGPU was not used ('auto' only)
//   const vecs = await m.embed(['first sentence', 'second sentence']);   // Float32Array(m.dim) each, L2-normalised
//   await m.dispose();
//
// 'auto' uses WebGPU when the browser has it and the adapter offers shader-f16 and subgroups; otherwise it runs the
// CPU path (WebAssembly SIMD; threads when the page is cross-origin isolated, one thread otherwise) for all four
// models (bge-base-en-v1.5 on the CPU since E279: weights 'q4' (default; the same q4f16 file and f16 values as the
// GPU's 'q4gpu', which is accepted as an alias) or 'fp16').
// Only a missing capability triggers the fallback; any other load error (network, storage) is thrown as it is.
// The two backends give the same vectors within float tolerance (GPU: f16 math; CPU: f32), not bit-identical ones.
// The WebGPU object is returned unchanged (its `device` is the GPUDevice); `backend`, `fallbackReason` and `dispose`
// are added.
import { loadEmbedder as loadWebGPU, WEIGHTS_ALLOWED as GPU_WEIGHTS, WEIGHTS_DEFAULT as GPU_DEFAULT } from './embedder_webgpu_v4.js';
import { loadEmbedderWasm, MODELS as WASM_MODELS } from './embedder_wasm_v3.js';

export const VERSION = '0.6.0-dev';
// v0.6-dev: paraphrase-multilingual-MiniLM-L12-v2 is WebGPU-only for now (no WASM_WEIGHTS entry → the CPU path refuses
// it with a plain error); the CPU path (embedder_wasm_v3 runs 12 × 384 already) is added only after it is gated on D.
// CPU-path weights that pass the two-split gate (E254 / E271 fp16 and u8, E272 t8); default = the GPU default when allowed
// E274: MiniLM t8 gated on D too; defaults t8 on both backends for the three small models
// E279: bge-base q4 / fp16 gated on D (E279c)
export const WASM_WEIGHTS = { 'all-MiniLM-L6-v2': ['t8', 'fp16', 'u8'], 'bge-small-en-v1.5': ['t8', 'fp16'], 'multilingual-e5-small': ['t8', 'fp16'], 'bge-base-en-v1.5': ['q4', 'fp16'], 'paraphrase-multilingual-MiniLM-L12-v2': ['fp16'] /* E526 dev: ungated on D */ };
const WASM_ALIAS = { q4gpu: 'q4' };
export { GPU_WEIGHTS, GPU_DEFAULT };

// Whether the WebGPU path can run here: { ok: true, adapter } or { ok: false, reason }.
export async function probeWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, reason: 'this browser has no WebGPU (navigator.gpu is missing)' };
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch (e) { return { ok: false, reason: 'WebGPU adapter request failed: ' + String(e && e.message || e) }; }
  if (!adapter) return { ok: false, reason: 'WebGPU is present but no adapter was returned (GPU blocked or unsupported)' };
  const missing = ['shader-f16', 'subgroups'].filter((f) => !adapter.features.has(f));
  if (missing.length) return { ok: false, reason: 'the WebGPU adapter lacks ' + missing.join(' and ') };
  return { ok: true, adapter: adapter.info ? `${adapter.info.vendor} / ${adapter.info.architecture}` : '' };
}

// Test knob (not for apps): _forceNoWebGPU = '<reason>' makes 'auto' act as if the probe had failed with that reason.
export async function loadEmbedder({ backend = 'auto', model = 'all-MiniLM-L6-v2', weights, onProgress = null, threads, forceSingleThread, forceMulAdd, _forceNoWebGPU = null, ...gpuOpts } = {}) {
  if (!['auto', 'webgpu', 'wasm'].includes(backend)) throw new Error(`backend must be 'auto', 'webgpu' or 'wasm'`);
  const known = Object.keys(GPU_WEIGHTS);
  if (!known.includes(model)) throw new Error('unknown model ' + model + '; supported: ' + known.join(', '));
  let reason = null;
  if (backend === 'auto') { const p = _forceNoWebGPU ? { ok: false, reason: String(_forceNoWebGPU) } : await probeWebGPU(); if (!p.ok) reason = p.reason; }
  if (backend === 'webgpu' || (backend === 'auto' && !reason)) {
    const m = await loadWebGPU({ model, weights, onProgress, ...gpuOpts });
    return Object.assign(m, { backend: 'webgpu', fallbackReason: null, dispose: async () => { m.device.destroy(); } });
  }
  if (!WASM_MODELS[model]) throw new Error(`${model} needs WebGPU with shader-f16 and subgroups and has no CPU path` + (reason ? `; here: ${reason}` : ''));
  // weights unset → WASM_WEIGHTS[model][0]; a GPU-only weights path asked for explicitly is an error, not a silent swap
  const allowed = WASM_WEIGHTS[model];
  if (!allowed) throw new Error(`${model} has no CPU (WASM) path in ${VERSION}; it needs WebGPU` + (reason ? ` (WebGPU not used: ${reason})` : ''));
  const w = WASM_ALIAS[weights] ?? weights ?? allowed[0];
  if (!allowed.includes(w)) throw new Error(`weights '${w}' has no CPU path for ${model}; CPU allows: ${allowed.join(', ')}` + (reason ? ` (WebGPU not used: ${reason})` : ''));
  const m = await loadEmbedderWasm({ model, weights: w, threads, onProgress, forceSingleThread, forceMulAdd, cache: gpuOpts.cache ?? true, ...(gpuOpts.spinMs !== undefined ? { spinMs: gpuOpts.spinMs } : {}) });
  return Object.assign(m, { backend: 'wasm', fallbackReason: reason, weights: w });
}
