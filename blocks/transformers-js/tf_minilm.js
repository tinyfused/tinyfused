// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { loaderReasons, stockBytes, stockFile } from './stock_load.js';
import { CONFIGS } from './config.js';
import { cpuDevice, cpuReason, transformersDisableReason, versionReason } from './tf_status.js';
import { loadMiniWasm } from './embedder_wasm_v3.js';
import { loadEmbedder } from './embedder.js';

// Xenova/all-MiniLM-L6-v2 at 751bff37182d3f1213fa05d7196b954e230abad9.
// Only this export has been checked against the six-layer fused forward.
const SHA256 = '759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e';

function backendFor(device) {
  const cpu = cpuDevice(T);
  if (!cpu) return;
  if (cpu === 'wasm' && device === 'webgpu') return 'webgpu';
  if (device === undefined || device === cpu) return 'wasm';
}

export function miniReasons(opts, tinyfused) {
  const browserRevision = CONFIGS['all-MiniLM-L6-v2'].revision;
  const reasons = loaderReasons(T, opts, { browserRevision });
  const version = versionReason(T);
  if (version) reasons.push(version);
  const disabled = transformersDisableReason();
  if (disabled) reasons.push(disabled);
  if (tinyfused.accelerate === false) reasons.push('tinyfused.accelerate is false');
  if (tinyfused.weights !== undefined && tinyfused.weights !== 'fp32') reasons.push('fp32 requires fp32 weights');
  if (!backendFor(opts.device)) reasons.push('unqualified MiniLM device');
  const cpu = cpuReason(T, opts.device, tinyfused);
  if (cpu) reasons.push(cpu);
  if (opts.local_files_only) reasons.push('local_files_only');
  if (opts.session_options !== undefined) reasons.push('session_options');
  if (T.env.allowRemoteModels === false) reasons.push('env.allowRemoteModels is false');
  return reasons;
}

async function verifiedBytes(id, opts) {
  // Resolve configuration at the same revision as the tokenizer and ONNX
  // bytes. Passing config prevents ModelRegistry reading main on a pin.
  const config = await T.AutoConfig.from_pretrained(id, opts);
  const { file, precision, data } = await stockFile(T, id, { ...opts, config });
  if (precision !== 'f32' || data.length) throw new Error('expected one MiniLM FP32 file');
  const { bytes } = await stockBytes(T, id, file, opts.revision);
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
  if (hex !== SHA256) throw new Error('unverified MiniLM ONNX export');
  return bytes;
}

export async function loadMiniLM(id, spec, opts, onProgress) {
  const backend = backendFor(opts.device);
  if (backend === 'webgpu') {
    const adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no compatible WebGPU adapter');
    if (!adapter.features.has('shader-f16')) throw new Error('MiniLM requires the WebGPU shader-f16 feature');
  }
  const bytes = await verifiedBytes(id, opts);
  onProgress?.('onnx/model.onnx', bytes.length, bytes.length);
  const tokenizer = await T.AutoTokenizer.from_pretrained(id, opts);
  const source = { bytes, tokenizer };
  const engine = backend === 'wasm' ? await loadMiniWasm(source) : await loadEmbedder({
    backend, model: spec.name, weights: 'fp32', cache: false, f16Math: false,
    source,
  });
  return Object.assign(engine, { tokenizer });
}
