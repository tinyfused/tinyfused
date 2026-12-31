// tinyfused Whisper base / base.en on WebGPU — public entry (Whisper family member 2, 0.1.0-rc).
// SPDX-License-Identifier: MIT
//   import { createWhisperBase } from './whisper_base.js';
//   const asr = await createWhisperBase();                         // multilingual whisper-base, pinned f16 files (145.7 MB)
//   const { text } = await asr.transcribe(pcm16k, { language: 'german' });
//   const en = await createWhisperBase({ english: true });          // whisper-base.en (English only; no language option)
// Needs WebGPU with 'shader-f16'; without it the call rejects with a plain message before any download.
// Options: english (false), weights ('f16' default | 'fp32'), fetchBuf (custom loader: (url) => ArrayBuffer), device.
import { createWhisperT } from './whisper_t.js';
import { whisperWindow, whisperMelFilters } from './mel_tables.js';
import { requireWebGPU } from './f16_weights.js';
import { ownDevice } from './tf_status.js';
export const MODELS = { multilingual: 'onnx-community/whisper-base', english: 'onnx-community/whisper-base.en' };
export async function createWhisperBase(opts = {}) {
  const model = opts.english ? MODELS.english : MODELS.multilingual;
  const create = (device) => createWhisperT({ model, weights: opts.weights || 'f16', window: whisperWindow(), melFilters: whisperMelFilters(), fetchBuf: opts.fetchBuf, device });
  if (opts.device) return create(opts.device);
  // whisper_t.js is frozen (gate-pinned) and its own device request cannot destroy the device when the download or build
  // fails, so the device is made here (the same descriptor as whisper_t.js) and owned: destroyed on failure
  const adapter = await requireWebGPU();
  return ownDevice(adapter, { requiredFeatures: ['shader-f16'], requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } }, create);
}
