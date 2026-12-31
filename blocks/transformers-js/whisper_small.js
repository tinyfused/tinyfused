// tinyfused Whisper small on WebGPU — public entry (Whisper family member 3, 0.1.0-rc).
// SPDX-License-Identifier: MIT
//   import { createWhisperSmall } from './whisper_small.js';
//   const asr = await createWhisperSmall();                      // onnx-community/whisper-small, pinned f16 files (484.5 MB)
//   const { text } = await asr.transcribe(pcm16k, { language: 'german' });
// The kept configuration (gated by E563): encoder H16 (f16 weights + math, f32 accumulation as whisper-base), decoder
// GEMVs with int8 per-output-channel weights quantised at load from the f16 file (E556), cross-attention K / V stored
// f16 (E559). Needs WebGPU with 'shader-f16'; without it the call rejects with a plain message before any download.
// Options: fetchBuf (custom loader: (url) => ArrayBuffer), device.
import { createWhisperT } from './whisper_s.js';
import { whisperWindow, whisperMelFilters } from './mel_tables.js';
export const MODEL = 'onnx-community/whisper-small';
export async function createWhisperSmall(opts = {}) {
  const asr = await createWhisperT({ model: MODEL, weights: 'f16', w8: true, noF16: true, window: whisperWindow(), melFilters: whisperMelFilters(), fetchBuf: opts.fetchBuf, device: opts.device });
  const v = asr._dev.w8.variant({}, [], { kv16: true }); v.use();
  const freedKV = v.K16.shareKV(), freed16 = asr._dev.w8.release16();   // E565: exact, frees GPU memory only
  asr.config = { weights: 'f16 files; decoder GEMVs int8 (per-channel, quantised at load); cross K / V f16', w8: asr.weightsInfo.w8, freedBytes: { crossKV32: freedKV, decoderF16: freed16 } };
  return asr;
}
