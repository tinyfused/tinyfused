// tinyfused Whisper tiny.en on WebGPU — public entry point (no transformers.js needed).
// SPDX-License-Identifier: MIT
// Wraps whisper_webgpu.js with the bundled feature tables. r3 (v0.3): weights default to the lossless fp16 files
// (75.9 MB instead of 151.3 MB; bit-identical loaded values, f16_weights.js); pass { weights: 'fp32' } for the fp32 files.
//   const asr = await createWhisperTinyEn();            // WebGPU device with shader-f16 is requested if not given
//   const { text } = await asr.transcribe(pcm16k);      // Float32Array, 16 kHz mono, ≤ 30 s used per call
//   asr.weightsInfo                                     // { weights: 'f16' | 'fp32', rev, bytes, fallback? }
import { createWhisper } from './whisper_webgpu.js';
import { whisperWindow, whisperMelFilters } from './mel_tables.js';
export async function createWhisperTinyEn(opts = {}) {
  return createWhisper({ encArm: 'H16', weights: 'f16', ...opts, window: whisperWindow(), melFilters: whisperMelFilters() });
}
