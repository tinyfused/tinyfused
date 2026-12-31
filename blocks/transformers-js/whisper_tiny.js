// tinyfused Whisper tiny (MULTILINGUAL) on WebGPU — public entry point (no transformers.js needed).
// SPDX-License-Identifier: MIT
// Family member 1 of the tinyfused Whisper package: the tiny.en kernels by config (whisper_multi.js, dec_gpu_cfg.js),
// lossless f16 weight files by default (f16w_multi.js: 75.9 MB, bit-identical loaded values; { weights: 'fp32' } for the
// fp32 files, 151.3 MB). Gate: E469 / E472b (LibriSpeech EN + FLEURS DE / ES vs the stock fp32 pipeline).
//   const asr = await createWhisperTiny();                              // WebGPU device with shader-f16 requested
//   const { text } = await asr.transcribe(pcm16k, { language: 'german' }); // 16 kHz mono Float32Array, ≤ 30 s used per call
import { createWhisperMulti } from './whisper_multi.js';
import { whisperWindow, whisperMelFilters } from './mel_tables.js';
export async function createWhisperTiny(opts = {}) {
  return createWhisperMulti({ encArm: 'H16', ...opts, window: whisperWindow(), melFilters: whisperMelFilters() });
}
