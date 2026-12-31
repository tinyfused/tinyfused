// SPDX-License-Identifier: MIT
// Which parakeet.js this block accelerates (install model, DIRECTION §2). parakeet.js exports no version constant, so the
// version is fingerprinted by its API shape: the sorted export names, then each class's own statics (`C.name`) and
// prototype members (`C#name`). Export names alone cannot tell 1.4.3 from 1.4.4 (1.4.4 adds two
// StatefulStreamingTranscriber methods). TESTED_SHAPE was recorded from the installed 1.4.4 package with apiShape().
// No import of parakeet.js here: versionReason() takes the module, so the CI drift probe can call it on any version.
export const TESTED_PARAKEET_JS = '1.4.4';
export const TESTED_SHAPE = [
  'DEFAULT_MODEL', 'FrameAlignedMerger', 'FrameAlignedMerger#_findAnchors', 'FrameAlignedMerger#_tokenKey',
  'FrameAlignedMerger#getAllTokens', 'FrameAlignedMerger#getState', 'FrameAlignedMerger#getText',
  'FrameAlignedMerger#processChunk', 'FrameAlignedMerger#reset', 'IncrementalMelProcessor',
  'IncrementalMelProcessor#clear', 'IncrementalMelProcessor#process', 'IncrementalMelProcessor#reset',
  'JsPreprocessor', 'JsPreprocessor#computeRawMel', 'JsPreprocessor#normalizeFeatures', 'JsPreprocessor#process',
  'LANGUAGE_NAMES', 'LCSPTFAMerger', 'LCSPTFAMerger#_arbitrateByLogProb', 'LCSPTFAMerger#_computeVignette',
  'LCSPTFAMerger#_lcsSubstring', 'LCSPTFAMerger#_verifyFrameAlignment', 'LCSPTFAMerger#getAllTokens',
  'LCSPTFAMerger#getState', 'LCSPTFAMerger#getText', 'LCSPTFAMerger#processChunk', 'LCSPTFAMerger#reset',
  'MEL_CONSTANTS', 'MODELS', 'ParakeetModel', 'ParakeetModel.fromUrls', 'ParakeetModel#_disposeDecoderState',
  'ParakeetModel#_restoreDecoderState', 'ParakeetModel#_runCombinedStep', 'ParakeetModel#_snapshotDecoderState',
  'ParakeetModel#clearIncrementalCache', 'ParakeetModel#computeFeatures', 'ParakeetModel#createStreamingTranscriber',
  'ParakeetModel#endProfiling', 'ParakeetModel#frameToTime', 'ParakeetModel#getFrameTimeStride',
  'ParakeetModel#getPreprocessorBackend', 'ParakeetModel#getStreamingConstants', 'ParakeetModel#resetMelCache',
  'ParakeetModel#setPreprocessorBackend', 'ParakeetModel#transcribe', 'ParakeetModel#transcribeLongAudio',
  'StatefulStreamingTranscriber', 'StatefulStreamingTranscriber#_accumulateMetrics',
  'StatefulStreamingTranscriber#_getCumulativeMetrics', 'StatefulStreamingTranscriber#finalize',
  'StatefulStreamingTranscriber#getState', 'StatefulStreamingTranscriber#processChunk',
  'StatefulStreamingTranscriber#reset', 'createMelFilterbank', 'createPaddedHannWindow', 'fft', 'fromHub',
  'fromUrls', 'getLanguageName', 'getModelConfig', 'getModelFile', 'getModelKeyFromRepoId', 'getModelText',
  'getParakeetModel', 'hzToMel', 'listModels', 'melToHz', 'precomputeTwiddles', 'supportsLanguage'
];

const isClass = (v) => typeof v === 'function' && /^class\b/.test(Function.prototype.toString.call(v));
export function apiShape(M) {
  const out = [];
  for (const k of Object.keys(M).filter((k) => k !== 'default').sort()) {
    out.push(k);
    const v = M[k];
    if (!isClass(v)) continue;
    for (const s of Object.getOwnPropertyNames(v).filter((n) => !['length', 'name', 'prototype'].includes(n)).sort()) out.push(`${k}.${s}`);
    for (const p of Object.getOwnPropertyNames(v.prototype).filter((n) => n !== 'constructor').sort()) out.push(`${k}#${p}`);
  }
  return out;
}

// null on the tested shape; otherwise the reason, naming what differs.
export function versionReason(M) {
  const got = apiShape(M);
  if (got.length === TESTED_SHAPE.length && got.every((k, i) => k === TESTED_SHAPE[i])) return null;
  const extra = got.filter((k) => !TESTED_SHAPE.includes(k)), missing = TESTED_SHAPE.filter((k) => !got.includes(k));
  return `untested parakeet.js (API differs from ${TESTED_PARAKEET_JS}: +[${extra.join(',')}] -[${missing.join(',')}])`;
}

const KNOWN_DISABLE_TOKENS = new Set([
  'embeddings', 'rerank', 'asr', 'tts', 'audio', 'vision', 'ocr', 'nlp',
  '@huggingface/transformers', 'kokoro-js', 'parakeet.js', '@mintplex-labs/piper-tts-web',
  '@tinyfused/transformers', '@tinyfused/kokoro', '@tinyfused/parakeet', '@tinyfused/piper-tts-web',
  'transformers', 'transformers-js', 'kokoro', 'parakeet', 'parakeet-js', 'piper', 'piper-tts-web',
]);
const PARAKEET_IDS = new Set(['parakeet', 'parakeet-js', 'parakeet.js', '@tinyfused/parakeet', 'asr']);
const GLOBAL_DISABLE_ON = new Set(['1', 'true', 'yes', 'on', 'all', '*']);
const GLOBAL_DISABLE_OFF = new Set(['', '0', 'false', 'no', 'off']);
const SCALAR_OFF = new Set([undefined, null, false, 0]);
const SCALAR_ON = new Set([true, 1]);
function matchesId(v, allowAll) {
  if (Array.isArray(v)) return v.some((x) => typeof x === 'string' && matchesId(x, allowAll));
  if (typeof v !== 'string') return false;
  return v.split(',').some((s) => {
    const k = s.trim().toLowerCase();
    return (allowAll && (k === 'all' || k === '*')) || PARAKEET_IDS.has(k);
  });
}
function parseDisableList(v) {
  let matched = false;
  for (const part of v.split(',')) {
    const k = part.trim().toLowerCase();
    if (!k || !KNOWN_DISABLE_TOKENS.has(k)) return 'disabled: invalid TINYFUSED_DISABLE';
    if (PARAKEET_IDS.has(k)) matched = true;
  }
  return matched ? 'disabled: TINYFUSED_DISABLE' : null;
}
function disableReasonForValue(v) {
  if (SCALAR_OFF.has(v)) return null;
  if (SCALAR_ON.has(v)) return 'disabled: TINYFUSED_DISABLE';
  if (typeof v !== 'string') return 'disabled: invalid TINYFUSED_DISABLE';
  const norm = v.trim().toLowerCase();
  if (GLOBAL_DISABLE_OFF.has(norm)) return null;
  if (GLOBAL_DISABLE_ON.has(norm)) return 'disabled: TINYFUSED_DISABLE';
  return parseDisableList(v);
}
export function parakeetDisableReason() {
  try {
    const g = disableReasonForValue(globalThis.TINYFUSED_DISABLE);
    if (g) return g;
    const e = disableReasonForValue(globalThis.process?.env?.TINYFUSED_DISABLE);
    if (e) return e;
  } catch (_) { return 'disabled: TINYFUSED_DISABLE'; }
  try {
    if (matchesId(globalThis.TINYFUSED_EXCLUDE, true) || matchesId(globalThis.process?.env?.TINYFUSED_EXCLUDE, true)) {
      return 'excluded: TINYFUSED_EXCLUDE';
    }
  } catch (_) { return 'excluded: TINYFUSED_EXCLUDE'; }
  return null;
}
