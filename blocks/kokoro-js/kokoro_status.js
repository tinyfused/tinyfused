// SPDX-License-Identifier: MIT
// The `.tinyfused` status of a KokoroTTS instance (types/kokoro.d.ts TinyfusedStatus): exactly two states.
//   accelerated: { accelerated: true,  path: 'tinyfused', reason: null,     reasons: [] }
//   original:    { accelerated: false, path: 'original',  reason: <string>, reasons: [<string>, ...] }
// Diagnostic fields (arm, weights, calls, fallbacks, text) go first, so they can never overwrite the contract fields.
export function acceleratedStatus(extra = {}) {
  return { ...extra, accelerated: true, path: 'tinyfused', reason: null, reasons: [] };
}
export function originalStatus(reasons, extra = {}) {
  const r = (reasons || []).filter(Boolean);
  const named = r.length ? r : ['no reason recorded'];
  return { ...extra, accelerated: false, path: 'original', reason: named.join('; '), reasons: named };
}
// The one transition: an accelerated instance that loses its GPU path (in place, so held references see it).
export function toOriginal(status, reason) {
  return Object.assign(status, { accelerated: false, path: 'original', reason, reasons: [reason] });
}

// Install model (DIRECTION §2, 0.3.5): accelerate only on the transformers.js versions the gate ran on. Any other
// version (an import map or a deduplicating bundler can hand us one) runs the transformers.js path with the same
// GPL-free text front end, with the reason in .tinyfused.reasons. versionReason takes the module (it reads
// env.version), so the CI drift probe can call it on any installed version.
export const TESTED_TRANSFORMERS = ['3.5.1'];
export function versionReason(T) {
  let v; try { v = T && T.env && T.env.version; } catch (_) { /* a throwing getter is an unknown version */ }
  return TESTED_TRANSFORMERS.includes(v) ? null : `untested transformers.js ${v ?? '(version unknown)'} (tested: ${TESTED_TRANSFORMERS.join(', ')})`;
}

const KNOWN_DISABLE_TOKENS = new Set([
  'embeddings', 'rerank', 'asr', 'tts', 'audio', 'vision', 'ocr', 'nlp',
  '@huggingface/transformers', 'kokoro-js', 'parakeet.js', '@mintplex-labs/piper-tts-web',
  '@tinyfused/transformers', '@tinyfused/kokoro', '@tinyfused/parakeet', '@tinyfused/piper-tts-web',
  'transformers', 'transformers-js', 'kokoro', 'parakeet', 'parakeet-js', 'piper', 'piper-tts-web',
]);
const KOKORO_IDS = new Set(['kokoro', 'kokoro-js', '@tinyfused/kokoro', 'tts']);
const GLOBAL_DISABLE_ON = new Set(['1', 'true', 'yes', 'on', 'all', '*']);
const GLOBAL_DISABLE_OFF = new Set(['', '0', 'false', 'no', 'off']);
const SCALAR_OFF = new Set([undefined, null, false, 0]);
const SCALAR_ON = new Set([true, 1]);
function matchesId(v, allowAll) {
  if (Array.isArray(v)) return v.some((x) => typeof x === 'string' && matchesId(x, allowAll));
  if (typeof v !== 'string') return false;
  return v.split(',').some((s) => {
    const k = s.trim().toLowerCase();
    return (allowAll && (k === 'all' || k === '*')) || KOKORO_IDS.has(k);
  });
}
function parseDisableList(v) {
  let matched = false;
  for (const part of v.split(',')) {
    const k = part.trim().toLowerCase();
    if (!k || !KNOWN_DISABLE_TOKENS.has(k)) return 'disabled: invalid TINYFUSED_DISABLE';
    if (KOKORO_IDS.has(k)) matched = true;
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
export function kokoroDisableReason() {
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
