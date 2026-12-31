// SPDX-License-Identifier: MIT
// Which @mintplex-labs/piper-tts-web this block accelerates (install model, DIRECTION §2). The original exports no
// version constant, so the version is its sorted export-name set (1.0.4 lacks INFERENCE_PROGRESS_URL). No import of the
// original here: versionReason() takes the module, so the CI drift probe can call it on any installed version.
export const TESTED_PIPER_TTS_WEB = '1.0.5';
export const TESTED_EXPORTS = ['HF_BASE', 'INFERENCE_PROGRESS_URL', 'ONNX_BASE', 'PATH_MAP', 'TtsSession', 'WASM_BASE', 'download', 'flush',
  'predict', 'remove', 'stored', 'voices'];

// null on the tested set; otherwise the reason, naming what differs.
export function versionReason(O) {
  const got = Object.keys(O).filter((k) => k !== 'default').sort();
  if (got.length === TESTED_EXPORTS.length && got.every((k, i) => k === TESTED_EXPORTS[i])) return null;
  const extra = got.filter((k) => !TESTED_EXPORTS.includes(k)), missing = TESTED_EXPORTS.filter((k) => !got.includes(k));
  return `untested @mintplex-labs/piper-tts-web (exports differ from ${TESTED_PIPER_TTS_WEB}: +[${extra.join(',')}] -[${missing.join(',')}])`;
}
