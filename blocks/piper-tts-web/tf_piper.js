// @tinyfused/piper-tts-web — drop-in for @mintplex-labs/piper-tts-web 1.0.5. MIT.
// SPDX-License-Identifier: MIT
// Package entry. Same code as the measured dev file tf_piper_dropin.js (E640d / E640f) except: the original is
// imported by its own package name `@mintplex-labs/piper-tts-web` (peer dependency since 0.1.4; up to 0.1.3 an alias
// dependency `piper-tts-web-original`), its phonemizer chunk is
// resolved relative to the original's own module URL, and the chunking helper is not exported.
// Same exports as the original (everything not defined here is re-exported from it). TtsSession and predict are
// replaced: for the gated voice (en_US-ljspeech-medium, model sha256 below) the phoneme ids come from a fresh
// piper-phonemize instance per chunk built from a cached compiled module (ids bitwise = the library's) and the audio
// from our WebGPU kernels (piper.js); for any other voice, model bytes, device, environment or error the call goes to
// the original library and returns what it returns. The path is reported once (console.info) and on
// `session.tinyfused = { path, accelerated, reason, calls }`.
// Behaviour copied from the original on purpose: the singleton (a second constructor call returns the first instance and
// only updates voiceId / progress; the model is NOT reloaded), the 400-character chunking, progress / logger calls, the
// OPFS cache (same "piper" directory and file names, so both share downloads), the 16-bit WAV Blob.
// 0.1.4 (install model, DIRECTION §2, E1059): the original is a peer dependency imported by its own name (exact 1.0.5);
// the npm alias install is no longer supported (under it this module would import itself). The original has no
// version constant, so the check is its sorted export-name set; on any other set every session goes to the original.
import * as O from '@mintplex-labs/piper-tts-web';
export * from '@mintplex-labs/piper-tts-web';
import { versionReason } from './piper_version.js';
import { GpuWorkError, deviceEnd, lostReason } from './gpu_work.mjs';
import { MAXT } from './pk_enc.js';
import { createPiper, createPiperFromBlobs, checkSupport, packOnly, packKey, serializePack, parsePack, PACK_VERSION } from './piper.js';
export { TESTED_PIPER_TTS_WEB } from './piper_version.js';
const VERSION_REASON = versionReason(O);

// E1128 (dev): packed-weight cache in OPFS (directory "tinyfused-piper", one file per gated model sha256 + pack version +
// f16 / decF32). Written once after a miss (off the critical path), read on later visits; any read / parse problem = miss.
const PACK_DIR = 'tinyfused-piper';
async function opfsDir(name, create = true) {
  if (typeof navigator === 'undefined' || typeof navigator.storage?.getDirectory !== 'function') return null;
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(name, { create });
}
async function readPack(key, opts = null) {
  try {
    const dir = await opfsDir(PACK_DIR, true);
    if (!dir) return null;
    const f = await (await dir.getFileHandle(key + '.pack')).getFile();
    return parsePack(await f.arrayBuffer(), opts);
  } catch (_) { return null; }
}
async function writePack(key, rec, meta = null) {
  try {
    const dir = await opfsDir(PACK_DIR, true);
    if (!dir) return -1;
    const ab = serializePack(rec, meta);
    const fh = await dir.getFileHandle(key + '.pack', { create: true });
    const w = await fh.createWritable();
    await w.write(ab);
    await w.close();
    return ab.byteLength;
  } catch (_) { return -1; }
}
// E1138: after a pack write, delete .pack files this version can never read: another PACK_VERSION, or a model sha that
// is not one of this version's gated voices (ACCEL). Packs of the current version for other gated voices and for the
// other precision (-h / -f) are kept. Runs only inside the deferred write (off the first-audio path); any error is
// ignored. A tab still running older code that loses its pack takes its miss path (same audio) and rewrites it.
function isStalePack(name, h, ok) {
  if (h.kind !== 'file' || !name.endsWith('.pack')) return false;
  const m = /^([0-9a-f]{32})-(.+)-(h|f)d?\.pack$/.exec(name);
  return !m || m[2] !== PACK_VERSION || !ok.has(m[1]);
}
async function pruneStalePacks() {
  try {
    const dir = await opfsDir(PACK_DIR, true);
    if (!dir) return null;
    const ok = new Set(Object.values(ACCEL).map((s) => s.slice(0, 32)));
    const drop = [];
    for await (const [name, h] of dir.entries()) if (isStalePack(name, h, ok)) drop.push(name);
    for (const n of drop) { try { await dir.removeEntry(n); } catch (_) {} }
    return drop;
  } catch (_) { return null; }
}
function bytesEqual(a, b) {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) if (a[i] !== b[i]) return false;
  return true;
}
function fileMeta(file, sha, size) {
  if (!file || file.size !== size || typeof file.lastModified !== 'number') return null;
  return { sha, size: file.size, lastModified: file.lastModified };
}
async function matchesDirFile(dirName, fileName, meta, bytes) {
  if (!meta) return false;
  const f = await readDirFile(dirName, fileName);
  if (!f || f.size !== meta.size || f.lastModified !== meta.lastModified) return false;
  return bytesEqual(new Uint8Array(await f.arrayBuffer()), bytes);
}
async function matchesStoredModel(url, meta, bytes) {
  if (!meta || !url.match('https://huggingface.co')) return false;
  return matchesDirFile('piper', url.split('/').at(-1), meta, bytes);
}
async function loadVerifiedModelForPack(url, want, skipCache = false) {
  if (!skipCache) {
    const cached = await readBlob(url);
    if (cached && cached.size > 0) {
      const bytes = new Uint8Array(await cached.arrayBuffer());
      if ((await sha256(bytes)) === want) {
        return { modelBlob: cached, bytes, skipModel: false, got: want, meta: fileMeta(cached, want, bytes.byteLength), refreshed: false };
      }
    }
  }
  const fetched = await fetchBlob(url);
  const bytes = new Uint8Array(await fetched.arrayBuffer());
  const got = await sha256(bytes);
  return { modelBlob: fetched, bytes, skipModel: false, got, meta: null, refreshed: true };
}
async function finalizePackMeta(res, pair, modelUrl, bytes) {
  const meta = res.loaded.refreshed ? pair.meta : res.loaded.meta;
  return (await matchesStoredModel(modelUrl, meta, bytes)) ? meta : null;
}
// documented optional addition (README "Filling the cache ahead of time"): fill the pack cache for a gated voice
// without creating a GPU device (no pipelines compiled)
export async function buildPackCache(voiceId) {
  const want = ACCEL[voiceId];
  const path = PATH_MAP[voiceId];
  const sup = await checkSupport();
  if (!sup.ok || !want) return { ok: false };
  const cfgUrl = `${HF_BASE}/${path}.json`, modelUrl = `${HF_BASE}/${path}`;
  const res = await loadVerifiedPair({
    voiceId, want, cfgUrl, pack: null, allowSkip: false,
    loadModel: (skipCache) => loadVerifiedModelForPack(modelUrl, want, skipCache),
  });
  if (!res.ok) return { ok: false, why: res.reject ?? res.why };
  const pair = res.fromCommitted
    ? { cfg: res.cfgEntry.cfg, reject: isMultiSpeaker(res.cfgEntry.cfg) ? 'multi-speaker voice' : null, meta: res.loaded.meta }
    : await persistModelConfigPair(voiceId, modelUrl, cfgUrl, res.cfgEntry, res.loaded.bytes, want, res.loaded.refreshed);
  if (pair.reject) return { ok: false, why: pair.reject };
  const rec = await packOnly(res.loaded.bytes.buffer, pair.cfg, sup.f16, false);
  const verifiedMeta = await finalizePackMeta(res, pair, modelUrl, res.loaded.bytes);
  const n = await writePack(packKey(want, sup.f16, false), rec, verifiedMeta);
  return { ok: n > 0, bytes: n, items: rec.items.length };
}
// E1131 (dev): our own OPFS copy of the phonemizer .data (the same bytes the HTTP cache serves), keyed by its URL.
// Chrome's HTTP disk cache delivers this file in ≈ 125–145 ms on the M1 (E1130 resource timing); OPFS read ≈ 1 GB/s.
// E1134: only for version-pinned URLs (an exact `@x.y.z` in the path, as the default jsDelivr URL
// .../piper-wasm@1.0.0/... has): the bytes behind such a URL never change, and the key is the URL, so a new version is
// a new key. Any other URL (self-hosted, @latest, a range) is fetched over HTTP as before, never copied.
const phonPinned = (url) => { try { const u = new URL(String(url), globalThis.location?.href); return u.protocol === 'https:' && /@\d+\.\d+\.\d+\//.test(u.pathname); } catch (_) { return false; } };
const fnvHex = (s) => { let h = 0x811c9dc5 >>> 0; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; } return h.toString(16).padStart(8, '0'); };
const phonKey = (url) => 'phon-' + fnvHex(url) + '-' + url.length + '.data';
const HTML_OR_ERR_HEAD = /^\s*(?:<!doctype\b|<html\b|<head\b|<body\b|<\?xml\b|\{\s*"error"\b|error\s+\d{3}\b|\d{3}\s+(?:internal|bad|service|gateway|not\s+found|forbidden|unauthorized))/i;
const isNonZeroCtrl = (b) => (b >= 1 && b <= 8) || (b >= 14 && b <= 31);
function hasPlausibleBinaryData(u8) {
  let hasCtrl = false;
  const seen = new Set();
  for (let i = 0; i < u8.length; i++) {
    const b = u8[i];
    if (!hasCtrl && isNonZeroCtrl(b)) hasCtrl = true;
    if (seen.size < 4) seen.add(b);
    if (hasCtrl && seen.size >= 4) return true;
  }
  return false;
}
const MIN_PHON_DATA_BYTES = 1024;
function isValidPhonData(ab) {
  if (!ab || ab.byteLength < MIN_PHON_DATA_BYTES) return false;
  const u8 = new Uint8Array(ab);
  if (!hasPlausibleBinaryData(u8)) return false;
  const head = new TextDecoder().decode(u8.subarray(0, Math.min(u8.length, 64)));
  return !HTML_OR_ERR_HEAD.test(head);
}
async function deletePhonData(url) {
  try {
    const dir = await opfsDir(PACK_DIR, false);
    if (dir) await dir.removeEntry(phonKey(url));
  } catch (_) {}
}
async function readPhonData(url) {
  try {
    const dir = await opfsDir(PACK_DIR, true);
    if (!dir) return null;
    const ab = await (await (await dir.getFileHandle(phonKey(url))).getFile()).arrayBuffer();
    if (isValidPhonData(ab)) return ab;
    await deletePhonData(url);
    return null;
  } catch (_) { return null; }
}
async function writePhonData(url, ab) {
  if (!isValidPhonData(ab)) return -1;
  try {
    const dir = await opfsDir(PACK_DIR, true);
    if (!dir) return -1;
    const fh = await dir.getFileHandle(phonKey(url), { create: true });
    const w = await fh.createWritable();
    await w.write(ab);
    await w.close();
    return ab.byteLength;
  } catch (_) { return -1; }
}
// documented optional addition: fill the .data copy from the HTTP cache (as a first visit's deferred write would)
export async function buildPhonCache(url) {
  const res = await fetchStrict(url);
  const ab = await res.arrayBuffer();
  if (!isValidPhonData(ab)) throw new Error('invalid phonemizer data');
  return { bytes: await writePhonData(url, ab) };
}

const TAP_KEY = Symbol.for('tinyfused.piper.tap');
const CREATE_KEY = Symbol.for('tinyfused.piper.createTap');
const PHON_CHUNK = './piper-o91UDS6e.js'; // the original 1.0.5's own phonemizer chunk, next to its entry module
async function loadPhonemizer() {
  if (typeof import.meta.resolve !== 'function') throw new Error('import.meta.resolve unavailable');
  return import(new URL(PHON_CHUNK, import.meta.resolve('@mintplex-labs/piper-tts-web')).href);
}
// v3 (dev, E730): four gated voices (E427 gate vs ORT per voice; lessac / amy / ryan need the folded-Exp loader path of
// the dev piper.js); the sha256 is of the model bytes the original library downloads for that id.
const ACCEL = {
  'en_US-ljspeech-medium': '6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22',
  'en_US-lessac-medium': '5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f',
  'en_US-amy-medium': 'b3a6e47b57b8c7fbe6a0ce2518161a50f59a9cdd8a50835c02cb02bdd6206c18',
  'en_US-ryan-medium': 'abf4c274862564ed647ba0d2c47f8ee7c9b717d27bdad9219100eb310db4047a',
};
const { HF_BASE, PATH_MAP, INFERENCE_PROGRESS_URL } = O;
const DEFAULT_WASM_PATHS = { onnxWasm: O.ONNX_BASE, piperData: `${O.WASM_BASE}.data`, piperWasm: `${O.WASM_BASE}.wasm` };
let announced = false;
const announce = (s) => { if (!announced) { announced = true; console.info(`tinyfused piper: ${s.path}${s.reason ? ' (' + s.reason + ')' : ''}`); } };

// --- the original's OPFS cache, same semantics (its helpers are not exported from the JS bundle)
let pairVersionSeq = 0;
function nextPairVersion() {
  const r = Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, '0');
  return `${Date.now().toString(36)}-${(++pairVersionSeq).toString(36)}-${r}`;
}
const pairVoiceKey = (voiceId) => `${fnvHex(voiceId)}-${voiceId.length}`;
const pairManifestName = (voiceId) => `pair-${pairVoiceKey(voiceId)}.manifest.json`;
const pairUncertainName = (voiceId) => `pair-${pairVoiceKey(voiceId)}.uncertain.json`;
const pairModelName = (voiceId, ver) => `pair-${pairVoiceKey(voiceId)}-${ver}.onnx`;
const pairCfgName = (voiceId, ver) => `pair-${pairVoiceKey(voiceId)}-${ver}.json`;
function bytesDigest(u8) {
  let h1 = 0x811c9dc5 >>> 0, h2 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < u8.length; i++) {
    const b = u8[i];
    h1 = Math.imul(h1 ^ b, 16777619) >>> 0;
    h2 = Math.imul(h2 ^ (b + i), 2246822519) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}
async function readDirFile(dirName, fileName) {
  try {
    const dir = await opfsDir(dirName, false);
    if (!dir) return void 0;
    return await (await dir.getFileHandle(fileName)).getFile();
  } catch (_) { return void 0; }
}
async function removeDirFile(dirName, fileName) {
  try {
    const dir = await opfsDir(dirName, false);
    if (dir) await dir.removeEntry(fileName);
  } catch (_) {}
}
async function verifyDirFile(dirName, fileName, bytes) {
  try {
    const stored = await readDirFile(dirName, fileName);
    if (!stored || stored.size !== bytes.byteLength) return { ok: false, file: null };
    const ok = bytesEqual(new Uint8Array(await stored.arrayBuffer()), bytes);
    return { ok, file: ok ? stored : null };
  } catch (_) { return { ok: false, file: null }; }
}
async function writeDirFileDetailed(dirName, fileName, bytes) {
  let wrote = false;
  try {
    const dir = await opfsDir(dirName, true);
    if (!dir) return { ok: false, wrote: false, file: null };
    const fh = await dir.getFileHandle(fileName, { create: true });
    const w = await fh.createWritable();
    wrote = true;
    await w.write(new Blob([bytes]));
    await w.close();
  } catch (_) { return { ok: false, wrote, file: null }; }
  const v = await verifyDirFile(dirName, fileName, bytes);
  return { ok: v.ok, wrote: true, file: v.file };
}
async function writeBlob(url, blob) {
  if (!url.match('https://huggingface.co')) return false;
  try {
    const dir = await opfsDir('piper', true);
    if (!dir) return false;
    const file = await dir.getFileHandle(url.split('/').at(-1), { create: true });
    const w = await file.createWritable();
    await w.write(blob);
    await w.close();
    return true;
  } catch (_) { return false; }
}
async function writeBlobDetailed(url, bytes) {
  if (!url.match('https://huggingface.co')) return { ok: false, wrote: false, file: null };
  return writeDirFileDetailed('piper', url.split('/').at(-1), bytes);
}
async function readBlob(url) {
  if (!url.match('https://huggingface.co')) return;
  try {
    const dir = await opfsDir('piper', true);
    if (!dir) return void 0;
    const file = await dir.getFileHandle(url.split('/').at(-1));
    return await file.getFile();
  } catch (_) { return void 0; }
}
async function fetchStrict(url) {
  const res = await fetch(url);
  if (res.status !== 200) throw new Error(`HTTP ${res.status}`);
  return res;
}
function isPlainObject(v) {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v));
}
const isNonNegNum = (v) => typeof v === 'number' && Number.isFinite(v) && v >= 0;
function isMultiSpeaker(cfg) {
  return isPlainObject(cfg?.speaker_id_map) && Object.keys(cfg.speaker_id_map).length > 0;
}
function hasValidAudio(audio) {
  return isPlainObject(audio) && Number.isInteger(audio.sample_rate) && audio.sample_rate >= 8000 && audio.sample_rate <= 384000;
}
function hasValidInference(inf) {
  return isPlainObject(inf) && isNonNegNum(inf.noise_scale) && isNonNegNum(inf.noise_w) && isNonNegNum(inf.length_scale) && inf.length_scale > 0;
}
function hasValidEspeak(espeak) {
  return isPlainObject(espeak) && typeof espeak.voice === 'string' && espeak.voice.trim().length > 0;
}
function hasValidVoiceConfig(cfg) {
  if (!isPlainObject(cfg) || cfg.error != null) return false;
  if (isMultiSpeaker(cfg)) return true;
  if (!hasValidAudio(cfg.audio) || !hasValidInference(cfg.inference) || !hasValidEspeak(cfg.espeak)) return false;
  return cfg.phoneme_id_map === undefined || isPlainObject(cfg.phoneme_id_map);
}
async function parseConfigBlob(blob) {
  const cfg = JSON.parse(await blob.text());
  if (!hasValidVoiceConfig(cfg)) throw new Error('invalid config json');
  return cfg;
}
async function isValidJsonBlob(blob) {
  try { await parseConfigBlob(blob); return true; } catch (_) { return false; }
}
function parseContentLength(headers) {
  const raw = headers?.get?.('Content-Length');
  if (raw === null || raw === undefined || !raw.trim()) return null;
  if (!/^\d+$/.test(raw.trim())) throw new Error('invalid Content-Length');
  return Number(raw.trim());
}
async function readStreamChunks(reader, url, total, callback) {
  const chunks = [];
  let receivedLength = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    receivedLength += value.byteLength ?? value.length;
    callback?.({ url, total, loaded: receivedLength });
  }
  return { chunks, receivedLength };
}
async function readResponseChunks(res, url, contentLength, callback) {
  const total = contentLength ?? 0;
  const reader = res.body?.getReader?.();
  if (reader) return readStreamChunks(reader, url, total, callback);
  if (typeof res.arrayBuffer !== 'function') return { chunks: [], receivedLength: 0 };
  const ab = await res.arrayBuffer();
  if (!ab.byteLength) return { chunks: [], receivedLength: 0 };
  callback?.({ url, total, loaded: ab.byteLength });
  return { chunks: [new Uint8Array(ab)], receivedLength: ab.byteLength };
}
async function fetchBlob(url, callback) {
  const res = await fetchStrict(url);
  const contentLength = parseContentLength(res.headers);
  const { chunks, receivedLength } = await readResponseChunks(res, url, contentLength, callback);
  if (receivedLength === 0) throw new Error('empty download');
  return new Blob(chunks, { type: res.headers?.get?.('Content-Type') ?? void 0 });
}
async function fetchValidatedBlob(url, callback, validate = null, persist = true) {
  const blob = await fetchBlob(url, callback);
  if (validate && !(await validate(blob).catch(() => false))) throw new Error('downloaded asset failed validation');
  if (persist) await writeBlob(url, blob);
  return blob;
}
async function getBlobWithSource(url, callback, validate = null, persist = true) {
  const cached = await readBlob(url);
  if (cached) {
    const ok = validate ? await validate(cached).catch(() => false) : cached.size > 0;
    if (ok) return { blob: cached, fromCache: true };
  }
  return { blob: await fetchValidatedBlob(url, callback, validate, persist), fromCache: false };
}
async function getBlob(url, callback, validate = null) {
  return (await getBlobWithSource(url, callback, validate)).blob;
}
function isOptionalMtime(v) {
  return v == null || (typeof v === 'number' && Number.isFinite(v));
}
function hasValidManifestFields(m) {
  return typeof m.ver === 'string' && m.ver.length > 0 && typeof m.modelFile === 'string' && typeof m.cfgFile === 'string' && typeof m.cfgHash === 'string' && m.cfgHash.length > 0 && isOptionalMtime(m.sharedModelMtime) && isOptionalMtime(m.sharedCfgMtime);
}
function isValidPairManifest(m, voiceId, want) {
  if (!isPlainObject(m) || m.v !== 1 || m.voiceId !== voiceId || m.modelSha !== want) return false;
  if (!Number.isInteger(m.modelSize) || m.modelSize <= 0 || !Number.isInteger(m.cfgSize) || m.cfgSize <= 0) return false;
  return hasValidManifestFields(m);
}
async function readPairManifest(voiceId, want) {
  const f = await readDirFile(PACK_DIR, pairManifestName(voiceId));
  if (!f) return null;
  try {
    const m = JSON.parse(await f.text());
    return isValidPairManifest(m, voiceId, want) ? m : null;
  } catch (_) { return null; }
}
async function hasUncertainLegacy(voiceId) {
  return Boolean(await readDirFile(PACK_DIR, pairUncertainName(voiceId)));
}
async function markLegacyUncertain(voiceId) {
  const bytes = new TextEncoder().encode(JSON.stringify({ v: 1, voiceId, uncertain: true }));
  await writeDirFileDetailed(PACK_DIR, pairUncertainName(voiceId), bytes);
}
async function clearLegacyUncertain(voiceId) {
  await removeDirFile(PACK_DIR, pairUncertainName(voiceId));
}
async function readCommittedConfig(manifest) {
  const cf = await readDirFile(PACK_DIR, manifest.cfgFile);
  if (!cf || cf.size !== manifest.cfgSize) return null;
  const bytes = new Uint8Array(await cf.arrayBuffer());
  if (bytes.byteLength !== manifest.cfgSize || bytesDigest(bytes) !== manifest.cfgHash) return null;
  try { return { cfg: await parseConfigBlob(new Blob([bytes])), bytes }; } catch (_) { return null; }
}
function voiceUrls(voiceId) {
  const path = PATH_MAP[voiceId];
  return path ? { modelUrl: `${HF_BASE}/${path}`, cfgUrl: `${HF_BASE}/${path}.json` } : null;
}
function sharedMtimeOf(file) {
  return typeof file?.lastModified === 'number' ? file.lastModified : null;
}
function sharedMtimeMatches(recorded, file) {
  return recorded == null || sharedMtimeOf(file) === recorded;
}
async function sharedConfigMatches(cfgUrl, manifest) {
  const sf = await readBlob(cfgUrl);
  if (!sf || sf.size !== manifest.cfgSize || !sharedMtimeMatches(manifest.sharedCfgMtime, sf)) return false;
  const bytes = new Uint8Array(await sf.arrayBuffer());
  return bytes.byteLength === manifest.cfgSize && bytesDigest(bytes) === manifest.cfgHash;
}
async function hasCommittedModelFile(manifest) {
  const mf = await readDirFile(PACK_DIR, manifest.modelFile);
  return Boolean(mf && mf.size === manifest.modelSize);
}
async function readSharedModelForManifest(modelUrl, manifest, want, pack, allowSkip) {
  const sf = await readBlob(modelUrl);
  if (!sf || sf.size !== manifest.modelSize || !sharedMtimeMatches(manifest.sharedModelMtime, sf)) return null;
  if (allowSkip && shouldSkipModelRead(pack, want, sf)) {
    return { modelBlob: sf, bytes: null, skipModel: true, got: pack.meta.sha, meta: pack.meta, refreshed: false };
  }
  const bytes = new Uint8Array(await sf.arrayBuffer());
  if (bytes.byteLength !== manifest.modelSize) return null;
  const got = await sha256(bytes);
  if (got !== want) return null;
  return { modelBlob: sf, bytes, skipModel: false, got, meta: fileMeta(sf, want, bytes.byteLength), refreshed: false };
}
async function invalidateStalePair(voiceId, manifest) {
  await removeDirFile(PACK_DIR, pairManifestName(voiceId));
  await cleanupStagedPair(manifest.modelFile, manifest.cfgFile);
}
async function readCommittedOnce(voiceId, want, urls, pack, allowSkip) {
  const manifest = await readPairManifest(voiceId, want);
  if (!manifest) return { manifest: null, pair: null };
  if (!(await sharedConfigMatches(urls.cfgUrl, manifest))) return { manifest, pair: null };
  const cfg = await readCommittedConfig(manifest);
  if (!cfg || !(await hasCommittedModelFile(manifest))) return { manifest, pair: null };
  const model = await readSharedModelForManifest(urls.modelUrl, manifest, want, pack, allowSkip);
  return { manifest, pair: model ? { manifest, cfg: cfg.cfg, cfgBytes: cfg.bytes, model } : null };
}
async function readCommittedPair(voiceId, want, pack = null, allowSkip = true) {
  const urls = voiceUrls(voiceId);
  if (!urls) return null;
  for (let attempt = 0; attempt < 2; attempt++) {
    const { manifest, pair } = await readCommittedOnce(voiceId, want, urls, pack, allowSkip);
    if (!manifest) return null;
    if (pair) return pair;
    const latest = await readPairManifest(voiceId, want);
    if (!latest || latest.ver === manifest.ver) {
      if (latest) await invalidateStalePair(voiceId, manifest);
      return null;
    }
  }
  return null;
}
async function readConfigEntry(cfgUrl, skipCache = false) {
  const entry = skipCache
    ? { blob: await fetchValidatedBlob(cfgUrl, undefined, isValidJsonBlob, false), fromCache: false }
    : await getBlobWithSource(cfgUrl, undefined, isValidJsonBlob, false);
  const bytes = new Uint8Array(await entry.blob.arrayBuffer());
  const cfg = await parseConfigBlob(entry.blob);
  return { ...entry, bytes, cfg };
}
async function legacyConfigUnchanged(cfgUrl, cfgBytes) {
  const after = await readBlob(cfgUrl);
  if (!after || after.size !== cfgBytes.byteLength) return false;
  return bytesEqual(new Uint8Array(await after.arrayBuffer()), cfgBytes);
}
async function resolveLegacySnapshot(voiceId, want, cfgUrl, cfgEntry, loaded, pack, allowSkip) {
  if (loaded.refreshed || !cfgEntry.fromCache) return { cfgEntry, loaded, manifest: null, fromCommitted: false };
  const committed = await readCommittedPair(voiceId, want, pack, allowSkip);
  if (committed) {
    return { cfgEntry: { cfg: committed.cfg, bytes: committed.cfgBytes, fromCache: true }, loaded: committed.model, manifest: committed.manifest, fromCommitted: true };
  }
  if (await legacyConfigUnchanged(cfgUrl, cfgEntry.bytes)) return { cfgEntry, loaded, manifest: null, fromCommitted: false };
  return null;
}
async function loadPairAttempt({ voiceId, want, cfgUrl, pack, allowSkip, loadModel, onCfg }) {
  const committed = await readCommittedPair(voiceId, want, pack, allowSkip);
  if (committed) {
    onCfg?.(committed.cfg, true);
    return { done: true, ok: true, cfgEntry: { cfg: committed.cfg, bytes: committed.cfgBytes, fromCache: true }, loaded: committed.model, manifest: committed.manifest, fromCommitted: true };
  }
  const uncertain = await hasUncertainLegacy(voiceId);
  const cfgEntry = await readConfigEntry(cfgUrl, uncertain);
  onCfg?.(cfgEntry.cfg, false);
  if (!cfgEntry.fromCache && isMultiSpeaker(cfgEntry.cfg)) return { done: true, ok: false, reject: 'multi-speaker voice' };
  const loaded = await loadModel(uncertain);
  if (loaded.got !== want) return { done: true, ok: false, why: 'sha', got: loaded.got };
  const resolved = await resolveLegacySnapshot(voiceId, want, cfgUrl, cfgEntry, loaded, pack, allowSkip);
  return resolved ? { done: true, ok: true, ...resolved } : { done: false };
}
async function loadVerifiedPair(opts) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const res = await loadPairAttempt(opts);
    if (res.done) return res;
  }
  const cfgEntry = await readConfigEntry(opts.cfgUrl, true);
  opts.onCfg?.(cfgEntry.cfg, false);
  if (isMultiSpeaker(cfgEntry.cfg)) return { ok: false, reject: 'multi-speaker voice' };
  const loaded = await opts.loadModel(true);
  if (loaded.got !== opts.want) return { ok: false, why: 'sha', got: loaded.got };
  return { ok: true, cfgEntry, loaded, manifest: null, fromCommitted: false };
}
async function resolveRefreshedConfig(cfgUrl, cfgEntry) {
  if (!cfgEntry.fromCache) return { cfg: cfgEntry.cfg, bytes: cfgEntry.bytes, oldBytes: null };
  const blob = await fetchValidatedBlob(cfgUrl, undefined, isValidJsonBlob, false);
  const bytes = new Uint8Array(await blob.arrayBuffer());
  return { cfg: await parseConfigBlob(blob), bytes, oldBytes: cfgEntry.bytes };
}
async function cleanupStagedPair(modelFile, cfgFile) {
  await removeDirFile(PACK_DIR, modelFile);
  await removeDirFile(PACK_DIR, cfgFile);
}
async function mirrorLegacyPair(modelUrl, cfgUrl, cfgBytes, oldCfgBytes, modelBytes) {
  const cfgRes = await writeBlobDetailed(cfgUrl, cfgBytes);
  if (!cfgRes.ok) return { ok: false, uncertain: cfgRes.wrote };
  const modelRes = await writeBlobDetailed(modelUrl, modelBytes);
  if (modelRes.ok) return { ok: true, uncertain: false, cfgFile: cfgRes.file, modelFile: modelRes.file };
  if (!modelRes.wrote) {
    if (oldCfgBytes) await writeBlob(cfgUrl, new Blob([oldCfgBytes]));
    return { ok: false, uncertain: false };
  }
  return { ok: false, uncertain: true };
}
async function pruneOldPairVersion(voiceId, ver, prevManifest) {
  const dropVer = prevManifest ? prevManifest.prevVer : null;
  if (dropVer && dropVer !== ver && dropVer !== prevManifest.ver) {
    await cleanupStagedPair(pairModelName(voiceId, dropVer), pairCfgName(voiceId, dropVer));
  }
}
async function publishPairManifest(voiceId, ver, prevManifest, files, sizes, want, sharedMtimes) {
  const manifest = {
    v: 1, ver, prevVer: prevManifest ? prevManifest.ver : null, voiceId, modelSha: want,
    modelSize: sizes.modelSize, cfgHash: sizes.cfgHash, cfgSize: sizes.cfgSize,
    modelFile: files.modelFile, cfgFile: files.cfgFile,
    sharedModelMtime: sharedMtimes.model, sharedCfgMtime: sharedMtimes.cfg,
  };
  const mBytes = new TextEncoder().encode(JSON.stringify(manifest));
  const res = await writeDirFileDetailed(PACK_DIR, pairManifestName(voiceId), mBytes);
  if (!res.ok) return false;
  await clearLegacyUncertain(voiceId);
  await pruneOldPairVersion(voiceId, ver, prevManifest);
  return true;
}
async function abortStagedCommit(voiceId, modelFile, cfgFile, markUncertain) {
  await cleanupStagedPair(modelFile, cfgFile);
  if (markUncertain) await markLegacyUncertain(voiceId);
  return { meta: null };
}
async function stageVersionedPair(modelFile, cfgFile, modelBytes, cfgBytes) {
  const stagedCfg = await writeDirFileDetailed(PACK_DIR, cfgFile, cfgBytes);
  if (!stagedCfg.ok) return null;
  const stagedModel = await writeDirFileDetailed(PACK_DIR, modelFile, modelBytes);
  return stagedModel.ok ? stagedModel : null;
}
async function commitRefreshedPair(voiceId, modelUrl, cfgUrl, cfgBytes, oldCfgBytes, modelBytes, want) {
  const prevManifest = await readPairManifest(voiceId, want);
  const ver = nextPairVersion();
  const modelFile = pairModelName(voiceId, ver), cfgFile = pairCfgName(voiceId, ver);
  const stagedModel = await stageVersionedPair(modelFile, cfgFile, modelBytes, cfgBytes);
  if (!stagedModel) return abortStagedCommit(voiceId, modelFile, cfgFile, false);
  const legacy = await mirrorLegacyPair(modelUrl, cfgUrl, cfgBytes, oldCfgBytes, modelBytes);
  if (!legacy.ok) return abortStagedCommit(voiceId, modelFile, cfgFile, legacy.uncertain);
  const sizes = { modelSize: modelBytes.byteLength, cfgHash: bytesDigest(cfgBytes), cfgSize: cfgBytes.byteLength };
  const sharedMtimes = { model: sharedMtimeOf(legacy.modelFile), cfg: sharedMtimeOf(legacy.cfgFile) };
  const ok = await publishPairManifest(voiceId, ver, prevManifest, { modelFile, cfgFile }, sizes, want, sharedMtimes);
  if (!ok) return abortStagedCommit(voiceId, modelFile, cfgFile, false);
  return { meta: fileMeta(legacy.modelFile, want, modelBytes.byteLength) };
}
async function persistModelConfigPair(voiceId, modelUrl, cfgUrl, cfgEntry, modelBytes, want, refreshed) {
  if (!refreshed) {
    if (isMultiSpeaker(cfgEntry.cfg)) return { cfg: cfgEntry.cfg, reject: 'multi-speaker voice', meta: null };
    if (!cfgEntry.fromCache) {
      const cfgRes = await writeBlobDetailed(cfgUrl, cfgEntry.bytes);
      if (!cfgRes.ok && cfgRes.wrote) await markLegacyUncertain(voiceId);
    }
    return { cfg: cfgEntry.cfg, reject: null, meta: null };
  }
  const fresh = await resolveRefreshedConfig(cfgUrl, cfgEntry);
  if (isMultiSpeaker(fresh.cfg)) return { cfg: fresh.cfg, reject: 'multi-speaker voice', meta: null };
  const committed = await commitRefreshedPair(voiceId, modelUrl, cfgUrl, fresh.bytes, fresh.oldBytes, modelBytes, want);
  return { cfg: fresh.cfg, reject: null, meta: committed.meta };
}
// --- verbatim behaviour of the original's pcm2wav and splitIntoChunks
function pcm2wav(buffer, numChannels, sampleRate) { const n = buffer.length, H = 44; const view = new DataView(new ArrayBuffer(n * numChannels * 2 + H));
  view.setUint32(0, 1179011410, true); view.setUint32(4, view.buffer.byteLength - 8, true); view.setUint32(8, 1163280727, true); view.setUint32(12, 544501094, true); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, numChannels, true); view.setUint32(24, sampleRate, true); view.setUint32(28, numChannels * 2 * sampleRate, true); view.setUint16(32, numChannels * 2, true); view.setUint16(34, 16, true); view.setUint32(36, 1635017060, true); view.setUint32(40, 2 * n, true);
  let p = H; for (let i = 0; i < n; i++) { const v = buffer[i]; if (v >= 1) view.setInt16(p, 32767, true); else if (v <= -1) view.setInt16(p, -32768, true); else view.setInt16(p, v * 32768 | 0, true); p += 2; } return view.buffer; }
const MAX_CHUNK_LENGTH = 400;
function splitLongSentence(sentence, maxLength, chunks) {
  let piece = '';
  for (const word of sentence.split(/\s+/)) {
    if ((piece + ' ' + word).trim().length > maxLength) {
      const p = piece.trim(); if (p) chunks.push(p); piece = word;
    } else piece = piece ? `${piece} ${word}` : word;
  }
  return piece;
}
function splitIntoChunks(text, maxLength = MAX_CHUNK_LENGTH) {
  const trimmed = text.trim(); if (!trimmed) return []; if (trimmed.length <= maxLength) return [trimmed];
  const sentences = trimmed.match(/[^.!?…\n]+[.!?…]*\s*/g) ?? [trimmed]; const chunks = []; let current = '';
  const push = () => { const c = current.trim(); if (c) chunks.push(c); current = ''; };
  for (const sentence of sentences) {
    if ((current + sentence).length > maxLength) push();
    current = sentence.length > maxLength ? splitLongSentence(sentence, maxLength, chunks) : current + sentence;
  }
  push(); return chunks;
}
function concatFloat32(pcms) {
  const total = pcms.reduce((s, p) => s + p.length, 0), merged = new Float32Array(total);
  let off = 0; for (const p of pcms) { merged.set(p, off); off += p.length; }
  return merged;
}
function restoreTapCreateHook(IS, state) {
  if (IS.create === state.wrap) {
    try {
      if (state.hadOwn) Object.defineProperty(IS, 'create', state.desc);
      else delete IS.create;
    } catch (_) {}
  }
  const td = Object.getOwnPropertyDescriptor(IS, CREATE_KEY);
  if (td && td.value === state) {
    try { delete IS[CREATE_KEY]; } catch (_) {}
  }
}
function installTapCreateHook(IS) {
  const hadOwn = Object.hasOwn(IS, 'create');
  const desc = hadOwn ? Object.getOwnPropertyDescriptor(IS, 'create') : null;
  const create0 = IS.create, listeners = new Set();
  const wrap = async function (arg, ...rest) {
    for (const l of listeners) l.onStart();
    const s = await create0.call(this, arg, ...rest);
    if (isArrayBuffer(arg) || ArrayBuffer.isView(arg)) for (const l of listeners) l.onDone(s, arg);
    return s;
  };
  const state = { hadOwn, desc, wrap, listeners };
  try {
    IS.create = wrap;
    if (IS.create !== wrap) throw new TypeError('Cannot assign InferenceSession.create');
    Object.defineProperty(IS, CREATE_KEY, { value: state, configurable: true, writable: false, enumerable: false });
  } catch (e) { restoreTapCreateHook(IS, state); throw e; }
  return state;
}
function acquireTapCreateHook(IS, onStart, onDone) {
  let state = Object.hasOwn(IS, CREATE_KEY) ? IS[CREATE_KEY] : null;
  if (!state || IS.create !== state.wrap) state = installTapCreateHook(IS);
  const entry = { onStart, onDone };
  state.listeners.add(entry);
  return () => {
    state.listeners.delete(entry);
    if (state.listeners.size === 0) restoreTapCreateHook(IS, state);
  };
}
function restoreTapRunHook(P, state) {
  if (P.run === state.wrap) {
    try {
      if (state.hadOwnRun) Object.defineProperty(P, 'run', state.runDesc);
      else delete P.run;
    } catch (_) {}
  }
  const td = Object.getOwnPropertyDescriptor(P, TAP_KEY);
  if (td && td.value === state.map) {
    try { delete P[TAP_KEY]; } catch (_) {}
  }
}
function bindTapMapLifecycle(P, state, map) {
  let count = 0;
  const dec = () => { if (count > 0 && --count === 0) restoreTapRunHook(P, state); };
  const reg = typeof FinalizationRegistry === 'function' ? new FinalizationRegistry(dec) : null;
  map._attach = (session, fn) => {
    if (!map.has(session)) { count++; reg?.register(session, null, session); }
    map.set(session, fn);
  };
  map._detach = (session) => {
    if (!map.delete(session)) return;
    reg?.unregister(session);
    dec();
  };
}
function ensureTapRunHook(ort) {
  const P = ort.InferenceSession.prototype;
  if (P[TAP_KEY]) return P[TAP_KEY];
  const hadOwnRun = Object.hasOwn(P, 'run');
  const runDesc = hadOwnRun ? Object.getOwnPropertyDescriptor(P, 'run') : null;
  const run0 = P.run, map = new WeakMap();
  const wrap = function (feeds, ...rest) { const h = map.get(this); return h ? h(this, feeds, rest, run0) : run0.call(this, feeds, ...rest); };
  const state = { hadOwnRun, runDesc, wrap, map };
  try {
    P.run = wrap;
    if (P.run !== wrap) throw new TypeError('Cannot assign InferenceSession.prototype.run');
    Object.defineProperty(P, TAP_KEY, { value: map, configurable: true, writable: false, enumerable: false });
  } catch (e) { restoreTapRunHook(P, state); throw e; }
  bindTapMapLifecycle(P, state, map);
  return map;
}
function dispatchXhrLoad(x, d) {
  const buf = d.buf.slice(0), n = buf.byteLength;
  for (const [k, v] of [['readyState', 4], ['status', 200], ['statusText', 'OK'], ['response', buf], ['responseURL', d.url]])
    Object.defineProperty(x, k, { value: v, configurable: true });
  setTimeout(() => {
    const ev = { type: 'load', lengthComputable: true, loaded: n, total: n, target: x };
    x.onprogress?.(ev); x.onreadystatechange?.(ev); x.onload?.(ev); x.onloadend?.(ev);
  }, 0);
}
function isMatchingGet(m, u, targetUrl) {
  try { return String(m).toUpperCase() === 'GET' && new URL(String(u), location.href).href === targetUrl; }
  catch (_) { return false; }
}
function shouldSkipModelRead(pack, want, modelBlob) {
  const pm = pack && pack.meta;
  return !!pm && pm.sha === want && modelBlob.size === pm.size && typeof modelBlob.lastModified === 'number' && modelBlob.lastModified === pm.lastModified;
}
function dropGpuHandles(handles) {
  handles.ttsP?.then((t) => { try { t.release(); } catch (_) {} }, () => {});
  handles.devP?.then((d) => { try { d.destroy(); } catch (_) {} }, () => {});
}
const abByteLength = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength').get;
function isArrayBuffer(arg) {
  try { abByteLength.call(arg); return true; } catch { return false; }
}
function bytesViewOf(arg) {
  return isArrayBuffer(arg) ? new Uint8Array(arg) : new Uint8Array(arg.buffer, arg.byteOffset, arg.byteLength);
}
const SAFE_REASON_STRINGS = new Set([
  'tap multi-chunk length unknown before start',
  'unsupported tap feeds',
  'phonemizer returned no ids',
  'GPU device lost',
]);
function safeErrorName(e) {
  const name = e?.name;
  return typeof name === 'string' && /^[A-Za-z0-9_]{1,40}$/.test(name) ? name : 'Error';
}
function safeReason(e) {
  const text = typeof e === 'string' ? e : (typeof e?.message === 'string' ? e.message : '');
  if (SAFE_REASON_STRINGS.has(text) || /^at most \d+ ids per call$/.test(text)) return text;
  return safeErrorName(e);
}
const SAFE_LOST_REASONS = new Set(['destroyed', 'unknown']);
function safeLostReason(info, debug = false) {
  if (debug) return lostReason(info);
  if (info instanceof GpuWorkError) return 'GPU work refused (WebGPU refused a call of this engine, or of another one on the same GPUDevice)';
  const kind = SAFE_LOST_REASONS.has(info?.reason) ? info.reason : 'unknown';
  return `GPU device lost (${kind})`;
}
const KNOWN_DISABLE_TOKENS = new Set([
  'embeddings', 'rerank', 'asr', 'tts', 'audio', 'vision', 'ocr', 'nlp',
  '@huggingface/transformers', 'kokoro-js', 'parakeet.js', '@mintplex-labs/piper-tts-web',
  '@tinyfused/transformers', '@tinyfused/kokoro', '@tinyfused/parakeet', '@tinyfused/piper-tts-web',
  'transformers', 'transformers-js', 'kokoro', 'parakeet', 'parakeet-js', 'piper', 'piper-tts-web',
]);
const DISABLE_IDS = new Set(['piper', 'piper-tts-web', '@tinyfused/piper-tts-web', '@mintplex-labs/piper-tts-web', 'tts']);
const GLOBAL_DISABLE_ON = new Set(['1', 'true', 'yes', 'on', 'all', '*']);
const GLOBAL_DISABLE_OFF = new Set(['', '0', 'false', 'no', 'off']);
const SCALAR_OFF = new Set([undefined, null, false, 0]);
const SCALAR_ON = new Set([true, 1]);
function matchesIdList(v, allowAll) {
  if (Array.isArray(v)) return v.some((x) => typeof x === 'string' && matchesIdList(x, allowAll));
  if (typeof v !== 'string') return false;
  return v.split(',').some((s) => {
    const k = s.trim().toLowerCase();
    return (allowAll && (k === 'all' || k === '*')) || DISABLE_IDS.has(k);
  });
}
function parseDisableList(v) {
  let matched = false;
  for (const part of v.split(',')) {
    const k = part.trim().toLowerCase();
    if (!k || !KNOWN_DISABLE_TOKENS.has(k)) return 'disabled: invalid TINYFUSED_DISABLE';
    if (DISABLE_IDS.has(k)) matched = true;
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
function globalDisableReason() {
  try {
    return disableReasonForValue(globalThis.TINYFUSED_DISABLE) || disableReasonForValue(globalThis.process?.env?.TINYFUSED_DISABLE);
  } catch (_) { return 'disabled: TINYFUSED_DISABLE'; }
}
function globalExcludeReason() {
  try {
    const excluded = matchesIdList(globalThis.TINYFUSED_EXCLUDE, true) || matchesIdList(globalThis.process?.env?.TINYFUSED_EXCLUDE, true);
    return excluded ? 'excluded: TINYFUSED_EXCLUDE' : null;
  } catch (_) { return 'excluded: TINYFUSED_EXCLUDE'; }
}
function piperDisableReason() {
  return globalDisableReason() || globalExcludeReason();
}
function piperStartFailure(e) {
  const err = new Error(`tinyfused piper: the accelerated path failed after synthesis started (${safeReason(e)}); the original was not rerun`, { cause: e });
  err.name = 'TinyfusedError';
  return err;
}
function hasTapFeeds(feeds) { return Boolean(feeds && !feeds.sid && feeds.scales && feeds.input); }
function tapIdsReason(feeds) {
  if (!hasTapFeeds(feeds)) return 'unsupported tap feeds';
  const ids = feeds.input.data;
  if (!ids || ids.length === 0) return 'phonemizer returned no ids';
  if (ids.length > MAXT) return `at most ${MAXT} ids per call`;
  return null;
}
function validateChunkIds(idList) {
  for (const ids of idList) {
    if (!ids || ids.length === 0) return new Error('phonemizer returned no ids');
    if (ids.length > MAXT) return new Error(`at most ${MAXT} ids per call`);
  }
  return null;
}
const sha256 = async (buf) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join('');

export class TtsSession {
  static WASM_LOCATIONS = DEFAULT_WASM_PATHS;
  // The original's singleton: a second constructor call returns this instance (voiceId / progress updated, model kept).
  // tinyfused relies on it: one session = one tap window at a time (see #answerData).
  static _instance = null;
  ready = false; voiceId = 'en_US-hfc_female-medium'; waitReady = false;
  #progress; #logger; #wasmPaths = DEFAULT_WASM_PATHS; #orig = null; #origVoice = null; #tapHook = null; #tts = null; #cfg = null; #phon = null; #lock = Promise.resolve(); #tap = false; #tapStat = null; #tapData = null; #debug = false; #initP = null; #initVoice = null; #activeVoice = null; #initFailed = false; #initDisabled = false; #gen = 0;
  // types/piper-tts-web.d.ts TinyfusedState: path and reason change together, through #setPath only; accelerated follows path.
  tinyfused = { path: 'pending', accelerated: false, reason: null, calls: { accelerated: 0, original: 0 }, fallbacks: [] };
  #setPath(path, reason) { Object.assign(this.tinyfused, { path, accelerated: path === 'tinyfused-webgpu' || path === 'tinyfused-tap', reason }); }
  // One declared destructured parameter, matching upstream @mintplex-labs/piper-tts-web@1.0.5 (TtsSession.length === 1;
  // throws TypeError on omitted or null options, and preserves default voiceId on {}).
  #reuseSingleton(voiceId, progress, logger) {
    logger?.('Reusing session for TTS!');
    this.voiceId = voiceId ?? this.voiceId;
    if (progress) this.#progress = progress;
    return this;
  }
  constructor({ voiceId, progress, logger, wasmPaths, tinyfused }) {
    if (TtsSession._instance) return TtsSession._instance.#reuseSingleton(voiceId, progress, logger);
    logger?.('New session'); this.#logger = logger; this.voiceId = voiceId ?? this.voiceId; this.#progress = progress; this.#debug = tinyfused?.debug === true;
    this.#wasmPaths = wasmPaths ?? DEFAULT_WASM_PATHS; this._opts = { voiceId: this.voiceId, progress, logger, wasmPaths };
    this.waitReady = this.#startInit();
    this.#logger?.(`Loaded WASMPaths at: ${this.#debug ? JSON.stringify(this.#wasmPaths) : 'configured'}`);
    TtsSession._instance = this; return this;
  }
  static async create(options) { const s = new TtsSession(options); await s.waitReady; return s; }
  // The original library: always isolated privately (never trust foreign O.TtsSession._instance.voiceId).
  #createOriginalSession(vid) {
    const existing = Object.hasOwn(O.TtsSession, '_instance') ? O.TtsSession._instance : null;
    const privP = this.#startPrivateOrigCreate(vid);
    if (!privP && existing) throw new Error('tinyfused piper: cannot isolate original session');
    return privP ?? O.TtsSession.create({ ...this._opts, voiceId: vid, progress: this.#progress });
  }
  async #original(vid = this.#activeVoice ?? this.#initVoice ?? this.voiceId) {
    if (this.#orig && this.#origVoice === vid) return this.#orig;
    this.#orig = await this.#createOriginalSession(vid);
    this.#origVoice = vid;
    return this.#orig;
  }
  async #toOriginal(reason, vid = this.#activeVoice ?? this.#initVoice ?? this.voiceId) { // for all calls: init could not accelerate this session
    await this.#original(vid);
    this.#setPath('original', reason); announce(this.tinyfused);
  }
  // A lost device or refused GPU work is the one lasting change of an accelerated session. Our model is dropped, so no
  // later call reaches it, and its buffers, device, and tap hooks are cleaned up.
  #endsWith(tts) {
    const gen = ++this.#gen;
    deviceEnd(tts.device).then((info) => {
      if (gen !== this.#gen || this.#tts !== tts) {
        try { tts.release(); } catch (_) {}
        try { tts.device.destroy(); } catch (_) {}
        return;
      }
      this.#teardownTap(tts);
      this.#setPath('original', safeLostReason(info, this.#debug));
    });
  }
  // Any other failure, such as a part of the text that is too long, says nothing about the next call.
  #noteFailure(e) {
    const { fallbacks } = this.tinyfused;
    if (fallbacks.length < 50) fallbacks.push('accelerated call failed: ' + safeReason(e));
  }
  #noteDisabled(reason = 'disabled: TINYFUSED_DISABLE') {
    const { fallbacks } = this.tinyfused;
    if (fallbacks.length < 50) fallbacks.push(reason);
  }
  #mark(n) { if (this.#debug) { try { performance.mark('e998:' + n); } catch (_) {} } }
  #startPhonAndDevice(sup) {
    const wp = this.#wasmPaths;
    const wmodP = fetchStrict(wp.piperWasm).then((r) => r.arrayBuffer()).then((b) => WebAssembly.compile(b)).then((x) => { this.#mark('phon_wasm'); return x; });
    let phonSrc = 'http';
    const httpData = async () => {
      const ab = await (await fetchStrict(wp.piperData)).arrayBuffer();
      if (!isValidPhonData(ab)) throw new Error('invalid phonemizer data');
      return ab;
    };
    const dataP = (!phonPinned(wp.piperData) ? httpData() : readPhonData(wp.piperData).then((b) => { if (b) { phonSrc = 'opfs'; return b; } phonSrc = 'http-miss'; return httpData(); }))
      .then((x) => { this.#mark('phon_data'); return x; });
    const ad = sup.adapter;
    const devP = ad.requestDevice({ requiredFeatures: sup.f16 ? ['shader-f16'] : [], requiredLimits: { maxComputeWorkgroupStorageSize: ad.limits.maxComputeWorkgroupStorageSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize } });
    wmodP.catch(() => {}); dataP.catch(() => {}); devP.catch(() => {});
    return { wp, wmodP, dataP, devP, getPhonSrc: () => phonSrc };
  }
  #scheduleDeferredWrites(wp, key, tts, dataBuf, phonSrc, verifiedMeta) {
    if (phonSrc === 'http-miss') setTimeout(() => { writePhonData(wp.piperData, dataBuf); }, 6000)?.unref?.();
    if (tts.packRec) {
      const r = tts.packRec; tts.packRec = null;
      setTimeout(async () => { const n = await writePack(key, r, verifiedMeta); if (n > 0) this.tinyfused.prunedPacks = await pruneStalePacks(); }, 5000)?.unref?.();
    }
  }
  async #loadPhonemizerSafe() {
    try { const { createPiperPhonemize } = await loadPhonemizer(); return { create: createPiperPhonemize, err: null }; }
    catch (e) { return { create: null, err: safeReason(e) }; }
  }
  #launchPiperBuild(pack, loaded, want, cfgCopy, devP) {
    const modelLoader = async () => {
      if (loaded.bytes) return loaded.bytes.buffer;
      const u8 = new Uint8Array(await loaded.modelBlob.arrayBuffer());
      if ((await sha256(u8)) !== want) throw new Error('model bytes differ from the gated model');
      return u8.buffer;
    };
    const base = pack
      ? createPiper({ pack, config: cfgCopy, devicePromise: devP, modelLoader, debug: this.#debug })
      : createPiper({ modelBuf: loaded.bytes.buffer, config: cfgCopy, devicePromise: devP, debug: this.#debug });
    const ttsP = base.then((x) => { this.#mark('createPiper'); return x; });
    ttsP.catch(() => {});
    ttsP.then((t) => {
      const a = performance.now();
      return t.prewarm().then(() => { this.#mark('prewarm'); this.tinyfused.prewarmMs = +(performance.now() - a).toFixed(1); this.tinyfused.prewarmFreedBytes = 0; });
    }).catch(() => {});
    return ttsP;
  }
  async #loadVerifiedModel(url, want, pack, skipCache = false) {
    if (!skipCache) {
      const cached = await readBlob(url);
      if (cached && cached.size > 0) {
        if (shouldSkipModelRead(pack, want, cached)) {
          this.#mark('model_skip'); this.tinyfused.modelRead = 'skipped';
          return { modelBlob: cached, bytes: null, skipModel: true, got: pack.meta.sha, meta: pack.meta, refreshed: false };
        }
        const cachedBytes = new Uint8Array(await cached.arrayBuffer());
        if ((await sha256(cachedBytes)) === want) {
          this.#mark('model_read'); this.tinyfused.modelRead = 'read';
          return { modelBlob: cached, bytes: cachedBytes, skipModel: false, got: want, meta: fileMeta(cached, want, cachedBytes.byteLength), refreshed: false };
        }
      }
    }
    const modelBlob = await fetchBlob(url, this.#progress);
    this.#mark('model_blob'); this.#mark('model_read'); this.tinyfused.modelRead = 'read';
    const bytes = new Uint8Array(await modelBlob.arrayBuffer());
    this.#mark('model_bytes');
    const got = await sha256(bytes);
    this.#mark('sha256');
    return { modelBlob, bytes, skipModel: false, got, meta: null, refreshed: true };
  }
  async #buildAndVerify(sup, vid, path, want, devP, setTtsP) {
    const cfgUrl = `${HF_BASE}/${path}.json`, modelUrl = `${HF_BASE}/${path}`;
    const key = packKey(want, sup.f16, false);
    const pack = await readPack(key, { f16: sup.f16, decF32: false });
    this.#mark(pack ? 'pack_hit' : 'pack_miss');
    const res = await loadVerifiedPair({
      voiceId: vid, want, cfgUrl, pack, allowSkip: true,
      loadModel: (skipCache) => this.#loadVerifiedModel(modelUrl, want, pack, skipCache),
      onCfg: (cfg) => { this.#cfg = cfg; this.#mark('cfg'); },
    });
    if (!res.ok) return { reject: res.reject ?? ('model bytes differ from the gated model (sha256 ' + res.got.slice(0, 12) + ')') };
    const loaded = res.loaded;
    if (res.fromCommitted) {
      this.#mark(loaded.skipModel ? 'model_skip' : 'model_read');
      this.tinyfused.modelRead = loaded.skipModel ? 'skipped' : 'read';
    }
    const pair = res.fromCommitted
      ? { cfg: res.cfgEntry.cfg, reject: isMultiSpeaker(res.cfgEntry.cfg) ? 'multi-speaker voice' : null, meta: loaded.meta }
      : await persistModelConfigPair(vid, modelUrl, cfgUrl, res.cfgEntry, loaded.bytes, want, loaded.refreshed);
    this.#cfg = pair.cfg;
    if (pair.reject) return { reject: pair.reject };
    if (loaded.refreshed) loaded.meta = pair.meta;
    const ttsP = this.#launchPiperBuild(pack, loaded, want, JSON.parse(JSON.stringify(this.#cfg)), devP);
    setTtsP(ttsP);
    return { key, modelMeta: loaded.meta, ttsP };
  }
  #finishAcceleratedInit(tts, wmod, dataBuf, create, wp, key, phonSrc, verifiedMeta) {
    this.#phon = { create, wmod, dataBuf, wp };
    this.#tts = tts; this.#setPath('tinyfused-webgpu', null);
    this.tinyfused.packCache = tts.packHit ? 'hit' : 'miss';
    this.tinyfused.phonData = phonSrc;
    this.#scheduleDeferredWrites(wp, key, tts, dataBuf, phonSrc, verifiedMeta);
    this.tinyfused.f16 = tts.device.features.has('shader-f16'); announce(this.tinyfused);
    this.#endsWith(tts);
  }
  #resetForReinit() {
    this.#gen++;
    this.#teardownTap(this.#tts);
    this.#orig = null;
    this.#origVoice = null;
    this.#activeVoice = null;
    this.#phon = null;
    this.#cfg = null;
    this.#tapData = null;
    this.#initDisabled = false;
    this.#setPath('pending', null);
  }
  async #runInit(vid, isReinit) {
    if (isReinit) this.#resetForReinit();
    try {
      await this.#initOnce(vid);
      this.#activeVoice = vid;
    } catch (e) {
      this.#activeVoice = null;
      this.#setPath('pending', 'init failed: ' + safeReason(e));
      throw e;
    }
  }
  // Async like the original's, so a caller always gets a new promise.
  async init() { return this.#startInit(); }
  #startInit() {
    const reenable = this.#initDisabled && !piperDisableReason();
    if (this.#initP && !this.#initFailed && this.#initVoice === this.voiceId && !reenable) return this.#initP;
    const vid = this.voiceId, isReinit = Boolean(this.#initP);
    this.#initVoice = vid;
    this.#initFailed = false;
    this.#initDisabled = false;
    const run = this.#lock.then(() => this.#runInit(vid, isReinit));
    run.catch(() => { if (this.#initP === run) this.#initFailed = true; });
    this.#lock = run.catch(() => {});
    this.#initP = run;
    this.waitReady = run;
    return run;
  }
  async #initOnce(vid = this.voiceId) {
    const want = ACCEL[vid];
    if (VERSION_REASON) return this.#toOriginal(VERSION_REASON, vid);
    const dis = piperDisableReason();
    if (dis) { this.#initDisabled = true; return this.#toOriginal(dis, vid); }
    this.#initDisabled = false;
    if (!want) return this.#toOriginal('voice not accelerated', vid);
    const handles = { devP: null, ttsP: null };
    try {
      this.#mark('init0');
      const sup = await checkSupport(); if (!sup.ok) return this.#toOriginal('missing ' + sup.missing.join(', '), vid);
      this.#mark('support');
      const { create, err } = await this.#loadPhonemizerSafe();
      this.#mark('phon_import');
      if (!create) return this.#initTap(vid, want, 'phonemizer chunk not resolvable: ' + err);
      const path = PATH_MAP[vid], { wp, wmodP, dataP, devP, getPhonSrc } = this.#startPhonAndDevice(sup);
      handles.devP = devP;
      const built = await this.#buildAndVerify(sup, vid, path, want, devP, (p) => { handles.ttsP = p; });
      if (built.reject) { dropGpuHandles(handles); return this.#toOriginal(built.reject, vid); }
      const [tts, wmod, dataBuf] = await Promise.all([built.ttsP, wmodP, dataP]);
      this.#mark('all');
      this.#finishAcceleratedInit(tts, wmod, dataBuf, create, wp, built.key, getPhonSrc(), built.modelMeta);
    } catch (e) { dropGpuHandles(handles); return this.#toOriginal('accelerated init failed: ' + safeReason(e), vid); }
  }
  #teardownTap(tts) {
    if (this.#tapHook) { this.#tapHook.map._detach(this.#tapHook.session); this.#tapHook = null; }
    this.#tap = false;
    this.#tts = null;
    if (!tts) return;
    try { tts.release(); } catch (_) {}
    try { tts.device.destroy(); } catch (_) {}
  }
  #tapRejectReason(st, feeds) {
    if (!st.started && this.#checkDisabledPreStart()) return { disabled: true, why: null };
    const why = this.#tts ? tapIdsReason(feeds) : (this.tinyfused.reason || 'GPU device lost');
    return { disabled: false, why };
  }
  async #runTapIntercept(ort, sess, feeds, rest, run0) {
    const st = this.#tapStat;
    if (!st || st.delegated) return run0.call(sess, feeds, ...rest);
    const { disabled, why } = this.#tapRejectReason(st, feeds);
    if (disabled) { st.delegated = true; return run0.call(sess, feeds, ...rest); }
    if (why) {
      st.fail++;
      if (st.started) throw piperStartFailure(new Error(why));
      st.delegated = true;
      if (this.#tts) this.#noteFailure(why);
      return run0.call(sess, feeds, ...rest);
    }
    st.started = true;
    try {
      const ids = feeds.input.data, sc = feeds.scales.data;
      const synthP = this.#tts.synth(Array.from(ids, Number), { noiseScale: sc[0], lengthScale: sc[1], noiseW: sc[2] });
      st.pending.push(synthP.catch(() => {}));
      const o = await synthP;
      const ten = new ort.Tensor('float32', o.audio, [1, 1, o.audio.length]), r = { output: ten }; r[sess.outputNames[0]] = ten; st.ok++; return r;
    } catch (e) { st.fail++; throw piperStartFailure(e); }
  }
  #installTapRun(ort, session) {
    if (this.#tapHook) { this.#tapHook.map._detach(this.#tapHook.session); this.#tapHook = null; }
    const map = ensureTapRunHook(ort);
    map._attach(session, (sess, feeds, rest, run0) => this.#runTapIntercept(ort, sess, feeds, rest, run0));
    this.#tapHook = { map, session };
  }
  #wrapTapLogger(hasSlot, active, getPublic, onPeer) {
    if (!this.#logger) return undefined;
    return (...args) => {
      if (!hasSlot || !active()) return this.#logger(...args);
      const saved = O.TtsSession._instance, pub = getPublic();
      try {
        O.TtsSession._instance = pub;
        return this.#logger(...args);
      } finally {
        const after = O.TtsSession._instance;
        if (after !== pub) onPeer(after);
        try { O.TtsSession._instance = saved; } catch (_) {}
      }
    };
  }
  #startPrivateOrigCreate(vid) {
    const hasSlot = Object.hasOwn(O.TtsSession, '_instance');
    let inSyncCreate = true, pub = hasSlot ? O.TtsSession._instance : null;
    const logger = this.#wrapTapLogger(hasSlot, () => inSyncCreate, () => pub, (p) => { pub = p; });
    try {
      if (hasSlot) {
        O.TtsSession._instance = null;
        if (O.TtsSession._instance !== null) return null;
      }
      return O.TtsSession.create({ ...this._opts, voiceId: vid, progress: this.#progress, logger });
    } catch (_) { return null; }
    finally {
      inSyncCreate = false;
      const restore = pub;
      pub = null;
      if (hasSlot) { try { O.TtsSession._instance = restore; } catch (_) {} }
    }
  }
  async #captureOrigTap(ort, vid, why) {
    if (Object.hasOwn(O.TtsSession, '_instance') && O.TtsSession._instance) {
      return { cap: null, err: null, reason: why + '; tap: original session already exists' };
    }
    const IS = ort.InferenceSession, caps = [];
    let started = 0, release = null;
    try {
      release = acquireTapCreateHook(IS, () => { started++; }, (s, arg) => { caps.push({ s, arg }); });
      const privP = this.#startPrivateOrigCreate(vid);
      if (!privP) return { cap: null, err: null, reason: why + '; tap: cannot isolate private original session' };
      this.#orig = await privP;
      this.#origVoice = vid;
      if (started !== 1 || caps.length !== 1) return { cap: null, err: null, reason: why + '; tap: concurrent ORT session init cannot prove ownership' };
      return { cap: caps[0], err: null, reason: null };
    } catch (e) { return { cap: null, err: why + '; original init failed: ' + safeReason(e), reason: null }; }
    finally { release?.(); }
  }
  async #prefetchTapData() {
    try {
      const du = new URL(String(this.#wasmPaths.piperData), location.href).href;
      const r = await fetchStrict(du);
      const buf = await r.arrayBuffer();
      return isValidPhonData(buf) ? { url: du, buf } : null;
    } catch (_) { return null; }
  }
  #failTap(reason) { this.#teardownTap(null); this.#setPath('original', reason); announce(this.tinyfused); }
  async #bindCapturedTap(ort, cap, vid, want, why) {
    const u8 = bytesViewOf(cap.arg);
    if ((await sha256(u8)) !== want) return this.#failTap(why + '; tap: model bytes differ from the gated model');
    const committed = await readCommittedPair(vid, want, null, false);
    const cfgBlob = committed ? new Blob([committed.cfgBytes]) : await getBlob(`${HF_BASE}/${PATH_MAP[vid]}.json`, undefined, isValidJsonBlob);
    this.#cfg = committed ? committed.cfg : await parseConfigBlob(cfgBlob);
    if (this.#cfg.speaker_id_map && Object.keys(this.#cfg.speaker_id_map).length) return this.#failTap('multi-speaker voice');
    const tts = await createPiperFromBlobs(new Blob([u8]), cfgBlob, { debug: this.#debug });
    try {
      this.#installTapRun(ort, cap.s);
      this.#tapData = await this.#prefetchTapData();
      this.#tts = tts; this.#tap = true; this.#setPath('tinyfused-tap', why);
      this.tinyfused.f16 = tts.device.features.has('shader-f16'); announce(this.tinyfused);
      this.#endsWith(tts);
    } catch (e) { this.#teardownTap(tts); throw e; }
  }
  async #initTap(vid, want, why) {
    let ort;
    try { const m = await import('onnxruntime-web/wasm'); ort = m.default || m; } catch (_) { return this.#toOriginal(why + '; onnxruntime-web/wasm not importable', vid); }
    const { cap, err, reason } = await this.#captureOrigTap(ort, vid, why);
    if (err) return this.#toOriginal(err, vid);
    if (reason) return this.#toOriginal(reason, vid);
    if (!cap) return this.#failTap(why + '; tap: no session captured (the original session existed before, or another ONNX Runtime instance)');
    try { await this.#bindCapturedTap(ort, cap, vid, want, why); }
    catch (e) { return this.#failTap(why + '; tap init failed: ' + safeReason(e)); }
  }
  #tapPreDelegationReason(text) {
    const dis = piperDisableReason();
    if (dis) return { reason: dis, disabled: true };
    if (splitIntoChunks(text).length > 1) return { reason: 'tap multi-chunk length unknown before start', disabled: false };
    return null;
  }
  async #predictTap(text) { // delegate up front if disabled or chunk lengths cannot be guaranteed
    const pre = this.#tapPreDelegationReason(text);
    const disabledNow = Boolean(pre?.disabled);
    if (disabledNow) this.#noteDisabled(pre.reason);
    else if (pre) this.#noteFailure(pre.reason);
    const st = { ok: 0, fail: 0, started: false, delegated: Boolean(pre), pending: [] };
    this.#tapStat = st; const undo = disabledNow ? () => {} : this.#answerData();
    try {
      const b = await this.#orig.predict(text);
      if (st.ok > 0 && st.fail === 0 && !st.delegated) this.tinyfused.calls.accelerated++;
      else this.tinyfused.calls.original++;
      return b;
    } finally {
      if (st.pending.length) await Promise.all(st.pending);
      this.#tapStat = null; undo();
    }
  }
  // Scoped XMLHttpRequest answer for the one .data URL (E905); returns the undo function.
  #answerData() {
    const d = this.#tapData; if (!d || typeof XMLHttpRequest === 'undefined') return () => {};
    const XP = XMLHttpRequest.prototype, open0 = XP.open, send0 = XP.send, K = Symbol('tfD');
    const open1 = function (m, u, ...r) { if (!piperDisableReason() && isMatchingGet(m, u, d.url)) { this[K] = true; return; } return open0.call(this, m, u, ...r); };
    const send1 = function (b) { if (!this[K]) return send0.call(this, b); dispatchXhrLoad(this, d); };
    XP.open = open1; XP.send = send1;
    return () => { if (XP.open === open1) XP.open = open0; if (XP.send === send1) XP.send = send0; };
  }
  async #phonemize(text) { // fresh instance per call (no carried state), same args as the library's predictChunk
    const { create, wmod, dataBuf, wp } = this.#phon; let ids = null;
    const m = await create({ print: (d) => { ids = JSON.parse(d).phoneme_ids; }, printErr: () => {},
      locateFile: (u) => (u.endsWith('.wasm') ? wp.piperWasm : u.endsWith('.data') ? wp.piperData : u),
      instantiateWasm: (imports, ok) => { WebAssembly.instantiate(wmod, imports).then((inst) => ok(inst, wmod)); return {}; },
      getPreloadedPackage: () => dataBuf.slice(0) });
    m.callMain(['-l', this.#cfg.espeak.voice, '--input', JSON.stringify([{ text: text.trim() }]), '--espeak_data', '/espeak-ng-data']);
    if (!ids) throw new Error('phonemizer returned no ids'); return ids;
  }
  _phonemizeForTest(text) { return this.#phonemize(text); }
  async predict(text) { return this.#queuePredict(text); }
  #queuePredict(text) {
    const ready = this.waitReady, vid = this.#initVoice ?? this.voiceId;
    const run = this.#lock.then(async () => {
      if (ready) await ready;
      return this.#predictQueued(text, vid);
    });
    this.#lock = run.catch(() => {});
    return run;
  }
  async #predictQueued(text, vid) {
    if (this.#tap) return this.#predictTap(text);
    if (!this.#tts) return this.#predictOriginal(text, vid);
    const dis = piperDisableReason();
    if (dis) { this.#noteDisabled(dis); return this.#predictOriginal(text, vid); }
    if (splitIntoChunks(text).length === 0) throw new Error('No text to predict on.'); // the original's own error, same message
    return this.#predictFast(text, vid);
  }
  async #predictOriginal(text, vid = this.#activeVoice ?? this.#initVoice ?? this.voiceId) {
    const original = await this.#original(vid);
    this.tinyfused.calls.original++; return original.predict(text);
  }
  #logChunkProgress(chunks, i) {
    if (chunks.length <= 1) return;
    this.#logger?.(`TTS inference: chunk ${i + 1}/${chunks.length} (${chunks[i].length} chars)...`);
    this.#progress?.({ url: INFERENCE_PROGRESS_URL, loaded: i, total: chunks.length });
  }
  #checkDisabledPreStart() {
    const dis = piperDisableReason();
    if (dis) this.#noteDisabled(dis);
    return Boolean(dis);
  }
  #canContinuePreStart() {
    return Boolean(this.#tts) && !this.#checkDisabledPreStart();
  }
  async #prepareChunkIds(chunks) {
    const idList = [];
    try {
      for (const chunk of chunks) {
        if (!this.#canContinuePreStart()) return null;
        const ids = await this.#phonemize(chunk);
        if (!this.#canContinuePreStart()) return null;
        const bad = validateChunkIds([ids]);
        if (bad) { this.#noteFailure(bad); return null; }
        idList.push(ids);
      }
    } catch (e) { this.#noteFailure(e); return null; }
    return this.#canContinuePreStart() ? idList : null;
  }
  async #synthChunks(chunks, idList) {
    const inf = this.#cfg.inference, pcms = [];
    if (chunks.length > 1) this.#logger?.(`Long text - splitting into ${chunks.length} chunks for inference.`);
    for (let i = 0; i < chunks.length; i++) {
      this.#logChunkProgress(chunks, i);
      const ids = idList[i];
      if (this._idsTap) this._idsTap(ids);
      if (i === 0 && this.#checkDisabledPreStart()) return null;
      if (!this.#tts) throw new Error(this.tinyfused.reason || 'GPU device lost');
      const out = await this.#tts.synth(ids, { noiseScale: inf.noise_scale, lengthScale: inf.length_scale, noiseW: inf.noise_w });
      pcms.push(out.audio);
    }
    return pcms;
  }
  async #predictFast(text, vid = this.#activeVoice ?? this.#initVoice ?? this.voiceId) {
    if (!this.#tts) return this.#predictOriginal(text, vid);
    const sampleRate = this.#cfg.audio.sample_rate, chunks = splitIntoChunks(text);
    const idList = await this.#prepareChunkIds(chunks);
    if (!idList) return this.#predictOriginal(text, vid);
    let pcms;
    try { pcms = await this.#synthChunks(chunks, idList); }
    catch (e) { throw piperStartFailure(e); }
    if (!pcms) return this.#predictOriginal(text, vid);
    const wav = pcm2wav(concatFloat32(pcms), 1, sampleRate);
    if (chunks.length > 1) { this.#logger?.('TTS inference: all chunks complete.'); this.#progress?.({ url: INFERENCE_PROGRESS_URL, loaded: chunks.length, total: chunks.length }); }
    this.tinyfused.calls.accelerated++;
    return new Blob([wav], { type: 'audio/x-wav' });
  }
}

export async function predict(config, callback) { const session = new TtsSession({ voiceId: config.voiceId, progress: callback }); return session.predict(config.text); }
