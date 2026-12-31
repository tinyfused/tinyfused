// @tinyfused/transformers 0.7 (run 186): the release contract's `.tinyfused = { path, reason }` on every model /
// SPDX-License-Identifier: MIT
// pipeline object, accelerated or not (E943 audit: ≤ 0.6 had only { accelerated, reasons }). Additive: every field
// 0.6 had keeps its name and meaning. MIT.
import { deviceEnd, lostReason } from './webgpu_core/gpu_work.mjs';
export { lostReason };
export const ORIGINAL_PATH = '@huggingface/transformers';
/* The caller's options, parsed once at the entry point: `tinyfused` = our own settings (missing, null or not an object
   -> {}), `opts` = everything else, for the original (a new object; the caller's is never mutated). */
export function tfOptions(options) {
  const { tinyfused, ...opts } = options || {};
  return { tinyfused: tinyfused && typeof tinyfused === 'object' ? tinyfused : {}, opts };
}
// The two legal states (types/transformers.d.ts TinyfusedStatus): the original always names why; extra diagnostic
// fields go first so they can never overwrite the contract fields.
export function fallbackStatus(reasons) {
  const r = (reasons || []).filter(Boolean);
  const named = r.length ? r : ['no reason recorded'];
  return { accelerated: false, path: ORIGINAL_PATH, reason: named.join('; '), reasons: named };
}
/* E1012 (run 275, audit 20261130-0928 pt 1): checks run BEFORE any tinyfused weight request. Our loaders fetch pinned
   files from huggingface.co; when the user's options or env say "no remote" or "another host", we must not fetch:
   the call goes to the original, which honours them. A missing WebGPU adapter is also caught here, so a device that
   will fall back never downloads our weights. transformers.js 4.3.2 defaults: remoteHost 'https://huggingface.co/',
   remotePathTemplate '{model}/resolve/{revision}/', allowRemoteModels true. */
const DEFAULT_HOST = 'https://huggingface.co/', DEFAULT_TPL = '{model}/resolve/{revision}/';
/* @huggingface/transformers is a peer dependency with a range. Any other installed version → every call goes to the
   original, with this reason. transformers.js exports env.version (= its package VERSION). Add a version here only
   after checking all supported models. */
export const TESTED_TRANSFORMERS = ['4.3.2', '4.4.0'];
export function versionReason(T) {
  let v; try { v = T && T.env && T.env.version; } catch (_) {}
  return TESTED_TRANSFORMERS.includes(v) ? null : `untested transformers.js ${v ?? '(version unknown)'} (tested: ${TESTED_TRANSFORMERS.join(', ')})`;
}
const KNOWN_DISABLE_TOKENS = new Set([
  'embeddings', 'rerank', 'asr', 'tts', 'audio', 'vision', 'ocr', 'nlp',
  '@huggingface/transformers', 'kokoro-js', 'parakeet.js', '@mintplex-labs/piper-tts-web',
  '@tinyfused/transformers', '@tinyfused/kokoro', '@tinyfused/parakeet', '@tinyfused/piper-tts-web',
  'transformers', 'transformers-js', 'kokoro', 'parakeet', 'parakeet-js', 'piper', 'piper-tts-web',
]);
const TRANSFORMERS_IDS = new Set([
  'transformers', 'transformers-js', '@huggingface/transformers', '@tinyfused/transformers',
  'embeddings', 'rerank', 'asr', 'audio', 'vision', 'ocr', 'nlp',
]);
const GLOBAL_DISABLE_ON = new Set(['1', 'true', 'yes', 'on', 'all', '*']);
const GLOBAL_DISABLE_OFF = new Set(['', '0', 'false', 'no', 'off']);
const SCALAR_OFF = new Set([undefined, null, false, 0]);
const SCALAR_ON = new Set([true, 1]);
function matchesId(v, allowAll) {
  if (Array.isArray(v)) return v.some((x) => typeof x === 'string' && matchesId(x, allowAll));
  if (typeof v !== 'string') return false;
  return v.split(',').some((s) => {
    const k = s.trim().toLowerCase();
    return (allowAll && (k === 'all' || k === '*')) || TRANSFORMERS_IDS.has(k);
  });
}
function parseDisableList(v) {
  let matched = false;
  for (const part of v.split(',')) {
    const k = part.trim().toLowerCase();
    if (!k || !KNOWN_DISABLE_TOKENS.has(k)) return 'disabled: invalid TINYFUSED_DISABLE';
    if (TRANSFORMERS_IDS.has(k)) matched = true;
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
export function transformersDisableReason() {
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
// The SDK build decides which device means a CPU execution provider.
// A Node process can also load the browser build.
export function cpuDevice(T) {
  const { web, node } = T.env.backends?.onnx?.versions ?? {};
  if (Boolean(web) === Boolean(node)) return null;
  return web ? 'wasm' : 'cpu';
}

// Without a GPU the SDK was faster in almost every measured case, because ORT uses several threads there and the
// WASM kernels use one. So these kernels run only on request.
export const CPU_OPT_IN = 'the original is faster without a GPU (set tinyfused.accelerate to true for the WASM kernels)';
export function cpuReason(T, device, settings) {
  const cpu = cpuDevice(T);
  return cpu && (device ?? cpu) === cpu && settings.accelerate !== true ? CPU_OPT_IN : '';
}

export function bartDeviceReason(device) {
  const host = globalThis.process;
  if (device === 'cpu' && (host?.arch !== 'arm64' || host?.platform !== 'darwin')) {
    return 'BART CPU reductions verified on Apple Silicon only';
  }
  return '';
}

export function groundingDeviceReason(T) {
  return T.env.backends?.onnx?.wasm?.proxy ? 'ORT proxy worker' : '';
}

export function modelGuards(T, opts) {
  const vr = versionReason(T);
  if (vr) return [vr];
  const dis = transformersDisableReason();
  if (dis) return [dis];
  const r = [], env = T.env;
  if (opts?.local_files_only === true) r.push('local_files_only (tinyfused would fetch its pinned files from huggingface.co)');
  if (env.allowRemoteModels === false) r.push('env.allowRemoteModels is false');
  if (env.remoteHost !== undefined && env.remoteHost !== DEFAULT_HOST) r.push(`env.remoteHost ${String(env.remoteHost).slice(0, 80)}`);
  if (env.remotePathTemplate !== undefined && env.remotePathTemplate !== DEFAULT_TPL) r.push('env.remotePathTemplate changed');
  return r;
}
export async function probeAdapter(nav) {
  try {
    const adapter = await nav?.gpu?.requestAdapter();
    return adapter ? { adapter } : { reason: 'no WebGPU adapter' };
  } catch (error) {
    return { reason: `no WebGPU adapter: requestAdapter() failed: ${short(error)}` };
  }
}

export async function loadGuards(T, opts, nav = globalThis.navigator) {
  const guards = modelGuards(T, opts);
  if (guards.length) return guards;
  const { reason } = await probeAdapter(nav);
  return reason ? [reason] : [];
}
export function acceleratedStatus(extra) {
  return { ...extra, accelerated: true, path: 'tinyfused', reason: null, reasons: [] };
}

export const short = (e) => String(e && e.message || e).slice(0, 200);

/* rc.2 (E738): the path is reported once per entry-point call on the console (release contract). One format for every
   module: `tinyfused transformers: <what> <id>: accelerated … | original transformers.js (<reasons>)`. */
export function announce(what, id, accelerated, reasons = [], kernels = 'WebGPU') {
  try { console.info(`tinyfused transformers: ${what} ${id ?? '(default model)'}: ${accelerated ? `accelerated (tinyfused ${kernels} kernels)` : 'original transformers.js'}${reasons.length ? ' (' + reasons.join('; ') + ')' : ''}`); } catch (_) {}
}

/* A tinyfused module loaded on first use (`load` keeps a literal import() so bundlers see it). If it cannot load, the
   original runs: announce why and return null. */
/* The original model a tinyfused model falls back to, loaded on the first get(). A rejected load is forgotten, so the
   next call retries it as the original library would (one transient network failure must not make every later
   fallback call reject), and dispose() disposes only a model that loaded: never one that failed, never by loading. */
export function lazyOriginal(load) {
  let p = null;
  return {
    get: () => (p ??= load().catch((e) => { p = null; throw e; })),
    async dispose() { const m = p && await p.catch(() => null); p = null; await m?.dispose?.(); },
  };
}
export async function lazy(what, id, label, load) {
  try { return await load(); }
  catch (e) { announce(what, id, false, [`tinyfused ${label} module failed to load: ${short(e)}`]); return null; }
}

/* The from_pretrained option rules the accelerated model classes share, as one pure function: the reasons the call must
   go to the original (empty = accelerate). `models` = { id: { rev } }, `dtypes` = accepted dtype values (undefined =
   unset; `rev` null = no pinned revision: only unset / 'main'); `dtypeObjects` accepts a per-module dtype object whose values are all accepted; `fileOptions` checks
   model_file_name / subfolder (our loaders read the pinned files only). */
export function optionReasons(id, opts, tinyfused, { models, dtypes, dtypeObjects = false, fileOptions = true }) {
  const M = typeof id === 'string' && Object.hasOwn(models, id) ? models[id] : undefined;
  const r = [];
  if (tinyfused && tinyfused.accelerate === false) r.push('tinyfused.accelerate is false');
  if (!M) r.push(`model ${id} (accelerated: ${Object.keys(models).join(', ')})`);
  if (opts.device !== 'webgpu') r.push(`device ${opts.device} (accelerated: 'webgpu')`);
  const d = opts.dtype, isObject = dtypeObjects && d !== null && typeof d === 'object';
  if (!(isObject ? Object.values(d).every((v) => dtypes.includes(v)) : dtypes.includes(d))) r.push(`dtype ${JSON.stringify(d)} (accelerated: ${dtypes.filter(Boolean).join(', ')})`);
  if (M && opts.revision !== undefined && opts.revision !== 'main' && opts.revision !== (M.rev ?? undefined)) r.push(`revision ${opts.revision}`);
  if (fileOptions && opts.model_file_name !== undefined) r.push('model_file_name');
  if (fileOptions && opts.subfolder !== undefined && opts.subfolder !== 'onnx') r.push(`subfolder ${opts.subfolder}`);
  return r;
}

/* A call whose accelerated path fails after it started. The Python packages raise TinyfusedError and never rerun
   the original. Here the call is replayed on the original by default (every accelerated call is an
   idempotent forward, so the replay is the same call; it is counted in calls.original and named in fallbacks); with
   { tinyfused: { strictErrors: true } }, or TINYFUSED_STRICT_ERRORS=1 where a process env exists (Node, Bun, Deno), it
   rejects instead. An explicit strictErrors (true / false) wins over the env. Read on every failure, not at load. */
export function strictErrors(tinyfused) {
  if (tinyfused && typeof tinyfused.strictErrors === 'boolean') return tinyfused.strictErrors;
  try { return globalThis.process?.env?.TINYFUSED_STRICT_ERRORS === '1'; } catch (_) { return false; }
}
/** At a replay site, inside the catch and before anything is counted: throws the TinyfusedError when strict. */
export function throwIfStrict(tinyfused, engine, e) {
  if (!strictErrors(tinyfused)) return;
  const err = new Error(`tinyfused ${engine}: the accelerated path failed after the call started (${short(e)}); the original was not rerun (strictErrors / TINYFUSED_STRICT_ERRORS=1)`, { cause: e });
  err.name = 'TinyfusedError';
  throw err;
}

/* Attach a status to an object the original returned. A frozen or proxied object may refuse it: say so on the console
   (with the path, so the decision is not lost) instead of dropping the status silently.
   `status` may be a function: then `.tinyfused` is a getter (a status derived from live state on every read). */
export function setStatus(target, status) {
  const prop = typeof status === 'function' ? { get: status } : { value: status, writable: true };
  try { Object.defineProperty(target, 'tinyfused', { ...prop, configurable: true, enumerable: true }); return true; }
  catch (e) { const s = typeof status === 'function' ? status() : status; try { console.warn(`tinyfused transformers: could not attach .tinyfused (${short(e)}); path ${s && s.path}: ${s && s.reason}`); } catch (_) {} return false; }
}

/* review R2 N3: the one runtime transition. When the device an accelerated model runs on is lost (driver reset,
   destroy(), dispose()) or refuses work of a gpuWork(), its status turns into the original's, in place (held references
   see it; calls / fallbacks stay), and `onLost` lets the model drop what it held. Every per-call path checks
   status.accelerated first, so later calls go straight to the original with this reason. */
export function watchDeviceLost(device, status, onLost) {
  if (!device || !device.lost) return;
  deviceEnd(device).then((info) => {
    if (status.accelerated) Object.assign(status, fallbackStatus([lostReason(info)]));
    if (onLost) onLost(info);
  });
}

/* The one owner of a GPUDevice a loader creates (review R2 N2): request it, hand it to `init`, and destroy it when
   `init` throws (a download, a parse, a build), so a load that falls back to the original never leaves a device
   behind. On success the device belongs to what `init` returned (its dispose() destroys it). */
export async function ownDevice(adapter, desc, init) {
  const dev = await adapter.requestDevice(desc);
  try { return await init(dev); }
  catch (e) { try { dev.destroy(); } catch (_) { /* already lost */ } throw e; }
}

// Reject new work as soon as shutdown starts. Already accepted calls may
// still load a fallback or a verification model, so close after they finish.
export function pipelineLifetime(release) {
  let active = 0, drained, closing;
  return {
    async run(work) {
      if (closing) throw new Error('pipeline disposed');
      active++;
      try { return await work(); }
      finally {
        if (--active === 0) drained?.();
      }
    },
    dispose() {
      if (!closing) {
        const idle = active ? new Promise(resolve => { drained = resolve; }) : Promise.resolve();
        closing = idle.then(release);
      }
      return closing;
    },
  };
}

export async function disposeAll(resources) {
  const results = await Promise.allSettled(resources.map(async item => item?.dispose?.()));
  const failure = results.find(result => result.status === 'rejected');
  if (failure) throw failure.reason;
}
