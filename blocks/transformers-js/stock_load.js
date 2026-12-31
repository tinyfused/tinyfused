// SPDX-License-Identifier: MIT
// stock_load.js — what tf_vit.js, tf_depth.js and tf_vad.js share (tinyfused, MIT): the ONNX file the original would
// load, read through the original's own cache (zero extra downloads), and the GPUDevice the vision engines run on.
//
// Zero extra downloads: transformers.js 4.3.2 names the file with ModelRegistry.get_model_files(id, { device, dtype })
// (the same selectDtype / suffix rules as from_pretrained) and keeps it in its cache (src/utils/cache.js getCache,
// src/utils/hub.js buildResourcePaths): in a browser the Cache API (caches.open(env.cacheKey)) keyed by the remote URL
// (remoteHost + remotePathTemplate + file); in Node the FileCache under env.cacheDir keyed by '<id>/<file>' (after a
// local file under env.localModelPath when env.allowLocalModels). We read the same entry; on a miss we fetch the same
// URL once and store it under the same key, so the original, if it ever loads (a fallback), finds it cached. Any
// loader setting we do not mirror (custom cache, cross-origin storage, no cache at all, browser local models,
// cache_dir, a revision, a model_file_name, use_external_data_format, a quantized file) → the original, with that
// reason, before any request. External data the original's own file list names (`${file}_data`, `_data_<n>`) is read
// the same way, file by file.

import { SUBGROUP_MATRIX_FEATURE, hasSubgroupMatrixF32 } from './webgpu_core/runtime.mjs';

/** Option / env reasons the bytes cannot be shared with the original's loader (empty = they can). */
export function loaderReasons(T, opts, { config = false, browserRevision } = {}) {
  const env = (T && T.env) || {}, r = [];
  const pinned = browserRevision && opts.revision === browserRevision && env.useBrowserCache && typeof caches !== 'undefined';
  if (!pinned && opts.revision !== undefined && opts.revision !== 'main') r.push(`revision ${opts.revision}`);
  if (opts.cache_dir !== undefined) r.push('cache_dir');
  if (opts.model_file_name !== undefined) r.push('model_file_name');
  if (opts.subfolder !== undefined && opts.subfolder !== 'onnx') r.push(`subfolder ${opts.subfolder}`);
  if (opts.use_external_data_format) r.push('use_external_data_format');
  if (!config && opts.config !== undefined) r.push('config');
  if (env.useCustomCache) r.push('env.useCustomCache (tinyfused shares only the browser cache)');
  if (env.experimental_useCrossOriginStorage) r.push('env.experimental_useCrossOriginStorage');
  const browser = !!env.useBrowserCache && typeof caches !== 'undefined';
  if (!browser && !(env.useFSCache && env.cacheDir && isNode())) r.push('no transformers.js cache (tinyfused reads the weights from the cache transformers.js fills, so they download once)');
  if (browser && env.allowLocalModels) r.push('env.allowLocalModels (the original would look for local files first)');
  return r;
}

// src/utils/hub.js pathJoin: inner slashes collapsed, the first part's leading and the last part's trailing kept
const pathJoin = (...parts) => parts.map((p, i) => {
  let s = String(p);
  if (i) s = s.replace(/^\/+/, '');
  if (i !== parts.length - 1) s = s.replace(/\/+$/, '');
  return s;
}).join('/');

const isNode = () => typeof process !== 'undefined' && !!(process.versions && process.versions.node);

/** The one ONNX file the original would load for (id, device, dtype), the precision it implies, and its external data
 *  files (`data`: the `${file}_data`, `${file}_data_<n>` chunks the original fetches with it, 4.3.2's
 *  getExternalDataChunkNames). `modelFileName`: the base name the original's class passes as model_file_name
 *  (CLIPVisionModel / SiglipVisionModel: 'vision_model'). */
export async function stockFile(T, id, opts, { modelFileName = null } = {}) {
  const files = await T.ModelRegistry.get_model_files(id, { device: opts.device, dtype: opts.dtype, ...(opts.config !== undefined ? { config: opts.config } : {}), ...(modelFileName ? { model_file_name: modelFileName } : {}) });
  const onnx = files.filter((f) => f.endsWith('.onnx'));
  if (onnx.length !== 1) throw new Error(`${onnx.length} ONNX files (${onnx.join(', ')})`);
  const file = onnx[0], base = modelFileName ?? 'model';
  const precision = file === `onnx/${base}.onnx` ? 'f32' : file === `onnx/${base}_fp16.onnx` ? 'f16' : null;
  if (!precision) throw new Error(`the original would load ${file} (accelerated: onnx/${base}.onnx, onnx/${base}_fp16.onnx)`);
  const rest = files.filter((f) => f !== file && f !== 'config.json' && !/^[^/]*\.json$/.test(f));
  const isData = (f) => f === `${file}_data` || new RegExp(`^${file.replace(/[.]/g, '\\.')}_data_[1-9][0-9]*$`).test(f);
  const other = rest.filter((f) => !isData(f));
  if (other.length) throw new Error(`files the original would load besides ${file}: ${other.join(', ')}`);
  return { file, precision, data: rest };
}

/** The bytes of `file`, from (or into) the original's cache. */
export async function stockBytes(T, id, file, revision = 'main') {
  const env = T.env;
  const url = pathJoin(env.remoteHost, env.remotePathTemplate.replaceAll('{model}', id).replaceAll('{revision}', encodeURIComponent(revision)), file);
  const get = async () => {
    const res = await (typeof env.fetch === 'function' ? env.fetch(url) : fetch(url));
    if (res.status !== 200) throw new Error(`HTTP ${res.status} for ${file}`);
    return res;
  };
  if (env.useBrowserCache && typeof caches !== 'undefined') {
    const cache = await caches.open(env.cacheKey);
    const hit = await cache.match(url);
    if (hit) return { bytes: new Uint8Array(await hit.arrayBuffer()), cached: true, url };
    const res = await get(), body = new Uint8Array(await res.arrayBuffer());
    try { await cache.put(url, new Response(body, { headers: res.headers })); } catch (_) { /* quota: the original refetches */ }
    return { bytes: body, cached: false, url };
  }
  if (revision !== 'main') throw new Error('revision requires the browser cache');
  // Node: FileCache(env.cacheDir) keyed by '<id>/<file>' (revision main), as transformers.js writes it
  // specifiers built at run time: browser bundlers (esbuild / Vite / webpack) must not try to resolve Node builtins in
  // a path only Node reaches
  const nodeBuiltin = (m) => import(/* webpackIgnore: true */ /* @vite-ignore */ `node:${m}`);
  const fs = await nodeBuiltin('fs'), path = await nodeBuiltin('path');
  const cached = path.join(env.cacheDir, id, file);
  const hit = await readIfThere(fs, cached);
  if (hit) return { bytes: hit, cached: true, url: cached };
  if (env.allowLocalModels && env.localModelPath) {
    const local = await readIfThere(fs, path.join(env.localModelPath, id, file));
    if (local) return { bytes: local, cached: true, url: 'local' };
  }
  if (env.allowRemoteModels === false) throw new Error(`${file} is not cached and env.allowRemoteModels is false`);
  const body = new Uint8Array(await (await get()).arrayBuffer());
  try {
    await fs.promises.mkdir(path.dirname(cached), { recursive: true });
    const tmp = `${cached}.tmp.${process.pid}.${Math.random().toString(36).slice(2)}`;
    await fs.promises.writeFile(tmp, body); await fs.promises.rename(tmp, cached);
  } catch (_) { /* read-only cache dir: the original refetches */ }
  return { bytes: body, cached: false, url };
}

/** The whole file at `p`, or null when there is none (ENOENT). Any other error (EACCES, EISDIR, …) throws: a file
 *  that is there but unreadable is a reason, not a cache miss to download again. */
async function readIfThere(fs, p) {
  let fh;
  try { fh = await fs.promises.open(p, 'r'); } catch (e) { if (e && e.code === 'ENOENT') return null; throw e; }
  try { return await readAll(fh, (await fh.stat()).size); } finally { await fh.close(); }
}
/** `size` bytes of an open file into one Uint8Array, read in chunks: one fs read (and fs.readFile) stops at 2 GiB,
 *  and fp32 external data files are larger (Xenova/bge-m3's model.onnx_data: 2.27 GB). */
export async function readAll(fh, size, { chunk = 2 ** 30 } = {}) {
  const out = new Uint8Array(size);
  for (let off = 0; off < size;) {
    const { bytesRead } = await fh.read(out, off, Math.min(chunk, size - off), off);
    if (bytesRead === 0) throw new Error(`file ended at ${off} of ${size} B`);
    off += bytesRead;
  }
  return out;
}

/**
 * The device the engines run on: shader-f16 when the precision needs it, and the adapter's own storage-binding and
 * buffer limits (the DPT head's full-resolution planes exceed the 128 MiB default at large inputs).
 */
export async function visionDevice(precision) {
  const ad = await navigator.gpu.requestAdapter();
  if (!ad) throw new Error('no WebGPU adapter');
  if (precision === 'f16' && !ad.features.has('shader-f16')) throw new Error('fp16 weights need shader-f16, which this adapter lacks');
  // subgroups + the f32 subgroup-matrix feature when the adapter has them: vit_gpu / dpt_gpu then take the
  // subgroup-matrix GEMM, patch-embedding and Winograd paths (Engine.sgmat)
  const sgmat = hasSubgroupMatrixF32(ad);
  const dev = await ad.requestDevice({
    requiredFeatures: [...(precision === 'f16' ? ['shader-f16'] : []), ...(sgmat ? ['subgroups', SUBGROUP_MATRIX_FEATURE] : [])],
    requiredLimits: { maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize },
  });
  return { adapter: ad, device: dev };
}

/** pixel_values → { data: Float32Array, B, C, H, W } or a reason the engine cannot take it. Other keys (the
 *  processor's original_sizes / reshaped_input_sizes) are ignored, as the original's session run ignores inputs its
 *  graph does not declare. */
export function pixelInput(inputs, C) {
  if (!inputs || typeof inputs !== 'object') return { reason: 'inputs is not an object' };
  const X = inputs.pixel_values;
  if (!X || !X.dims || X.dims.length !== 4) return { reason: `pixel_values dims ${JSON.stringify(X && X.dims)}` };
  if (X.type !== 'float32') return { reason: `pixel_values type ${X.type}` };
  const [B, c, H, W] = X.dims;
  if (c !== C) return { reason: `pixel_values channels ${c} (accelerated: ${C})` };
  if (!(B >= 1 && B <= 8)) return { reason: `batch ${B} (accelerated: 1–8)` };
  return { data: X.data, B, C, H, W };
}
