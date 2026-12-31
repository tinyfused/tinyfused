// SPDX-License-Identifier: MIT
// Transformers.js 4.3.2 checks the cache even when local model loading is off.
// Match its two keys in order, never download a second copy.
async function browser(env, local, id, file, revision) {
  const cache = await caches.open(env.cacheKey);
  const repo = env.remotePathTemplate
    .replaceAll('{model}', id)
    .replaceAll('{revision}', encodeURIComponent(revision));
  const remote = [
    env.remoteHost.replace(/\/$/, ''),
    repo.replace(/^\//, '').replace(/\/$/, ''),
    file,
  ].join('/');
  const hit = (await cache.match(local)) ?? (await cache.match(remote));
  if (!hit) throw Error('missing SDK cache entry ' + file);
  return new Uint8Array(await hit.arrayBuffer());
}

async function node(root, local, path) {
  const builtin = (m) => import(/* webpackIgnore: true */ /* @vite-ignore */ 'node:' + m);
  const fs = await builtin('fs/promises'),
    { join } = await builtin('path');
  try {
    return new Uint8Array(await fs.readFile(join(root, local)));
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  return new Uint8Array(await fs.readFile(join(root, path)));
}
export function cached(env, id, file, revision) {
  const name = 'onnx/' + file + '.onnx';
  const path = id + '/' + name;
  const local = env.localModelPath.replace(/\/$/, '') + '/' + path;
  if (env.useBrowserCache && typeof caches !== 'undefined')
    return browser(env, local, id, name, revision);
  return node(env.cacheDir, local, path);
}

// Transformers.js 4.3.2 keeps each pipeline's file promises on the progress
// callback receiver. Read the actual export even when Chrome rejects a large
// cache entry. A progress callback enables SDK metadata queries on main, so
// never add one for an explicit pin or when remote access is disabled.
export function observe(env, id, opts) {
  if (!env.useBrowserCache || typeof caches === 'undefined') return;
  const revision = opts.revision ?? 'main';
  const callback = opts.progress_callback;
  if (!callback && (revision !== 'main' || !env.allowRemoteModels)) return;
  if (callback != null && typeof callback !== 'function') return;
  const key = JSON.stringify([id, revision, null, false, 'onnx/model.onnx', true, false]);
  let graph;
  function progress(info) {
    if (!graph && this?.loads instanceof Map) graph = this.loads.get(key);
    return callback?.call(this, info);
  }
  return { options: { ...opts, progress_callback: progress }, graph: () => graph };
}
