// SPDX-License-Identifier: MIT
// Vite (React, Vue, SvelteKit, Astro, Nuxt, Vitest, Tauri): `plugins: [tinyfused()]` in vite.config.*.
// The Rollup hook, run before Vite's own resolver (enforce: 'pre'). Vite's dependency pre-bundler resolves the user's
// imports through this hook, then bundles the drop-in with its own import of the upstream package untouched, so the
// drop-in always reaches the genuine upstream. The drop-ins are kept out of optimizeDeps.exclude: nothing to change.
//
// Web workers (`new Worker(new URL('./w.js', import.meta.url))`) are bundled by a separate build whose plugins come only
// from `worker.plugins`, so the config hook adds tinyfused there too, composed with the user's own worker plugins.
// The hook sets config.worker.plugins in place (Vite's documented alternative to returning a partial config) because
// mergeConfig treats that key differently per version: Vite 8 composes two factories, Vite 5 replaced one with the
// other, Vite 4 concatenated arrays. In place, the result is the same everywhere:
//  - Vite 5+: worker.plugins is a factory called once per worker build → a factory returning a fresh tinyfused plugin
//    (its own resolver) followed by whatever the user's factory returns (synchronous, as Vite composes them).
//  - Vite 4, or a user who still passes an array (Vite 5+ accepts it with a warning): the user's array plus ours.
//  - A build whose worker.plugins already carries tinyfused (a worker's own nested workers) is left alone.
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';

import { PLUGIN_NAME, rollupHooks } from './rollup.mjs';

const OURS = Symbol.for('tinyfused.vite.workerPlugins');
const NAME = `${PLUGIN_NAME}:vite`;

/** The major version of the Vite running this hook: `this.meta.viteVersion` (Vite 7+), else the vite package the
 *  project resolves, else null. */
function viteMajor(ctx, user) {
  let v = ctx?.meta?.viteVersion;
  if (!v) {
    try { v = createRequire(join(resolve(user?.root ?? process.cwd()), 'noop.js'))('vite/package.json').version; } catch { v = null; }
  }
  const m = /^(\d+)\./.exec(String(v ?? ''));
  return m ? Number(m[1]) : null;
}

/** The drop-in lazy-loads its engines (dynamic imports), so routing a worker to it can add code-split chunks to a
 *  worker build that had none. Vite's default worker.format 'iife' cannot hold chunks; inline them there instead.
 *  An 'es' worker keeps its chunks; a user's own inlineDynamicImports or output array is left as it is. */
function inlineWorkerChunks(worker) {
  if (worker.format === 'es') return;
  worker.rollupOptions ??= {};
  const out = worker.rollupOptions.output;
  if (Array.isArray(out)) return;
  worker.rollupOptions.output = { inlineDynamicImports: true, ...out };
}

export default function tinyfused(options = {}) {
  const make = () => {
    const { resolver, resolveId } = rollupHooks(options);
    return {
      name: NAME, enforce: 'pre', resolveId, api: { resolver },
      config(user) {
        if (!user || typeof user !== 'object') return;
        const prev = user.worker?.plugins;
        if (prev?.[OURS] || (Array.isArray(prev) && prev.flat(Infinity).some((p) => p?.name === NAME))) return;
        const major = viteMajor(this, user);
        user.worker ??= {};
        inlineWorkerChunks(user.worker);
        // array: a user array (any version), Vite 4, or a version we cannot tell with nothing of the user's (an array
        // works everywhere; Vite 5+ only warns)
        if (Array.isArray(prev) || major !== null && major < 5 || (major === null && typeof prev !== 'function')) {
          user.worker.plugins = [...(prev ?? []), make()];
          return;
        }
        const plugins = () => [make(), ...(typeof prev === 'function' ? [prev()].flat() : [])];
        plugins[OURS] = true;
        user.worker.plugins = plugins;
      },
    };
  };
  return make();
}
