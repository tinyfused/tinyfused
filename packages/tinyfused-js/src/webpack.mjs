// SPDX-License-Identifier: MIT
// webpack 5 and Rspack: `plugins: [tinyfused()]` (or `new TinyfusedWebpackPlugin()`).
// Rewrites the request in normalModuleFactory.beforeResolve, where the issuer is known: a selected upstream request
// from an issuer outside @tinyfused/* becomes the drop-in when webpack's own resolver (the one it uses for this
// dependency: its resolve options, conditions and dependency type) resolves the drop-in from the same context; a host
// without getResolver falls back to node.mjs. The drop-in's own upstream import is never rewritten.
import { createResolver, isInstalled } from './index.mjs';
import { importerDir } from './node.mjs';

const NAME = 'TinyfusedWebpackPlugin';

/** The routing state a cached build depends on: the kill-switch and the selected table. */
const routingState = (r) => {
  if (r.isDisabled()) return 'off';
  const active = Object.entries(r.targets).filter(([u]) => !r.isDisabled(u));
  return active.length ? `on:${active.map(([u, t]) => `${u}=${t}`).join(',')}` : 'off';
};

export class TinyfusedWebpackPlugin {
  constructor(options = {}) {
    this.options = options;
    this.resolver = createResolver(options);
  }

  apply(compiler) {
    const r = this.resolver;
    // A persistent cache must not replay modules resolved under another routing state (TINYFUSED_DISABLE toggled,
    // other filters): the state at build start is part of the cache version. Cache plugins read options.cache after
    // user plugins are applied, so this takes effect for this compiler.
    const cache = compiler.options && compiler.options.cache;
    if (cache && typeof cache === 'object' && cache.type === 'filesystem') {
      cache.version = `${cache.version ?? ''}|tinyfused:${routingState(r)}`;
    }
    const context = this.options.root ?? compiler.context ?? compiler.options?.context;
    compiler.hooks.normalModuleFactory.tap(NAME, (nmf) => {
      nmf.hooks.beforeResolve.tapAsync(NAME, (data, done) => {
        if (!data || typeof data.request !== 'string') return done();
        const target = r.match(data.request);
        if (!target || r.isDisabled(data.request)) return done();
        const issuer = data.contextInfo && data.contextInfo.issuer;
        if (issuer && r.isSelfImport(issuer)) return done();
        const from = data.context || (issuer && importerDir(issuer)) || context;
        if (!from) return done();
        if (typeof nmf.getResolver !== 'function') {
          if (isInstalled(target, from)) data.request = target;
          return done();
        }
        const options = data.dependencyType ? { ...(data.resolveOptions ?? {}), dependencyType: data.dependencyType } : (data.resolveOptions ?? {});
        nmf.getResolver('normal', options).resolve(data.contextInfo ?? {}, from, target, {}, (err, file) => {
          if (!err && file) data.request = target;           // unresolvable drop-in: the upstream request stays
          done();
        });
        return undefined;
      });
    });
  }
}

export default function tinyfused(options = {}) {
  return new TinyfusedWebpackPlugin(options);
}
