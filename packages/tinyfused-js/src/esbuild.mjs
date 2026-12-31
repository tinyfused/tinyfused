// SPDX-License-Identifier: MIT
// esbuild (and tools built on it: Cloudflare Wrangler, electron-vite, tsup): `plugins: [tinyfused()]`.
// onResolve is filtered to the exact upstream specifiers; the drop-in is resolved with esbuild's own resolver from
// the same resolveDir (fail-closed: an unresolvable drop-in returns undefined, so esbuild resolves the upstream
// itself). The lookup carries pluginData so it can never re-enter this callback.
import { createResolver } from './index.mjs';

const GUARD = Symbol.for('tinyfused.esbuild.resolving');

export default function tinyfused(options = {}) {
  const r = createResolver(options);
  return {
    name: 'tinyfused',
    setup(build) {
      if (!r.upstream.length) return;          // nothing selected; esbuild's Go regexps have no never-match lookahead
      build.onResolve({ filter: r.filter }, async (args) => {
        if (args.pluginData && args.pluginData[GUARD]) return undefined;
        const target = r.match(args.path);
        if (!target || r.isDisabled(args.path)) return undefined;
        if (args.importer && r.isSelfImport(args.importer)) return undefined;
        const res = await build.resolve(target, {
          kind: args.kind, resolveDir: args.resolveDir, importer: args.importer, namespace: args.namespace,
          ...(args.with ? { with: args.with } : {}), pluginData: { [GUARD]: true },
        });
        if (res.errors.length) return undefined;
        return { path: res.path, namespace: res.namespace, external: res.external, sideEffects: res.sideEffects, suffix: res.suffix };
      });
    },
  };
}
