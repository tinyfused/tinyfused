// SPDX-License-Identifier: MIT
// Rollup (and every Rollup-compatible plugin host: Vite, Rolldown): `plugins: [tinyfused()]`.
// resolveId redirects a selected upstream specifier to its drop-in only when the host itself resolves the drop-in
// from that importer (this.resolve with skipSelf, so the plugin never sees its own lookup); an importer inside
// @tinyfused/* keeps the genuine upstream.
import { createResolver } from './index.mjs';

export const PLUGIN_NAME = 'tinyfused';

export function rollupHooks(options = {}) {
  const r = createResolver(options);
  return {
    resolver: r,
    async resolveId(source, importer, opts) {
      const target = r.match(source);
      if (!target || r.isDisabled(source)) return null;
      if (importer && r.isSelfImport(importer)) return null;
      // null: the drop-in is not resolvable here, upstream stays. Vite 6's commonjs resolver throws for a drop-in
      // with no usable entry (ERR_RESOLVE_PACKAGE_ENTRY_FAIL) where Rollup and Vite 8 return null: same answer.
      try { return (await this.resolve(target, importer, { ...(opts ?? {}), skipSelf: true })) ?? null; }
      catch (e) { if (e?.pluginCode === 'ERR_RESOLVE_PACKAGE_ENTRY_FAIL' || e?.code === 'ERR_RESOLVE_PACKAGE_ENTRY_FAIL') return null; throw e; }
    },
  };
}

export default function tinyfused(options = {}) {
  const { resolver, resolveId } = rollupHooks(options);
  return { name: PLUGIN_NAME, resolveId, api: { resolver } };
}
