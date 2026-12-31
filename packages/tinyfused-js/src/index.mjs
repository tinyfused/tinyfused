// SPDX-License-Identifier: MIT
// tinyfused: one line in your build or runtime config, zero changes to `import ... from '<upstream>'` in your code.
// Every adapter is a thin layer over createResolver(): Vite (tinyfused/vite), Rollup (tinyfused/rollup), esbuild
// (tinyfused/esbuild), webpack / Rspack (tinyfused/webpack), Next.js (tinyfused/next), Node and Bun (tinyfused/auto),
// import maps (tinyfused/importmap).
import { DEFAULT_TARGETS, CATEGORIES, exactFilter, resolveDisable, selectTargets } from './core.mjs';
import { importerDir, isInstalled, isTinyfusedImporter } from './node.mjs';

export { DEFAULT_TARGETS, CATEGORIES, TINYFUSED_SCOPE, isDisabled, parseQuant, selectTargets } from './core.mjs';
export { doctor } from './doctor.mjs';
export { NODE_IMPORT_CONDITIONS, isTinyfusedImporter, isInstalled, clearCaches } from './node.mjs';

/**
 * The shared decision. `resolve(specifier, importer)` returns the drop-in to load instead of `specifier`, or null
 * for "leave it alone". It is null when: TINYFUSED_DISABLE is set (read on every call), the specifier is not a
 * selected upstream package, the importer is inside @tinyfused/* (the drop-in importing its genuine upstream), or the
 * drop-in is not installed where the importer would find it (fail-closed). `isAvailable` may be replaced by an
 * adapter with the bundler's own resolution.
 */
function matchTarget(targets, specifier) {
  return typeof specifier === 'string' && Object.hasOwn(targets, specifier) ? targets[specifier] : null;
}

function isSpecDisabled(env, targets, specifier) {
  const d = resolveDisable(env, targets);
  return d.all || (specifier !== undefined && d.targets.includes(specifier));
}

function resolveWith(specifier, importer, ctx) {
  const target = ctx.match(specifier);
  if (!target || ctx.disabled(specifier)) return null;
  if (importer && isTinyfusedImporter(importer)) return null;
  const dir = (importer && importerDir(importer)) || ctx.rootDir;
  return ctx.isAvailable(target, dir) ? target : null;
}

export function createResolver(options = {}) {
  const { only, exclude, targets: base = DEFAULT_TARGETS, root, env } = options;
  const targets = selectTargets({ only, exclude, targets: base });
  const upstream = Object.keys(targets);
  const filter = exactFilter(upstream);
  const rootDir = root ?? globalThis.process?.cwd?.() ?? '/';
  const match = (specifier) => matchTarget(targets, specifier);
  const disabled = (specifier) => isSpecDisabled(env ?? globalThis.process?.env, base, specifier);
  const isAvailable = (target, fromDir = rootDir) => isInstalled(target, fromDir);
  const ctx = { match, disabled, isAvailable, rootDir };
  const resolve = (specifier, importer) => resolveWith(specifier, importer, ctx);
  return Object.freeze({
    targets, upstream: Object.freeze(upstream), filter, root: rootDir,
    match, isDisabled: disabled, isSelfImport: isTinyfusedImporter, isAvailable, resolve,
  });
}
