// SPDX-License-Identifier: MIT
// The filesystem half of the resolver (Node / Bun / Deno with node: built-ins): which package owns an importer, and
// whether a drop-in is installed where the consumer would resolve it. Every answer is cached per directory.
import { existsSync, readFileSync, realpathSync } from 'node:fs';
import { dirname, join } from 'node:path';

import { TINYFUSED_SCOPE, importerPath, nodeModulesOwnerIsTinyfused } from './core.mjs';

const ownerCache = new Map();   // directory -> owning package name ('' when none)

function realpath(p) {
  try { return realpathSync.native(p).replace(/\\/g, '/'); } catch { return p; }
}

/** The name in the nearest package.json that has one, walking up from `dir` ('' when none). Cached per directory. */
export function owningPackageName(dir) {
  const seen = [];
  let d = dir, name = '';
  for (;;) {
    if (ownerCache.has(d)) { name = ownerCache.get(d); break; }
    seen.push(d);
    const file = join(d, 'package.json');
    if (existsSync(file)) {
      try {
        const n = JSON.parse(readFileSync(file, 'utf8')).name;
        if (typeof n === 'string' && n) { name = n; break; }
      } catch { /* unreadable / invalid package.json: keep walking */ }
    }
    const up = dirname(d);
    if (up === d) break;
    d = up;
  }
  for (const s of seen) ownerCache.set(s, name);
  return name;
}

/**
 * Whether `importer` (a path, a file:// URL, a bundler id with ?query or \0) belongs to a package in @tinyfused/*:
 * then its own import of the upstream package must get the genuine upstream, never itself. Symlinks (workspace links,
 * `npm link`, pnpm) are followed with realpath; inside node_modules the owner is read from the path (the last
 * node_modules/ segment), elsewhere (a monorepo checkout such as blocks/<name>/) from the nearest named package.json.
 */
export function isTinyfusedImporter(importer) {
  const path = importerPath(importer);
  if (!path) return false;
  const direct = nodeModulesOwnerIsTinyfused(path);
  if (direct === true) return true;
  const real = realpath(path);
  const viaReal = nodeModulesOwnerIsTinyfused(real);
  if (viaReal !== null) return viaReal;
  return owningPackageName(dirname(real)).startsWith(TINYFUSED_SCOPE);
}

const availableCache = new Map(); // `${target}\0${dir}\0${conditions}` -> boolean

/** The conditions Node uses for an ES module import; the fallback's default host (Turbopack, plain resolve()). */
export const NODE_IMPORT_CONDITIONS = Object.freeze(['node', 'import', 'default']);

/**
 * The target a package's `exports` maps "." to under `conditions`, as a resolver picks it: at each conditional
 * object the first key in object order that is `default` or one of `conditions`, then only that branch (a branch with
 * no match falls through to the next key); in an array the first entry that yields a target. `types` is a key like any
 * other, so it is never chosen unless the caller names it. undefined when nothing matches; null when "." is blocked.
 */
function exportsTarget(t, conditions) {
  if (typeof t === 'string') return t;
  if (t === null) return null;
  if (Array.isArray(t)) {
    for (const x of t) { const r = exportsTarget(x, conditions); if (r !== undefined) return r; }
    return undefined;
  }
  if (typeof t !== 'object') return undefined;
  for (const [k, v] of Object.entries(t)) {
    if (k !== 'default' && !conditions.includes(k)) continue;
    const r = exportsTarget(v, conditions);
    if (r !== undefined) return r;
  }
  return undefined;
}

/** The file a host with `conditions` loads for the package's main entry, or null when it loads none. */
function entryFile(pkgDir, pkg, conditions) {
  const ex = pkg.exports;
  if (ex === undefined || ex === null) {
    const main = typeof pkg.main === 'string' && pkg.main ? join(pkgDir, pkg.main) : null;
    const tries = main ? [main, `${main}.js`, `${main}.json`, join(main, 'index.js')] : [];
    return [...tries, join(pkgDir, 'index.js')].find((f) => existsSync(f)) ?? null;
  }
  const subpaths = typeof ex === 'object' && !Array.isArray(ex) && Object.keys(ex).some((k) => k.startsWith('.'));
  const target = exportsTarget(subpaths ? ex['.'] : ex, conditions);
  if (typeof target !== 'string' || !target.startsWith('./')) return null;
  const file = join(pkgDir, target);
  return existsSync(file) ? file : null;                 // exports targets are exact: no extension guessing
}

/** Whether the package directory holds a package.json whose main entry, under `conditions`, is an existing file. */
function hasEntry(pkgDir, conditions) {
  let pkg;
  try { pkg = JSON.parse(readFileSync(join(pkgDir, 'package.json'), 'utf8')); } catch { return false; }
  return !!pkg && typeof pkg === 'object' && entryFile(pkgDir, pkg, conditions) !== null;
}

/**
 * Whether package `target` is installed where Node-style resolution from `fromDir` finds it: the nearest ancestor's
 * node_modules/<target>, and the entry a host with `conditions` would load is a file that exists (a partial install,
 * a broken publish, or an entry only for other conditions counts as not installed). The fallback for hosts that offer
 * no resolver of their own; every adapter that has one (Node, Bun, webpack, Rollup, Vite, esbuild, Next) asks it
 * instead. Checked once per (target, directory, conditions); the fail-closed half of the contract.
 */
export function isInstalled(target, fromDir, conditions = NODE_IMPORT_CONDITIONS) {
  const seen = [];
  let d = realpath(fromDir), found = false;
  for (;;) {
    const key = `${target}\0${d}\0${conditions}`;
    if (availableCache.has(key)) { found = availableCache.get(key); break; }
    seen.push(key);
    const pkgDir = join(d, 'node_modules', ...target.split('/'));
    if (existsSync(pkgDir)) { found = hasEntry(pkgDir, conditions); break; }  // the nearest install wins, loadable or not
    const up = dirname(d);
    if (up === d) break;
    d = up;
  }
  for (const k of seen) availableCache.set(k, found);
  return found;
}

/** The directory an importer lives in (for availability checks), or null. */
export function importerDir(importer) {
  const p = importerPath(importer);
  return p ? dirname(p) : null;
}

/** Forget every cached answer (tests; long-lived dev servers after an install). */
export function clearCaches() {
  ownerCache.clear();
  availableCache.clear();
}

/**
 * The nearest install of package `name` from `fromDir` (Node-style walk up node_modules): its directory, the version
 * in its package.json and the entry a host with `conditions` loads (null when none). null when it is not installed
 * or its package.json is unreadable. Read from disk, so a package whose `exports` hides ./package.json still answers.
 */
export function installedPackage(name, fromDir, conditions = NODE_IMPORT_CONDITIONS) {
  for (let d = realpath(fromDir); ; d = dirname(d)) {
    const dir = join(d, 'node_modules', ...name.split('/'));
    if (existsSync(dir)) {
      let pkg;
      try { pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')); } catch { return null; }
      if (!pkg || typeof pkg !== 'object') return null;
      return { dir, version: typeof pkg.version === 'string' ? pkg.version : null, entry: entryFile(dir, pkg, conditions) };
    }
    if (dirname(d) === d) return null;
  }
}
