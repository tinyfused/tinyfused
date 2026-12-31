// SPDX-License-Identifier: MIT
// Import maps for pages without a bundler: `<script type="importmap">` routes the upstream specifier to the drop-in
// for the page's own modules, and a `scopes` entry keyed by the drop-in's base URL routes the drop-in's own import of
// the upstream back to the genuine upstream (an import map cannot see the importer otherwise; without the scope the
// drop-in would import itself). Fail-closed: a pair is redirected only when both URLs are given.
import { DEFAULT_TARGETS, resolveDisable, selectTargets } from './core.mjs';

const isObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

/** A package's URL entry: `'https://…/x.js'` or `{ url, scope }` (scope: the URL prefix every file of the package
 *  lives under; default: the directory of `url`). */
function entry(name, value) {
  const e = typeof value === 'string' ? { url: value } : value;
  if (!isObject(e) || typeof e.url !== 'string' || !e.url) throw new TypeError(`tinyfused/importmap: packages[${JSON.stringify(name)}] needs a url`);
  const scope = e.scope ?? e.url.slice(0, e.url.lastIndexOf('/') + 1);
  if (!scope || !e.url.startsWith(scope)) throw new TypeError(`tinyfused/importmap: scope ${JSON.stringify(scope)} does not contain ${e.url}`);
  if (!scope.endsWith('/')) throw new TypeError(`tinyfused/importmap: scope ${JSON.stringify(scope)} must end with /`);
  return { url: e.url, scope };
}

/**
 * `packages`: package name -> URL (or { url, scope }) for every upstream and drop-in the page may load.
 * Returns `{ imports, scopes }`. Each selected upstream U with a drop-in T: imports[U] = url(T), scopes[scope(T)][U] =
 * url(U). Upstreams without a drop-in URL (or all of them under TINYFUSED_DISABLE / `disabled: true`) map to
 * themselves. Packages not in the target table are passed through. `imports` / `scopes` given in the options are
 * merged (yours win on conflict for imports you name explicitly).
 */
function resolveMapDisable(disabled, env, activeTargets) {
  if (disabled === true) return { all: true, targets: Object.keys(activeTargets) };
  if (disabled === false) return { all: false, targets: [] };
  return resolveDisable(env ?? globalThis.process?.env, activeTargets);
}

function applyRedirects(selected, disabledSet, resolved, outImports, outScopes) {
  for (const [u, t] of Object.entries(selected)) {
    if (disabledSet.has(u) || !resolved[u] || !resolved[t]) continue; // fail-closed: disabled or missing URL
    outImports[u] = resolved[t].url;
    (outScopes[resolved[t].scope] ??= {})[u] = resolved[u].url;
  }
}

export function generateImportMap({ packages = {}, only, exclude, targets, disabled, env, imports = {}, scopes = {} } = {}) {
  if (!isObject(packages)) throw new TypeError('tinyfused/importmap: packages must be an object');
  const activeTargets = targets ?? DEFAULT_TARGETS;
  const selected = selectTargets({ only, exclude, targets: activeTargets });
  const dis = resolveMapDisable(disabled, env, activeTargets);
  const resolved = Object.fromEntries(Object.entries(packages).map(([n, v]) => [n, entry(n, v)]));
  const outImports = {}, outScopes = {};
  for (const [name, e] of Object.entries(resolved)) outImports[name] = e.url;
  if (!dis.all) applyRedirects(selected, new Set(dis.targets), resolved, outImports, outScopes);
  for (const [k, v] of Object.entries(scopes)) outScopes[k] = { ...(outScopes[k] ?? {}), ...v };
  return { imports: { ...outImports, ...imports }, scopes: outScopes };
}

/** The map as an HTML `<script type="importmap">` element (`<` escaped so no content can close the script). */
export function renderImportMap(map, { indent = 2 } = {}) {
  const json = JSON.stringify(map, null, indent).replace(/</g, '\\u003c');
  return `<script type="importmap">\n${json}\n</script>`;
}

function exportEntry(pkg) {
  const pick = (v) => {
    if (typeof v === 'string') return v;
    if (Array.isArray(v)) { for (const x of v) { const r = pick(x); if (r) return r; } return null; }
    if (isObject(v)) { for (const k of ['browser', 'import', 'module', 'default']) if (k in v) { const r = pick(v[k]); if (r) return r; } }
    return null;
  };
  const ex = pkg.exports;
  const dot = typeof ex === 'string' || Array.isArray(ex) ? ex : isObject(ex) ? (Object.keys(ex).some((k) => k.startsWith('.')) ? ex['.'] : ex) : undefined;
  return pick(dot) ?? (typeof pkg.browser === 'string' ? pkg.browser : null) ?? pkg.module ?? pkg.main ?? 'index.js';
}

/**
 * `packages` for generateImportMap from an installed node_modules (Node / Bun only): every upstream and drop-in
 * found under `<root>/node_modules`, at `<base><name>/<entry>` (entry from package.json exports: browser, import,
 * module, default; then browser / module / main). Packages that are not installed are left out (fail-closed).
 */
export async function packagesFromNodeModules({ root = globalThis.process?.cwd?.(), base = '/node_modules/', targets, only, exclude } = {}) {
  const { existsSync, readFileSync } = await import('node:fs');
  const { join } = await import('node:path');
  const selected = selectTargets({ only, exclude, ...(targets ? { targets } : {}) });
  const out = {};
  for (const name of new Set([...Object.keys(selected), ...Object.values(selected)])) {
    const file = join(root, 'node_modules', ...name.split('/'), 'package.json');
    if (!existsSync(file)) continue;
    const pkg = JSON.parse(readFileSync(file, 'utf8'));
    const rel = String(exportEntry(pkg)).replace(/^\.\//, '');
    const scope = `${base.endsWith('/') ? base : `${base}/`}${name}/`;
    out[name] = { url: `${scope}${rel}`, scope };
  }
  return out;
}
