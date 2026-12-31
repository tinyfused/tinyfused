// SPDX-License-Identifier: MIT
// The one decision every tinyfused adapter (Vite, Rollup, esbuild, webpack, Next, Node, Bun, import maps) shares:
// which upstream specifier U goes to which tinyfused drop-in T, under which filters. Pure: no I/O, no Node built-ins,
// so it loads in any runtime. Filesystem questions (is this importer inside @tinyfused/*? is T installed?) live in
// node.mjs.

/** Upstream npm package -> its tinyfused drop-in (the single source of truth). */
export const DEFAULT_TARGETS = Object.freeze({
  '@huggingface/transformers': '@tinyfused/transformers',
  'kokoro-js': '@tinyfused/kokoro',
  'parakeet.js': '@tinyfused/parakeet',
  '@mintplex-labs/piper-tts-web': '@tinyfused/piper-tts-web',
});

/** Upstream package -> the versions its drop-in is tested on (oldest .. latest). The drop-in itself gates on these (an
 *  untested version sends every call to the original); doctor() places the installed version in this matrix.
 *  '@huggingface/transformers' must equal blocks/transformers-js/tf_status.js TESTED_TRANSFORMERS (a repo test checks). */
export const TESTED_UPSTREAM = Object.freeze({
  '@huggingface/transformers': ['4.3.2', '4.4.0'],
  'kokoro-js': ['1.2.1'],
  'parakeet.js': ['1.4.4'],
  '@mintplex-labs/piper-tts-web': ['1.0.5'],
});

/** Category aliases (the Python installer's names, tinyfused_runtime._categories) -> the upstream packages that
 *  accelerate something in that category. A whole package is redirected or not: `only: ['tts']` keeps
 *  @huggingface/transformers stock; `exclude: ['asr']` keeps both it and parakeet.js stock. */
export const CATEGORIES = Object.freeze({
  embeddings: Object.freeze(['@huggingface/transformers']),
  rerank: Object.freeze(['@huggingface/transformers']),
  asr: Object.freeze(['@huggingface/transformers', 'parakeet.js']),
  tts: Object.freeze(['kokoro-js', '@mintplex-labs/piper-tts-web']),
  audio: Object.freeze(['@huggingface/transformers']),
  vision: Object.freeze(['@huggingface/transformers']),
  ocr: Object.freeze(['@huggingface/transformers']),
  nlp: Object.freeze(['@huggingface/transformers']),
});

/** The scope every drop-in is published under; an importer inside it gets the genuine upstream package. */
export const TINYFUSED_SCOPE = '@tinyfused/';

const GLOBAL_DISABLE_ON = new Set(['1', 'true', 'yes', 'on', 'all', '*']);
const GLOBAL_DISABLE_OFF = new Set(['', '0', 'false', 'no', 'off']);
const TARGET_ALIASES = Object.freeze({
  transformers: '@huggingface/transformers',
  'transformers-js': '@huggingface/transformers',
  kokoro: 'kokoro-js',
  parakeet: 'parakeet.js',
  'parakeet-js': 'parakeet.js',
  piper: '@mintplex-labs/piper-tts-web',
  'piper-tts-web': '@mintplex-labs/piper-tts-web',
});

/** The global kill-switch, read live: TINYFUSED_DISABLE=1 (or true / yes / on / all / *), or malformed -> fail closed (true). */
export function isDisabled(env = globalThis.process?.env) {
  return resolveDisable(env).all;
}

function expandDisableEntry(entry, targets) {
  const lower = entry.toLowerCase();
  if (Object.hasOwn(CATEGORIES, lower)) return CATEGORIES[lower].filter((u) => Object.hasOwn(targets, u));
  if (Object.hasOwn(targets, entry)) return [entry];
  if (Object.hasOwn(targets, lower)) return [lower];
  if (Object.hasOwn(TARGET_ALIASES, lower) && Object.hasOwn(targets, TARGET_ALIASES[lower])) return [TARGET_ALIASES[lower]];
  const byTarget = Object.keys(targets).filter((u) => targets[u] === entry || targets[u].toLowerCase() === lower);
  if (byTarget.length) return byTarget;
  throw new TypeError('tinyfused: invalid TINYFUSED_DISABLE entry (expected 1/true/yes/on/all/*, 0/false/no/off, or known targets; use TINYFUSED_EXCLUDE for per-package exclusion)');
}

/**
 * Parse TINYFUSED_DISABLE cleanly into global kill-switch (`all: true`) vs explicit target-specific disable.
 * Throws a TypeError on unknown or malformed values so typos are never silently ignored.
 */
export function parseDisable(env = globalThis.process?.env, targets = DEFAULT_TARGETS) {
  const v = env?.TINYFUSED_DISABLE;
  if (v === undefined || v === null) return Object.freeze({ all: false, targets: Object.freeze([]) });
  if (typeof v !== 'string') throw new TypeError('tinyfused: TINYFUSED_DISABLE must be a string');
  const norm = v.trim().toLowerCase();
  if (GLOBAL_DISABLE_OFF.has(norm)) return Object.freeze({ all: false, targets: Object.freeze([]) });
  if (GLOBAL_DISABLE_ON.has(norm)) return Object.freeze({ all: true, targets: Object.freeze(Object.keys(targets)) });
  const parts = v.split(',');
  if (parts.some((p) => !p.trim())) throw new TypeError('tinyfused: malformed empty entry in TINYFUSED_DISABLE');
  const matched = new Set(parts.flatMap((p) => expandDisableEntry(p.trim(), targets)));
  return Object.freeze({ all: false, targets: Object.freeze(Object.keys(targets).filter((u) => matched.has(u))) });
}

/**
 * Fail-closed disable decision shared by doctor, importmap, resolver, and adapters:
 * invalid / malformed TINYFUSED_DISABLE fails closed (`all: true, invalid: true`).
 */
export function resolveDisable(env = globalThis.process?.env, targets = DEFAULT_TARGETS) {
  try {
    const d = parseDisable(env, targets);
    return Object.freeze({ all: d.all, targets: d.targets, invalid: false, error: null });
  } catch (error) {
    return Object.freeze({ all: true, targets: Object.freeze(Object.keys(targets)), invalid: true, error });
  }
}

/** Whether `upstream` is disabled by global/targeted TINYFUSED_DISABLE or excluded by TINYFUSED_EXCLUDE. */
export function isTargetDisabled(upstream, env = globalThis.process?.env, targets = DEFAULT_TARGETS) {
  const dis = parseDisable(env, targets);
  if (dis.all || dis.targets.includes(upstream)) return true;
  const { exclude } = envOptions(env ?? {});
  if (!exclude) return false;
  return !Object.hasOwn(selectTargets({ exclude, targets }), upstream);
}

function names(list, what) {
  if (list === undefined || list === null) return null;
  const arr = typeof list === 'string' ? [list] : list;
  if (!Array.isArray(arr) || arr.some((x) => typeof x !== 'string')) throw new TypeError(`tinyfused: ${what} must be a string or an array of strings`);
  return arr;
}

/** The upstream packages one filter entry names: a category, an upstream package, or a drop-in package. */
function expand(entry, targets, what) {
  if (Object.hasOwn(CATEGORIES, entry)) return CATEGORIES[entry].filter((u) => Object.hasOwn(targets, u));
  if (Object.hasOwn(targets, entry)) return [entry];
  const byTarget = Object.keys(targets).filter((u) => targets[u] === entry);
  if (byTarget.length) return byTarget;
  const valid = [...Object.keys(CATEGORIES), ...Object.keys(targets), ...Object.values(targets)];
  throw new TypeError(`tinyfused: unknown ${what} entry ${JSON.stringify(entry)} (expected one of: ${valid.join(', ')})`);
}

/**
 * The upstream -> drop-in map after `{ only, exclude }` (frozen). `only` keeps the packages any entry names;
 * `exclude` then removes the packages any entry names. An unknown entry throws (a typo must not silently disable
 * or enable acceleration).
 */
export function selectTargets({ only, exclude, targets = DEFAULT_TARGETS } = {}) {
  if (!targets || typeof targets !== 'object') throw new TypeError('tinyfused: targets must be an object');
  for (const [u, t] of Object.entries(targets)) {
    if (typeof t !== 'string' || !t) throw new TypeError(`tinyfused: target for ${u} must be a package name`);
    if (u === t) throw new TypeError(`tinyfused: ${u} cannot target itself`);
  }
  const onlyList = names(only, 'only'), excludeList = names(exclude, 'exclude');
  let keep = Object.keys(targets);
  if (onlyList) {
    const wanted = new Set(onlyList.flatMap((e) => expand(e, targets, 'only')));
    keep = keep.filter((u) => wanted.has(u));
  }
  if (excludeList) {
    const dropped = new Set(excludeList.flatMap((e) => expand(e, targets, 'exclude')));
    keep = keep.filter((u) => !dropped.has(u));
  }
  return Object.freeze(Object.fromEntries(keep.map((u) => [u, targets[u]])));
}

/** A RegExp that matches exactly the given bare specifiers (bundler filters). Never matches when the list is empty
 *  (written without look-around, so it is valid in Go RE2 hosts such as esbuild too). */
export function exactFilter(specifiers) {
  if (!specifiers.length) return /^\b$/;
  const esc = specifiers.map((s) => s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&'));
  return new RegExp(`^(?:${esc.join('|')})$`);
}

/**
 * An importer id as a plain absolute path with forward slashes, or null when it is not a file:
 * strips a Rollup virtual-module `\0` and a bundler `?query`, undoes webpack's `\0` escape (`/p\0#2/x.js` is the
 * file /p#2/x.js), decodes `file://` URLs (POSIX and Windows; a URL's `?query` / `#hash` are not part of its
 * pathname). `#` in a plain path is a path character, never a fragment.
 */
export function importerPath(importer) {
  if (typeof importer !== 'string' || !importer) return null;
  let id = importer;
  if (id.startsWith('\0')) id = id.slice(1);
  if (/^file:/i.test(id)) return fileUrlPath(id);
  if (/^[a-z][a-z0-9+.-]*:/i.test(id) && !/^[A-Za-z]:[\\/]/.test(id)) return null; // http:, data:, node:, virtual: ...
  const path = /^(?:\0[^]|[^?\0])*/.exec(id)[0];                  // up to the first unescaped `?`
  return path.replace(/\0([^])/g, '$1').replace(/\\/g, '/');
}

/** A file: URL's path (POSIX, Windows drive, UNC), or null when the URL or one of its %-escapes is malformed. */
function fileUrlPath(url) {
  let u, path;
  try { u = new URL(url); path = decodeURIComponent(u.pathname); } catch { return null; }
  if (/^\/[A-Za-z]:\//.test(path)) path = path.slice(1);         // file:///C:/x -> C:/x
  else if (u.host) path = `//${u.host}${path}`;                  // UNC
  return path.replace(/\\/g, '/');
}

/**
 * Decide from the path alone, when it can be decided: the package that owns a file inside node_modules is the one
 * after the LAST `node_modules/` segment (npm, Yarn, Bun and pnpm's `.pnpm/<id>/node_modules/<name>/` layout alike).
 * Returns true / false for node_modules paths, null when the path is outside node_modules (the caller then asks the
 * filesystem for the nearest package.json).
 */
export function nodeModulesOwnerIsTinyfused(path) {
  const i = path.lastIndexOf('/node_modules/');
  if (i < 0) return null;
  const rest = path.slice(i + '/node_modules/'.length);
  if (rest.startsWith('.pnpm/')) {
    // a file directly in the pnpm store entry, outside its node_modules: `.pnpm/@tinyfused+x@1.0.0/...`
    return rest.slice('.pnpm/'.length).startsWith('@tinyfused+');
  }
  return rest.startsWith(TINYFUSED_SCOPE);
}

const list = (v) => (typeof v === 'string' && v.trim() ? v.split(',').map((s) => s.trim()).filter(Boolean) : undefined);

/** The options tinyfused/auto reads from the environment: TINYFUSED_ONLY / TINYFUSED_EXCLUDE comma lists. */
export function envOptions(env = globalThis.process?.env ?? {}) {
  return { only: list(env.TINYFUSED_ONLY), exclude: list(env.TINYFUSED_EXCLUDE) };
}

/** TINYFUSED_QUANT values, as the Python runtime accepts them (tinyfused_runtime._env.QUANT_MODES). */
export const QUANT_MODES = Object.freeze(['auto', 'fp16', 'q8', 'bf12', 'q4']);
/** The modes that keep the original weights' values; q8, bf12 and q4 are opt-in and change precision. */
export const LOSSLESS_QUANT = Object.freeze(['auto', 'fp16']);

/** A quant setting as a mode: unset or empty -> 'auto'; case and surrounding space are ignored; anything else throws. */
export function parseQuant(value) {
  if (value !== undefined && value !== null && typeof value !== 'string') throw new TypeError(`tinyfused: invalid TINYFUSED_QUANT value ${JSON.stringify(value)} (expected one of: ${QUANT_MODES.join(', ')})`);
  const mode = (value ?? '').trim().toLowerCase() || 'auto';
  if (!QUANT_MODES.includes(mode)) throw new TypeError(`tinyfused: invalid TINYFUSED_QUANT value ${JSON.stringify(value)} (expected one of: ${QUANT_MODES.join(', ')})`);
  return mode;
}
