// SPDX-License-Identifier: MIT
// tinyfused/auto: route upstream imports to installed drop-ins for a whole Node.js or Bun process, zero code changes.
//
//   node --import tinyfused/auto app.js          Node 20.6+ (registerHooks on 22.15+ / 23.5+, register() before)
//   bunfig.toml: preload = ["tinyfused/auto"]    Bun (Bun.plugin onLoad: rewrites specifiers in your own modules)
//
// Install it BEFORE the application graph loads (--import / preload). ES modules resolve their whole static import
// graph before running any of it, so `import 'tinyfused/auto'` at the top of app.js only affects modules app.js
// loads later with import(). Options come from the environment: TINYFUSED_ONLY / TINYFUSED_EXCLUDE (comma lists of
// categories or package names) and the live kill-switch TINYFUSED_DISABLE=1.
import * as nodeModule from 'node:module';
import { readFileSync } from 'node:fs';
import { dirname, extname } from 'node:path';

import { envOptions } from './core.mjs';
import { createResolver } from './index.mjs';
import { configure, resolveSync } from './node_hooks.mjs';
import { rewriteSpecifiers } from './rewrite.mjs';

/** The options tinyfused/auto reads from the environment (core.mjs; tinyfused doctor reads them the same way). */
export { envOptions };

// Bun's runtime onResolve does not see bare specifiers resolved from node_modules, so the Bun path rewrites them at
// load time instead (the Turbopack approach): every JS / TS module outside node_modules that is not part of
// @tinyfused/* gets its upstream specifiers replaced by the drop-ins Bun itself resolves from it. Modules in
// node_modules (the drop-ins included) are never touched; TINYFUSED_DISABLE is read per module.
const BUN_LOADERS = { js: 'js', mjs: 'js', cjs: 'js', jsx: 'jsx', ts: 'ts', mts: 'ts', cts: 'ts', tsx: 'tsx' };

/** Whether Bun's own resolver loads `target` from `dir` (a broken or condition-mismatched install throws). */
function bunResolves(target, dir) {
  try { return Boolean(globalThis.Bun.resolveSync(target, dir)); } catch { return false; }
}

function installBun(options) {
  const r = createResolver(options);
  globalThis.Bun.plugin({
    name: 'tinyfused',
    setup(build) {
      build.onLoad({ filter: /^(?!.*[\\/]node_modules[\\/]).*\.(?:[cm]?[jt]s|[jt]sx)$/ }, (args) => {
        const contents = readFileSync(args.path, 'utf8');
        const loader = BUN_LOADERS[extname(args.path).slice(1)] ?? 'js';
        if (r.isDisabled() || r.isSelfImport(args.path)) return { contents, loader };
        const dir = dirname(args.path);
        const usable = Object.fromEntries(Object.entries(r.targets).filter(([u, t]) => contents.includes(u) && bunResolves(t, dir)));
        return { contents: rewriteSpecifiers(contents, usable), loader };
      });
    },
  });
  return { runtime: 'bun', mode: 'Bun.plugin', targets: r.targets };
}

function installNode(options) {
  if (typeof nodeModule.registerHooks === 'function') {
    configure(options);
    const handle = nodeModule.registerHooks({ resolve: resolveSync });
    return { runtime: 'node', mode: 'registerHooks', targets: createResolver(options).targets, deregister: () => handle.deregister() };
  }
  if (typeof nodeModule.register === 'function') {
    nodeModule.register('./node_hooks.mjs', { parentURL: import.meta.url, data: { only: options.only, exclude: options.exclude } });
    return { runtime: 'node', mode: 'register', targets: createResolver(options).targets };
  }
  throw new Error(`tinyfused/auto needs Node.js 20.6+ (module.register); this is ${process.version}`);
}

let current = null;

/** Install the hooks (idempotent; a second call with other options replaces registerHooks hooks). */
export function install(options = envOptions()) {
  if (current && current.deregister) current.deregister();
  else if (current) return current;
  current = typeof globalThis.Bun !== 'undefined' && typeof globalThis.Bun.plugin === 'function' ? installBun(options) : installNode(options);
  return current;
}

export const installed = install();
