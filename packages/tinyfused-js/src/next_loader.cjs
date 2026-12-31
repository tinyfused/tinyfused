// SPDX-License-Identifier: MIT
// Turbopack / webpack loader used by tinyfused/next for Turbopack builds: rewrites upstream specifiers to their
// drop-ins in every module except those inside @tinyfused/* (the drop-in must import the genuine upstream), only for
// drop-ins whose Node ESM entry exists (node.mjs) AND that the host itself resolves from the module (this.getResolve,
// when the loader context has it), and not at all when TINYFUSED_DISABLE is set (read per file). Both must agree:
// Turbopack's getResolve ignores dependencyType (it resolves a `require`-only file for an ESM import), and a loader
// cannot know which conditions the importing compile will use, so either check saying no keeps the upstream.
// CommonJS so every loader runner can load it; the decision code is shared with the ESM adapters.
'use strict';

const { dirname } = require('node:path');

/** Whether `target` loads from `dir`: its Node ESM entry exists, and the host's resolver (when the loader context
 *  has one) finds it. A host resolver that throws, when made or when asked, counts as "not found" (fail-closed). */
async function resolvable(loaderContext, isInstalled, target, dir) {
  if (!isInstalled(target, dir)) return false;
  if (typeof loaderContext.getResolve !== 'function') return true;
  try { return Boolean(await loaderContext.getResolve({ dependencyType: 'esm' })(dir, target)); } catch { return false; }
}

module.exports = function tinyfusedLoader(source) {
  const callback = this.async();
  const options = (typeof this.getOptions === 'function' ? this.getOptions() : this.query) || {};
  const file = this.resourcePath;
  Promise.all([import('./index.mjs'), import('./rewrite.mjs')]).then(async ([{ createResolver, isTinyfusedImporter, isInstalled }, { rewriteSpecifiers }]) => {
    const r = createResolver({ only: options.only ?? undefined, exclude: options.exclude ?? undefined, targets: options.targets ?? undefined });
    const text = String(source);
    if (r.isDisabled() || !file || isTinyfusedImporter(file)) return callback(null, source);
    const dir = dirname(file);
    const usable = {};
    for (const [u, t] of Object.entries(r.targets)) {
      if (text.includes(u) && await resolvable(this, isInstalled, t, dir)) usable[u] = t;
    }
    return callback(null, rewriteSpecifiers(text, usable));
  }).catch((error) => callback(error));
};
