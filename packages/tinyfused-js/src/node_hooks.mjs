// SPDX-License-Identifier: MIT
// Node.js module customization hooks for tinyfused/auto. One decision function, two shapes: synchronous for
// module.registerHooks() (Node 22.15+ / 23.5+, in-thread: TINYFUSED_DISABLE changes made at run time are seen) and
// asynchronous for module.register() (Node 20.6+, off-thread: the hooks thread reads its copy of the environment).
//
// A selected upstream specifier imported from outside @tinyfused/* resolves to its drop-in when Node itself can
// resolve the drop-in from that parent (the real availability check: no drop-in installed -> the upstream resolves
// untouched). Imports from inside @tinyfused/* (the drop-in's own `import '<upstream>'`) always get the upstream.
import { createResolver } from './index.mjs';

let resolver = null;

/** Configure the hooks (register(): called through `initialize` with the serialisable options). */
export function configure(options = {}) {
  resolver = createResolver(options);
  return resolver;
}

/** The drop-in to try for this request, or null. */
function candidate(specifier, context) {
  const r = resolver ?? configure();
  const target = r.match(specifier);
  if (!target || r.isDisabled(specifier)) return null;
  const parent = context && context.parentURL;
  if (!parent || r.isSelfImport(parent)) return null;
  return target;
}

export function resolveSync(specifier, context, nextResolve) {
  const target = candidate(specifier, context);
  if (target) {
    // Any failure to resolve the drop-in (not installed, broken package.json, path not exported) -> the upstream.
    try { return nextResolve(target, context); } catch { /* fail-closed */ }
  }
  return nextResolve(specifier, context);
}

// module.register() hooks (run in the loader thread).
export async function initialize(data) { configure(data ?? {}); }

export async function resolve(specifier, context, nextResolve) {
  const target = candidate(specifier, context);
  if (target) {
    try { return await nextResolve(target, context); } catch { /* fail-closed */ }
  }
  return nextResolve(specifier, context);
}
