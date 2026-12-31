// SPDX-License-Identifier: MIT
// With both graphs on one WASM32 heap, inference failed with std::bad_alloc.
// Use the peer's WASM entry point only when it owns a separate, unused engine.
function supported(options) {
  return options.numThreads === 8 && typeof options.wasmPaths === 'string' &&
    options.simd === undefined && !options.proxy && !options.trace && !options.wasmBinary && !options.initTimeout;
}

function independent(a, b) {
  return b.env.versions.web === '1.31.1' && a.env !== b.env &&
    a.InferenceSession !== b.InferenceSession && a.Tensor !== b.Tensor;
}

function directory(scope, prefix) {
  if (!URL.canParse(prefix)) return false;
  const url = new URL(prefix);
  return ['http:', 'https:'].includes(url.protocol) && url.origin === scope.location.origin &&
    url.pathname.endsWith('/') && prefix === url.origin + url.pathname;
}

function localPrefix(scope, env) {
  if (!scope.crossOriginIsolated || env.trace || !supported(env.wasm)) return;
  const prefix = env.wasm.wasmPaths;
  if (directory(scope, prefix)) return prefix;
}

export function pinLoader(scope, env, load) {
  const prefix = localPrefix(scope, env);
  if (!prefix) return;
  return async () => {
    const module = await load();
    if (localPrefix(scope, env) !== prefix) throw Error('WASM directory changed');
    return module;
  };
}

function claim(options, owned, prefix) {
  if (owned || Reflect.ownKeys(options).length) return owned;
  return Object.assign(options, { numThreads: 8, wasmPaths: prefix });
}

function reserve(primary, load, scope) {
  let owned;
  return async () => {
    const prefix = localPrefix(scope, primary.env);
    if (!prefix) return;
    const runtime = await load();
    const compatible = () => independent(primary, runtime) && !runtime.env.trace &&
      localPrefix(scope, primary.env) === prefix;
    if (!compatible()) return;
    owned = claim(runtime.env.wasm, owned, prefix);
    const current = () => compatible() && owned === runtime.env.wasm &&
      localPrefix(scope, runtime.env) === prefix;
    if (current()) return { runtime, current };
  };
}

export function separateHeap(primary, load, scope = globalThis) {
  const available = reserve(primary, load, scope);
  let busy = false;
  return async create => {
    if (busy) return;
    busy = true;
    let plan, lease;
    try {
      lease = await available();
      if (!lease) return;
      plan = await create(lease.runtime);
    } finally {
      if (!plan) busy = false;
    }
    // A failed release cannot guarantee space for another copy.
    async function dispose() {
      await plan.dispose();
      busy = false;
    }
    try {
      if (lease.current()) return { ...plan, dispose };
    } catch {
      // A setting can become unreadable while ORT is opening the graph.
    }
    await dispose();
  };
}
