// SPDX-License-Identifier: MIT
import { splitEncoder } from './graph.js';
import { createProduct } from './product.js';
import { wrapSession } from './session.js';
import { parakeetDisableReason } from '../parakeet_version.js';

const supported = new Set([
  'backend',
  'revision',
  'cpuThreads',
  'progress',
  'encoderQuant',
  'decoderQuant',
  'preprocessorBackend',
  'verbose',
]);
export function eligible(sdk, opts) {
  return (
    opts.backend === 'wasm' &&
    sdk.MODELS?.['parakeet-tdt-0.6b-v3']?.repoId === 'ysdede/parakeet-tdt-0.6b-v3-onnx' &&
    Object.keys(opts).every((k) => supported.has(k)) &&
    [undefined, 'int8'].includes(opts.encoderQuant) &&
    [undefined, 'int8'].includes(opts.decoderQuant) &&
    [undefined, 'js'].includes(opts.preprocessorBackend) &&
    !!globalThis.crypto?.subtle &&
    typeof WebAssembly !== 'undefined'
  );
}

async function prepare(files) {
  // ORT's Node entry treats SDK blob:nodedata URLs as filesystem paths.
  if (files.urls.encoderUrl?.startsWith('blob:nodedata:')) return null;
  if (files.filenames.encoder !== 'encoder-model.int8.onnx' || files.urls.encoderDataUrl) return null;
  const response = await fetch(files.urls.encoderUrl);
  if (!response.ok) return null;
  return splitEncoder(new Uint8Array(await response.arrayBuffer()));
}

function noteWasmFallback(status, reason) {
  status.calls.original++;
  if (!Array.isArray(status.fallbacks)) status.fallbacks = [];
  if (status.fallbacks.length < 50) status.fallbacks.push(reason);
}

async function settleAll(tasks) {
  const results = await Promise.allSettled(tasks.map(async (fn) => fn()));
  const failed = results.find((r) => r.status === 'rejected');
  if (failed) throw failed.reason;
}

async function releaseModelResources(model, seen) {
  if (!model || seen.has(model)) return;
  seen.add(model);
  if (typeof model.dispose === 'function') {
    await model.dispose();
    return;
  }
  const sessions = [model.encoderSession, model.joinerSession].filter((s) => typeof s?.release === 'function');
  await settleAll(sessions.map((s) => () => s.release()));
}

function wrapSessionRelease(session, onRelease) {
  if (typeof session?.release !== 'function') return;
  const baseRelease = session.release.bind(session);
  let done = null;
  session.release = () => (done ??= onRelease(baseRelease));
}

function createIdleGate() {
  let closed = false, active = 0, idleP = null, drain = null;
  return {
    isClosed: () => closed,
    close() { closed = true; },
    enter() { active++; },
    leave() {
      if (--active === 0 && drain) { const r = drain; drain = idleP = null; r(); }
    },
    waitIdle() {
      return active ? (idleP ??= new Promise((r) => { drain = r; })) : Promise.resolve();
    },
  };
}

function createFallbackTracker(sdk, id, opts, gate) {
  const fallbacks = new Set(), released = new WeakSet();
  let origP = null, cleanupP = null;
  return {
    getOriginal() {
      return (origP ??= sdk.fromHub(id, opts)
        .then((m) => { if (m) fallbacks.add(m); return m; })
        .catch((e) => { origP = null; throw e; }));
    },
    cleanup() {
      return (cleanupP ??= drainFallbacks(gate, () => { const p = origP; origP = null; return p; }, fallbacks, released));
    },
  };
}

async function drainFallbacks(gate, takePending, fallbacks, released) {
  gate.close();
  await gate.waitIdle();
  const pending = takePending();
  if (pending) {
    const m = await pending.catch(() => null);
    if (m) fallbacks.add(m);
  }
  const list = [...fallbacks];
  fallbacks.clear();
  await settleAll(list.map((m) => () => releaseModelResources(m, released)));
}

function attachWasmDispose(model, gate, tracker) {
  const releaseHook = async (baseRelease) => {
    gate.close();
    await gate.waitIdle();
    await settleAll([() => baseRelease(), () => tracker.cleanup()]);
  };
  wrapSessionRelease(model.encoderSession, releaseHook);
  wrapSessionRelease(model.joinerSession, releaseHook);
  const baseDispose = typeof model.dispose === 'function' ? model.dispose.bind(model) : null;
  model.dispose = async function () {
    gate.close();
    await gate.waitIdle();
    const primary = baseDispose
      ? [() => baseDispose()]
      : [() => model.encoderSession?.release?.(), () => model.joinerSession?.release?.()];
    await settleAll([...primary, () => tracker.cleanup()]);
  };
}

export function wrapWasmModel(model, sdk, id, opts, status) {
  if (typeof model?.transcribe !== 'function') return model;
  const fastTranscribe = model.transcribe.bind(model);
  const gate = createIdleGate();
  const tracker = createFallbackTracker(sdk, id, opts, gate);
  model.transcribe = async function (...args) {
    if (gate.isClosed()) throw new Error('Parakeet WASM model disposed');
    gate.enter();
    try {
      const dis = parakeetDisableReason();
      if (!dis) return await fastTranscribe(...args);
      noteWasmFallback(status, dis);
      return await (await tracker.getOriginal()).transcribe(...args);
    } finally {
      gate.leave();
    }
  };
  attachWasmDispose(model, gate, tracker);
  return model;
}

async function attach(model, plan, product, sdk, id, opts) {
  const status = {
    accelerated: true,
    path: 'tinyfused',
    kernels: 'wasm-i8-linear-pos',
    calls: { accelerated: 0, original: 0 },
    projections: 0,
    reasons: [],
    reason: null,
  };
  let positions;
  try {
    positions = await model.ort.InferenceSession.create(new Uint8Array(await plan.positions.arrayBuffer()), {
      executionProviders: ['wasm'],
    });
    model.encoderSession = wrapSession(
      model.encoderSession,
      model.ort,
      positions,
      plan.layers,
      product,
      status,
    );
    model.tinyfused = status;
    return wrapWasmModel(model, sdk, id, opts, status);
  } catch (e) {
    const sessions = [positions, model.encoderSession, model.joinerSession].filter(Boolean);
    await Promise.allSettled(sessions.map(async (s) => s.release()));
    throw e;
  }
}

// Only recover while loading. After the SDK sees user audio, encoder and
// decoder errors propagate directly, with no second transcription.
export async function loadWasm(sdk, id, opts) {
  const files = await sdk.getParakeetModel(sdk.MODELS[id]?.repoId || id, opts);
  const config = {
    ...files.urls,
    filenames: files.filenames,
    preprocessorBackend: files.preprocessorBackend,
    ...opts,
  };
  let preparedUrl;
  try {
    let reason = 'unsupported WASM encoder artifact';
    try {
      const product = await createProduct();
      const plan = await prepare(files);
      if (plan) {
        preparedUrl = URL.createObjectURL(plan.encoder);
        const model = await sdk.ParakeetModel.fromUrls({ ...config, encoderUrl: preparedUrl });
        return { model: await attach(model, plan, product, sdk, id, opts) };
      }
    } catch (error) {
      reason = 'WASM position setup failed (' + (error?.name || 'Error') + ')';
    }
    return { model: await sdk.ParakeetModel.fromUrls(config), reason };
  } finally {
    for (const url of new Set([...Object.values(files.urls), preparedUrl]))
      if (url?.startsWith('blob:')) URL.revokeObjectURL(url);
  }
}
