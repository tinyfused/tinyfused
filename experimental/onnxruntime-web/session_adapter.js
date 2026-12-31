// SPDX-License-Identifier: MIT
import { GpuRefusal } from './gpu_refusal.js';
import { admission, dispatcher, kernelOf } from './session_calls.js';
import { load } from './model_source.js';
import { Unsupported } from './onnx.js';

const sessions = new WeakMap(), reasons = new WeakMap(), access = new WeakMap();
const queued = new WeakMap();

// An ordinary import can open a pinned Plan-90 graph. Only this plan gets
// queue-time admission and Plan-90 refusal semantics, never a global switch.
export function queuedPlan(plan, check, report) {
  queued.set(plan, { check, report });
  return plan;
}

// A compiler may prepare counters before its final eligibility check.
// Never publish them for a plan discarded before attachment.
export function attachedRecord(records, session) {
  if (sessions.has(session)) return records.get(session);
}

export function status(session) {
  const snapshot = sessions.get(session);
  return snapshot && { ...snapshot };
}

// Plan-90 has its own live switch and its own per-call record. Do not mix
// the current ORT environment into the history of a completed call.
export function permanentReason(session) {
  return reasons.get(session);
}

// Why ORT runs a session although TinyFused may have kernels for its model.
export function reason(session) {
  const live = access.get(session);
  return permanentReason(session) ?? live?.check?.() ?? live?.latest?.reason ?? live?.report?.(session);
}

// Match by identity without inspecting metadata on unrelated compilers.
const wavCompilers = new WeakSet();
export function registerWavCompiler(compile) {
  wavCompilers.add(compile);
  return compile;
}

// A getter can publish a data property, including by removing its shadow
// of an inherited value. Inspect descriptors only, never retry the getter.
function switchField(object, key) {
  if (object == null || !(key in Object(object))) return;
  let seen;
  for (let owner = Object(object); owner && !seen?.has(owner); owner = Object.getPrototypeOf(owner)) {
    const field = Object.getOwnPropertyDescriptor(owner, key);
    if (field) return field;
    (seen ??= new Set()).add(owner);
  }
}

function readSetting(object, key) {
  const getter = switchField(object, key)?.get;
  return { object, key, getter, value:object?.[key] };
}

function published(object, read, unreadable) {
  const field = switchField(object, read.key);
  if (!field || Object.hasOwn(field, 'value')) return field?.value;
  // A new accessor or a different receiver has never been validated.
  if (object !== read.object || field.get !== read.getter) throw Error(unreadable);
  return read.value;
}

export function finalSwitch(matches, unreadable, inspect = undefined) {
  const browser = readSetting(globalThis, 'TINYFUSED_DISABLE');
  if (matches(browser.value)) return true;
  const host = readSetting(globalThis, 'process');
  const env = readSetting(host.value, 'env');
  const node = readSetting(env.value, 'TINYFUSED_DISABLE');
  if (matches(node.value)) return true;
  // The switch getters can change ORT, and the ORT getters can publish a
  // new switch. Inspect the live settings before checking publication.
  inspect?.();
  const current = published(published(globalThis, host, unreadable), env, unreadable);
  return matches(published(globalThis, browser, unreadable)) || matches(published(current, node, unreadable));
}

// A URL has no known model family until loading finishes. Remember the
// family switch on this create call, without reading either setting twice.
const familySwitches = new WeakMap();
function switchedOff(value, entry, initial, family) {
  if (value === true || value === 1) return true;
  if (typeof value !== 'string') return false;
  if (/^(1|true|yes|on)$/i.test(value.trim())) return true;
  return value.split(',').some(id => {
    const name = id.trim();
    if (initial && name === 'vit') initial.vit = true;
    if (initial && (name === 't5bart' || name === 't5')) initial.flan = true;
    if (initial && name === 'wav2vec2') initial.wav2vec2 = true;
    return name === family || matchesEntry(name, entry);
  });
}

export function matchesEntry(name, entry) {
  return name === 'onnxruntime-web' || name === '@tinyfused/onnxruntime-web' ||
    name === entry || name === '@tinyfused/' + entry;
}

function disabled(entry, initial) {
  if (entry && (switchedOff(globalThis.TINYFUSED_DISABLE, entry, initial) ||
      switchedOff(globalThis.process?.env?.TINYFUSED_DISABLE, entry, initial))) return 'disabled: TINYFUSED_DISABLE';
}

function versionChange(current, expected) {
  if (current !== expected) return 'ONNX Runtime Web version changed, expected ' + expected;
}

function stillPublished({ object, key, value }) {
  const field = switchField(object, key);
  return field ? Object.hasOwn(field, 'value') && field.value === value : value === undefined;
}

// W12 uses the WASM proxy setting for both providers, but only its WASM
// kernels require one thread. Never trust a sibling that changed during a
// read, or re-enter an accessor to check what it published.
function wavSettings(ort, version, backend, unreadable) {
  const env = ort.env, pins = [];
  function read(object, key) {
    const value = object[key];
    pins.push({ object, key, value });
    return value;
  }
  const wasm = read(env, 'wasm');
  if (read(wasm, 'proxy')) return 'Wav2Vec2 WASM proxy enabled';
  if (backend === 'wasm' && read(wasm, 'numThreads') !== 1)
    return 'Wav2Vec2 requires env.wasm.numThreads = 1 on WASM';
  const changed = versionChange(read(read(env, 'versions'), 'web'), version);
  if (changed) return changed;
  if (ort.env !== env || !pins.every(stillPublished)) return unreadable;
  // A descriptor trap can change a sibling already inspected. Check in
  // reverse too, without invoking getters again. A Proxy could still
  // delay a mutation until the final check of the second pass.
  for (let i = pins.length - 1; i >= 0; i--)
    if (!stillPublished(pins[i])) return unreadable;
}

// Retain the exact version, even if the replacement would also be a
// supported peer. A compiler chosen for one pin cannot run on another.
export function pin(ort, entry) {
  const switches = { vit: false, flan: false, wav2vec2: false, wavBackend: undefined };
  const off = disabled(entry, switches);
  if (off) return off;
  const version = ort.env?.versions?.web;
  if (entry && version !== '1.31.1' && !(entry === 'onnxruntime-web' && version === '1.22.0'))
    return 'unsupported ONNX Runtime Web version for ' + entry;
  function recheck() {
    if (!switches.wavBackend) return disabled(entry) ?? versionChange(ort.env?.versions?.web, version);
    const unreadable = 'Could not revalidate session configuration';
    try {
      let changed;
      const off = finalSwitch(value => switchedOff(value, entry, undefined, 'wav2vec2'), unreadable,
        () => { changed = wavSettings(ort, version, switches.wavBackend, unreadable); });
      return off ? 'disabled: TINYFUSED_DISABLE' : changed;
    } catch { return unreadable; }
  }
  if (entry) familySwitches.set(recheck, switches);
  return recheck;
}

function ownValue(object, key) {
  return object && Object.getOwnPropertyDescriptor(object, key)?.value;
}

function singleBackend(providers) {
  if (!Array.isArray(providers) || providers.length !== 1) return;
  const name = ownValue(providers, 0);
  if (name === 'wasm' || name === 'webgpu') return name;
}

// ORT writes these defaults into a caller's options during create(). Skip them,
// so that one options object selects the same path for every session.
function added(object, key, backend) {
  const value = ownValue(object, key);
  if (key === 'use_ort_model_bytes_directly') return value === '1';
  return key === 'enableMemPattern' && backend === 'webgpu' && value === false;
}

// The session entries the caller chose, or undefined for any other setting.
function sessionEntries(options, backend) {
  const keys = Reflect.ownKeys(options).filter((key) => !added(options, key, backend));
  if (keys.length === 1) return new Map();
  const extra = ownValue(options, 'extra');
  const session = ownValue(extra, 'session');
  if (keys.length !== 2 || !session || Reflect.ownKeys(extra).length !== 1) return;
  const chosen = Reflect.ownKeys(session).filter((key) => !added(session, key));
  return new Map(chosen.map((key) => [key, ownValue(session, key)]));
}

// Names the single provider and whether ORT must not fall back to the CPU.
function route(options) {
  if (!options || Object.getPrototypeOf(options) !== Object.prototype) return;
  const backend = singleBackend(ownValue(options, 'executionProviders'));
  const entries = backend && sessionEntries(options, backend);
  if (!entries) return;
  if (!entries.size) return { backend, strict: false };
  if (backend === 'webgpu' && entries.size === 1 && entries.get('disable_cpu_ep_fallback') === '1')
    return { backend, strict: true };
}

function candidate(ort, lookup, special, bytes, options, ...rest) {
  const readable = bytes instanceof Uint8Array || bytes instanceof ArrayBuffer;
  if (rest.length || !readable || ort.env.wasm.proxy) return;
  const chosen = route(options);
  if (!chosen) return special?.(ort, bytes.byteLength, options);
  const { backend, strict } = chosen;
  const compile = lookup(bytes.byteLength, ort.env, backend, strict);
  if (typeof compile === 'string') return compile;
  if (compile) return { backend, compile };
}

// The kernels have one thread, and ORT with several is faster than most of them.
// A compiler states its condition in `threads`. Without one it needs one ORT
// thread on WASM, and 1 asks for that on WebGPU too. 'any' marks a graph that
// ORT still runs, or whose kernels are faster than ORT with several threads.
function tooManyThreads({ backend, compile: { threads } }, { numThreads }) {
  const limited = threads === 1 || (backend === 'wasm' && threads !== 'any');
  if (limited && numThreads > 1)
    return `ORT runs this session because of several ORT threads (${numThreads}). TinyFused's kernels ` +
      'for a model of this size use one. To use them, set env.wasm.numThreads = 1 before the first session.';
}

function messageOf(error) {
  try {
    const message = Object.getOwnPropertyDescriptor(error, 'message')?.value;
    if (typeof message === 'string' && message.trim()) return message;
  } catch { /* Do not inspect foreign getters. */ }
}

const refusal = error =>
  `ORT runs this session because the GPU refused the work of TinyFused's kernel: ${messageOf(error) ?? 'unknown cause'}`;

function setupFailure(error) {
  try {
    if (error instanceof GpuRefusal) return refusal(error);
    if (error instanceof Unsupported) return messageOf(error);
  } catch { /* An opaque exception must not replace the usable ORT session. */ }
}

async function closeBoth(...closers) {
  const errors = [];
  for (const close of closers) {
    try {
      await close();
    } catch (error) {
      errors.push(error);
    }
  }
  if (errors.length > 1) throw new AggregateError(errors, 'Failed to release both sessions');
  if (errors.length) throw errors[0];
}

// A reactive proxy or an inheriting object is still this session. Releasing
// only its ORT half would leak the plan. Another session's receiver is not.
function same(self, session, { run, release }) {
  return self === session || self?.run === run || self?.release === release;
}

// ORT Web 1.22 and 1.31 include the original handle in errors after release.
// Keep only the suffix. Re-entering ORT may target an already reused handle.
function sessionIdSuffix(session) {
  try {
    const id = ownValue(ownValue(session, 'handler'), 'sessionId');
    if (Number.isSafeInteger(id) && id > 0) return ': ' + id;
  } catch { /* A wrapped session may hide its handler. */ }
  return '';
}

function attach(ort, session, plan, check, revalidate, report) {
  const suffix = sessionIdSuffix(session);
  const state = { webgpu: 0, wasm: 0, original: 0, released: false };
  sessions.set(session, state);
  const original = { run: session.run, release: session.release };
  const calls = admission();
  let kernel = kernelOf(plan, ort.Tensor);
  const live = (check || revalidate) && { check: check ?? revalidate, report };
  if (live) access.set(session, live);
  let dispatch = dispatcher(ort, kernel, state, {
    access: check && live,
    planAccess: revalidate && live,
    original: (args) => original.run.apply(session, args),
    refused(error) {
      if (!reasons.has(session)) reasons.set(session, refusal(error));
    },
  });
  // Calls with fetches or options go straight to ORT, bypassing readInputs.
  let beginCall = Object.hasOwn(plan, 'beginCall') ? plan.beginCall : undefined;
  async function run(feeds, fetches, options) {
    if (!same(this, session, methods)) return original.run.apply(this, arguments);
    if (state.released) throw Error('cannot run inference. invalid session id' + suffix);
    // Admit the call before reading inputs. Even a reentrant release must
    // wait for both the original and accelerated paths to finish.
    return calls.admit(() => dispatch(arguments, beginCall?.(arguments.length)));
  }
  async function release() {
    if (!same(this, session, methods)) return original.release.call(this);
    if (state.released) throw Error('cannot release session. invalid session id' + suffix);
    state.released = true;
    await calls.idle();
    if (live) live.check = undefined;
    // The client may retain the released session and its method aliases.
    // Once drained, no call needs the plan. Keep cleanup local so a rejected
    // close promise and its error cannot retain a runner through the session.
    const close = kernel.close;
    beginCall = dispatch = kernel = undefined;
    await closeBoth(close, () => original.release.call(session));
  }
  const methods = { run, release };
  for (const [name, value] of Object.entries(methods))
    Object.defineProperty(session, name, { configurable: true, writable: true, value });
  return session;
}

// Counts the calls of a model that ORT runs after a change by TinyFused.
function counted(session, backend) {
  const state = { webgpu: 0, wasm: 0, original: 0, released: false };
  sessions.set(session, state);
  const { run, release } = session;
  const methods = {
    async run() {
      const result = await run.apply(this, arguments);
      if (same(this, session, methods)) state[backend]++;
      return result;
    },
    async release() {
      await release.apply(this, arguments);
      if (same(this, session, methods)) state.released = true;
    },
  };
  for (const [name, value] of Object.entries(methods))
    Object.defineProperty(session, name, { configurable: true, writable: true, value });
  return session;
}

const unsupportedGraph = 'unsupported graph for this provider and version';
const graphCompilers = new WeakMap();
// Only a private FLAN copy created here can supply the WASM heap. Never
// attach an ArrayBuffer or a WebAssembly.Memory received from the caller.
const flanCopies = new WeakMap();
export function takeFlanCopy(bytes) {
  const memory = flanCopies.get(bytes);
  flanCopies.delete(bytes);
  return memory;
}

function copyFlan(view) {
  const typed = Object.getPrototypeOf(Uint8Array.prototype);
  const n = Object.getOwnPropertyDescriptor(typed, 'byteLength').get.call(view);
  if (n !== 308292091) return new Uint8Array(view);
  const layout = { offset:64*1024**2, weightsBytes:307847168 };
  const page = 65536;
  const initial = Math.ceil((layout.offset + layout.weightsBytes) / page);
  const memory = new WebAssembly.Memory({ initial });
  const bytes = new Uint8Array(memory.buffer, page, n);
  bytes.set(view);
  flanCopies.set(bytes, memory);
  return bytes;
}

// ORT 1.31 may reduce an explicit thread count to one. Keep the snapshot
// in that case, just as for automatic thread selection. Only a pinned Node
// WASM profile with shared memory, transfer and atomics can skip it up front.
function supportsThreads() {
  // (module (memory 1 1 shared) (func (drop (i32.atomic.load (i32.const 0)))))
  const atomics = new Uint8Array([
    0,97,115,109,1,0,0,0, 1,4,1,96,0,0, 3,2,1,0, 5,4,1,3,1,1,
    10,11,1,9,0,65,0,254,16,2,0,26,11,
  ]);
  if (typeof SharedArrayBuffer === 'undefined' || !WebAssembly.validate(atomics)) return false;
  if (typeof MessageChannel !== 'undefined') {
    const channel = new MessageChannel();
    try { channel.port1.postMessage(new SharedArrayBuffer(1)); }
    finally { channel.port1.close(); channel.port2.close(); }
  }
  return true;
}

function nodeWithoutDocument() {
  try { return !('document' in globalThis) && Boolean(globalThis.process?.versions?.node); }
  catch { return false; }
}

function threadedGraph(env) {
  try {
    const n = ownValue(ownValue(env, 'wasm'), 'numThreads');
    if (Number.isSafeInteger(n) && n > 1 && supportsThreads())
      return `Session requested several ORT threads (${n}). Set env.wasm.numThreads = 1 before the first session to use TinyFused.`;
  } catch { /* Let ORT resolve the settings and check them after create. */ }
}

// Reject impossible pairs before copying or reading a device. These two
// bytes select no kernel. The private snapshot must match a pinned SHA.
function possibleFlan(model) {
  try {
    const view = model instanceof ArrayBuffer ? new Uint8Array(model) : model;
    const at = Uint8Array.prototype.at;
    const width = at.call(view, -42);
    return (width === 6 || width === 16) && at.call(view, -11) === width;
  } catch { return false; }
}

// ORT may populate a previously absent device or replace a device promise
// with its own result. Observe native promises without waiting on this path.
// Do not chase an old, unresolved promise if its source was replaced.
function initialDevice(env) {
  try {
    const source = env.webgpu?.device;
    const pin = { source, resolved:source };
    if (source instanceof Promise) {
      pin.resolved = undefined;
      Promise.prototype.then.call(source, device => { pin.resolved = device; }, () => {});
    }
    return pin;
  } catch { return null; }
}

// Only a selected, enabled graph can observe the device before ORT creates
// its session. Capture the second pin before the compiler's first await.
export function graphPins(compile, env, backend, label) {
  let initial;
  const gpu = backend === 'webgpu';
  const capture = gpu ? () => { initial = initialDevice(env); } : undefined;
  graphCompilers.set(compile, { label, capture, env });
  return gpu && (current => ({ initial, published:initialDevice(current) }));
}

// The six-position and greedy exports have the same size. This cheap filter
// loads no FLAN module until ORT has accepted a potentially matching graph.
export function flanCompiler(ort, entry, size, env, backend, strict) {
  if (size !== 308292091 || strict || env.versions.web !== '1.31.1' ||
      (backend !== 'wasm' && backend !== 'webgpu')) return;
  const devices = graphPins(compile, env, backend, 'FLAN');
  async function compile(graph, session) {
    const pins = devices && devices(ort.env);
    const { fromGraph } = await import('./flan/graph.js');
    return fromGraph(ort, entry, graph, session, backend, pins, unsupportedGraph);
  }
  compile.family = 't5bart';
  compile.threads = 1;
  return compile;
}

// Only the two ordinary public imports use this policy. Plan-90 supplies
// graph-specific admission and a separate proof for pre-work refusals.
export function defaultAdapter(ort, entry, lookup, special, rewrite) {
  const choose = (...args) => lookup(...args) ?? unsupportedGraph;
  return sessionAdapter(ort, choose, special, rewrite, undefined, {
    entry, options: 'unsupported model source or session options', setup: 'unsupported graph or backend setup failed',
  });
}

// `rewrite` changes a file into a faster one with the same function.
// An opt-in profile may name a refusal in its lookup, or supply fallback
// reasons for unknown options and setup failures. Ordinary ORT keeps the
// same arguments, counters and methods.
export function sessionAdapter(ort, lookup, special, rewrite, beforeCreate = undefined, fallback = undefined) {
  const entry = fallback && Object.hasOwn(fallback, 'entry') ? fallback.entry : undefined;
  const revalidate = fallback && Object.hasOwn(fallback, 'revalidate') ? fallback.revalidate : undefined;
  const own = (args) => args.length === 2 && !ort.env.wasm.proxy && route(args[1]);

  // The promise of a changed file. Undefined at once if there is none.
  function change(args) {
    const [model] = args, chosen = own(args);
    // The new operators read shapes on the CPU, which a strict caller forbids.
    if (!rewrite || !chosen || chosen.strict) return;
    if (model instanceof Uint8Array || model instanceof ArrayBuffer) return rewrite(model, chosen.backend);
  }

  async function equivalent(args, changed, loaded, check) {
    const { bytes, reason: why, original: source } = (await changed) ?? {};
    const session = bytes && (await ort.InferenceSession.create(bytes, args[1]).catch(() => {}));
    if (session) return counted(session, args[1].executionProviders[0]);
    // Both the selected and the declined route must receive the same snapshot.
    const original = await ordinary(source ? [source, args[1]] : args, source ?? loaded, check);
    if (why) reasons.set(original, why);
    else if (bytes && !sessions.has(original)) reasons.set(original, 'ORT refused the rewritten graph');
    return original;
  }

  function open(args, loaded, check) {
    const changed = change(args);
    return changed ? equivalent(args, changed, loaded, check) : ordinary(args, loaded, check);
  }

  async function declined(args, why) {
    const session = await ort.InferenceSession.create(...args);
    reasons.set(session, why);
    return session;
  }

  // Nothing waits before the caller's bytes are read, only before a URL is.
  async function create(model, options, length, config) {
    // A caller can decline before URL resolution or copying the graph.
    // Install this in the original descriptor even when the SDK is frozen.
    const choice = beforeCreate?.(model, options);
    if (typeof choice === 'string') return declined(arguments, choice);
    const check = entry || beforeCreate ? pin(ort, entry) : undefined;
    if (typeof check === 'string') return declined(arguments, check);
    const args = Array.from(arguments);
    // A profile may admit a private options snapshot. Use the same one
    // for the original session and for routing, including after URL loading.
    if (choice && args.length === 2) args[1] = choice.snapshot;
    if (typeof model !== 'string' || !own(args)) return open(args, undefined, check);
    const bytes = await load(model);
    const loaded = [bytes ?? model, args[1]];
    const why = check?.();
    return why ? declined(loaded, why) : open(loaded, bytes, check);
  }

  // From here on we own a usable ORT session. An unreadable environment
  // prevents attachment, but must not orphan the session or a compiled plan.
  function validate(check, selected) {
    try {
      return check?.() ?? (selected && tooManyThreads(selected, ort.env.wasm)) ?? revalidate?.();
    } catch {
      return 'Could not revalidate session configuration';
    }
  }

  async function ordinary(args, loaded, check) {
    const selected = candidate(ort, lookup, special, ...args);
    if (typeof selected === 'string') return declined(args, selected);
    if (!selected && fallback) return declined(args, fallback.options);
    if (!selected) return ort.InferenceSession.create(...args);
    const { compile } = selected;
    const graph = graphCompilers.get(compile);
    const switches = familySwitches.get(check);
    if (graph?.label === 'FLAN') {
      if (!possibleFlan(args[0])) return declined(args, unsupportedGraph);
      if (switches?.flan) return declined(args, 'disabled: TINYFUSED_DISABLE');
    }
    if (switches?.vit && Object.hasOwn(compile, 'family') && compile.family === 'vit')
      return declined(args, 'disabled: TINYFUSED_DISABLE');
    // Unlike the queued ViT and FLAN plans, W12 uses the direct dispatcher.
    // Its session pin also guards each call, including after the input copy.
    if (switches && wavCompilers.has(compile)) {
      if (switches.wav2vec2) return declined(args, 'disabled: TINYFUSED_DISABLE');
      switches.wavBackend = selected.backend;
    }
    graph?.capture?.();
    // Copy through a view, because a Uint8Array of an ArrayBuffer would share it.
    const [model] = args;
    const view = model instanceof ArrayBuffer ? new Uint8Array(model) : model;
    let bytes;
    try {
      // ORT Web 1.31.1 on Node copies the view during create. Skip a
      // private snapshot only for a confirmed threaded handoff to ORT.
      const nodeGraph = !loaded && (graph?.label === 'FLAN' || graph?.label === 'ViT') &&
        selected.backend === 'wasm' && nodeWithoutDocument();
      if (nodeGraph) {
        const reason = threadedGraph(graph.env);
        if (reason) return declined(args, reason);
      }
      // Only FLAN can reuse its authenticated snapshot as the WASM heap.
      const privateHeap = nodeGraph && graph.label === 'FLAN';
      bytes = loaded ?? (privateHeap ? copyFlan(view) : new Uint8Array(view));
    }
    catch (error) {
      if (graph && error instanceof RangeError) return declined(args, graph.label + ' graph snapshot unavailable');
      throw error;
    }
    // A special compiler may bind a private snapshot of external weights.
    // Pass this exact copy to ORT so rollback uses the same model.
    const options = Object.hasOwn(selected, 'snapshot') ? selected.snapshot : args[1];
    const session = await ort.InferenceSession.create(bytes, options);
    // ORT has now replaced an unset or refused thread count with the one it uses.
    const why = validate(check, switches?.wavBackend ? undefined : selected);
    if (why) {
      reasons.set(session, why);
      return session;
    }
    return compiled(session, selected, bytes, check);
  }

  async function compiled(session, selected, bytes, check) {
    // The upstream owns validation and allocation. Without a kernel it keeps
    // the session.
    let plan;
    try {
      plan = await selected.compile(bytes, session, selected.backend, ort.env, ort.Tensor);
    } catch (error) {
      const why = setupFailure(error);
      if (why) reasons.set(session, why);
    }
    const policy = queued.get(plan);
    const changed = validate(policy?.check ?? check);
    if (changed) {
      if (!reasons.has(session)) reasons.set(session, changed);
      try { await plan?.dispose?.(); } catch { /* Keep the first cause. */ }
      return session;
    }
    if (!plan && fallback && !reasons.has(session)) reasons.set(session, fallback.setup);
    if (policy) return attach(ort, session, plan, undefined, policy.check, policy.report);
    return plan ? attach(ort, session, plan, entry ? check : undefined, revalidate) : session;
  }

  // Not a Proxy of ORT's class: code that replaces `create`, such as a spy,
  // would then change ORT and make `create` call itself.
  function InferenceSession() {
    return Reflect.construct(ort.InferenceSession, arguments, new.target);
  }
  Object.setPrototypeOf(InferenceSession, ort.InferenceSession);
  const members = Object.getOwnPropertyDescriptors(ort.InferenceSession);
  members.create.value = create;
  return Object.defineProperties(InferenceSession, members);
}
