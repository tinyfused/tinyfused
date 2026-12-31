// SPDX-License-Identifier: MIT
import { bindGroup, GpuWorkError, lostReason } from '../gpu_work.mjs';

const ERROR_FILTERS = ['validation', 'out-of-memory', 'internal'];

export async function runScopedGpu(device, prefix, fn) {
  const pending = [];
  let opened = 0;
  try {
    for (const filter of ERROR_FILTERS) {
      device.pushErrorScope(filter);
      opened++;
    }
    pending.push(fn());
  } catch (e) {
    pending.push(Promise.reject(e));
  } finally {
    while (opened-- > 0) {
      try { pending.push(device.popErrorScope()); }
      catch (e) { pending.push(Promise.reject(e)); }
    }
  }
  const [result, ...statuses] = await Promise.allSettled(pending);
  if (result.status === 'rejected') throw result.reason;
  for (const s of statuses) {
    if (s.status === 'rejected') throw s.reason;
    if (s.value) throw new GpuWorkError(`${prefix}: ${s.value.message}`);
  }
  return result.value;
}

const deviceWatchers = new WeakMap();

function getDeviceState(device) {
  let state = deviceWatchers.get(device);
  if (!state) {
    state = { waiters: new Set() };
    const lost = info => {
      state.error = new GpuWorkError(lostReason(info));
      for (const fail of state.waiters) fail(state.error);
      state.waiters.clear();
    };
    device.lost.then(lost, () => lost({ reason: 'unknown' }));
    deviceWatchers.set(device, state);
  }
  return state;
}

export function createDeviceChecker(device, prefix) {
  const state = getDeviceState(device);
  return async fn => {
    if (state.error) throw state.error;
    let cancel;
    const failure = new Promise((_, reject) => { cancel = reject; });
    state.waiters.add(cancel);
    try { return await Promise.race([runScopedGpu(device, prefix, fn), failure]); }
    finally { state.waiters.delete(cancel); }
  };
}

export function destroyOwnedBuffers(owned) {
  const errors = [];
  for (const buf of owned) {
    try { buf.destroy(); } catch (e) { errors.push(e); }
  }
  owned.clear();
  return errors;
}

export async function compileKernelMap(device, labelPrefix, entries, entryPoint = 'main') {
  const pairs = await Promise.all(entries.map(async ([key, code]) => {
    const label = `${labelPrefix}${key}`;
    const module = device.createShaderModule({ label, code });
    const pipe = await device.createComputePipelineAsync({
      label, layout: 'auto', compute: { module, entryPoint },
    });
    return [key, pipe];
  }));
  return new Map(pairs);
}

export function bindBuffers(device, key, pipe, buffers) {
  return bindGroup(device, key, {
    layout: pipe.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
}

export function checkGpuLimits(limits, checks, createError) {
  for (const [key, min, fallback] of checks) {
    const val = limits[key] ?? fallback;
    if (!(val >= min)) throw createError();
  }
}

export function createGpuSession({ label, owned, setup, validate, execute }) {
  let graph, active, closed = false;
  function dispose() {
    closed = true;
    setup = null;
    graph = null;
    return destroyOwnedBuffers(owned);
  }
  async function init() {
    const runSetup = setup;
    setup = null;
    try { graph = await runSetup(); }
    catch (e) { dispose(); throw e; }
  }
  async function run(input) {
    if (closed) throw Error(`${label} closed`);
    if (active) throw Error(`${label} busy`);
    if (validate) validate(graph, input);
    let done;
    active = new Promise(resolve => { done = resolve; });
    try { return await execute(graph, input); }
    catch (e) { dispose(); throw e; }
    finally { active = null; done(); }
  }
  async function close() {
    closed = true;
    if (active) await active;
    const errors = dispose();
    if (errors.length) throw new AggregateError(errors, `${label} cleanup failed`);
  }
  return { init, run, close };
}

function observeWork(engine, meter, name) {
  const now = engine.work();
  let valid = true;
  for (const key of ['dispatches', 'submits']) {
    const n = now[key];
    if (Number.isSafeInteger(n) && n >= meter[key]) meter[key] = n;
    else valid = false;
  }
  if (!valid) throw Error(`Invalid ${name} counters`);
}

async function runSerialStep(state, engine, name, expectedWork, validate, input) {
  if (state.failed) throw Error(`${name} session failed`);
  const { dispatches, submits } = expectedWork(input);
  const endD = state.meter.dispatches + dispatches, endS = state.meter.submits + submits;
  try {
    const output = await engine.run(input);
    observeWork(engine, state.meter, name);
    if (state.meter.dispatches !== endD || state.meter.submits !== endS) throw Error(`${name} native work mismatch`);
    const result = validate(input, output);
    state.meter.runs++;
    return result;
  } catch (error) {
    state.failed = true;
    try { observeWork(engine, state.meter, name); } catch { /* Preserve native failure and partial work. */ }
    throw error;
  }
}

// One serial queue per pinned graph. Inputs are owned before the first await.
// Invalid requests do no work. A native error retires this runner permanently.
export function createSerialSession({ engine, name, capture, expectedWork, validate }) {
  const state = { meter: { dispatches: 0, submits: 0, runs: 0 }, failed: false };
  let closing, tail = Promise.resolve();
  observeWork(engine, state.meter, name);
  if (state.meter.dispatches || state.meter.submits) throw Error(`Unexpected initial ${name} work`);

  function run(x) {
    if (closing || state.failed) return Promise.reject(Error(`${name} session closed`));
    let input, invalid;
    const result = tail.then(() => {
      if (!input) throw invalid;
      return runSerialStep(state, engine, name, expectedWork, validate, input);
    });
    tail = result.then(() => {}, () => {});
    try { input = capture(x); }
    catch (error) { invalid = error; }
    return result;
  }
  function close() {
    return closing ??= tail.then(() => {
      const owned = engine;
      engine = null;
      return owned.close();
    });
  }
  return { run, work: () => ({ ...state.meter }), close };
}

const typed=Object.getPrototypeOf(Float32Array.prototype);
const tag=Object.getOwnPropertyDescriptor(typed,Symbol.toStringTag).get;
const length=Object.getOwnPropertyDescriptor(typed,'length').get;
function finite(x,n,key,copy=true) {
  if(tag.call(x)!=='Float32Array'||length.call(x)!==n)throw TypeError('Invalid SSFlow '+key);
  const a=copy?new Float32Array(x):x;
  for(let i=0;i<n;i++)if(!Number.isFinite(a[i]))throw Error('Nonfinite SSFlow '+key);
  return a;
}
function capture(x,dynamic){
  const B=x?.B;
  if(![1,2,4,8,16,32].includes(B)||(!dynamic&&B!==1))throw RangeError('Invalid SSFlow batch');
  return {B,x:finite(x.x,B*32768,'x'),t:finite(x.t,B,'t'),cond:finite(x.cond,B*1374*1024,'cond')};
}

export async function createSession(assets,gpu,create){
  const {get,freqs,dynamic}=await assets;
  const engine=await create(get,freqs);
  try{return ssflowSession(engine,gpu,dynamic);}
  catch(error){
    try{await engine.close();}catch{/* Preserve the setup failure. */}
    throw error;
  }
}

export function ssflowSession(engine, gpu, dynamic) {
  return createSerialSession({
    engine, name: 'SSFlow',
    capture: x => capture(x, dynamic),
    expectedWork: ({ B }) => ({ dispatches: B * (gpu ? 465 : 348356), submits: gpu ? B : 0 }),
    validate: ({ B }, data) => finite(data, B * 32768, 'output', false),
  });
}
