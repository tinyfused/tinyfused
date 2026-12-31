// SPDX-License-Identifier: MIT
// How a session with a TinyFused kernel answers its calls.
import { lossOf, monitoredOriginal, observedLoss } from './gpu_lifetime.js';
import { GpuRefusal } from './gpu_refusal.js';
import { read, tensor } from './tensor_data.js';

// Kitten copies its plan to wrap disposal. Only the original pair of
// methods promises that a queued snapshot is valid input for ORT.
const speechReaders = new WeakMap();
export function registerSpeechQueue(plan) {
  speechReaders.set(plan.run, plan.readInputs);
  return plan;
}

function isSpeechQueue(plan) {
  const run = Object.getOwnPropertyDescriptor(plan, 'run')?.value;
  const reader = speechReaders.get(run);
  return !!reader && reader === Object.getOwnPropertyDescriptor(plan, 'readInputs')?.value;
}

// The kernel gets a copy. WebGPU refuses resizable buffers, and another thread
// could change shared memory between the check and the upload.
function inputData(feeds, { input, shape, accepts }, Tensor, decline) {
  const data = read(Tensor, feeds, { [input]: shape })?.[input];
  if (!data) return decline?.('invalid feeds');
  if (accepts && !accepts(data)) return decline?.('unsupported input values');
  return data;
}

async function output(plan, data, Tensor, admission) {
  if (plan.run) return admission ? plan.run(data, admission) : plan.run(data);
  const value = await plan.predict(data);
  plan.validate?.(value);
  if (Object.hasOwn(plan, 'finiteOutput') && plan.finiteOutput)
    return { [plan.output]: tensor(Tensor, plan.output, value, plan.resultShape) };
  return { [plan.output]: new Tensor('float32', value, plan.resultShape.slice()) };
}

// Counts admitted calls, so that a release can wait for the last one.
export function admission() {
  let pending = 0,
    drained;
  return {
    async admit(call) {
      pending++;
      try {
        return await call();
      } finally {
        if (--pending === 0) drained?.();
      }
    },
    async idle() {
      if (pending) await new Promise((resolve) => (drained = resolve));
    },
  };
}

// The kernel of one session. close() ends its work: it reads no more feeds and
// frees its memory after the calls that already run.
export function kernelOf(plan, Tensor) {
  const calls = admission(), { backend } = plan;
  let closing;
  async function dispose() {
    await calls.idle();
    const active = plan;
    plan = undefined;
    await active.dispose?.();
  }
  return {
    backend,
    speech: isSpeechQueue(plan),
    get replay() { return plan && Object.hasOwn(plan, 'replay') ? plan.replay : undefined; },
    read(feeds, decline) {
      if (closing) return;
      const reader = plan.readInputs ?? inputData;
      return decline ? reader(feeds, plan, Tensor, decline) : reader(feeds, plan, Tensor);
    },
    discard(data, feeds) {
      // Only a plan that owns its snapshot may dispose it. Never traverse
      // borrowed feeds or take a cleanup method from the prototype chain.
      if (data !== feeds && Object.hasOwn(plan, 'discardInputs')) plan.discardInputs(data);
    },
    predict: (data, admission) => calls.admit(() => output(plan, data, Tensor, admission)),
    close: () => (closing ??= dispose()),
  };
}

// The feeds as the kernel has read them. The caller may write to its CPU tensors
// or dispose them during the call, and a repeat must not notice that. A tensor
// on the device stays the caller's: ORT also needs it until the call returns.
function repeatable(Tensor, feeds) {
  const copy = (x) => (x.location === 'cpu' ? new Tensor(x.type, x.data.slice(), x.dims.slice()) : x);
  return Object.fromEntries(Object.entries(feeds).map(([name, x]) => [name, copy(x)]));
}

// A user getter can change eligibility while the input is being read.
// The plan takes ownership at predict(). Before then, discard its private
// snapshot synchronously so ORT still sees the caller's original arguments.
function recheck(access, call, kernel, data, feeds) {
  try {
    call.reason = access.check(call);
  } catch (error) {
    try {
      kernel.discard(data, feeds);
    } catch (cleanup) {
      throw new AggregateError([error, cleanup], 'Input check and cleanup failed', { cause: error });
    }
    throw error;
  }
  if (call.reason) kernel.discard(data, feeds);
}

// Ordinary imports can delegate only before any work starts. A queued
// speech plan has a second decision point just before its first stage.
function direct(kernel, state, forward, refused, access) {
  return async function run(args) {
    const call = {};
    access.latest = call;
    function decline(why) { call.reason ??= why; }
    call.reason = access.check();
    if (call.reason) return forward(args);
    if (args.length !== 1) {
      decline('fetches or run options unsupported');
      return forward(args);
    }
    const data = kernel.read(args[0], decline);
    if (!data) {
      decline('unsupported feeds');
      return forward(args);
    }
    recheck(access, call, kernel, data, args[0]);
    if (call.reason) return forward(args);
    // Speech snapshots keep the original ORT names, types and shapes. Keep
    // them alive inside the queue while ORT runs, even through release().
    let started = !kernel.speech;
    function atStart(predict) {
      call.reason = access.check(call);
      if (call.reason) return forward([data]);
      started = true;
      return predict();
    }
    let result;
    try {
      result = await (kernel.speech ? kernel.predict(data, atStart) : kernel.predict(data));
    } catch (error) {
      // Retire a refused device for later calls only. Do not mask an opaque
      // thrown value if even checking its prototype would throw.
      if (started && gpuRefusal(error)) {
        refused(error);
        kernel.close().catch(() => {});
      }
      throw error;
    }
    if (!result) throw Error('TinyFused kernel returned no result after execution started');
    if (started) state[kernel.backend]++;
    return result;
  };
}

function gpuRefusal(error) {
  try { return error instanceof GpuRefusal; } catch { return false; }
}

// Chooses who answers each call. `original` runs one in ORT. When the GPU
// refuses work of the kernel, `refused` learns why, and ORT answers this call
// and all later ones. ORT uses the same device, so a lost one stops both.
// Overlapping calls that are refused overlap in ORT, as they would without us.
export function dispatcher({ Tensor, env }, kernel, state, { original, refused, access, planAccess }) {
  function invoke(args) {
    state.original++;
    return original(args);
  }

  if (access) return direct(kernel, state, invoke, refused, access);

  // Only an explicit preflight plan opts into checking the same monitored
  // device on every ORT call, including calls with fetches and later retries.
  const policy = !planAccess && kernel.backend === 'webgpu' && kernel.replay;
  const device = policy && Object.hasOwn(policy, 'preflightDevice') && policy.preflightDevice;
  const forward = device ? monitoredOriginal(device, Tensor, invoke) : invoke;

  function recheckDevice() {
    const loss = observedLoss(device);
    if (loss) throw loss;
  }

  async function checkDevice() {
    if (device) return recheckDevice();
    const loss = await lossOf(await env.webgpu.device);
    if (loss) throw loss;
  }

  async function repeat(error, feeds) {
    await checkDevice();
    refused(error);
    // ORT may need the memory. release() reports a failure to free it.
    await kernel.close().catch(() => {});
    if (device) return forward([feeds]);
    try {
      return await forward([feeds]);
    } finally {
      // ORT does not notice a loss if its results stay on the device.
      await checkDevice();
    }
  }

  return async function dispatch(args, decline) {
    if (device) recheckDevice();
    // Keep Plan-90's own replay and device-loss rules. Only a refusal
    // before predict can delegate the untouched arguments here.
    // Keep a transient settings failure with the admitted call, even when
    // an older request completes after a newer one. Publish only once the
    // original feeds are ready. Snapshot reconstruction can itself throw.
    const admission = planAccess && { transient: undefined, reason: undefined };
    function delegate(inputs) {
      if (admission?.transient) decline?.(admission.transient);
      return forward(inputs);
    }
    if (planAccess?.check(admission)) return delegate(args);
    const data = args.length === 1 && kernel.read(args[0], decline);
    if (!data) return forward(args);
    if (planAccess) {
      recheck(planAccess, admission, kernel, data, args[0]);
      if (admission.reason) return delegate(args);
    }
    // Plans with their own replay policy already hold private input snapshots.
    // Other WebGPU kernels still need a copy before the caller can mutate them.
    const { replay } = kernel;
    const feeds = !replay && kernel.backend === 'webgpu' ? repeatable(Tensor, args[0]) : data;
    let result;
    try {
      result = await kernel.predict(data, admission);
    } catch (error) {
      if (replay) {
        if (device && gpuRefusal(error)) recheckDevice();
        if (!replay.allowed(error)) throw error;
        const snapshot = replay.feeds(Tensor, data);
        // WebGPU first checks for device loss. Only an actual replay sets
        // its permanent refusal. WASM declines just this one call.
        if (kernel.backend === 'webgpu') return repeat(error, snapshot);
        decline?.('backend refused before dispatch');
        return forward([snapshot]);
      }
      if (error instanceof GpuRefusal) return repeat(error, feeds);
      throw error;
    }
    // Neither snapshot reconstruction nor a synchronous error from ORT
    // is a kernel refusal. They must never cause a second original call.
    if (!result) return delegate([replay ? replay.feeds(Tensor, data) : feeds]);
    state[kernel.backend]++;
    return result;
  };
}
