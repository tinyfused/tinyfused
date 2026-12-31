// SPDX-License-Identifier: MIT
import { GpuRefusal } from './gpu_refusal.js';

// A shared ORT device can outlive many short-lived sessions.
const devices = new WeakMap();

function monitor(device) {
  if (!devices.has(device)) {
    const state = { sessions: new Set() };
    devices.set(device, state);
    device.lost.then(({ message }) => {
      state.error = new GpuRefusal(Error('WebGPU device lost: ' + message));
      for (const close of state.sessions) close();
    });
  }
  return devices.get(device);
}

export async function managed(device, build) {
  const state = monitor(device);
  if (state.error) throw state.error;
  const plan = await build();
  return session(plan, state);
}

// Synchronous recheck for a plan that has already installed its monitor.
export function observedLoss(device) {
  return devices.get(device)?.error;
}

// Keep identities on both sides of await. Never evaluate getters to claim
// ownership of a buffer. Unknown containers may alias a caller's output.
function values(record) {
  if (record == null) return [];
  const proto = Object.getPrototypeOf(record);
  if (proto !== null && proto !== Object.prototype && !Array.isArray(record)) return;
  const fields = Object.values(Object.getOwnPropertyDescriptors(record));
  if (fields.every(field => Object.hasOwn(field, 'value'))) return fields.map(field => field.value);
}

function borrowed(args) {
  try {
    const feeds = values(args[0]), fetches = values(args[1]);
    if (feeds && fetches) return new Set([...feeds, ...fetches]);
  } catch {
    // Opaque to the adapter. Leave argument handling to ORT.
  }
}

// A lost device can leave ORT with fresh results that the caller will never
// receive. Do not dispose inputs, preallocated fetches or duplicate aliases.
export function monitoredOriginal(device, Tensor, invoke) {
  return async function run(args) {
    const known = observedLoss(device);
    if (known) throw known;
    const before = borrowed(args);
    let result;
    try {
      result = await invoke(args);
    } catch (error) {
      throw observedLoss(device) ?? error;
    }
    const loss = observedLoss(device);
    if (!loss) return result;
    const after = borrowed(args);
    if (before && after) discardOutputs(Tensor, result, before, after, loss);
    throw loss;
  };
}

function discardOutputs(Tensor, result, before, after, loss) {
  const errors = [];
  for (const value of new Set(values(result))) {
    if (before.has(value) || after.has(value)) continue;
    try {
      if (value instanceof Tensor && value.location === 'gpu-buffer') value.dispose();
    } catch (error) {
      errors.push(error);
    }
  }
  if (errors.length) throw new AggregateError([loss, ...errors], loss.message, { cause: loss });
}

// The error of a lost device, or undefined. The GPU may refuse work shortly
// before it reports the loss, so wait for one more turn of the event loop.
export async function lossOf(device) {
  const state = monitor(device);
  await Promise.race([device.lost, new Promise((resolve) => setTimeout(resolve))]);
  return state.error;
}

function session(plan, state) {
  if (state.error) {
    plan.dispose();
    throw state.error;
  }
  function dispose() {
    if (state.sessions.delete(dispose)) plan.dispose();
  }
  state.sessions.add(dispose);
  return {
    async predict(data) {
      if (state.error) throw state.error;
      if (!state.sessions.has(dispose)) throw new Error('WebGPU plan disposed');
      const out = await plan.predict(data);
      if (state.error) throw state.error;
      return out;
    },
    dispose,
  };
}
