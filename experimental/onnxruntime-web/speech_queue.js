// SPDX-License-Identifier: MIT
import { registerSpeechQueue } from './session_calls.js';

function release(tensors, errors) {
  for (const tensor of new Set(tensors)) {
    try {
      tensor?.dispose();
    } catch (error) {
      errors.push(error);
    }
  }
}

// Plans may decline at readInputs. After predict starts, a missing SDK
// output is a failure, even for plans that return an ORT result directly.
function hasResult(result, output) {
  if (!result) return false;
  if (output) return Boolean(result[output]);
  return typeof result !== 'object' || Object.keys(result).length > 0;
}

// A stage owns its inputs until ORT settles. On a cleanup failure its outputs
// never reach the caller, so they too must be released.
export async function usingTensors(tensors, run, output) {
  const errors = [];
  let result;
  try {
    result = await run();
    if (!hasResult(result, output)) throw Error('Speech stage returned no result');
  } catch (error) {
    errors.push(error);
  }
  release(tensors, errors);
  if (!errors.length) return result;
  if (result) release(Object.values(result), errors);
  throwFailures(errors);
}

function throwFailures(errors) {
  if (errors.length === 1) throw errors[0];
  if (errors.length) throw new AggregateError(errors, 'Speech tensor cleanup failed', { cause: errors[0] });
}

// Serialize use of shared WASM memory. Return any failure to its own caller,
// and let the next call start only after all cleanup attempts have finished.
export function queue(sessions, dispose, readInputs, predict, backend) {
  let ready = Promise.resolve();
  // readInputs creates private tensors. A second eligibility check can still
  // decline the call before run takes ownership of that snapshot.
  const pending = new WeakMap();
  return registerSpeechQueue({
    backend,
    readInputs(feeds, ...args) {
      const copy = readInputs(feeds, ...args);
      if (copy && copy !== feeds) pending.set(copy, Object.values(copy));
      return copy;
    },
    discardInputs(copy) {
      const tensors = pending.get(copy);
      if (!tensors) return;
      pending.delete(copy);
      const errors = [];
      release(tensors, errors);
      throwFailures(errors);
    },
    dispose,
    run(feeds, route) {
      const tensors = pending.get(feeds) ?? Object.values(feeds);
      pending.delete(feeds);
      const start = () => predict(sessions, feeds);
      const run = typeof route === 'function' ? () => route(start) : start;
      const output = ready.then(() => usingTensors(tensors, run));
      ready = output.then(() => {}, () => {});
      return output;
    },
  });
}
