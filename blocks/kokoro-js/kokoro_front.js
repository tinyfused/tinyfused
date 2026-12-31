// SPDX-License-Identifier: MIT
// The front part of Kokoro: token ids, style and speed in; aligned text, pitch, energy and the excitation spectrum out.
// ONNX Runtime Web computes it from the original's own graph on WebGPU. The excitation adds up its phase over the whole
// text, so the last bit of a pitch value decides the sign of later waves. Only the original's arithmetic gives its sound.
import { GpuWorkError, lostReason } from './gpu_work.mjs';
import { cutGraph } from './onnx_tap.js';

const GRAPH_SHA256 = '8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb'; // onnx/model.onnx
const TENSORS = {
  text: '/encoder/MatMul_1_output_0', pitch: '/encoder/Reshape_output_0', energy: '/encoder/Reshape_1_output_0',
  excitation: '/decoder/decoder/generator/Concat_3_output_0',
};

let turn = Promise.resolve();
/** ONNX Runtime Web fails when two sessions of a page run at once, so every use of ours waits for the one before it. */
export function ortTurn(task) {
  const result = turn.then(task);
  turn = result.catch(() => {});
  return result;
}

/** The names above are those of one file. Any other file goes to the original. */
export async function checkGraph(model) {
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', model)), (x) => x.toString(16).padStart(2, '0')).join('');
  if (digest !== GRAPH_SHA256) throw new Error(`model.onnx is another file (SHA-256 ${digest.slice(0, 12)})`);
}

/** ONNX Runtime Web. `originalEnv` is the runtime setting of transformers.js: both runtimes load the same .wasm file. */
export async function loadRuntime(originalEnv) {
  const module = await import('onnxruntime-web'), ort = module.default ?? module;
  ort.env.wasm.wasmPaths ??= originalEnv.wasmPaths;
  ort.env.webgpu.powerPreference = 'high-performance'; // as transformers.js sets it
  return ort;
}

// One listener for each device. `device.lost` stays open as long as the page. With a race against it in every run, Node 24
// kept every result and Node 26 did not, so this does not rely on the engine.
const watched = new WeakMap(); // device -> { lost, waiting }
function watch(device) {
  if (!watched.has(device)) {
    const state = { lost: null, waiting: new Set() };
    watched.set(device, state);
    device.lost.then((info) => {
      state.lost = new Error(lostReason(info));
      for (const fail of state.waiting) fail(state.lost);
    });
  }
  return watched.get(device);
}

/** Fails when `device` is lost before `task` ends. The runtime itself would wait for its result for ever. */
async function whileAlive(device, task) {
  const state = watch(device);
  if (state.lost) throw state.lost;
  let fail;
  try {
    return await new Promise((resolve, reject) => {
      state.waiting.add(fail = reject);
      task().then(resolve, reject);
    });
  } finally {
    state.waiting.delete(fail);
  }
}

/**
 * Fails when the device refuses work of `task`. The runtime itself would only log that and return what is left. The
 * scope is open while the task waits, so it also hears of other work that the page gives this runtime meanwhile. That
 * can only send a call to the original.
 */
async function accepted(device, task) {
  device.pushErrorScope('validation');
  const [result] = await Promise.allSettled([whileAlive(device, task)]);
  const refused = await device.popErrorScope().catch(() => null); // a lost device may reject here
  if (refused) throw new GpuWorkError(`GPU error: ${refused.message}`);
  if (result.status === 'rejected') throw result.reason;
  return result.value;
}

// A function of its own: a closure beside `run` would keep the whole model file in memory.
function createSession(ort, model, names) {
  const create = () => ort.InferenceSession.create(cutGraph(model, names), { executionProviders: ['webgpu'] });
  const { device } = ort.env.webgpu; // the runtime makes one for the page, with the first session
  return ortTurn(() => (device ? whileAlive(device, create) : create()));
}

export async function openFront(ort, model) {
  const names = Object.values(TENSORS), session = await createSession(ort, model, names), { device } = ort.env.webgpu;
  let refuse;
  const refused = new Promise((resolve) => { refuse = resolve; });
  const compute = async (ids, style, speed) => {
    const out = await accepted(device, () => session.run({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
      style: new ort.Tensor('float32', style, [1, 256]), speed: new ort.Tensor('float32', [speed], [1]),
    }, names));
    const front = Object.fromEntries(Object.entries(TENSORS).map(([key, name]) => [key, out[name].data]));
    return { ...front, frames: out[TENSORS.text].dims[2] };
  };
  return {
    /** Resolves when this part cannot go on: its device was lost or refused work. */
    lost: Promise.race([device.lost, refused]),
    run: (...input) => ortTurn(() => compute(...input)).catch((error) => {
      if (error instanceof GpuWorkError) refuse(error);
      throw error;
    }),
    release: () => ortTurn(() => session.release()),
  };
}
