// SPDX-License-Identifier: MIT
import { input, output, offset, width } from './graph.js';
import { positionCache } from './cache.js';

async function project(ort, positions, layers, product, frames) {
  const size = new ort.Tensor('int64', BigInt64Array.of(BigInt(frames)), []);
  let tensors;
  try {
    tensors = await positions.run({ [input]: size });
    const a = tensors[output],
      zero = tensors[offset].data[0];
    const feeds = {};
    for (const { result, w, zp } of layers) {
      const data = product(a.data, zero, w, zp, width, width);
      feeds[result] = new ort.Tensor('int32', data, a.dims);
    }
    return feeds;
  } finally {
    size.dispose();
    for (const tensor of Object.values(tensors ?? {})) tensor.dispose();
  }
}

// Keep the SDK model, frontend, decoder and result types. The extra graph
// inputs are private to the encoder and never come from the caller.
export function wrapSession(session, ort, positions, layers, product, status) {
  let pending = 0,
    closed = false,
    drain;
  const names = new Set(layers.map((l) => l.result));
  let get = positionCache(async (frames) => {
    const feeds = await project(ort, positions, layers, product, frames);
    status.projections += layers.length;
    return feeds;
  });
  async function run(feeds, ...args) {
    if (closed) throw Error('Encoder session released');
    pending++;
    try {
      const frames = Math.ceil(feeds.audio_signal.dims[2] / 8);
      const extra = await get(frames);
      const result = await session.run({ ...feeds, ...extra }, ...args);
      status.calls.accelerated++;
      return result;
    } finally {
      if (!--pending) drain?.();
    }
  }
  async function release() {
    if (closed) return;
    closed = true;
    if (pending)
      await new Promise((resolve) => {
        drain = resolve;
      });
    get = layers = product = null;
    try {
      await session.release();
    } finally {
      await positions.release();
    }
  }
  // A separate view keeps instrumentation of model.encoderSession.run from
  // replacing the underlying ORT method used by the wrapper itself.
  return Object.create(session, {
    run: { value: run, writable: true, configurable: true },
    release: { value: release, writable: true, configurable: true },
    inputNames: { get: () => session.inputNames.filter((n) => !names.has(n)) },
    inputMetadata: { get: () => session.inputMetadata.filter((m) => !names.has(m.name)) },
  });
}
