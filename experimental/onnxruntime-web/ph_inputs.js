// SPDX-License-Identifier: MIT
import { Tensor } from 'onnxruntime-web';
import { bounded, read, snapshot } from './tensor_data.js';

const own = (feeds, key) => Object.getOwnPropertyDescriptor(feeds, key)?.value;

// Every check runs on the copy that the kernel gets. Another thread may write
// to shared memory at any time, and WebGPU refuses resizable buffers.
function floats(x, dims) {
  const data = snapshot(Tensor, x, dims);
  if (data && bounded(data, Number.MAX_VALUE)) return data;
}

export function readPrompt(feeds) {
  const inputs = read(Tensor, feeds, { voice: [1, 125, 512], tokens: [1, 3] }, 'tokens');
  if (!inputs) return;
  const { voice, tokens } = inputs;
  if (bounded(voice, Number.MAX_VALUE) && tokens.every(id => id >= 0 && id < 4001)) return [voice, tokens];
}

function cacheTensor(x, n) {
  return x instanceof Tensor && x.type === 'float32' && x.dims.length === 4 &&
    [1, 8, n, 64].every((d, i) => d === x.dims[i]);
}

function readCache(feeds, contents) {
  const first = own(feeds, 'kv0');
  if (!(first instanceof Tensor)) return;
  const n = first.dims[2];
  if (!Number.isInteger(n) || n < 129 || n > 147) return;
  const past = [];
  for (let i = 0; i < 12; i++) {
    const x = own(feeds, 'kv' + i);
    const data = cacheTensor(x, n) && contents(x);
    if (!data) return;
    past.push(data);
  }
  return past;
}

// The two backends keep the attention cache in different memory. `contents`
// returns the storage of one cache tensor or nothing if ORT must run it.
export function frameReader(contents) {
  return feeds => {
    if (!feeds || Object.getPrototypeOf(feeds) !== Object.prototype || Reflect.ownKeys(feeds).length !== 14) return;
    const last = floats(own(feeds, 'last'), [1, 1, 32]);
    const rot = floats(own(feeds, 'rot'), [2, 1, 64]);
    if (!last || !rot) return;
    const past = readCache(feeds, contents);
    if (past) return [last, rot, past];
  };
}

export const readFrame = frameReader(x => floats(x, x.dims));
