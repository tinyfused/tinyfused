// SPDX-License-Identifier: MIT
import { binary } from './ld_scan_kernel.js';

const shape = [1, 9, 244800];
const count = shape[1] * shape[2];
const length = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Float32Array.prototype), 'length').get;

function samples(Tensor, input) {
  if (!(input instanceof Tensor) || input.type !== 'float32' || input.location !== 'cpu')
    throw Error('Loudr-1 scan requires a CPU float32 tensor');
  if (input.dims.length !== shape.length || shape.some((n, i) => input.dims[i] !== n))
    throw Error('Loudr-1 scan shape');
  const data = input.data;
  if (!(data instanceof Float32Array) || length.call(data) !== count)
    throw Error('Loudr-1 scan storage');
  return data;
}

export async function scan({ Tensor }) {
  let kernel = (await WebAssembly.instantiate(binary)).instance.exports;
  return {
    predict(input) {
      if (!kernel) throw Error('Loudr-1 scan disposed');
      const values = new Float32Array(kernel.memory.buffer, 0, count);
      values.set(samples(Tensor, input));
      kernel.scan();
      return new Tensor('float32', values.slice(), shape.slice());
    },
    dispose() { kernel = undefined; },
  };
}
