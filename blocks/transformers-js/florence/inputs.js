// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';

export function cpu(x, type) {
  const storage = type === 'int64' ? BigInt64Array : Float32Array;
  return (
    x instanceof T.Tensor &&
    x.type === type &&
    (!x.location || x.location === 'cpu') &&
    Array.isArray(x.dims) &&
    x.data instanceof storage
  );
}

export function validImage(pixels) {
  return (
    cpu(pixels, 'float32') &&
    pixels.dims.join() === '1,3,768,768' &&
    pixels.data.length === 3 * 768 * 768 &&
    pixels.data.every(Number.isFinite)
  );
}
