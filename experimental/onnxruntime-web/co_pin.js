// SPDX-License-Identifier: MIT
import { matchesDigest } from './onnx.js';
const digest = '9f099eefe39ca561f745c03acdbc0abb69bb7ddaa182e89cb7fa803f0ce6ddef';

export function cohereCompiler(size) {
  if (size !== 369302443) return;
  return Object.assign(async (bytes, session, backend, env, Tensor) => {
    if (!(await matchesDigest(bytes, digest))) return;
    const { compile } = await import('./cohere.js');
    return compile(Tensor, bytes, backend, env);
  }, { threads: 'any' });
}
