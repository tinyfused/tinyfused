// SPDX-License-Identifier: MIT
import { cached } from '../seq2seq/cache.js';

// Use the SDK's own pending file map when the app enabled progress. Adding a
// callback ourselves would trigger extra metadata requests in 4.3.2.
export function sdkSource(env, id, options) {
  const { progress_callback: callback, revision = 'main' } = options;
  let loads;
  function progress(info) {
    if (this?.loads instanceof Map) loads = this.loads;
    return callback.call(this, info);
  }
  function graph(name) {
    if (loads) {
      const key = JSON.stringify([id, revision, null, false, `onnx/${name}.onnx`, true, false]);
      if (loads.has(key)) return loads.get(key);
    }
    return cached(env, id, name, revision);
  }
  const observe = typeof callback === 'function' && env.useBrowserCache;
  return { options: observe ? { ...options, progress_callback: progress } : options, graph };
}
