// SPDX-License-Identifier: MIT
// Cache one frame count. Only relative position data may be shared across utterances.
export function positionCache(build) {
  let key, value;
  return function get(frames) {
    if (value && key === frames) return value;
    const result = Promise.resolve().then(() => build(frames));
    if (frames <= 256) {
      key = frames;
      value = result;
      result.catch(() => {
        if (value === result) value = undefined;
      });
    }
    return result;
  };
}
