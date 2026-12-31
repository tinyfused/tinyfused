// SPDX-License-Identifier: MIT
import { sha256 } from './onnx.js';

// Each entry is [bytes, load, name, digest, { threads }?]. The byte count only selects
// candidates. The digest of the complete file decides, because shards of one
// model can share a size. `load` imports the family that compiles `name`.
// Graphs that share a size share `threads`, the condition of session_adapter.js.
export function pinned(entries) {
  return (size) => {
    const candidates = entries.filter(([bytes]) => bytes === size);
    if (!candidates.length) return;
    const [, , , , { threads } = {}] = candidates[0];
    return Object.assign(async (bytes, session, backend, env, Tensor) => {
      const actual = await sha256(bytes);
      const match = candidates.find(([, , , digest]) => digest === actual);
      if (!match) return;
      const [, load, name] = match;
      const { compile } = await load();
      return compile(name, bytes, backend, env, Tensor);
    }, { threads });
  };
}
