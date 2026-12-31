// SPDX-License-Identifier: MIT
import { graphPins } from './session_adapter.js';
import { vit } from './vit_profile.js';

// Size is only a lookup key. Loading the execution provider and packing
// weights require an authenticated private copy of the complete ONNX graph.
export function vitCompiler(ort, entry, size, env, backend, strict) {
  if (strict || size !== vit.size || env.versions.web !== vit.version ||
      (backend !== 'wasm' && backend !== 'webgpu')) return;
  const devices = graphPins(compile, env, backend, 'ViT');
  async function compile(graph, session) {
    const pins = devices && devices(ort.env);
    const { fromGraph } = await import('./vit_graph.js');
    return fromGraph(ort, entry, graph, session, backend, pins);
  }
  compile.family = vit.family;
  compile.threads = 1;
  return compile;
}
