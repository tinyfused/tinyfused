// SPDX-License-Identifier: MIT
import { Unsupported } from '../onnx.js';
import { openFlanGraph } from '../plan90_adapter.js';
import { flanSix, flanSixteen } from './profile.js';

// Resolve only the provider chosen for the authenticated graph. Bundlers
// can relink an imported module using getters. Snapshot the known exports
// of this trusted peer without relaxing checks on caller-supplied cores.
async function loadCore(backend) {
  try {
    if (backend === 'wasm') {
      const { TfwWeights, WasmPlan90Ops, PLAN90_WASM_ENGINES, runPlan90Wasm } =
        await import('@tinyfused/webgpu-core/plan90/wasm');
      return { TfwWeights, WasmPlan90Ops, PLAN90_WASM_ENGINES, runPlan90Wasm };
    }
    return await import('@tinyfused/webgpu-core/plan90');
  } catch {
    throw new Unsupported('Plan-90 FLAN core unavailable');
  }
}

export function fromGraph(ort, entry, graph, session, backend, pins, unsupported) {
  // Select the digest from the copy ORT received, never from the caller.
  const profile = graph.at(-42) === 16 ? flanSixteen : flanSix;
  return openFlanGraph(ort, entry, graph, session, backend, profile, loadCore, pins, unsupported);
}
