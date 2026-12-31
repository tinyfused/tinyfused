// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';

// A device session for a fixed graph with one input matrix. `build` records
// the graph, `snapshot` validates and copies each input.
export function matrixSession(build, snapshot) {
  return (weights, device) => managed(device, async () => {
    const plan = await graph(device, ctx => build(ctx, weights));
    // The device owns the parameters now. The functions below share this
    // scope and would keep the JavaScript copy for the session's lifetime.
    weights = undefined;
    return { predict: async input => plan.predict(snapshot(input)), dispose: plan.dispose };
  });
}
