// SPDX-License-Identifier: MIT
import { tableAssets, tablePosition } from './table_assets.mjs';
import { createTableGraph } from './table_graph.mjs';
import { tableGpuStem } from './table_gpuconv.mjs';
import { tableGpuTransform } from './table_gputfm.mjs';
import { tableRunner } from './table_runner.mjs';

/** Complete registered Table Transformer on the caller's device. */
export async function createTableTransformerWebGpu(device, weights) {
  const get = await tableAssets(weights);
  const graph = await createTableGraph(device, g => {
    const input = g.alloc(3 * 800 * 618);
    const features = tableGpuStem(g, get, input);
    return {input, result:tableGpuTransform(g, get, tablePosition(), features)};
  });
  return tableRunner(graph, true);
}
