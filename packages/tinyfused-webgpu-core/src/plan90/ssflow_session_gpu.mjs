// SPDX-License-Identifier: MIT
import { createSession } from './ssflow_session.mjs';
import { ssflowAssets } from './ssflow_assets.mjs';
import { createSsflowGpu } from './ssflow_gpu.mjs';

export function createTrellisSsflowWebGpu(device,graph,weights) {
  return createSession(ssflowAssets(graph,weights),true,
    (get,freqs)=>createSsflowGpu(device,get,freqs));
}
