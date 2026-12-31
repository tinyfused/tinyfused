// SPDX-License-Identifier: MIT
import { createSession } from './ssflow_session.mjs';
import { ssflowAssets } from './ssflow_assets.mjs';
import { createSsflowWasm } from './ssflow_wasm.mjs';

export function createTrellisSsflowWasm(graph,weights) {
  return createSession(ssflowAssets(graph,weights),false,createSsflowWasm);
}
