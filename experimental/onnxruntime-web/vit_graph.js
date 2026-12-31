// SPDX-License-Identifier: MIT
import { compileLayout } from './flan/repack.js';
import { Unsupported } from './onnx.js';
import { openVitGraph } from './plan90_adapter.js';
import { vitLayout, vitManifest } from './vit_layout.js';
import { vit } from './vit_profile.js';

async function loadCore(backend) {
  try {
    if (backend === 'wasm') return await import('@tinyfused/webgpu-core/plan90/wasm');
    return await import('@tinyfused/webgpu-core/plan90');
  } catch {
    throw new Unsupported('ViT core unavailable');
  }
}

// Private factory. Only the package-owned constants below reach a public
// import. The small test fixtures exercise the same authentication path.
export function bindGraph(profile, layout, makeManifest, load) {
  const repack = compileLayout(layout);
  async function prepare(graph, backend, matches, eligible) {
    if (layout.graphBytes !== profile.size || profile.digest !== layout.digest ||
        layout.manifestDigest !== profile.manifestDigest || layout.weightsDigest !== profile.weightsDigest)
      throw new Unsupported('ViT profile mismatch');
    if (graph.byteLength !== profile.size || !(await matches(graph, profile.digest)))
      throw new Unsupported('ViT graph mismatch');
    eligible();
    const manifest = makeManifest();
    const json = new TextEncoder().encode(JSON.stringify(manifest));
    if (manifest.total_bytes !== layout.weightsBytes || manifest.arch !== 'vit_cls' ||
        manifest.format !== 'plan90_vit_fp32' || !(await matches(json, profile.manifestDigest)))
      throw new Unsupported('ViT manifest mismatch');
    eligible();
    const core = await load(backend);
    eligible();
    const weights = new Uint8Array(layout.weightsBytes);
    await repack(graph, weights, { eligible });
    if (!(await matches(weights, profile.weightsDigest))) throw new Unsupported('ViT weights mismatch');
    eligible();
    return { core, weights, manifest };
  }
  return (ort, entry, graph, session, backend, pins) =>
    openVitGraph(ort, entry, graph, session, backend, profile, prepare, pins);
}

export const fromGraph = bindGraph(vit, vitLayout, vitManifest, loadCore);
