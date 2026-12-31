// SPDX-License-Identifier: MIT
import { matchesDigest } from './onnx.js';

// aa17 and aa23 serialize to the same size. The last projection differs
// across providers because the WebGPU export lowers Sign.
const stages = [
  [406427954, 'dino8', 'c362637db7b70fa47945337972cca286d65d31609a97aa2e2eb7e9009f4cfbfa'],
  [403201455, 'dino16', '8c25f610012df1384091f0f16ed18fc95fba830481fce78d1fbbebc6f40d5bba'],
  [403251393, 'dino24', 'a297d0273a1382cb618c0a47fd9f1458f0a51381a58d28681f7bd5c492a1b001'],
  [504241119, 'aa4', '83ef6f319a64ed3e2809c49fae0a8cfe0d42945c6eaa103fce81bcb089145b9f'],
  [705932270, 'aa11', '138cdcad27a3db6604a7b09598c4e3252abc57762f04e17dcd887dff63d90c67'],
  [605086694, 'aa17', '32bc1431c82be17aa3b2b521d71085218f3e651268a4d90413ed63c48f7108a4'],
  [605086694, 'aa23', '781f69dbb9e9da78ee461258304ea5724167d978a056ba8ac89275b1c7605cb2'],
  [150757486, 'depth', 'fa08dfb073606457c54bbbe101a725172f520c1e2fcc5bf3d19d946d1aca8680'],
  [150758147, 'points', '8dd8831e6c093ff0bb1aea3e41b6e21f63d308f6424009ab51af86980d13f1dc', 'wasm'],
  [150758319, 'points', 'ccab306f4b266ff7bc300936dd6eae952575660813bf1157f59a514a43b5c83b', 'webgpu'],
];

export function vggtCompiler(size, provider) {
  const candidates = stages.filter(([bytes, , , required]) => size === bytes && (!required || required === provider));
  if (!candidates.length) return;
  return async (bytes, session, backend, env) => {
    const stage = await identify(bytes, candidates);
    if (!stage) return;
    const { compile } = await import('./vggt.js');
    return compile(stage, bytes, session, backend, env);
  };
}

async function identify(bytes, candidates) {
  for (const [, name, digest] of candidates) if (await matchesDigest(bytes, digest)) return name;
}
