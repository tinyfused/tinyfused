// SPDX-License-Identifier: MIT
// sam_device.js — E1168 C1: one GPUDevice per process for the SlimSAM model (slimsam.js) and its GPU post
// (tf_sam_post.js via tf_sam.js). E1167 (RTX 3090, Deno 2.9.8 / wgpu): a second GPUDevice in one process made every
// buffer on it fail ("not enough memory left") and broke the first device's map; one shared device passed.
// The device enables 'shader-f16' when the adapter has it; the U16X kernels (no f16) run on such a device unchanged.
// Models hold the device (holdSamDevice / releaseSamDevice): the last model's dispose() destroys it, as before, so its
// memory is freed; the GPU post only borrows it (samDevice) and re-acquires after a loss.
let shared = null, holders = 0;
// The masks of one photo above 44.7 megapixels exceed the default binding limit of 128 MiB.
export const samLimits = ({ limits }) => ({ maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, maxBufferSize: limits.maxBufferSize });
export function samDevice() {
  if (shared) return shared;
  const p = (async () => {
    const ad = await navigator.gpu.requestAdapter();
    if (!ad) throw new Error('no WebGPU adapter');
    const dev = await ad.requestDevice({ requiredFeatures: ad.features.has('shader-f16') ? ['shader-f16'] : [], requiredLimits: samLimits(ad) }); // 7 storage buffers ≤ the WebGPU default 8
    dev.lost.then(() => { if (shared === p) { shared = null; holders = 0; } });
    return { ad, dev };
  })();
  p.catch(() => { if (shared === p) shared = null; });
  return (shared = p);
}
export async function holdSamDevice() { const r = await samDevice(); holders++; return r; }
export async function releaseSamDevice(dev) {
  const cur = shared ? await shared.catch(() => null) : null;
  if (!cur || cur.dev !== dev) { try { dev.destroy(); } catch (_) {} return; } // not the shared one (already lost / replaced)
  if (--holders <= 0) { holders = 0; shared = null; try { dev.destroy(); } catch (_) {} }
}
