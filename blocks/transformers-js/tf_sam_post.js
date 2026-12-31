// tf_sam_post.js — GPU SamProcessor.post_process_masks for the SlimSAM 0.3 drop-in (E751). MIT.
// SPDX-License-Identifier: MIT
// Reproduces transformers.js 4.3.2: interpolate_4d(masks[i], bilinear, pad_size 1024 × 1024) → crop to
// reshaped_input_size → interpolate_4d(bilinear, original_size) → binarize (> mask_threshold 0) → Tensor 'bool'.
// interpolate_4d = ONNX Resize opset 20, mode linear, all other attributes default (half_pixel, antialias 0), run by ORT's
// CPU kernel: x_in = clamp((x + 0.5) / (out / in) - 0.5, 0, in - 1); x1 = floor, x2 = min(x1 + 1, in - 1);
// d1 = |x_in − x1|, d2 = |x_in − x2| (0.5 / 0.5 when x1 == x2); y = d2x·d2y·X11 + d1x·d2y·X21 + d2x·d1y·X12 + d1x·d1y·X22.
// Both stages are fused per output pixel (stage-1 values recomputed at the 4 stage-2 taps). Float rounding can differ
// from ORT's (WGSL division ≤ 2.5 ulp, possible FMA contraction) → only threshold flips at |v| ≈ 0; E751 counts them.
const SRC = `
@group(0) @binding(0) var<storage, read> Mk: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<u32>;
@group(0) @binding(2) var<uniform> P: vec4u;   // rh, rw, oh, ow
@group(0) @binding(3) var<uniform> Q: vec4u;   // n (elements), nwx (workgroups in x), c0 (first channel offset), 0
fn tap(v: f32, n: u32, scale: f32) -> vec4f { // → (i1, i2, d1, d2) for half_pixel linear
  let x = max(0.0, min((v + 0.5) / scale - 0.5, f32(n - 1u)));
  let i1 = min(u32(x), n - 1u); let i2 = min(i1 + 1u, n - 1u);
  var d1 = abs(x - f32(i1)); var d2 = abs(x - f32(i2));
  if (i1 == i2) { d1 = 0.5; d2 = 0.5; }
  return vec4f(f32(i1), f32(i2), d1, d2);
}
fn s1(b: u32, y: u32, x: u32) -> f32 { // stage 1: 256 → 1024 (scale 4), value at (y, x) of the 1024 grid
  let ty = tap(f32(y), 256u, 4.0); let tx = tap(f32(x), 256u, 4.0);
  let y1 = u32(ty.x); let y2 = u32(ty.y); let x1 = u32(tx.x); let x2 = u32(tx.y);
  return tx.w * ty.w * Mk[b + y1 * 256u + x1] + tx.z * ty.w * Mk[b + y1 * 256u + x2] + tx.w * ty.z * Mk[b + y2 * 256u + x1] + tx.z * ty.z * Mk[b + y2 * 256u + x2];
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = (wg.y * Q.y + wg.x) * 256u + li; let e = t * 4u;
  if (e >= Q.x) { return; }
  let rh = P.x; let rw = P.y; let oh = P.z; let ow = P.w; let hw = oh * ow;
  let sy = f32(oh) / f32(rh); let sx = f32(ow) / f32(rw);
  var word = 0u;
  for (var k = 0u; k < 4u; k++) {
    let i = e + k; if (i >= Q.x) { break; }
    let c = i / hw; let r = i % hw; let oy = r / ow; let ox = r % ow; let b = (Q.z + c) * 65536u;
    let ty = tap(f32(oy), rh, sy); let tx = tap(f32(ox), rw, sx);
    let y1 = u32(ty.x); let y2 = u32(ty.y); let x1 = u32(tx.x); let x2 = u32(tx.y);
    let v = tx.w * ty.w * s1(b, y1, x1) + tx.z * ty.w * s1(b, y1, x2) + tx.w * ty.z * s1(b, y2, x1) + tx.z * ty.z * s1(b, y2, x2);
    if (v > 0.0) { word = word | (1u << (8u * k)); }
  }
  Out[t] = word;
}`;

export async function createGpuPost(dev) {
  const mod = dev.createShaderModule({ code: SRC });
  const ci = await mod.getCompilationInfo(); const er = ci.messages.filter((m) => m.type === 'error');
  if (er.length) throw new Error(er.map((m) => m.lineNum + ': ' + m.message).join('\n'));
  const pipe = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
  const mk = dev.createBuffer({ size: 3 * 65536 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const uP = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const uQ = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  let cap = 0, out = null, rb = null, bgc = null;
  function allocate(size) {
    out?.destroy(); rb?.destroy();
    out = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    rb = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    bgc = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [mk, out, uP, uQ].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }
  function submit(masks, sizes, n, bytes) {
    const groups = Math.ceil(bytes / 1024), nwx = Math.min(groups, 65535), nwy = Math.ceil(groups / nwx);
    dev.queue.writeBuffer(mk, 0, masks.buffer, masks.byteOffset, 3 * 65536 * 4);
    dev.queue.writeBuffer(uP, 0, new Uint32Array(sizes));
    dev.queue.writeBuffer(uQ, 0, new Uint32Array([n, nwx, 0, 0]));
    const e = dev.createCommandEncoder(); const p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bgc); p.dispatchWorkgroups(nwx, nwy); p.end();
    e.copyBufferToBuffer(out, 0, rb, 0, bytes); dev.queue.submit([e.finish()]);
  }
  // WebGPU throws nothing when it refuses a binding or runs out of memory: the readback would hold empty masks.
  async function checked(work) {
    dev.pushErrorScope('out-of-memory'); dev.pushErrorScope('validation');
    let errors;
    try { work(); } finally { errors = Promise.all([dev.popErrorScope(), dev.popErrorScope()]); }
    const [validation, memory] = await errors, error = memory ?? validation;   // no memory also makes the work invalid
    if (error) throw new Error(error.message);
  }
  // masks: Float32Array [3][256][256]; returns Uint8Array [3][oh][ow] of 0 / 1
  async function run(masks, rh, rw, oh, ow) {
    const n = 3 * oh * ow, bytes = Math.ceil(n / 4) * 4, size = bytes > cap ? Math.max(bytes, 4 * 1024 * 1024) : cap;
    const grow = size > cap;
    cap = 0;   // until the buffers have proved valid, so that a failed call never leaves them to the next one
    await checked(() => { if (grow) allocate(size); submit(masks, [rh, rw, oh, ow], n, bytes); });
    cap = size;
    await rb.mapAsync(GPUMapMode.READ, 0, bytes); const u8 = new Uint8Array(n); u8.set(new Uint8Array(rb.getMappedRange(0, bytes), 0, n)); rb.unmap();
    return u8;
  }
  // The shader's u32 byte index passes 2 ** 32 in the padding groups of an output close to 4 GiB.
  const maxBytes = Math.min(dev.limits.maxStorageBufferBindingSize, dev.limits.maxBufferSize, 2 ** 31);
  return { run, maxBytes };
}
