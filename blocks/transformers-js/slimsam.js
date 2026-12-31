// tinyfused SlimSAM-77 for WebGPU — rc v0.2 (2026-11-22). MIT (this code). Weights: nielsr/slimsam-77-uniform
// SPDX-License-Identifier: MIT
// (Apache-2.0, SlimSAM by Zigeng Chen et al., derived from Meta's SAM ViT-B, Apache-2.0); decoder ONNX:
// Xenova/slimsam-77-uniform (Apache-2.0). This work was done by an autonomous AI agent as part of an experiment.
//
// Our WGSL image encoder (93 dispatches, one command buffer) + the stock prompt encoder / mask decoder ONNX run by
// ONNX Runtime Web (wasm). Gated config = E342 (v0.1's E311 + global attention with 1 query row / 8 keys per softmax
// step and a rel_h pre-pass, window attention with one rescale per key row and packed padded queries). New in v0.2:
// embedRGBA() takes the resized canvas bytes and normalises / pads on the GPU (bitwise = embed(pixel values)).
//
//   const sam = await createSlimSam({ onProgress });          // throws SlimSamUnsupported before any download
//   const emb = await sam.embed(pixelValues);                  // Float32Array 3×1024×1024 (SAM-normalised, padded)
//   const emb2 = await sam.embedRGBA(rgba, h, w);              // Uint8(Clamped)Array h×w×4 (resized, longest edge 1024)
//   const out = await sam.decode(emb, points, labels);         // points [[x, y], ...] in the 1024-resized frame
//   // out = { iou_scores: Float32Array(3), pred_masks: Float32Array(3×256×256), dims }
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import * as K from './slimsam_kernels.js';
import { holdSamDevice, releaseSamDevice } from './sam_device.js';
import { assertCdnAllowed, importExternal } from './cdn.js';

export const VERSION = '0.2.0-rc';
export const WEIGHTS = 'https://huggingface.co/nielsr/slimsam-77-uniform/resolve/72a5ae6ca4d1da579a001f6f008b6fb949282c10/model.safetensors';
export const DECODER = 'https://huggingface.co/Xenova/slimsam-77-uniform/resolve/5850ab45f587c112167512ffef949107115e26a0/onnx/prompt_encoder_mask_decoder.onnx';
// Default ORT entry for the optional ONNX decoder: jsDelivr, so opt-in (cdn.js); pass ortUrl to use your own copy.
export const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
export const ENCODER_SPAN_BYTES = 22635872; // E314: vision_encoder.* = one contiguous span of the safetensors file
const GLOBAL = new Set([2, 5, 8, 11]);
const GATT_R = 1; // E338: one query row per thread
// SAM pixel normalisation, the same expression as slimsam_image.js preprocess() (f64, stored f32).
export const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

export class SlimSamUnsupported extends Error { constructor(code, msg) { super(msg); this.name = 'SlimSamUnsupported'; this.code = code; } }

// What this browser lacks for the WebGPU path, checked BEFORE any download. Returns null when supported.
export async function checkSupport({ allowU16 = false } = {}) { // E757: allowU16 → no 'shader-f16' is fine (U16X kernels)
  if (typeof navigator === 'undefined' || !navigator.gpu) return { code: 'no-webgpu', message: 'This browser has no WebGPU (navigator.gpu is missing).' };
  let ad = null; try { ad = await navigator.gpu.requestAdapter(); } catch (e) {}
  if (!ad) return { code: 'no-adapter', message: 'WebGPU is present but no GPU adapter was returned.' };
  if (!allowU16 && !ad.features.has('shader-f16')) return { code: 'no-shader-f16', message: "The GPU adapter lacks the 'shader-f16' feature this encoder needs." };
  if (ad.limits.maxComputeInvocationsPerWorkgroup < 196 || ad.limits.maxComputeWorkgroupStorageSize < 12800) return { code: 'limits', message: 'The GPU adapter limits are below what the kernels need (196 invocations, 12.8 KB shared).' };
  if (ad.limits.maxStorageBuffersPerShaderStage < 7) return { code: 'limits', message: 'The GPU adapter allows fewer than 7 storage buffers per shader stage (global attention needs 7).' };
  return null;
}

// f32 → f16 bits (round to nearest even); used only where Float16Array is missing.
export function toF16Bits(a) {
  const o = new Uint16Array(a.length), f = new Float32Array(1), u = new Uint32Array(f.buffer);
  for (let i = 0; i < a.length; i++) {
    f[0] = a[i]; const x = u[0], s = (x >>> 16) & 0x8000, ex = (x >>> 23) & 0xff; let m = x & 0x7fffff; const e = ex - 112;
    if (ex === 255) { o[i] = s | 0x7c00 | (m ? 0x200 : 0); continue; }
    if (e >= 31) { o[i] = s | 0x7c00; continue; }
    if (e <= 0) { if (e < -10) { o[i] = s; continue; } m |= 0x800000; const sh = 14 - e; let h = m >>> sh; const rem = m & ((1 << sh) - 1), half = 1 << (sh - 1); if (rem > half || (rem === half && (h & 1))) h++; o[i] = s | h; continue; }
    let h = (e << 10) | (m >>> 13); const rem = m & 0x1fff; if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++; o[i] = s | h;
  }
  return o;
}
const f16 = (a) => (typeof Float16Array !== 'undefined' ? new Float16Array(a) : toF16Bits(a));

async function rangeFetch(url, lo, hi, signal, get) { // [lo, hi)
  const r = await get(url, { headers: { Range: `bytes=${lo}-${hi - 1}` }, signal });
  if (!r.ok) throw new Error(`weights: HTTP ${r.status}`);
  let b = await r.arrayBuffer();
  if (r.status === 200 && b.byteLength > hi - lo) b = b.slice(lo, hi); // server ignored Range
  if (b.byteLength !== hi - lo) throw new Error(`weights: got ${b.byteLength} bytes, expected ${hi - lo}`);
  return b;
}

// Encoder weights from the Apache-2.0 safetensors: header (2 small Range requests), the encoder span (one request) and
// the 1 KB shared positional matrix. Returns { W: { name → Float32Array }, pe: Float32Array(2×128), bytes }.
// E319: for the pinned file the header length and the span are known (E314 / E315), so the header and the 22.6 MB span
// are requested IN PARALLEL (the serial 8 B → header → span chain cost ≈ 1.2 s of round trips, E318); every encoder
// tensor offset is then checked against the header, and any mismatch falls back to the serial path.
export const PINNED = { headerLen: 36128, spanLo: 16259264, spanHi: 38895136 }; // offsets relative to the data start
export async function loadWeights({ url = WEIGHTS, onProgress, signal, fetch: get = globalThis.fetch } = {}) {
  if (url === WEIGHTS) {
    const { headerLen: n, spanLo: lo, spanHi: hi } = PINNED, base = 8 + n;
    const hP = rangeFetch(url, 0, base, signal, get);
    const sP = rangeFetch(url, base + lo, base + hi, signal, get);
    // The span can fail before the header, or the header can fail first.
    // Observe both rejections immediately. A valid header still awaits sP below.
    sP.catch(() => {});
    const hb = await hP;
    const ok = Number(new DataView(hb, 0, 8).getBigUint64(0, true)) === n;
    const H = ok ? JSON.parse(new TextDecoder().decode(new Uint8Array(hb, 8, n))) : null;
    if (H) {
      delete H.__metadata__;
      const enc = Object.entries(H).filter(([k]) => k.startsWith('vision_encoder.'));
      const elo = Math.min(...enc.map(([, v]) => v.data_offsets[0])), ehi = Math.max(...enc.map(([, v]) => v.data_offsets[1]));
      const pk = H['shared_image_embedding.positional_embedding'];
      if (elo === lo && ehi === hi && pk && pk.dtype === 'F32' && pk.data_offsets[1] - pk.data_offsets[0] === 1024 && enc.every(([, v]) => v.dtype === 'F32')) {
        onProgress && onProgress({ stage: 'download', bytes: hi - lo });
        const peP = rangeFetch(url, base + pk.data_offsets[0], base + pk.data_offsets[1], signal, get);
        const [span, peb] = await Promise.all([sP, peP]);
        const W = {}; for (const [k, v] of enc) W[k.slice(15)] = new Float32Array(span.slice(v.data_offsets[0] - lo, v.data_offsets[1] - lo));
        return { W, pe: new Float32Array(peb), bytes: base + (hi - lo) + 1024, path: 'parallel' };
      }
    }
  }
  return loadWeightsSerial({ url, onProgress, signal, fetch: get });
}
export async function loadWeightsSerial({ url = WEIGHTS, onProgress, signal, fetch: get = globalThis.fetch } = {}) {
  const n = Number(new DataView(await rangeFetch(url, 0, 8, signal, get)).getBigUint64(0, true));
  const H = JSON.parse(new TextDecoder().decode(await rangeFetch(url, 8, 8 + n, signal, get))); delete H.__metadata__;
  const base = 8 + n, enc = Object.entries(H).filter(([k]) => k.startsWith('vision_encoder.'));
  const lo = Math.min(...enc.map(([, v]) => v.data_offsets[0])), hi = Math.max(...enc.map(([, v]) => v.data_offsets[1]));
  if (hi - lo !== ENCODER_SPAN_BYTES) throw new Error(`weights: encoder span ${hi - lo} B, expected ${ENCODER_SPAN_BYTES} (wrong file revision?)`);
  if (Object.entries(H).some(([k, v]) => !k.startsWith('vision_encoder.') && v.data_offsets[0] < hi && v.data_offsets[1] > lo)) throw new Error('weights: foreign tensor inside the encoder span');
  onProgress && onProgress({ stage: 'download', bytes: hi - lo });
  const span = await rangeFetch(url, base + lo, base + hi, signal, get);
  const W = {};
  for (const [k, v] of enc) { if (v.dtype !== 'F32') throw new Error('weights: ' + k + ' is ' + v.dtype); W[k.slice(15)] = new Float32Array(span.slice(v.data_offsets[0] - lo, v.data_offsets[1] - lo)); }
  const pk = H['shared_image_embedding.positional_embedding'];
  if (!pk || pk.dtype !== 'F32' || pk.data_offsets[1] - pk.data_offsets[0] !== 1024) throw new Error('weights: shared_image_embedding.positional_embedding missing');
  const pe = new Float32Array(await rangeFetch(url, base + pk.data_offsets[0], base + pk.data_offsets[1], signal, get));
  return { W, pe, bytes: 16 + n + (hi - lo) + 1024, path: 'serial' };
}

// SAM image-wide positional embedding [256][64][64] (HF SamModel.get_image_wide_positional_embeddings): coordinates
// ((j + 0.5) / 64, (i + 0.5) / 64) → 2c − 1 → @ pe (2 × 128) → · 2π → [sin, cos]. Input-independent; computed once.
export function positionalEmbedding(pe) {
  const o = new Float32Array(256 * 4096);
  for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++) {
    const x = Math.fround(2 * Math.fround((j + 0.5) / 64) - 1), y = Math.fround(2 * Math.fround((i + 0.5) / 64) - 1);
    for (let c = 0; c < 128; c++) { const a = Math.fround(2 * Math.PI * Math.fround(x * pe[c] + y * pe[128 + c])); o[c * 4096 + i * 64 + j] = Math.sin(a); o[(128 + c) * 4096 + i * 64 + j] = Math.cos(a); }
  }
  return o;
}

// GPU pixel prep (E344): RGBA bytes of the resized canvas → SAM-normalised, zero-padded pixel values [3][1024][1024]
// through a 3 × 256 LUT computed with the JS expression above → bitwise = the JS path.
const PREP = `
@group(0) @binding(0) var<storage, read> RGBA: array<u32>;
@group(0) @binding(1) var<storage, read> LUT: array<f32>;
@group(0) @binding(2) var<storage, read> P: array<u32>;
@group(0) @binding(3) var<storage, read_write> PX: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; let y = i / 1024u; let x = i % 1024u;
  if (y < P[0] && x < P[1]) { let v = RGBA[y * P[1] + x];
    PX[i] = LUT[v & 255u]; PX[1048576u + i] = LUT[256u + ((v >> 8u) & 255u)]; PX[2097152u + i] = LUT[512u + ((v >> 16u) & 255u)];
  } else { PX[i] = 0.0; PX[1048576u + i] = 0.0; PX[2097152u + i] = 0.0; }
}`;
export function normLUT() { const l = new Float32Array(768); for (let c = 0; c < 3; c++) for (let v = 0; v < 256; v++) l[c * 256 + v] = (v / 255 - MEAN[c]) / STD[c]; return l; }

// The WGSL encoder on a device that has 'shader-f16'. run(px) / runRGBA(rgba, h, w) → Float32Array image_embeddings
// [256][64][64].
export async function createEncoder(dev, W, { gemmSt = 'f16', u16 = false } = {}) { // E749: gemmSt 'f32' = f32-storage GEMMs
  if (u16 && gemmSt !== 'f32') throw new Error('U16X needs gemmSt f32'); // E757: u16 = no 'shader-f16' kernels
  const X = (code) => (u16 ? K.u16x(code) : code);
  const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  let gpuBytes = 0;
  const up = (a) => { const b = dev.createBuffer({ size: Math.max(16, a.byteLength), usage: SB }); gpuBytes += b.size; dev.queue.writeBuffer(b, 0, a.buffer, a.byteOffset, a.byteLength); return b; };
  const mkb = (n) => { gpuBytes += n * 4; return dev.createBuffer({ size: n * 4, usage: SB }); };
  const w = (k) => up(W[k]);
  const wp = (k, N, Kd) => up(gemmSt === 'f32' ? K.packKN(W[k], N, Kd) : f16(K.packKN(W[k], N, Kd)));
  const bPX = mkb(3 * 1024 * 1024), bX = mkb(4096 * 168), bT = mkb(4096 * 168), bQKV = mkb(3 * 12 * 4096 * 14), bO = mkb(4096 * 168), bH = mkb(4096 * 696);
  const bY = mkb(4096 * 256), bZ = mkb(4096 * 256), bOut = mkb(256 * 4096), dummy = mkb(4);
  const bRHS = mkb(12 * 64 * 4096); // rel_h scratch (f32) for the global layers
  const bRGBA = mkb(1024 * 1024), bP = mkb(4), bLUT = up(normLUT());
  const S = 12 * 4096 * 14 * 4;
  const gl = dev.createBindGroupLayout({ entries: [0, 1, 2, 3, 4].map((i) => ({ binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type: i === 4 ? 'storage' : 'read-only-storage' } })) });
  const gpl = dev.createPipelineLayout({ bindGroupLayouts: [gl] });
  const pipe = async (name, code, layout = 'auto') => { const mod = dev.createShaderModule({ code }); const ci = await mod.getCompilationInfo(); const errs = ci.messages.filter((m) => m.type === 'error').map((m) => `${name}: ${m.message} @${m.lineNum}`); if (errs.length) throw new Error(errs.join('\n')); return dev.createComputePipelineAsync({ layout, compute: { module: mod, entryPoint: 'main' } }); };
  const GEMMS = { patch: [168, 768, K.LOAD_PATCH, K.EPI.patch], qkv: [504, 168, K.LOAD_ROW(168), K.EPI.qkv], proj: [168, 168, K.LOAD_ROW(168), K.EPI.resid],
    lin1: [696, 168, K.LOAD_ROW(168), K.EPI.gelu], lin2: [168, 696, K.LOAD_ROW(696), K.EPI.resid], neck1: [256, 168, K.LOAD_ROW(168), K.EPI.plain], neck2: [256, 2304, K.LOAD_3X3, K.EPI.plain] };
  // all pipelines compile in parallel
  const names = Object.keys(GEMMS);
  const [gp, ln168, ln256, ln256t, gatt, rhpre, watt, prep] = await Promise.all([
    Promise.all(names.map((k) => { const [N, Kd, la, epi] = GEMMS[k]; return pipe(k, X(K.gemm3({ N, K: Kd, loadA: la, epi, mode: 'f32', st: gemmSt })), gpl); })),
    pipe('ln168', K.ln(168)), pipe('ln256', K.ln(256)), pipe('ln256t', K.ln(256, true)),
    pipe('gatt', X(K.globalAttnU8(GATT_R))), pipe('rhpre', X(K.relHPre('f32'))), pipe('watt', X(K.windowAttnHRV())), pipe('prep', PREP)]);
  const G = Object.fromEntries(names.map((k, i) => [k, gp[i]]));
  const ent = (bs) => bs.map((b, i) => ({ binding: i, resource: Array.isArray(b) ? { buffer: b[0], offset: b[1], size: b[2] } : { buffer: b } }));
  const steps = [];
  const gm = (name, A, wk, B, R, Out) => { const [N, Kd] = GEMMS[name]; steps.push([G[name], bindGroup(dev, 'SlimSAM', { layout: gl, entries: ent([A, wp(wk, N, Kd), B || dummy, R || dummy, Out]) }), [Math.ceil(N / 64), 64, 1]]); };
  const lnS = (p, X, g, b, Out) => steps.push([p, bindGroup(dev, 'SlimSAM', { layout: p.getBindGroupLayout(0), entries: ent([X, g, b, Out]) }), [1024, 4, 1]]);
  gm('patch', bPX, 'patch_embed.projection.weight', w('patch_embed.projection.bias'), w('pos_embed'), bX);
  for (let l = 0; l < 12; l++) {
    const L = `layers.${l}.`; const lw = (k) => w(L + k);
    lnS(ln168, bX, lw('layer_norm1.weight'), lw('layer_norm1.bias'), bT);
    const qb = lw('attn.qkv.bias');
    gm('qkv', bT, L + 'attn.qkv.weight', qb, null, bQKV);
    if (GLOBAL.has(l)) { const rph = lw('attn.rel_pos_h');
      steps.push([rhpre, bindGroup(dev, 'SlimSAM', { layout: rhpre.getBindGroupLayout(0), entries: ent([[bQKV, 0, S], rph, bRHS]) }), [64, 12, 1]]);
      steps.push([gatt, bindGroup(dev, 'SlimSAM', { layout: gatt.getBindGroupLayout(0), entries: ent([[bQKV, 0, S], [bQKV, S, S], [bQKV, 2 * S, S], rph, lw('attn.rel_pos_w'), bO, bRHS]) }), [64 / GATT_R, 12, 1]]); }
    else steps.push([watt, bindGroup(dev, 'SlimSAM', { layout: watt.getBindGroupLayout(0), entries: ent([bQKV, qb, lw('attn.rel_pos_h'), lw('attn.rel_pos_w'), bO]) }), [25, 12, 1]]);
    gm('proj', bO, L + 'attn.proj.weight', lw('attn.proj.bias'), null, bX);
    lnS(ln168, bX, lw('layer_norm2.weight'), lw('layer_norm2.bias'), bT);
    gm('lin1', bT, L + 'mlp.lin1.weight', lw('mlp.lin1.bias'), null, bH);
    gm('lin2', bH, L + 'mlp.lin2.weight', lw('mlp.lin2.bias'), null, bX);
  }
  gm('neck1', bX, 'neck.conv1.weight', null, null, bY);
  lnS(ln256, bY, w('neck.layer_norm1.weight'), w('neck.layer_norm1.bias'), bZ);
  gm('neck2', bZ, 'neck.conv2.weight', null, null, bY);
  lnS(ln256t, bY, w('neck.layer_norm2.weight'), w('neck.layer_norm2.bias'), bOut);
  const prepBG = bindGroup(dev, 'SlimSAM', { layout: prep.getBindGroupLayout(0), entries: ent([bRGBA, bLUT, bP, bPX]) });
  const rb = dev.createBuffer({ size: 256 * 4096 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); gpuBytes += rb.size;
  // E926e / E926f (run 196): uploads (pixel_values 12 MB, RGBA 4 MB) go through one persistent MAP_WRITE staging buffer
  // + copyBufferToBuffer instead of queue.writeBuffer (E926e, RGBA path: RTX 3090 0.70–0.72×, GTX 1080 Ti 0.86×, M1
  // 1.00×; output bitwise). The buffer is re-mapped right after submit; a call that finds it not mapped (overlapping
  // calls, device loss) takes the writeBuffer path: same bytes, same result. upload.stage = false → writeBuffer always.
  const NS = 3 * 1024 * 1024 * 4;
  const stg = { b: dev.createBuffer({ size: NS, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true }), ready: Promise.resolve() };
  gpuBytes += NS;
  // E1174: off by default under Deno (wgpu), where waiting for the staging re-map made the encoder 0.5–0.9 s instead of
  // 34–45 ms (E1173, RTX 3090); browsers and Node / Dawn keep staging.
  const upload = { stage: typeof globalThis.Deno === 'undefined', staged: 0, direct: 0 };
  async function put(e, dst, view) { // view: a Uint8Array over the source bytes (length multiple of 4)
    if (upload.stage) await stg.ready.catch(() => {});
    if (upload.stage && stg.b.mapState === 'mapped') {
      new Uint8Array(stg.b.getMappedRange(0, NS), 0, view.length).set(view); stg.b.unmap();
      e.copyBufferToBuffer(stg.b, 0, dst, 0, view.length); upload.staged++;
      return () => { stg.ready = stg.b.mapAsync(GPUMapMode.WRITE); stg.ready.catch(() => {}); }; // E1165: a rejected re-map (e.g. wgpu) is handled here; the next call takes writeBuffer
    }
    dev.queue.writeBuffer(dst, 0, view.buffer, view.byteOffset, view.length); upload.direct++;
    return null;
  }
  async function submit(e, read, after = null) {
    const work = gpuWork(dev);
    { const p = e.beginComputePass(); for (const [pp, bg, d] of steps) { p.setPipeline(pp); p.setBindGroup(0, bg); p.dispatchWorkgroups(...d); } p.end(); }
    if (read) e.copyBufferToBuffer(bOut, 0, rb, 0, rb.size);
    work.submit(() => [e.finish()]);
    if (after) after();
    if (!read) { await dev.queue.onSubmittedWorkDone(); await work.valid(); return null; }
    await work.read(rb); const a = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return a;
  }
  async function run(px, read = true, extra = null) { // E1171: extra() runs right after the encoder's queue.submit
    if (!(px instanceof Float32Array) || px.length !== 3 * 1024 * 1024) throw new Error('embed: pixel values must be a Float32Array of 3×1024×1024');
    const e = dev.createCommandEncoder();
    const after = await put(e, bPX, new Uint8Array(px.buffer, px.byteOffset, px.byteLength));
    return submit(e, read, (after || extra) ? () => { if (after) after(); if (extra) extra(); } : null);
  }
  async function runRGBA(rgba, h, w, read = true) {
    if (!(h > 0 && w > 0 && h <= 1024 && w <= 1024 && Math.max(h, w) === 1024)) throw new Error('embedRGBA: the image must be resized so its longest edge is 1024 px');
    if (!rgba || rgba.length !== h * w * 4) throw new Error(`embedRGBA: expected ${h * w * 4} RGBA bytes, got ${rgba ? rgba.length : 0}`);
    const e = dev.createCommandEncoder();
    const after = await put(e, bRGBA, new Uint8Array(rgba.buffer, rgba.byteOffset, h * w * 4));
    dev.queue.writeBuffer(bP, 0, new Uint32Array([h, w, 0, 0]));
    { const p = e.beginComputePass(); p.setPipeline(prep); p.setBindGroup(0, prepBG); p.dispatchWorkgroups(4096); p.end(); }
    return submit(e, read, after);
  }
  return { run, runRGBA, dispatches: steps.length, gpuBytes, output: bOut, upload };
}

// Stock prompt encoder + mask decoder (ONNX, fp32) on ORT-web wasm.
export async function createDecoder({ ortUrl = ORT, url = DECODER, threads, signal, fetch: get = globalThis.fetch } = {}) {
  const ort = await importExternal(ortUrl, 'SlimSAM ONNX decoder (onnxruntime-web)');
  if (threads) ort.env.wasm.numThreads = threads;
  const buf = new Uint8Array(await (await get(url, { signal })).arrayBuffer());
  const s = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  return {
    session: s, bytes: buf.byteLength,
    async run(emb, pos, points, labels) {
      const P = points.length; const pts = new Float32Array(P * 2); points.forEach(([x, y], i) => { pts[2 * i] = x; pts[2 * i + 1] = y; });
      const lab = new BigInt64Array(P); for (let i = 0; i < P; i++) lab[i] = BigInt(labels ? labels[i] : 1);
      const feeds = { image_embeddings: new ort.Tensor('float32', emb, [1, 256, 64, 64]), image_positional_embeddings: new ort.Tensor('float32', pos, [1, 256, 64, 64]),
        input_points: new ort.Tensor('float32', pts, [1, 1, P, 2]), input_labels: new ort.Tensor('int64', lab, [1, 1, P]) };
      const o = await s.run(feeds);
      return { iou_scores: o.iou_scores.data, pred_masks: o.pred_masks.data, dims: o.pred_masks.dims };
    },
  };
}

// E757: f16 = 'auto' (U16X kernels only when the adapter lacks 'shader-f16') | true (require it) | false (force U16X,
// for testing on Apple). U16X needs gemmSt 'f32' (the package default since E749).
export async function createSlimSam({ onProgress, signal, fetch: get, decoder = true, ortUrl, threads, gemmSt = 'f16', f16: f16Opt = true } = {}) {
  if (decoder) { try { assertCdnAllowed(ortUrl ?? ORT, 'SlimSAM ONNX decoder (onnxruntime-web)'); } catch (e) { throw new SlimSamUnsupported('cdn-disabled', e.message); } }
  const t0 = performance.now(), times = {};
  const canU16 = f16Opt !== true && gemmSt === 'f32';
  const bad = await checkSupport({ allowU16: canU16 }); if (bad) throw new SlimSamUnsupported(bad.code, bad.message);
  const { ad, dev } = await holdSamDevice(); // E1168 C1: one device per process, shared with the GPU post (tf_sam.js)
  const u16 = canU16 && (f16Opt === false || !ad.features.has('shader-f16'));
  times.kernels = u16 ? 'U16X' : 'F16';
  let W, pe, bytes, path, enc, pos, dec;
  try {
    const decP = decoder ? createDecoder({ ortUrl, threads, signal, fetch: get }) : null; // decoder download in parallel
    ({ W, pe, bytes, path } = await loadWeights({ onProgress, signal, fetch: get })); times.weights_ms = performance.now() - t0; times.loader = path;
    enc = await createEncoder(dev, W, { gemmSt, u16 }); times.encoder_ready_ms = performance.now() - t0;
    pos = positionalEmbedding(pe);
    dec = decP ? await decP : null; times.ready_ms = performance.now() - t0;
  } catch (e) { releaseSamDevice(dev); throw e; } // E1168: a failed load does not keep the shared device held
  onProgress && onProgress({ stage: 'ready', ...times });
  return {
    device: dev, adapter: ad.info ? { vendor: ad.info.vendor, architecture: ad.info.architecture, device: ad.info.device, description: ad.info.description } : null,
    times, bytes: { encoder_weights: bytes, decoder: dec ? dec.bytes : 0 }, gpuBytes: enc.gpuBytes, dispatches: enc.dispatches,
    positional: pos, embed: (px) => enc.run(px), embedRGBA: (rgba, h, w) => enc.runRGBA(rgba, h, w), encoder: enc,
    async decode(emb, points, labels) { if (!dec) throw new Error('created with decoder: false'); return dec.run(emb, pos, points, labels); },
  };
}
