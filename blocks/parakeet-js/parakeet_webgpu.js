// tinyfused — nvidia/parakeet-tdt-0.6b-v3 speech recognition in the browser on WebGPU, as a handful of hand-written
// kernels specialised for this one model. Experimental; built by an autonomous AI agent (see README).
// SPDX-License-Identifier: MIT
//
//   import { loadParakeet } from './parakeet_webgpu.js';
//   const asr = await loadParakeet({ onProgress: (file, loaded, total) => {} });
//   const { text } = await asr.transcribe(float32Pcm16kHzMono);           // one utterance
//   const results = await asr.transcribeMany([pcmA, pcmB, …]);           // many utterances, faster in total
//
// Weights are fetched at runtime from ysdede/parakeet-tdt-0.6b-v3-onnx (fp16 encoder + fp32 decoder_joint ONNX files,
// derived from NVIDIA's CC-BY-4.0 checkpoint). Mel filterbank and window tables come from parakeet.js (MIT), whose
// JsPreprocessor this front end mirrors. Requires WebGPU with 'shader-f16' and 'subgroups'. If the adapter also offers
// 'chromium-experimental-subgroup-matrix' (Chrome: chrome://flags/#enable-unsafe-webgpu), the matrix multiplies use
// subgroup matrices with f32 sums ('mma' path); otherwise FMA kernels ('fma' path — what default Chrome gets), which
// multiply in f16 inside the conformer layers by default (f16Math). Tested on Apple M1, Chrome 157 only; audio up to
// 80 s per utterance.
// v0.4: (1) decoder per-step weights stored as int8 (decoderWeights 'i8', default); (2) transcribeMany(): utterances
// sorted by length and packed back to back into encoder calls of ≤ packFrames frames (mel + subsampling per
// utterance, conformer layers once per pack), then decoded `batch` at a time with one weight read per step; results
// returned in input order. transcribe(x) runs the same kernels on a pack of one.
// v0.5: the encoder's layer GEMMs split K for short packs (see enc_gpu.js), so a single short utterance fills a larger
// GPU. An utterance's result depends on its pack's length: transcribe(x) = transcribeMany([x]) bit for bit, and runs are
// deterministic, but transcribeMany([…, x, …]) can differ from transcribe(x) in rare tokens when x shares a pack (same
// word error rate on LibriSpeech test-clean, see README). Calls never share a pack: they run one after another.
// v0.6: loadParakeet checks that the GPU runs 32-lane subgroups laid out in order in a 128-invocation workgroup (the
// attention and subgroup-matrix kernels assume it): the adapter's reported sizes before any download, and a probe
// pass while the weights download, before any weight is uploaded or any kernel runs. On any other GPU it stops with a
// plain error instead of computing wrong text. Kernels and results are v0.5's.
import { bindGroup, gpuWork } from './gpu_work.mjs';
import { GpuEncoder, onnxInits, subLens } from './enc_gpu.js';
import { GpuDecoder } from './dec_gpu.js';
import { GpuDecoderB } from './dec_gpu_b.js';
import { transcriptText } from './transcript.js';

export const VERSION = '0.6.0-rc';
export const WEIGHTS_REPO = 'ysdede/parakeet-tdt-0.6b-v3-onnx';
// commit the published numbers were measured with (HF API sha on 2026-11-18; lastModified 2026-10-25)
export const WEIGHTS_REVISION = 'e5356bf6e24bdb7a269536b0e9e7869bc034b893';
// r9 (run 158, E856): the app's own parakeet.js (0.3.1: peer dependency, exact 1.4.4; was the alias
// parakeet-js-original), not a second copy fetched from jsDelivr at run time.
export const PARAKEET_JS = 'parakeet.js';   // informational only; the import below must stay a literal (E886)
export const REQUIRED_FEATURES = ['shader-f16', 'subgroups'];
export const MMA_FEATURE = 'chromium-experimental-subgroup-matrix';
export const SUBGROUP_SIZE = 32;

async function fetchBytes(url, onProgress, label, signal) {
  const r = await fetch(url, signal ? { signal } : undefined);
  if (!r.ok) throw new Error(`${label}: HTTP ${r.status}`);
  const total = Number(r.headers.get('content-length')) || 0, reader = r.body.getReader(), chunks = [];
  let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress?.(label, got, total); }
  const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

// v0.6 guard, two parts: (a) checkSubgroupInfo — the adapter's reported subgroup sizes, where exposed (synchronous,
// before any download); (b) probeSubgroups — one probe pass in the attention kernels' workgroup shape (128) that records
// subgroup_size, subgroup_id and subgroup_invocation_id of every invocation. The probe costs ≈ 0.27 s on the M1 (shader
// compile + readback, E285), so loadParakeet runs it while the weights download and awaits it before any weight is
// uploaded or any kernel runs; a failure aborts the downloads. Both throw a plain Error. No model data is involved.
export function checkSubgroupInfo(info = {}) {
  const mn = info.subgroupMinSize, mx = info.subgroupMaxSize;
  if (mn !== undefined && mx !== undefined && (mn !== SUBGROUP_SIZE || mx !== SUBGROUP_SIZE))
    throw new Error(`this GPU reports subgroups of ${mn === mx ? mn : mn + '–' + mx} lanes; tinyfused Parakeet's kernels need exactly ${SUBGROUP_SIZE}`);
  return { subgroupMinSize: mn, subgroupMaxSize: mx };
}
export async function probeSubgroups(device) {
  const t0 = performance.now();
  const code = `enable subgroups;
@group(0) @binding(0) var<storage, read_write> o: array<u32, 384>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(subgroup_size) s: u32, @builtin(subgroup_id) sg: u32, @builtin(subgroup_invocation_id) lane: u32) {
  o[3u * li] = s; o[3u * li + 1u] = sg; o[3u * li + 2u] = lane;
}`;
  const pipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const buf = device.createBuffer({ size: 384 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: 384 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
  pass.setPipeline(pipe); pass.setBindGroup(0, bindGroup(device, 'Parakeet', { layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] }));
  pass.dispatchWorkgroups(1); pass.end(); enc.copyBufferToBuffer(buf, 0, rb, 0, 384 * 4); const work = gpuWork(device); work.submit(() => [enc.finish()]);
  await work.read(rb); const v = new Uint32Array(rb.getMappedRange().slice(0)); rb.unmap(); buf.destroy(); rb.destroy();
  for (let i = 0; i < 128; i++) {
    const s = v[3 * i], sg = v[3 * i + 1], lane = v[3 * i + 2];
    if (s !== SUBGROUP_SIZE) throw new Error(`this GPU runs subgroups of ${s} lanes; tinyfused Parakeet's kernels need exactly ${SUBGROUP_SIZE}`);
    if (sg !== Math.floor(i / SUBGROUP_SIZE) || lane !== i % SUBGROUP_SIZE) throw new Error(`this GPU lays out subgroups differently (invocation ${i}: subgroup ${sg}, lane ${lane}); tinyfused Parakeet's kernels need lanes in order`);
  }
  return { ms: performance.now() - t0 };
}

// decoderWeights: 'i8' (default; per-step decoder weights as int8 with per-column scales), 'f16' (v0.3) or 'f32'.
//   With 'f16' / 'f32', transcribeMany() falls back to one utterance at a time (the batched decoder is int8 only).
// forceFallback: use the FMA path even if subgroup matrices are available (for testing what default Chrome gets).
// f16Math (fma path only, default true): f16 multiplies in the 6 matrix multiplies inside each conformer layer.
// batch: utterances decoded together by transcribeMany (default 4; the kernels are generated for it).
// packFrames: max encoder frames (80 ms each) per packed encoder call (default 1000 = 80 s, the buffer size).
// benchR3 (benchmark only): also build the v0.3 configuration (encode() with split-K + f16 decoder weights) on the same
// encoder and expose it as transcribeR3(pcm), so bench.js can time the previous release in the same page.
// Per-call option pinS1 (benchmark only; transcribe(pcm, { pinS1 }) / transcribeMany(pcms, { pinS1 })): v0.4's encoder
// arithmetic (split-K pinned to 1). Results carry splitGemms = layer GEMMs that ran with split K in that call.
// u16x (E842; merged into the package in 0.3.1 = r15): 'auto' (default) = on iff the adapter lacks shader-f16 (e.g. Chrome
//   on Linux / NVIDIA); true / false force it. On: encoder GEMM weights read as u32 pairs, f32 math (f16Math ignored),
//   FMA path, decoderWeights 'f16' / benchR3 refused. Combines with the noSG profile (an adapter with neither feature).
export async function loadParakeet({ repo = WEIGHTS_REPO, revision = WEIGHTS_REVISION, decoderWeights = 'i8', onProgress = null, maxSeconds = 80, forceFallback = false, f16Math = true, batch = 4, packFrames = 1000, benchR3 = false, lazyPos = false, lazyAct = false, noSG = false, noSGV = 1, u16x = 'auto' } = {}) {
  if (!navigator.gpu) throw new Error('WebGPU not available');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  // E1043 (Safari lever): an adapter without 'subgroups' (Safari 26) → the noSG profile: FMA path, attention without
  // subgroups (enc_kernels toNoSG), no subgroup-size check / probe. Option noSG: true forces it (testing).
  const SG = !noSG && adapter.features.has('subgroups');
  const U = u16x === 'auto' ? !adapter.features.has('shader-f16') : !!u16x;
  const need = REQUIRED_FEATURES.filter((f) => (f !== 'subgroups' || SG) && (f !== 'shader-f16' || !U));
  const missing = need.filter((f) => !adapter.features.has(f));
  if (missing.length) throw new Error('adapter lacks ' + missing.join(', '));
  if (U && (decoderWeights === 'f16' || benchR3)) throw new Error("u16x: decoderWeights 'f16' / benchR3 need shader-f16");
  if (decoderWeights === 'i8' && !navigator.gpu.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product')) throw new Error("WGSL lacks unpack4xI8 (packed_4x8_integer_dot_product); use decoderWeights: 'f16'");
  const mma = SG && !U && !forceFallback && adapter.features.has(MMA_FEATURE);
  const L = adapter.limits;
  const device = await adapter.requestDevice({ requiredFeatures: [...need, ...(mma ? [MMA_FEATURE] : [])], requiredLimits: {
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize,
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize, maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage } });
  let info = {};
  if (SG) { try { info = checkSubgroupInfo(adapter.info); } catch (e) { device.destroy(); throw e; } }
  const t0 = performance.now(), probe = SG ? probeSubgroups(device).then((r) => ({ ok: r }), (e) => ({ err: e })) : Promise.resolve({ ok: { ms: 0, skipped: 'noSG profile' } });
  const base = `https://huggingface.co/${repo}/resolve/${revision}`, abort = new AbortController();
  const all = Promise.all([
    import('parakeet.js'),   // 0.3.0-rc.2 (E886): a literal specifier, so bundlers rewrite it (a variable one survived bundling → silent fallback)
    fetchBytes(`${base}/encoder-model.fp16.onnx`, onProgress, 'encoder-model.fp16.onnx', abort.signal),
    fetchBytes(`${base}/decoder_joint-model.onnx`, onProgress, 'decoder_joint-model.onnx', abort.signal),
    fetch(`${base}/vocab.txt`, { signal: abort.signal }).then((r) => { if (!r.ok) throw new Error(`vocab.txt: HTTP ${r.status}`); return r.text(); }),
  ]);
  all.catch(() => {});   // if the probe fails, the aborted downloads reject; that rejection is not the error to report
  const pr = await probe;
  if (pr.err) { abort.abort(); device.destroy(); throw pr.err; }
  const subgroupCheck = { ...info, probe_ms: pr.ok.ms, probe_done_after_ms: performance.now() - t0 };
  // The device is ours until it is returned: a failed download or build destroys it before the error reaches the caller.
  let pjs, encBytes, decBytes, vocabTxt, LT, enc, dec, decB, decR3;
  try {
    [pjs, encBytes, decBytes, vocabTxt] = await all;
    LT = { downloaded_ms: performance.now() - t0 };   // E684 step 0
    enc = await GpuEncoder.create(device, onnxInits(encBytes), { melFb: pjs.createMelFilterbank(128), melWin: pjs.createPaddedHannWindow(), maxTm: maxSeconds * 100, mma, h16: f16Math && !U, lazyPos, lazyAct, noSG: !SG, noSGV, u16x: U });
    dec = await GpuDecoder.create(device, decBytes, { WT: decoderWeights, u16x: U });
    decB = decoderWeights === 'i8' ? await GpuDecoderB.create(device, dec, { B: batch }) : null;
    decR3 = benchR3 ? await GpuDecoder.create(device, decBytes, { WT: 'f16' }) : null;
  } catch (e) { abort.abort(); device.destroy(); throw e; }
  LT.built_ms = performance.now() - t0; LT.posTab_ms = enc.posTabMs; LT.posTab_bytes = enc.posTabBytes; LT.maxT = enc.maxT;
  const vocab = [];
  for (const line of vocabTxt.split('\n')) { if (!line) continue; const k = line.lastIndexOf(' '); const id = Number(line.slice(k + 1)); if (k > 0 && Number.isInteger(id)) vocab[id] = line.slice(0, k); else vocab.push(line); }
  const detok = (ids) => transcriptText(vocab, ids);
  const maxPack = Math.min(packFrames, enc.maxT);
  // calls share the encoder / decoder buffers: run them one after another
  let chain = Promise.resolve();
  const serial = (f) => { const p = chain.then(f); chain = p.catch(() => {}); return p; };
  const one = async (pcm, pinS1) => {
    const work = gpuWork(device);
    const { Ts, splitGemms } = await enc.encodePacked([pcm], { pinS1, work });
    const { tokens } = await dec.decode(enc.a.x, Ts[0], { work });
    return { text: detok(tokens.map((x) => x.id)), tokens, splitGemms, T: Ts[0] };   // T = encoder frames (E686: timestamps cap)
  };
  return {
    loadTimes: LT, _enc: enc, vocab, device, adapterInfo: adapter.info, path: (mma ? 'mma' : 'fma') + (U ? '-u16x' : '') + (SG ? '' : '-noSG'), f16Math: !mma && !U && f16Math, u16x: U, decoderWeights, version: VERSION, subgroupCheck,
    // pcm: Float32Array, mono, 16 kHz. Returns { text, tokens: [{id, t (encoder frame, 80 ms), dur}], ms, splitGemms }.
    transcribe(pcm, { pinS1 = false } = {}) {
      return serial(async () => { const t0 = performance.now(); const r = await one(pcm, pinS1); r.ms = performance.now() - t0; return r; });
    },
    // benchmark only (benchR3: true): the v0.3 release's transcribe path on the same encoder
    transcribeR3(pcm) {
      if (!decR3) throw new Error('load with benchR3: true');
      return serial(async () => { const t0 = performance.now(), work = gpuWork(device); const { T } = await enc.encode(pcm, work); const { tokens } = await decR3.decode(enc.a.x, T, { work }); return { text: detok(tokens.map((x) => x.id)), tokens, ms: performance.now() - t0 }; });
    },
    // pcms: Float32Array[] (mono, 16 kHz). Returns [{ text, tokens }] in input order (the array also carries
    // splitGemms, summed over its packs). onResult(i, result) is called as soon as utterance i is done (shortest first:
    // inputs are processed sorted by length).
    transcribeMany(pcms, { onResult = null, pinS1 = false } = {}) {
      return serial(async () => {
        const out = new Array(pcms.length); out.splitGemms = 0;
        const done = (i, tokens) => { out[i] = { text: detok(tokens.map((x) => x.id)), tokens }; onResult?.(i, out[i]); };
        if (!decB) { for (let i = 0; i < pcms.length; i++) { const r = await one(pcms[i], pinS1); out.splitGemms += r.splitGemms; done(i, r.tokens); } return out; }
        const T = pcms.map((p) => subLens(Math.floor(p.length / 160)).T);
        const order = pcms.map((_, i) => i).sort((a, b) => T[a] - T[b] || a - b);
        for (let p = 0; p < order.length;) {
          const pk = []; let rows = 0;
          while (p < order.length && (pk.length === 0 || rows + T[order[p]] <= maxPack)) { rows += T[order[p]]; pk.push(order[p++]); }
          const work = gpuWork(device);
          const { Ts, starts, splitGemms } = await enc.encodePacked(pk.map((i) => pcms[i]), { pinS1, work });
          out.splitGemms += splitGemms;
          for (let g = 0; g < pk.length; g += batch) {
            const n = Math.min(batch, pk.length - g);
            for (let b = 0; b < n; b++) decB.project(enc.a.x, Ts[g + b], b, starts[g + b], work);
            const r = await decB.decodeSlots(Ts.slice(g, g + n), { work });
            for (let b = 0; b < n; b++) done(pk[g + b], r[b].tokens);
          }
        }
        return out;
      });
    },
  };
}
