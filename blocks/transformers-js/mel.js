// tinyfused Whisper log-mel on WebGPU (v1: correctness first).
// SPDX-License-Identifier: MIT
// Matches transformers.js WhisperFeatureExtractor: audio zero-padded / truncated to 480000 samples, STFT n_fft 400,
// hop 160, centre reflect padding (200), periodic Hann (window taken from tjs), power 2, mel = filters [80][201] ·
// power, log10(max(1e-10, ·)), first 3000 frames; then M = max over all, x → (max(x, M − 8) + 4) / 4.
// Exact rewrite: frames f ≥ Fr (Fr = floor((L + 199) / 160) + 1) read only zero padding → power 0 → log10(1e-10) = −10;
// they are not computed, the final pass writes their constant (max(−10, M − 8) + 4) / 4, and −10 enters the max.
// Kernels: (A) one workgroup per computed frame: windowed frame → DFT against f32 cos / sin tables (f64-built, window
// folded in) → power → mel → log10; (B) max reduction (one workgroup); (C) normalise into the [80][3000] output.
import { bindGroup } from './webgpu_core/gpu_work.mjs';
const NF = 3000, NB = 201, NM = 80, NS = 480000;
// kMajor (E106): tables stored [201][400] so thread k reads contiguous n (was [400][201], 804-byte stride);
// the FMA order over n is unchanged → expected bitwise identical.
const WGSL_A = (kMajor) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> audio: array<f32>;
@group(0) @binding(1) var<storage, read> cosT: array<f32>;
@group(0) @binding(2) var<storage, read> sinT: array<f32>;
@group(0) @binding(3) var<storage, read> filt: array<f32>;
@group(0) @binding(4) var<storage, read_write> raw: array<f32>;
@group(0) @binding(5) var<uniform> P: vec4<u32>;
var<workgroup> fr: array<f32, 400>;
var<workgroup> pw: array<f32, ${NB}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let f = wg.x; let L = i32(P.x);
  for (var n = li; n < 400u; n += 256u) {
    var j = i32(f) * 160 + i32(n) - 200;
    if (j < 0) { j = -j; }
    if (j >= ${NS}) { j = ${2 * (NS - 1)} - j; }   // right reflect pad of the 480000-sample padded signal (≥ 30 s audio)
    var v = 0.0; if (j < L) { v = audio[j]; }
    fr[n] = v;
  }
  workgroupBarrier();
  for (var k = li; k < ${NB}u; k += 256u) {
    var re = 0.0; var im = 0.0;
    for (var n = 0u; n < 400u; n++) { let x = fr[n]; re += x * cosT[${kMajor ? 'k * 400u + n' : `n * ${NB}u + k`}]; im += x * sinT[${kMajor ? 'k * 400u + n' : `n * ${NB}u + k`}]; }
    pw[k] = re * re + im * im;
  }
  workgroupBarrier();
  if (li < ${NM}u) {
    var s = 0.0;
    for (var k = 0u; k < ${NB}u; k++) { s += filt[li * ${NB}u + k] * pw[k]; }
    raw[li * ${NF}u + f] = log2(max(s, 1e-10)) * 0.30102999566398120;
  }
}`;
const WGSL_B = /* wgsl */ `
@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read_write> mx: array<f32>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let Fr = P.y; var m = -3.0e38;
  if (Fr < ${NF}u) { m = -10.0; }
  for (var i = li; i < ${NM}u * Fr; i += 256u) { let r = i / Fr; let c = i - r * Fr; m = max(m, raw[r * ${NF}u + c]); }
  red[li] = m; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  if (li == 0u) { mx[0] = red[0]; }
}`;
const WGSL_C = /* wgsl */ `
@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read> mx: array<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f32>;
@group(0) @binding(3) var<uniform> P: vec4<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x; if (i >= ${NM}u * ${NF}u) { return; }
  let c = i % ${NF}u; let lo = mx[0] - 8.0;
  var v = -10.0; if (c < P.y) { v = raw[i]; }
  outp[i] = (max(v, lo) + 4.0) / 4.0;
}`;

export function createMel(device, { window, melFilters, kMajor = false }) {
  if (window.length !== 400) throw new Error('window length ' + window.length);
  const cosT = new Float32Array(400 * NB), sinT = new Float32Array(400 * NB);
  for (let n = 0; n < 400; n++) for (let k = 0; k < NB; k++) { const a = (2 * Math.PI * k * n) / 400, ix = kMajor ? k * 400 + n : n * NB + k; cosT[ix] = window[n] * Math.cos(a); sinT[ix] = -window[n] * Math.sin(a); }
  const filt = new Float32Array(NM * NB);
  if (melFilters.length === NM) { for (let m = 0; m < NM; m++) for (let k = 0; k < NB; k++) filt[m * NB + k] = melFilters[m][k]; }
  else if (melFilters.length === NB) { for (let k = 0; k < NB; k++) for (let m = 0; m < NM; m++) filt[m * NB + k] = melFilters[k][m]; }
  else throw new Error('mel_filters shape ' + melFilters.length);
  const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
  const mk = (data, usage) => { const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | CD }); device.queue.writeBuffer(b, 0, data); return b; };
  const bCos = mk(cosT, S), bSin = mk(sinT, S), bFilt = mk(filt, S);
  const bAudio = device.createBuffer({ size: NS * 4, usage: S | CD });
  const bRaw = device.createBuffer({ size: NM * NF * 4, usage: S });
  const bMax = device.createBuffer({ size: 16, usage: S });
  const bOut = device.createBuffer({ size: NM * NF * 4, usage: S | CS });
  const bP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
  const pipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const pA = pipe(WGSL_A(kMajor)), pB = pipe(WGSL_B), pC = pipe(WGSL_C);
  const bg = (p, bufs) => bindGroup(device, 'Whisper', { layout: p.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const gA = bg(pA, [bAudio, bCos, bSin, bFilt, bRaw, bP]), gB = bg(pB, [bRaw, bMax, bP]), gC = bg(pC, [bRaw, bMax, bOut, bP]);
  // encode(pcm, enc): uploads audio, records the three passes into `enc`; returns { out: GPUBuffer [80][3000], Fr }.
  function encode(pcm, enc, passDesc = undefined) {
    const L = Math.min(pcm.length, NS), Fr = Math.min(NF, Math.floor((L + 199) / 160) + 1);
    device.queue.writeBuffer(bAudio, 0, pcm.buffer, pcm.byteOffset, L * 4);
    device.queue.writeBuffer(bP, 0, new Uint32Array([L, Fr, 0, 0]));
    const ps = enc.beginComputePass(passDesc);
    ps.setPipeline(pA); ps.setBindGroup(0, gA); ps.dispatchWorkgroups(Fr);
    ps.setPipeline(pB); ps.setBindGroup(0, gB); ps.dispatchWorkgroups(1);
    ps.setPipeline(pC); ps.setBindGroup(0, gC); ps.dispatchWorkgroups(Math.ceil((NM * NF) / 256));
    ps.end();
    return { out: bOut, Fr };
  }
  return { encode, out: bOut, NF, NM };
}
