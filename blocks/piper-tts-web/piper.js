// piper.js — tinyfused Piper VITS (medium, single speaker) on WebGPU, f32 (dev, E406). Phoneme ids → audio.
// Two submits per call: (1) text encoder + duration predictor → read back durations (T × 16 bytes); CPU builds the
// frame → token map; (2) expand (z_p = m_p + ε · exp(logs_p) · noise_scale) → flow → decoder → read back audio.
// Kernels: pk.js (convs, ConvT, conv_post), pk_enc.js (rel-pos attention, LN), pk_dp.js (DDSConv, spline, durations).
// Weights are packed once at load; pipelines cached by code; per-call buffers sized by T (ids) and F (frames).
// SPDX-License-Identifier: MIT
import { bindGroup, gpuWork } from './gpu_work.mjs';
import { listGraph, readInitializers } from './onnx_tap.js';
import { OFF, rowsFor, conv, ups, convPost, packConvW, packUpsW } from './pk.js';
import { attn, layerNorm, MAXT } from './pk_enc.js';
import { dwLnGelu, lnGeluRes, flowPre, splineInv, durations } from './pk_dp.js';
const C = 192;
// E1126: the flow-coupling loops as small module-level functions (JIT-friendly), product in E1124's order
// (each output sums j = 0..H−1 in f64 in order → identical doubles). The only path since E1195.
function permRowsB(Wi, perm, rowLen, nRows, out) { for (let nc = 0; nc < nRows; nc++) { const s = perm[nc] * rowLen; out.set(Wi.subarray(s, s + rowLen), nc * rowLen); } }
function flowProdB(Wq, Wr, off, H, HC, cols, Wc, i, acc) {
  for (let cp = 0; cp < HC; cp++) { acc.fill(0); const q0 = cp * H;
    for (let j = 0; j < H; j++) { const w = Wq[q0 + j], base = (off + j) * H; for (let k = 0; k < H; k++) acc[k] += w * Wr[base + k]; }
    const col = cols[cp]; for (let k = 0; k < H; k++) Wc[(i * H + k) * H + col] = -acc[k]; } }

// rc v1 (E425): default noise drawn on the GPU — counter-based PCG hash of (seed, f · 192 + c) → Box-Muller; mirrored
// bit for bit in JS by gaussPcg() below (the test feeds the JS draw through the gated epsZ path and compares).
const PCG = /* wgsl */ `
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn gauss(seed: u32, i: u32) -> f32 {
  let u1 = (f32(pcg(seed ^ pcg(2u * i)) >> 8u) + 0.5) / 16777216.0;
  let u2 = (f32(pcg(seed ^ pcg(2u * i + 1u)) >> 8u) + 0.5) / 16777216.0;
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}`;
const expandWgsl = (rng) => /* wgsl */ `
struct P { T: u32, ${rng ? 'seed' : 'a'}: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read> TOK: array<u32>;
${rng ? '' : '@group(0) @binding(2) var<storage, read> EPS: array<f32>;\n'}@group(0) @binding(${rng ? 2 : 3}) var<storage, read> NS: array<f32>;
@group(0) @binding(${rng ? 3 : 4}) var<storage, read_write> Z: array<f32>;
@group(0) @binding(${rng ? 4 : 5}) var<uniform> prm: P;${rng ? PCG : ''}
@compute @workgroup_size(192)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) c: u32) {
  let f = wg.x; if (f >= prm.T) { return; }
  let r = (${OFF}u + TOK[f]) * 384u;
  Z[(${OFF}u + f) * 192u + c] = S[r + c] + ${rng ? 'gauss(prm.seed, f * 192u + c)' : 'EPS[f * 192u + c]'} * exp(S[r + 192u + c]) * NS[0];
}`;
const EXPAND = expandWgsl(false), EXPAND_RNG = expandWgsl(true);
const pcgJs = (v) => { const s = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0; const w = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0; return ((w >>> 22) ^ w) >>> 0; };
// JS mirror (f64 math; the GPU uses f32 log / cos → equal to ≈ 1e-6 relative, not bitwise)
export function gaussPcg(seed, n, out = new Float32Array(n)) { for (let i = 0; i < n; i++) {
  const u1 = ((pcgJs((seed ^ pcgJs(2 * i)) >>> 0) >>> 8) + 0.5) / 16777216, u2 = ((pcgJs((seed ^ pcgJs(2 * i + 1)) >>> 0) >>> 8) + 0.5) / 16777216;
  out[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(6.283185307179586 * u2); } return out; }

// rc v1 (E430): what this module needs, checked BEFORE any download. WebGPU + an adapter are required; shader-f16 is
// optional (without it the decoder runs from f32 weights, same f32 math); 16 KB workgroup storage and 192 invocations
// per workgroup are the WebGPU defaults. Returns { ok, missing: [..], f16, adapter, info }.
export async function checkSupport() {
  const missing = []; let ad = null;
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, missing: ['WebGPU (navigator.gpu is not available in this browser)'], f16: false, adapter: null };
  try { ad = await navigator.gpu.requestAdapter(); } catch (e) { ad = null; }
  if (!ad) return { ok: false, missing: ['a WebGPU adapter (requestAdapter returned none)'], f16: false, adapter: null };
  if (ad.limits.maxComputeWorkgroupStorageSize < 16384) missing.push('16 KB of workgroup storage');
  if (ad.limits.maxComputeInvocationsPerWorkgroup < 192) missing.push('192 invocations per workgroup');
  const info = ad.info ? { vendor: ad.info.vendor, architecture: ad.info.architecture, description: ad.info.description } : null;
  return { ok: missing.length === 0, missing, f16: ad.features.has('shader-f16'), adapter: ad, info };
}

// E998 timing marks: written only with debug: true (tf_piper.js passes { tinyfused: { debug } }); default off, so
// production pages get no performance entries (review R2 N5).
const marker = (debug) => (debug ? (n) => { try { performance.mark('e998:' + n); } catch (_) { /* no Performance API */ } } : () => {});
async function startOwnedPiperDevice() {
  const s = await checkSupport();
  if (!s.ok) { const e = new Error('tinyfused Piper cannot run here: missing ' + s.missing.join(', ')); e.missing = s.missing; throw e; }
  const ad = s.adapter;
  return { devP: ad.requestDevice({ requiredFeatures: s.f16 ? ['shader-f16'] : [], requiredLimits: { maxComputeWorkgroupStorageSize: ad.limits.maxComputeWorkgroupStorageSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize } }) };
}
const okFetch = (r, what) => { if (!r.ok) throw new Error(`${what}: HTTP ${r.status}`); return r; };
export async function createPiper({ modelUrl, configUrl, device, seed = 1, decF32 = false, modelBuf = null, config = null, devicePromise = null, pack = null, modelLoader = null, debug = false }) {
  if (config && devicePromise && (modelBuf || pack)) return createPiperFrom(config, modelBuf, await devicePromise, seed, decF32, pack, true, modelLoader, marker(debug));
  const owned = !device;
  const devP = owned ? (await startOwnedPiperDevice()).devP : Promise.resolve(device);
  try {
    const [cfg, buf, dev] = await Promise.all([fetch(configUrl).then((r) => okFetch(r, 'voice config').json()), fetch(modelUrl).then((r) => okFetch(r, 'model').arrayBuffer()), devP]);
    return await createPiperFrom(cfg, buf, dev, seed, decF32, null, true, null, marker(debug));
  } catch (e) { if (owned) await devP.then((d) => d.destroy(), () => {}); throw e; }
}
// E1128 (dev): record the packed bytes without a GPU device (no buffers, no pipelines) -> serializePack() input
/** createPiper from in-memory model and config Blobs through object URLs that live only for this call: revoked whether
 *  it resolves or rejects, so a failed setup never pins the ~63 MB model Blob for the page's lifetime. */
export async function createPiperFromBlobs(modelBlob, configBlob, opts = {}) {
  const modelUrl = URL.createObjectURL(modelBlob), configUrl = URL.createObjectURL(configBlob);
  try { return await createPiper({ ...opts, modelUrl, configUrl }); } finally { URL.revokeObjectURL(modelUrl); URL.revokeObjectURL(configUrl); }
}
export async function packOnly(modelBuf, config, hasF16, decF32 = false, { debug = false } = {}) { return createPiperFrom(config, modelBuf, null, 1, decF32, null, hasF16, null, marker(debug)); }
// E1128 (dev): packed-weight cache. Every GPU weight buffer's contents come from a thunk passed to mk(): on a miss the
// thunk runs (the same packing code as before) and its bytes are recorded in order; on a hit the bytes come, in the
// same order, from one cached ArrayBuffer (OPFS, keyed by the gated model sha256 + PACK_VERSION + f16 / decF32), and
// the ONNX graph is never parsed. Same bytes into the same buffers -> identical outputs. dev === null = record only.
export const PACK_VERSION = 'pk2-e1129';   // pk2: header carries meta = { sha, size, lastModified } of the verified model file
export function packKey(sha, hasF16, decF32) { return `${sha.slice(0, 32)}-${PACK_VERSION}-${hasF16 ? 'h' : 'f'}${decF32 ? 'd' : ''}`; }
export function serializePack(rec, meta = null) {   // rec = { items: [TypedArray], extras: { name: TypedArray } } -> ArrayBuffer
  let o = 0; const al = (n) => (n + 15) & ~15;
  const add = (a) => { const e = { o, n: a.byteLength, t: a.constructor.name }; o = al(o + a.byteLength); return e; };
  const items = rec.items.map(add), extras = Object.fromEntries(Object.entries(rec.extras).map(([k, a]) => [k, add(a)]));
  const hdr = new TextEncoder().encode(JSON.stringify({ v: PACK_VERSION, items, extras, total: o, meta })); const H = al(8 + hdr.length);
  const out = new Uint8Array(H + o); new DataView(out.buffer).setUint32(0, 0x31504b54, true); new DataView(out.buffer).setUint32(4, hdr.length, true); out.set(hdr, 8);
  const put = (a, e) => out.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), H + e.o);
  rec.items.forEach((a, i) => put(a, items[i])); Object.entries(rec.extras).forEach(([k, a]) => put(a, extras[k])); return out.buffer;
}
export function parsePack(ab, opts = null) {   // -> { meta, items: [Uint8Array], extras: { name: typed copy } } or null when malformed
  try { const dv = new DataView(ab); if (dv.getUint32(0, true) !== 0x31504b54) return null; const n = dv.getUint32(4, true);
    const h = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 8, n))); const H = (8 + n + 15) & ~15;
    if (h.v !== PACK_VERSION || ab.byteLength !== H + h.total || !validHeaderLayout(h.items, h.extras, h.total)) return null;
    const layout = detectHeaderLayout(h.items, opts);
    if (!layout) return null;
    const T = { Float32Array, Float64Array, Float16Array: globalThis.Float16Array, Uint16Array, Int32Array, Uint32Array };
    const parsed = { meta: h.meta || null, items: h.items.map((e) => new Uint8Array(ab, H + e.o, e.n)),
      extras: Object.fromEntries(Object.entries(h.extras).map(([k, e]) => [k, new T[e.t](ab.slice(H + e.o, H + e.o + e.n))])) };
    Object.defineProperty(parsed, PACK_LAYOUT_KEY, { value: layout, enumerable: false });
    return parsed;
  } catch (_) { return null; }
}
const DEC_CHANS = [256, 128, 64, 32], DEC_SS = [8, 8, 4], DEC_KS = [3, 5, 7], DEC_DLS = [[1, 2], [2, 6], [3, 12]];
const DEC_START = 272, CPOST_BYTES = 7 * 32 * 4, PACK_LAYOUT_KEY = Symbol.for('tinyfused.piper.packLayout');
const F32 = 'Float32Array', f32 = (el) => ({ t: F32, n: el * 4 });
function expectedDdsBlock() {
  const out = [];
  for (let i = 0; i < 3; i++) out.push(f32(C * 3), f32(C), f32(C), f32(C), f32(C * C), f32(C), f32(C), f32(C));
  return out;
}
function expectedPrefixBlock() {
  const out = [];
  for (let l = 0; l < 6; l++) {
    out.push(
      f32(3 * C * C), f32(3 * C), f32(9 * 96), f32(9 * 96), f32(C * C), f32(C), f32(C), f32(C),
      f32(3 * C * 4 * C), f32(4 * C), f32(3 * 4 * C * C), f32(C), f32(C), f32(C),
    );
  }
  out.push(f32(2 * C * C), f32(2 * C), f32(C * C), f32(C), ...expectedDdsBlock(), f32(C * C), f32(C));
  for (let f = 0; f < 3; f++) out.push(f32(C), f32(C), ...expectedDdsBlock(), f32(C * 32), f32(32));
  for (let f = 0; f < 4; f++) {
    out.push(f32(C * C), f32(C));
    for (let i = 0; i < 4; i++) {
      out.push(f32(5 * C * 2 * C), f32(2 * C));
      if (i < 3) out.push(f32(C * C), f32(C));
    }
    out.push(f32(4 * C * C), f32(C));
  }
  out.push(f32(7 * C * 256), f32(256));
  return out;
}
function expectedDecBlock(wt) {
  const t = wt === 'f16' ? 'Float16Array' : F32, bpe = wt === 'f16' ? 2 : 4, out = [];
  for (let st = 0; st < 3; st++) {
    const Ci = DEC_CHANS[st], Co = DEC_CHANS[st + 1], S = DEC_SS[st], b = { t: F32, n: Co * 4 };
    out.push({ t, n: Ci * Co * 2 * S * bpe }, b);
    for (let j = 0; j < 3; j++) { const w = { t, n: Co * Co * DEC_KS[j] * bpe }; out.push(w, b, w, b); }
  }
  return out;
}
const PREFIX_LAYOUT = expectedPrefixBlock();
const DEC_LAYOUTS = { f16: expectedDecBlock('f16'), f32: expectedDecBlock('f32'), both: [...expectedDecBlock('f32'), ...expectedDecBlock('f16')] };
const packLayoutName = (hasF16, decF32) => (!hasF16 ? 'f32' : decF32 ? 'both' : 'f16');
const headerEntryOk = (e, o) => Boolean(e && Number.isInteger(e.o) && Number.isInteger(e.n) && e.n >= 0 && e.o === o);
const validEmbSpec = (e) => Boolean(e && e.t === F32 && Number.isInteger(e.n) && e.n >= C * 4 && e.n % (C * 4) === 0);
const validScaleSpec = (e) => Boolean(e && ((e.t === F32 && e.n === 8) || (e.t === 'Float64Array' && e.n === 16)));
const validExtrasSpecs = (ex) => Boolean(ex && validEmbSpec(ex.embTab) && validScaleSpec(ex.eaM) && validScaleSpec(ex.eaE));
function validHeaderLayout(items, extras, total) {
  if (!Array.isArray(items) || !extras || typeof extras !== 'object' || !Number.isInteger(total)) return false;
  if (!['embTab', 'eaM', 'eaE'].every((k) => Object.hasOwn(extras, k)) || !validExtrasSpecs(extras)) return false;
  let o = 0;
  for (const e of [...items, ...Object.values(extras)]) {
    if (!headerEntryOk(e, o)) return false;
    o = (o + e.n + 15) & ~15;
  }
  return o === total;
}
const packEntryOk = (e, exp, checkType) => Boolean(e && e.n === exp.n && (!checkType || e.t === exp.t));
function matchPackEntries(items, entries, checkType) {
  const need = DEC_START + entries.length + 1;
  if (!Array.isArray(items) || items.length !== need) return false;
  for (let i = 0; i < DEC_START; i++) if (!packEntryOk(items[i], PREFIX_LAYOUT[i], checkType)) return false;
  for (let i = 0; i < entries.length; i++) if (!packEntryOk(items[DEC_START + i], entries[i], checkType)) return false;
  return packEntryOk(items[need - 1], { t: F32, n: CPOST_BYTES }, checkType);
}
function detectHeaderLayout(items, opts) {
  const names = opts ? [packLayoutName(Boolean(opts.f16), Boolean(opts.decF32))] : ['f16', 'f32', 'both'];
  return names.find((k) => matchPackEntries(items, DEC_LAYOUTS[k], true)) || null;
}
function rawPackValidForLayout(items, layout) {
  if (!Array.isArray(items)) return false;
  const entries = DEC_LAYOUTS[layout];
  if (items.length !== DEC_START + entries.length + 1) return false;
  const norm = items.map((x) => (ArrayBuffer.isView(x) ? { n: x.byteLength, t: x.constructor.name } : null));
  return matchPackEntries(norm, entries, !norm.every((e) => e?.t === 'Uint8Array'));
}
function isPackValidForDevice(packIn, hasF16, decF32) {
  if (!packIn || !Array.isArray(packIn.items)) return false;
  const want = packLayoutName(hasF16, decF32);
  if (Object.hasOwn(packIn, PACK_LAYOUT_KEY) && packIn[PACK_LAYOUT_KEY] !== want) return false;
  return rawPackValidForLayout(packIn.items, want);
}
const rawViewSpec = (v) => (ArrayBuffer.isView(v) ? { t: v.constructor.name, n: v.byteLength } : null);
function rawExtrasValid(extras) {
  if (!extras || typeof extras !== 'object') return false;
  return validExtrasSpecs({ embTab: rawViewSpec(extras.embTab), eaM: rawViewSpec(extras.eaM), eaE: rawViewSpec(extras.eaE) });
}
function snapshotValidPack(packIn, hasF16, decF32) {
  if (!isPackValidForDevice(packIn, hasF16, decF32) || !rawExtrasValid(packIn.extras)) return null;
  const { embTab, eaM, eaE } = packIn.extras;
  return { meta: packIn.meta, items: packIn.items.slice(), extras: { embTab: embTab.slice(), eaM: eaM.slice(), eaE: eaE.slice() } };
}
const makeOnce = (f) => { let v, d = false; return () => { if (!d) { v = f(); d = true; } return v; }; };

function makePipeCache(dev) {
  const pipes = new Map(), pending = new Map();
  const desc = (code) => ({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
  const pipe = (code) => pipes.get(code) || pipes.set(code, dev.createComputePipeline(desc(code))).get(code);
  const pipeAsync = (code) => {
    if (pipes.has(code)) return Promise.resolve(pipes.get(code));
    let pr = pending.get(code);
    if (!pr) {
      pr = dev.createComputePipelineAsync(desc(code))
        .then((p) => { pipes.set(code, p); pending.delete(code); return p; }, (e) => { pending.delete(code); throw e; });
      pending.set(code, pr);
    }
    return pr;
  };
  return { pipe, pipeAsync };
}

function packEncWeights(mk, { nd, Wn, Bn, WtN }) {
  const qs = 1 / Math.sqrt(96), enc = [];
  for (let l = 0; l < 6; l++) {
    const p = `/enc_p/encoder/attn_layers.${l}/`, f = `/enc_p/encoder/ffn_layers.${l}/`;
    const QKV = makeOnce(() => {
      const Wqkv = new Float32Array(3 * C * C), bqkv = new Float32Array(3 * C);
      ['q', 'k', 'v'].forEach((x, j) => {
        const n = nd(p + `conv_${x}/Conv`), w = Wn(n), b = Bn(n, C), s = j === 0 ? qs : 1;
        for (let i = 0; i < C * C; i++) Wqkv[j * C * C + i] = w[i] * s;
        for (let i = 0; i < C; i++) bqkv[j * C + i] = b[i] * s;
      });
      return { Wqkv, bqkv };
    });
    const no = () => nd(p + 'conv_o/Conv'), n1 = () => nd(f + 'conv_1/Conv'), n2 = () => nd(f + 'conv_2/Conv'), I = (s) => WtN(`enc_p.encoder.${s}`).data;
    enc.push({
      qkv: mk(() => packConvW(QKV().Wqkv, 3 * C, C, 1)), bqkv: mk(() => QKV().bqkv), ek: mk(() => I(`attn_layers.${l}.emb_rel_k`)), ev: mk(() => I(`attn_layers.${l}.emb_rel_v`)),
      o: mk(() => packConvW(Wn(no()), C, C, 1)), bo: mk(() => Bn(no(), C)), g1: mk(() => I(`norm_layers_1.${l}.gamma`)), b1: mk(() => I(`norm_layers_1.${l}.beta`)),
      f1: mk(() => packConvW(Wn(n1()), 4 * C, C, 3)), bf1: mk(() => Bn(n1(), 4 * C)), f2: mk(() => packConvW(Wn(n2()), C, 4 * C, 3)), bf2: mk(() => Bn(n2(), C)),
      g2: mk(() => I(`norm_layers_2.${l}.gamma`)), b2: mk(() => I(`norm_layers_2.${l}.beta`)),
    });
  }
  const np = () => nd('/enc_p/proj/Conv');
  return { enc, proj: mk(() => packConvW(Wn(np()), 2 * C, C, 1)), bproj: mk(() => Bn(np(), 2 * C)) };
}

function packDdsWeights(mk, { nd, Wn, Bn, WtN }, p) {
  return [0, 1, 2].map((i) => {
    const sep = () => nd(`/dp/${p}convs/convs_sep.${i}/Conv`), pw = () => nd(`/dp/${p}convs/convs_1x1.${i}/Conv`);
    const nm = `dp.${p.replace(/\//g, '.')}convs.norms_`;
    return {
      dw: mk(() => Wn(sep())), bdw: mk(() => Bn(sep(), C)), g1: mk(() => WtN(`${nm}1.${i}.gamma`).data), b1: mk(() => WtN(`${nm}1.${i}.beta`).data),
      pw: mk(() => packConvW(Wn(pw()), C, C, 1)), bpw: mk(() => Bn(pw(), C)), g2: mk(() => WtN(`${nm}2.${i}.gamma`).data), b2: mk(() => WtN(`${nm}2.${i}.beta`).data),
    };
  });
}

function packDpWeights(mk, g) {
  const { nd, Wn, Bn } = g, pre = () => nd('/dp/pre/Conv'), proj = () => nd('/dp/proj/Conv'), isq = 1 / Math.sqrt(C);
  const dp = { pre: mk(() => packConvW(Wn(pre()), C, C, 1)), bpre: mk(() => Bn(pre(), C)), dds: packDdsWeights(mk, g, ''), proj: mk(() => packConvW(Wn(proj()), C, C, 1)), bproj: mk(() => Bn(proj(), C)), flows: [] };
  for (const f of [7, 5, 3]) {
    const fpre = () => nd(`/dp/flows.${f}/pre/Conv`), fproj = () => nd(`/dp/flows.${f}/proj/Conv`);
    const PJ = makeOnce(() => {
      const Wp = Float32Array.from(Wn(fproj())), bp = Float32Array.from(Bn(fproj(), 29)), Wpad = new Float32Array(C * 32);
      for (let r = 0; r < 20; r++) { bp[r] *= isq; for (let c = 0; c < C; c++) Wp[r * C + c] *= isq; }
      for (let r = 0; r < 29; r++) for (let c = 0; c < C; c++) Wpad[c * 32 + r] = Wp[r * C + c];
      return { Wpad, bp };
    });
    dp.flows.push({ pre: mk(() => Wn(fpre())), bpre: mk(() => Bn(fpre(), C)), dds: packDdsWeights(mk, g, `flows.${f}/`), proj: mk(() => PJ().Wpad), bproj: mk(() => Float32Array.from({ length: 32 }, (_, i) => (i < 29 ? PJ().bp[i] : 0))) });
  }
  return dp;
}

function packFlowPostData({ nd, Wn, Bn }, P, phys, H, HC) {
  const Wq = Wn(nd(P + '/post/Conv')), bq = Bn(nd(P + '/post/Conv'), HC);
  const Wc = new Float32Array(4 * H * H), bc = new Float32Array(H), bsum = new Float64Array(H);
  const cols = Int32Array.from({ length: HC }, (_, cp) => phys(HC + cp));
  for (let i = 0; i < 4; i++) {
    const nr = nd(`${P}/enc/res_skip_layers.${i}/Conv`), Wr = Wn(nr), br = Bn(nr, i < 3 ? 2 * H : H), off = i < 3 ? H : 0;
    for (let j = 0; j < H; j++) bsum[j] += br[off + j];
    flowProdB(Wq, Wr, off, H, HC, cols, Wc, i, new Float64Array(H));
  }
  for (let cp = 0; cp < HC; cp++) { let a = bq[cp]; for (let j = 0; j < H; j++) a += Wq[cp * H + j] * bsum[j]; bc[phys(HC + cp)] = -a; }
  return { Wc, bc };
}

function packFlowBlock(mk, g, f, o, perm, H, HC) {
  const { nd, Wn, Bn } = g, phys = (c) => (o ? H - 1 - c : c), P = `/flow/flows.${f}`;
  const PRE = makeOnce(() => {
    const Wp = Wn(nd(P + '/pre/Conv')), bp = Bn(nd(P + '/pre/Conv'), H), Pp = new Float32Array(H * H);
    for (let c = 0; c < HC; c++) for (let co = 0; co < H; co++) Pp[phys(c) * H + co] = Wp[co * HC + c];
    return { Pp, bp };
  });
  const L = { pre: mk(() => PRE().Pp), bpre: mk(() => PRE().bp), inl: [], res: [] };
  for (let i = 0; i < 4; i++) {
    const INL = makeOnce(() => {
      const ni = nd(`${P}/enc/in_layers.${i}/Conv`), Wi = Wn(ni), bi = Bn(ni, 2 * H);
      const Wpm = new Float32Array(2 * H * H * 5), bpm = Float32Array.from({ length: 2 * H }, (_, nc) => bi[perm[nc]]);
      permRowsB(Wi, perm, H * 5, 2 * H, Wpm);
      return { pk: packConvW(Wpm, 2 * H, H, 5), bpm };
    });
    L.inl.push({ w: mk(() => INL().pk), b: mk(() => INL().bpm) });
    if (i < 3) { const nr = () => nd(`${P}/enc/res_skip_layers.${i}/Conv`); L.res.push({ w: mk(() => packConvW(Wn(nr()).subarray(0, H * H), H, H, 1)), b: mk(() => Bn(nr(), 2 * H).subarray(0, H)) }); }
  }
  const POST = makeOnce(() => packFlowPostData(g, P, phys, H, HC));
  L.post = mk(() => POST().Wc); L.bpost = mk(() => POST().bc);
  return L;
}

function packFlowWeights(mk, g) {
  const H = C, HC = 96, perm = new Int32Array(2 * H), flow = [];
  for (let n = 0; n < 6; n++) for (let j = 0; j < 32; j++) { perm[n * 64 + j] = 32 * n + j; perm[n * 64 + 32 + j] = H + 32 * n + j; }
  let o = 0;
  for (const f of [6, 4, 2, 0]) { o ^= 1; flow.push(packFlowBlock(mk, g, f, o, perm, H, HC)); }
  return flow;
}

function packDecoderStages(mk, { nd, Wn, Bn }, wt) {
  return [0, 1, 2].map((st) => {
    const Ci = DEC_CHANS[st], Co = DEC_CHANS[st + 1], un = () => nd(`/dec/ups.${st}/ConvTranspose`);
    const ups = mk(() => packUpsW(Wn(un()), Ci, Co, DEC_SS[st], wt)), bups = mk(() => Bn(un(), Co));
    const rb = [0, 1, 2].map((j) => {
      const rbP = `/dec/resblocks.${st * 3 + j}`, c0 = () => nd(rbP + '/convs.0/Conv'), c1 = () => nd(rbP + '/convs.1/Conv');
      return { w0: mk(() => packConvW(Wn(c0()), Co, Co, DEC_KS[j], wt)), b0: mk(() => Bn(c0(), Co)), w1: mk(() => packConvW(Wn(c1()), Co, Co, DEC_KS[j], wt)), b1: mk(() => Bn(c1(), Co)) };
    });
    return { ups, bups, rb };
  });
}

const decStageParams = (dm, st) => {
  const Co = DEC_CHANS[st + 1], Sx = DEC_SS[st];
  return { Co, Sx, TNW: Co >= 64 ? 64 : 32, wt: dm === 'f32' ? 'f32' : 'f16', math: dm.startsWith('h16') ? 'h16' : 'f32', flush: dm === 'h16f8' ? 8 : 32 };
};

function addDecPrewarmShaders(uniq, addC, upsM, dec) {
  const decs = Array.isArray(dec) ? dec : [dec, dec, dec];
  for (let st = 0; st < 3; st++) {
    const { Co, Sx, TNW, wt, math, flush } = decStageParams(decs[st], st);
    uniq.add(upsM({ CIN: DEC_CHANS[st], COUT: Co, S: Sx, PT: Sx / 2, pre: 0.1, TNW, wt }, true).code);
    for (let j = 0; j < 3; j++) {
      const base = { CIN: Co, COUT: Co, KS: DEC_KS[j], pre: 0.1, TNW, wt, math, flush };
      addC({ ...base, D: DEC_DLS[j][0], nres: 1 });
      addC({ ...base, D: DEC_DLS[j][1], ...(j === 2 ? { scale: 1 / 3 } : {}), nres: j === 2 ? 3 : 1 });
    }
  }
}

function buildPrewarmShaders(codes, convM, upsM, { encTile, flowTile, gateKs, dec }) {
  const uniq = new Set([codes.attn, codes.ln, codes.lnRes, ...codes.dw, codes.dur, codes.post, codes.expand, codes.expandRng, ...codes.fpre, ...codes.spl]);
  const addC = (o) => uniq.add(convM(o, true).code);
  for (const s of [
    { CIN: C, COUT: 3 * C, KS: 1, ...encTile, nres: 0 }, { CIN: C, COUT: C, KS: 1, ...encTile, nres: 1 },
    { CIN: C, COUT: 4 * C, KS: 3, post: (v) => `max(${v}, vec4f(0.0))`, ...encTile, nres: 0 },
    { CIN: 4 * C, COUT: C, KS: 3, ...encTile, nres: 1 }, { CIN: C, COUT: 2 * C, KS: 1, ...encTile, nres: 0 },
    { CIN: C, COUT: C, KS: 1, ...encTile, nres: 0 }, { CIN: C, COUT: 32, KS: 1, TNW: 32, ...encTile, nres: 0 },
    { CIN: C, COUT: C, KS: 1, ...flowTile, nres: 0 }, { CIN: 4 * C, COUT: C, KS: 1, ...flowTile, nres: 1 },
    { CIN: C, COUT: 256, KS: 7, nres: 0 },
  ]) addC(s);
  for (let i = 0; i < 4; i++) addC({ CIN: C, COUT: 2 * C, KS: 5, gate: true, ys: C, yo: i * (C / 4), ksplit: gateKs, ...flowTile, nres: 0 });
  for (let i = 0; i < 3; i++) addC({ CIN: C, COUT: C, KS: 1, xs: C, xo: i * (C / 4), ...flowTile, nres: 1 });
  addDecPrewarmShaders(uniq, addC, upsM, dec);
  return uniq;
}

const bucketSize = (s, on) => { if (!on || s <= 4096) return s; const q = 2 ** (Math.floor(Math.log2(s)) - 3); return Math.ceil(s / q) * q; };
function checkStorageLimit(dev, U, size, usage) {
  if (!((usage & U.STORAGE) && size > dev.limits.maxStorageBufferBindingSize)) return;
  const e = new Error(`input too long for this GPU: needs a ${(size / 1048576).toFixed(0)} MB buffer, the adapter allows ${(dev.limits.maxStorageBufferBindingSize / 1048576).toFixed(0)} MB; split the text into shorter sentences`);
  e.missing = ['storage buffer binding size']; throw e;
}

class SynthArena {
  constructor(dev, U, pool, opts) {
    Object.assign(this, { dev, U, pool, opts, tmp: [], clears: [], kept: [], pi: 0, hit: false, cur: null, steps: [], region: 'enc', lbl: null, si: 0, tileOv: {} });
    this.bgc = opts.planCache && opts.reuse ? (pool.bgc || (pool.bgc = [])) : null;
  }
  get(rawSize, usage) {
    const size = bucketSize(rawSize, this.opts.bucketing); this.hit = false; this.cur = null; checkStorageLimit(this.dev, this.U, size, usage);
    if (!this.opts.reuse) { const b = this.dev.createBuffer({ size, usage }); this.tmp.push(b); return b; }
    const i = this.pi++, e = this.pool[i];
    if (e && e.usage === usage && (this.opts.grow ? e.size >= size : e.size === size)) { this.hit = true; this.cur = e; return e.buf; }
    if (e) e.buf.destroy();
    const buf = this.dev.createBuffer({ size, usage }); this.cur = this.pool[i] = { size, usage, buf, dirty: 0 }; return buf;
  }
  up(data) { const b = this.get(Math.max(16, data.byteLength), this.U.STORAGE | this.U.COPY_DST); this.dev.queue.writeBuffer(b, 0, data); return b; }
  uni(v) { const b = this.get(16, this.U.UNIFORM | this.U.COPY_DST); this.dev.queue.writeBuffer(b, 0, Uint32Array.from([v, 0, 0, 0])); return b; }
  act(rowsT, Ch) {
    const need = rowsFor(rowsT) * Ch * 4, b = this.get(need, this.U.STORAGE | this.U.COPY_DST | this.U.COPY_SRC);
    if (this.hit && this.opts.clearTail) {
      const o = (OFF + rowsT) * Ch * 4, end = this.opts.grow ? Math.min(b.size, Math.max(this.cur.dirty, need)) : b.size;
      if (end > o) this.clears.push([b, o, end - o]);
    }
    if (this.cur) this.cur.dirty = need;
    return b;
  }
  _bg(p, bufs) {
    const i = this.si++, c = this.bgc && this.bgc[i];
    if (c && c.p === p && c.bufs.length === bufs.length && c.bufs.every((b, j) => b === bufs[j])) return c.bg;
    const bg = bindGroup(this.dev, 'Piper', { layout: p.getBindGroupLayout(0), entries: bufs.map((b, j) => ({ binding: j, resource: { buffer: b } })) });
    if (this.bgc) this.bgc[i] = { p, bufs, bg }; return bg;
  }
  step(code, bufs, n) {
    const p = this.opts.pipe(code), bg = this._bg(p, bufs);
    this.steps.push({ p, bg, n, label: this.opts.profile ? this.region + ':' + (this.lbl || this.opts.codeName.get(code) || 'other') : '' }); this.lbl = null;
  }
  cv(opt, X, Wb, Bb, Y, Rs, uT, rowsT) {
    const k = this.opts.convM({ ...opt, ...this.tileOv, nres: Rs.length }, this.opts.planCache);
    this.lbl = `conv${opt.CIN}x${opt.COUT}k${opt.KS}${opt.D > 1 ? 'd' + opt.D : ''}${opt.gate ? 'g' : ''}`;
    this.step(k.code, [X, Wb, Bb, Y, ...Rs, uT], [opt.COUT / k.TNW, Math.ceil(rowsT / k.TMH), 1]);
  }
  run() {
    const e = this.dev.createCommandEncoder();
    for (const [b, o, n] of this.clears) e.clearBuffer(b, o, n);
    this.clears.length = 0;
    const ps = e.beginComputePass();
    for (const s of this.steps) { ps.setPipeline(s.p); ps.setBindGroup(0, s.bg); ps.dispatchWorkgroups(...s.n); }
    ps.end(); if (this.opts.profile) this.kept.push(this.steps); this.steps = []; return e;
  }
  setRegion(r) { this.region = r; }
  setLabel(l) { this.lbl = l; }
  setTileOv(o) { this.tileOv = o; }
  stepCount() { return this.steps.length; }
}

function encodeDdsBlock(A, codes, xin, Ls, uT, T) {
  let xx = xin;
  for (let i = 0; i < 3; i++) {
    const L = Ls[i], a = A.act(T, C), b = A.act(T, C), y = A.act(T, C);
    A.step(codes.dw[i], [xx, L.dw, L.bdw, L.g1, L.b1, a, uT], [T, 1, 1]);
    A.cv({ CIN: C, COUT: C, KS: 1 }, a, L.pw, L.bpw, b, [], uT, T);
    A.step(codes.lnRes, [b, L.g2, L.b2, xx, y, uT], [T, 1, 1]);
    xx = y;
  }
  return xx;
}

function encodeTextEncoder(A, W, codes, embTab, ids, uT, T) {
  const x0 = new Float32Array(rowsFor(T) * C);
  for (let t = 0; t < T; t++) x0.set(embTab.subarray(ids[t] * C, ids[t] * C + C), (OFF + t) * C);
  let x = A.up(x0);
  for (const L of W.enc) {
    const qkv = A.act(T, 3 * C), a = A.act(T, C), y = A.act(T, C), x1 = A.act(T, C), f = A.act(T, 4 * C), y2 = A.act(T, C), x2 = A.act(T, C);
    A.cv({ CIN: C, COUT: 3 * C, KS: 1 }, x, L.qkv, L.bqkv, qkv, [], uT, T);
    A.step(codes.attn, [qkv, qkv, L.ek, L.ev, a, uT], [T, 2, 1]);
    A.cv({ CIN: C, COUT: C, KS: 1 }, a, L.o, L.bo, y, [x], uT, T);
    A.step(codes.ln, [y, L.g1, L.b1, x1, uT], [T, 1, 1]);
    A.cv({ CIN: C, COUT: 4 * C, KS: 3, post: (v) => `max(${v}, vec4f(0.0))` }, x1, L.f1, L.bf1, f, [], uT, T);
    A.cv({ CIN: 4 * C, COUT: C, KS: 3 }, f, L.f2, L.bf2, y2, [x1], uT, T);
    A.step(codes.ln, [y2, L.g2, L.b2, x2, uT], [T, 1, 1]);
    x = x2;
  }
  const stats = A.act(T, 2 * C); A.cv({ CIN: C, COUT: 2 * C, KS: 1 }, x, W.proj, W.bproj, stats, [], uT, T);
  return { x, stats };
}

function encodePhase1(A, W, codes, embTab, eaM, eaE, ids, { T, encTile, epsDp, noiseW, lengthScale }) {
  const U = GPUBufferUsage, uT = A.uni(T); A.setTileOv(encTile);
  const { x, stats } = encodeTextEncoder(A, W, codes, embTab, ids, uT, T);
  A.setRegion('dp');
  const dpre = A.act(T, C); A.cv({ CIN: C, COUT: C, KS: 1 }, x, W.dp.pre, W.dp.bpre, dpre, [], uT, T);
  const gB = A.act(T, C); A.cv({ CIN: C, COUT: C, KS: 1 }, encodeDdsBlock(A, codes, dpre, W.dp.dds, uT, T), W.dp.proj, W.dp.bproj, gB, [], uT, T);
  const zd = new Float32Array(rowsFor(T) * 4);
  if (epsDp && noiseW) for (let t = 0; t < T; t++) { zd[(OFF + t) * 4] = epsDp[t] * noiseW; zd[(OFF + t) * 4 + 1] = epsDp[T + t] * noiseW; }
  const bZ = A.up(zd); let o = 0;
  for (const F of W.dp.flows) {
    o ^= 1; const h0 = A.act(T, C); A.setLabel('flowPre');
    A.step(codes.fpre[o ? 1 : 0], [bZ, F.pre, F.bpre, gB, h0, uT], [T, 1, 1]);
    const pr = A.act(T, 32); A.cv({ CIN: C, COUT: 32, KS: 1, TNW: 32 }, encodeDdsBlock(A, codes, h0, F.dds, uT, T), F.proj, F.bproj, pr, [], uT, T);
    A.setLabel('spline'); A.step(codes.spl[o ? 0 : 1], [pr, bZ, uT], [Math.ceil(T / 64), 1, 1]);
  }
  const bEA = A.up(Float32Array.from([eaM[0], eaM[1], Math.exp(eaE[0]), Math.exp(eaE[1]), lengthScale, 0, 0, 0]));
  const bW = A.get(T * 16, U.STORAGE | U.COPY_SRC);
  A.step(codes.dur, [bZ, bEA, bW, uT], [Math.ceil(T / 64), 1, 1]);
  return { stats, bW, rbW: A.get(T * 16, U.MAP_READ | U.COPY_DST) };
}

function encodeExpandStep(A, dev, codes, stats, tok, zA, uF, { Fr, noiseScale, epsZ, seedZ }) {
  if (epsZ || !noiseScale) {
    A.step(codes.expand, [stats, A.up(tok), A.up(epsZ && noiseScale ? epsZ : new Float32Array(Fr * C)), A.up(Float32Array.from([noiseScale])), zA, uF], [Fr, 1, 1]);
    return;
  }
  const u = A.get(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); dev.queue.writeBuffer(u, 0, Uint32Array.from([Fr, seedZ, 0, 0]));
  A.setLabel('expandRng'); A.step(codes.expandRng, [stats, A.up(tok), A.up(Float32Array.from([noiseScale])), zA, u], [Fr, 1, 1]);
}

function encodeFlowStages(A, W, zA, zB, uF, Fr, flowTile, gateKs) {
  A.setTileOv(flowTile); A.setRegion('flow');
  const xb = [zA, zB], hb = [A.act(Fr, C), A.act(Fr, C)], acts = A.act(Fr, 4 * C); let cur = 0;
  for (const L of W.flow) {
    A.cv({ CIN: C, COUT: C, KS: 1 }, xb[cur], L.pre, L.bpre, hb[0], [], uF, Fr); let hc = 0;
    for (let i = 0; i < 4; i++) {
      A.cv({ CIN: C, COUT: 2 * C, KS: 5, gate: true, ys: C, yo: i * (C / 4), ksplit: gateKs }, hb[hc], L.inl[i].w, L.inl[i].b, acts, [], uF, Fr);
      if (i < 3) { A.cv({ CIN: C, COUT: C, KS: 1, xs: C, xo: i * (C / 4) }, acts, L.res[i].w, L.res[i].b, hb[1 - hc], [hb[hc]], uF, Fr); hc = 1 - hc; }
    }
    A.cv({ CIN: 4 * C, COUT: C, KS: 1 }, acts, L.post, L.bpost, xb[1 - cur], [xb[cur]], uF, Fr); cur = 1 - cur;
  }
  return xb[cur];
}

function encodeDecoderStage(A, W, upsM, X, Tc, st, dm, planCache) {
  const { Co, Sx, TNW, wt, math, flush } = decStageParams(dm, st);
  const S = (dm === 'f32' ? W.dec : W.dec16)[st], Tn = Tc * Sx, uN = A.uni(Tn);
  const bU = A.act(Tn, Co), k = upsM({ CIN: DEC_CHANS[st], COUT: Co, S: Sx, PT: Sx / 2, pre: 0.1, TNW, wt }, planCache);
  A.setLabel('ups' + st); A.step(k.code, [X, S.ups, S.bups, bU, A.uni(Tc)], [Co / k.TNW, Math.ceil((Tc + 1) / 64), Sx]);
  const y1 = A.act(Tn, Co), yA = A.act(Tn, Co), yB = A.act(Tn, Co), out = A.act(Tn, Co), y2 = [yA, yB];
  for (let j = 0; j < 3; j++) {
    const R = S.rb[j], base = { CIN: Co, COUT: Co, KS: DEC_KS[j], pre: 0.1, TNW, wt, math, flush };
    A.cv({ ...base, D: DEC_DLS[j][0] }, bU, R.w0, R.b0, y1, [bU], uN, Tn);
    A.cv({ ...base, D: DEC_DLS[j][1], ...(j === 2 ? { scale: 1 / 3 } : {}) }, y1, R.w1, R.b1, j < 2 ? y2[j] : out, j < 2 ? [y1] : [y1, yA, yB], uN, Tn);
  }
  return { X: out, Tc: Tn };
}

function encodePhase2(A, dev, W, codes, upsM, stats, tok, opts) {
  const { Fr, flowTile, gateKs, decs, planCache } = opts;
  const U = GPUBufferUsage, uF = A.uni(Fr), zA = A.act(Fr, C), zB = A.act(Fr, C);
  encodeExpandStep(A, dev, codes, stats, tok, zA, uF, opts);
  const flowed = encodeFlowStages(A, W, zA, zB, uF, Fr, flowTile, gateKs);
  A.setTileOv({}); A.setRegion('dec');
  const a0 = A.act(Fr, 256); A.cv({ CIN: C, COUT: 256, KS: 7 }, flowed, W.cpre, W.bcpre, a0, [], uF, Fr);
  let X = a0, Tc = Fr;
  for (let st = 0; st < 3; st++) ({ X, Tc } = encodeDecoderStage(A, W, upsM, X, Tc, st, decs[st], planCache));
  const L = Tc, bA = A.get(L * 4, U.STORAGE | U.COPY_SRC);
  A.step(codes.post, [X, W.cpost, bA, A.uni(L)], [Math.ceil(L / 64), 1, 1]);
  return { L, bA, rbA: A.get(L * 4, U.MAP_READ | U.COPY_DST) };
}

function encodeStepsList(dev, ss) {
  const e = dev.createCommandEncoder(), ps = e.beginComputePass();
  for (const s of ss) { ps.setPipeline(s.p); ps.setBindGroup(0, s.bg); ps.dispatchWorkgroups(...s.n); }
  ps.end(); return e;
}
const timeSteps = async (dev, work, ss) => {
  const q = performance.now();
  work.submit(() => [encodeStepsList(dev, ss).finish()]);
  await dev.queue.onSubmittedWorkDone();
  const dt = performance.now() - q;
  await work.valid();
  return dt;
};
async function replayMedian(dev, work, ss) {
  const v = []; for (let r = 0; r < 5; r++) v.push(await timeSteps(dev, work, ss));
  return v.sort((a, b) => a - b)[2];
}
async function replayLeaveOut(dev, work, kept, leaveOut, tm) {
  const full = []; for (const ss of kept) full.push(await replayMedian(dev, work, ss));
  const lo = { full };
  for (const [name, re] of Object.entries(leaveOut)) {
    const w = [];
    for (let ph = 0; ph < kept.length; ph++) {
      const ss = kept[ph].filter((s) => !re.test(s.label));
      w.push(ss.length === kept[ph].length ? full[ph] : await replayMedian(dev, work, ss));
    }
    lo[name] = { without: w, cost: w.map((x, ph) => full[ph] - x), n: kept.map((ss) => ss.filter((s) => re.test(s.label)).length) };
  }
  tm.lo = lo;
}
function encodeStepRepeats(dev, s, R) {
  const e = dev.createCommandEncoder(), ps = e.beginComputePass();
  ps.setPipeline(s.p); ps.setBindGroup(0, s.bg);
  for (let k = 0; k < R; k++) ps.dispatchWorkgroups(...s.n);
  ps.end(); return e;
}
async function replayPerStep(dev, work, kept, R, emptyRT) {
  const steps = kept.map((ss) => ss.map((s) => ({ label: s.label, n: s.n, ms: 0 })));
  for (let ph = 0; ph < kept.length; ph++) for (let i = 0; i < kept[ph].length; i++) {
    const s = kept[ph][i], one = [];
    for (let rep = 0; rep < 2; rep++) {
      const q = performance.now();
      work.submit(() => [encodeStepRepeats(dev, s, R).finish()]);
      await dev.queue.onSubmittedWorkDone();
      const dt = (performance.now() - q - emptyRT) / R;
      await work.valid();
      one.push(dt);
    }
    steps[ph][i].ms = Math.min(...one);
  }
  return steps;
}
async function runProfileReplay(dev, work, kept, timing, tm) {
  const replay = kept.map(() => []);
  for (let r = 0; r < timing.replay; r++) for (let ph = 0; ph < kept.length; ph++) replay[ph].push(await timeSteps(dev, work, kept[ph]));
  const q0 = performance.now();
  work.submit(() => [dev.createCommandEncoder().finish()]);
  await dev.queue.onSubmittedWorkDone();
  const emptyRT = performance.now() - q0;
  await work.valid();
  tm.replay = replay;
  tm.emptyRT = emptyRT;
  if (timing.leaveOut) await replayLeaveOut(dev, work, kept, timing.leaveOut, tm);
  if (timing.perStep) tm.steps = await replayPerStep(dev, work, kept, timing.perStep, emptyRT);
  await work.valid();
}

function buildFrameMap(dur, T) {
  const wc = new Int32Array(T); let Fr = 0;
  for (let t = 0; t < T; t++) { wc[t] = dur[t * 4 + 2]; Fr += wc[t]; }
  Fr = Math.max(Fr, 1);
  const tok = new Uint32Array(Fr);
  for (let t = 0, f = 0; t < T; t++) for (let k = 0; k < wc[t] && f < Fr; k++) tok[f++] = t;
  return { wc, Fr, tok };
}

function makeWeightUploader(dev, U, packIn) {
  let src = packIn && packIn.items ? packIn.items : null;
  const hitP = Boolean(src), rec = { items: [], extras: {} };
  let ci = 0, packDone = false;
  const mk = (th) => {
    const d = packDone ? th() : (hitP ? src[ci++] : (rec.items.push(th()), rec.items.at(-1)));
    if (!dev) return null;
    const b = dev.createBuffer({ size: Math.max(16, d.byteLength), usage: U.STORAGE | U.COPY_DST });
    dev.queue.writeBuffer(b, 0, d); return b;
  };
  return {
    hitP, rec, mk,
    finishPack() {
      const expected = src ? src.length : 0;
      src = null; packIn = null;
      if (hitP && ci !== expected) throw new Error('pack cache: item count mismatch ' + ci + ' / ' + expected);
      packDone = true;
    },
  };
}

function loadPiperWeights(mk, gAcc, gr, packIn, rec, hitP, hasF16, decF32, mark) {
  const W = { ...packEncWeights(mk, gAcc) }; mark('cp_enc');
  const embTab = hitP ? packIn.extras.embTab : (rec.extras.embTab = Float32Array.from(gAcc.WtN('sid').data, (v) => v * Math.sqrt(C)));
  W.dp = packDpWeights(mk, gAcc); mark('cp_dp');
  let eaM, eaE;
  if (hitP) ({ eaM, eaE } = packIn.extras);
  else { const g = gr(); eaM = rec.extras.eaM = g.Wt['dp.flows.0.m'].data; eaE = rec.extras.eaE = g.eaNode ? g.Wt[g.eaExp].data : Float64Array.from(g.Wt[g.EA_FOLD].data, Math.log); }
  W.flow = packFlowWeights(mk, gAcc); mark('cp_flow');
  const preN = () => gAcc.nd('/dec/conv_pre/Conv');
  W.cpre = mk(() => packConvW(gAcc.Wn(preN()), 256, C, 7)); W.bcpre = mk(() => gAcc.Bn(preN(), 256));
  W.dec = !hasF16 || decF32 ? packDecoderStages(mk, gAcc, 'f32') : null;
  W.dec16 = hasF16 ? packDecoderStages(mk, gAcc, 'f16') : null; mark('cp_dec');
  W.cpost = mk(() => { const w = gAcc.Wn(gAcc.nd('/dec/conv_post/Conv')), p = new Float32Array(7 * 32); for (let c = 0; c < 32; c++) for (let k = 0; k < 7; k++) p[k * 32 + c] = w[c * 7 + k]; return p; });
  return { W, embTab, eaM, eaE };
}

function makeMemo(fn, replacer) {
  const memo = new Map();
  return (o, useMemo) => {
    if (!useMemo) return fn(o);
    const key = JSON.stringify(o, replacer);
    return memo.get(key) || memo.set(key, fn(o)).get(key);
  };
}

async function readBackFloats(work, rb, bytes) {
  await work.read(rb);
  try { return new Float32Array(rb.getMappedRange(0, bytes).slice(0)); } finally { rb.unmap(); }
}

async function runSynthPhases(ctx, A, work, ids, opts, { T, epsDp, seedZ, t0, tm }) {
  const { stats, bW, rbW } = encodePhase1(A, ctx.W, ctx.codes, ctx.embTab, ctx.eaM, ctx.eaE, ids, { T, encTile: opts.encTile, epsDp, noiseW: opts.noiseW, lengthScale: opts.lengthScale });
  tm.n1 = A.stepCount(); tm.build1 = performance.now() - t0;
  const e1 = A.run(); e1.copyBufferToBuffer(bW, 0, rbW, 0, T * 16); work.submit(() => [e1.finish()]);
  tm.submit1 = performance.now() - t0;
  const dur = await readBackFloats(work, rbW, T * 16); tm.phase1 = performance.now() - t0;
  const { wc, Fr, tok } = buildFrameMap(dur, T);
  const decs = Array.isArray(opts.dec) ? opts.dec : [opts.dec, opts.dec, opts.dec];
  await ctx.ensureF32Dec(decs);
  const { L, bA, rbA } = encodePhase2(A, ctx.dev, ctx.W, ctx.codes, ctx.upsM, stats, tok, { Fr, noiseScale: opts.noiseScale, epsZ: opts.epsZ, seedZ, flowTile: opts.flowTile, gateKs: opts.gateKs, decs, planCache: opts.planCache });
  tm.n2 = A.stepCount(); tm.build2 = performance.now() - t0;
  const e2 = A.run(); e2.copyBufferToBuffer(bA, 0, rbA, 0, L * 4); work.submit(() => [e2.finish()]);
  tm.submit2 = performance.now() - t0;
  const audio = await readBackFloats(work, rbA, L * 4); tm.total = performance.now() - t0;
  return { audio, wc, Fr };
}

const getSynthPool = (pools, id) => pools.get(id) || pools.set(id, []).get(id);

async function runSynthCall(ctx, ids, opts) {
  if (ctx.prewarmP) await ctx.prewarmP;
  const work = gpuWork(ctx.dev), T = ids.length;
  if (T > MAXT) throw new Error(`at most ${MAXT} ids per call`);
  const sd = (opts.seed ?? ctx.nextSeed()) >>> 0, seedZ = pcgJs(sd ^ 0x5bd1e995);
  const epsDp = !opts.epsDp && opts.noiseW ? gaussPcg(sd, 2 * T) : opts.epsDp;
  const t0 = performance.now(), tm = {}, profile = Boolean(opts.timing?.replay);
  const A = new SynthArena(ctx.dev, ctx.U, getSynthPool(ctx.pools, opts.poolId), { ...opts, pipe: ctx.pipe, convM: ctx.convM, codeName: ctx.codeName, profile });
  try {
    const { audio, wc, Fr } = await runSynthPhases(ctx, A, work, ids, opts, { T, epsDp, seedZ, t0, tm });
    if (profile) await runProfileReplay(ctx.dev, work, A.kept, opts.timing, tm);
    return { audio, durations: wc, frames: Fr, timing: tm, seed: sd, seedZ };
  } finally { for (const b of A.tmp) b.destroy(); }
}

async function runSynthMany(synth, list, opts, onAudio) {
  const out = [], base = opts.seed ?? null;
  const one = (i) => synth(list[i], { ...opts, poolId: i % 2, seed: base === null ? undefined : (base + i) >>> 0 });
  let prev = list.length ? one(0) : null;
  for (let i = 0; i < list.length; i++) {
    const next = i + 1 < list.length ? one(i + 1) : null, r = await prev;
    out.push(r); if (onAudio) onAudio(i, r); prev = next;
  }
  return out;
}

function destroyPool(pool) {
  let n = 0;
  for (const e of pool) if (e && e.buf) { n += e.size; e.buf.destroy(); }
  return n;
}
function releasePools(pools, id) {
  if (id === undefined) { for (const p of pools.values()) destroyPool(p); pools.clear(); return; }
  const p = pools.get(id); if (!p) return 0; pools.delete(id); return destroyPool(p);
}
function makePrewarm(ctx, pipeAsync, hasF16) {
  return ({ encTile = { TMH: 32 }, flowTile = {}, gateKs = 1, dec = hasF16 ? 'w16' : 'f32' } = {}) => {
    const uniq = buildPrewarmShaders(ctx.codes, ctx.convM, ctx.upsM, { encTile, flowTile, gateKs, dec });
    const clear = () => { if (ctx.prewarmP === p) ctx.prewarmP = null; };
    const p = Promise.all([...uniq].map(pipeAsync)).then(() => { clear(); return uniq.size; });
    ctx.prewarmP = p.catch(clear); return p;
  };
}
function makeEnsureF32Dec(W, mk, gAcc, state) {
  return async (decs) => {
    if (W.dec || !decs.includes('f32')) return;
    if (!state.buf && state.modelLoader) state.buf = await state.modelLoader();
    W.dec = packDecoderStages(mk, gAcc, 'f32');
  };
}
function buildCodes() {
  const codes = { attn: attn(), ln: layerNorm(), lnRes: lnGeluRes(), dw: [1, 3, 9].map(dwLnGelu), dur: durations(), post: convPost(), expand: EXPAND, expandRng: EXPAND_RNG, fpre: [flowPre(0), flowPre(1)], spl: [splineInv(0), splineInv(1)] };
  return { codes, codeName: new Map(Object.entries(codes).flatMap(([k, v]) => (Array.isArray(v) ? v.map((c, i) => [c, k + i]) : [[v, k]]))) };
}

function mergeDefined(defaults, opts) {
  const out = { ...defaults };
  if (opts) for (const [k, v] of Object.entries(opts)) if (v !== undefined) out[k] = v;
  return out;
}
async function createPiperFrom(cfg, buf, dev, seed, decF32, packIn = null, hasF16Opt = true, modelLoader = null, mark = marker(false)) {
  mark('cp_files_device');
  const state = { buf, modelLoader, callSeed: seed >>> 0, G: null }, gr = () => (state.G ??= parseG(state.buf, mark));
  const gAcc = { nd: (n) => gr().nd(n), Wn: (n) => gr().Wn(n), Bn: (n, co) => gr().Bn(n, co), WtN: (k) => gr().Wt[k] };
  const U = typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage : null;
  const hasF16 = dev ? dev.features.has('shader-f16') : hasF16Opt;
  let verifiedPack = packIn ? snapshotValidPack(packIn, hasF16, decF32) : null;
  if (packIn && !verifiedPack && !state.buf) {
    if (!state.modelLoader) throw new Error('pack cache: invalid decoder layout');
    state.buf = await state.modelLoader();
  }
  const { hitP, rec, mk, finishPack } = makeWeightUploader(dev, U, verifiedPack);
  const { W, embTab, eaM, eaE } = loadPiperWeights(mk, gAcc, gr, verifiedPack, rec, hitP, hasF16, decF32, mark);
  finishPack();
  packIn = null; verifiedPack = null;
  if (!dev) return rec;
  const { pipe, pipeAsync } = makePipeCache(dev), { codes, codeName } = buildCodes();
  const convM = makeMemo(conv, (_k, v) => (typeof v === 'function' ? String(v) : v)), upsM = makeMemo(ups), pools = new Map();
  const ctx = { dev, U, W, codes, codeName, embTab, eaM, eaE, pipe, convM, upsM, pools, prewarmP: null, nextSeed: () => state.callSeed++, ensureF32Dec: makeEnsureF32Dec(W, mk, gAcc, state) };
  const synthDefaults = { poolId: 0, noiseScale: 0.667, lengthScale: 1, noiseW: 0.8, reuse: true, bucketing: true, clearTail: true, grow: true, encTile: { TMH: 32 }, flowTile: {}, gateKs: 1, planCache: true, dec: hasF16 ? 'w16' : 'f32' };
  const synth = (ids, opts = {}) => runSynthCall(ctx, ids, mergeDefined(synthDefaults, opts));
  return {
    synth, synthMany: (list, opts = {}, onAudio) => runSynthMany(synth, list, opts, onAudio), prewarm: makePrewarm(ctx, pipeAsync, hasF16),
    gaussPcg, config: cfg, device: dev, sampleRate: cfg.audio.sample_rate, packRec: hitP ? null : rec, packHit: hitP,
    release: () => releasePools(pools), releasePool: (id) => releasePools(pools, id),
  };
}
// E1128: the ONNX graph read, done only on a pack-cache miss
function collectWantedInits(g, eaExp) {
  const want = new Set(['sid', 'dp.flows.0.m', eaExp]);
  for (const n of g.nodes) if (/^\/(enc_p|dp|flow|dec)\//.test(n.name) && (n.op === 'Conv' || n.op === 'ConvTranspose')) for (const v of n.in.slice(1)) want.add(v);
  for (const i of g.inits) if (/^(enc_p|dp)\./.test(i.name)) want.add(i.name);
  return [...want];
}
function parseG(buf, mark) {
  const g = listGraph(buf); mark('cp_graph'); const byName = new Map(g.nodes.map((n) => [n.name, n]));
  const nd = (n) => { const x = byName.get(n); if (!x) throw new Error('no node ' + n); return x; };
  const eaNode = byName.get('/dp/flows.0/Exp'), EA_FOLD = '/dp/flows.0/Exp_output_0', eaExp = eaNode ? eaNode.in[0] : EA_FOLD;
  const Wt = readInitializers(buf, collectWantedInits(g, eaExp)); mark('cp_inits');
  return { nd, Wn: (n) => Wt[n.in[1]].data, Bn: (n, co) => (n.in[2] ? Wt[n.in[2]].data : new Float32Array(co)), Wt, eaNode, eaExp, EA_FOLD };
}
