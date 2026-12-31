// f16_weights.js — lossless f16 weight files for Whisper tiny.en (E191).
// SPDX-License-Identifier: MIT
// onnx-community/whisper-tiny.en *_fp16.onnx hold f16(our fp32 values) except 132 values where the fp32 weight is ±2^-24
// (f16 bits 0x0001 / 0x8001) and the converter stored ±2^-23 (0x0002 / 0x8002). PATCH lists those positions; applying it
// makes every decoded value equal to the fp32 file's (E191: 0 / 37,760,256 mismatches). Constants (q scale, LN eps) are
// stored as f16 in those files, so they come from CONSTS (= the fp32 files' values). Weights: openai/whisper-tiny.en
// (OpenAI), Apache-2.0 per its Hugging Face model card; ONNX export onnx-community/whisper-tiny.en (see ATTRIBUTION.md).
export const REV = '794207fec2761281fe63a23a94b7e9f53a4efbc1';   // HF revision of onnx-community/whisper-tiny.en (read 2026-11-21)
export const FILES = { enc: { f16: 'onnx/encoder_model_fp16.onnx', bytes: 16519192, f32: 'onnx/encoder_model.onnx' },
  dec: { f16: 'onnx/decoder_model_fp16.onnx', bytes: 59369281, f32: 'onnx/decoder_model.onnx' } };
const EPS = Math.fround(1e-5);
export const CONSTS = {
  enc: { '/layers.0/self_attn/Constant_2_output_0': 0.125, '/layers.0/self_attn_layer_norm/Constant_1_output_0': EPS },
  dec: { '/model/decoder/layers.0/self_attn/Constant_2_output_0': 0.125, '/model/decoder/layers.0/self_attn_layer_norm/Constant_1_output_0': EPS } };
export const PATCH = {
  enc: {"conv1.weight":[76084],"conv2.weight":[135641,257762],"onnx::MatMul_660":[54565,113326],"onnx::MatMul_667":[52269,52275,84500],"onnx::MatMul_680":[82047,105312,205448,239613],"onnx::MatMul_681":[30719],"onnx::MatMul_683":[79838],"onnx::MatMul_706":[112120,133048],"onnx::MatMul_713":[86891],"onnx::MatMul_726":[62363],"onnx::MatMul_727":[91389],"onnx::MatMul_736":[16684],"onnx::MatMul_749":[585942],"onnx::MatMul_750":[139246,331414]},
  dec: {"model.decoder.embed_tokens.weight":[168643,303026,621940,901424,1020345,1600900,1701728,1796058,2202397,2755360,2876332,3025339,3065150,3872636,3926607,4173719,4665491,4894804,4998366,5025027,5193846,5516234,6054113,6230909,6323071,6325936,6474907,6801459,6841244,7294880,7545665,7567759,7767032,7813711,7932450,8043548,8730037,9113631,9469637,9494566,9524567,9724497,9730812,9983045,10333258,10357115,10519674,10891676,10952512,10976656,11049906,11294969,11808532,12347869,12662453,12761841,12967511,13332537,13340656,13514601,13535290,13567606,13720080,13780117,14190406,14435504,14707221,15081300,15440482,15560790,15620025,15780472,15896543,16173519,16373234,16405932,16431331,16485736,16567811,16818032,16990553,17189657,17796085,17840032,17865058,18419643,18742969,18796793,19861210,19910707],"model.decoder.embed_positions.weight":[45976],"onnx::MatMul_1377":[117350],"onnx::MatMul_1385":[111511],"onnx::MatMul_1398":[115816],"onnx::MatMul_1399":[55111,56223,103918,118278,118440,118623],"onnx::MatMul_1420":[438379],"onnx::MatMul_1423":[44204],"onnx::MatMul_1467":[144589],"onnx::MatMul_1489":[113138],"onnx::MatMul_1490":[140303],"onnx::MatMul_1510":[310367],"onnx::MatMul_1512":[137879],"onnx::MatMul_1556":[228047,283659]} };
export const PATCH_COUNT = { enc: 23, dec: 109 };
// r3 (E212): the ONE weight loader of both modules (whisper_webgpu.js per call, whisper_long.js long-form / many).
// opts.weights 'f16' (the tiny_en wrappers' default) = the fp16 files + PATCH; any guard failure → the fp32 files, with
// weightsInfo.fallback set (and a console warning). The default model is read at the pinned revision REV for BOTH the
// fp16 and the fp32 files; another opts.model is read from main, fp32 only. Hook set → synchronous load → hook cleared,
// with no await in between (F16.hook is a module global).
import { F16, f16Lut as lut } from './onnx_tap.js';
import { loadEncoderWeights } from './enc_gpu.js';
import { loadDecoderWeights } from './dec_gpu.js';
export async function loadWhisperWeights(get, opts = {}) {
  const pinned = !opts.model, model = opts.model || 'onnx-community/whisper-tiny.en';
  const R = `https://huggingface.co/${model}/resolve/${pinned ? REV : 'main'}/`;
  const [gcfg, tokJson] = await Promise.all([
    get(R + 'generation_config.json').then((b) => JSON.parse(new TextDecoder().decode(b))),
    get(R + 'tokenizer.json').then((b) => JSON.parse(new TextDecoder().decode(b)))]);
  let encW, decW, weightsInfo = { weights: 'fp32', rev: pinned ? REV : 'main' };
  if (opts.weights === 'f16' && pinned) {
    try {
      const [e16, d16] = await Promise.all([get(R + FILES.enc.f16), get(R + FILES.dec.f16)]);
      if (e16.byteLength !== FILES.enc.bytes || d16.byteLength !== FILES.dec.bytes) throw new Error(`f16 file sizes ${e16.byteLength} / ${d16.byteLength} differ from the pinned files`);
      let h = makeHook('enc'); F16.hook = h; try { encW = loadEncoderWeights(e16); } finally { F16.hook = null; } h.check();
      h = makeHook('dec'); F16.hook = h; try { decW = loadDecoderWeights(d16); } finally { F16.hook = null; } h.check();
      weightsInfo = { weights: 'f16', rev: REV, bytes: e16.byteLength + d16.byteLength };
    } catch (e) { F16.hook = null; encW = decW = undefined; weightsInfo.fallback = 'f16 weights unusable (' + (e && e.message || e) + '); loaded the fp32 files'; console.warn(weightsInfo.fallback); }
  } else if (opts.weights === 'f16') weightsInfo.fallback = 'f16 weights exist only for the default model; loaded fp32';
  if (!encW) { const [eb, db] = await Promise.all([get(R + FILES.enc.f32), get(R + FILES.dec.f32)]);
    encW = loadEncoderWeights(eb); decW = loadDecoderWeights(db); weightsInfo.bytes = eb.byteLength + db.byteLength; }
  return { gcfg, tokJson, encW, decW, weightsInfo };
}
// the plain message both modules give before any download when WebGPU / shader-f16 is missing
export async function requireWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU is not available in this browser (navigator.gpu is missing); tinyfused Whisper needs WebGPU with shader-f16');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU is present but no GPU adapter was returned; tinyfused Whisper cannot run here');
  if (!adapter.features.has('shader-f16')) throw new Error("this GPU adapter lacks the 'shader-f16' feature that tinyfused Whisper needs");
  return adapter;
}
// Hook for onnx_tap.js: { decode(name, u16) -> Float32Array, consts }. Throws on any unexpected position (re-export guard).
export function makeHook(part) {
  const P = PATCH[part], L = lut(); let applied = 0;
  const hook = { consts: CONSTS[part], decode(name, u16) {
    const idx = P[name];
    if (idx) for (const i of idx) { const h = u16[i]; if (h !== 0x0002 && h !== 0x8002) throw new Error(`f16 patch: ${name}[${i}] = 0x${h.toString(16)}, expected 0x2 / 0x8002 (file changed?)`); u16[i] = h - 1; applied++; }
    const out = new Float32Array(u16.length); for (let i = 0; i < u16.length; i++) out[i] = L[u16[i]]; return out; },
    check() { if (applied !== PATCH_COUNT[part]) throw new Error(`f16 patch ${part}: applied ${applied} of ${PATCH_COUNT[part]}`); } };
  return hook;
}
