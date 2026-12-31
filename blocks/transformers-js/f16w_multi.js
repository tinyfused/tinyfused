// f16w_multi.js — lossless f16 weight files for Whisper tiny MULTILINGUAL (onnx-community/whisper-tiny), E471 / E472.
// SPDX-License-Identifier: MIT
// E471: every fp32 weight is exact in f16 (0 / 37,760,640 values change); the *_fp16.onnx files hold f16(fp32) except
// 100 values where the fp32 weight is ±2^-24 (f16 0x0001 / 0x8001) and the converter stored ±2^-23 (0x0002 / 0x8002),
// as in tiny.en (E191). PATCH lists those positions; applying it makes every decoded value equal to the fp32 file's.
// Constants (q scale, LN eps) come from CONSTS (same graph names and values as tiny.en: 64^-0.5, f32(1e-5)); a missing
// name throws inside the loader and the loader falls back to the fp32 files with weightsInfo.fallback set.
// Weights: openai/whisper-tiny (OpenAI), Apache-2.0 per its model card; ONNX export onnx-community/whisper-tiny.
import { F16, f16Lut as lut } from './onnx_tap.js';
import { loadEncoderWeights } from './enc_gpu.js';
import { loadDecoderWeights } from './dec_gpu.js';
export const MODEL = 'onnx-community/whisper-tiny';
export const REV = 'ff4177021cc41f7db950912b73ea4fdf7d01d8e7';   // read from the HF API 2026-11-22 22:4x (E471)
export const FILES = { enc: { f16: 'onnx/encoder_model_fp16.onnx', bytes: 16519192, f32: 'onnx/encoder_model.onnx' },
  dec: { f16: 'onnx/decoder_model_fp16.onnx', bytes: 59370049, f32: 'onnx/decoder_model.onnx' } };
const EPS = Math.fround(1e-5);
export const CONSTS = {
  enc: { '/layers.0/self_attn/Constant_2_output_0': 0.125, '/layers.0/self_attn_layer_norm/Constant_1_output_0': EPS },
  dec: { '/model/decoder/layers.0/self_attn/Constant_2_output_0': 0.125, '/model/decoder/layers.0/self_attn_layer_norm/Constant_1_output_0': EPS } };
export const PATCH = {
  enc: {"conv2.weight":[28120],"onnx::MatMul_659":[67487,82829],"onnx::MatMul_660":[33286,36278,41812,42008,54413,106603,129403],"onnx::MatMul_680":[423814],"onnx::MatMul_681":[66727],"onnx::MatMul_704":[295141,448958,480438],"onnx::MatMul_706":[77090,98322],"onnx::MatMul_725":[9921,57963],"onnx::MatMul_726":[452108,575676],"onnx::MatMul_728":[76672],"onnx::MatMul_749":[158959,533165],"onnx::MatMul_750":[274158,313634]},
  dec: {"model.decoder.embed_tokens.weight":[100745,459394,1309173,1716262,2011329,2528473,2534633,2720660,2929943,2955125,3780450,3865851,4210377,4285514,4934162,5165199,6040004,6172008,6336452,6904055,6981077,7184706,7876673,8450789,9043942,10170641,10449261,11585673,11672009,11716508,11753602,13044219,14049822,14319885,14407877,15283898,15708206,15790401,15800474,16057148,16526317,17628855,18221786,18784782,18800852,19003458,19497095],"onnx::MatMul_1378":[103554],"onnx::MatMul_1385":[38575,43457],"onnx::MatMul_1399":[73078,73312],"onnx::MatMul_1419":[107625],"onnx::MatMul_1421":[6344,262068,313924,462031],"onnx::MatMul_1422":[44270],"onnx::MatMul_1445":[3990],"onnx::MatMul_1465":[232918],"onnx::MatMul_1466":[68559,96171],"onnx::MatMul_1488":[117557],"onnx::MatMul_1509":[112722],"onnx::MatMul_1510":[56776,487604],"onnx::MatMul_1511":[253369],"onnx::MatMul_1512":[88433],"onnx::MatMul_1535":[91900,107675,147274],"onnx::MatMul_1555":[366953],"onnx::MatMul_1556":[28482,188448]} };
export const PATCH_COUNT = { enc: 26, dec: 74 };
export function makeHook(part) {
  const P = PATCH[part], L = lut(); let applied = 0;
  return { consts: CONSTS[part], decode(name, u16) {
    const idx = P[name];
    if (idx) for (const i of idx) { const h = u16[i]; if (h !== 0x0002 && h !== 0x8002) throw new Error(`f16 patch: ${name}[${i}] = 0x${h.toString(16)}, expected 0x2 / 0x8002 (file changed?)`); u16[i] = h - 1; applied++; }
    const out = new Float32Array(u16.length); for (let i = 0; i < u16.length; i++) out[i] = L[u16[i]]; return out; },
    check() { if (applied !== PATCH_COUNT[part]) throw new Error(`f16 patch ${part}: applied ${applied} of ${PATCH_COUNT[part]}`); } };
}
// opts.weights 'f16' (default) = the fp16 files + PATCH at REV; any guard failure → the fp32 files at REV, with
// weightsInfo.fallback set. 'fp32' = the fp32 files at REV.
export async function loadWhisperMultiWeights(get, opts = {}) {
  const R = `https://huggingface.co/${MODEL}/resolve/${REV}/`;
  const [gcfg, tokJson] = await Promise.all([
    get(R + 'generation_config.json').then((b) => JSON.parse(new TextDecoder().decode(b))),
    get(R + 'tokenizer.json').then((b) => JSON.parse(new TextDecoder().decode(b)))]);
  let encW, decW, weightsInfo = { weights: 'fp32', rev: REV };
  if ((opts.weights || 'f16') === 'f16') {
    try {
      const [e16, d16] = await Promise.all([get(R + FILES.enc.f16), get(R + FILES.dec.f16)]);
      if (e16.byteLength !== FILES.enc.bytes || d16.byteLength !== FILES.dec.bytes) throw new Error(`f16 file sizes ${e16.byteLength} / ${d16.byteLength} differ from the pinned files`);
      let h = makeHook('enc'); F16.hook = h; try { encW = loadEncoderWeights(e16); } finally { F16.hook = null; } h.check();
      h = makeHook('dec'); F16.hook = h; try { decW = loadDecoderWeights(d16); } finally { F16.hook = null; } h.check();
      weightsInfo = { weights: 'f16', rev: REV, bytes: e16.byteLength + d16.byteLength };
    } catch (e) { F16.hook = null; encW = decW = undefined; weightsInfo.fallback = 'f16 weights unusable (' + (e && e.message || e) + '); loaded the fp32 files'; console.warn(weightsInfo.fallback); }
  }
  if (!encW) { const [eb, db] = await Promise.all([get(R + FILES.enc.f32), get(R + FILES.dec.f32)]);
    encW = loadEncoderWeights(eb); decW = loadDecoderWeights(db); weightsInfo.bytes = eb.byteLength + db.byteLength; }
  return { gcfg, tokJson, encW, decW, weightsInfo };
}
