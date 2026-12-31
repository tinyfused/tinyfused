// f16w_s.js — DEV copy of f16w_t.js (frozen in the whisper-base rc; never edit it) with the whisper-small pin added
// (E554, run 80). Same loader, same constant table (q scale 64^-0.5: small has DH 64 = 768 / 12; LN eps f32(1e-5)).
// The E493 fp16-file quirk (±2^-24 stored as ±2^-23) was measured on base only; for small the gate decides (texts of
// the f16 path vs the fp32 path), as E494 did.
// SPDX-License-Identifier: MIT
import { F16, f16Lut as lut } from './onnx_tap.js';
export const PINS = {
  'onnx-community/whisper-base': { rev: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c', enc: 41332612, dec: 104396174 },
  'onnx-community/whisper-base.en': { rev: '51eefc0af78b103839eda9e7e4f4186acc6517fe', enc: 41332612, dec: 104395150 },
  // HF API 11-23 ≈ 11:1x: sha + sizes from the tree listing (encoder_model_fp16.onnx / decoder_model_fp16.onnx)
  'onnx-community/whisper-small': { rev: '36050c46d777d46dc4b5f43f6d90574fc38f8732', enc: 176607756, dec: 307924740 },
};
const EPS = Math.fround(1e-5);
const constFor = (n) => {
  if (typeof n !== 'string') return undefined;
  if (/^(\/model\/decoder)?\/layers\.0\/self_attn_layer_norm\/Constant/.test(n)) return EPS;
  if (/^(\/model\/decoder)?\/layers\.0\/self_attn\/Constant/.test(n)) return 0.125;
  return undefined;
};
export function hookT() { const L = lut(); return { consts: new Proxy({}, { get: (_, n) => constFor(n) }),
  decode(name, u16) { const out = new Float32Array(u16.length); for (let i = 0; i < u16.length; i++) out[i] = L[u16[i]]; return out; } }; }
export async function loadF16T(model, get, { loadEnc, loadDec }) {
  const P = PINS[model]; if (!P) throw new Error('no pinned f16 files for ' + model);
  const R = `https://huggingface.co/${model}/resolve/${P.rev}/`;
  const [e16, d16] = await Promise.all([get(R + 'onnx/encoder_model_fp16.onnx'), get(R + 'onnx/decoder_model_fp16.onnx')]);
  if (e16.byteLength !== P.enc || d16.byteLength !== P.dec) throw new Error(`f16 file sizes ${e16.byteLength} / ${d16.byteLength} differ from the pinned files`);
  let encW, decW;
  F16.hook = hookT(); try { encW = loadEnc(e16); decW = loadDec(d16); } finally { F16.hook = null; }
  return { encW, decW, rev: P.rev, weightsInfo: { weights: 'f16', rev: P.rev, bytes: e16.byteLength + d16.byteLength, patch: 'none (E493b)' } };
}
