// f16w_t.js — the published *_fp16.onnx files for templated Whisper members (E493 / E494).
// SPDX-License-Identifier: MIT
// E493: every fp32 weight of whisper-base / base.en is exact in f16; the fp16 files hold f16(fp32) except where the fp32
// weight is ±2^-24 (stored as ±2^-23 by the converter: base 77 + 179, base.en 336 + 6,618 positions). E493b: genuine
// ±2^-23 weights also exist, so no rule can undo the quirk without position lists. This loader uses the files AS
// PUBLISHED (no patch): those weights read 2^-24 (≈ 6e-8) larger in magnitude than fp32. The gate (E494) decides —
// texts must equal the fp32 path's hashes; if not, this file is not used.
// Graph constants in the fp16 files are f16 → taken from a table by name pattern (q scale 64^-0.5 for DH 64; LN eps
// f32(1e-5)); any other constant name throws (the loader then falls back to the fp32 files).
import { F16 } from './onnx_tap.js';
export const PINS = {
  'onnx-community/whisper-base': { rev: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c', enc: 41332612, dec: 104396174 },
  'onnx-community/whisper-base.en': { rev: '51eefc0af78b103839eda9e7e4f4186acc6517fe', enc: 41332612, dec: 104395150 },
};
const EPS = Math.fround(1e-5);
let LUT = null;
function lut() { if (LUT) return LUT; LUT = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) { const s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const v = e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15); LUT[h] = s ? -v : v; } return LUT; }
const constFor = (n) => {
  if (typeof n !== 'string') return undefined;
  if (/^(\/model\/decoder)?\/layers\.0\/self_attn_layer_norm\/Constant/.test(n)) return EPS;
  if (/^(\/model\/decoder)?\/layers\.0\/self_attn\/Constant/.test(n)) return 0.125;
  return undefined;
};
export function hookT() { const L = lut(); return { consts: new Proxy({}, { get: (_, n) => constFor(n) }),
  decode(name, u16) { const out = new Float32Array(u16.length); for (let i = 0; i < u16.length; i++) out[i] = L[u16[i]]; return out; } }; }
// load(model, get, loaders) → { encW, decW, weightsInfo } or throws (caller falls back to fp32)
export async function loadF16T(model, get, { loadEnc, loadDec }) {
  const P = PINS[model]; if (!P) throw new Error('no pinned f16 files for ' + model);
  const R = `https://huggingface.co/${model}/resolve/${P.rev}/`;
  const [e16, d16] = await Promise.all([get(R + 'onnx/encoder_model_fp16.onnx'), get(R + 'onnx/decoder_model_fp16.onnx')]);
  if (e16.byteLength !== P.enc || d16.byteLength !== P.dec) throw new Error(`f16 file sizes ${e16.byteLength} / ${d16.byteLength} differ from the pinned files`);
  let encW, decW;
  F16.hook = hookT(); try { encW = loadEnc(e16); decW = loadDec(d16); } finally { F16.hook = null; }
  return { encW, decW, rev: P.rev, weightsInfo: { weights: 'f16', rev: P.rev, bytes: e16.byteLength + d16.byteLength, patch: 'none (E493b)' } };
}
