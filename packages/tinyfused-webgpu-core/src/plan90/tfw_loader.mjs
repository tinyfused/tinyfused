// SPDX-License-Identifier: MIT
// Zero-dependency `.tfw` + `.tfw.json` binary weight loader shared by Plan-90 WASM & WebGPU engines.

import { createVitRecorder } from './vit_mlp.mjs';

const F16_LUT = new Float32Array(65536);
{
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) << 16;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x03ff;
    if (e === 0) {
      if (m === 0) {
        u32[0] = s;
      } else {
        let mm = m, ee = -14;
        while ((mm & 0x0400) === 0) { mm <<= 1; ee--; }
        mm &= 0x03ff;
        u32[0] = s | ((ee + 127) << 23) | (mm << 13);
      }
    } else if (e === 31) {
      u32[0] = s | 0x7f800000 | (m << 13);
    } else {
      u32[0] = s | ((e + 112) << 23) | (m << 13);
    }
    F16_LUT[h] = f32[0];
  }
}

export function f16ArrayToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = F16_LUT[u16[i]];
  return out;
}

export class TfwWeights {
  /**
   * @param {ArrayBuffer | Uint8Array} rawBytes
   * @param {object} manifest Parsed `.tfw.json` object
   */
  constructor(rawBytes, manifest) {
    const u8 = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
    const total = manifest.total_bytes;
    if (total !== undefined && manifest.total_bytes !== u8.byteLength) {
      throw new RangeError('The .tfw byte length differs from total_bytes in the manifest');
    }
    this.bytes = u8;
    this.buffer = u8.buffer;
    this.byteOffset = u8.byteOffset;
    this.manifest = manifest;
    this.config = manifest.config ?? {};
    this.tensors = manifest.tensors ?? {};
    this.arch = manifest.arch ?? manifest.model_type ?? '';
    this._cache = new Map();
    if (total === 346275840 && new.target !== TfwWeights) rememberVit(this, new.target);
  }

  has(name) {
    return Object.prototype.hasOwnProperty.call(this.tensors, name);
  }

  offset(name) {
    if (!this.has(name)) throw new Error(`Missing tensor in .tfw.json: ${name}`);
    return this.tensors[name];
  }

  #read(Type, name, count, retain = true) {
    if (typeof name !== 'string') throw new TypeError('Expected .tfw tensor name');
    const width = Type.BYTES_PER_ELEMENT;
    const off = this.offset(name);
    if (!Number.isSafeInteger(off) || off < 0 || off % width !== 0) {
      throw new RangeError(`Invalid offset for .tfw tensor ${name}`);
    }
    if (!Number.isSafeInteger(count) || count < 0 || count > (this.bytes.byteLength - off) / width) {
      throw new RangeError(`Invalid size for .tfw tensor ${name}`);
    }
    const key = `${width}:${off}:${count}`;
    if (Type !== Int32Array && this._cache.has(key)) return this._cache.get(key);
    const start = this.byteOffset + off;
    // A Buffer slice can share a larger allocation. Copy only this tensor.
    const values = start % width === 0
      ? new Type(this.buffer, start, count)
      : new Type(new Uint8Array(this.buffer, start, width * count).slice().buffer);
    if (Type === Int32Array) return values;
    const floats = Type === Uint16Array ? f16ArrayToF32(values) : values;
    if (retain) this._cache.set(key, floats);
    return floats;
  }

  /** Read `count` FP16 values decoded to Float32Array (cached). */
  f16(name, count) {
    return this.#read(Uint16Array, name, count);
  }

  /** Reuse an existing expansion or decode for one GPU upload without retaining it. */
  f16Transient(name, count) {
    return this.#read(Uint16Array, name, count, false);
  }

  /** Read `count` FP32 values as a Float32Array view/copy (cached). */
  f32(name, count) {
    return this.#read(Float32Array, name, count);
  }

  /** Read `count` INT32 values as an Int32Array. */
  i32(name, count) {
    return this.#read(Int32Array, name, count);
  }
}

const rememberVit = createVitRecorder(TfwWeights.prototype);
