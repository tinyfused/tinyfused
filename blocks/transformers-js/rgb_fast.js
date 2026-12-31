// SPDX-License-Identifier: MIT
// rgb_fast.js — exact RGBA -> RGB (alpha dropped) into a new Uint8ClampedArray, the bytes tjs 4.3.2 RawImage.rgb()
// writes for a 4-channel image. Word-wise through Uint32 views (little-endian only; checked at load), 4 pixels -> 3
// words; tail pixels and unaligned inputs byte-wise.
export const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x04030201]).buffer)[0] === 1;
export function rgbaToRgb(src, n) {
  const out = new Uint8ClampedArray(n * 3);
  let p = 0;
  if (LITTLE_ENDIAN && (src.byteOffset & 3) === 0) {
    const q = n >> 2;
    const s = new Uint32Array(src.buffer, src.byteOffset, q * 4);
    const d = new Uint32Array(out.buffer, 0, q * 3);
    for (let i = 0, j = 0, k = 0; i < q; i++, j += 4, k += 3) {
      const p0 = s[j], p1 = s[j + 1], p2 = s[j + 2], p3 = s[j + 3];
      d[k] = (p0 & 0xFFFFFF) | (p1 << 24);
      d[k + 1] = ((p1 >>> 8) & 0xFFFF) | (p2 << 16);
      d[k + 2] = ((p2 >>> 16) & 0xFF) | (p3 << 8);
    }
    p = q * 4;
  }
  for (let i = p * 4, o = p * 3; p < n; p++, i += 4) { out[o++] = src[i]; out[o++] = src[i + 1]; out[o++] = src[i + 2]; }
  return out;
}
