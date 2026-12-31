// SPDX-License-Identifier: MIT
// Shared ONNX field traversal. raw includes the tag and length for verbatim passthrough.
export function varintAt(data, p) {
  let value = 0,
    shift = 0;
  while (p < data.length) {
    const b = data[p++];
    value += (b & 127) * 2 ** shift;
    if (!(b & 128)) return [value, p];
    shift += 7;
  }
  throw Error('Truncated ONNX integer');
}
export function* fields(data) {
  let p = 0;
  while (p < data.length) {
    const start = p;
    let key,
      value = null;
    [key, p] = varintAt(data, p);
    const id = Math.floor(key / 8),
      wire = key & 7;
    if (wire === 0) [value, p] = varintAt(data, p);
    else if (wire === 2) {
      let length;
      [length, p] = varintAt(data, p);
      value = data.subarray(p, p + length);
      p += length;
    } else if (wire === 1) p += 8;
    else if (wire === 5) p += 4;
    else throw Error('wire ' + wire);
    if (p > data.length) throw Error('Truncated ONNX field');
    yield [id, wire, value, data.subarray(start, p)];
  }
}
