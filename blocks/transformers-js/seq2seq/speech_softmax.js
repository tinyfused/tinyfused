// SPDX-License-Identifier: MIT
// SIMD128 softmax for one padded speech attention row (web/w14/soft).
// The caller masks unused keys and passes a multiple of 16 bytes.
import {
  I32,
  V128,
  get,
  set,
  inc,
  loop,
  i32,
  f32,
  ADD,
  GEU,
  FDIV,
  FADD,
  splat,
  lane,
  vld,
  vst,
  VADD,
  VMUL,
  VSUB,
  vzero,
} from '../webgpu_core/wasm/encoder.mjs';

const row = 0,
  ptr = 1,
  end = 2,
  peak = 3,
  total = 4,
  x = 5,
  bits = 6;
const fmax = 0x97,
  vmax = [0xfd, 0xe9, 1],
  shift = [0xfd, 0xab, 1],
  iadd = [0xfd, 0xae, 1];
const constant = (value) => [...f32(value), ...splat];
const each = (body) => [
  ...get(row),
  ...set(ptr),
  ...loop([...get(ptr), ...get(end), GEU], [...body, ...inc(ptr, 16)]),
];
const value = [...get(ptr), ...vld];
function reduce(local, op) {
  const at = (i) => [...get(local), ...lane(i)];
  return [...at(0), ...at(1), op, ...at(2), ...at(3), op, op];
}

// exp(score / sqrt(headWidth)) via base two. Adding 1.5 * 2^23 rounds to
// integral exponent bits. The polynomial sees only [-1/2,1/2].
function exponential(headWidth) {
  const round = constant(12582912);
  const coefficients = [0.00967603, 0.0555034, 0.2402221, 0.6931472, 1];
  return [
    ...value,
    ...get(peak),
    ...VSUB,
    ...constant(Math.LOG2E / Math.sqrt(headWidth)),
    ...VMUL,
    ...constant(-125),
    ...vmax,
    ...set(x),
    ...get(x),
    ...round,
    ...VADD,
    ...set(bits),
    ...get(x),
    ...get(bits),
    ...round,
    ...VSUB,
    ...VSUB,
    ...set(x),
    ...constant(0.001339887),
    ...coefficients.flatMap((c) => [...get(x), ...VMUL, ...constant(c), ...VADD]),
    ...get(bits),
    ...i32(23),
    ...shift,
    ...constant(1),
    ...iadd,
    ...VMUL,
  ];
}
export function softmax(headWidth) {
  return {
    name: 'softmax',
    type: [[I32, I32], []],
    locals: [
      [1, I32],
      [4, V128],
    ],
    body: [
      ...get(row),
      ...get(ptr), // Byte count on entry, reused as the scan pointer.
      ADD,
      ...set(end),
      ...constant(-Infinity),
      ...set(peak),
      ...each([...get(peak), ...value, ...vmax, ...set(peak)]),
      ...reduce(peak, fmax),
      ...splat,
      ...set(peak),
      ...vzero,
      ...set(total),
      ...each([
        ...exponential(headWidth),
        ...set(x),
        ...get(ptr),
        ...get(x),
        ...vst,
        ...get(total),
        ...get(x),
        ...VADD,
        ...set(total),
      ]),
      ...f32(1),
      ...reduce(total, FADD),
      FDIV,
      ...splat,
      ...set(total),
      ...each([...get(ptr), ...value, ...get(total), ...VMUL, ...vst]),
    ],
  };
}
