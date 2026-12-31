// SPDX-License-Identifier: MIT
const rowBytes = 244800 * 4;
const pages = Math.ceil(9 * rowBytes / 65536);
const four = (fn) => Array.from({ length: 4 }, (_, i) => fn(i)).join('\n');

// Interleave either the first or the last two floats from two vectors.
function zip(dst, a, b, high) {
  const lanes = high ? [2, 6, 3, 7] : [0, 4, 1, 5];
  const bytes = lanes.flatMap(i => [4*i, 4*i+1, 4*i+2, 4*i+3]);
  return `(local.set $${dst} (i8x16.shuffle ${bytes.join(' ')} (local.get $${a})(local.get $${b})))`;
}

// Transpose a 4x4 tile between harmonic-major storage and time-major vectors.
// Applying this again after the scan restores the original memory layout.
const transpose = `
  ${zip('t0', 'r0', 'r2', false)}
  ${zip('t1', 'r0', 'r2', true)}
  ${zip('t2', 'r1', 'r3', false)}
  ${zip('t3', 'r1', 'r3', true)}
  ${zip('r0', 't0', 't2', false)}
  ${zip('r1', 't0', 't2', true)}
  ${zip('r2', 't1', 't3', false)}
  ${zip('r3', 't1', 't3', true)}`;

function harmonics(group) {
  const offset = (row) => (4 * group + row) * rowBytes;
  return `
    ${four(i => `(local.set $r${i} (v128.load offset=${offset(i)} (local.get $p)))`)}
    ${transpose}
    ${four(i => `(local.set $r${i} (local.tee $sum${group}
      (f32x4.add (local.get $sum${group}) (local.get $r${i}))))`)}
    ${transpose}
    ${four(i => `(v128.store offset=${offset(i)} (local.get $p)(local.get $r${i}))`)}`;
}

function ninth(i) {
  const offset = 8 * rowBytes + 4 * i;
  return `(f32.store offset=${offset} (local.get $p) (local.tee $last
    (f32.add (local.get $last) (f32.load offset=${offset} (local.get $p)))))`;
}

// Each lane carries one harmonic in strictly increasing sample order.
// The ninth harmonic has a scalar carry. All carries start at +0 on entry.
export const source = `(module
  (memory (export "memory") ${pages} ${pages})
  (func (export "scan")
    (local $p i32) (local $sum0 v128) (local $sum1 v128) (local $last f32)
    ${four(i => `(local $r${i} v128) (local $t${i} v128)`)}
    (loop $tile
      ${harmonics(0)}
      ${harmonics(1)}
      ${four(ninth)}
      (local.set $p (i32.add (local.get $p) (i32.const 16)))
      (br_if $tile (i32.lt_u (local.get $p) (i32.const ${rowBytes}))))))`;
