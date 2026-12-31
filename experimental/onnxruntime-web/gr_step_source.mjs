// SPDX-License-Identifier: MIT
// One-token matrix products adapted from Pareto-40 e2e/matvec.mjs.
// The projections use 32-column panels. Each value head is one 64-column panel.
const repeat = (count, fn) => Array.from({ length: count }, (_, i) => fn(i)).join('\n');

function project(name, columns) {
  const lanes = (fn) => repeat(columns / 4, fn);
  return `
  (func (export "${name}") (param $x i32)(param $w i32)(param $y i32)(param $k i32)(param $panels i32)
    (local $i i32)(local $v v128)
    ${lanes(i => `(local $a${i} v128)`)}
    (loop $panel
      (local.set $i (i32.const 0))
      ${lanes(i => `(local.set $a${i} (v128.const i32x4 0 0 0 0))`)}
      (loop $inner
        ${repeat(4, j => `
          (local.set $v (v128.load32_splat offset=${4*j} (i32.add (local.get $x)(local.get $i))))
          ${lanes(i => `(local.set $a${i} (f32x4.relaxed_madd
            (v128.load offset=${16*i + 4*j*columns} (local.get $w))(local.get $v)(local.get $a${i})))`)}`)}
        (local.set $i (i32.add (local.get $i)(i32.const 16)))
        (local.set $w (i32.add (local.get $w)(i32.const ${16*columns})))
        (br_if $inner (i32.lt_u (local.get $i)(i32.shl (local.get $k)(i32.const 2)))))
      ${lanes(i => `(v128.store offset=${16*i} (local.get $y)(local.get $a${i}))`)}
      (local.set $y (i32.add (local.get $y)(i32.const ${4*columns})))
      (br_if $panel (local.tee $panels (i32.sub (local.get $panels)(i32.const 1))))))`;
}

// Dot one 64-channel query with every key. Scaling and mask addition follow in JS.
const keys = `
  (func (export "keys") (param $q i32)(param $k i32)(param $y i32)
    (local $sum v128)(local $rows i32)
    (local.set $rows (i32.const 352))
    (loop $row
      (local.set $sum (v128.const i32x4 0 0 0 0))
      ${repeat(16, i => `(local.set $sum (f32x4.relaxed_madd
        (v128.load offset=${16*i} (local.get $q))
        (v128.load offset=${16*i} (local.get $k))(local.get $sum)))`)}
      (f32.store (local.get $y) (f32.add
        (f32.add (f32x4.extract_lane 0 (local.get $sum))(f32x4.extract_lane 1 (local.get $sum)))
        (f32.add (f32x4.extract_lane 2 (local.get $sum))(f32x4.extract_lane 3 (local.get $sum)))))
      (local.set $k (i32.add (local.get $k)(i32.const 256)))
      (local.set $y (i32.add (local.get $y)(i32.const 4)))
      (br_if $row (local.tee $rows (i32.sub (local.get $rows)(i32.const 1))))))`;

export const stepSource = `(module (memory (export "memory") 1 10240)
  ${project('mv', 32)}
  ${project('values', 64)}
  ${keys})`;
