// SPDX-License-Identifier: MIT
// One-token projections.
const repeat = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('\n');

// Stream a 32-output panel with one accumulator per four adjacent outputs.
export const mv = `
(func (export "mv") (param $x i32)(param $w i32)(param $b i32)(param $y i32)(param $n i32)(param $k i32)
  (local $i i32)(local $v v128)
  ${repeat(8, i => `(local $a${i} v128)`)}
  (loop $panel
    (local.set $i (i32.const 0))
    ${repeat(8, i => `(local.set $a${i} (v128.load offset=${16*i} (local.get $b)))`)}
    (loop $inner
      ${repeat(4, j => `
        (local.set $v (v128.load32_splat offset=${4*j} (i32.add (local.get $x)(local.get $i))))
        ${repeat(8, i => `(local.set $a${i} (f32x4.relaxed_madd
          (v128.load offset=${16*i + 128*j} (local.get $w))(local.get $v)(local.get $a${i})))`)}`)}
      (local.set $i (i32.add (local.get $i)(i32.const 16)))
      (local.set $w (i32.add (local.get $w)(i32.const 512)))
      (br_if $inner (i32.lt_u (local.get $i)(i32.shl (local.get $k)(i32.const 2)))))
    ${repeat(8, i => `(v128.store offset=${16*i} (local.get $y)(local.get $a${i}))`)}
    (local.set $b (i32.add (local.get $b)(i32.const 128)))
    (local.set $y (i32.add (local.get $y)(i32.const 128)))
    (br_if $panel (local.tee $n (i32.sub (local.get $n)(i32.const 32))))))`;

// Both V and the second FFN matrix are contiguous by input row. Only the
// FFN applies ReLU. A skipped row advances the weights by its full stride.
function accumulate(bytes) {
  return `
    (local.set $d (local.get $y))
    (loop $cols
      ${repeat(8, i => `
        (v128.store offset=${16*i} (local.get $d)
          (f32x4.relaxed_madd (v128.load offset=${16*i} (local.get $w))
            (local.get $v)(v128.load offset=${16*i} (local.get $d))))`)}
      (local.set $w (i32.add (local.get $w)(i32.const 128)))
      (local.set $d (i32.add (local.get $d)(i32.const 128)))
      (br_if $cols (i32.lt_u (local.get $d)(i32.add (local.get $y)(i32.const ${bytes})))))`;
}

const sparse = `
(func (export "sparse") (param $x i32)(param $w i32)(param $b i32)(param $y i32)
  (local $d i32)(local $v v128)(local $n i32)(local $a f32)
  (memory.copy (local.get $y)(local.get $b)(i32.const 4096))
  (local.set $n (i32.const 4096))
  (loop $row
    (local.set $a (f32.load (local.get $x)))
    (if (f32.gt (local.get $a)(f32.const 0))
      (then (local.set $v (f32x4.splat (local.get $a))) ${accumulate(4096)})
      (else (local.set $w (i32.add (local.get $w)(i32.const 4096)))))
    (local.set $x (i32.add (local.get $x)(i32.const 4)))
    (br_if $row (local.tee $n (i32.sub (local.get $n)(i32.const 1))))))`;

const values = `
(func (export "values") (param $x i32)(param $w i32)(param $y i32)(param $n i32)
  (local $d i32)(local $v v128)
  (memory.fill (local.get $y)(i32.const 0)(i32.const 512))
  (loop $row
    (local.set $v (v128.load32_splat (local.get $x)))
    ${accumulate(512)}
    (local.set $x (i32.add (local.get $x)(i32.const 4)))
    (br_if $row (local.tee $n (i32.sub (local.get $n)(i32.const 1))))))`;

// simd_linear.softmax is unscaled. Apply the full attention scale here.
const keys = `
(func (export "keys") (param $q i32)(param $w i32)(param $y i32)(param $n i32)
  (local $v v128)
  (loop $row
    (local.set $v (v128.const i32x4 0 0 0 0))
    ${repeat(32, i => `(local.set $v (f32x4.relaxed_madd
      (v128.load offset=${16*i} (local.get $q))
      (v128.load offset=${16*i} (local.get $w))(local.get $v)))`)}
    (f32.store (local.get $y) (f32.mul (f32.const ${1 / Math.sqrt(128)}) (f32.add
      (f32.add (f32x4.extract_lane 0 (local.get $v))(f32x4.extract_lane 1 (local.get $v)))
      (f32.add (f32x4.extract_lane 2 (local.get $v))(f32x4.extract_lane 3 (local.get $v))))))
    (local.set $w (i32.add (local.get $w)(i32.const 512)))
    (local.set $y (i32.add (local.get $y)(i32.const 4)))
    (br_if $row (local.tee $n (i32.sub (local.get $n)(i32.const 1))))))`;

export const stepSource = `(module (memory (export "memory") 1 9216)
  ${mv}
  ${sparse}
  ${keys}
  ${values})`;
