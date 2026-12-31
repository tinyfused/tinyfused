// SPDX-License-Identifier: MIT
// SIMD Cook-Toom F(4,k). Each lane holds one channel. A group of four
// outputs uses one dilation phase. The panel layout feeds the shared GEMM.
import { gemm } from './simd_source.mjs';

function transform(output) {
  const name = output ? 'piperOutput' : 'piperInput';
  const interleaved = '(i32.mul (local.get $row) (local.get $width))';
  const packed = '(i32.mul (local.get $q) (local.get $width))';
  const dilated = '(i32.mul (local.get $d) (local.get $width))';
  const plane = '(i32.mul (i32.const 48) (local.get $width))';
  const first = output
    ? '(v128.load (i32.add (local.get $bias) (local.get $channel)))'
    : '(v128.const i32x4 0 0 0 0)';
  const result = output
    ? '(f32x4.add (local.get $sum) (v128.load (i32.add (local.get $residual) (local.get $at))))'
    : '(local.get $sum)';
  return `(func (export "${name}")
   (param $src i32)(param $dst i32)(param $matrix i32)(param $width i32)
   (param $d i32)(param $terms i32)(param $bias i32)(param $residual i32)
   (local $q i32)(local $row i32)(local $channel i32)(local $at i32)
   (local $in i32)(local $coefficient i32)(local $i i32)(local $j i32)(local $sum v128)
   (loop $groups
     (local.set $row (i32.add
        (i32.mul (i32.mul (i32.div_u (local.get $q)(local.get $d))(local.get $d))(i32.const 4))
        (i32.rem_u (local.get $q)(local.get $d))))
     (local.set $channel (i32.const 0))
     (loop $channels
       (local.set $at (i32.add ${output ? interleaved : packed} (local.get $channel)))
       (local.set $coefficient (local.get $matrix))
       (local.set $i (i32.const 0))
       (loop $outputs
         (local.set $in (i32.add (local.get $src)(i32.add ${output ? packed : interleaved} (local.get $channel))))
         (local.set $sum ${first})
         (local.set $j (i32.const 0))
         (loop $dot
           (local.set $sum (f32x4.relaxed_madd (v128.load (local.get $in))
              (v128.load32_splat (local.get $coefficient)) (local.get $sum)))
           (local.set $coefficient (i32.add (local.get $coefficient)(i32.const 4)))
           (local.set $in (i32.add (local.get $in) ${output ? plane : dilated}))
           (br_if $dot (i32.lt_u (local.tee $j (i32.add (local.get $j)(i32.const 1))) (local.get $terms))))
         (v128.store (i32.add (local.get $dst)(local.get $at)) ${result})
         (local.set $at (i32.add (local.get $at) ${output ? dilated : plane}))
         (br_if $outputs (i32.lt_u (local.tee $i (i32.add (local.get $i)(i32.const 1))) ${output ? '(i32.const 4)' : '(local.get $terms)'})))
       (br_if $channels (i32.lt_u (local.tee $channel (i32.add (local.get $channel)(i32.const 16))) (local.get $width))))
     (br_if $groups (i32.lt_u (local.tee $q (i32.add (local.get $q)(i32.const 1))) (i32.const 48)))))`;
}

export const piperSource =
  '(module (memory (export "memory") 1)' +
  gemm(5, 1, true) +
  transform(false) +
  transform(true) +
  ')';
