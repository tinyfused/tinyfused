// SPDX-License-Identifier: MIT
// W12 frame statistics and W11 paired 3-tap convolution for 512 channels.
// Use standard SIMD so other models retain the same browser requirements.
export const waveform = `
(func (export "stats") (param $src i32)(param $buf i32)(param $n i32)
 (local $i i32)(local $x v128)(local $m v128)(local $v v128)
 (memory.fill (local.get $buf)(i32.const 0)(i32.const 4096))
 (local.set $i (i32.const 0))
 (loop $mean
   (local.set $x (v128.load (i32.add (local.get $src)(local.get $i))))
   (local.set $m (v128.load (i32.add (local.get $buf)(i32.and (local.get $i)(i32.const 2047)))))
   (v128.store (i32.add (local.get $buf)(i32.and (local.get $i)(i32.const 2047))) (f32x4.add (local.get $x)(local.get $m)))
   (local.set $i (i32.add (local.get $i)(i32.const 16)))
   (br_if $mean (i32.lt_u (local.get $i)(local.get $n))))
 (local.set $i (i32.const 0))
 (loop $scale
   (v128.store (i32.add (local.get $buf)(local.get $i))
   (f32x4.div (v128.load (i32.add (local.get $buf)(local.get $i)))(f32x4.splat (f32.const 10559))))
   (local.set $i (i32.add (local.get $i)(i32.const 16)))
   (br_if $scale (i32.lt_u (local.get $i)(i32.const 2048))))
 (local.set $i (i32.const 0))
 (loop $var
   (local.set $x (v128.load (i32.add (local.get $src)(local.get $i))))
   (local.set $m (v128.load (i32.add (local.get $buf)(i32.and (local.get $i)(i32.const 2047)))))
   (local.set $v (v128.load offset=2048 (i32.add (local.get $buf)(i32.and (local.get $i)(i32.const 2047)))))
   (local.set $x (f32x4.sub (local.get $x)(local.get $m)))
   (v128.store offset=2048 (i32.add (local.get $buf)(i32.and (local.get $i)(i32.const 2047))) (f32x4.add (f32x4.mul (local.get $x)(local.get $x))(local.get $v)))
   (local.set $i (i32.add (local.get $i)(i32.const 16)))
   (br_if $var (i32.lt_u (local.get $i)(local.get $n)))))
(func (export "affine") (param $src i32)(param $buf i32)(param $n i32)
 (local $i i32)(local $p i32)
 (loop $a
   (local.set $p (i32.add (local.get $buf)(i32.and (local.get $i)(i32.const 2047))))
   (v128.store (local.get $src)
    (f32x4.add (f32x4.mul (v128.load (local.get $src))(v128.load offset=2048 (local.get $p)))(v128.load (local.get $p))))
   (local.set $i (i32.add (local.get $i)(i32.const 16)))
   (local.set $src (i32.add (local.get $src)(i32.const 16)))
   (br_if $a (i32.lt_u (local.get $i)(local.get $n)))))

(func (export "delta") (param $s i32)(param $l i32)(param $r i32)
  (local $v v128)(local $end i32)
  (local.set $end (i32.add (local.get $s)(i32.const 2048)))
  (loop $i
    (local.set $v (v128.load offset=4096 (local.get $s)))
    (v128.store (local.get $l)(f32x4.sub (v128.load (local.get $s))(local.get $v)))
    (v128.store (local.get $r)(f32x4.sub (v128.load offset=8192 (local.get $s))(local.get $v)))
    (v128.store offset=2048 (local.get $l)(v128.load offset=2048 (local.get $s)))
    (v128.store offset=2048 (local.get $r)(v128.load offset=6144 (local.get $s)))
    (local.set $s (i32.add (local.get $s)(i32.const 16)))
    (local.set $l (i32.add (local.get $l)(i32.const 16)))
    (local.set $r (i32.add (local.get $r)(i32.const 16)))
    (br_if $i (i32.lt_u (local.get $s)(local.get $end)))))
(func (export "combine") (param $t i32)(param $s i32)
  (local $v v128)(local $end i32)
  (local.set $end (i32.add (local.get $t)(i32.const 2048)))
  (loop $i
    (local.set $v (v128.load (local.get $s)))
    (v128.store (local.get $t)(f32x4.add (v128.load (local.get $t))(local.get $v)))
    (v128.store offset=2048 (local.get $t)(f32x4.add (v128.load offset=2048 (local.get $t))(local.get $v)))
    (local.set $s (i32.add (local.get $s)(i32.const 16)))
    (local.set $t (i32.add (local.get $t)(i32.const 16)))
    (br_if $i (i32.lt_u (local.get $t)(local.get $end)))))
`;
