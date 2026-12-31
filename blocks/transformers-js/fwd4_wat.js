// E243: fwd3 (group-major layout) + attention as two GEMM-shaped R5 × C4 tiles:
// SPDX-License-Identifier: MIT
// per head (one unit of work), into this thread's scratch slot:
//   pack  Kᵀ d-major, pre-scaled by 1/√32, keys padded to S16 = ceil(S/16)·16 with zeros:  Kt[d][j] at KT + d·S16·4 + j·4
//         V contiguous per key: Vc[j][0..31] at VC + j·128
//   per 5-query group g: QKᵀ tile (5 rows × 16 keys, inner loop over d, Q splats at constant row offsets r·4608)
//   → Sc rows (SC + r·S16·4); softmax per row (lanes ≥ S = −inf, vector max, expz, sum → INV[r]); p → ScT[j][r]
//   (SCT + j·20 + r·4); P·V tile (5 rows × 16 d, two halves, inner loop over j < S) → ctxᵀ group-major × INV[r].
// Bits differ from fwd3 by design (pre-scaled K, FMA order). Scratch need ≤ 75 796 B; slot = 81 920 B (leader).
import { gemm, LN, HSUM, EXP4, EXPZ, GELU4 } from './fwd3_wat.js';
export const SLOT = 81920;
// big = true (E253, opt-in): scratch for S ≤ 512 — KT 64 KB, VC 64 KB, SC 10 KB, SCT 10 KB, INV; slot 155 648 B.
// big = false (default) emits the E243 text byte for byte.
export const SLOT_BIG = 155648;
const LAYOUT = { false: { KT: 0, VC: 32768, SC: 65536, SCT: 70656, INV: 75776 }, true: { KT: 0, VC: 65536, SC: 131072, SCT: 141312, INV: 151552 } };
function attn(fma, big = false) {
  const { KT, VC, SC, SCT, INV } = LAYOUT[big];
  const R = 5, C = 4, A = (r, c) => `$a${r}_${c}`, accs = [];
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) accs.push(A(r, c));
  const madd = (w, s, a) => fma ? `(f32x4.relaxed_madd (local.get ${w}) (local.get ${s}) (local.get ${a}))` : `(f32x4.add (f32x4.mul (local.get ${w}) (local.get ${s})) (local.get ${a}))`;
  const zero = accs.map((a) => `(local.set ${a} (v128.const f32x4 0 0 0 0))`).join(' ');
  const L = [];
  L.push(`(func $attn (param $job i32) (param $ctr i32) (param $scr i32)
  (local $S i32) (local $Sp i32) (local $S16 i32) (local $ks i32) (local $nb i32) (local $G i32)
  (local $qkv i32) (local $y i32) (local $np i32) (local $h i32) (local $hb i32) (local $g i32) (local $j i32) (local $d i32) (local $kb i32) (local $r i32) (local $dh i32)
  (local $kp i32) (local $tp i32) (local $qp i32) (local $qp0 i32) (local $sp i32) (local $rowp i32) (local $pp i32) (local $vp i32) (local $cb i32) (local $end i32)
  (local $mx f32) (local $kv v128) (local $s v128) (local $e v128) (local $mxv v128) (local $sum v128) (local $iv v128) (local $v v128)
  ${Array.from({ length: C }, (_, c) => `(local $w${c} v128)`).join(' ')} ${accs.map((a) => `(local ${a} v128)`).join(' ')}
  (local.set $S (i32.load offset=64 (i32.const 0))) (local.set $Sp (i32.load offset=68 (i32.const 0)))
  (local.set $S16 (i32.and (i32.add (local.get $S) (i32.const 15)) (i32.const -16)))
  (local.set $ks (i32.shl (local.get $S16) (i32.const 2))) (local.set $nb (i32.shr_u (local.get $S16) (i32.const 4)))
  (local.set $G (i32.div_u (local.get $Sp) (i32.const 5)))
  (local.set $qkv (i32.load offset=0 (local.get $job))) (local.set $y (i32.load offset=12 (local.get $job))) (local.set $np (i32.load offset=24 (local.get $job)))
  (block $out (loop $heads
   (local.set $h (i32.atomic.rmw.add (local.get $ctr) (i32.const 1)))
   (br_if $out (i32.ge_u (local.get $h) (local.get $np)))
   (local.set $hb (i32.add (local.get $qkv) (i32.mul (local.get $h) (i32.const 128))))
   ;; ---- pack Kᵀ (scaled) and V
   (local.set $j (i32.const 0))
   (loop $pk
    (local.set $tp (i32.add (i32.add (local.get $scr) (i32.const ${KT})) (i32.shl (local.get $j) (i32.const 2))))
    (if (i32.lt_u (local.get $j) (local.get $S))
     (then
      (local.set $kp (i32.add (local.get $hb) (i32.add (i32.const 1536) (i32.mul (local.get $j) (i32.const 4608)))))
      ${Array.from({ length: 8 }, (_, v) => `(local.set $kv (f32x4.mul (v128.load offset=${v * 16} (local.get $kp)) (f32x4.splat (f32.const 0.17677669529663687))))
      ${[0, 1, 2, 3].map((l) => `(f32.store (local.get $tp) (f32x4.extract_lane ${l} (local.get $kv))) (local.set $tp (i32.add (local.get $tp) (local.get $ks)))`).join(' ')}`).join('\n      ')}
      (local.set $vp (i32.add (local.get $scr) (i32.add (i32.const ${VC}) (i32.shl (local.get $j) (i32.const 7)))))
      (local.set $kp (i32.add (local.get $kp) (i32.const 1536)))
      ${Array.from({ length: 8 }, (_, v) => `(v128.store offset=${v * 16} (local.get $vp) (v128.load offset=${v * 16} (local.get $kp)))`).join(' ')})
     (else
      (local.set $d (i32.const 0))
      (loop $z (f32.store (local.get $tp) (f32.const 0)) (local.set $tp (i32.add (local.get $tp) (local.get $ks)))
        (local.set $d (i32.add (local.get $d) (i32.const 1))) (br_if $z (i32.lt_u (local.get $d) (i32.const 32))))))
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $pk (i32.lt_u (local.get $j) (local.get $S16))))
   ;; ---- per 5-query group
   (local.set $g (i32.const 0))
   (loop $groups
    (local.set $qp0 (i32.add (local.get $hb) (i32.mul (local.get $g) (i32.const ${5 * 4608}))))
    ;; QKᵀ: 16-key blocks
    (local.set $kb (i32.const 0))
    (loop $kblk
     ${zero}
     (local.set $kp (i32.add (i32.add (local.get $scr) (i32.const ${KT})) (i32.shl (local.get $kb) (i32.const 6))))
     (local.set $qp (local.get $qp0)) (local.set $d (i32.const 0))
     (loop $dl
      ${Array.from({ length: C }, (_, c) => `(local.set $w${c} (v128.load offset=${c * 16} (local.get $kp)))`).join(' ')}
      ${Array.from({ length: R }, (_, r) => `(local.set $s (v128.load32_splat offset=${r * 4608} (local.get $qp)))
      ${Array.from({ length: C }, (_, c) => `(local.set ${A(r, c)} ${madd(`$w${c}`, '$s', A(r, c))})`).join(' ')}`).join('\n      ')}
      (local.set $kp (i32.add (local.get $kp) (local.get $ks))) (local.set $qp (i32.add (local.get $qp) (i32.const 4)))
      (local.set $d (i32.add (local.get $d) (i32.const 1))) (br_if $dl (i32.lt_u (local.get $d) (i32.const 32))))
     (local.set $sp (i32.add (i32.add (local.get $scr) (i32.const ${SC})) (i32.shl (local.get $kb) (i32.const 6))))
     ${Array.from({ length: R }, (_, r) => `${Array.from({ length: C }, (_, c) => `(v128.store offset=${c * 16} (local.get $sp) (local.get ${A(r, c)}))`).join(' ')} (local.set $sp (i32.add (local.get $sp) (local.get $ks)))`).join('\n     ')}
     (local.set $kb (i32.add (local.get $kb) (i32.const 1)))
     (br_if $kblk (i32.lt_u (local.get $kb) (local.get $nb))))
    ;; softmax per row r; p → ScT[j][r]; 1/sum → INV[r]
    (local.set $r (i32.const 0))
    (loop $rows
     (local.set $rowp (i32.add (i32.add (local.get $scr) (i32.const ${SC})) (i32.mul (local.get $r) (local.get $ks))))
     (local.set $j (local.get $S))
     (block $mdone (loop $mask (br_if $mdone (i32.ge_u (local.get $j) (local.get $S16)))
       (f32.store (i32.add (local.get $rowp) (i32.shl (local.get $j) (i32.const 2))) (f32.const -inf))
       (local.set $j (i32.add (local.get $j) (i32.const 1))) (br $mask)))
     (local.set $end (i32.add (local.get $rowp) (local.get $ks)))
     (local.set $mxv (f32x4.splat (f32.const -inf))) (local.set $sp (local.get $rowp))
     (loop $mxl (local.set $mxv (f32x4.max (local.get $mxv) (v128.load (local.get $sp)))) (local.set $sp (i32.add (local.get $sp) (i32.const 16))) (br_if $mxl (i32.lt_u (local.get $sp) (local.get $end))))
     (local.set $mx (f32.max (f32.max (f32x4.extract_lane 0 (local.get $mxv)) (f32x4.extract_lane 1 (local.get $mxv))) (f32.max (f32x4.extract_lane 2 (local.get $mxv)) (f32x4.extract_lane 3 (local.get $mxv)))))
     (local.set $mxv (f32x4.splat (local.get $mx))) (local.set $sum (v128.const f32x4 0 0 0 0)) (local.set $sp (local.get $rowp))
     (loop $exl (local.set $e (call $expz (f32x4.sub (v128.load (local.get $sp)) (local.get $mxv)))) (v128.store (local.get $sp) (local.get $e))
       (local.set $sum (f32x4.add (local.get $sum) (local.get $e))) (local.set $sp (i32.add (local.get $sp) (i32.const 16))) (br_if $exl (i32.lt_u (local.get $sp) (local.get $end))))
     (f32.store (i32.add (i32.add (local.get $scr) (i32.const ${INV})) (i32.shl (local.get $r) (i32.const 2))) (f32.div (f32.const 1) (call $hsum (local.get $sum))))
     (local.set $pp (i32.add (i32.add (local.get $scr) (i32.const ${SCT})) (i32.shl (local.get $r) (i32.const 2)))) (local.set $sp (local.get $rowp)) (local.set $j (i32.const 0))
     (loop $tr (f32.store (local.get $pp) (f32.load (local.get $sp))) (local.set $pp (i32.add (local.get $pp) (i32.const 20))) (local.set $sp (i32.add (local.get $sp) (i32.const 4)))
       (local.set $j (i32.add (local.get $j) (i32.const 1))) (br_if $tr (i32.lt_u (local.get $j) (local.get $S))))
     (local.set $r (i32.add (local.get $r) (i32.const 1)))
     (br_if $rows (i32.lt_u (local.get $r) (i32.const 5))))
    ;; P·V: two halves of d
    (local.set $dh (i32.const 0))
    (loop $halves
     ${zero}
     (local.set $vp (i32.add (local.get $scr) (i32.add (i32.const ${VC}) (i32.shl (local.get $dh) (i32.const 6)))))
     (local.set $pp (i32.add (local.get $scr) (i32.const ${SCT}))) (local.set $j (i32.const 0))
     (loop $jl
      ${Array.from({ length: C }, (_, c) => `(local.set $w${c} (v128.load offset=${c * 16} (local.get $vp)))`).join(' ')}
      ${Array.from({ length: R }, (_, r) => `(local.set $s (v128.load32_splat offset=${r * 4} (local.get $pp)))
      ${Array.from({ length: C }, (_, c) => `(local.set ${A(r, c)} ${madd(`$w${c}`, '$s', A(r, c))})`).join(' ')}`).join('\n      ')}
      (local.set $vp (i32.add (local.get $vp) (i32.const 128))) (local.set $pp (i32.add (local.get $pp) (i32.const 20)))
      (local.set $j (i32.add (local.get $j) (i32.const 1))) (br_if $jl (i32.lt_u (local.get $j) (local.get $S))))
     ;; ctxᵀ group-major: (5g + r, h·32 + dh·16 + c·4 + l) at y + g·7680 + h·640 + dh·320 + ((c·4 + l)·5 + r)·4
     (local.set $cb (i32.add (i32.add (local.get $y) (i32.mul (local.get $g) (i32.const 7680))) (i32.add (i32.mul (local.get $h) (i32.const 640)) (i32.mul (local.get $dh) (i32.const 320)))))
     ${Array.from({ length: R }, (_, r) => `(local.set $iv (v128.load32_splat offset=${INV + r * 4} (local.get $scr)))
     ${Array.from({ length: C }, (_, c) => `(local.set $v (f32x4.mul (local.get ${A(r, c)}) (local.get $iv))) ${[0, 1, 2, 3].map((l) => `(f32.store offset=${((c * 4 + l) * 5 + r) * 4} (local.get $cb) (f32x4.extract_lane ${l} (local.get $v)))`).join(' ')}`).join('\n     ')}`).join('\n     ')}
     (local.set $dh (i32.add (local.get $dh) (i32.const 1)))
     (br_if $halves (i32.lt_u (local.get $dh) (i32.const 2))))
    (local.set $g (i32.add (local.get $g) (i32.const 1)))
    (br_if $groups (i32.lt_u (local.get $g) (local.get $G))))
   (br $heads))))`);
  return L.join('\n');
}
export function forwardWat(pages, fma = true, shared = true, big = false) {
  return `(module (import "env" "mem" (memory ${pages} ${pages}${shared ? ' shared' : ''}))
${HSUM}
${EXP4}
${EXPZ}
${GELU4}
${gemm('plain', fma)}
${gemm('res', fma)}
${gemm('geluT', fma)}
${attn(fma, big)}
${LN}
(func (export "run") (param $job i32) (param $ctr i32) (param $scr i32) (local $t i32)
  (local.set $t (i32.load offset=32 (local.get $job)))
  (if (i32.eq (local.get $t) (i32.const 0)) (then (call $gemm_plain (local.get $job) (local.get $ctr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 1)) (then (call $gemm_res (local.get $job) (local.get $ctr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 2)) (then (call $gemm_geluT (local.get $job) (local.get $ctr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 3)) (then (call $attn (local.get $job) (local.get $ctr) (local.get $scr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 4)) (then (call $ln (local.get $job) (local.get $ctr)) (return))))
)`;
}
