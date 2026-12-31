// E279: fwd4_wat.js (attention as R5 × C4 GEMM tiles) + fwd3's LayerNorm, PARAMETRISED by the model widths
// SPDX-License-Identifier: MIT
// { H (hidden), DH (head size, multiple of 16), SM (max keys per sequence: 256 or 512 → scratch layout) }.
// The GEMMs are fwd3's (widths come from the job). For H 384 / DH 32 the emitted text must be byte-identical to
// fwd4.forwardWat(pages, fma, shared, SM === 512) (E279 step 1 checks this), so MiniLM / bge-small / e5 are untouched.
// Layout per head unit (scratch slot): KT = Kᵀ d-major [DH][S16], VC = V per key [S][DH], SC = 5 score rows [5][S16],
// SCT = Pᵀ [S][5], INV[5]. VC = DH·SM·4, SC = VC + SM·DH·4, SCT = SC + 5·SM·4, INV = SCT + 20·SM (= fwd4's two layouts).
import { gemm, HSUM, EXP4, EXPZ, GELU4 } from './fwd3_wat.js';
export function layout(DH, SM) { const VC = DH * SM * 4, SC = VC + SM * DH * 4, SCT = SC + 5 * SM * 4, INV = SCT + 20 * SM; return { KT: 0, VC, SC, SCT, INV, slot: Math.ceil((INV + 20) / 4096) * 4096 }; }
function attn(fma, { H, DH, SM }) {
  if (DH % 16) throw new Error('DH must be a multiple of 16');
  const { KT, VC, SC, SCT, INV } = layout(DH, SM);
  const RS = 3 * H * 4, KO = H * 4, NV = DH / 4, VSH = Math.log2(DH * 4), SCALE = 1 / Math.sqrt(DH);
  if (!Number.isInteger(VSH)) throw new Error('DH·4 must be a power of two');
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
   (local.set $hb (i32.add (local.get $qkv) (i32.mul (local.get $h) (i32.const ${DH * 4}))))
   ;; ---- pack Kᵀ (scaled) and V
   (local.set $j (i32.const 0))
   (loop $pk
    (local.set $tp (i32.add (i32.add (local.get $scr) (i32.const ${KT})) (i32.shl (local.get $j) (i32.const 2))))
    (if (i32.lt_u (local.get $j) (local.get $S))
     (then
      (local.set $kp (i32.add (local.get $hb) (i32.add (i32.const ${KO}) (i32.mul (local.get $j) (i32.const ${RS})))))
      ${Array.from({ length: NV }, (_, v) => `(local.set $kv (f32x4.mul (v128.load offset=${v * 16} (local.get $kp)) (f32x4.splat (f32.const ${SCALE}))))
      ${[0, 1, 2, 3].map((l) => `(f32.store (local.get $tp) (f32x4.extract_lane ${l} (local.get $kv))) (local.set $tp (i32.add (local.get $tp) (local.get $ks)))`).join(' ')}`).join('\n      ')}
      (local.set $vp (i32.add (local.get $scr) (i32.add (i32.const ${VC}) (i32.shl (local.get $j) (i32.const ${VSH})))))
      (local.set $kp (i32.add (local.get $kp) (i32.const ${KO})))
      ${Array.from({ length: NV }, (_, v) => `(v128.store offset=${v * 16} (local.get $vp) (v128.load offset=${v * 16} (local.get $kp)))`).join(' ')})
     (else
      (local.set $d (i32.const 0))
      (loop $z (f32.store (local.get $tp) (f32.const 0)) (local.set $tp (i32.add (local.get $tp) (local.get $ks)))
        (local.set $d (i32.add (local.get $d) (i32.const 1))) (br_if $z (i32.lt_u (local.get $d) (i32.const ${DH}))))))
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $pk (i32.lt_u (local.get $j) (local.get $S16))))
   ;; ---- per 5-query group
   (local.set $g (i32.const 0))
   (loop $groups
    (local.set $qp0 (i32.add (local.get $hb) (i32.mul (local.get $g) (i32.const ${5 * RS}))))
    ;; QKᵀ: 16-key blocks
    (local.set $kb (i32.const 0))
    (loop $kblk
     ${zero}
     (local.set $kp (i32.add (i32.add (local.get $scr) (i32.const ${KT})) (i32.shl (local.get $kb) (i32.const 6))))
     (local.set $qp (local.get $qp0)) (local.set $d (i32.const 0))
     (loop $dl
      ${Array.from({ length: C }, (_, c) => `(local.set $w${c} (v128.load offset=${c * 16} (local.get $kp)))`).join(' ')}
      ${Array.from({ length: R }, (_, r) => `(local.set $s (v128.load32_splat offset=${r * RS} (local.get $qp)))
      ${Array.from({ length: C }, (_, c) => `(local.set ${A(r, c)} ${madd(`$w${c}`, '$s', A(r, c))})`).join(' ')}`).join('\n      ')}
      (local.set $kp (i32.add (local.get $kp) (local.get $ks))) (local.set $qp (i32.add (local.get $qp) (i32.const 4)))
      (local.set $d (i32.add (local.get $d) (i32.const 1))) (br_if $dl (i32.lt_u (local.get $d) (i32.const ${DH}))))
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
    ;; P·V: ${DH / 16 === 2 ? 'two halves' : DH / 16 + ' slices'} of d
    (local.set $dh (i32.const 0))
    (loop $halves
     ${zero}
     (local.set $vp (i32.add (local.get $scr) (i32.add (i32.const ${VC}) (i32.shl (local.get $dh) (i32.const 6)))))
     (local.set $pp (i32.add (local.get $scr) (i32.const ${SCT}))) (local.set $j (i32.const 0))
     (loop $jl
      ${Array.from({ length: C }, (_, c) => `(local.set $w${c} (v128.load offset=${c * 16} (local.get $vp)))`).join(' ')}
      ${Array.from({ length: R }, (_, r) => `(local.set $s (v128.load32_splat offset=${r * 4} (local.get $pp)))
      ${Array.from({ length: C }, (_, c) => `(local.set ${A(r, c)} ${madd(`$w${c}`, '$s', A(r, c))})`).join(' ')}`).join('\n      ')}
      (local.set $vp (i32.add (local.get $vp) (i32.const ${DH * 4}))) (local.set $pp (i32.add (local.get $pp) (i32.const 20)))
      (local.set $j (i32.add (local.get $j) (i32.const 1))) (br_if $jl (i32.lt_u (local.get $j) (local.get $S))))
     ;; ctxᵀ group-major: (5g + r, h·${DH} + dh·16 + c·4 + l) at y + g·${5 * H * 4} + h·${DH * 20} + dh·320 + ((c·4 + l)·5 + r)·4
     (local.set $cb (i32.add (i32.add (local.get $y) (i32.mul (local.get $g) (i32.const ${5 * H * 4}))) (i32.add (i32.mul (local.get $h) (i32.const ${DH * 20})) (i32.mul (local.get $dh) (i32.const 320)))))
     ${Array.from({ length: R }, (_, r) => `(local.set $iv (v128.load32_splat offset=${INV + r * 4} (local.get $scr)))
     ${Array.from({ length: C }, (_, c) => `(local.set $v (f32x4.mul (local.get ${A(r, c)}) (local.get $iv))) ${[0, 1, 2, 3].map((l) => `(f32.store offset=${((c * 4 + l) * 5 + r) * 4} (local.get $cb) (f32x4.extract_lane ${l} (local.get $v)))`).join(' ')}`).join('\n     ')}`).join('\n     ')}
     (local.set $dh (i32.add (local.get $dh) (i32.const 1)))
     (br_if $halves (i32.lt_u (local.get $dh) (i32.const ${DH / 16}))))
    (local.set $g (i32.add (local.get $g) (i32.const 1)))
    (br_if $groups (i32.lt_u (local.get $g) (local.get $G))))
   (br $heads))))`);
  return L.join('\n');
}
const GLOB = `(local.set $S (i32.load offset=64 (i32.const 0))) (local.set $Sp (i32.load offset=68 (i32.const 0)))`;
// LayerNorm (fwd3), parametrised by H: row bytes H·4, Hᵀ group stride H·20, mean factor 1/H
function LNp(H) {
  const RB = H * 4, GS = H * 20, INVH = 1 / H;
  return `(func $ln (param $job i32) (param $ctr i32)
  (local $S i32) (local $Sp i32) (local $GR i32) (local $g i32) (local $r i32)
  (local $in i32) (local $y i32) (local $yT i32) (local $gm i32) (local $bt i32) (local $m i32)
  (local $rp i32) (local $end i32) (local $op i32) (local $tp i32) (local $gp i32)
  (local $sum v128) (local $mean v128) (local $d v128) (local $rstd v128) (local $o v128)
  ${GLOB}
  (local.set $GR (i32.div_u (i32.add (local.get $S) (i32.const 4)) (i32.const 5)))
  (local.set $in (i32.load offset=0 (local.get $job))) (local.set $y (i32.load offset=12 (local.get $job)))
  (local.set $gm (i32.load offset=36 (local.get $job)))
  (local.set $bt (i32.load offset=40 (local.get $job))) (local.set $yT (i32.load offset=44 (local.get $job)))
  (block $out (loop $groups
   (local.set $g (i32.atomic.rmw.add (local.get $ctr) (i32.const 1)))
   (br_if $out (i32.ge_u (local.get $g) (local.get $GR)))
   (local.set $r (i32.const 0))
   (block $rdone (loop $rows
    (local.set $m (i32.add (i32.mul (local.get $g) (i32.const 5)) (local.get $r)))
    (br_if $rdone (i32.ge_u (local.get $m) (local.get $S)))
    (local.set $rp (i32.add (local.get $in) (i32.mul (local.get $m) (i32.const ${RB}))))
    (local.set $end (i32.add (local.get $rp) (i32.const ${RB})))
    (local.set $sum (v128.const f32x4 0 0 0 0))
    (loop $a (local.set $sum (f32x4.add (local.get $sum) (v128.load (local.get $rp)))) (local.set $rp (i32.add (local.get $rp) (i32.const 16))) (br_if $a (i32.lt_u (local.get $rp) (local.get $end))))
    (local.set $mean (f32x4.splat (f32.mul (call $hsum (local.get $sum)) (f32.const ${INVH}))))
    (local.set $rp (i32.sub (local.get $end) (i32.const ${RB}))) (local.set $sum (v128.const f32x4 0 0 0 0))
    (loop $b (local.set $d (f32x4.sub (v128.load (local.get $rp)) (local.get $mean))) (local.set $sum (f32x4.add (local.get $sum) (f32x4.mul (local.get $d) (local.get $d))))
      (local.set $rp (i32.add (local.get $rp) (i32.const 16))) (br_if $b (i32.lt_u (local.get $rp) (local.get $end))))
    (local.set $rstd (f32x4.splat (f32.div (f32.const 1) (f32.sqrt (f32.add (f32.mul (call $hsum (local.get $sum)) (f32.const ${INVH})) (f32.const 1e-12))))))
    (local.set $rp (i32.sub (local.get $end) (i32.const ${RB})))
    (local.set $op (i32.add (local.get $y) (i32.mul (local.get $m) (i32.const ${RB}))))
    (local.set $tp (i32.add (i32.add (local.get $yT) (i32.mul (local.get $g) (i32.const ${GS}))) (i32.shl (local.get $r) (i32.const 2))))
    (local.set $gp (i32.const 0))
    (loop $c
      (local.set $o (f32x4.add (f32x4.mul (f32x4.mul (f32x4.sub (v128.load (local.get $rp)) (local.get $mean)) (local.get $rstd)) (v128.load (i32.add (local.get $gm) (local.get $gp)))) (v128.load (i32.add (local.get $bt) (local.get $gp)))))
      (v128.store (local.get $op) (local.get $o))
      ${[0, 1, 2, 3].map((l) => `(f32.store offset=${l * 20} (local.get $tp) (f32x4.extract_lane ${l} (local.get $o)))`).join(' ')}
      (local.set $rp (i32.add (local.get $rp) (i32.const 16))) (local.set $op (i32.add (local.get $op) (i32.const 16)))
      (local.set $gp (i32.add (local.get $gp) (i32.const 16))) (local.set $tp (i32.add (local.get $tp) (i32.const 80)))
      (br_if $c (i32.lt_u (local.get $rp) (local.get $end))))
    (local.set $r (i32.add (local.get $r) (i32.const 1)))
    (br_if $rows (i32.lt_u (local.get $r) (i32.const 5)))))
   (br $groups))))`;
}
export function forwardWatP(pages, fma = true, shared = true, { H = 384, DH = 32, SM = 256 } = {}) {
  return `(module (import "env" "mem" (memory ${pages} ${pages}${shared ? ' shared' : ''}))
${HSUM}
${EXP4}
${EXPZ}
${GELU4}
${gemm('plain', fma)}
${gemm('res', fma)}
${gemm('geluT', fma)}
${attn(fma, { H, DH, SM })}
${LNp(H)}
(func (export "run") (param $job i32) (param $ctr i32) (param $scr i32) (local $t i32)
  (local.set $t (i32.load offset=32 (local.get $job)))
  (if (i32.eq (local.get $t) (i32.const 0)) (then (call $gemm_plain (local.get $job) (local.get $ctr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 1)) (then (call $gemm_res (local.get $job) (local.get $ctr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 2)) (then (call $gemm_geluT (local.get $job) (local.get $ctr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 3)) (then (call $attn (local.get $job) (local.get $ctr) (local.get $scr)) (return)))
  (if (i32.eq (local.get $t) (i32.const 4)) (then (call $ln (local.get $job) (local.get $ctr)) (return))))
)`;
}
