// E242: fwd2_wat.js with a GROUP-MAJOR transposed layout for every GEMM input (Hᵀ, ctxᵀ, Gᵀ): row m = 5g + r of a
// SPDX-License-Identifier: MIT
// K-wide input lives at base + g·K·20 + (k·5 + r)·4, so a panel pass reads 20 contiguous bytes per k whatever S is
// (fwd2: stride Sp·4). Every output element keeps its summation order → outputs must be bitwise = fwd2.
// Also: LayerNorm claims 5-row groups (rows of a group interleave at 4 B in Hᵀ → no cross-thread false sharing).
// Globals as fwd2: i32 S at byte 64, Sp at 68. Group strides: Hᵀ / ctxᵀ 384·20 = 7680 B, Gᵀ 1536·20 = 30720 B.
const f = (x) => `(f32.const ${x})`, sp = (x) => `(f32x4.splat ${f(x)})`;
const GLOB = `(local.set $S (i32.load offset=64 (i32.const 0))) (local.set $Sp (i32.load offset=68 (i32.const 0)))`;
function gemm(kind, fma = true, R = 5, C = 4) {
  const PB = 16 * C, PW = 4 * C;
  if (R !== 5 || PW !== 16) throw new Error('fwd3 layout assumes R = 5, PW = 16');
  const A = (r, j) => `$a${r}_${j}`, accs = [];
  for (let r = 0; r < R; r++) for (let j = 0; j < C; j++) accs.push(A(r, j));
  const L = [`(func $gemm_${kind} (param $job i32) (param $ctr i32)
  (local $S i32) (local $Sp i32) (local $G i32) (local $cp i32)
  (local $xT i32) (local $w i32) (local $b i32) (local $y i32) (local $K i32) (local $N i32) (local $np i32) (local $rd i32)
  (local $p i32) (local $g i32) (local $wp i32) (local $wend i32) (local $xp i32) (local $yp i32) (local $bp i32) (local $ns i32)
  (local $s v128) ${Array.from({ length: C }, (_, j) => `(local $w${j} v128)`).join(' ')}
  ${accs.map((a) => `(local ${a} v128)`).join(' ')}
  ${GLOB} (local.set $G (i32.div_u (local.get $Sp) (i32.const ${R})))
  (local.set $xT (i32.load offset=0 (local.get $job))) (local.set $w (i32.load offset=4 (local.get $job)))
  (local.set $b (i32.load offset=8 (local.get $job))) (local.set $y (i32.load offset=12 (local.get $job)))
  (local.set $K (i32.load offset=16 (local.get $job))) (local.set $N (i32.load offset=20 (local.get $job)))
  (local.set $np (i32.load offset=24 (local.get $job)))
  (local.set $rd (i32.sub (i32.load offset=28 (local.get $job)) (local.get $y)))
  (local.set $ns (i32.shl (local.get $N) (i32.const 2)))
  (block $out (loop $panels
   (local.set $p (i32.atomic.rmw.add (local.get $ctr) (i32.const 1)))
   (br_if $out (i32.ge_u (local.get $p) (local.get $np)))
   (local.set $g (i32.const 0))
   (loop $groups
    (local.set $bp (i32.add (local.get $b) (i32.mul (local.get $p) (i32.const ${PB}))))`];
  for (let r = 0; r < R; r++) for (let j = 0; j < C; j++) L.push(`    (local.set ${A(r, j)} (v128.load offset=${j * 16} align=4 (local.get $bp)))`);
  L.push(`    (local.set $wp (i32.add (local.get $w) (i32.mul (i32.mul (local.get $p) (local.get $K)) (i32.const ${PB}))))
    (local.set $wend (i32.add (local.get $wp) (i32.mul (local.get $K) (i32.const ${PB}))))
    (local.set $xp (i32.add (local.get $xT) (i32.mul (local.get $g) (i32.mul (local.get $K) (i32.const 20)))))
    (loop $kl`);
  for (let j = 0; j < C; j++) L.push(`     (local.set $w${j} (v128.load offset=${j * 16} (local.get $wp)))`);
  for (let r = 0; r < R; r++) {
    L.push(`     (local.set $s (v128.load32_splat offset=${r * 4} (local.get $xp)))`);
    for (let j = 0; j < C; j++) L.push(fma
      ? `     (local.set ${A(r, j)} (f32x4.relaxed_madd (local.get $w${j}) (local.get $s) (local.get ${A(r, j)})))`
      : `     (local.set ${A(r, j)} (f32x4.add (f32x4.mul (local.get $w${j}) (local.get $s)) (local.get ${A(r, j)})))`);
  }
  L.push(`     (local.set $wp (i32.add (local.get $wp) (i32.const ${PB})))
     (local.set $xp (i32.add (local.get $xp) (i32.const 20)))
     (br_if $kl (i32.lt_u (local.get $wp) (local.get $wend))))`);
  if (kind === 'geluT') {
    // Gᵀ group-major (consumer K = N): element (5g + r, n) at y + g·N·20 + (n·5 + r)·4; tile n = p·16 + j·4 + l
    for (const a of accs) L.push(`    (local.set ${a} (call $gelu4 (local.get ${a})))`);
    L.push(`    (local.set $cp (i32.add (local.get $y) (i32.add (i32.mul (local.get $g) (i32.mul (local.get $N) (i32.const 20))) (i32.mul (local.get $p) (i32.const 320)))))`);
    for (let j = 0; j < C; j++) for (let l = 0; l < 4; l++)
      L.push(`    ${Array.from({ length: R }, (_, r) => `(f32.store offset=${((j * 4 + l) * 5 + r) * 4} (local.get $cp) (f32x4.extract_lane ${l} (local.get ${A(r, j)})))`).join(' ')}`);
  } else {
    L.push(`    (local.set $yp (i32.add (i32.add (local.get $y) (i32.mul (i32.mul (local.get $g) (i32.const ${R})) (local.get $ns))) (i32.mul (local.get $p) (i32.const ${PB}))))`);
    for (let r = 0; r < R; r++) {
      for (let j = 0; j < C; j++) L.push(kind === 'res'
        ? `    (v128.store offset=${j * 16} align=4 (local.get $yp) (f32x4.add (local.get ${A(r, j)}) (v128.load offset=${j * 16} align=4 (i32.add (local.get $yp) (local.get $rd)))))`
        : `    (v128.store offset=${j * 16} align=4 (local.get $yp) (local.get ${A(r, j)}))`);
      L.push(`    (local.set $yp (i32.add (local.get $yp) (local.get $ns)))`);
    }
  }
  L.push(`    (local.set $g (i32.add (local.get $g) (i32.const 1)))
    (br_if $groups (i32.lt_u (local.get $g) (local.get $G))))
   (br $panels))))`);
  return L.join('\n');
}
const EXP4 = `(func $exp4 (param $z v128) (result v128) (local $u v128) (local $n v128) (local $f v128) (local $p v128)
  (local.set $u (f32x4.mul (local.get $z) ${sp(1.4426950408889634)}))
  (local.set $n (f32x4.nearest (local.get $u)))
  (local.set $f (f32x4.sub (local.get $u) (local.get $n)))
  (local.set $p ${sp(1.5403530393381606e-4)})
  ${[1.3333558146428443e-3, 9.618129107628477e-3, 5.550410866482158e-2, 0.24022650695910071, 0.6931471805599453, 1.0].map((c) => `(local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $f)) ${sp(c)}))`).join('\n  ')}
  (f32x4.mul (local.get $p) (i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $n)) (i32x4.splat (i32.const 127))) (i32.const 23))))`;
const EXPZ = `(func $expz (param $z v128) (result v128)
  (v128.and (call $exp4 (f32x4.max (local.get $z) ${sp(-87)})) (f32x4.gt (local.get $z) ${sp(-87)})))`;
const GELU4 = `(func $gelu4 (param $v v128) (result v128) (local $x v128) (local $a v128) (local $t v128) (local $p v128) (local $y v128)
  (local.set $x (f32x4.mul (local.get $v) ${sp(0.7071067811865476)}))
  (local.set $a (f32x4.abs (local.get $x)))
  (local.set $t (f32x4.div ${sp(1)} (f32x4.add ${sp(1)} (f32x4.mul ${sp(0.3275911)} (local.get $a)))))
  (local.set $p ${sp(1.061405429)})
  ${[-1.453152027, 1.421413741, -0.284496736, 0.254829592].map((c) => `(local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $t)) ${sp(c)}))`).join('\n  ')}
  (local.set $p (f32x4.mul (local.get $p) (local.get $t)))
  (local.set $y (f32x4.sub ${sp(1)} (f32x4.mul (local.get $p) (call $exp4 (f32x4.neg (f32x4.min (f32x4.mul (local.get $a) (local.get $a)) ${sp(80)}))))))
  (local.set $y (v128.or (local.get $y) (v128.and (local.get $x) (i32x4.splat (i32.const -2147483648)))))
  (f32x4.mul (f32x4.mul ${sp(0.5)} (local.get $v)) (f32x4.add ${sp(1)} (local.get $y))))`;
const HSUM = `(func $hsum (param $v v128) (result f32)
  (f32.add (f32.add (f32x4.extract_lane 0 (local.get $v)) (f32x4.extract_lane 1 (local.get $v))) (f32.add (f32x4.extract_lane 2 (local.get $v)) (f32x4.extract_lane 3 (local.get $v)))))`;
function attn() {
  const q = Array.from({ length: 8 }, (_, k) => `$q${k}`), cc = Array.from({ length: 8 }, (_, k) => `$c${k}`);
  return `(func $attn (param $job i32) (param $ctr i32) (param $scr i32)
  (local $S i32) (local $Sp i32) (local $nv i32) (local $cp i32)
  (local $qkv i32) (local $y i32) (local $np i32) (local $h i32) (local $hb i32) (local $i i32) (local $j i32) (local $qp i32) (local $kp i32) (local $sp i32)
  (local $mx f32) (local $s f32) (local $acc v128) (local $sv v128) (local $mxv v128) (local $sum v128) (local $inv v128) (local $pp v128) (local $v v128)
  ${q.map((x) => `(local ${x} v128)`).join(' ')} ${cc.map((x) => `(local ${x} v128)`).join(' ')}
  ${GLOB}
  (local.set $nv (i32.shr_u (i32.add (local.get $S) (i32.const 3)) (i32.const 2)))
  (local.set $qkv (i32.load offset=0 (local.get $job))) (local.set $y (i32.load offset=12 (local.get $job))) (local.set $np (i32.load offset=24 (local.get $job)))
  (block $out (loop $heads
   (local.set $h (i32.atomic.rmw.add (local.get $ctr) (i32.const 1)))
   (br_if $out (i32.ge_u (local.get $h) (local.get $np)))
   (local.set $hb (i32.add (local.get $qkv) (i32.mul (local.get $h) (i32.const 128))))
   (local.set $i (i32.const 0))
   (loop $rows
    (local.set $qp (i32.add (local.get $hb) (i32.mul (local.get $i) (i32.const 4608))))
    ${q.map((x, k) => `(local.set ${x} (v128.load offset=${k * 16} (local.get $qp)))`).join(' ')}
    (local.set $mx (f32.const -inf)) (local.set $sp (local.get $scr)) (local.set $j (i32.const 0))
    (local.set $kp (i32.add (local.get $hb) (i32.const 1536)))
    (loop $cols
     (local.set $acc (f32x4.mul (local.get $q0) (v128.load offset=0 (local.get $kp))))
     ${q.slice(1).map((x, k) => `(local.set $acc (f32x4.add (local.get $acc) (f32x4.mul (local.get ${x}) (v128.load offset=${(k + 1) * 16} (local.get $kp)))))`).join('\n     ')}
     (local.set $s (f32.mul (call $hsum (local.get $acc)) (f32.const 0.17677669529663687)))
     (f32.store (local.get $sp) (local.get $s))
     (local.set $mx (f32.max (local.get $mx) (local.get $s)))
     (local.set $sp (i32.add (local.get $sp) (i32.const 4)))
     (local.set $kp (i32.add (local.get $kp) (i32.const 4608)))
     (local.set $j (i32.add (local.get $j) (i32.const 1)))
     (br_if $cols (i32.lt_u (local.get $j) (local.get $S))))
    (f32.store offset=0 (local.get $sp) (f32.const -inf)) (f32.store offset=4 (local.get $sp) (f32.const -inf)) (f32.store offset=8 (local.get $sp) (f32.const -inf))
    (local.set $mxv (f32x4.splat (local.get $mx))) (local.set $sum (v128.const f32x4 0 0 0 0))
    (local.set $sp (local.get $scr)) (local.set $j (i32.const 0))
    (loop $sm
     (local.set $sv (call $expz (f32x4.sub (v128.load (local.get $sp)) (local.get $mxv))))
     (v128.store (local.get $sp) (local.get $sv)) (local.set $sum (f32x4.add (local.get $sum) (local.get $sv)))
     (local.set $sp (i32.add (local.get $sp) (i32.const 16)))
     (local.set $j (i32.add (local.get $j) (i32.const 1)))
     (br_if $sm (i32.lt_u (local.get $j) (local.get $nv))))
    (local.set $inv (f32x4.splat (f32.div (f32.const 1) (call $hsum (local.get $sum)))))
    ${cc.map((x) => `(local.set ${x} (v128.const f32x4 0 0 0 0))`).join(' ')}
    (local.set $sp (local.get $scr)) (local.set $kp (i32.add (local.get $hb) (i32.const 3072))) (local.set $j (i32.const 0))
    (loop $pv
     (local.set $pp (v128.load32_splat (local.get $sp)))
     ${cc.map((x, k) => `(local.set ${x} (f32x4.add (local.get ${x}) (f32x4.mul (local.get $pp) (v128.load offset=${k * 16} (local.get $kp)))))`).join('\n     ')}
     (local.set $sp (i32.add (local.get $sp) (i32.const 4)))
     (local.set $kp (i32.add (local.get $kp) (i32.const 4608)))
     (local.set $j (i32.add (local.get $j) (i32.const 1)))
     (br_if $pv (i32.lt_u (local.get $j) (local.get $S))))
    ;; ctxᵀ group-major: (i, h·32 + d) at y + (i/5)·7680 + (h·32 + d)·20 + (i%5)·4
    (local.set $cp (i32.add (i32.add (local.get $y) (i32.mul (i32.div_u (local.get $i) (i32.const 5)) (i32.const 7680)))
      (i32.add (i32.mul (local.get $h) (i32.const 640)) (i32.shl (i32.rem_u (local.get $i) (i32.const 5)) (i32.const 2)))))
    ${cc.map((x, k) => `(local.set $v (f32x4.mul (local.get ${x}) (local.get $inv)))
    ${[0, 1, 2, 3].map((l) => `(f32.store offset=${(k * 4 + l) * 20} (local.get $cp) (f32x4.extract_lane ${l} (local.get $v)))`).join(' ')}`).join('\n    ')}
    (local.set $i (i32.add (local.get $i) (i32.const 1)))
    (br_if $rows (i32.lt_u (local.get $i) (local.get $S))))
   (br $heads))))`;
}
// LayerNorm: claims 5-row groups; rows m = 5g + r < S; Hᵀ group-major (consumer K = 384)
const LN = `(func $ln (param $job i32) (param $ctr i32)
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
    (local.set $rp (i32.add (local.get $in) (i32.mul (local.get $m) (i32.const 1536))))
    (local.set $end (i32.add (local.get $rp) (i32.const 1536)))
    (local.set $sum (v128.const f32x4 0 0 0 0))
    (loop $a (local.set $sum (f32x4.add (local.get $sum) (v128.load (local.get $rp)))) (local.set $rp (i32.add (local.get $rp) (i32.const 16))) (br_if $a (i32.lt_u (local.get $rp) (local.get $end))))
    (local.set $mean (f32x4.splat (f32.mul (call $hsum (local.get $sum)) (f32.const 0.0026041666666666665))))
    (local.set $rp (i32.sub (local.get $end) (i32.const 1536))) (local.set $sum (v128.const f32x4 0 0 0 0))
    (loop $b (local.set $d (f32x4.sub (v128.load (local.get $rp)) (local.get $mean))) (local.set $sum (f32x4.add (local.get $sum) (f32x4.mul (local.get $d) (local.get $d))))
      (local.set $rp (i32.add (local.get $rp) (i32.const 16))) (br_if $b (i32.lt_u (local.get $rp) (local.get $end))))
    (local.set $rstd (f32x4.splat (f32.div (f32.const 1) (f32.sqrt (f32.add (f32.mul (call $hsum (local.get $sum)) (f32.const 0.0026041666666666665)) (f32.const 1e-12))))))
    (local.set $rp (i32.sub (local.get $end) (i32.const 1536)))
    (local.set $op (i32.add (local.get $y) (i32.mul (local.get $m) (i32.const 1536))))
    (local.set $tp (i32.add (i32.add (local.get $yT) (i32.mul (local.get $g) (i32.const 7680))) (i32.shl (local.get $r) (i32.const 2))))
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
export function forwardWat(pages, fma = true, shared = true) {
  return `(module (import "env" "mem" (memory ${pages} ${pages}${shared ? ' shared' : ''}))
${HSUM}
${EXP4}
${EXPZ}
${GELU4}
${gemm('plain', fma)}
${gemm('res', fma)}
${gemm('geluT', fma)}
${attn()}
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
// E243: parts reused by fwd4_wat.js (exporting them does not change forwardWat's output)
export { gemm, LN, HSUM, EXP4, EXPZ, GELU4 };
