// SPDX-License-Identifier: MIT
import { waveform } from './wav_source.mjs';
// F(2x2,3x3). Per tile, 16 independent products replace 36 spatial ones.
// Input and output transforms operate on four NHWC channels per iteration.
export function transforms() {
  const get = (n) => '(local.get $' + n + ')',
    set = (n, s) => '(local.set $' + n + ' ' + s + ')';
  const at = (p, stride, i) =>
    i ? '(i32.add ' + p + ' (i32.mul ' + get(stride) + ' (i32.const ' + i + ')))' : p;
  const add = (a, b) => '(f32x4.add ' + a + b + ')',
    sub = (a, b) => '(f32x4.sub ' + a + b + ')';
  const b = ([a, b, c, d]) => [sub(a, c), add(b, c), sub(c, b), sub(b, d)];
  const a = ([a, b, c, d]) => [add(add(a, b), c), sub(sub(b, c), d)];
  const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('\n');
  function block(name, fn, n, out) {
    const src = (i, j) => at(at(get('x'), 'xr', i), 'xc', j);
    const dst = (i, j) => at(at(get('y'), 'yr', i), 'yc', j);
    const load = (p) => '(v128.load ' + p + ')';
    const arg = ['x', 'xr', 'xc', 'y', 'yr', 'yc', 'bias', 'n'];
    const inc = (k) => set(k, '(i32.add ' + get(k) + ' (i32.const 16))');
    const locals = ['t', 's'].map((t) => seq(16, (i) => '(local $' + t + i + ' v128)')).join('');
    return (
      '(func (export "' +
      name +
      '") ' +
      arg.map((k) => '(param $' + k + ' i32)').join('') +
      locals +
      '(loop $ch ' +
      seq(
        4,
        (i) =>
          seq(4, (j) => set('t' + (i * 4 + j), load(src(i, j)))) +
          fn([0, 1, 2, 3].map((j) => get('t' + (4 * i + j))))
            .map((v, j) => set('s' + (4 * i + j), v))
            .join(''),
      ) +
      seq(n, (j) =>
        fn([0, 1, 2, 3].map((i) => get('s' + (4 * i + j))))
          .map((v, i) => '(v128.store ' + dst(i, j) + (out ? add(v, load(get('bias'))) : v) + ')')
          .join(''),
      ) +
      inc('x') +
      inc('y') +
      inc('bias') +
      set('n', '(i32.sub ' + get('n') + ' (i32.const 4))') +
      '(br_if $ch ' +
      get('n') +
      ')))'
    );
  }
  return (
    block('input4', b, 4, false) +
    block('output2', a, 2, true) +
    `(func (export "prelu") (param $x i32)(param $w i32)(param $y i32)(param $n i32)(param $d i32)
     (local $v v128)(local $j i32)
     (loop $rows (local.set $j (i32.const 0))
       (loop $c
        (local.set $v (v128.load (local.get $x)))
        (v128.store (local.get $y) (v128.bitselect
          (f32x4.mul (local.get $v)(v128.load (i32.add (local.get $w)(local.get $j))))
          (local.get $v)(f32x4.lt (local.get $v)(v128.const i32x4 0 0 0 0))))
        ${incLocal('x')}${incLocal('y')}${incLocal('j')}
        (br_if $c (i32.lt_u (local.get $j)(local.get $d))))
       (local.set $n (i32.sub (local.get $n)(local.get $d)))
       (br_if $rows (local.get $n))))`
  );
  function incLocal(k) {
    return set(k, '(i32.add ' + get(k) + ' (i32.const 16))');
  }
}

// W11 5 x 16 reduction. Input rows and panels have independent byte strides.
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('\n');
const g = (k) => '(local.get $' + k + ')',
  s = (k, x) => '(local.set $' + k + ' ' + x + ')';
const i = (v) => '(i32.const ' + v + ')',
  add = (a, b) => '(i32.add ' + a + ' ' + b + ')';
const inc = (k, n) => s(k, add(g(k), i(n)));

// A fixed-size subtotal is rounded to FP32 before adding to the biased
// accumulator. Keep the original inner loop for unchunked GEMMs.
function reduction(inner, step, each, chunk) {
  const loop = (end) => `(loop $reduce
    ${inner}
    ${step}
    (br_if $reduce (i32.lt_u (local.get $p)(local.get $${end}))))`;
  if (!chunk) return loop('end');
  return `(loop $portion
    (local.set $bound (i32.add (local.get $p)(i32.const ${chunk * 64})))
    ${each((r, c, a) => s('t' + a, '(v128.const i32x4 0 0 0 0)'))}
    ${loop('bound')}
    ${each((r, c, a) => s(a, '(f32x4.add ' + g(a) + g('t' + a) + ')'))}
    (br_if $portion (i32.lt_u (local.get $p)(local.get $end))))`;
}

function partials(each, chunk) {
  if (!chunk) return '';
  return `(local $bound i32)${each((r, c, a) => '(local $t' + a + ' v128)')}
    (if (i32.or (i32.le_s (local.get $K)(i32.const 0))
               (i32.and (local.get $K)(i32.const ${chunk - 1}))) (then unreachable))`;
}

export function gemm(R = 5, U = 1, fused = false, chunk = 0) {
  if (chunk && (fused || U !== 1 || ![128, 256].includes(chunk))) throw Error('Unsupported GEMM reduction');
  const C = 4;
  const each = (fn) => seq(R, (r) => seq(C, (c) => fn(r, c, 'a' + r + '_' + c)));
  const inner = seq(
    U,
    (u) =>
      seq(C, (c) => s('w' + c, '(v128.load offset=' + 16 * (c + u * C) + ' ' + g('p') + ')')) +
      seq(
        R,
        (r) =>
          s('x', '(v128.load32_splat offset=' + 4 * u + ' ' + g('l' + r) + ')') +
          seq(C, (c) => {
            const a = (chunk ? 'ta' : 'a') + r + '_' + c,
              w = g('w' + c);
            if (fused) return s(a, '(f32x4.relaxed_madd ' + w + g('x') + g(a) + ')');
            return s(a, '(f32x4.add (f32x4.mul ' + w + g('x') + ')' + g(a) + ')');
          }),
      ),
  );
  const N = R;
  const step = inc('p', 16 * C * U) + seq(N, (n) => inc('l' + n, 4 * U));
  const name = chunk ? 'gemm' + chunk : 'gemm';
  return `(func (export "${name}") (param $a i32)(param $b i32)(param $bias i32)(param $y i32)
    (param $K i32)(param $panels i32)(param $as i32)(param $ys i32)
    (local $p i32)(local $end i32)(local $dst i32)(local $x v128)
    ${seq(N, (n) => '(local $l' + n + ' i32)')}
    ${seq(C, (c) => '(local $w' + c + ' v128)')}
    ${each((r, c, a) => '(local $' + a + ' v128)')}
    ${partials(each, chunk)}
    (local.set $p (local.get $b))
    (loop $n
      ${each((r, c, a) => s(a, '(v128.load offset=' + 16 * c + ' ' + g('bias') + ')'))}
      ${seq(N, (n) => s('l' + n, n ? add(g('l' + (n - 1)), g('as')) : g('a')))}
      (local.set $end (i32.add (local.get $p)(i32.mul (local.get $K)(i32.const ${16 * C}))))
      ${reduction(inner, step, each, chunk)}
      (local.set $dst (local.get $y))
      ${seq(R, (r) => seq(C, (c) => '(v128.store offset=' + 16 * c + ' ' + g('dst') + g('a' + r + '_' + c) + ')') + s('dst', add(g('dst'), g('ys'))))}
      ${inc('bias', C * 16)} ${inc('y', C * 16)}
      ${inc('panels', -1)} (br_if $n (local.get $panels))))`;
}

const dense = `(func (export "dense") (param $x i32) (param $w i32) (param $b i32) (param $y i32)
  (param $inputBytes i32) (param $outputBytes i32)
  (local $acc v128) (local $i i32) (local $n i32)
  (loop $out
    (local.set $acc (v128.const i32x4 0 0 0 0))
    (local.set $i (i32.const 0))
    (loop $dot
      (local.set $acc (f32x4.add (local.get $acc)
        (f32x4.mul (v128.load (i32.add (local.get $x) (local.get $i))) (v128.load (local.get $w)))))
      (local.set $w (i32.add (local.get $w) (i32.const 16)))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $dot (i32.lt_u (local.get $i) (local.get $inputBytes))))
    (f32.store (i32.add (local.get $y) (local.get $n))
      (f32.add (f32.load (i32.add (local.get $b) (local.get $n)))
        (f32.add
          (f32.add (f32x4.extract_lane 0 (local.get $acc)) (f32x4.extract_lane 1 (local.get $acc)))
          (f32.add (f32x4.extract_lane 2 (local.get $acc)) (f32x4.extract_lane 3 (local.get $acc))))))
    (local.set $n (i32.add (local.get $n) (i32.const 4)))
    (br_if $out (i32.lt_u (local.get $n) (local.get $outputBytes)))))`;

export function simdSource() {
  return '(module (memory (export "memory") 1)' + transforms() + gemm() + dense + waveform + ')';
}
