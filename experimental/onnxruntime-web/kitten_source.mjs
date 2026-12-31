// SPDX-License-Identifier: MIT
// Exponential, softmax and tanh follow the float32 operation order of
// ONNX Runtime v1.32.0 core/mlas/lib/compute.cpp and tanh.cpp, because the
// encoder is compared with that CPU backend. See Microsoft notice in LICENSE.
const get = (n) => '(local.get $' + n + ')';
const set = (n, x) => '(local.set $' + n + ' ' + x + ')';
const all = (x) => '(f32x4.splat (f32.const ' + Math.fround(x) + '))';
const madd = (a, b, c) => '(f32x4.relaxed_madd ' + a + b + c + ')';
const op = (name) => (a, b) => '(f32x4.' + name + ' ' + a + b + ')';
const [plus, minus, times, over] = ['add', 'sub', 'mul', 'div'].map(op);
const lane = (v, i) => '(f32x4.extract_lane ' + i + ' ' + get(v) + ')';
const horner = (c, x) => c.slice(1).reduce((p, a) => madd(p, x, all(a)), all(c[0]));
const step = (p) => set(p, '(i32.add ' + get(p) + ' (i32.const 16))');
const until = (label, p, end) => '(br_if $' + label + ' (i32.lt_u ' + get(p) + get(end) + '))';

// Coefficients of the exponential polynomial, highest power first.
const series = [
  0x169400 * 2 ** -30,
  0x1125edc * 2 ** -31,
  0x1555b5a * 2 ** -29,
  0x1555450 * 2 ** -27,
  0x1fffff6 * 2 ** -26,
  1,
  1,
];
// 1.5 * 2^23. Adding it rounds to an integer and leaves that integer in the
// low bits. The scale 2^m is split so that results below 2^-126 round once.
const exponent = `(func $exp (param $x v128) (result v128) (local $m v128) (local $r v128)
  ${set('r', madd(get('x'), all(Math.LOG2E), all(12582912)))}
  ${set('m', minus(get('r'), all(12582912)))}
  ${set('m', madd(get('m'), all(-1.42860677e-6), madd(get('m'), all(-0.693145751953125), get('x'))))}
  (v128.andnot
    ${times(
      times(
        horner(series, get('m')),
        '(i32x4.shl (i32x4.add ' + get('r') + '(i32x4.splat (i32.const 151))) (i32.const 23))',
      ),
      all(2 ** -24),
    )}
    (f32x4.lt ${get('x')} ${all(-88)})))`;

// Softmax over the first n values of each row, in place. A row has room for
// a multiple of 16 values. The first multiple of four is summed by lane and
// the others are added one by one.
const softmax = `(func (export "softmax") (param $row i32) (param $rows i32) (param $n i32) (param $stride i32)
  (local $p i32) (local $full i32) (local $end i32) (local $peak f32) (local $sum f32) (local $v v128)
  (loop $next
    ${set('full', '(i32.add ' + get('row') + ' (i32.shl (i32.and ' + get('n') + ' (i32.const -4)) (i32.const 2)))')}
    ${set('end', '(i32.add ' + get('row') + ' (i32.shl ' + get('n') + ' (i32.const 2)))')}
    ${set('p', get('row'))}
    ${set('peak', '(f32.const -inf)')}
    (loop $max
      ${set('peak', '(f32.max ' + get('peak') + ' (f32.load ' + get('p') + '))')}
      ${set('p', '(i32.add ' + get('p') + ' (i32.const 4))')}
      ${until('max', 'p', 'end')})
    ${set('p', get('row'))}
    ${set('v', all(0))}
    (loop $weights
      (v128.store ${get('p')} (call $exp (f32x4.sub (v128.load ${get('p')}) (f32x4.splat ${get('peak')}))))
      (if (i32.lt_u ${get('p')} ${get('full')})
        (then ${set('v', plus(get('v'), '(v128.load ' + get('p') + ')'))}))
      ${step('p')}
      ${until('weights', 'p', 'end')})
    ${set('sum', '(f32.add (f32.add ' + lane('v', 0) + lane('v', 1) + ') (f32.add ' + lane('v', 2) + lane('v', 3) + '))')}
    ${set('p', get('full'))}
    (block $done (loop $tail
      (br_if $done (i32.ge_u ${get('p')} ${get('end')}))
      ${set('sum', '(f32.add ' + get('sum') + ' (f32.load ' + get('p') + '))')}
      ${set('p', '(i32.add ' + get('p') + ' (i32.const 4))')}
      (br $tail)))
    ${set('v', '(f32x4.splat (f32.div (f32.const 1) ' + get('sum') + '))')}
    ${set('p', get('row'))}
    (loop $scale
      (v128.store ${get('p')} ${times('(v128.load ' + get('p') + ')', get('v'))})
      ${step('p')}
      ${until('scale', 'p', 'end')})
    ${set('row', '(i32.add ' + get('row') + ' ' + get('stride') + ')')}
    (br_if $next (local.tee $rows (i32.sub ${get('rows')} (i32.const 1))))))`;

const numerator = [
  -2.76076847742355e-16, 2.00018790482477e-13, -8.60467152213735e-11, 5.12229709037114e-8,
  1.48572235717979e-5, 6.37261928875436e-4, 4.89352455891786e-3,
];
const denominator = [1.19825839466702e-6, 1.18534705686654e-4, 2.2684346324390e-3, 4.89352518554385e-3];

// The tanh form of GELU over n values, a multiple of four. The products are
// those of the exported graph: x / 2 * (1 + tanh((x + x^3 c) d)).
const gelu = `(func (export "gelu") (param $p i32) (param $n i32)
  (local $end i32) (local $x v128) (local $t v128) (local $s v128)
  ${set('end', '(i32.add ' + get('p') + ' (i32.shl ' + get('n') + ' (i32.const 2)))')}
  (loop $next
    ${set('x', '(v128.load ' + get('p') + ')')}
    ${set('t', times(plus(get('x'), times(times(times(get('x'), get('x')), get('x')), all(0.044715))), all(0.79788456)))}
    ${set('t', '(f32x4.max ' + all(-9) + '(f32x4.min ' + all(9) + get('t') + '))')}
    ${set('s', times(get('t'), get('t')))}
    ${set('t', over(times(horner(numerator, get('s')), get('t')), horner(denominator, get('s'))))}
    (v128.store ${get('p')} ${times(times(get('x'), all(0.5)), plus(get('t'), all(1)))})
    ${step('p')}
    ${until('next', 'p', 'end')}))`;

// y += x over n values, a multiple of four.
const sum = `(func (export "add") (param $y i32) (param $x i32) (param $n i32)
  (local $end i32)
  ${set('end', '(i32.add ' + get('y') + ' (i32.shl ' + get('n') + ' (i32.const 2)))')}
  (loop $next
    (v128.store ${get('y')} ${plus('(v128.load ' + get('y') + ')', '(v128.load ' + get('x') + ')')})
    ${step('x')}
    ${step('y')}
    ${until('next', 'y', 'end')}))`;

const four = [0, 1, 2, 3];
const each = (fn) => four.map(fn).join('\n');
const shuffle = (a, b, words) =>
  '(i8x16.shuffle ' + words.flatMap((w) => four.map((i) => 4 * w + i)).join(' ') + get(a) + get(b) + ')';
const rowAt = (r) => '(i32.add ' + get('p') + ' (i32.mul ' + get('bytes') + ' (i32.const ' + r + ')))';

// Transpose the 4 x 4 block a0..a3. b0..b3 hold the halves in between.
const transpose = [
  ...[0, 1].flatMap((i) => [
    set('b' + i, shuffle('a' + 2 * i, 'a' + (2 * i + 1), [0, 4, 1, 5])),
    set('b' + (i + 2), shuffle('a' + 2 * i, 'a' + (2 * i + 1), [2, 6, 3, 7])),
  ]),
  ...[0, 1].flatMap((i) => [
    set('a' + 2 * i, shuffle('b' + 2 * i, 'b' + (2 * i + 1), [0, 1, 4, 5])),
    set('a' + (2 * i + 1), shuffle('b' + 2 * i, 'b' + (2 * i + 1), [2, 3, 6, 7])),
  ]),
].join('\n');

// The CPU backend keeps a running mean and a running sum of squares for each
// row. That chain cannot be split within a row, so four rows advance together.
const normalize = `(func (export "normalize") (param $x i32) (param $w i32) (param $b i32) (param $rows i32) (param $bytes i32)
  (local $p i32) (local $end i32) (local $j i32) (local $mean v128) (local $squares v128) (local $count v128) (local $d v128)
  ${each((i) => '(local $a' + i + ' v128) (local $b' + i + ' v128)')}
  (loop $next
    ${set('p', get('x'))}
    ${set('end', '(i32.add ' + get('x') + get('bytes') + ')')}
    ${set('mean', all(0))} ${set('squares', all(0))} ${set('count', all(0))}
    (loop $moments
      ${each((r) => set('a' + r, '(v128.load ' + rowAt(r) + ')'))}
      ${transpose}
      ${each(
        (i) => `${set('count', plus(get('count'), all(1)))}
      ${set('d', minus(get('a' + i), get('mean')))}
      ${set('mean', plus(get('mean'), over(get('d'), get('count'))))}
      ${set('squares', madd(get('d'), minus(get('a' + i), get('mean')), get('squares')))}`,
      )}
      ${step('p')}
      ${until('moments', 'p', 'end')})
    ${set('squares', '(f32x4.sqrt ' + plus(over(get('squares'), get('count')), all(1e-12)) + ')')}
    ${set('p', get('x'))}
    ${each(
      (r) => `${set('d', '(f32x4.splat ' + lane('mean', r) + ')')}
    ${set('a0', '(f32x4.splat ' + lane('squares', r) + ')')}
    ${set('end', '(i32.add ' + get('p') + get('bytes') + ')')}
    ${set('j', '(i32.const 0)')}
    (loop $scale${r}
      (v128.store ${get('p')} ${madd(
        over(minus('(v128.load ' + get('p') + ')', get('d')), get('a0')),
        '(v128.load (i32.add ' + get('w') + get('j') + '))',
        '(v128.load (i32.add ' + get('b') + get('j') + '))',
      )})
      ${step('j')} ${step('p')}
      ${until('scale' + r, 'p', 'end')})`,
    )}
    ${set('x', get('p'))}
    (br_if $next (i32.gt_s (local.tee $rows (i32.sub ${get('rows')} (i32.const 4))) (i32.const 0)))))`;

export const encoderSource = exponent + softmax + gelu + sum + normalize;
