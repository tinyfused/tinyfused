// SPDX-License-Identifier: MIT
// Cook-Toom time convolution from the W15 Kokoro decoder and Kitten Snake activation.
import { matrices as transformsFor } from './kokoro_tiles.js';
import { gemm } from './simd_source.mjs';
const matrices = Object.fromEntries([3, 4, 7].map((k) => [k, transformsFor(k)]));
const rep = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('\n');
const get = (x) => '(local.get $' + x + ')';
const put = (x, v) => '(local.set $' + x + ' ' + v + ')';
const add = (x, v) => put(x, '(i32.add ' + get(x) + ' ' + v + ')');
const c = (x) => '(i32.const ' + x + ')';
const spl = (x) => '(f32x4.splat (f32.const ' + x + '))';
const inc = (x, n) => add(x, c(n));
const loop = (name, body, cond) =>
  '(loop $' + name + ' ' + body + ' (br_if $' + name + ' ' + cond + '))';
const lt = (a, b) => '(i32.lt_u ' + get(a) + ' ' + get(b) + ')';
const v = (op, a, b) => '(f32x4.' + op + ' ' + a + ' ' + b + ')';
const mul = (a, b) => v('mul', a, b);
const plus = (a, b) => v('add', a, b);
const sub = (a, b) => v('sub', a, b);
const fma = (a, b, c) => '(f32x4.relaxed_madd ' + a + ' ' + b + ' ' + c + ')';
const sum = (x) =>
  '(f32.add (f32.add (f32x4.extract_lane 0 ' +
  x +
  ')(f32x4.extract_lane 1 ' +
  x +
  '))(f32.add (f32x4.extract_lane 2 ' +
  x +
  ')(f32x4.extract_lane 3 ' +
  x +
  ')))';
const vars = (type, s) =>
  s
    .split(' ')
    .map((k) => '(local $' + k + ' ' + type + ')')
    .join('');
const params = (s) =>
  s
    .split(' ')
    .map((k) => '(param $' + k + ' i32)')
    .join('');
const load = (p, i = 0) => '(v128.load offset=' + i + ' ' + get(p) + ')';
const store = (p, i, t) => '(v128.store offset=' + i + ' ' + get(p) + ' ' + t + ')';
const bc = (p, i = 0) => '(v128.load32_splat offset=' + i + ' ' + get(p) + ')';
// Compute the centered variance. Each row has an optional scalar tail.
function reduce(op, tail) {
  return (
    put('acc', spl(0)) +
    put('p', get('x')) +
    loop(
      'row',
      put('u', load('p')) + put('acc', plus(get('acc'), op)) + inc('p', 16),
      lt('p', 'aligned'),
    ) +
    put('s', sum(get('acc'))) +
    '(if ' +
    lt('p', 'end') +
    ' (then ' +
    put('s', '(f32.add ' + get('s') + ' ' + tail + ')') +
    '))'
  );
}
const center = sub(get('u'), get('mean'));
const diff = '(f32.sub (f32.load ' + get('p') + ')(f32x4.extract_lane 0 ' + get('mean') + '))';
const normalize =
  '(func (export "activate")' +
  params('x dst a scale shift style second len channels pad') +
  vars('i32', 'end aligned p q') +
  vars('v128', 'acc mean std u z r t poly alpha inv g b h j') +
  vars('f32', 's n') +
  put('n', '(f32.convert_i32_u (i32.shr_u ' + get('len') + ' (i32.const 2)))') +
  loop(
    'channel',
    put('end', '(i32.add ' + get('x') + ' ' + get('len') + ')') +
      put('aligned', '(i32.add ' + get('x') + ' (i32.and ' + get('len') + ' (i32.const -16)))') +
      reduce(get('u'), '(f32.load ' + get('p') + ')') +
      put('mean', '(f32x4.splat (f32.div ' + get('s') + ' ' + get('n') + '))') +
      reduce(mul(center, center), '(f32.mul ' + diff + ' ' + diff + ')') +
      put(
        'std',
        '(f32x4.splat (f32.sqrt (f32.add (f32.div ' +
          get('s') +
          ' ' +
          get('n') +
          ')(f32.const 1e-5))))',
      ) +
      put('alpha', bc('a')) +
      put('inv', v('div', spl(1), get('alpha'))) +
      put('g', bc('scale')) +
      put('b', bc('shift')) +
      put('h', plus(spl(1), bc('style'))) +
      put('j', bc('second')) +
      put('p', get('x')) +
      put('q', get('dst')) +
      loop(
        'act',
        put('u', load('p')) +
          put(
            'z',
            plus(
              mul(get('h'), plus(mul(v('div', center, get('std')), get('g')), get('b'))),
              get('j'),
            ),
          ) +
          put('r', mul(get('z'), get('alpha'))) +
          // sin² has period pi. Reduce around the nearest multiple in two parts.
          put('t', '(f32x4.nearest ' + mul(get('r'), spl(1 / Math.PI)) + ')') +
          put('r', fma(get('t'), spl(-Math.fround(Math.PI)), get('r'))) +
          put('r', fma(get('t'), spl(Math.fround(Math.PI) - Math.PI), get('r'))) +
          put('t', mul(get('r'), get('r'))) +
          put('poly', spl(1 / 6227020800)) +
          [-1 / 39916800, 1 / 362880, -1 / 5040, 1 / 120, -1 / 6, 1]
            .map((k) => put('poly', fma(get('t'), get('poly'), spl(k))))
            .join('') +
          put('r', mul(get('r'), get('poly'))) +
          store('q', 0, plus(get('z'), mul(get('inv'), mul(get('r'), get('r'))))) +
          inc('p', 16) +
          inc('q', 16),
        lt('p', 'end'),
      ) +
      add('dst', get('len')) +
      '(v128.store ' +
      get('dst') +
      ' ' +
      spl(0) +
      ')' +
      add('dst', get('pad')) +
      put('x', get('end')) +
      ['a', 'scale', 'shift', 'style', 'second'].map((x) => inc(x, 4)).join('') +
      inc('channels', -1),
    get('channels'),
  ) +
  ')';
const combine = rep(
  1,
  (i) =>
    '(func (export "' +
    ['add', 'avg'][i] +
    '")' +
    params('x y z end') +
    loop(
      'res',
      store('z', 0, i ? mul(plus(load('x'), load('y')), spl(0.5)) : plus(load('x'), load('y'))) +
        inc('x', 16) +
        inc('y', 16) +
        inc('z', 16),
      lt('z', 'end'),
    ) +
    ')',
);
function evalRow(row) {
  let v = spl(0),
    start = true;
  for (let i = 0; i < row.length; i++) {
    const t = row[i];
    if (!t) continue;
    const x = get('v' + i);
    if (start) {
      v = t === 1 ? x : mul(spl(t), x);
      start = false;
    } else if (t === 1) v = plus(v, x);
    else if (t === -1) v = '(f32x4.sub ' + v + ' ' + x + ')';
    else v = fma(spl(t), x, v);
  }
  return v;
}
const plusInt = (x, y) => '(i32.add ' + x + ' ' + y + ')';
function transform(r, d, inverse) {
  const [B, , A] = matrices[r];
  const n = B.length;
  const local =
    vars('i32', 'i j p u p0 p1 p2 p3') +
    vars('v128', 'acc ' + Array.from({ length: n }, (_, i) => 'v' + i).join(' '));
  const gather = (i) => {
    let x = spl(0);
    for (let j = 0; j < 4; j++)
      x = '(v128.load32_lane offset=' + i * d * 4 + ' ' + j + ' ' + get('p' + j) + ' ' + x + ')';
    return x;
  };
  const name = (inverse ? 'out' : 'in') + r + 'd' + d;
  let body = rep(4, (j) =>
    put('p' + j, plusInt(get('x'), '(i32.load offset=' + j * 4 + ' ' + get('i') + ')')),
  );
  if (!inverse) {
    body +=
      rep(n, (i) => put('v' + i, gather(i))) +
      put('u', get('p')) +
      rep(n, (i) => store('u', 0, evalRow(B[i])) + add('u', get('plane'))) +
      inc('p', 16);
    body +=
      '(if (i32.eq (i32.and (local.get $i)(i32.const 63))(i32.const 48)) (then ' +
      add('p', get('jump')) +
      '))';
  } else {
    body +=
      put('u', get('p')) +
      rep(n, (i) => put('v' + i, load('u')) + add('u', get('plane'))) +
      rep(
        6,
        (i) =>
          put('acc', evalRow(A[i])) +
          rep(
            4,
            (j) =>
              '(v128.store32_lane offset=' +
              i * d * 4 +
              ' ' +
              j +
              ' ' +
              get('p' + j) +
              ' ' +
              get('acc') +
              ')',
          ),
      ) +
      inc('p', 16);
  }
  return (
    '(func (export "' +
    name +
    '")' +
    params('x y index end channels stride plane jump') +
    local +
    loop(
      'row',
      put('i', get('index')) +
        put('p', get('y')) +
        loop('tiles', body + inc('i', 16), lt('i', 'end')) +
        add('x', get('stride')) +
        (inverse ? put('y', get('p')) : inc('y', 64)) +
        inc('channels', -1),
      get('channels'),
    ) +
    ')'
  );
}
const merge = `
(func (export "merge") ${params('a b y bias t pitch channels two')}
 (local $f v128)(local $x v128)(local $j i32)
 (loop $row
   (local.set $f (v128.load32_splat (local.get $bias)))
   (local.set $j (i32.const 0))
   (loop $col
     (local.set $x (v128.load (i32.add (local.get $a)(local.get $j))))
     (if (local.get $two) (then (local.set $x (f32x4.add (local.get $x)(v128.load (i32.add (local.get $b)(local.get $j)))))))
     (v128.store (i32.add (local.get $y)(local.get $j))(f32x4.add (local.get $f)(local.get $x)))
     ${inc('j', 16)}
     (br_if $col (i32.lt_u (local.get $j)(local.get $t))))
   ${add('a', get('pitch')) + add('b', get('pitch')) + add('y', get('t')) + inc('bias', 4) + inc('channels', -1)}
   (br_if $row (local.get $channels))))
(func (export "avg3") ${params('x y z end')}
 (loop $loop
  ${store('x', 0, '(f32x4.div ' + plus(plus(load('x'), load('y')), load('z')) + spl(3) + ')')}
  ${inc('x', 16) + inc('y', 16) + inc('z', 16)}
  (br_if $loop ${lt('x', 'end')})))`;
const transforms = [3, 4, 7]
  .map((r) => [1, 3, 5].map((d) => transform(r, d, false) + transform(r, d, true)).join(''))
  .join('');
export const kokoroSource =
  '(module (memory (export "memory") 1)' +
  normalize +
  combine +
  merge +
  transforms +
  gemm(4, 4, true) +
  ')';
