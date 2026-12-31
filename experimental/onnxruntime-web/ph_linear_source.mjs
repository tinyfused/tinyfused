// SPDX-License-Identifier: MIT
const list = (n, fn) => Array.from({ length: n }, (_, j) => fn(j));
const acc = j => `(local.get $v${j})`;
const lane = (v, j) => `(f32x4.extract_lane ${j} ${v})`;
const add = (a, b) => `(f32.add ${a} ${b})`;
const plus = (a, b) => `(f32x4.add ${a} ${b})`;
const bias = '(f32.load (i32.add (local.get $b)(local.get $j)))';
const evenOdd = v => add(add(lane(v, 0), lane(v, 2)), add(lane(v, 1), lane(v, 3)));

// Accelerate reduces 64 lanes in groups of four, first across 16-lane blocks,
// then within each vector and finally across vectors.
function wide() {
  const sums = list(4, i => list(4, j => acc(i + 4 * j)).reduce(plus));
  return add(bias, sums.map(v => list(4, j => lane(v, j)).reduce(add)).reduce(add));
}

function narrow() {
  // A full block of 16 outputs adds bias in lane zero before reduction.
  const v = plus(plus(acc(0), acc(2)), plus(acc(1), acc(3)));
  const first = plus(acc(0), `(f32x4.replace_lane 0 (v128.const i32x4 0 0 0 0) ${bias})`);
  const withBias = plus(plus(first, acc(2)), plus(acc(1), acc(3)));
  return `(select ${evenOdd(withBias)} ${add(bias, evenOdd(v))}
    (i32.lt_u (local.get $j)(i32.and (local.get $n)(i32.const -64))))`;
}

function dot(name, lanes, reduction) {
  const each = fn => list(lanes / 4, fn).join('\n');
  const load = (p, j) => `(v128.load offset=${16 * j} (i32.add (local.get $${p})(local.get $idx)))`;
  // Every eighth output of the narrow head visits the second 16 lanes first.
  const flip = lanes === 16 ? `(select (i32.const 0)(i32.const 64)
    (i32.and (local.get $j)(i32.const 31)))` : '(i32.const 0)';
  // The four-lane kernels round their last multiply separately.
  const last = lanes === 4 ? `
    (local.set $idx (local.get $i))
    (local.set $v0 (f32x4.add (local.get $v0)(f32x4.mul ${load('x', 0)} ${load('w', 0)})))` : '';
  return `(func (export "${name}") (param $x i32)(param $w i32)(param $b i32)(param $y i32)
    (param $k i32)(param $n i32)
    (local $i i32)(local $j i32)(local $idx i32)
    ${each(j => `(local $v${j} v128)`)}
    (local.set $n (i32.shl (local.get $n)(i32.const 2)))
    (loop $out
      ${each(j => `(local.set $v${j} (v128.const i32x4 0 0 0 0))`)}
      (local.set $i (i32.const 0))
      (loop $dot
        (local.set $idx (i32.xor (local.get $i)${flip}))
        ${each(j => `(local.set $v${j} (f32x4.relaxed_madd ${load('x', j)} ${load('w', j)} ${acc(j)}))`)}
        (local.set $i (i32.add (local.get $i)(i32.const ${lanes * 4})))
        (br_if $dot (i32.lt_u (local.get $i)(i32.sub (local.get $k)(i32.const ${last ? 16 : 0})))))
      ${last}
      (f32.store (i32.add (local.get $y)(local.get $j)) ${reduction})
      (local.set $w (i32.add (local.get $w)(local.get $k)))
      (local.set $j (i32.add (local.get $j)(i32.const 4)))
      (br_if $out (i32.lt_u (local.get $j)(local.get $n)))))`;
}

const [a, b, c, d] = list(4, j => lane(acc(0), j));
export const extraLinear = dot('dot64', 64, wide()) + dot('dot16', 16, narrow()) +
  dot('latent', 4, add(bias, add(add(a, b), add(c, d)))) +
  dot('eos', 4, add(bias, evenOdd(acc(0))));
