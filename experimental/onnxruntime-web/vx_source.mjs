// SPDX-License-Identifier: MIT
import { gemm } from './simd_source.mjs';
import { pi, sine, taps } from './vx_layout.js';

const get = (name) => `(local.get $${name})`;
const at = (base, offset) => `(i32.add ${get(base)} ${offset})`;
const splat = (v) => `(v128.const f32x4 ${[v, v, v, v].join(' ')})`;
const madd = (a, b, c) => `(f32x4.relaxed_madd ${a} ${b} ${c})`;
const list = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
const next = (name) => `(local.set $${name} (i32.add ${get(name)} (i32.const 16)))`;
const params = (...names) => names.map((name) => `(param $${name} i32)`).join('');

// Visit `end` bytes in rows of `stride` bytes, four channels at a time.
const eachChannel = (body) => `
  (loop $rows
    (local.set $j (i32.const 0))
    (loop $channels
      ${body}
      ${next('x')} ${next('y')} ${next('j')}
      (br_if $channels (i32.lt_u ${get('j')} ${get('stride')})))
    (local.set $i (i32.add ${get('i')} ${get('stride')}))
    (br_if $rows (i32.lt_u ${get('i')} ${get('end')})))`;

// sin^2 has period pi, so the nearest multiple of pi can be removed.
const reduce = pi.map((part) => `
      (local.set $r (f32x4.sub ${get('r')} (f32x4.mul ${get('n')} ${splat(part)})))`).join('');
const polynomial = sine.reduceRight((sum, c) => madd(get('s'), sum, splat(c)), splat(0));
const channel = (name) => `(v128.load ${at(name, get('j'))})`;

const snake = `(func (export "snake") ${params('x', 'y', 'alpha', 'inverse', 'gain', 'offset', 'stride', 'end')}
  (local $i i32)(local $j i32)(local $v v128)(local $r v128)(local $n v128)(local $s v128)
  ${eachChannel(`
      (local.set $v (f32x4.add (f32x4.mul (v128.load ${get('x')}) ${channel('gain')}) ${channel('offset')}))
      (local.set $r (f32x4.mul ${get('v')} ${channel('alpha')}))
      (local.set $n (f32x4.nearest (f32x4.mul ${get('r')} ${splat(1 / Math.PI)})))
      ${reduce}
      (local.set $s (f32x4.mul ${get('r')} ${get('r')}))
      (local.set $r ${madd(`(f32x4.mul ${get('s')} ${get('r')})`, polynomial, get('r'))})
      (v128.store ${get('y')} ${madd(`(f32x4.mul ${get('r')} ${get('r')})`, channel('inverse'), get('v'))})`)})`;

// `reach` is one dilated row in bytes. Taps before time zero read silence.
function tap(p) {
  const weight = at('weight', `(i32.add ${get('j')} (i32.mul ${get('stride')} (i32.const ${p})))`);
  const past = `(v128.load (i32.sub ${get('x')} ${get('back')}))`;
  return `
      (local.set $back (i32.mul ${get('reach')} (i32.const ${taps - 1 - p})))
      (if (i32.ge_u ${get('i')} ${get('back')})
        (then (local.set $v ${madd(past, `(v128.load ${weight})`, get('v'))})))`;
}

const depthwise = `(func (export "depthwise") ${params('x', 'y', 'weight', 'bias', 'reach', 'stride', 'end')}
  (local $i i32)(local $j i32)(local $back i32)(local $v v128)
  ${eachChannel(`
      (local.set $v ${channel('bias')})
      ${list(taps, tap).join('')}
      (v128.store ${get('y')} ${get('v')})`)})`;

const add = `(func (export "add") ${params('x', 'y', 'end')}
  (loop $values
    (v128.store ${get('y')} (f32x4.add (v128.load ${get('y')}) (v128.load ${get('x')})))
    ${next('x')} ${next('y')}
    (br_if $values (local.tee $end (i32.sub ${get('end')} (i32.const 16))))))`;

// Weights take 183 MB and each of three activations up to 63 MB.
export const audioSource =
  '(module (memory (export "memory") 1 6400)' + gemm(5, 1, true) + snake + depthwise + add + ')';
