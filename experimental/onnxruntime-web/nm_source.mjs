// SPDX-License-Identifier: MIT
// SIMD loops for one token of the Nemotron Parse decoder. All matrix
// products use the one-token projection of Canary and Cohere.
import { mv } from './cn_step_source.mjs';
import { shape } from './nemotron.js';

const repeat = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('\n');
const get = (name) => `(local.get $${name})`;
const at = (base, offset) => `(i32.add ${get(base)} ${get(offset)})`;
const move = (name, bytes) => `(local.set $${name} (i32.add ${get(name)} ${bytes}))`;
const params = (...names) => names.map((name) => `(param $${name} i32)`).join('');
const madd = (a, b, c) => `(f32x4.relaxed_madd ${a} ${b} ${c})`;
const lane = (i) => `(f32x4.extract_lane ${i} ${get('sum')})`;

// One head of 64 channels has the scale 1/8.
const vectors = 16, scale = 1 / 8;

// Dot the query with every key. The keys are `stride` bytes apart.
const keys = `
(func (export "keys") ${params('q', 'k', 'y', 'rows', 'stride')} (local $sum v128)
  (loop $row
    (local.set $sum (v128.const i32x4 0 0 0 0))
    ${repeat(vectors, (i) => `(local.set $sum ${madd(`(v128.load offset=${16 * i} ${get('q')})`, `(v128.load offset=${16 * i} ${get('k')})`, get('sum'))})`)}
    (f32.store ${get('y')} (f32.mul (f32.const ${scale})
      (f32.add (f32.add ${lane(0)} ${lane(1)}) (f32.add ${lane(2)} ${lane(3)}))))
    ${move('k', get('stride'))}
    ${move('y', '(i32.const 4)')}
    (br_if $row (local.tee $rows (i32.sub ${get('rows')} (i32.const 1))))))`;

// Add up the values with their weights. The values are `stride` bytes apart.
// Most tokens of a page are blank and nearly equal, and one long FP32 sum of
// equal terms drifts. So 64 rows at a time are added up on their own.
const span = 64;
const values = `
(func (export "values") ${params('weight', 'v', 'y', 'rows', 'stride')} (local $w v128) (local $left i32)
  ${repeat(vectors, (i) => `(local $a${i} v128)`)}
  (memory.fill ${get('y')} (i32.const 0) (i32.const ${16 * vectors}))
  (loop $spans
    (local.set $left (select ${get('rows')} (i32.const ${span}) (i32.lt_u ${get('rows')} (i32.const ${span}))))
    (local.set $rows (i32.sub ${get('rows')} ${get('left')}))
    ${repeat(vectors, (i) => `(local.set $a${i} (v128.const i32x4 0 0 0 0))`)}
    (loop $row
      (local.set $w (v128.load32_splat ${get('weight')}))
      ${repeat(vectors, (i) => `(local.set $a${i} ${madd(`(v128.load offset=${16 * i} ${get('v')})`, get('w'), get('a' + i))})`)}
      ${move('v', get('stride'))}
      ${move('weight', '(i32.const 4)')}
      (br_if $row (local.tee $left (i32.sub ${get('left')} (i32.const 1)))))
    ${repeat(vectors, (i) => `(v128.store offset=${16 * i} ${get('y')} (f32x4.add (v128.load offset=${16 * i} ${get('y')}) ${get('a' + i)}))`)}
    (br_if $spans ${get('rows')})))`;

// The keys of the page come transposed: a row of all tokens per channel. Each
// sweep adds eight channels to all scores. A page is not a multiple of four
// tokens, so the last vector covers up to three floats beyond every row.
const sweep = 8, row = 4 * shape.page;
const scores = `
(func (export "scores") ${params('q', 'k', 'y')} (local $channel i32) (local $t i32)
  ${repeat(sweep, (i) => `(local $q${i} v128)`)}
  (memory.fill ${get('y')} (i32.const 0) (i32.const ${row + 12}))
  (loop $channels
    ${repeat(sweep, (i) => `(local.set $q${i} (f32x4.mul (f32x4.splat (f32.const ${scale})) (v128.load32_splat offset=${4 * i} ${get('q')})))`)}
    (local.set $t (i32.const 0))
    (loop $tokens
      (v128.store ${at('y', 't')} ${Array.from({ length: sweep }).reduce(
        (sum, _, i) => madd(`(v128.load offset=${row * i} ${at('k', 't')})`, get('q' + i), sum), `(v128.load ${at('y', 't')})`)})
      ${move('t', '(i32.const 16)')}
      (br_if $tokens (i32.lt_u ${get('t')} (i32.const ${row}))))
    ${move('q', `(i32.const ${4 * sweep})`)}
    ${move('k', `(i32.const ${row * sweep})`)}
    ${move('channel', `(i32.const ${sweep})`)}
    (br_if $channels (i32.lt_u ${get('channel')} (i32.const ${4 * vectors})))))`;

// The weights take 884 MB, the longest history of one layer 17 MB.
export const decoderSource = `(module (memory (export "memory") 1 14600) ${mv} ${keys} ${values} ${scores})`;
