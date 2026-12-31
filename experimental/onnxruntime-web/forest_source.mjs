// SPDX-License-Identifier: MIT
// Two SIMD kernels for 128 regression trees of depth six. Both compute blocks
// of 64 rows and add one leaf per tree in training order as FP32, then the
// bias, so every score equals the scalar kernel bit for bit.
import { BLOCK, BUCKET, COLUMNS, CUTS, LEAVES, PAGES, TREES, map } from './forest_tables.js';

const LEVELS = 6;
const ROW = COLUMNS * 4;
const VECTORS = BLOCK / 16; // byte vectors per block
const SCAN = 32; // rows ranked together, as many as the vector registers hold

const times = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('\n');
const names = (name, n) => Array.from({ length: n }, (_, i) => name + i);
const get = (name) => `(local.get $${name})`;
const set = (name, value) => `(local.set $${name} ${value})`;
const int = (value) => `(i32.const ${value})`;
const add = (a, b) => `(i32.add ${a} ${b})`;
const step = (name, n) => set(name, add(get(name), int(n)));
const below = (a, b) => `(i32.lt_u ${a} ${b})`;
const loop = (name, body, more) => `(loop $${name}\n${body}\n(br_if $${name} ${more}))`;
const declare = (type, list) => list.map((name) => `(local $${name} ${type})`).join('');

const words = (lanes) => lanes.flatMap((i) => [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]).join(' ');
const shuffle = (lanes, a, b) => `(i8x16.shuffle ${words(lanes)} ${get(a)} ${get(b)})`;

// Store the block by column, four rows by four columns at a time.
const transpose = set('from', get('x')) + set('to', int(0)) + loop('across', loop('down', `
  ${times(4, (i) => set('a' + i, `(v128.load offset=${i * ROW} ${get('from')})`))}
  ${set('b0', shuffle([0, 4, 1, 5], 'a0', 'a1'))} ${set('b1', shuffle([2, 6, 3, 7], 'a0', 'a1'))}
  ${set('b2', shuffle([0, 4, 1, 5], 'a2', 'a3'))} ${set('b3', shuffle([2, 6, 3, 7], 'a2', 'a3'))}
  ${times(4, (i) => {
    const half = i < 2 ? ['b0', 'b2'] : ['b1', 'b3'];
    return `(v128.store offset=${map.values + i * BLOCK * 4} ${get('to')}
      ${shuffle(i % 2 ? [2, 3, 6, 7] : [0, 1, 4, 5], ...half)})`;
  })}
  ${step('from', 4 * ROW)} ${step('to', 16)}`, `(i32.and ${get('to')} ${int(BLOCK * 4 - 1)})`)
  + step('from', 16 - BLOCK * ROW) + step('to', 3 * BLOCK * 4), below(get('to'), int(COLUMNS * BLOCK * 4)));

// Add the scores at four addresses to four sums.
function accumulate(offset, base, address) {
  const load = (lane) => `(f32.load ${address(lane)})`;
  const scores = [1, 2, 3].reduce(
    (vector, lane) => `(f32x4.replace_lane ${lane} ${vector} ${load(lane)})`, `(f32x4.splat ${load(0)})`);
  return `(v128.store offset=${map.sums + offset} ${base}
    (f32x4.add (v128.load offset=${map.sums + offset} ${base}) ${scores}))`;
}

// `tree` must advance $split to the next tree.
const kernel = (name, { ints, vectors, longs = [], prepare = '', tree }) => `
(func (export "${name}") (param $bias f32) (param $blocks i32)
  ${declare('i32', ['x', 'y', 'from', 'to', 'split', 'leaf', ...ints])}
  ${declare('v128', [...names('a', 4), ...names('b', 4), ...vectors])} ${declare('i64', longs)}
  ${set('x', int(map.x))} ${set('y', int(map.y))}
  ${loop('blocks', `
    ${transpose} ${prepare}
    ${times(BLOCK / 4, (i) => `(v128.store offset=${map.sums + i * 16} ${int(0)} (v128.const f32x4 0 0 0 0))`)}
    ${set('split', int(map.splits))} ${set('leaf', int(map.scores))}
    ${loop('trees', tree + step('leaf', LEAVES * 4), below(get('leaf'), int(map.scores + TREES * LEAVES * 4)))}
    ${times(BLOCK / 4, (i) => `(v128.store offset=${i * 16} ${get('y')}
      (f32x4.add (v128.load offset=${map.sums + i * 16} ${int(0)}) (f32x4.splat ${get('bias')})))`)}
    ${step('x', BLOCK * ROW)} ${step('y', BLOCK * 4)} ${step('blocks', -1)}`, get('blocks'))})`;

// Symmetric trees: one split per level. Each comparison sets one bit of the
// score address, for 16 rows at a time.
function columns() {
  const right = (level, i) => `(f32x4.gt
    (v128.load offset=${i * 16} ${add(get('column' + level), get('row'))}) ${get('cut' + level)})`;
  const walk = (level) => times(4, (i) =>
    set('at' + i, `(v128.bitselect ${right(level, i)} ${get('at' + i)} (i32x4.splat ${int(128 >> level)}))`));
  return kernel('columns', {
    ints: ['row', ...names('column', LEVELS)],
    vectors: [...names('cut', LEVELS), ...names('at', 4)],
    tree: `
      ${times(LEVELS, (level) => set('column' + level, `(i32.load offset=${level * 8} ${get('split')})`)
        + set('cut' + level, `(v128.load32_splat offset=${level * 8 + 4} ${get('split')})`))}
      ${set('row', int(0))}
      ${loop('rows', `
        ${times(4, (i) => set('at' + i, `(i32x4.splat ${get('leaf')})`))}
        ${times(LEVELS, walk)}
        ${times(4, (i) => accumulate(i * 16, get('row'), (lane) => `(i32x4.extract_lane ${lane} ${get('at' + i)})`))}
        ${step('row', 64)}`, below(get('row'), int(BLOCK * 4)))}
      ${step('split', LEVELS * 8)}`,
  });
}

// Comparisons yield -1, so $n holds negative counts until `quantize` stores them.
// Count the full buckets whose last cut is below the value, then the cuts below
// it in the next bucket.
const quads = SCAN / 4;
const buckets = (half) => set('cut', add(get('cuts'), int(4 * (BUCKET - 1)))) + loop('buckets' + half, `
  ${set('pivot', `(v128.load32_splat ${get('cut')})`)}
  ${times(quads, (q) => set('n' + q, `(i32x4.add ${get('n' + q)} (f32x4.gt ${get('v' + q)} ${get('pivot')}))`))}
  ${step('cut', 4 * BUCKET)}`, below(get('cut'), get('stop')));

function within(q) {
  const above = (i) => `(f32x4.gt ${get('value')} (v128.load offset=${16 * i} ${get('cut')}))`;
  const pairs = (a, b) => `(i32x4.extadd_pairwise_i16x8_s (i16x8.narrow_i32x4_s ${a} ${b}))`;
  return `
    ${set('bucket', `(i32x4.sub (i32x4.splat ${get('cuts')}) (i32x4.shl ${get('n' + q)} ${int(Math.log2(4 * BUCKET))}))`)}
    ${times(4, (lane) => `
      ${set('cut', `(i32x4.extract_lane ${lane} ${get('bucket')})`)}
      ${set('value', `(f32x4.splat (f32x4.extract_lane ${lane} ${get('v' + q)}))`)}
      ${set('c' + lane, `(i32x4.add ${above(0)} ${above(1)})`)}`)}
    ${set('n' + q, `(i32x4.add (i32x4.shl ${get('n' + q)} ${int(Math.log2(BUCKET))})
      ${pairs(pairs(get('c0'), get('c1')), pairs(get('c2'), get('c3')))})`)}`;
}

const narrow = (sign, g, part) => `(i8x16.narrow_i16x8_${sign}
  (i16x8.narrow_i32x4_s ${part(4 * g)} ${part(4 * g + 1)}) (i16x8.narrow_i32x4_s ${part(4 * g + 2)} ${part(4 * g + 3)}))`;
const scan = (half) => `
  ${times(quads, (q) => set('v' + q, `(v128.load offset=${map.values + 4 * SCAN * half + 16 * q}
    (i32.shl ${get('to')} ${int(1)}))`) + set('n' + q, '(v128.const i32x4 0 0 0 0)'))}
  ${buckets(half)} ${times(quads, within)}
  ${times(SCAN / 16, (g) => {
    const at = map.ranks + SCAN * half + 16 * g;
    const missing = narrow('s', g, (q) => `(f32x4.ne ${get('v' + q)} ${get('v' + q)})`);
    return `${set('bytes', narrow('u', g, (q) => `(i32x4.neg ${get('n' + q)})`))}
      (v128.store offset=${at} ${get('to')} ${get('bytes')})
      (v128.store offset=${at + BLOCK} ${get('to')} (v128.or ${get('bytes')} ${missing}))`;
  })}`;
const quantize = set('to', int(0)) + set('cuts', int(map.cuts)) + loop('columns', `
  ${set('stop', add(add(get('cuts'), int(4 * (BUCKET - 1))),
    `(i32.load offset=${map.limits} (i32.shr_u ${get('to')} ${int(Math.log2(2 * BLOCK / 4))}))`))}
  ${times(BLOCK / SCAN, scan)}
  ${step('cuts', 4 * CUTS)} ${step('to', 2 * BLOCK)}`, below(get('to'), int(2 * BLOCK * COLUMNS)));

// Other trees: test all 63 splits on byte ranks, 16 rows per comparison, and
// select the position of the leaf from the bottom up. No gathers, no branches.
function ranks() {
  function visit(slot, level, into) {
    const head = set('head', `(i32.load offset=${4 * slot} ${get('split')})`)
      + set('rank', `(i8x16.splat ${get('head')})`) + set('column', `(i32.shr_u ${get('head')} ${int(16)})`);
    const right = (g) => `(i8x16.gt_u (v128.load offset=${g * 16} ${get('column')}) ${get('rank')})`;
    if (level === LEVELS - 1)
      return head + times(VECTORS, (g) => set(into + g, `(i8x16.sub ${get('position')} ${right(g)})`))
        + set('position', `(i8x16.add ${get('position')} ${get('two')})`);
    const left = `left${level}_`;
    return visit(2 * slot, level + 1, left) + visit(2 * slot + 1, level + 1, into) + head
      + times(VECTORS, (g) => set(into + g, `(v128.bitselect ${get(into + g)} ${get(left + g)} ${right(g)})`));
  }
  // Read eight addresses from each half of a vector of byte positions.
  const sixteen = (g) => {
    const address = (i) => add(get('leaf'),
      `(i32.wrap_i64 (i64.and (i64.shr_u ${get('half' + (i >> 3))} (i64.const ${8 * (i & 7)})) (i64.const 255)))`);
    return set('bytes', `(i8x16.shl ${get('leaf' + g)} ${int(2)})`)
      + times(2, (h) => set('half' + h, `(i64x2.extract_lane ${h} ${get('bytes')})`))
      + times(4, (i) => accumulate(g * 64 + i * 16, int(0), (lane) => address(4 * i + lane)));
  };
  return kernel('ranks', {
    ints: ['cuts', 'cut', 'stop', 'head', 'column'],
    vectors: ['two', 'position', 'rank', 'pivot', 'bucket', 'value', 'bytes', ...names('c', 4),
      ...names('v', quads), ...names('n', quads), ...names('leaf', VECTORS),
      ...names('left', LEVELS - 1).flatMap((name) => names(name + '_', VECTORS))],
    longs: names('half', 2),
    prepare: quantize,
    tree: `
      ${set('two', `(i8x16.splat ${int(2)})`)} ${set('position', '(v128.const i32x4 0 0 0 0)')}
      ${visit(1, 0, 'leaf')}
      ${times(VECTORS, sixteen)}
      ${step('split', LEAVES * 4)}`,
  });
}

export const forestSource = `(module (memory (export "memory") ${PAGES} ${PAGES}) ${columns()} ${ranks()})`;
