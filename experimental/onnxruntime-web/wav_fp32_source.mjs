// SPDX-License-Identifier: MIT
// Strict SIMD128 for the pinned W12 model. No fused multiply-add or relaxed arithmetic.
import { gemm } from './simd_source.mjs';
import { waveform } from './wav_source.mjs';
import { wavPosition } from './wav_position_source.mjs';

const get = k => '(local.get $' + k + ')';
const put = (k, y) => '(local.set $' + k + ' ' + y + ')';
const vector = x => '(v128.const f32x4 ' + Array(4).fill(x).join(' ') + ')';
const op = (name,a,b) => '(f32x4.'+name+' '+a+b+')';
const plus = (a,b) => op('add', a, b);
const times = (a,b) => op('mul', a, b);
const difference = (a,b) => op('sub', a, b);
const horner = (v, p) => p.slice(1).reduce((s,c) => plus(times(s,v),vector(c)),vector(p[0]));

// FP32 erf approximation for the 1.31.1 CPU reference. Evaluate the small
// branch unconditionally, with a second polynomial only for larger arguments.
const erf = {
  "cap": 3.924999952316284,
  "floor": -88.37625885009766,
  "half": 0.5,
  "high": [
    0.00001729489304125309,
    -0.00038320868043228984,
    0.003883934346958995,
    -0.024254560470581055,
    0.1067778468132019,
    0.6348466873168945,
    0.12871751189231873
  ],
  "log2e": 1.4426950216293335,
  "logSplit": [
    -0.693145751953125,
    -0.000001428606765330187
  ],
  "low": [
    -0.0005991049692966044,
    0.004993395879864693,
    -0.026766734197735786,
    0.11281802505254745,
    -0.37612485885620117,
    0.12837915122509003
  ],
  "power": [
    0.001383198075927794,
    0.008375500328838825,
    0.04166895151138306,
    0.1666644662618637,
    0.49999985098838806
  ],
  "rounder": 12582912,
  "scale": 0.7071067690849304,
  "threshold": 0.921875
};
const reject=bad=>'(if '+bad+' (then unreachable))';
const end=k=>'(i64.add (i64.extend_i32_u '+get(k)+')(i64.extend_i32_u '+get('n')+'))';

// Offsets and count in bytes. Zero or an integer number of vectors.
// Inputs can be word-aligned, in-place or fully disjoint.
const guard=[
  reject('(i32.and (i32.or (local.get $src)(local.get $dst))(i32.const 3))'),
  reject('(i32.and (local.get $n)(i32.const 15))'),
  put('limit','(i64.shl (i64.extend_i32_u (memory.size))(i64.const 16))'),
  ...['src','dst'].map(k=>reject('(i64.gt_u '+end(k)+get('limit')+')')),
  reject('(i32.and (i32.ne (local.get $src)(local.get $dst))'+
    '(i32.and (i64.gt_u '+end('src')+' (i64.extend_i32_u (local.get $dst)))'+
    '(i64.gt_u '+end('dst')+' (i64.extend_i32_u (local.get $src)))))'),
  '(if (i32.eqz (local.get $n)) (then return))'
].join('\n');

function large(c){
  const u=get('u'),t=get('t'),n=get('nexp'),r=get('r');
  const op='(f32x4.neg '+plus(u,times(u,horner(u,c.high)))+')';
  // rounder = 0x4b400000 as FP32. Its 8 low bits are zero.
  // For the bounded exponent the rounded offset has n mod 256 in those bits.
  const exp='(i32x4.add (i32x4.shl (local.get $offset)(i32.const 23))'+vector(1)+')';
  const poly=plus(vector(1),times(r,plus(vector(1),times(r,horner(r,c.power)))));
  return [
    '(block (result v128)',
    put('t','(f32x4.max '+op+vector(c.floor)+')'),
    put('offset',plus(times(t,vector(c.log2e)),vector(c.rounder))),
    put('nexp',difference(get('offset'),vector(c.rounder))),
    put('r',plus(plus(t,times(n,vector(c.logSplit[0]))),times(n,vector(c.logSplit[1])))),
    difference(vector(1),times(exp,poly)),')'
  ].join('\n');
}

function branches(c){
  const u=get('u'),mask=get('big'),lo=get('lo');
  const low=put('sq',times(u,u))+put('lo',plus(u,times(u,horner(get('sq'),c.low))));
  const blend='(v128.bitselect '+large(c)+lo+mask+')';
  const slow='(if (result v128)(v128.any_true '+mask+')(then '+blend+')(else '+lo+'))';
  return low+put('a',slow);
}

function wavGelu(c){
  const vars='x u big sq lo a t nexp offset r'.split(' ').map(k=>'(local $'+k+' v128)').join('');
  const x=get('x');
  const sign='(v128.and '+x+'(v128.const i32x4 -2147483648 -2147483648 -2147483648 -2147483648))';
  const signed='(v128.or '+sign+get('a')+')';
  return [
    '(func (export "wavGelu") (param $src i32)(param $dst i32)(param $n i32)',
    '(local $limit i64)',vars,guard,
    '(loop $run',
    put('x','(v128.load align=4 (local.get $src))'),
    put('u','(f32x4.min (f32x4.abs '+times(x,vector(c.scale))+')'+vector(c.cap)+')'),
    put('big','(f32x4.gt '+get('u')+vector(c.threshold)+')'),
    branches(c),
    '(v128.store align=4 (local.get $dst) '+times(times(x,vector(c.half)),plus(vector(1),signed))+')',
    ...['src','dst'].map(k=>put(k,'(i32.add '+get(k)+'(i32.const 16))')),
    '(br_if $run (local.tee $n (i32.sub (local.get $n)(i32.const 16)))))',
    ')'
  ].join('\n');
}

// Softmax has exactly 164 valid columns in each 176-element row.
function horizontal(name,action){
  const v=get(name);
  const shuffle=indices=>'(i8x16.shuffle '+indices.flatMap(i=>[0,1,2,3].map(j=>i*4+j)).join(' ')+' '+v+v+')';
  return [[2,3,0,1],[1,0,3,2]].map(index=>put(name,op(action,v,shuffle(index)))).join('\n');
}
function exponential(){
  const round=vector(12582912),r=get('r'),n=get('n');
  const power=horner(r,[.0013780593872070312,.008373124524950981,.041669536381959915,.166664719581604,.49999985098838806,1,1]);
  // Raising the exponent by two first covers the subnormal value 2^-127.
  const scale=times(vector(.25),'(i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s '+n+
    ')(v128.const i32x4 129 129 129 129))(i32.const 23))');
  return [
    put('t',op('max',difference('(v128.load (local.get $p))',get('top')),vector(-88.37625885009766))),
    put('n',difference(plus(times(get('t'),vector(1.4426950216293335)),round),round)),
    put('r',difference(difference(get('t'),times(n,vector(.693145751953125))),times(n,vector(1.428606765330187e-6)))),
    put('e',times(scale,power)),
  ].join('\n');
}
function pass(body){
  return `(local.set $p (local.get $first))
    (loop $vec
      ${body}
      (local.set $p (i32.add (local.get $p)(i32.const 16)))
      (br_if $vec (i32.lt_u (local.get $p)(local.get $end))))`;
}
function wavSoftmax(){
  return `(func (export "wavSoftmax")(param $first i32)(param $rows i32)
    (local $p i32)(local $end i32)
    (local $top v128)(local $sum v128)(local $t v128)(local $n v128)(local $r v128)(local $e v128)
    (if (i32.and (local.get $first)(i32.const 3)) (then unreachable))
    (if (i32.eqz (local.get $rows))(then return))
    (if (i64.gt_u
      (i64.add (i64.extend_i32_u (local.get $first))
        (i64.mul (i64.extend_i32_u (local.get $rows))(i64.const 704)))
      (i64.shl (i64.extend_i32_u (memory.size))(i64.const 16))) (then unreachable))
    (loop $row
      (local.set $end (i32.add (local.get $first)(i32.const 656)))
      (local.set $top (v128.load (local.get $first)))
      ${pass(put('top',op('max',get('top'),'(v128.load (local.get $p))')))}
      ${horizontal('top','max')}
      (local.set $sum (v128.const i32x4 0 0 0 0))
      ${pass(exponential()+put('sum',plus(get('sum'),get('e')))+'(v128.store (local.get $p)(local.get $e))')}
      ${horizontal('sum','add')}
      (local.set $sum (f32x4.div ${vector(1)} (local.get $sum)))
      ${pass('(v128.store (local.get $p)(f32x4.mul (v128.load (local.get $p))(local.get $sum)))')}
      (local.set $first (i32.add (local.get $first)(i32.const 704)))
      (local.set $rows (i32.sub (local.get $rows)(i32.const 1)))
      (br_if $row (local.get $rows))))`;
}

// Welford updates are rounded at each scalar feature before vector affine.
const norm=`(func (export "norm") (param $src i32)(param $g i32)(param $b i32)(param $out i32)
    (param $rows i32)(param $k i32)
    (local $mean f32)(local $ss f32)(local $v f32)(local $delta f32)(local $i i32)
    (local $width i32)(local $avg v128)(local $sd v128)(local $u v128)
    (if (i32.or (i32.le_s (local.get $rows)(i32.const 0))
        (i32.or (i32.le_s (local.get $k)(i32.const 0))(i32.and (local.get $k)(i32.const 3))))
        (then unreachable))
    (local.set $width (i32.shl (local.get $k)(i32.const 2)))
    (loop $row
      (local.set $mean (f32.const 0))
      (local.set $ss (f32.const 0))
      (local.set $i (i32.const 0))
      (loop $moments
        (local.set $v (f32.load (i32.add (local.get $src)(i32.shl (local.get $i)(i32.const 2)))))
        (local.set $i (i32.add (local.get $i)(i32.const 1)))
        (local.set $delta (f32.sub (local.get $v)(local.get $mean)))
        (local.set $mean (f32.add (local.get $mean)
          (f32.div (local.get $delta)(f32.convert_i32_u (local.get $i)))))
        (local.set $ss (f32.add (local.get $ss)
          (f32.mul (local.get $delta)(f32.sub (local.get $v)(local.get $mean)))))
        (br_if $moments (i32.lt_u (local.get $i)(local.get $k))))
      (local.set $avg (f32x4.splat (local.get $mean)))
      (local.set $sd (f32x4.splat (f32.sqrt (f32.add (f32.const 0.00001)
        (f32.div (local.get $ss)(f32.convert_i32_u (local.get $k)))))))
      (local.set $i (i32.const 0))
      (loop $affine
        (local.set $u (f32x4.div (f32x4.sub (v128.load (i32.add (local.get $src)(local.get $i)))
          (local.get $avg))(local.get $sd)))
        (v128.store (i32.add (local.get $out)(local.get $i))
          (f32x4.add (f32x4.mul (local.get $u)(v128.load (i32.add (local.get $g)(local.get $i))))
            (v128.load (i32.add (local.get $b)(local.get $i)))))
        (local.set $i (i32.add (local.get $i)(i32.const 16)))
        (br_if $affine (i32.lt_u (local.get $i)(local.get $width))))
      (local.set $src (i32.add (local.get $src)(local.get $width)))
      (local.set $out (i32.add (local.get $out)(local.get $width)))
      (local.set $rows (i32.sub (local.get $rows)(i32.const 1)))
      (br_if $row (local.get $rows))))`;

export function wavSource() {
  return ['(module (memory (export "memory") 1)', gemm(), waveform,
    gemm(5, 1, false, 128), gemm(5, 1, false, 256), wavGelu(erf), norm,
    wavSoftmax(), wavPosition(), ')'].join('\n');
}
