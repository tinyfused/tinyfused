// SPDX-License-Identifier: MIT AND BSL-1.0
// Correctly rounded FP32 arithmetic for WGSL. A shader compiler may contract
// a product into a sum, reorder sums, and approximate quotients and roots.
// The Phonon reference depends on each rounding step, so every helper seals
// its result. `seal` ORs the bits with a zero that the compiler cannot prove.
// Two XORs in a row would cancel and expose the operands again.
//
// The zero comes from the length of the runtime-sized array `y`, which every
// shader using these helpers must declare with fewer than 2^26 elements.
const f = Math.fround;

// Round first. The decimal form of a float then parses back exactly.
export const literal = value => String(f(value));

// A double as the nearest float and the float nearest to the remainder.
const split = value => [f(value), f(value - f(value))].map(literal);

const [scale, scaleLow] = split(128 / Math.LN2);
const [step, stepLow] = split(0.6931471803691238 / 128);
const stepTail = literal(1.9082149292705878e-10 / 128);
const [slope, slopeLow] = split(1.0000009160804);
const powers = Array.from({ length: 128 }, (_, i) => `vec2f(${split(2 ** (i / 128)).join()})`);

function operations(type, n) {
  const bits = type.replace('f', 'u');
  return `
fn seal${n}(v:${type})->${type}{return bitcast<${type}>(bitcast<${bits}>(v)|${bits}(arrayLength(&y)>>26u));}
fn add${n}(a:${type},b:${type})->${type}{return seal${n}(a+b);}
fn sub${n}(a:${type},b:${type})->${type}{return seal${n}(a-b);}
fn mul${n}(a:${type},b:${type})->${type}{return seal${n}(a*b);}`;
}

export const arithmetic = `${operations('f32', 1)}${operations('vec4f', 4)}
fn div1(a:f32,b:f32)->f32{
  let q=seal1(a/b);
  return seal1(fma(seal1(fma(-q,b,a)),seal1(1./b),q));
}
fn root(v:f32)->f32{
  let s=seal1(sqrt(v));
  let r=seal1(fma(seal1(fma(-s,s,v)),seal1(.5/s),s));
  // Below a power of four the correction ends on a tie and rounds up to a
  // power of two. The exact root is less, so take the float below.
  let bits=bitcast<u32>(r);
  return bitcast<f32>(bits-u32((bits&0x7fffffu)==0u&&fma(-r,r,v)<0.));
}`;

// Unevaluated sums of two floats, for the intermediates that the reference
// computes in FP64: the flow variance and the scalar exponential.
const double = `
fn twoSum(a:f32,b:f32)->vec2f{
  let s=add1(a,b);
  let t=sub1(s,a);
  return vec2f(s,add1(sub1(a,sub1(s,t)),sub1(b,t)));
}
fn twoProduct(a:f32,b:f32)->vec2f{
  let p=mul1(a,b);
  return vec2f(p,seal1(fma(a,b,-p)));
}
fn accumulate(sum:vec2f,v:vec2f)->vec2f{
  let s=twoSum(sum.x,v.x);
  let e=twoSum(sum.y,v.y);
  let t=twoSum(s.x,add1(s.y,e.x));
  return twoSum(t.x,add1(t.y,e.y));
}`;

// The polynomials and argument reductions of expf and fast in rf_exp.js.
// Results below the normal range are zero, because devices may flush them.
// Such a softmax weight or GELU tail is too small to change any FP32 sum.
// expf may differ from rf_exp.js in the last bit on rare inputs. This happened
// for 1 of 4,194,304 samples in [-87, 0].
//
// fast is adapted from xexpf in src/libm/sleefsimdsp.c, shibatch/sleef
// 5a1d179df9cf652951b59010a2d2075372d67f68. See SLEEF-LICENSE.txt.
// Copyright Naoki Shibata and contributors 2010 - 2024.
// Distributed under the Boost Software License, Version 1.0.
export const exponential = `${double}
const powers=array<vec2f,128>(${powers.join()});
fn expf(v:f32)->f32{
  if(v<-87.){return 0.;}
  let scaled=twoProduct(v,${scale});
  let low=seal1(fma(v,${scaleLow},scaled.y));
  let whole=floor(scaled.x);
  let k=whole+select(0.,1.,add1(sub1(scaled.x,whole),low)>=.5);
  let p=twoProduct(k,${step});
  var t=twoSum(sub1(v,p.x),-p.y);
  t=accumulate(t,vec2f(-mul1(k,${stepLow}),-mul1(k,${stepTail})));
  let first=twoProduct(t.x,${slope});
  let second=twoProduct(mul1(.5,t.x),t.x);
  let linear=add1(mul1(t.x,${slopeLow}),t.y);
  let s=accumulate(vec2f(first.x,add1(first.y,linear)),vec2f(second.x,add1(second.y,mul1(t.x,t.y))));
  let n=i32(k);
  let base=powers[n&127];
  let m=twoProduct(base.x,s.x);
  let tail=add1(add1(m.y,mul1(base.x,s.y)),add1(base.y,mul1(base.y,s.x)));
  let r=twoSum(base.x,m.x);
  return add1(r.x,add1(r.y,tail))*bitcast<f32>(u32((n>>7u)+127)<<23u);
}
fn fast(v:f32)->f32{
  if(v<-87.){return 0.;}
  let scaled=mul1(v,${literal(Math.LOG2E)});
  let whole=floor(scaled);
  let n=whole+select(0.,1.,sub1(scaled,whole)>=.5);
  let s=seal1(fma(-n,${literal(1.428606765330187e-6)},seal1(fma(-n,0.693145751953125,v))));
  var u=${literal(0.00019852761761285365)};
  ${[0.00139304355252534, 0.008333360776305199, 0.041666485369205475, 0.1666666716337204, 0.5]
    .map(c => `u=seal1(fma(u,s,${literal(c)}));`).join('\n  ')}
  let r=add1(1.,seal1(fma(mul1(s,s),u,s)));
  return mul1(r,bitcast<f32>(u32(i32(n)+127)<<23u));
}`;

// The exponent stops at 88 to keep the denominator of SiLU finite. Below -88
// this gives v * 6e-39, while the reference reaches negative zero near -88.7.
// An input of negative zero gives positive zero here and negative zero there.
// The next projection hides both. Its sums start at positive zero, and the
// tiny product is far below the rounding of the other terms.
export const activations = `
fn silu(v:f32)->f32{return div1(v,add1(1.,fast(min(-v,88.))));}
fn gelu(v:f32)->f32{
  let z=mul1(abs(v),${literal(Math.SQRT1_2)});
  let t=div1(1.,seal1(fma(z,${literal(0.3275911)},1.)));
  var p=${literal(1.061405429)};
  ${[-1.453152027, 1.421413741, -0.284496736, 0.254829592]
    .map(c => `p=seal1(fma(p,t,${literal(c)}));`).join('\n  ')}
  let erf=seal1(fma(-p,mul1(t,expf(-mul1(z,z))),1.));
  return mul1(.5*v,add1(1.,select(erf,-erf,v<0.)));
}`;
