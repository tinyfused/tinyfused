// SPDX-License-Identifier: MIT AND BSL-1.0
const F = Math.fround;

// Both softmax and GELU pass nonpositive values. Below -104 the float32
// result is zero. Keep the powers in double precision for subnormal outputs.
// Coerce indices to integers so a maximum score never indexes the table with -0.
const powers = Float64Array.from({ length: 152 }, (_, i) => 2 ** -i);
const fractions = Float64Array.from({ length: 128 }, (_, i) => 2 ** (i / 128));

// Scalar expf for GELU, softmax remainders and rescaling. Split log(2)/128
// into high and low parts before evaluating the residual polynomial.
export function expf(x) {
  if (x < -104) return 0;
  const k = Math.round(x * (128 / Math.LN2));
  const t = (x - k * (0.6931471803691238 / 128)) - k * (1.9082149292705878e-10 / 128);
  const scale = powers[-(k >> 7) | 0] * fractions[k & 127];
  return F(scale * (1 + t * (1.0000009160804 + t * 0.5)));
}

// Adapted from xexpf in src/libm/sleefsimdsp.c, shibatch/sleef
// 5a1d179df9cf652951b59010a2d2075372d67f68. See SLEEF-LICENSE.txt.
// Copyright Naoki Shibata and contributors 2010 - 2024.
// Distributed under the Boost Software License, Version 1.0.
export function fast(x) {
  if (x < -104) return 0;
  const n = Math.round(F(x * F(Math.LOG2E)));
  const s = F(F(x - n * 0.693145751953125) - n * F(1.428606765330187e-6));
  let u = F(0.00019852761761285365);
  u = F(u * s + F(0.00139304355252534));
  u = F(u * s + F(0.008333360776305199));
  u = F(u * s + F(0.041666485369205475));
  u = F(u * s + F(0.1666666716337204));
  u = F(u * s + 0.5);
  // SiLU also calls fast with positive arguments.
  const scale = n > 0 ? 2 ** n : powers[-n | 0];
  return F(F(1 + F(F(s * s) * u + s)) * scale);
}
