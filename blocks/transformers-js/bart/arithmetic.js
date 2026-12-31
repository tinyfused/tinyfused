// SPDX-License-Identifier: MIT
// FP32 evaluation order and coefficients from ONNX Runtime 1.30.0 MLAS
// (compute.cpp, erf.cpp, tanh.cpp). See ATTRIBUTION.md for Microsoft's MIT notice.
const f = Math.fround;
const softExp = [
  0.0013780593872070312, 0.008373124524950981, 0.041669536381959915, 0.166664719581604,
  0.49999985098838806, 1, 1,
].map(f);
const erfExp = [1.38319808e-3, 8.37550033e-3, 4.16689515e-2, 1.66664466e-1, 4.99999851e-1, 1, 1].map(f);
const near = [
  -5.99104969e-4, 4.99339588e-3, -2.67667342e-2, 1.12818025e-1, -3.76124859e-1, 1.28379151e-1,
].map(f);
const far = [
  1.7294893e-5, -3.8320868e-4, 3.88393435e-3, -2.42545605e-2, 1.06777847e-1, 6.34846687e-1,
  1.28717512e-1,
].map(f);

const numerator = [
  -2.76076847742355e-16, 2.00018790482477e-13, -8.60467152213735e-11, 5.12229709037114e-8,
  1.48572235717979e-5, 6.37261928875436e-4, 4.89352455891786e-3,
].map(f);
const denominator = [
  1.19825839466702e-6, 1.18534705686654e-4, 2.268434632439e-3, 4.89352518554385e-3,
].map(f);

// Node on ARM64 fuses the product and sum. ORT Web WASM rounds both.
export function arithmetic(fused) {
  function madd(a, b, c) {
    return f((fused ? a * b : f(a * b)) + c);
  }
  function polynomial(x, coefficients) {
    let y = coefficients[0];
    for (let i = 1; i < coefficients.length; i++) y = madd(y, x, coefficients[i]);
    return y;
  }
  function exp(x, coefficients) {
    const m = madd(x, f(Math.LOG2E), 12582912) - 12582912;
    // A biased FP32 exponent of zero flushes masked keys to exact zero.
    if (m <= -127) return 0;
    const r = madd(m, f(-1.42860677e-6), madd(m, f(-0.693145752), x));
    return f(polynomial(r, coefficients) * 2 ** m);
  }
  function tanh(value) {
    const x = Math.max(-9, Math.min(9, value));
    const square = f(x * x);
    return f(x * polynomial(square, numerator)) / polynomial(square, denominator);
  }
  function gelu(value) {
    const x = Math.min(f(3.925), Math.abs(f(value * f(Math.SQRT1_2))));
    const erf =
      x <= 0.921875
        ? madd(polynomial(f(x * x), near), x, x)
        : f(1 - exp(-madd(polynomial(x, far), x, x), erfExp));
    return 0.5 * value * f(1 + Math.sign(value) * erf);
  }
  function softmax(p) {
    const max = Math.max(...p);
    const lanes = new Float32Array(4);
    const end = p.length - (p.length % 4);
    for (let i = 0; i < p.length; i++) {
      p[i] = exp(f(p[i] - max), softExp);
      if (i < end) lanes[i % 4] += p[i];
    }
    const [a, b, c, d] = lanes;
    let sum = fused ? f(f(a + b) + f(c + d)) : f(f(a + c) + f(b + d));
    for (let i = end; i < p.length; i++) sum = f(sum + p[i]);
    const scale = f(1 / sum);
    for (let i = 0; i < p.length; i++) p[i] *= scale;
  }

  function norm(x, [scale, bias]) {
    const y = new Float32Array(x.length);
    for (let start = 0; start < x.length; start += 1024) {
      // Welford's recurrence rounds each update to the running mean.
      let mean = 0,
        m2 = 0;
      for (let i = 0; i < 1024; i++) {
        const value = x[start + i];
        const delta = f(value - mean);
        mean = f(mean + f(delta / (i + 1)));
        m2 = madd(delta, f(value - mean), m2);
      }
      const sd = f(Math.sqrt(f(m2 / 1024 + f(1e-5))));
      for (let i = 0; i < 1024; i++) {
        const z = f(f(x[start + i] - mean) / sd);
        y[start + i] = madd(z, scale[i], bias[i]);
      }
    }
    return y;
  }
  return { panel: 256, madd, gelu, tanh, softmax, norm };
}
