// SPDX-License-Identifier: MIT
// One workgroup owns an independent stream. Only the caller carries state
// between calls. All dimensions below come from the digest-checked export.
import { activationCoefficients } from './vad_core.js';

function polynomial(coefficients) {
  return Array.from(coefficients, x => `f32(${x})`)
    .reduce((acc, next) => `(product(${acc}, square) + ${next})`);
}

const activationDivision = `// Round the quotient of the bounded activation polynomials to nearest
// even. WGSL permits an approximate division on the target device.
fn ratio32(x: f32, divisor: f32) -> f32 {
  let bits = bitcast<u32>(x);
  let d = bitcast<u32>(divisor);
  let fraction = 0x7fffffu;
  let unit = 0x800000u;
  let top = (bits & fraction) | unit;
  let bottom = (d & fraction) | unit;
  let shift = select(0u, 1u, top < bottom);
  let exponent = i32((bits >> 23u) & 255u) - i32(d >> 23u) + 127 - i32(shift);
  if (exponent <= 0 || x == 0.0) { return 0.0; }
  var remainder = (top << shift) - bottom;
  var mantissa = 0u;
  for (var j = 0u; j < 23u; j++) {
    remainder <<= 1u;
    let take = remainder >= bottom;
    mantissa = (mantissa << 1u) + select(0u, 1u, take);
    remainder -= select(0u, bottom, take);
  }
  let twice = 2u * remainder;
  let up = twice > bottom || (twice == bottom && (mantissa & 1u) != 0u);
  let mag = (u32(exponent) << 23u) + mantissa + select(0u, 1u, up);
  return bitcast<f32>((bits & 0x80000000u) | mag);
}`;

function activation(name, limit, numerator, denominator, result) {
  return `
fn ${name}(value: f32) -> f32 {
  let x = clamp(value, -${limit}.0, ${limit}.0);
  let square = x * x;
  let ratio = ratio32(product(x, ${polynomial(numerator)}), ${polynomial(denominator)});
  return ${result};
}`;
}

function activations() {
  const { sigmoidP, sigmoidQ, tanhP, tanhQ } = activationCoefficients;
  return activation('logistic', 18, sigmoidP, sigmoidQ, 'clamp(0.5 + ratio, 0.0, 1.0)')
    + activation('hyperbolic', 9, tanhP, tanhQ, 'ratio');
}

// Transpose [out, in] so adjacent threads read adjacent output weights.
function parameters() {
  const parts = [];
  let size = 0;
  function add(data, rows = 1) {
    const offset = size;
    size += data.length;
    const columns = data.length / rows;
    const part = new Float32Array(data.length);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++) part[c * rows + r] = data[r * columns + c];
    }
    parts.push({ part, offset });
    return `${offset}u`;
  }
  function finish() {
    const weights = new Float32Array(size);
    for (const { part, offset } of parts) weights.set(part, offset);
    return weights;
  }
  return { add, finish };
}

function spectrum({ stft: { F, K, S, w }, padRight }, add) {
  const base = add(w, 2 * F);
  return `
  var width = (n + ${padRight}u - ${K}u) / ${S}u + 1u;
  for (var index = lane; index < width * ${F}u; index += 128u) {
    let frame = index / ${F}u;
    let bin = index % ${F}u;
    var re = 0.0;
    var im = 0.0;
    for (var k = 0u; k < ${K}u; k++) {
      let at = frame * ${S}u + k;
      let sample = input[stream * n + select(at, 2u * n - 2u - at, at >= n)];
      let pos = ${base} + k * ${2 * F}u + bin;
      re += product(sample, weights[pos]);
      im += product(sample, weights[pos + ${F}u]);
    }
    a[bin * width + frame] = root32(product(re, re) + product(im, im));
  }
  workgroupBarrier();`;
}

function convolution({ w, b, ci, co, stride }, add, src, dst) {
  const matrix = add(w, co), bias = add(b);
  return `
  {
    let steps = (width - 1u) / ${stride}u + 1u;
    for (var index = lane; index < steps * ${co}u; index += 128u) {
      let step = index / ${co}u;
      let channel = index % ${co}u;
      var sum = 0.0;
      for (var k = 0u; k < ${ci * 3}u; k++) {
        let t = step * ${stride}u + (k % 3u) - 1u;
        if (t < width) {
          sum += product(${src}[(k / 3u) * width + t], weights[${matrix} + k * ${co}u + channel]);
        }
      }
      ${dst}[channel * steps + step] = max(0.0, sum + weights[${bias} + channel]);
    }
    width = steps;
  }
  workgroupBarrier();`;
}

function recurrent({ W, R, bias, I, H }, add) {
  const input = add(W, 4 * H), hidden = add(R, 4 * H), biases = add(bias);
  return `
  let state = n * batch + stream * 128u;
  let cell = state + batch * 128u;
  var gates: array<f32, 4>;
  for (var g = 0u; g < 4u; g++) {
    let row = g * 128u + lane;
    var u = 0.0;
    var v = 0.0;
    for (var k = 0u; k < ${I}u; k++) {
      let at = k * 512u + row;
      u += product(a[k], weights[${input} + at]);
      v += product(input[state + k], weights[${hidden} + at]);
    }
    gates[g] = (u + v) + weights[${biases} + row];
  }
  // ONNX orders gates as input, output, forget, cell.
  let update = product(logistic(gates[0]), hyperbolic(gates[3]));
  let c = product(logistic(gates[2]), input[cell + lane]) + update;
  let h = product(logistic(gates[1]), hyperbolic(c));
  let out = batch + stream * 128u + lane;
  result[out] = h;
  result[out + batch * 128u] = c;
  b[lane] = max(0.0, h);
  workgroupBarrier();`;
}

function score({ w, b }, add) {
  const base = add(w);
  return `
  if (lane == 0u) {
    var sum = product(b[0], weights[${base}]);
    for (var k = 1u; k < 125u; k += 4u) {
      var group = 0.0;
      for (var j = 0u; j < 4u; j++) {
        group = rounded(group + product(b[k + j], weights[${base} + k + j]));
      }
      sum = rounded(sum + group);
    }
    for (var k = 125u; k < 128u; k++) {
      sum = rounded(sum + product(b[k], weights[${base} + k]));
    }
    result[stream] = logistic(sum + f32(${b}));
  }`;
}

export function sileroProgram(branch) {
  const { add, finish } = parameters();
  const code = `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
var<workgroup> a: array<f32, 516>;
var<workgroup> b: array<f32, 516>;

// Stream two bits per digit of the positive FP32 radicand. The residual
// is integral, so rounding up at (root + 0.5)^2 means remainder > root.
fn root32(x: f32) -> f32 {
  let bits = bitcast<u32>(x);
  let exp = bits >> 23u;
  if (exp == 0u) { return 0.0; }
  let unit = 0x800000u;
  let odd = (exp + 127u) & 1u;
  var word = ((bits & 0x7fffffu) | unit) << (7u + odd);
  var root = 0u;
  var remainder = 0u;
  for (var j = 0u; j < 24u; j++) {
    remainder = (remainder << 2u) | (word >> 30u);
    word <<= 2u;
    let trial = (root << 2u) + 1u;
    let take = remainder >= trial;
    remainder -= select(0u, trial, take);
    root = (root << 1u) + select(0u, 1u, take);
  }
  let exponent = (exp + 127u) >> 1u;
  return bitcast<f32>((exponent << 23u) + root - unit + select(0u, 1u, remainder > root));
}

// Make binary32 rounding visible before the next operation. Metal may
// otherwise contract multiply-adds or reassociate the decoder reduction.
fn rounded(p: f32) -> f32 {
  return select(0.0, p, (bitcast<u32>(p) & 0x7f800000u) != 0u);
}
fn product(x: f32, y: f32) -> f32 { return rounded(x * y); }
${activationDivision}
${activations()}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32,
        @builtin(workgroup_id) id: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
  let stream = id.x;
  let batch = grid.x;
  let n = arrayLength(&input) / batch - 256u;
  ${spectrum(branch, add)}
  ${branch.enc.map((layer, i) => convolution(layer, add, i % 2 ? 'b' : 'a', i % 2 ? 'a' : 'b')).join('')}
  ${recurrent(branch.lstm, add)}
  ${score(branch.dec, add)}
}`;
  return { code, weights: finish() };
}
