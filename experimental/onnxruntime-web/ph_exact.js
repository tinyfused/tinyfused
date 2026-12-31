// SPDX-License-Identifier: MIT
import { arithmetic, activations, exponential } from './ph_arith.js';
import { graph } from './gpu_graph.js';
import { geluInPlace } from './rf_attention.js';
import { expf, fast } from './rf_exp.js';

const f = Math.fround;
const count = 256;

// Rows of the arguments a, b and c in [-4, 4).
function samples() {
  const data = new Float32Array(count * 3);
  let seed = 41;
  for (let i = 0; i < data.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    data[i] = seed / 2 ** 29 - 4;
  }
  // Just below a power of four, a corrected root falls on a rounding tie.
  data[0] = 4 - 2 ** -22;
  return data;
}

function gelu(x) {
  const data = Float32Array.of(x);
  geluInPlace(data, 0, 1);
  return data[0];
}

// The same arithmetic for one float and for four lanes. An unfused product
// would make the first case zero. The last case is the zero bias and residual
// of a projection, where barriers in a row must not cancel.
const both = (n, zero) => [
  [`fma(a,b,-mul${n}(a,b))`, (a, b) => a * b - f(a * b)],
  [`add${n}(mul${n}(a,b),c)`, (a, b, c) => f(f(a * b) + c)],
  [`sub${n}(add${n}(a,b),a)`, (a, b) => f(f(a + b) - a)],
  [`add${n}(sub${n}(a,b),b)`, (a, b) => f(f(a - b) + b)],
  [`add${n}(add${n}(a,b),add${n}(c,b))`, (a, b, c) => f(f(a + b) + f(c + b))],
  [`add${n}(add${n}(${zero},add${n}(add${n}(a,c),add${n}(abs(b),abs(a)))),b)`,
    (a, b, c) => f(f(f(a + c) + f(Math.abs(b) + Math.abs(a))) + b)],
];

const scalars = [
  ...both(1, '0.'),
  ['div1(a,b)', (a, b) => f(a / b)],
  ['root(abs(a))', a => f(Math.sqrt(Math.abs(a)))],
  ['fast(4.*a)', a => fast(4 * a)],
  ['expf(-4.*abs(a))', a => expf(-4 * Math.abs(a))],
  ['silu(4.*a)', a => f(4 * a / f(1 + fast(-4 * a)))],
  ['gelu(a)', gelu],
];
const cases = [...scalars, ...both(4, 'vec4f(0.)')];

function evaluate([code], j) {
  const lanes = j < scalars.length ? [0] : [0, 1, 2, 3];
  const load = at => {
    const parts = lanes.map(lane => `x[((i+${lane}u)&${count - 1}u)+${at * count}u]`);
    return parts.length === 1 ? parts[0] : `vec4f(${parts.join()})`;
  };
  return `{
    let a=${load(0)};
    let b=${load(1)};
    let c=${load(2)};
    let v=${code};
    y[i+${j * count}u]=v${lanes.length === 1 ? '' : '[i&3u]'};
  }`;
}

export const shader = `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
${arithmetic}${exponential}${activations}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  ${cases.map(evaluate).join('\n  ')}
}`;

export function expected() {
  const data = samples(), out = new Float32Array(count * cases.length);
  for (const [j, [, reference]] of cases.entries())
    for (let i = 0; i < count; i++) {
      const lane = j < scalars.length ? 0 : i % 4, row = (i + lane) % count;
      out[j * count + i] = reference(data[row], data[row + count], data[row + 2 * count]);
    }
  return out;
}

// WGSL lets an implementation split fma and round quotients loosely. Decide
// on this device, before creating the plan, whether the kernels can follow
// the reference. Otherwise the session stays with ORT.
export async function exact(device) {
  const check = await graph(device, ({ allocate, dispatch }) => {
    const input = allocate(3 * count), output = allocate(count * cases.length);
    dispatch(shader, [input, output], count / 64, 1);
    return { input, output };
  });
  try {
    const actual = await check.predict(samples()), reference = expected();
    return reference.every((v, i) => v === actual[i]);
  } finally {
    check.dispose();
  }
}
