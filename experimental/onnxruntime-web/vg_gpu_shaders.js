// SPDX-License-Identifier: MIT
function bindings(names, type, outputs = 1) {
  return names.split(' ').map((name, i, all) =>
    `@group(0) @binding(${i}) var<storage,${i < all.length - outputs ? 'read' : 'read_write'}> ${name}:array<${type}>;`,
  ).join('\n');
}

// Abramowitz and Stegun 7.1.26 at abs(x)/sqrt(2).
const gelu = `
fn gelu(x:vec4f) -> vec4f {
  let t = vec4f(1.) / (vec4f(1.) + 0.231641886 * abs(x));
  let p = vec4f(0.254829592) + t * (vec4f(-0.284496736) + t * (vec4f(1.421413741) +
          t * (vec4f(-1.453152027) + t * 1.061405429)));
  let tail = 0.5 * t * p * exp(-0.5 * x * x);
  return x * select(vec4f(1.) - tail, tail, x < vec4f(0.));
}`;

// A 64x64 tile uses 8 KiB for 16 columns of X and 16 rows of W.
// Weights stay in ONNX [K,N] order. Each invocation owns 8 rows x 4
// columns and applies LayerScale after the bias on the residual paths.
export function dense(k, n, j) {
  const residual = j === 1 || j === 3;
  const finish = residual ? 'v * gamma[col] + skip[dst]' : j === 2 ? 'gelu(v)' : 'v';
  return `
${bindings(residual ? 'x w b skip gamma y' : 'x w b y', 'vec4f')}
${j === 2 ? gelu : ''}
var<workgroup> sx:array<vec4f,256>;
var<workgroup> sw:array<vec4f,256>;
@compute @workgroup_size(16,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) id:vec3u,
        @builtin(local_invocation_index) tid:u32) {
  let col = g.x * 16u + id.x;
  let row = g.y * 64u;
  var acc:array<vec4f,8>;
  for (var start = 0u; start < ${k / 4}u; start += 4u) {
    let a = (row + tid / 4u) * ${k / 4}u + start + tid % 4u;
    let b0 = (start * 4u + id.y) * ${n / 4}u + col;
    sx[tid] = x[a];
    sx[tid + 128u] = x[a + ${32 * k / 4}u];
    sw[tid] = w[b0];
    sw[tid + 128u] = w[b0 + ${8 * n / 4}u];
    workgroupBarrier();
    for (var t = 0u; t < 4u; t++) {
      let i = t * 64u + id.x;
      let w0 = sw[i];
      let w1 = sw[i + 16u];
      let w2 = sw[i + 32u];
      let w3 = sw[i + 48u];
      for (var r = 0u; r < 8u; r++) {
        let v = sx[(r * 8u + id.y) * 4u + t];
        acc[r] = fma(vec4f(v.x), w0, acc[r]);
        acc[r] = fma(vec4f(v.y), w1, acc[r]);
        acc[r] = fma(vec4f(v.z), w2, acc[r]);
        acc[r] = fma(vec4f(v.w), w3, acc[r]);
      }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < 8u; r++) {
    let dst = (row + r * 8u + id.y) * ${n / 4}u + col;
    let v = acc[r] + b[col];
    y[dst] = ${finish};
  }
}`;
}

// All 64 lanes must read the result before the next use of the scratch.
function reduction(type, max = false) {
  return `
var<workgroup> part:array<${type},64>;
fn reduce(lane:u32, value:${type}${max ? ', peak:bool' : ''}) -> ${type} {
  part[lane] = value;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lane < s) {
      let a = part[lane];
      let rhs = part[lane + s];
      part[lane] = ${max ? 'select(a + rhs, max(a,rhs), peak)' : 'a + rhs'};
    }
    workgroupBarrier();
  }
  let total = part[0];
  workgroupBarrier();
  return total;
}`;
}

export function norm(dino) {
  return `
${bindings('x w b y', 'vec4f')}
${reduction('f32')}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
  let base = g.x * 256u + lane;
  var sum = vec4f();
  for (var i = 0u; i < 256u; i += 64u) { sum += x[base + i]; }
  let mean = vec4f(reduce(lane, dot(sum, vec4f(1.))) / 1024.);
  var ss = 0.;
  for (var i = 0u; i < 256u; i += 64u) {
    let z = x[base + i] - mean;
    ss += dot(z,z);
  }
  let inv = inverseSqrt(reduce(lane, ss) / 1024. + ${dino ? '1e-6' : '1e-5'});
  for (var i = 0u; i < 256u; i += 64u) {
    y[base + i] = (x[base + i] - mean) * inv * w[lane + i] + b[lane + i];
  }
}`;
}

// Q and K are normalized per head. The lookup already includes the
// rotation sign. Global attention still resets position at the second view.
const rotate = `
  let centered = pair - reduce(lane, pair) / 64.;
  let inv = inverseSqrt(reduce(lane, centered * centered) / 64. + vec2f(1e-5));
  let z = centered * inv * vec2f(w[lane], w[64u + lane]) + vec2f(b[lane], b[64u + lane]);
  part[lane] = z;
  workgroupBarrier();
  let pos = g.x % 192u * 64u + lane;
  pair = z * cs[pos] + part[lane ^ 16u] * sn[pos];`;

// Produce [batch*16, tokens, 64] for Q and V, transposing K for GEMM.
export function pack(dino, tokens) {
  return `
${bindings(dino ? 'x q k v' : 'x w b cs sn q k v', 'f32', 3)}
${dino ? '' : reduction('vec2f')}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
  let src = g.x * 3072u + g.y * 64u + lane;
  let head = (g.x / ${tokens}u * 16u + g.y) * ${tokens * 64}u;
  let token = g.x % ${tokens}u;
  var pair = vec2f(x[src], x[src + 1024u]);
  ${dino ? '' : rotate}
  q[head + token * 64u + lane] = pair.x;
  k[head + lane * ${tokens}u + token] = pair.y;
  v[head + token * 64u + lane] = x[src + 2048u];
}`;
}

export function softmax(tokens) {
  return `
${bindings('scores', 'f32')}
${reduction('f32', true)}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
  let base = (g.y * ${tokens}u + g.x) * ${tokens}u + lane;
  var top = scores[base];
  for (var j = 64u; j < ${tokens}u; j += 64u) { top = max(top, scores[base + j]); }
  top = reduce(lane, top, true);
  var sum = 0.;
  for (var j = 0u; j < ${tokens}u; j += 64u) {
    let p = exp((scores[base + j] - top) * 0.125);
    sum += p;
    scores[base + j] = p;
  }
  let inv = 1. / reduce(lane, sum, false);
  for (var j = 0u; j < ${tokens}u; j += 64u) { scores[base + j] *= inv; }
}`;
}
