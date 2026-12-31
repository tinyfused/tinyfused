// SPDX-License-Identifier: MIT
import { checkedLayout } from './encoder_layout.js';
import { bindings, point, product, projection, sums } from './gpu_matrix.js';

export function norm(rows, n, activation, epsilon) {
  return point(
    ['x', 'w', 'b'],
    rows,
    `
    let start=i*${n}u;
    var mean=0.0;
    for(var j=0u;j<${n}u;j++){mean+=x[start+j];}
    mean/=${n}.0;
    var ss=0.0;
    for(var j=0u;j<${n}u;j++){
      let d=x[start+j]-mean;
      ss+=d*d;
    }
    let scale=inverseSqrt(ss/${n}.0+${epsilon});
    for(var j=0u;j<${n}u;j++){
      let v=(x[start+j]-mean)*scale*w[j]+b[j];
      y[start+j]=${activation ? 'gelu(v)' : 'v'};
    }`,
  );
}

export function rms(rows, n, epsilon, blocks) {
  return point(
    ['x', 'w'],
    rows,
    `
    let start=i*${n}u;
    var ss=0.0;
    ${sums(n, { ss: '+=x[start+j]*x[start+j]' }, blocks)}
    let scale=inverseSqrt(ss/${n}.0+${epsilon});
    for(var j=0u;j<${n}u;j++){y[start+j]=x[start+j]*scale*w[j];}`,
  );
}

// The same block sum for a row of 64 runs of 64 values, with one thread per run.
// The result has the same bits. A single thread takes longer for such a row than
// a projection for all of its columns.
const runThreads = 64, runLength = 64;
function wideRms(n, epsilon) {
  return `${bindings(['x', 'w'])}
    var<workgroup> parts:array<f32,${runThreads}>;
    @compute @workgroup_size(${runThreads})
    fn main(@builtin(workgroup_id) row:vec3<u32>,@builtin(local_invocation_index) at:u32){
      let first=at*${runLength}u;
      let start=row.x*${n}u+first;
      var part=0.0;
      for(var j=0u;j<${runLength}u;j++){part+=x[start+j]*x[start+j];}
      parts[at]=part;
      workgroupBarrier();
      var ss=0.0;
      for(var j=0u;j<${runThreads}u;j++){ss+=parts[j];}
      let scale=inverseSqrt(ss/${n}.0+${epsilon});
      for(var j=0u;j<${runLength}u;j++){y[start+j]=x[start+j]*scale*w[first+j];}
    }`;
}

// Channel j of a head pairs with the one half a head away. The tables hold
// one row of full head width per token.
function rotary(tokens, width, depth) {
  const half = depth / 2;
  return point(['x', 'cosine', 'sine'], tokens * width, `
  let t = i / ${width}u * ${depth}u + i % ${depth}u;
  let pair = x[i ^ ${half}u];
  y[i] = x[i] * cosine[t] + select(-pair, pair, i % ${depth}u >= ${half}u) * sine[t];`);
}

// Bounding the exponent avoids nonfinite results on Metal at large magnitude.
function swiglu(size) {
  return point(['gate', 'up'], size / 4, `
  y[i] = gate[i] / (vec4f(1.) + exp(clamp(-gate[i], vec4f(-80.), vec4f(80.)))) * up[i];`, true);
}

// A causal row ends at its own token. The later weights are exact zeros.
export function softmax(rows, columns, causal = false, blocks = false) {
  const end = causal ? `(i%${columns}u+1u)` : `${columns}u`;
  const zeros = causal ? `for(var j=${end};j<${columns}u;j++){y[r+j]=0.0;}` : '';
  // A serial sum runs along with the exponentials. A sum in blocks needs its own loop.
  const serialSum = blocks ? '' : 'sum+=v;';
  const blockSum = blocks ? sums(columns, { sum: '+=y[r+j]' }, blocks, end) : '';
  return point(
    ['x'],
    rows,
    `
    let r=i*${columns}u;
    var top=x[r];
    for(var j=1u;j<${end};j++){top=max(top,x[r+j]);}
    var sum=0.0;
    for(var j=0u;j<${end};j++){
      let v=exp(x[r+j]-top);
      y[r+j]=v;
      ${serialSum}
    }
    ${blockSum}
    for(var j=0u;j<${end};j++){y[r+j]/=sum;}
    ${zeros}`,
  );
}

export function encoder({ allocate, constant, dispatch }, layout) {
  const { tokens, depth, width, keyWidth, causal, epsilon, blocks } = checkedLayout(layout);
  const tiles = Math.ceil(tokens / 16);
  const rowsInTail = tokens % 16 ? tokens : undefined;
  function emit(size, code, inputs, x = Math.ceil(size / 64), y = 1, z = 1) {
    const out = allocate(size);
    dispatch(code, [...inputs, out], x, y, z);
    return out;
  }
  const transposeKeys = point(
    ['x'],
    tokens * keyWidth,
    `
    let channel=i/${tokens}u;
    y[i]=${1 / Math.sqrt(depth)}*x[(i%${tokens}u)*${keyWidth}u+channel];`,
  );
  return {
    emit,
    allocate,
    constant,
    // The residual stream can be narrower than the attention heads.
    add(a, b, n = width) {
      return emit(tokens * n, point(['a', 'b'], tokens * n, 'y[i]=a[i]+b[i];'), [a, b]);
    },
    swiglu(gate, up, n = width) {
      return emit(tokens * n, swiglu(tokens * n), [gate, up], Math.ceil((tokens * n) / 256));
    },
    linear: projection(emit, blocks),
    norm(x, [w, b], rows, act) {
      return emit(
        rows * w.length,
        norm(rows, w.length, act, epsilon),
        [x, w, b],
        Math.ceil(rows / 64),
      );
    },
    rms(x, w, rows) {
      const n = w.length;
      if (blocks && n === runThreads * runLength) return emit(rows * n, wideRms(n, epsilon), [x, w], rows);
      return emit(rows * n, rms(rows, n, epsilon, blocks), [x, w], Math.ceil(rows / 64));
    },
    rotary(x, tables, n = width) {
      return emit(tokens * n, rotary(tokens, n, depth), [x, ...tables]);
    },
    attention(q, k, v) {
      const heads = width / depth;
      const rows = heads * tokens;
      const keys = emit(keyWidth * tokens, transposeKeys, [k]);
      const scores = emit(
        rows * tokens,
        product(depth, tokens, null, { mode: 'scores', rows: rowsInTail, ...layout }),
        [q, keys],
        tiles,
        tiles,
        heads,
      );
      const weights = emit(
        rows * tokens,
        softmax(rows, tokens, causal, blocks),
        [scores],
        Math.ceil(rows / 64),
      );
      return emit(
        tokens * width,
        product(tokens, depth, null, { mode: 'context', rows: rowsInTail, ...layout }),
        [weights, v],
        depth / 16,
        tiles,
        heads,
      );
    },
  };
}
