// SPDX-License-Identifier: MIT
export const gelu = `
fn gelu(x:f32) -> f32 {
  let t = 1.0 / (1.0 + 0.231641886 * abs(x));
  let tail = t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
  let cdf = 0.5*tail*exp(-0.5*x*x);
  return x*select(1.0-cdf,cdf,x<0.0);
}`;

export function bindings(inputs, vector = false) {
  const values = vector ? 'vec4<f32>' : 'f32';
  return [...inputs, 'y']
    .map(
      (name, i) =>
        `@group(0) @binding(${i}) var<storage,${name === 'y' ? 'read_write' : 'read'}> ${name}:array<${values}>;`,
    )
    .join('\n');
}

export function point(inputs, count, body, vector = false) {
  return `${bindings(inputs, vector)}
    ${body.includes('gelu(') ? gelu : ''}
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) id:vec3<u32>){
      let i=id.x;
      if(i>=${count}u){return;}
      ${body}
    }`;
}

// PyTorch's tanh approximation as a sigmoid. Bounding the exponent avoids
// nonfinite results on Metal at large magnitude.
export const smoothGelu = `
fn smoothGelu(z:vec4f) -> vec4f {
  let t = -1.5957691216 * z * (vec4f(1.) + 0.044715 * z * z);
  return z / (vec4f(1.) + exp(clamp(t, vec4f(-80.), vec4f(80.))));
}`;

const helpers = { gelu, smoothGelu };

const epilogue = {
  gelu: 'vec4<f32>(gelu(v.x),gelu(v.y),gelu(v.z),gelu(v.w))',
  smoothGelu: 'smoothGelu(v)',
  tanh: 'tanh(v)',
};

// Add up `count` steps in FP32. The rounding error of a serial sum grows with
// its length. With `blocks` the loop therefore sums runs of about the square
// root of the count and adds up the runs. `step` writes the body for step j
// under the names of its totals. `end` can stop earlier than the count.
//
// The totals of a run are declared before the loop, and `accRun=T();` sets them
// to zero at the start of each run. The shorter form, `var accRun:T;` inside the
// loop without a value, should do the same by the WGSL rules. In Chrome 159 on
// an RTX 3090 it kept the total of the run before, and the results were wrong.
function accumulate(count, type, names, step, blocks, end = `${count}u`) {
  if (!blocks) return `for(var j=0u;j<${end};j++){${step((name) => name)}}`;
  const run = Math.ceil(Math.sqrt(count)) + 'u', part = (name) => name + 'Run';
  return `${names.map((name) => `var ${part(name)}:${type};`).join('')}
      for(var base=0u;base<${end};base+=${run}){
        ${names.map((name) => `${part(name)}=${type}();`).join('')}
        for(var j=base;j<min(base+${run},${end});j++){${step(part)}}
        ${names.map((name) => `${name}+=${part(name)};`).join('')}
      }`;
}

// The same for scalars. `terms` maps each total to its update in step j.
export const sums = (count, terms, blocks, end) => accumulate(count, 'f32', Object.keys(terms),
  (total) => Object.entries(terms).map(([name, term]) => `${total(name)}${term};`).join(''), blocks, end);

// A thread owns a 4x4 output tile. A score tile may end at any vec4.
// The optional row count guards a partial tile. For attention, z selects a head.
// Strides count vec4 elements in interleaved features or head-major scores.
export function strides(k, n, { mode, tokens, depth, width, keyWidth = width, inputRows, inputStride = k }) {
  if (mode === 'batched')
    return [k / 4, (inputRows * k) / 4, n / 4, (k * n) / 4, n / 4, (inputRows * n) / 4];
  // Grouped windows advance by one n-channel frame. The output
  // interleaves groups in a single width-channel feature row.
  if (mode === 'grouped')
    return [n / 4, (inputRows * n) / 4, n / 4, (k * n) / 4, width / 4, n / 4];
  if (mode === 'scores')
    return [
      width / 4,
      depth / 4,
      tokens / 4,
      (depth * tokens) / 4,
      tokens / 4,
      (tokens * tokens) / 4,
    ];
  if (mode === 'context')
    return [tokens / 4, (tokens * tokens) / 4, keyWidth / 4, depth / 4, width / 4, depth / 4];
  // Overlapping windows advance by fewer channels than they read.
  return [inputStride / 4, 0, n / 4, 0, n / 4, 0];
}

// Consecutive query heads read the same key or value head.
function sharedHead({ width, keyWidth = width }) {
  return keyWidth === width ? 'id.z' : 'id.z/' + width / keyWidth + 'u';
}

export function product(k, n, activation, options = {}) {
  const { rows, blocks, mode = 'linear' } = options;
  const tail = rows ? 'if(id.y*4u+r>=' + rows + 'u){continue;}' : '';
  // Attention scores and context have no bias.
  const bias = { linear: '+b[id.x]', grouped: `+b[id.z*${n / 4}u+id.x]` }[mode] ?? '';
  const [aStride, aBase, bStride, bBase, yStride, yBase] = strides(k, n, options);
  const value = epilogue[activation] ?? 'v';
  // Only a matrix adds up in one statement.
  const tile = blocks ? 'mat4x4<f32>' : 'array<vec4<f32>,4>';
  const step = (total) => `
        let at=right+j*4u*${bStride}u;
        let w0=w[at];
        let w1=w[at+${bStride}u];
        let w2=w[at+${2 * bStride}u];
        let w3=w[at+${3 * bStride}u];
        for(var r=0u;r<4u;r++){
          ${tail}
          let a=x[left+r*${aStride}u+j];
          ${total('acc')}[r]+=a.x*w0+a.y*w1+a.z*w2+a.w*w3;
        }
      `;
  return `${bindings(bias ? ['x', 'w', 'b'] : ['x', 'w'], true)}
    ${helpers[activation] ?? ''}
    @compute @workgroup_size(4,4)
    fn main(@builtin(global_invocation_id) id:vec3<u32>){
      ${n % 16 ? 'if(id.x>=' + n / 4 + 'u){return;}' : ''}
      let left=id.z*${aBase}u+id.y*4u*${aStride}u;
      let right=${sharedHead(options)}*${bBase}u+id.x;
      let dest=id.z*${yBase}u+id.y*4u*${yStride}u+id.x;
      var acc:${tile};
      ${accumulate(k / 4, tile, ['acc'], step, blocks)}
      for(var r=0u;r<4u;r++){
        ${tail}
        let v=acc[r]${bias};
        y[dest+r*${yStride}u]=${value};
      }
    }`;
}

// A projection that sums in blocks. A group of 8x8 threads owns 32 rows and 32
// columns. It copies 32 channels of both matrices at a time, so that its
// threads read the large weight matrix from memory once for all rows. The sum
// over these channels is the innermost of three.
function tiled(k, n, activation, rows) {
  const tile = 'mat4x4<f32>', guard = n % 32 ? `if(id.x<${n / 4}u)` : '';
  const step = (total) => `
        for(var r=0u;r<4u;r++){
          if(top+r<${rows}u){left[at.y*4u+r][at.x]=x[(top+r)*${k / 4}u+j*8u+at.x];}
          ${guard}{right[at.y*4u+r][at.x]=w[(j*32u+at.y*4u+r)*${n / 4}u+id.x];}
        }
        workgroupBarrier();
        var part=${tile}();
        for(var c=0u;c<8u;c++){
          let w0=right[c*4u][at.x];
          let w1=right[c*4u+1u][at.x];
          let w2=right[c*4u+2u][at.x];
          let w3=right[c*4u+3u][at.x];
          for(var r=0u;r<4u;r++){
            let a=left[at.y*4u+r][c];
            part[r]+=a.x*w0+a.y*w1+a.z*w2+a.w*w3;
          }
        }
        ${total('acc')}+=part;
        workgroupBarrier();
      `;
  return `${bindings(['x', 'w', 'b'], true)}
    ${helpers[activation] ?? ''}
    var<workgroup> left:array<array<vec4<f32>,8>,32>;
    var<workgroup> right:array<array<vec4<f32>,8>,32>;
    @compute @workgroup_size(8,8)
    fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_id) at:vec3<u32>){
      let top=id.y*4u;
      var acc:${tile};
      ${accumulate(k / 32, tile, ['acc'], step, true)}
      ${guard}{
        for(var r=0u;r<4u;r++){
          if(top+r>=${rows}u){continue;}
          let v=acc[r]+b[id.x];
          y[(top+r)*${n / 4}u+id.x]=${epilogue[activation] ?? 'v'};
        }
      }
    }`;
}

// Linear projections share one dispatch policy including incomplete row tiles.
export function projection(emit, blocks) {
  const side = blocks ? 32 : 16;
  return function linear(x, [w, b], rows, act) {
    const n = b.length,
      k = w.length / n;
    if (!Number.isInteger(k) || k % (blocks ? 32 : 4) || n % 16)
      throw new RangeError('Invalid projection panel');
    const code = blocks ? tiled(k, n, act, rows) : product(k, n, act, rows % 16 ? { rows } : {});
    return emit(rows * n, code, [x, w, b], Math.ceil(n / side), Math.ceil(rows / side));
  };
}
