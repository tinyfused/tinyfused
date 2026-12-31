// SPDX-License-Identifier: MIT
// Convolution by tiled matrix multiplication with an implicit patch matrix.
// Tiles use four adjacent channels per vector, including a zero pad on RGB.
function gather({ side: h, channels: c }, { side, kernel: k, stride }) {
  const pos = `
    let r = row / ${side}u * ${stride}u + i / ${k * c}u - ${k >> 1}u;
    let s = row % ${side}u * ${stride}u + i / ${c}u % ${k}u - ${k >> 1}u;`;
  if (c === 3)
    return `
    fn channel(row:u32, i:u32) -> f32 {
      ${pos}
      if (r >= ${h}u || s >= ${h}u || i >= ${k * k * c}u) { return 0.; }
      return x[(i%3u * ${h}u + r) * ${h}u + s];
    }
    fn readPatch(row:u32, i:u32) -> vec4f {
      return vec4f(channel(row,i),channel(row,i+1u),channel(row,i+2u),channel(row,i+3u));
    }`;
  return `
    fn readPatch(row:u32, i:u32) -> vec4f {
      ${pos}
      if (r >= ${h}u || s >= ${h}u) { return vec4f(); }
      return x[((r * ${h}u + s) * ${c}u + i % ${c}u) / 4u];
    }`;
}

export function convolution(src, dst) {
  const n = dst.channels,
    m = dst.side ** 2;
  const depth = Math.ceil((dst.kernel ** 2 * src.channels) / 4);
  return `
    @group(0) @binding(0) var<storage, read> x: array<${src.channels === 3 ? 'f32' : 'vec4f'}>;
    @group(0) @binding(1) var<storage, read> w: array<vec4f>;
    @group(0) @binding(2) var<storage, read> b: array<vec4f>;
    @group(0) @binding(3) var<storage, read_write> y: array<vec4f>;
    ${gather(src, dst)}

    @compute @workgroup_size(8,8)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      let col = id.x;
      let first = id.y * 4u;
      if (first >= ${m}u || col >= ${n / 4}u) { return; }
      var sums: array<vec4f,4>;
      for (var k = 0u; k < ${depth}u; k++) {
        let start = k * ${n}u + col * 4u;
        let weights = mat4x4f(w[start], w[start+1u], w[start+2u], w[start+3u]);
        for (var j = 0u; j < 4u; j++) {
          sums[j] += readPatch(first + j, 4u*k) * weights;
        }
      }
      for (var j = 0u; j < 4u; j++) {
        if (first+j < ${m}u) {
          let v=sums[j]+b[col];
          y[(first+j)*${n / 4}u+col]=${dst.leaky ? 'max(v, v*0.2)' : 'v'};
        }
      }
    }`;
}

export function dense(channels) {
  return `
  @group(0) @binding(0) var<storage, read> x: array<vec4f>;
  @group(0) @binding(1) var<storage, read> w: array<vec4f>;
  @group(0) @binding(2) var<storage, read> b: array<f32>;
  @group(0) @binding(3) var<storage, read_write> y: array<f32>;
  var<workgroup> partial: array<f32,64>;
  @compute @workgroup_size(64)
  fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u) {
    var acc = 0.;
    for (var k = lane; k < ${channels / 4}u; k += 64u) {
      acc += dot(w[g.x*${channels / 4}u+k],x[k]);
    }
    partial[lane] = acc;
    workgroupBarrier();
    for(var step = 32u; step != 0u; step >>= 1u) {
      if(lane < step) { partial[lane] += partial[lane + step]; }
      workgroupBarrier();
    }
    if(lane == 0u) { y[g.x] = partial[0] + b[g.x]; }
  }`;
}

function reduction(op, { channels: c, side: h }, side) {
  if (op === 'GlobalAveragePool')
    return `
    var sum=0.0;
    for(var j=0u;j<${h * h}u;j++){sum+=x[j*${c}u+i];}
    y[i]=sum/${h * h}.0;`;
  if (op === 'MaxPool')
    return `
    let pos=i/${c}u;
    var best=0.0;
    for(var j=0u;j<9u;j++){
      let row=pos/${side}u*2u+j/3u-1u;
      let col=pos%${side}u*2u+j%3u-1u;
      if(row<${h}u && col<${h}u){
        best=max(best,x[(row*${h}u+col)*${c}u+i%${c}u]);
      }
    }
    y[i]=best;`;
}

export function pointwise(op, src, { count, channels, side }) {
  const spatial = src.side ** 2;
  const channel = 'i % ' + channels + 'u';
  const expr = {
    PRelu: 'select(x[i], x[i]*w[' + channel + '], x[i]<0.)',
    BatchNormalization: 'x[i]*w[' + channel + ']+b[' + channel + ']',
    Add: 'x[i]+w[i]',
    Flatten: `x[i/${spatial}u+i%${spatial}u*${src.channels}u]`,
    Relu: 'max(x[i],0.0)',
  }[op];
  const names = ['x'];
  if (['Add', 'PRelu', 'BatchNormalization'].includes(op)) names.push('w');
  if (op === 'BatchNormalization') names.push('b');
  const inputs = names.map(
    (name, i) => '@group(0) @binding(' + i + ') var<storage,read> ' + name + ': array<f32>;',
  );
  return `
    ${inputs.join('\n')}
    @group(0) @binding(${names.length}) var<storage,read_write> y: array<f32>;
    @compute @workgroup_size(128)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      let i = id.x;
      if(i < ${count}u) { ${reduction(op, src, side) ?? 'y[i] = ' + expr + ';'} }
    }`;
}
