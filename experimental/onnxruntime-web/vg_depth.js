// SPDX-License-Identifier: MIT
import { managed } from './gpu_lifetime.js';
import { graph } from './gpu_graph.js';
import { point, product } from './gpu_matrix.js';
import { dpt, checkFeatures, featureSize, pixelWeights, winWeights } from './vg_dpt.js';
import { convolve } from './vg_depth_win.js';

// Skip five special tokens in each view. Reduce one patch per workgroup.
function normalize(index) {
  return `
    @group(0) @binding(0) var<storage,read> x:array<vec4f>;
    @group(0) @binding(1) var<storage,read> w:array<vec4f>;
    @group(0) @binding(2) var<storage,read> b:array<vec4f>;
    @group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
    var<workgroup> partial:array<f32,32>;
    fn reduce(l:u32,value:f32)->f32{
      partial[l]=value;
      workgroupBarrier();
      for(var s=16u;s>0u;s=s/2u){
        if(l<s){partial[l]+=partial[l+s];}
        workgroupBarrier();
      }
      let total=partial[0];
      workgroupBarrier();
      return total;
    }
    @compute @workgroup_size(32)
    fn main(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) q:vec3u){
      let start=(q.x+${index * 384 + 5}u+q.x/187u*5u)*512u;
      var a:array<vec4f,16>;
      var sum=vec4f();
      for(var i=0u;i<16u;i++){a[i]=x[start+i*32u+l];sum+=a[i];}
      let mean=reduce(l,dot(sum,vec4f(1.0)))/2048.;
      var squares=0.;
      for(var i=0u;i<16u;i++){a[i]-=vec4f(mean);squares+=dot(a[i],a[i]);}
      let inv=inverseSqrt(reduce(l,squares)/2048.+1e-5);
      for(var i=0u;i<16u;i++){let j=i*32u+l;y[q.x*512u+j]=a[i]*inv*w[j]+b[j];}
    }`;
}

function transpose(data, rows, cols) {
  if (data.length !== rows * cols) throw Error('DPT matrix dimensions');
  const out = new Float32Array(data.length);
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) out[j * rows + i] = data[i * cols + j];
  return out;
}

// Pack the stride-two layer directly as [tap, input, output].
function downWeights(w, n, c) {
  const packed = new Float32Array(w.length);
  for (let o = 0; o < n; o++)
    for (let i = 0; i < c; i++)
      for (let k = 0; k < 9; k++) packed[(k * c + i) * n + o] = w[(o * c + i) * 9 + k];
  return packed;
}

function outputLayer(allocate, dispatch, input) {
  return function output(x, { w, b, shape: [n, c] }) {
    if (c !== 32 || ![2, 4].includes(n)) throw Error('DPT projection');
    const size = x.w * x.h * 2, raw = allocate(size * n);
    const bias = new Float32Array(4);
    bias.set(b);
    const code = `
      @group(0) @binding(0) var<storage,read> x:array<vec4f>;
      @group(0) @binding(1) var<storage,read> w:array<vec4f>;
      @group(0) @binding(2) var<storage,read> b:array<vec4f>;
      @group(0) @binding(3) var<storage,read_write> y:array<f32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let i=id.x;if(i>=${size}u){return;}
        var a=b[0];
        for(var k=0u;k<8u;k++){
          let v=max(vec4f(),x[i*8u+k]);
          for(var j=0u;j<${n}u;j++){a[j]+=dot(v,w[8u*j+k]);}
        }
        for(var j=0u;j<${n - 1}u;j++){
          y[i*${n - 1}u+j]=${n === 2 ? 'exp(a.x)' : 'sign(a[j])*(exp(abs(a[j]))-1.)'};
        }
        y[i+${size * (n - 1)}u]=1.+exp(a[${n - 1}]);
      }`;
    dispatch(code, [x.p, w, bias, raw], Math.ceil(size / 64), 1);
    return { input, output: raw, channels: n - 1 };
  };
}

function build(net, { allocate, dispatch, constant }) {
  const input = allocate(4 * featureSize);
  const image = (h, w, c, p = allocate(2 * h * w * c)) => ({ h, w, c, p });
  // Largest transform planes occur at the 154x238 and 88x136 stages.
  // Normalization and point projections run between convolutions and can
  // borrow these buffers until their results are reshuffled or resized.
  const tx = allocate(16 * 9168 * 128), ty = allocate(16 * 3008 * 256);
  const win = convolve(dispatch, constant, tx, ty);
  function vectors(args, dest, length, body) {
    const names = ['a', 'b'].slice(0, args.length);
    dispatch(point(names, length / 4, body, true), [...args, dest], Math.ceil(length / 256), 1);
  }
  function norm(index, { w, b }) {
    dispatch(normalize(index), [input, w, b, ty], 374, 1);
    return image(11, 17, 2048, ty);
  }
  function project(x, weight, bias, dest, rows, k, n) {
    const code = product(k, n, null, rows % 16 ? { rows } : {});
    dispatch(code, [x, weight, bias, dest], n / 16, Math.ceil(rows / 16));
  }
  function linear(x, { w, b, shape: [n, c] }, uv) {
    const count = x.h * x.w;
    project(x.p, transpose(w, n, c), b, tx, 2 * count, c, n);
    if (!uv) return image(x.h, x.w, n, tx);
    const out = image(x.h, x.w, n);
    vectors([tx, transpose(uv, n, count)], out.p, 2 * count * n,
      `y[i]=a[i]+b[i%${count * n / 4}u];`);
    return out;
  }
  function up(x, filter) {
    const k = filter.shape[2], z = linear(x, pixelWeights(filter));
    const { w, h, c } = x, out = image(h * k, w * k, c);
    vectors([z.p], out.p, 2 * h * w * k * k * c, `
      let j=i/${k * c / 4}u;
      let row=j/${w}u;
      let col=j%${w}u;
      let src=((row/${k}u*${w}u+col)*${k}u+row%${k}u)*${k * c / 4}u+i%${k * c / 4}u;
      y[i]=a[src];`);
    return out;
  }
  function add(x, y) {
    const out = image(x.h, x.w, x.c);
    vectors([x.p, y.p], out.p, 2 * x.h * x.w * x.c, 'y[i]=a[i]+b[i];');
    return out;
  }
  function resize(x, h, w, uv) {
    const c = x.c, out = image(h, w, c);
    const args = uv ? [x.p, transpose(uv, c, h * w)] : [x.p];
    vectors(args, out.p, 2 * h * w * c, `
      let j=i/${c / 4}u;
      let col=i%${c / 4}u;
      let p=vec2f(f32(j%${w}u),f32(j/${w}u%${h}u))*vec2f(${(x.w - 1) / (w - 1)},${(x.h - 1) / (h - 1)});
      let low=min(vec2u(p),vec2u(${x.w - 1}u,${x.h - 1}u));
      let high=min(low+vec2u(1u),vec2u(${x.w - 1}u,${x.h - 1}u));
      let base=j/${w * h}u*${x.h * x.w * c / 4}u+col;
      let u=base+low.y*${x.w * c / 4}u;
      let v=base+high.y*${x.w * c / 4}u;
      let l=low.x*${c / 4}u;let r=high.x*${c / 4}u;
      let f=fract(p);
      let z=mix(mix(a[u+l],a[u+r],f.x),mix(a[v+l],a[v+r],f.x),f.y);
      y[i]=z${uv ? '+b[i%' + (h * w * c / 4) + 'u]' : ''};`);
    return out;
  }
  function down(x, { w, b, shape: [n, c] }) {
    const packed = downWeights(w, n, c);
    vectors([x.p], tx, 108 * 9 * c, `
      let t=i/${c / 4}u;let d=i%${c / 4}u;
      let px=(t/9u%9u)*2u+t%3u;
      let py=t/81u%6u*2u+t/3u%3u;
      var z=vec4f();
      if(px>0u&&px<=17u&&py>0u&&py<=11u){
        z=a[(t/486u*187u+(py-1u)*17u+px-1u)*${c / 4}u+d];
      }
      y[i]=z;`);
    const out = image(6, 9, n);
    project(tx, packed, b, out.p, 108, 9 * c, n);
    return out;
  }
  function conv(x, filter, stride, act, skip) {
    if (stride === 2) return down(x, filter);
    const n = filter.shape[0], out = image(x.h, x.w, n);
    win(x, out, winWeights(filter), filter.b ?? new Float32Array(n), act, skip);
    return out;
  }
  const output = outputLayer(allocate, dispatch, input);
  return dpt(net, [0, 1, 2, 3], { norm, linear, conv, up, resize, add, output });
}

export async function head(net, device) {
  let channels;
  const plan = await managed(device, () => graph(device, (context) => {
    const io = build(net, context);
    channels = io.channels;
    return io;
  }));
  const key = channels === 1 ? 'depth' : 'world_points';
  return {
    async predict(features) {
      checkFeatures(features);
      const data = new Float32Array(featureSize * 4);
      for (const [i, x] of features.entries()) data.set(x, featureSize * i);
      const result = await plan.predict(data);
      const split = 2 * 154 * 238 * channels;
      return {
        [key]: { array: result.slice(0, split), dims: [1, 2, 154, 238, channels] },
        [key + '_conf']: { array: result.slice(split), dims: [1, 2, 154, 238] },
      };
    },
    dispose: plan.dispose,
  };
}
