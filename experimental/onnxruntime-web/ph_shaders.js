// SPDX-License-Identifier: MIT
// WGSL counterparts of ph_linear, ph_sdpa, ph_flow and rf_norm. Every sum
// follows the same accumulators in the same order as the WASM generator.
// Do not replace a sequential loop with a tree reduction. It changes the
// audio by more than the SDK tolerance even when each result is more accurate.
import { arithmetic, exponential, activations, literal } from './ph_arith.js';

const list = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
const unroll = (n, fn) => list(n, fn).join('\n');

function storage(reads, writes = { y: 'f32' }) {
  const entries = [...Object.entries(reads).map(e => [...e, 'read']),
    ...Object.entries(writes).map(e => [...e, 'read_write'])];
  return entries.map(([name, type, mode], i) =>
    `@group(0) @binding(${i}) var<storage,${mode}> ${name}:array<${type}>;`).join('\n') + arithmetic;
}

const fold = v => `add1(add1(add1(${v}.x,${v}.y),${v}.z),${v}.w)`;
const pairs = v => `add1(add1(${v}.x,${v}.y),add1(${v}.z,${v}.w))`;
const evenOdd = v => `add1(add1(${v}.x,${v}.z),add1(${v}.y,${v}.w))`;

// Reductions of the interleaved accumulators a0, a1, ... with the bias b.
const reductions = {
  wide: `
    ${unroll(4, i => `let s${i}=add4(add4(add4(a${i},a${i + 4}),a${i + 8}),a${i + 12});`)}
    let v=add1(bias,add1(add1(add1(${fold('s0')},${fold('s1')}),${fold('s2')}),${fold('s3')}));`,
  narrow: `
    let s=add4(add4(add4(a0,vec4f(bias,0.,0.,0.)),a2),add4(a1,a3));
    let v=${evenOdd('s')};`,
  latent: `let v=add1(bias,${pairs('a0')});`,
  score: `let v=add1(bias,${evenOdd('a0')});`,
};

function reduction(k, n) {
  if (n === 32) return ['narrow', 4];
  if (n === 1) return ['score', 1];
  return k === 32 ? ['latent', 1] : ['wide', 16];
}

function epilogue({ skip, act }) {
  const v = skip ? 'add1(v,skip[j])' : 'v';
  return act ? `${act}(${v})` : v;
}

function linearBindings({ bias, skip, act }) {
  return storage({ x: 'vec4f', w: 'vec4f', ...(bias && { b: 'f32' }), ...(skip && { skip: 'f32' }) }) +
    (act ? exponential + activations : '');
}

// One row. Four-lane accumulators round their last product separately, and
// every eighth output of the narrow head visits the second 16 inputs first.
function vector({ k, n, bias, ...rest }) {
  const [kind, lanes] = reduction(k, n);
  const flip = kind === 'narrow' ? '^select(0u,4u,j%8u==0u)' : '';
  const end = k / 4 - (lanes === 1 ? 1 : 0);
  return `${linearBindings({ bias, ...rest })}
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id:vec3u){
  let j=id.x;
  if(j>=${n}u){return;}
  let bias=${bias ? 'b[j]' : '0.'};
  let row=j*${k / 4}u;
  ${unroll(lanes, i => `var a${i}=vec4f(0.);`)}
  for(var i=0u;i<${end}u;i+=${lanes}u){
    let at=i${flip};
    ${unroll(lanes, i => `a${i}=fma(x[at+${i}u],w[row+at+${i}u],a${i});`)}
  }
  ${lanes === 1 ? `a0=add4(a0,mul4(x[${end}u],w[row+${end}u]));` : ''}
  ${reductions[kind]}
  y[j]=${epilogue(rest)};
}`;
}

// Several rows accumulate every input in sequence. The model uses no bias here.
function matrix({ k, n, rows, ...rest }) {
  return `${linearBindings(rest)}
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${n}u||id.y>=${rows}u){return;}
  let j=id.y*${n}u+id.x;
  var a=0.;
  for(var i=0u;i<${k / 4}u;i++){
    let u=x[id.y*${k / 4}u+i];
    let c=w[id.x*${k / 4}u+i];
    ${unroll(4, i => `a=fma(u[${i}],c[${i}],a);`)}
  }
  let v=seal1(a);
  y[j]=${epilogue(rest)};
}`;
}

export function linear(options) {
  const { n, rows } = options;
  if (rows === 1) return { code: vector(options), grid: [Math.ceil(n / 16), 1] };
  return { code: matrix(options), grid: [n / 8, Math.ceil(rows / 8)] };
}

const reciprocals = list(16, i => literal(1 / (i + 1)));

// Four interleaved Welford streams of 128 values, merged pairwise and then
// across lanes. The reference fuses these products across lanes only, but the
// pairwise ones scale by powers of two, so fusing them changes nothing. A
// shorter output selects the last rows of the input.
function merge(name, type) {
  const s = type === 'f32' ? '1' : '4';
  const product = (a, b, c) => `seal${s}(fma(${a},${b},${c}))`;
  return `
fn ${name}(a:array<${type},2>,b:array<${type},2>,count:f32,fraction:f32)->array<${type},2>{
  let delta=sub${s}(b[0],a[0]);
  let part=${type}(fraction);
  let correction=mul${s}(mul${s}(delta,delta),part);
  return array<${type},2>(${product('part', 'delta', 'a[0]')},
    add${s}(a[1],${product('correction', `${type}(count)`, 'b[1]')}));
}`;
}

export const norm = `${storage({ x: 'vec4f', w: 'vec4f', b: 'vec4f' }, { y: 'vec4f' })}
const reciprocal=array<f32,16>(${reciprocals.join()});
${merge('merge4', 'vec4f')}${merge('merge1', 'f32')}
fn stream(start:u32)->array<vec4f,2>{
  var mean=vec4f(0.);
  var squares=vec4f(0.);
  for(var i=0u;i<16u;i++){
    let v=x[start+i];
    let delta=sub4(v,mean);
    mean=add4(mul4(delta,vec4f(reciprocal[i])),mean);
    squares=add4(mul4(delta,sub4(v,mean)),squares);
  }
  return array<vec4f,2>(mean,squares);
}
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) id:vec3u){
  let out=id.x*128u;
  let row=out+arrayLength(&x)-arrayLength(&y);
  ${unroll(4, i => `let p${i}=merge4(stream(row+${32 * i}u),stream(row+${32 * i + 16}u),16.,.5);`)}
  let s=merge4(merge4(p0,p1,32.,.5),merge4(p2,p3,32.,.5),64.,.5);
  var m=array<f32,2>(s[0].x,s[1].x);
  m=merge1(m,array<f32,2>(s[0].y,s[1].y),128.,.5);
  m=merge1(m,array<f32,2>(s[0].z,s[1].z),256.,div1(1.,3.));
  m=merge1(m,array<f32,2>(s[0].w,s[1].w),384.,.25);
  let inverse=div1(1.,root(add1(m[1]*.001953125,1e-5)));
  for(var i=0u;i<128u;i++){
    y[out+i]=add4(mul4(mul4(sub4(x[row+i],vec4f(m[0])),vec4f(inverse)),w[i]),b[i]);
  }
}`;

// Split the packed projections into eight heads. Rotate the query and key.
// The cache is head-major, so new rows follow the past rows of each head.
export function heads(rows) {
  return `${storage({ x: 'vec4f', rot: 'vec4f' }, { y: 'vec4f', key: 'vec4f', value: 'vec4f' })}
fn rotate(i:u32,at:u32)->vec4f{
  let half=select(x[i-8u],-x[i+8u],at%16u<8u);
  return add4(mul4(x[i],rot[at]),mul4(half,rot[${rows * 16}u+at]));
}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let total=arrayLength(&key)/128u;
  for(var i=lane;i<128u;i+=64u){
    let head=i/16u;
    let src=g.x*384u+i;
    let at=g.x*16u+i%16u;
    let dst=(head*total+total-${rows}u+g.x)*16u+i%16u;
    y[(head*${rows}u)*16u+at]=rotate(src,at);
    key[dst]=rotate(src+128u,at);
    value[dst]=x[src+256u];
  }
}`;
}

// The reference takes the last query through a matrix-vector product, which
// uses four lanes per score and separate sums over even and odd values. Any
// other prompt row runs in sequence. The exponentials of the final one to
// three keys come from the scalar function.
export function attention(rows, capacity) {
  return `${storage({ query: 'vec4f', key: 'vec4f', value: 'vec4f' })}${exponential}
var<workgroup> scores:array<f32,${capacity}>;
var<workgroup> partial:array<f32,64>;
fn sequence(q:u32,k:u32)->f32{
  var a=0.;
  for(var i=0u;i<16u;i++){
    let u=query[q+i];
    let c=key[k+i];
    ${unroll(4, i => `a=fma(u[${i}],c[${i}],a);`)}
  }
  return a*.125;
}
fn lanes(q:u32,k:u32,tail:bool)->f32{
  var a=vec4f(0.);
  for(var i=0u;i<15u;i++){a=fma(query[q+i],key[k+i],a);}
  a=add4(a,mul4(query[q+15u],key[k+15u]));
  if(tail){return ${evenOdd('a')}*.125;}
  return ${pairs('a')}*.125;
}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let total=arrayLength(&key)/128u;
  let last=g.y==${rows - 1}u;
  let n=select(g.y+1u,total,last);
  let q=(g.x*${rows}u+g.y)*16u;
  let base=g.x*total*16u;
  var top=-3.4028234e38;
  for(var t=lane;t<n;t+=64u){
    var score:f32;
    if(last){score=lanes(q,base+t*16u,t==(total&~1u));}else{score=sequence(q,base+t*16u);}
    scores[t]=score;
    top=max(top,score);
  }
  partial[lane]=top;
  workgroupBarrier();
  for(var s=32u;s>0u;s>>=1u){
    if(lane<s){partial[lane]=max(partial[lane],partial[lane+s]);}
    workgroupBarrier();
  }
  top=partial[0];
  let vectors=total&~3u;
  for(var t=lane;t<n;t+=64u){
    let v=sub1(scores[t],top);
    if(t<vectors){scores[t]=fast(v);}else{scores[t]=expf(v);}
  }
  workgroupBarrier();
  if(lane<4u){
    var sum=0.;
    for(var t=lane;t<min(n,vectors);t+=4u){sum=add1(sum,scores[t]);}
    partial[lane]=sum;
  }
  workgroupBarrier();
  if(lane==0u){
    var sum=add1(add1(partial[0],partial[2]),add1(partial[1],partial[3]));
    for(var t=vectors;t<n;t++){sum=add1(sum,scores[t]);}
    partial[0]=div1(1.,sum);
  }
  workgroupBarrier();
  let at=base+lane/4u;
  let c=lane%4u;
  var even=0.;
  var odd=0.;
  for(var t=0u;t<n;t++){
    if(last&&t%2u==1u){odd=fma(scores[t],value[at+t*16u][c],odd);}
    else{even=fma(scores[t],value[at+t*16u][c],even);}
  }
  y[(g.y*8u+g.x)*64u+lane]=mul1(add1(even,odd),partial[0]);
}`;
}

// Fill the text and BOS rows after the 125 projected voice rows.
export const embed = `${storage({ ids: 'i32', words: 'f32', bos: 'f32' })}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  let row=id.x/512u;
  let j=id.x%512u;
  var v=bos[j];
  if(row<3u){v=words[u32(ids[row])*512u+j];}
  y[64000u+id.x]=seal1(v);
}`;

// Mean over two halves of sixteen FP32 lanes. The FP64 running variance only
// contributes one rounded float, which a double-single sum reproduces. The
// FP32 mean serves it too, since its error only enters the variance squared.
export function modulate(affine) {
  return `${storage({ x: 'vec4f', params: 'vec4f', ...(affine && { w: 'vec4f', b: 'vec4f' }) }, { y: 'vec4f' })}${exponential}
fn mean()->f32{
  var s:array<vec4f,8>;
  for(var i=0u;i<128u;i++){
    let at=i%4u+select(0u,4u,i>=64u);
    s[at]=add4(s[at],x[i]);
  }
  for(var i=0u;i<4u;i++){s[i]=add4(s[i],s[i+4u]);}
  let v=add4(add4(add4(s[0],s[1]),s[2]),s[3]);
  return ${fold('v')}*.001953125;
}
fn variance(m:f32)->f32{
  var squares=vec2f(0.);
  for(var i=0u;i<512u;i++){
    let d=twoSum(x[i/4u][i%4u],-m);
    let p=twoProduct(d.x,d.x);
    squares=accumulate(squares,vec2f(p.x,add1(p.y,mul1(2.*d.x,d.y))));
  }
  return squares.x*.001953125;
}
@compute @workgroup_size(1) fn main(){
  let center=mean();
  let m=vec4f(center);
  let inverse=vec4f(div1(1.,root(add1(variance(center),1e-6))));
  for(var i=0u;i<128u;i++){
    var v=mul4(sub4(x[i],m),inverse);
    ${affine ? 'v=add4(mul4(v,w[i]),b[i]);' : ''}
    y[i]=add4(mul4(v,add4(vec4f(1.),params[i+128u])),params[i]);
  }
}`;
}

export const gate = `${storage({ x: 'vec4f', params: 'vec4f', v: 'vec4f' }, { y: 'vec4f' })}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  y[i]=add4(x[i],mul4(params[i+256u],v[i]));
}`;
