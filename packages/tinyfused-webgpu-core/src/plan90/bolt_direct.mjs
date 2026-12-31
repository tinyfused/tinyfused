// SPDX-License-Identifier: MIT
// One query, seven encoder rows, eight heads. Each workgroup handles one
// head of N series. Adjacent lanes split one output channel of Q and V.
const matrix = 512 * 512;

export function packBoltDirect(read) {
  const packed = new Float32Array(3 * matrix);
  for (const [part, offset] of [['q', 0], ['k', matrix], ['v', 2 * matrix]]) {
    const src = read(part);
    if (!(src instanceof Float32Array) || src.length !== matrix)
      throw new RangeError('Invalid Chronos Bolt direct ' + part + ' matrix');
    // Column lanes compute K_h^T q_h directly from row-major K.
    if (part === 'k') {
      packed.set(src, offset);
      continue;
    }
    // Q and V read 128 adjacent vec4 weights at each step. Each lane
    // pair takes eight consecutive inputs of the same output channel.
    for (let start = 0; start < 512; start += 64) {
      for (let col = 0; col < 512; col += 8) {
        for (let row = 0; row < 64; row++) {
          const from = (start + row) * 512 + col;
          const to = offset + start * 512 + col * 64 + row * 8;
          for (let c = 0; c < 8; c++) packed[to + c] = src[from + c];
        }
      }
    }
  }
  return packed;
}

export function p90BoltDirectSpecs() {
  return Object.fromEntries([1, 2, 4].map(n => ['boltCrossDirect' + n, directSpec(n)]));
}

function directSpec(n) {
  const name = 'p90_bolt_cross_direct_' + n + '_f32';
  return { name, key: name, entryPoint: 'main', code: `
const N:u32 = ${n}u;
struct Params { b:u32, pad0:u32, pad1:u32, pad2:u32, }
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> X:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> E:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> G:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> W:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> Y:array<f32>;

// At N=4 use 8192 + 2048 + 1024 + 128 = 11392 bytes.
var<workgroup> rows:array<vec4<f32>,128u*N>;
var<workgroup> tmp:array<f32,128u*N>;
var<workgroup> query:array<f32,64u*N>;
var<workgroup> probs:array<f32,8u*N>;

fn reduceSum(lane:u32, width:u32) {
  workgroupBarrier();
  for(var step=width/2u;step>0u;step=step/2u){
    if(lane%width<step){
      for(var i=0u;i<N;i++){
        let at=i*128u+lane;
        tmp[at]=tmp[at]+tmp[at+step];
      }
    }
    workgroupBarrier();
  }
}

// Dot each 512-channel input with 64 rows. Adjacent lanes split one row.
fn project(offs:u32,lane:u32){
  let parity=lane%2u;
  var acc:array<f32,N>;
  for(var j=0u;j<64u;j++){
    let w=W[offs+j*128u+lane];
    for(var i=0u;i<N;i++){
      acc[i]+=dot(rows[i*128u+j*2u+parity],w);
    }
  }
  for(var i=0u;i<N;i++){tmp[i*128u+lane]=acc[i];}
  reduceSum(lane,2u);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let h=wid.x;
  let start=wid.y*N;
  let head=h*8192u;

  for(var i=0u;i<N;i++){
    let x=X[(start+i)*128u+lane];
    tmp[i*128u+lane]=dot(x,x);
    rows[i*128u+lane]=x;
  }
  reduceSum(lane,128u);
  for(var i=0u;i<N;i++){
    let inv=inverseSqrt(tmp[i*128u]/512.0+1e-6);
    let at=i*128u+lane;
    rows[at]=rows[at]*inv*G[lane];
  }
  workgroupBarrier();
  project(head,lane);
  if(lane<64u){
    for(var i=0u;i<N;i++){query[i*64u+lane]=tmp[i*128u+2u*lane];}
  }
  workgroupBarrier();

  // K has shape [8,64,512]. Column lanes implement K_h^T q_h without a copy.
  var u:array<vec4<f32>,N>;
  for(var d=0u;d<64u;d++){
    let k=W[65536u+head+d*128u+lane];
    for(var i=0u;i<N;i++){u[i]+=k*query[i*64u+d];}
  }
  for(var i=0u;i<N;i++){rows[i*128u+lane]=u[i];}
  workgroupBarrier();

  let token=lane/16u;
  for(var i=0u;i<N;i++){
    var score=0.0;
    if(token<7u){
      for(var col=lane%16u;col<128u;col+=16u){
        score+=dot(E[((start+i)*7u+token)*128u+col],rows[i*128u+col]);
      }
    }
    tmp[i*128u+lane]=score;
  }
  reduceSum(lane,16u);

  if(lane<N){
    let idx=lane*128u;
    var top=tmp[idx];
    for(var j=1u;j<7u;j++){top=max(top,tmp[idx+j*16u]);}
    var mass=0.0;
    var terms:array<f32,7>;
    for(var j=0u;j<7u;j++){
      terms[j]=exp(tmp[idx+j*16u]-top);
      mass+=terms[j];
    }
    for(var j=0u;j<7u;j++){probs[lane*8u+j]=terms[j]/mass;}
  }
  workgroupBarrier();

  for(var i=0u;i<N;i++){
    var mean=vec4<f32>(0.0);
    for(var j=0u;j<7u;j++){
      mean+=probs[i*8u+j]*E[((start+i)*7u+j)*128u+lane];
    }
    rows[i*128u+lane]=mean;
  }
  workgroupBarrier();
  project(131072u+head,lane);
  if(lane<64u){
    for(var i=0u;i<N;i++){
      let row=start+i;
      if(row<P.b){Y[row*512u+h*64u+lane]=tmp[i*128u+2u*lane];}
    }
  }
}
` };
}
