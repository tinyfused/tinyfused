// SPDX-License-Identifier: MIT
export function shader(names, body) {
  const vars = names.map((name, i) => {
    const access = i === names.length - 1 ? 'read_write' : 'read';
    return '@group(0) @binding(' + i + ') var<storage,' + access + '> ' + name + ': array<f32>;';
  });
  return { code: vars.join('\n') + '\n' + body };
}

export function attentionShader(heads, scale = 1) {
  return shader(
    ['q', 'k', 'v', 'bias', 'out'],
    `
var<workgroup> scores: array<f32,256>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) g:vec3<u32>){
 let n=arrayLength(&k)/${heads * 64}u;
 let off=g.y*${heads * 64}u+g.x*64u;
 for(var t=lane;t<n;t+=64u){
  var s=0.0;
  let p=t*${heads * 64}u+g.x*64u;
  for(var d=0u;d<64u;d++){s+=q[off+d]*k[p+d];}
  scores[t]=s*${scale}+bias[(g.y*n+t)*${heads}u+g.x];
 }
 workgroupBarrier();
 var peak=scores[0];
 for(var t=1u;t<n;t++){peak=max(peak,scores[t]);}
 var sum=0.0;
 var z=0.0;
 for(var t=0u;t<n;t++){
  let prob=exp(scores[t]-peak);
  sum+=prob;
  z+=prob*v[t*${heads * 64}u+g.x*64u+lane];
 }
 out[off+lane]=z/sum;
}`,
  );
}
