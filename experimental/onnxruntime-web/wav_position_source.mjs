// SPDX-License-Identifier: MIT
// W12 grouped position convolution. Sum 128 taps per channel before
// accumulating the 48 channels. Bias is added only after the final sum.
function guard(){
  const spans={x:292*48,w:48*6144,b:48,y:163*768+48};
  const addr=k=>'(i64.extend_i32_u (local.get $'+k+'))';
  const end=k=>'(i64.add '+addr(k)+'(i64.const '+4*spans[k]+'))';
  const limit='(i64.shl (i64.extend_i32_u (memory.size))(i64.const 16))';
  const reject=expr=>'(if '+expr+' (then unreachable))';
  const lines=[];
  for(const a of Object.keys(spans)){
    lines.push(reject('(i32.and (local.get $'+a+')(i32.const 3))'));
    lines.push(reject('(i64.gt_u '+end(a)+limit+')'));
    for(const b of Object.keys(spans))if(a<b)
      lines.push(reject('(i32.and (i64.lt_u '+addr(a)+end(b)+')(i64.lt_u '+addr(b)+end(a)+'))'));
  }
  return lines.join('\n');
}

// Four byte pointers for one group: padded X[292,48], W[3,48,128,16],
// bias[48], Y[164,48] with 768-float stride. The caller applies GELU once
// to the complete [164,768] tensor. Distinct from the WebGPU weight path.
export function wavPosition(){
  const ints=['rows','panel','d','src','dst','wt','tap','v'];
  const vecs=['q','p','a0','a1','a2','a3'];
  const cells=Array.from({length:8},(_,i)=>i);
  const local=(k,type)=>'(local $'+k+' '+type+')';
  const get=k=>'(local.get $'+k+')';
  const put=(k,x)=>'(local.set $'+k+' '+x+')';
  const plus=(x,n)=>'(i32.add '+get(x)+'(i32.const '+n+'))';
  const step=(x,n)=>put(x,plus(x,n));
  const more=(k,n,label)=>'(br_if $'+label+' (i32.lt_u '+get(k)+' (i32.const '+n+')))';
  const add=(a,b)=>'(f32x4.add '+get(a)+' '+b+')';
  const zero='(v128.const i32x4 0 0 0 0)';
  return [
    '(func (export "wavPosition")(param $x i32)(param $w i32)(param $b i32)(param $y i32)',
    ...ints.map(k=>local(k,'i32')),...vecs.map(k=>local(k,'v128')),
    ...cells.map(i=>local('s'+i,'v128')+local('u'+i,'v128')),guard(),
    '(loop $R',put('wt',get('w')),put('panel','(i32.const 0)'),
    '(loop $N',...cells.map(i=>put('s'+i,zero)),put('d','(i32.const 0)'),
    '(loop $D',...cells.map(i=>put('u'+i,zero)),
    put('src','(i32.add '+get('x')+get('d')+')'),put('tap','(i32.const 0)'),
    '(loop $T',
    put('q','(v128.load32_splat '+get('src')+')'),
    put('p','(v128.load32_splat offset=192 '+get('src')+')'),
    ...[0,1,2,3].map(i=>put('a'+i,'(v128.load offset='+16*i+' '+get('wt')+')')),
    ...cells.map(i=>put('u'+i,add('u'+i,'(f32x4.mul '+get('a'+(i%4))+get(i<4?'q':'p')+')'))),
    step('src',192),step('wt',64),step('tap',1),more('tap',128,'T'),')',
    ...cells.map(i=>put('s'+i,add('s'+i,get('u'+i)))),
    step('d',4),more('d',192,'D'),')',
    put('dst','(i32.add '+get('y')+get('panel')+')'),put('v','(i32.add '+get('b')+get('panel')+')'),
    ...cells.map(i=>'(v128.store offset='+(16*(i%4)+(i>=4?3072:0))+' '+get('dst')+
      add('s'+i,'(v128.load offset='+16*(i%4)+' '+get('v')+')')+')'),
    step('panel',64),more('panel',192,'N'),')',
    step('x',384),step('y',6144),step('rows',2),more('rows',164,'R'),'))'
  ].join('\n');
}
