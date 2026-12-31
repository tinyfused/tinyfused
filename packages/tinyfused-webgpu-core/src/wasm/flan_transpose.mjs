// SPDX-License-Identifier: MIT
import { ADD, EMPTY, I32, LTU, V128, get, inc, moduleBytes, set, vld } from './encoder.mjs';

// The adapter owns the validated span bounds and supplies one complete
// 16-row strip. All four parameters are byte addresses or byte strides.
// Shuffle whole 32-bit words, including unaligned NaNs and signed zeros.
export function flanTransposeModule() {
  const src=0, dst=1, inputStride=2, outputStride=3;
  const end=4, row=5, d1=6, d2=7, d3=8;
  const a=9, b=10, c=11, d=12, abLo=13, abHi=14, cdLo=15, cdHi=16;
  const add = (x,y,to) => [...get(x),...get(y),ADD,...set(to)];
  const shuffle = (x,y,...lanes) => [...get(x),...get(y),0xfd,0x0d,
    ...lanes.flatMap(n=>[4*n,4*n+1,4*n+2,4*n+3])];
  const body = [
    ...add(src,inputStride,end),
    0x03,EMPTY, // advance four columns per iteration
    ...get(src),...set(row),
    ...add(dst,outputStride,d1),...add(d1,outputStride,d2),...add(d2,outputStride,d3),
  ];
  // Four stacked 4x4 tiles write four adjacent vectors per output column.
  for (let offset=0; offset<64; offset+=16) {
    for (const v of [a,b,c,d]) {
      body.push(...get(row),...vld,...set(v));
      if (offset!==48 || v!==d) body.push(...add(row,inputStride,row));
    }
    body.push(
      ...shuffle(a,b,0,4,1,5),...set(abLo), ...shuffle(a,b,2,6,3,7),...set(abHi),
      ...shuffle(c,d,0,4,1,5),...set(cdLo), ...shuffle(c,d,2,6,3,7),...set(cdHi),
    );
    for (const [out,x,y,i] of [[dst,abLo,cdLo,0],[d1,abLo,cdLo,2],[d2,abHi,cdHi,0],[d3,abHi,cdHi,2]]) {
      body.push(...get(out),...shuffle(x,y,i,i+1,i+4,i+5),0xfd,0x0b,0,offset);
    }
  }
  body.push(...add(d3,outputStride,dst),...inc(src,16),...get(src),...get(end),LTU,0x0d,0,0x0b);
  const bytes = moduleBytes([{
    name:'transpose16', type:[[I32,I32,I32,I32],[]], locals:[[5,I32],[8,V128]], body,
  }], true);
  if (WebAssembly.validate(bytes)) return new WebAssembly.Module(bytes);
}
