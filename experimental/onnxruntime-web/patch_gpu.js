// SPDX-License-Identifier: MIT
// WGSL adaptation of W12. Each invocation computes one eight-wide head.
import { lower } from './patch.js';
import { graph } from './gpu_graph.js';
import { projection, point } from './gpu_matrix.js';

function attention(queries) {
  return point(
    ['x'],
    7 * queries * 16,
    `
    let row=i/16u;
    let base=row/${queries}u*43u*96u+i%16u*2u;
    let q=base+row%${queries}u*96u;
    let lo=x[q]*0.35355339059;
    let hi=x[q+1u]*0.35355339059;
    var top=-1e30;
    var scores:array<f32,43>;
    for(var t=0u;t<43u;t++){
      let k=base+t*96u+32u;
      let s=dot(lo,x[k])+dot(hi,x[k+1u]);
      scores[t]=s;
      top=max(top,s);
    }
    var sum=0.0;
    var a=vec4<f32>();
    var b=vec4<f32>();
    for(var t=0u;t<43u;t++){
      let k=base+t*96u+64u;
      let p=exp(scores[t]-top);
      sum+=p;
      a+=p*x[k];
      b+=p*x[k+1u];
    }
    y[2u*i]=a/sum;
    y[2u*i+1u]=b/sum;`,
    true,
  );
}

const statistics = point(
  ['x'],
  7,
  `
  var mean=0.0;
  var variance=0.0;
  for(var j=0u;j<512u;j++){mean+=x[j*7u+i];}
  mean/=512.0;
  for(var j=0u;j<512u;j++){
    let t=x[j*7u+i]-mean;
    variance+=t*t;
  }
  y[i]=mean;
  y[7u+i]=sqrt(variance/512.0+1e-5);`,
);

function builder({ allocate, dispatch }) {
  function emit(count, code, args, x = Math.ceil(count / 64), y = 1) {
    const out = allocate(count);
    dispatch(code, [...args, out], x, y);
    return out;
  }
  return {
    allocate,
    linear: projection(emit),
    attention(x, queries) {
      return emit(
        7 * queries * 128,
        attention(queries),
        [x],
        Math.ceil((7 * queries * 16) / 64),
      );
    },
    statistics: (x) => emit(14, statistics, [x]),
    windows(x, stats) {
      const code = point(
        ['x', 'stats'],
        3528,
        `
        let c=i/504u;
        y[i]=(x[(8u+i%504u)*7u+c]-stats[c])/stats[c+7u];`,
      );
      return emit(3528, code, [x, stats]);
    },
    tokens(embed, cls, positions) {
      const code = point(
        ['x', 'cls', 'pos'],
        301 * 128,
        `
        let j=i%5504u;
        if(j<128u){y[i]=cls[j];return;}
        y[i]=pos[j-128u]+x[i/5504u*5376u+j-128u];`,
      );
      return emit(301 * 128, code, [embed, cls, positions]);
    },
    add(x, skip, rows, stride) {
      const code = point(
        ['x', 'skip'],
        rows * 128,
        `y[i]=x[i]+skip[i/128u*${stride * 128}u+i%128u];`,
      );
      return emit(rows * 128, code, [x, skip]);
    },
    forecast(pred, stats) {
      const code = point(
        ['x', 'stats'],
        672,
        `
        let c=i%7u;
        y[i]=stats[c]+stats[7u+c]*x[96u*c+i/7u];`,
      );
      return emit(672, code, [pred, stats]);
    },
  };
}

export function compile(bytes, device) {
  return graph(device, (context) => lower(bytes, builder(context)));
}
