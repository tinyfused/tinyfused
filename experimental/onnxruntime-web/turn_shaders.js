// SPDX-License-Identifier: MIT
import { point } from './gpu_matrix.js';

export function gather(stride, depth) {
  return point(
    ['x'],
    (800 / stride) * 3 * depth,
    `
    let j=i/${depth}u;
    let c=i%${depth}u;
    let p=j/3u*${stride}u+j%3u-1u;
    if(p>=800u){y[i]=0.0;return;}
    y[i]=x[${stride === 1 ? 'c*800u+p' : 'p*384u+c'}];`,
  );
}

export function dense(k, n, activation) {
  const value = { gelu: 'gelu(v)', sigmoid: '1.0/(1.0+exp(-v))' }[activation] ?? 'v';
  return point(
    ['x', 'w', 'b'],
    n,
    `
    var v=b[i];
    for(var j=0u;j<${k}u;j++){v+=w[i*${k}u+j]*x[j];}
    y[i]=${value};`,
  );
}

export const pool = point(
  ['x', 'w'],
  384,
  `
  var acc=0.0;
  for(var j=0u;j<400u;j++){acc+=w[j]*x[j*384u+i];}
  y[i]=acc;`,
);
