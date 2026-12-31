// SPDX-License-Identifier: MIT
import { encoder } from './gpu_encoder.js';
import { graph } from './gpu_graph.js';
import { point, product } from './gpu_matrix.js';
import { layout, lower } from './wav.js';

const windows = point(
  ['x'],
  10559 * 12,
  `
  let j=i%12u;
  y[i]=select(0.0,x[i/12u*5u+min(j,9u)],j<10u);`,
);

// One invocation per four channels. The first normalization covers the time axis.
const stats = point(
  ['x', 'w', 'b'],
  128,
  `
  var mean=vec4<f32>();
  for(var j=i;j<10559u*128u;j+=128u){mean+=x[j];}
  mean/=10559.0;
  var ss=vec4<f32>();
  for(var j=i;j<10559u*128u;j+=128u){
    let d=x[j]-mean;
    ss+=d*d;
  }
  let scale=w[i]*inverseSqrt(ss/10559.0+vec4<f32>(1e-5));
  y[i]=scale;
  y[128u+i]=b[i]-mean*scale;`,
  true,
);
const affine = point(
  ['x', 'p'],
  10559 * 128,
  `
  let v=x[i]*p[i%128u]+p[128u+i%128u];
  y[i]=vec4<f32>(gelu(v.x),gelu(v.y),gelu(v.z),gelu(v.w));`,
  true,
);

// Sixteen groups of 48 channels. The zero-filled margins supply 64 frames
// of left padding and allow the last window to end beyond the waveform.
const padding = point(
  ['x'],
  164 * 192,
  `
  let group=(i%192u)/12u;
  y[(group*292u+i/192u+64u)*12u+i%12u]=x[i];`,
  true,
);

export function builder(context) {
  const ops = encoder(context, layout);
  const { emit, linear } = ops;
  return {
    ...ops,
    windows: (x) => emit(10559 * 12, windows, [x]),
    standardize(x, [w, b]) {
      const params = emit(1024, stats, [x, w, b], 2);
      return emit(10559 * 512, affine, [x, params], Math.ceil((10559 * 128) / 64));
    },
    convolve(x, w, rows, taps) {
      const size = rows * taps * 512;
      const code = point(
        ['x'],
        size / 4,
        'let r=i/' + 128 * taps + 'u;y[i]=x[r*256u+i%' + 128 * taps + 'u];',
        true,
      );
      const cols = emit(size, code, [x], Math.ceil(size / 256));
      return linear(cols, [w, new Float32Array(512)], rows, 'gelu');
    },
    position(x, w, b) {
      const grouped = emit(16 * 292 * 48, padding, [x], 164 * 3);
      const code = product(6144, 48, 'gelu', {
        rows: 164,
        mode: 'grouped',
        inputRows: 292,
        width: 768,
      });
      return emit(164 * 768, code, [grouped, w, b], 3, 11, 16);
    },
  };
}

export function compile(bytes, device) {
  return graph(device, (ctx) => lower(bytes, builder(ctx)));
}
