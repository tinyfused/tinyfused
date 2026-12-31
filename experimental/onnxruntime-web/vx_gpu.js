// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { point, product } from './gpu_matrix.js';
import { byFrame, capacity, channels, pi, placed, program, samples, sine, taps } from './vx_layout.js';

const scalar = (v) => `vec4f(${v})`;

// One vec4 of channels per invocation. sin^2 has period pi, so the nearest
// multiple of pi can be removed. The compiler may reorder plain differences and
// add up the three parts of pi first, which rounds them to one FP32 number.
export function snake({ width, lead }, rows) {
  const n = width / 4, first = lead * n;
  return point(['x', 'alpha', 'inverse', 'gain', 'offset'], (rows + lead) * n, `
      if(i<${first}u){y[i]=vec4f();return;}
      let c=i%${n}u;
      let v=x[i-${first}u]*gain[c]+offset[c];
      var r=v*alpha[c];
      let n=round(r*${1 / Math.PI});
      ${pi.map((part) => `r=fma(-n,${scalar(part)},r);`).join('')}
      let s=r*r;
      r+=s*r*(${sine.reduceRight((sum, c) => `${scalar(c)}+s*(${sum})`, scalar(0))});
      y[i]=v+r*r*inverse[c];`, true);
}

// Taps before time zero read silence.
function depthwise({ width, dilation }, rows) {
  const n = width / 4;
  return point(['x', 'w', 'b'], rows * n, `
      let c=i%${n}u;
      var v=b[c];
      for(var p=0u;p<${taps}u;p++){
        let back=(${taps - 1}u-p)*${dilation * n}u;
        if(i>=back){v+=x[i-back]*w[p*${n}u+c];}
      }
      y[i]=v;`, true);
}

// Metal's tanh overflows at large magnitude, where FP32 has long reached one.
const wave = ({ width }, rows) => point(['x'], rows, `
      var sum=0.0;
      for(var c=0u;c<${width}u;c++){sum+=x[i*${width}u+c];}
      y[i]=tanh(clamp(sum,-16.0,16.0));`);

// Every step becomes one dispatch: its code, parameters and grid.
const groups = (count) => [Math.ceil(count / 64), 1];
const kernels = {
  snake: (step, rows) => [
    snake(step, rows), ['alpha', 'inverse', 'gain', 'offset'], groups((rows + step.lead) * step.width / 4),
  ],
  depthwise: (step, rows) => [depthwise(step, rows), ['weight', 'bias'], groups(rows * step.width / 4)],
  linear: ({ span, width, out }, rows) => [
    product(span * width, out, undefined, { inputStride: width, ...(rows % 16 && { rows }) }),
    ['weight', 'bias'], [out / 16, Math.ceil(rows / 16)],
  ],
  add: ({ width }, rows) => [point(['x'], rows * width / 4, 'y[i]+=x[i];', true), [], groups(rows * width / 4)],
  sum: (step, rows) => [wave(step, rows), [], groups(rows)],
};

function record({ allocate, dispatch }, steps, frames) {
  const size = capacity(steps, frames);
  const registers = {
    latent: allocate(frames * channels), x: allocate(size), y: allocate(size), z: allocate(size),
    pcm: allocate(frames * samples),
  };
  for (const step of steps) {
    const [code, keys, grid] = kernels[step.op](step, frames * step.rate);
    dispatch(code, [registers[step.from], ...keys.map((key) => step[key]), registers[step.to]], ...grid);
  }
  return { input: registers.latent, output: registers.pcm };
}

export function decoder(weights, device) {
  return managed(device, async () => {
    let steps;
    const parameters = await graph(device, ({ constant }) => {
      steps = program(weights).map((step) => placed(step, constant));
    });
    // The device owns the parameters now. The functions below share this scope.
    weights = undefined;
    let current;
    const close = () => current?.plan.then(({ dispose }) => dispose(), () => {});
    // Keep the activations of the latest length. A replaced plan is destroyed
    // only after its waiting call, registered earlier, has submitted its work.
    function activations(frames) {
      if (current?.frames !== frames) {
        close();
        const next = { frames, plan: graph(device, (context) => record(context, steps, frames)) };
        // A failed plan must not answer the next call of its length.
        next.plan.catch(() => {
          if (current === next) current = undefined;
        });
        current = next;
      }
      return current.plan;
    }
    return {
      async predict(latent) {
        const { predict } = await activations(latent.length / channels);
        return predict(byFrame(latent));
      },
      dispose() {
        close();
        parameters.dispose();
      },
    };
  });
}
