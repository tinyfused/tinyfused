// SPDX-License-Identifier: MIT
export const featureSize = 2 * 192 * 2048;

export function checkFeatures(features) {
  if (features.length !== 4) throw Error('Expected four DPT features');
  for (const x of features) {
    if (!(x instanceof Float32Array) || x.byteLength !== featureSize * 4)
      throw Error('DPT feature layout');
  }
}

function parameters(inits) {
  for (const { dims, f32 } of Object.values(inits)) {
    if (f32.length !== dims.reduce((a, b) => a * b, 1)) throw Error('DPT weight length');
  }
  const read = (k) => {
    if (!inits[k]?.f32) throw Error('Missing DPT weight ' + k);
    return inits[k].f32;
  };
  const weights = (k) => {
    const key = 'head.' + k;
    const w = read(key + '.weight'),
      shape = inits[key + '.weight'].dims;
    const b = inits[key + '.bias']?.f32;
    return { w, b, shape };
  };
  return { read, weights };
}

function lateralMaps(features, { read, weights }, { norm, linear, conv, up }) {
  const lateral = [];
  for (let i = 0; i < 4; i++) {
    let x = norm(features[i], weights('norm'));
    const p = weights('projects.' + i);
    x = linear(x, p, read('uv' + Math.min(i, 2)));
    if (i < 2) x = up(x, weights('resize_layers.' + i));
    if (i === 3) x = conv(x, weights('resize_layers.3'), 2, false);
    lateral.push(conv(x, weights('scratch.layer' + (i + 1) + '_rn'), 1, false));
  }
  return lateral;
}

// Both DPT heads share a topology. Activations use NHWC for two views.
// All learned tensors come from the corresponding stock graph.
export function dpt({ inits }, features, ops) {
  const params = parameters(inits);
  const lateral = lateralMaps(features, params, ops);
  const { read, weights } = params;
  const { linear, conv, resize, add, output } = ops;
  let result;
  for (let i = 3; i >= 0; i--) {
    const prefix = 'scratch.refinenet' + (i + 1) + '.';
    function residual(x, j) {
      const key = prefix + 'resConfUnit' + j + '.';
      const a = conv(x, weights(key + 'conv1'), 1, true);
      return conv(a, weights(key + 'conv2'), 1, true, x);
    }
    const base = i === 3 ? lateral[i] : add(result, residual(lateral[i], 1));
    const mix = residual(base, 2);
    // The affine projection commutes with bilinear interpolation because
    // interpolation coefficients sum to one. Apply it on the smaller grid.
    result = resize(
      linear(mix, weights(prefix + 'out_conv')),
      i ? lateral[i - 1].h : 88,
      i ? lateral[i - 1].w : 136,
    );
  }
  const maps = conv(result, weights('scratch.output_conv1'), 1, false);
  const last = resize(maps, 154, 238, read('uv3'));
  const z = conv(last, weights('scratch.output_conv2.0'), 1, false);
  return output(z, weights('scratch.output_conv2.2'));
}

// Convert a non-overlapping transposed convolution into a single matrix
// followed by a spatial shuffle. Input weights are [in,out,dy,dx].
export function pixelWeights({ w, b, shape: [c, n, h, k] }) {
  if (h !== k || c !== n || w.length !== c * n * k * k || b.length !== n)
    throw Error('upsample layout');
  const a = new Float32Array(w.length),
    bias = new Float32Array(k * k * n);
  for (let t = 0; t < k * k; t++)
    for (let j = 0; j < n; j++) {
      const row = t * n + j;
      bias[row] = b[j];
      for (let i = 0; i < c; i++) a[row * c + i] = w[(i * n + j) * k * k + t];
    }
  return { w: a, b: bias, shape: [n * k * k, c, 1, 1] };
}

// Transform the rows in double precision before rounding the columns into the GPU or SIMD panel.
function transformKernel(w, s, a, wt, offset, plane) {
  for (let i = 0; i < 3; i++) {
    const j = s + 3 * i,
      x = w[j],
      y = w[j + 1],
      z = w[j + 2];
    a[4 * i] = x;
    a[4 * i + 1] = (x + y + z) * 0.5;
    a[4 * i + 2] = (x - y + z) * 0.5;
    a[4 * i + 3] = z;
  }
  for (let j = 0; j < 4; j++) {
    const x = a[j],
      y = a[j + 4],
      z = a[j + 8],
      t = j * plane + offset;
    wt[t] = x;
    wt[t + 4 * plane] = (x + y + z) * 0.5;
    wt[t + 8 * plane] = (x - y + z) * 0.5;
    wt[t + 12 * plane] = z;
  }
}

// G W G^T in transform-major order. Choose contiguous GPU or 16-wide SIMD panels.
export function winWeights({ w, shape: [n, c, h, k] }, simd = false) {
  if (h !== 3 || k !== 3 || c % 16 || n % 16 || w.length !== n * c * 9) throw Error('3x3 layout');
  const wt = new Float32Array(16 * c * n);
  const a = new Float64Array(12);
  for (let o = 0; o < n; o++)
    for (let d = 0; d < c; d++) {
      const offset = simd ? (o & ~15) * c + d * 16 + (o & 15) : d * n + o;
      transformKernel(w, (o * c + d) * 9, a, wt, offset, c * n);
    }
  return wt;
}
