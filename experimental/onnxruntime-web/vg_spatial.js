// SPDX-License-Identifier: MIT
// Two-view DPT from the VGGT research kernels, using the shared SIMD tiles.
import { binary } from './vg_kernel.js';
import { arena } from './arena.js';
import { multiply } from './simd_linear.js';
import { pack } from './ph_linear.js';
import { dpt, checkFeatures, featureSize, pixelWeights, winWeights } from './vg_dpt.js';

function normalize(m, x, y, gain, bias) {
  let mean = 0,
    ss = 0;
  for (let j = 0; j < 2048; j++) mean += m[x + j];
  mean /= 2048;
  for (let j = 0; j < 2048; j++) ss += (m[x + j] - mean) ** 2;
  const scale = 1 / Math.sqrt(ss / 2048 + 1e-5);
  for (let j = 0; j < 2048; j++) m[y + j] = (m[x + j] - mean) * scale * m[gain + j] + m[bias + j];
}

function addInto(m, a, b, count) {
  for (let i = 0; i < count; i++) m[a + i] += m[b + i];
}
function relu(m, p, count) {
  for (let i = p; i < p + count; i++) m[i] = Math.max(0, m[i]);
}
function norm(ctx, x, { w, b }) {
  const { image, put, plan } = ctx;
  const y = image(11, 17, 2048),
    s = put(w),
    t = put(b);
  plan.push((m) => {
    for (let i = 0; i < 2; i++)
      for (let r = 0; r < 187; r++)
        normalize(m, x + (192 * i + 5 + r) * 2048, y.p + (i * 187 + r) * 2048, s, t);
  });
  return y;
}
function position(put, uv, h, w, c) {
  if (uv.length !== h * w * c) throw Error('UV shape');
  const a = new Float32Array(uv.length);
  for (let d = 0; d < c; d++) for (let j = 0; j < h * w; j++) a[j * c + d] = uv[d * h * w + j];
  return put(a);
}

function addPosition(m, y, pos) {
  if (!pos) return;
  const size = y.h * y.w * y.c;
  addInto(m, y.p, pos, size);
  addInto(m, y.p + size, pos, size);
}
function linear(ctx, x, { w, b, shape: [n, c] }, uv) {
  const { image, alloc, put, f, plan } = ctx;
  const y = image(x.h, x.w, n),
    count = x.h * x.w;
  const W = alloc(w.length),
    B = put(b);
  pack(new Float32Array(f.memory.buffer), W, w, c, n);
  const pos = uv && position(put, uv, x.h, x.w, n);
  plan.push((m) => {
    for (let j = 0; j < n; j += 256)
      multiply(f, x.p, W + j * c, B + j, y.p + j, 2 * count, c, Math.min(n - j, 256), c, n);
    addPosition(m, y, pos);
  });
  return y;
}
function up(ctx, x, filter) {
  const { image, plan } = ctx;
  const k = filter.shape[2],
    z = linear(ctx, x, pixelWeights(filter));
  const { w, h, c } = x,
    y = image(h * k, w * k, c);
  plan.push((m) => {
    for (let i = 0; i < 2 * h; i++)
      for (let j = 0; j < w; j++)
        for (let t = 0; t < k; t++) {
          const s = z.p + ((i * w + j) * k + t) * k * c;
          m.copyWithin(y.p + ((i * k + t) * w + j) * k * c, s, s + k * c);
        }
  });
  return y;
}
function add(ctx, x, y) {
  const { plan } = ctx;
  plan.push((m) => addInto(m, x.p, y.p, 2 * x.h * x.w * x.c));
  return x;
}
function resize(ctx, x, h, w, uv) {
  const { image, put, plan } = ctx;
  const c = x.c,
    y = image(h, w, c);
  const pos = uv && position(put, uv, h, w, c);
  const dx = Math.fround((x.w - 1) / (w - 1)),
    dy = Math.fround((x.h - 1) / (h - 1));
  plan.push((m) => {
    for (let i = 0; i < 2 * h; i++) {
      const v = Math.min(x.h - 1, Math.fround((i % h) * dy)),
        row = Math.floor(v),
        t = v - row;
      const base = x.p + ((i >= h ? x.h : 0) + row) * x.w * c;
      for (let j = 0; j < w; j++) {
        const u = Math.min(x.w - 1, Math.fround(j * dx)),
          col = Math.floor(u),
          s = u - col;
        const a = base + col * c,
          b = col + 1 < x.w ? a + c : a;
        const e = row + 1 < x.h ? x.w * c : 0;
        const dest = y.p + (i * w + j) * c;
        for (let d = 0; d < c; d++) {
          const top = m[a + d] + s * (m[b + d] - m[a + d]);
          const bot = m[a + e + d] + s * (m[b + e + d] - m[a + e + d]);
          m[dest + d] = top + t * (bot - top);
        }
      }
    }
    addPosition(m, y, pos);
  });
  return y;
}

// Two 11 x 17 views produce 108 stride-two patches with zero padding.
function gatherPatches(m, scratch, x, c) {
  m.fill(0, scratch, scratch + 108 * 9 * c);
  for (let i = 0; i < 12; i++)
    for (let j = 0; j < 9; j++)
      for (let k = 0; k < 9; k++) {
        const a = (i % 6) * 2 + Math.floor(k / 3) - 1,
          d = j * 2 + (k % 3) - 1;
        if (a < 0 || a >= 11 || d < 0 || d >= 17) continue;
        const s = x.p + ((i >= 6 ? 187 : 0) + a * 17 + d) * c;
        m.copyWithin(scratch + ((i * 9 + j) * 9 + k) * c, s, s + c);
      }
}
function down(ctx, x, { w, b, shape: [n, c] }) {
  const { image, put, plan, scratch, f } = ctx;
  const y = image(6, 9, n),
    packed = new Float32Array(w.length);
  for (let o = 0; o < n; o++)
    for (let k = 0; k < 9; k++)
      for (let i = 0; i < c; i++)
        packed[(o & ~15) * 9 * c + (k * c + i) * 16 + (o & 15)] = w[(o * c + i) * 9 + k];
  const W = put(packed),
    B = put(b);
  plan.push((m) => {
    gatherPatches(m, scratch, x, c);
    for (let j = 0; j < n; j += 32)
      multiply(
        f,
        scratch,
        W + j * 9 * c,
        B + j,
        y.p + j,
        108,
        9 * c,
        Math.min(32, n - j),
        9 * c,
        n,
      );
  });
  return y;
}

function transformInput(m, f, tile, base) {
  const { scratch, step, tx, h, w, c, H, L, rows } = tile;
  m.fill(0, scratch, tx);
  for (let i = 0; i < h; i++) {
    const s = base + i * w * c,
      p = scratch + (i + 1) * step + c;
    m.copyWithin(p, s, s + w * c);
  }
  for (let i = 0, r = 0; i < H; i += 2)
    for (let j = 0; j < L; j += 2, r++) {
      f.input4(
        4 * (scratch + i * step + j * c),
        4 * step,
        4 * c,
        4 * (tx + r * c),
        16 * rows * c,
        4 * rows * c,
        0,
        c,
      );
    }
}

function transformOutput(m, f, tile, dest) {
  const { ty, n, B, h, w, H, L, rows, edge } = tile;
  for (let i = 0, r = 0; i < H; i += 2) {
    const z = H === h && L === w ? dest + i * w * n : edge;
    for (let j = 0; j < L; j += 2, r++)
      f.output2(
        4 * (ty + r * n),
        16 * rows * n,
        4 * rows * n,
        4 * (z + j * n),
        4 * L * n,
        4 * n,
        4 * B,
        n,
      );
    if (z === edge)
      for (let u = 0; u < 2 && i + u < h; u++) {
        const s = edge + u * L * n;
        m.copyWithin(dest + (i + u) * w * n, s, s + w * n);
      }
  }
}
function conv(ctx, x, filter, stride, act, skip) {
  const { image, put, plan, scratch, f, zeros } = ctx;
  if (stride === 2) return down(ctx, x, filter);
  const { w, h, c } = x,
    {
      b,
      shape: [n],
    } = filter;
  const W = put(winWeights(filter, true)),
    B = b ? put(b) : zeros;
  const y = image(h, w, n),
    H = (h + 1) & ~1,
    L = (w + 1) & ~1,
    rows = (H * L) / 4;
  const step = (L + 2) * c,
    tx = scratch + (H + 2) * step,
    ty = tx + 16 * rows * c;
  const edge = ty + 16 * rows * n,
    end = edge + 2 * L * n;
  if (end > scratch + 54 * 1024 * 1024 || rows < 5) throw Error('DPT workspace');

  const tile = { scratch, step, tx, ty, edge, h, w, c, n, H, L, rows, B };
  plan.push((m) => {
    // Upstream uses in-place ReLU. The residual reads the clamped input.
    if (act) relu(m, x.p, 2 * h * w * c);
    for (let view = 0; view < 2; view++) {
      const base = x.p + view * h * w * c,
        dest = y.p + view * h * w * n;
      transformInput(m, f, tile, base);
      for (let k = 0; k < 16; k++) {
        multiply(f, tx + k * rows * c, W + k * n * c, zeros, ty + k * rows * n, rows, c, n);
      }
      transformOutput(m, f, tile, dest);
    }
    if (skip) addInto(m, y.p, skip.p, 2 * h * w * n);
  });
  return y;
}

function readMaps(m, x, dst, n, size) {
  const a = new Float32Array(size * (n - 1)),
    conf = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    for (let d = 0; d < n - 1; d++) {
      const v = m[dst + i * n + d];
      a[i * (n - 1) + d] = n === 2 ? Math.exp(v) : Math.sign(v) * Math.expm1(Math.abs(v));
    }
    conf[i] = 1 + Math.exp(m[dst + i * n + n - 1]);
  }
  const key = n === 2 ? 'depth' : 'world_points';
  return {
    [key]: { array: a, dims: [1, 2, x.h, x.w, n - 1] },
    [key + '_conf']: { array: conf, dims: [1, 2, x.h, x.w] },
  };
}
function output(ctx, x, { w, b, shape: [n, c] }) {
  const { put, alloc, plan } = ctx;
  if (c !== 32 || ![2, 4].includes(n)) throw Error('DPT final projection');
  const W = put(w),
    B = put(b),
    size = 2 * x.h * x.w;
  const dst = alloc(n * size);
  plan.push((m) => {
    relu(m, x.p, c * size);
    for (let i = 0; i < size; i++)
      for (let j = 0; j < n; j++) {
        let v = m[B + j];
        for (let d = 0; d < c; d++) v += m[x.p + i * c + d] * m[W + j * c + d];
        m[dst + i * n + j] = v;
      }
  });
  return (m) => readMaps(m, x, dst, n, size);
}
export async function spatial(build) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports,
    alloc = arena(f.memory);
  const zeros = alloc(4096);
  const scratch = alloc(54 * 1024 * 1024);
  const features = Array.from({ length: 4 }, () => alloc(featureSize));
  const plan = [];
  const image = (h, w, c) => ({ h, w, c, p: alloc(2 * h * w * c) });
  const put = (x) => alloc(x.length, x);

  const ctx = { f, alloc, zeros, scratch, plan, image, put };
  const read = build(features, {
    norm: norm.bind(null, ctx),
    linear: linear.bind(null, ctx),
    conv: conv.bind(null, ctx),
    up: up.bind(null, ctx),
    resize: resize.bind(null, ctx),
    add: add.bind(null, ctx),
    output: output.bind(null, ctx),
  });
  // Allocations can grow the heap. Bind its view only after building the whole plan.
  const m = new Float32Array(f.memory.buffer);
  return {
    predict(input) {
      checkFeatures(input);
      for (const [i, t] of input.entries()) m.set(t, features[i]);
      for (const command of plan) command(m);
      return read(m);
    },
  };
}

export async function head(net) {
  return spatial((features, ops) => dpt(net, features, ops));
}
