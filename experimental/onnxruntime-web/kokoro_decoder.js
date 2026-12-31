// SPDX-License-Identifier: MIT
// W15 Kokoro residual blocks. All offsets are in float elements except
// the arguments passed to WASM, which use byte addresses.
function panels(t, d) {
  return Math.ceil((Math.ceil(t / (6 * d)) * d) / 16) * 16;
}
// Columns of tiles that are transformed at a time. Each column is computed alone,
// so this number changes the size of the workspace but not a bit of the result.
const span = 256;

function layout(start, c, t) {
  const columns = Math.max(...[1, 3, 5].map((d) => panels(t, d)));
  const size = c * t,
    stride = t + 320,
    area = c * stride;
  const zero = start,
    style = zero + columns,
    index = style + 512,
    base = index + columns;
  const tmp = base + size + 16,
    act = tmp + size + 16,
    out = act + area,
    skip = out + size + 16;
  const right = skip + size + 16,
    left = right + size + 16,
    partial = left + size + 16;
  const second = partial + area,
    packed = second + area,
    planes = Math.min(columns, span) * c * 12,
    product = packed + planes;
  const pages = Math.ceil((product + planes) / 16384);
  return {
    pages,
    columns,
    c,
    t,
    size,
    stride,
    zero,
    style,
    index,
    base,
    tmp,
    act,
    out,
    skip,
    right,
    left,
    partial,
    second,
    packed,
    product,
  };
}

// 1.5 GiB in 64 KiB pages: the weights and the workspace together.
const maxPages = 24576;

// Make room for both stages of one call, given the shapes of their noise inputs.
// Growing detaches every view of this memory, so the caller must be the only
// call that uses the decoder.
export function reserve(memory, start, shapes) {
  const pages = Math.max(...shapes.map(([, c, t]) => layout(start, c, t).pages));
  const current = memory.buffer.byteLength / 65536;
  if (pages <= current) return true;
  if (pages > maxPages) return false;
  try {
    memory.grow(pages - current);
    return true;
  } catch (error) {
    if (error instanceof RangeError) return false;
    throw error;
  }
}

function workspace(memory, start, c, t) {
  const work = layout(start, c, t);
  const { pages, zero, style, act, out, index, columns } = work;
  if (pages * 65536 > memory.buffer.byteLength) throw RangeError('Invalid Kokoro workspace size');
  const m = new Float32Array(memory.buffer);
  m.fill(0, zero, style);
  m.fill(0, act, out);
  const indices = new Int32Array(memory.buffer, index * 4, columns);
  return { ...work, m, indices };
}

function convolve(f, work, layer, x, y) {
  const { c, t, stride, zero, style, index, indices, act, partial, second, packed, product } = work;
  const { width, dilation: d, offset: a, tiles } = layer;
  const center = act + 48,
    M = panels(t, d);
  f.activate(
    x * 4,
    center * 4,
    a * 4,
    (a + c) * 4,
    (a + 2 * c) * 4,
    style * 4,
    (style + c) * 4,
    t * 4,
    c,
    (stride - t) * 4,
  );
  for (let q = 0; q < M; q++) indices[q] = (Math.floor(q / d) * 6 * d + (q % d)) * 4;
  for (let first = 0; first < M; first += span) {
    const n = Math.min(span, M - first),
      from = (index + first) * 4,
      to = from + n * 4,
      plane = c * n;
    for (const { offset, r, base } of tiles) {
      const pos = center + (offset - (width >> 1)) * d;
      f['in' + r + 'd' + d](pos * 4, packed * 4, from, to, c, stride * 4, plane * 4, (c - 1) * 64);
      for (let p = 0; p < r + 5; p++) {
        const weight = base + p * c * c,
          ip = packed + p * plane,
          op = product + p * plane;
        for (let row = 0; row < c; row += 4)
          f.gemm(
            (weight + row * c) * 4,
            ip * 4,
            zero * 4,
            (op + row * n) * 4,
            c,
            n / 16,
            c * 4,
            n * 4,
          );
      }
      const y = offset ? second : partial;
      f['out' + r + 'd' + d](y * 4, product * 4, from, to, c, stride * 4, plane * 4, 0);
    }
  }
  f.merge(partial * 4, second * 4, y * 4, (a + 3 * c) * 4, t * 4, stride * 4, c, tiles.length - 1);
}

export function decode(f, layout, stage, src, noise, upsampled) {
  const [, c, t] = noise.dims;
  if (c !== 256 >> stage || t % 4 !== stage || t < 4 || upsampled.data.length !== c * t)
    throw Error('Invalid Kokoro upsample shape');
  const work = workspace(f.memory, layout.base, c, t);
  const { m, base, tmp, out, size, skip, right, left, style } = work;
  function residual(block, dst) {
    const layers = layout.blocks[block];
    for (let j = 0; j < layers.length; j += 2) {
      m.set(src[layers[j].fc].data, style);
      convolve(f, work, layers[j], dst, tmp);
      m.set(src[layers[j + 1].fc].data, style);
      convolve(f, work, layers[j + 1], tmp, out);
      f.add(out * 4, dst * 4, dst * 4, (dst + size) * 4);
    }
  }
  m.set(noise.data, base);
  if (stage === 0) residual(0, base);
  m.set(upsampled.data, skip);
  f.add(base * 4, skip * 4, base * 4, (base + size) * 4);
  m.copyWithin(right, base, base + size);
  m.copyWithin(left, base, base + size);
  const first = 1 + 3 * stage;
  residual(first, base);
  residual(first + 1, right);
  residual(first + 2, left);
  f.avg3(base * 4, right * 4, left * 4, (base + size) * 4);
  return m.subarray(base, base + size);
}
