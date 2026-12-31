// SPDX-License-Identifier: MIT
// F(2x2,3x3). Stream two tile rows at a time through the 16 transformed
// planes. Space planes by 32 extra floats to reduce cache set conflicts.
function layout(scratch, side, ci, co) {
  const stride = (side + 2) * ci;
  const frame = scratch + co;
  const tx = frame + 6 * stride;
  const px = side * ci + 32,
    py = side * co + 32;
  const ty = tx + 16 * px;
  if (side % 2 || side < 10 || ty + 16 * py > scratch + 2 ** 22)
    throw Error('Unsupported Winograd geometry');
  return { frame, stride, tx, ty, px, py };
}

// Four output rows need six input rows, including the two halo rows.
// Keep only this band in scratch, even at 256x256.
function pad(m, input, { frame, stride }, side, channels, start, stop) {
  for (let i = start - 1; i <= stop; i++) {
    const row = frame + (i - start + 1) * stride;
    if (i < 0 || i >= side) {
      m.fill(0, row, row + stride);
      continue;
    }
    const offset = input + i * side * channels;
    m.fill(0, row, row + channels);
    m.copyWithin(row + channels, offset, offset + side * channels);
    m.fill(0, row + stride - channels, row + stride);
  }
}

function multiply(f, { tx, ty, px, py }, { ci, co, weight, scratch }, rows) {
  for (let plane = 0; plane < 16; plane++) {
    const x = tx + plane * px,
      y = ty + plane * py;
    const w = weight + plane * co * ci;
    for (let j = 0; j < rows; j += 5) {
      // The final tile may overlap a preceding tile. Every output is overwritten.
      const off = Math.min(j, rows - 5);
      f.gemm(
        4 * (x + off * ci),
        4 * w,
        4 * scratch,
        4 * (y + off * co),
        ci,
        co / 16,
        ci * 4,
        co * 4,
      );
    }
  }
}

export function winograd(f, spec) {
  const { side, ci, co, scratch, input, output, bias } = spec;
  const planes = layout(scratch, side, ci, co);
  const { frame, stride, tx, ty, px, py } = planes;
  return (memory) => {
    memory.fill(0, scratch, frame);
    for (let start = 0; start < side; start += 4) {
      const stop = Math.min(side, start + 4);
      pad(memory, input, planes, side, ci, start, stop);
      const rows = ((stop - start) * side) / 4;
      for (let t = 0; t < rows; t++) {
        const pos = 2 * Math.floor((t * 2) / side) * stride + ((2 * t) % side) * ci;
        f.input4(4 * (frame + pos), 4 * stride, 4 * ci, 4 * (tx + t * ci), 16 * px, 4 * px, 0, ci);
      }
      multiply(f, planes, spec, rows);
      for (let t = 0; t < rows; t++) {
        const pos = (start + 2 * Math.floor((t * 2) / side)) * side + ((2 * t) % side);
        f.output2(
          4 * (ty + t * co),
          16 * py,
          4 * py,
          4 * (output + pos * co),
          4 * side * co,
          4 * co,
          4 * bias,
          co,
        );
      }
    }
  };
}

export function filters(m, w, u, ci, co) {
  const g = (a, b, c) => [a, (a + b + c) * 0.5, (a - b + c) * 0.5, c];
  const tmp = new Float64Array(12);
  for (let o = 0; o < co; o++)
    for (let d = 0; d < ci; d++) {
      const src = (o * ci + d) * 9;
      for (let i = 0; i < 3; i++) {
        const s = src + i * 3;
        tmp.set(g(w[s], w[s + 1], w[s + 2]), 4 * i);
      }
      const dst = u + (o & ~15) * ci + d * 16 + (o & 15);
      for (let j = 0; j < 4; j++) {
        const v = g(tmp[j], tmp[j + 4], tmp[j + 8]);
        for (let i = 0; i < 4; i++) m[dst + (i * 4 + j) * ci * co] = v[i];
      }
    }
}
