// SPDX-License-Identifier: MIT
// B1 SD 1.5 F(4,3) for the 22 selected NHWC convolutions. Each module
// imports the existing SIMD memory and leaves the GEMM implementation intact.
import {
  ADD, GEU, I32, V128, VADD, VMUL, VSUB, f32, get, i32, inc, loop, section, set, splat, str, uleb, vec,
} from '../wasm/encoder.mjs';

const block = 320; // Output channels per panel.
const shapes = [
  [64, 320, 320], [32, 320, 640], [32, 640, 640], [32, 1280, 1280], [32, 1920, 640],
  [32, 1280, 640], [32, 960, 640], [64, 640, 640], [64, 960, 320], [64, 640, 320],
];

// Same balanced matrices as wgsl/vision_conv.mjs. G already includes the
// reciprocal scales of the six rows of Bᵀ. The WASM entry stays DOM-free.
const BT = [
  [1, 0, -1.25, 0, 0.25, 0], [0, -1, -1, 0.25, 0.25, 0],
  [0, 1, -1, -0.25, 0.25, 0], [0, -1, -0.5, 1, 0.5, 0],
  [0, 1, -0.5, -1, 0.5, 0], [0, 1, 0, -1.25, 0, 0.25],
];
const G = [
  [1, 0, 0], [-2 / 3, -2 / 3, -2 / 3], [-2 / 3, 2 / 3, -2 / 3],
  [1 / 12, 1 / 6, 1 / 3], [1 / 12, -1 / 6, 1 / 3], [0, 0, 4],
];
const AT = [
  [1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1],
];

// Compile F d Fᵀ on four channels at a time. The first pass transforms
// columns into locals. The second pass writes rows directly into their
// destination layout. All displacements are fixed for a given shape.
function transform(name, F, channels, read, write, bias = false) {
  const input = 0, output = 1, add = 2, end = 3;
  const width = F[0].length, height = F.length, tmp = 4;
  const mid = tmp + width, gamma = mid + height * width;
  function dot(index, row) {
    const bytes = [];
    for (let i = 0; i < row.length; i++) {
      const c = row[i];
      if (!c) continue;
      const more = bytes.length > 0;
      bytes.push(...get(index(i)));
      const multiplier = more ? Math.abs(c) : c;
      if (multiplier !== 1) bytes.push(...f32(multiplier), ...splat, ...VMUL);
      if (more) bytes.push(...(c > 0 ? VADD : VSUB));
    }
    return bytes;
  }
  const body = [];
  if (bias) body.push(...get(add), 0xfd, 0, 4, 0, ...set(gamma));
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < width; y++)
      body.push(...get(input), 0xfd, 0, 4, ...uleb(4 * read(y, x)), ...set(tmp + y));
    for (let y = 0; y < height; y++)
      body.push(...dot(k => tmp + k, F[y]), ...set(mid + y * width + x));
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < height; x++) {
    body.push(...get(output), ...dot(k => mid + y * width + k, F[x]));
    if (bias) body.push(...get(gamma), ...VADD);
    body.push(0xfd, 0x0b, 4, ...uleb(4 * write(y, x)));
  }
  body.push(...inc(input, 16), ...inc(output, 16), ...inc(add, 16));
  return {
    name,
    locals: [[1, I32], [gamma - tmp + 1, V128]],
    body: [...get(input), ...i32(channels * 4), ADD, ...set(end), ...loop([...get(input), ...get(end), GEU], body)],
  };
}

// Three (input, output, bias) -> void exports. Unlike standalone cores,
// these modules share one imported zero-based address space with GEMM.
function moduleBytes(H, C, N, T) {
  const fns = [
    transform('weights', G, C, (y, x) => (y * 3 + x) * C, (y, x) => (y * 6 + x) * block * C),
    transform('input', BT, C, (y, x) => (y * (H + 2) + x) * C, (y, x) => (y * 6 + x) * T * C),
    transform('output', AT, block, (y, x) => (y * 6 + x) * T * block, (y, x) => (y * H + x) * N, true),
  ];
  const code = fns.map(fn => {
    const body = [...vec(fn.locals.map(([n, type]) => [...uleb(n), type])), ...fn.body, 0x0b];
    return [...uleb(body.length), ...body];
  });
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, vec(fns.map(() => [0x60, 3, I32, I32, I32, 0]))),
    ...section(2, vec([[...str('env'), ...str('memory'), 2, 0, 1]])),
    ...section(3, vec(fns.map((_, i) => uleb(i)))),
    ...section(7, vec([[...str('memory'), 2, 0], ...fns.map((fn, i) => [...str(fn.name), 0, ...uleb(i)])])),
    ...section(10, vec(code)),
  ]);
}

function compile(memory, H, C, N) {
  const T = H * H / 16;
  // Byte offsets. V persists across output blocks. U and M cover only
  // one block, and W reuses padded X after the input transform.
  const u = 0, v = 36 * block * C * 4;
  const m = v + 36 * T * C * 4, bias = m + 36 * T * block * 4;
  const temp = bias + N * 4, padded = (H + 2) ** 2 * C * 4;
  const y = temp + Math.max(padded, block * 9 * C * 4);
  const bytes = y + H * H * N * 4;
  if (!Number.isSafeInteger(bytes) || bytes > 128 * 1024 ** 2 || N % block)
    throw new RangeError('Invalid SD Winograd workspace');
  const module = new WebAssembly.Module(moduleBytes(H, C, N, T));
  const wasm = new WebAssembly.Instance(module, { env: { memory } }).exports;
  if (wasm.memory !== memory || !['weights', 'input', 'output'].every(k => typeof wasm[k] === 'function'))
    throw new Error('Invalid SD Winograd module');
  return { H, C, N, T, u, v, m, bias, temp, padded, y, bytes, wasm };
}

function tensor(value, length, buffer) {
  if (!(value instanceof Float32Array) || value.length !== length || value.buffer === buffer)
    throw new RangeError('Invalid SD Winograd tensor extent or scratch alias');
}

export function createSdWinograd(ops, count) {
  const memory = ops.mem;
  let required = 0, active = false;
  function ready() {
    const e = ops.e;
    return ops.mem === memory && ops.isSimd === true && ops.sdFmaReady === true && ops.sdSoftmaxReady === true &&
      typeof e?.gemm_fma_f32 === 'function' && (e.memory === undefined || e.memory === memory) &&
      memory.buffer.byteLength >= required;
  }
  if (!(memory instanceof WebAssembly.Memory) || typeof count !== 'function' ||
      typeof ops._ensureBytes !== 'function' || !ready())
    throw new TypeError('SD Winograd requires SIMD softmax, FMA, memory and a dispatch counter');
  const programs = shapes.map(([H, C, N]) => compile(memory, H, C, N));
  required = Math.max(...programs.map(p => p.bytes));
  ops._ensureBytes(required);
  if (!ready()) throw new Error('SD Winograd workspace unavailable');

  function lookup(H, C, N) {
    return programs.find(p => p.H === H && p.C === C && p.N === N);
  }
  function run(x, w, b, H, C, N) {
    if (active) throw new Error('SD Winograd workspace in use');
    if (!ready()) throw new Error('SD Winograd unavailable');
    const program = lookup(H, C, N);
    if (!program) throw new RangeError('Unsupported SD Winograd shape');
    const { T, u, v, m, bias, temp, padded, y, bytes, wasm } = program;
    // Other operations may grow memory and detach old typed arrays.
    const buffer = memory.buffer;
    tensor(x, H * H * C, buffer);
    tensor(w, N * 9 * C, buffer);
    tensor(b, N, buffer);
    const data = new Float32Array(buffer, 0, bytes / 4), scratch = temp / 4;
    active = true;
    try {
      data.fill(0, scratch, scratch + padded / 4);
      for (let row = 0; row < H; row++)
        data.set(x.subarray(row * H * C, (row + 1) * H * C), scratch + ((row + 1) * (H + 2) + 1) * C);
      data.set(b, bias / 4);
      for (let t = 0; t < T; t++) {
        const row = 4 * Math.floor(t / (H / 4)), col = 4 * (t % (H / 4));
        wasm.input(temp + (row * (H + 2) + col) * C * 4, v + t * C * 4, 0);
        count('input', C);
      }
      for (let start = 0; start < N; start += block) {
        data.set(w.subarray(start * 9 * C, (start + block) * 9 * C), scratch);
        for (let o = 0; o < block; o++) {
          wasm.weights(temp + o * 9 * C * 4, u + o * C * 4, 0);
          count('weights', C);
        }
        for (let i = 0; i < 36; i++) {
          ops.e.gemm_fma_f32(u + i * block * C * 4, v + i * T * C * 4, m + i * T * block * 4, T, C, block);
          count('gemm_fma_f32', T, C, block);
        }
        for (let t = 0; t < T; t++) {
          const row = 4 * Math.floor(t / (H / 4)), col = 4 * (t % (H / 4));
          wasm.output(m + t * block * 4, y + ((row * H + col) * N + start) * 4, bias + start * 4);
          count('output', block);
        }
      }
      return data.slice(y / 4, y / 4 + H * H * N);
    } finally { active = false; }
  }
  return { run, ready, supports: (H, C, N) => !!lookup(H, C, N) };
}
