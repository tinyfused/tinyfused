// SPDX-License-Identifier: MIT
// WASM SIMD128 core: small f32 kernels for audio / no-GPU paths where a WebGPU submit costs more than the work.
// The modules are assembled here, at load, by a ~60-line binary encoder (encoder.mjs; no wabt / no build step; the bytes are
// deterministic, see `simdCoreBytes`). Two modules with one ABI: `simd128` (f32x4 inner loops) and `scalar`
// (same arithmetic, one lane), chosen by WebAssembly.validate; `forceScalar` picks the scalar one for testing.
//
// Exports use byte offsets into little-endian f32 memory. The optional SD
// kernels, FLAN S6 and ViT packed projection require a relaxed SIMD rounding check.
//   simd() -> i32                                   1 in the SIMD module, 0 in the scalar one (which path ran)
//   dot(a, b, n) -> f32                             4 lane partial sums, then ((l0 + l1) + (l2 + l3)), then tail
//   gemv_f32(w, x, y, rows, cols)                   y[r] = dot(W[r, :], x)
//   conv1d_f32(x, w, y, n, k)                       valid cross-correlation, y[i] = Σ_j x[i + j] · w[j], n − k + 1 outputs
//   layernorm_f32(x, g, b, y, n, eps)               two-pass (mean, then centred variance)
//   radix2_fft_f32(re, im, n, tw)                   in-place iterative radix-2 DIT FFT (bit reversal + stages);
//                                                   tw = fftTwiddles(n): per stage (half = 1, 2, 4 …) contiguous
//                                                   cos / sin(−π k / half), re block then im block

import { flan16Options, ADD, AND, EMPTY, EQZ, F32, FADD, FCVT_U, FDIV, FMUL, FSQRT, FSUB, GEU, I32, LTU, MUL, SHL, SHRU, SUB, V128, VADD, VMUL, VSUB, XOR, addr, f32, get, i32, inc, lane, ld, loop, moduleBytes, past, set, splat, st, tee, uleb, vld, vst, vzero } from './encoder.mjs';

function functions(simd) {
  // The scalar module must not mention v128 anywhere (an engine without SIMD128 rejects even an unused v128 local),
  // so its vector locals become f32 placeholders: same local indices, never touched by the scalar bodies.
  const VL = simd ? V128 : F32;
  const fns = [];
  // 0: simd() -> i32
  fns.push({ type: [[], [I32]], name: 'simd', locals: [], body: [...i32(simd ? 1 : 0)] });

  // 1: dot(a, b, n) -> f32 ; locals: 3 i, 4 acc(v128), 5 s(f32)
  {
    const a = 0, b = 1, n = 2, i = 3, acc = 4, s = 5;
    const body = [];
    if (simd) {
      body.push(...vzero, ...set(acc),
        ...loop(past(i, n, 4), [...get(acc), ...addr(a, i), ...vld, ...addr(b, i), ...vld, ...VMUL, ...VADD, ...set(acc), ...inc(i, 4)]),
        ...get(acc), ...lane(0), ...get(acc), ...lane(1), FADD, ...get(acc), ...lane(2), ...get(acc), ...lane(3), FADD, FADD, ...set(s));
    }
    body.push(...loop(past(i, n, 1), [...get(s), ...addr(a, i), ...ld, ...addr(b, i), ...ld, FMUL, FADD, ...set(s), ...inc(i, 1)]), ...get(s));
    fns.push({ type: [[I32, I32, I32], [F32]], name: 'dot', locals: [[1, I32], [1, VL], [1, F32]], body });
  }
  const DOT = 1;

  // 2: gemv_f32(w, x, y, rows, cols) ; locals: 5 r
  {
    const w = 0, x = 1, y = 2, rows = 3, cols = 4, r = 5;
    const body = loop(past(r, rows, 1), [
      ...addr(y, r),
      ...get(w), ...get(r), ...get(cols), MUL, ...i32(2), SHL, ADD, ...get(x), ...get(cols), 0x10, DOT,
      ...st, ...inc(r, 1)]);
    fns.push({ type: [[I32, I32, I32, I32, I32], []], name: 'gemv_f32', locals: [[1, I32]], body });
  }

  // 3: conv1d_f32(x, w, y, n, k) ; locals: 5 m, 6 i, 7 j, 8 acc(v128), 9 s(f32), 10 ij
  {
    const x = 0, w = 1, y = 2, n = 3, k = 4, m = 5, i = 6, j = 7, acc = 8, s = 9, ij = 10;
    const body = [0x02, EMPTY, ...get(n), ...get(k), LTU, 0x0d, 0, ...get(n), ...get(k), SUB, ...i32(1), ADD, ...set(m)];
    if (simd) {
      body.push(...loop(past(i, m, 4), [
        ...vzero, ...set(acc), ...i32(0), ...set(j),
        ...loop(past(j, k, 1), [
          ...get(i), ...get(j), ADD, ...set(ij),
          ...get(acc), ...addr(w, j), ...ld, ...splat, ...addr(x, ij), ...vld, ...VMUL, ...VADD, ...set(acc), ...inc(j, 1)]),
        ...addr(y, i), ...get(acc), ...vst, ...inc(i, 4)]));
    }
    body.push(...loop(past(i, m, 1), [
      ...f32(0), ...set(s), ...i32(0), ...set(j),
      ...loop(past(j, k, 1), [
        ...get(i), ...get(j), ADD, ...set(ij),
        ...get(s), ...addr(w, j), ...ld, ...addr(x, ij), ...ld, FMUL, FADD, ...set(s), ...inc(j, 1)]),
      ...addr(y, i), ...get(s), ...st, ...inc(i, 1)]), 0x0b);
    fns.push({ type: [[I32, I32, I32, I32, I32], []], name: 'conv1d_f32', locals: [[3, I32], [1, VL], [1, F32], [1, I32]], body });
  }

  // 4: layernorm_f32(x, g, b, y, n, eps) ; locals: 6 i, 7 acc(v128), 8 s, 9 mean, 10 rstd, 11 d (f32), 12 sq(v128)
  {
    const x = 0, g = 1, b = 2, y = 3, n = 4, eps = 5, i = 6, acc = 7, s = 8, mean = 9, rstd = 10, d = 11;
    const sum = (term, termV) => {
      const out = [...i32(0), ...set(i), ...f32(0), ...set(s)];
      if (simd) {
        out.push(...vzero, ...set(acc),
          ...loop(past(i, n, 4), [...get(acc), ...termV, ...VADD, ...set(acc), ...inc(i, 4)]),
          ...get(acc), ...lane(0), ...get(acc), ...lane(1), FADD, ...get(acc), ...lane(2), ...get(acc), ...lane(3), FADD, FADD, ...set(s));
      }
      out.push(...loop(past(i, n, 1), [...get(s), ...term, FADD, ...set(s), ...inc(i, 1)]));
      return out;
    };
    const nf = [...get(n), FCVT_U], sq = 12;
    const body = [
      ...sum([...addr(x, i), ...ld], [...addr(x, i), ...vld]),
      ...get(s), ...nf, FDIV, ...set(mean),
      ...sum([...addr(x, i), ...ld, ...get(mean), FSUB, ...tee(d), ...get(d), FMUL],
        [...addr(x, i), ...vld, ...get(mean), ...splat, ...VSUB, ...tee(sq), ...get(sq), ...VMUL]),
    ];
    body.push(
      ...f32(1), ...get(s), ...nf, FDIV, ...get(eps), FADD, FSQRT, FDIV, ...set(rstd),
      ...i32(0), ...set(i));
    if (simd) {
      body.push(...loop(past(i, n, 4), [
        ...addr(y, i),
        ...addr(x, i), ...vld, ...get(mean), ...splat, ...VSUB, ...get(rstd), ...splat, ...VMUL,
        ...addr(g, i), ...vld, ...VMUL, ...addr(b, i), ...vld, ...VADD, ...vst, ...inc(i, 4)]));
    }
    body.push(...loop(past(i, n, 1), [
      ...addr(y, i),
      ...addr(x, i), ...ld, ...get(mean), FSUB, ...get(rstd), FMUL, ...addr(g, i), ...ld, FMUL, ...addr(b, i), ...ld, FADD, ...st, ...inc(i, 1)]));
    fns.push({ type: [[I32, I32, I32, I32, I32, F32], []], name: 'layernorm_f32', locals: [[1, I32], [1, VL], [4, F32], [1, VL]], body });
  }

  // 5: radix2_fft_f32(re, im, n, tw) ; locals: 4 i, 5 j, 6 bit, 7 half, 8 start, 9 k, 10 ia, 11 ib, 12 twr, 13 twi,
  //    14 t(f32), 15 ar, 16 ai, 17 br, 18 bi, 19 wr, 20 wi, 21 tr, 22 ti (f32), 23.. v128: ar br ai bi wr wi tr ti
  {
    const re = 0, im = 1, n = 2, tw = 3, i = 4, j = 5, bit = 6, half = 7, start = 8, k = 9, ia = 10, ib = 11, twr = 12, twi = 13;
    const t = 14, ar = 15, ai = 16, br = 17, bi = 18, wr = 19, wi = 20, tr = 21, ti = 22;
    const VAR = 23, VAI = 24, VBR = 25, VBI = 26, VWR = 27, VWI = 28, VTR = 29, VTI = 30;
    const swap = (base) => [
      ...addr(base, i), ...ld, ...set(t),
      ...addr(base, i), ...addr(base, j), ...ld, ...st,
      ...addr(base, j), ...get(t), ...st];
    const bitrev = [
      ...i32(0), ...set(j), ...i32(1), ...set(i),
      ...loop(past(i, n, 1), [
        ...get(n), ...i32(1), SHRU, ...set(bit),
        ...loop([...get(j), ...get(bit), AND, EQZ], [...get(j), ...get(bit), XOR, ...set(j), ...get(bit), ...i32(1), SHRU, ...set(bit)]),
        ...get(j), ...get(bit), XOR, ...set(j),
        ...get(i), ...get(j), LTU, 0x04, EMPTY, ...swap(re), ...swap(im), 0x0b,
        ...inc(i, 1)]),
    ];
    const scalarFly = (kk) => [
      ...get(start), ...get(kk), ADD, ...set(ia), ...get(ia), ...get(half), ADD, ...set(ib),
      ...get(twr), ...get(kk), ...i32(2), SHL, ADD, ...ld, ...set(wr),
      ...get(twi), ...get(kk), ...i32(2), SHL, ADD, ...ld, ...set(wi),
      ...addr(re, ia), ...ld, ...set(ar), ...addr(im, ia), ...ld, ...set(ai),
      ...addr(re, ib), ...ld, ...set(br), ...addr(im, ib), ...ld, ...set(bi),
      ...get(wr), ...get(br), FMUL, ...get(wi), ...get(bi), FMUL, FSUB, ...set(tr),
      ...get(wr), ...get(bi), FMUL, ...get(wi), ...get(br), FMUL, FADD, ...set(ti),
      ...addr(re, ib), ...get(ar), ...get(tr), FSUB, ...st,
      ...addr(im, ib), ...get(ai), ...get(ti), FSUB, ...st,
      ...addr(re, ia), ...get(ar), ...get(tr), FADD, ...st,
      ...addr(im, ia), ...get(ai), ...get(ti), FADD, ...st];
    const vecFly = [
      ...get(start), ...get(k), ADD, ...set(ia), ...get(ia), ...get(half), ADD, ...set(ib),
      ...get(twr), ...get(k), ...i32(2), SHL, ADD, ...vld, ...set(VWR),
      ...get(twi), ...get(k), ...i32(2), SHL, ADD, ...vld, ...set(VWI),
      ...addr(re, ia), ...vld, ...set(VAR), ...addr(im, ia), ...vld, ...set(VAI),
      ...addr(re, ib), ...vld, ...set(VBR), ...addr(im, ib), ...vld, ...set(VBI),
      ...get(VWR), ...get(VBR), ...VMUL, ...get(VWI), ...get(VBI), ...VMUL, ...VSUB, ...set(VTR),
      ...get(VWR), ...get(VBI), ...VMUL, ...get(VWI), ...get(VBR), ...VMUL, ...VADD, ...set(VTI),
      ...addr(re, ib), ...get(VAR), ...get(VTR), ...VSUB, ...vst,
      ...addr(im, ib), ...get(VAI), ...get(VTI), ...VSUB, ...vst,
      ...addr(re, ia), ...get(VAR), ...get(VTR), ...VADD, ...vst,
      ...addr(im, ia), ...get(VAI), ...get(VTI), ...VADD, ...vst];
    const kLoop = simd
      ? [0x02, EMPTY, ...get(half), ...i32(4), GEU, 0x04, EMPTY,
        ...loop(past(k, half, 4), [...vecFly, ...inc(k, 4)]), 0x0b, 0x0b,
        ...loop(past(k, half, 1), [...scalarFly(k), ...inc(k, 1)])]
      : loop(past(k, half, 1), [...scalarFly(k), ...inc(k, 1)]);
    const stages = [
      ...i32(1), ...set(half),
      ...loop(past(half, n, 1), [
        // twiddle block of this stage: tw + (half − 1)·4 (re), tw + (n − 1 + half − 1)·4 (im)
        ...get(tw), ...get(half), ...i32(1), SUB, ...i32(2), SHL, ADD, ...set(twr),
        ...get(tw), ...get(n), ...get(half), ADD, ...i32(2), SUB, ...i32(2), SHL, ADD, ...set(twi),
        ...i32(0), ...set(start),
        ...loop(past(start, n, 1), [...i32(0), ...set(k), ...kLoop, ...get(start), ...get(half), ...i32(1), SHL, ADD, ...set(start)]),
        ...get(half), ...i32(1), SHL, ...set(half)]),
    ];
    fns.push({ type: [[I32, I32, I32, I32], []], name: 'radix2_fft_f32', locals: [[10, I32], [9, F32], [8, VL]], body: [...bitrev, ...stages] });
  }
  return fns;
}

const each = (count, emit) => Array.from({ length: count }, (_, i) => emit(i)).flat();
const matrixRow = (base, index, stride, r) => [
  ...get(base), ...get(index), ...i32(r), ADD, ...get(stride), MUL, ...i32(2), SHL, ADD,
];

// Optional Plan-90 projection. Row-major X[M,K] and W[N,K] stay in their
// original layout. Vectorize over K exactly as dot() does, so panel reuse
// preserves the four partial sums and their reduction order. The SD and FLAN S6
// variants fuse each multiply-add within those sums.
function gemmPanel(fused = false, singleTails = false) {
  const W = 0, X = 1, Y = 2, M = 3, K = 4, N = 5;
  const start = 6, end = 7, n = 8, m = 9, k = 10;
  // S16 needs two additional X pointers and two row limits.
  const wp = 11, xp = 15, end6 = 21, end5 = 22;
  const weights = singleTails ? 23 : 19, input = weights + 4, acc = input + 1;
  // Add adjacent pairs from two vectors, producing [a01, a23, b01, b23].
  // A second pass reduces four independent dots into one contiguous store.
  const pairs = (a, b) => {
    const shuffle = parity => [...get(a), ...get(b), 0xfd, 0x0d,
      ...each(4, i => each(4, byte => (2 * i + parity) * 4 + byte))];
    return [...shuffle(0), ...shuffle(1), ...VADD];
  };
  const reduce = r => {
    const a = acc + 4 * r;
    return [
      ...pairs(a, a + 1), ...set(weights), ...pairs(a + 2, a + 3), ...set(weights + 1),
      ...matrixRow(Y, m, N, r), ...get(n), ...i32(2), SHL, ADD,
      ...pairs(weights, weights + 1), ...vst,
    ];
  };
  const tile = (rows, stop = end) => loop(past(m, stop, rows), [
    ...each(rows, r => [...matrixRow(X, m, K, r), ...set(xp + r)]),
    ...each(4 * rows, i => [...vzero, ...set(acc + i)]),
    ...i32(0), ...set(k),
    ...loop(past(k, K, 1), [
      ...each(4, j => [...addr(wp + j, k), ...vld, ...set(weights + j)]),
      ...each(rows, r => [
        ...addr(xp + r, k), ...vld, ...set(input),
        ...each(4, j => {
          const sum = acc + r * 4 + j;
          // f32x4.relaxed_madd consumes the two factors before the accumulator.
          return fused
            ? [...get(weights + j), ...get(input), ...get(sum), 0xfd, 0x85, 0x02, ...set(sum)]
            : [...get(sum), ...get(weights + j), ...get(input), ...VMUL, ...VADD, ...set(sum)];
        }),
      ]),
      ...inc(k, 4),
    ]),
    ...each(rows, reduce), ...inc(m, rows),
  ]);
  // The original loop and reduction order are shared by all profiles.
  const panel = tiles => loop(past(start, M, 1), [
    ...get(start), ...i32(32), ADD, ...set(end),
    ...get(M), ...get(end), ...get(end), ...get(M), GEU, 0x1b, ...set(end),
    ...i32(0), ...set(n),
    ...loop(past(n, N, 1), [
      ...each(4, j => [...matrixRow(W, n, K, j), ...set(wp + j)]),
      ...get(start), ...set(m), ...tiles, ...inc(n, 4),
    ]),
    ...inc(start, 32),
  ]);
  const body = panel([...tile(4), ...tile(2), ...tile(1)]);
  if (singleTails) {
    // M alone cannot distinguish a B1 suffix from a packed larger batch.
    // 11 = 6+5, 13 = 5+4+4, 14 = 6+4+4, 15 = 5+5+5.
    const EQ = 0x46, OR = 0x72, SELECT = 0x1b, IF = 0x04, END = 0x0b, RETURN = 0x0f;
    const rows = m => [...get(M), ...i32(m), EQ];
    body.unshift(
      0x23, 0, ...i32(1), EQ, IF, EMPTY, // global.get 0 == 1
        ...i32(6), ...i32(0), ...rows(11), ...rows(14), OR, SELECT, ...set(end6),
        ...get(M), ...i32(5), ...i32(0), ...rows(13), SELECT,
        ...rows(11), ...rows(15), OR, SELECT, ...set(end5),
        ...get(end6), ...get(end5), OR, IF, EMPTY,
          ...panel([...tile(6, end6), ...tile(5, end5), ...tile(4)]), RETURN,
        END,
      END,
    );
  }
  return {
    name: fused ? 'gemm_fma_f32' : 'gemm_f32', type: [Array(6).fill(I32), []],
    locals: singleTails ? [[17, I32], [29, V128]] : [[13, I32], [21, V128]], body,
  };
}

// Check each region before writing. The byte counts must be computed in
// i64 so a very large positive row count cannot wrap a wasm32 address.
function packedBounds(W, X, Y, M, K, N, P) {
  const trapIf = condition => [...condition, 0x04, EMPTY, 0x00, 0x0b];
  const u64 = expression => [...expression, 0xad]; // i64.extend_i32_u
  const fits = (base, rows, cols) => trapIf([
    ...u64(get(base)), ...u64(rows), ...u64(get(cols)), 0x7e, 0x42, 4, 0x7e, 0x7c, // base + rows*cols*4
    ...u64([0x3f, 0]), 0x42, 16, 0x86, 0x56, // > unsigned (memory.size << 16)
  ]);
  return [
    ...[M, K, N].flatMap(d => trapIf([...get(d), ...i32(1), 0x48])), // i32.lt_s
    ...trapIf([...get(K), ...i32(3), AND]), ...trapIf([...get(N), ...i32(15), AND]),
    ...fits(W, get(N), K), ...fits(X, get(M), K), ...fits(Y, get(M), N), ...fits(P, i32(16), K),
  ];
}

// Opt-in Plan-90 projection. One [K,16] panel at P (64*K bytes) is
// repacked from mutable W[N,K] for each block of 16 outputs. Each lane
// accumulates in ascending K order. Only the ViT variant fuses multiply-add.
// As for gemm_f32, provide disjoint regions. M > 0, K % 4 = N % 16 = 0.
function packedProjection(fused = false) {
  const W = 0, X = 1, Y = 2, M = 3, K = 4, N = 5, P = 6;
  const n = 7, m = 8, k = 9, j = 10, p = 11, row = 12;
  // Reuse row pointers during packing. Keep four weight vectors, one
  // broadcast input and four accumulators per row in the compute tile.
  const height = fused ? 5 : 4;
  const weights = row + height, input = weights + 4, acc = input + 1;
  const reset = i => [...i32(0), ...set(i)];
  const store = offset => [0xfd, 0x0b, 2, ...uleb(offset)];
  const shuffle = (a, b, lanes) => [
    ...get(a), ...get(b), 0xfd, 0x0d, ...each(4, i => each(4, byte => lanes[i] * 4 + byte)),
  ];
  // Transpose each 4x4 block, interleaving row pairs and then joining the pairs.
  const pack = loop([...get(j), ...get(n), SUB, ...i32(16), GEU], [
    ...each(4, r => [...matrixRow(W, j, K, r), ...set(row + r)]),
    ...get(P), ...get(j), ...get(n), SUB, ...i32(2), SHL, ADD, ...set(p),
    ...reset(k),
    ...loop(past(k, K, 1), [
      ...each(4, r => [...addr(row + r, k), ...vld, ...set(weights + r)]),
      ...each(2, h => {
        const i = h * 2, lanes = [i, i + 4, i + 1, i + 5];
        return [
          ...shuffle(weights, weights + 1, lanes), ...set(acc),
          ...shuffle(weights + 2, weights + 3, lanes), ...set(acc + 1),
          ...get(p), ...shuffle(acc, acc + 1, [0, 1, 4, 5]), ...store(64 * i),
          ...get(p), ...shuffle(acc, acc + 1, [2, 3, 6, 7]), ...store(64 * (i + 1)),
        ];
      }),
      ...inc(p, 256), ...inc(k, 4),
    ]),
    ...inc(j, 4),
  ]);
  const tile = rows => loop(past(m, M, rows), [
    ...each(rows, r => [...matrixRow(X, m, K, r), ...set(row + r)]),
    ...each(4 * rows, i => [...vzero, ...set(acc + i)]),
    ...get(P), ...set(p), ...reset(k),
    ...loop(past(k, K, 1), [
      ...each(4, c => [...get(p), 0xfd, 0x00, 2, 16 * c, ...set(weights + c)]),
      ...each(rows, r => [
        ...addr(row + r, k), 0xfd, 0x09, 2, 0, ...set(input), // v128.load32_splat
        ...each(4, c => {
          const sum = acc + 4 * r + c;
          return fused
            ? [...get(input), ...get(weights + c), ...get(sum), 0xfd, 0x85, 0x02, ...set(sum)]
            : [...get(sum), ...get(input), ...get(weights + c), ...VMUL, ...VADD, ...set(sum)];
        }),
      ]),
      ...inc(p, 64), ...inc(k, 1),
    ]),
    ...each(rows, r => [
      ...matrixRow(Y, m, N, r), ...get(n), ...i32(2), SHL, ADD, ...set(p),
      ...each(4, c => [...get(p), ...get(acc + r * 4 + c), ...store(16 * c)]),
    ]),
    ...inc(m, rows),
  ]);
  return {
    name: 'gemm_packed_f32', type: [Array(7).fill(I32), []],
    locals: [[weights - n, I32], [5 + 4 * height, V128]],
    body: [
      ...packedBounds(W, X, Y, M, K, N, P),
      ...loop(past(n, N, 1), [
        ...get(n), ...set(j), ...pack, ...reset(m), ...tile(height), ...tile(1), ...inc(n, 16),
      ]),
    ],
  };
}

// Four queries. P[4,S] holds the JS probabilities as doubles. V[S,D]
// and Y[4,D] are row-major floats. The speech kernel stays fixed at
// S=164, D=64. Only the SD export takes variable key and head sizes.
// Retain the Float32Array += semantics at each key, including both doubles
// in the unfused multiply/add and the subsequent round to single precision.
function pvTile(sd = false) {
  const P = 0, V = 1, Y = 2, S = 3, D = 4;
  const end = sd ? 5 : 3, p = end + 1, v = end + 2, w = end + 3, values = w + 1, sums = w + 5;
  const trapIf = condition => [...condition, 0x04, EMPTY, 0x00, 0x0b];
  // S and D are bounded before multiplying. Add the base address in i64
  // so a raw caller cannot wrap a memory32 range and overwrite low memory.
  const fits = (base, bytes) => trapIf([
    ...get(base), 0xad, ...bytes, 0xad, 0x7c,
    0x3f, 0, 0xad, 0x42, 16, 0x86, 0x56,
  ]);
  const bounds = sd ? [
    ...trapIf([...get(S), ...i32(1), SUB, ...i32(4096), GEU]),
    ...trapIf([...get(D), ...i32(1), SUB, ...i32(160), GEU]),
    ...trapIf([...get(D), ...i32(7), AND]),
    ...fits(P, [...get(S), ...i32(32), MUL]),
    ...fits(V, [...get(S), ...get(D), MUL, ...i32(4), MUL]),
    ...fits(Y, [...get(D), ...i32(16), MUL]),
    // Replace both dimensions by their byte strides.
    ...get(S), ...i32(8), MUL, ...set(S), ...get(D), ...i32(4), MUL, ...set(D),
  ] : [];
  const row = (base, stride, q) => sd && q
    ? [...get(base), ...get(stride), ...i32(q), MUL, ADD] : get(base);
  const promote = [0xfd, 0x5f], demote = [0xfd, 0x5e];
  const add = [0xfd, ...uleb(0xf0)], mul = [0xfd, ...uleb(0xf2)];
  const clear = [], step = [], store = [];
  // Keep eight adjacent channels in four pairs, reused across all queries.
  for (let pair = 0; pair < 4; pair++) {
    step.push(...get(v), 0xfd, 0x5d, 3, pair * 8, ...promote, ...set(values + pair));
  }
  for (let q = 0; q < 4; q++) {
    step.push(...row(p, S, q), 0xfd, 0x0a, 3, ...uleb(sd ? 0 : q * 164 * 8), ...set(w));
    for (let pair = 0; pair < 4; pair++) {
      const acc = sums + q * 4 + pair;
      clear.push(...vzero, ...set(acc));
      step.push(...get(acc), ...promote, ...get(w), ...get(values + pair), ...mul, ...add, ...demote, ...set(acc));
      store.push(...row(Y, D, q), ...get(acc), 0xfd, 0x5b, 3, ...uleb((sd ? 0 : q * 256) + pair * 8), 0);
    }
  }
  return {
    name: sd ? 'sd_pv_f32' : 'wav_pv_f32', type: [Array(end).fill(I32), []], locals: [[3, I32], [21, V128]],
    body: [
      ...bounds, ...get(Y), ...(sd ? get(D) : i32(256)), ADD, ...set(end),
      ...loop([...get(Y), ...get(end), GEU], [
        ...clear, ...get(P), ...set(p), ...get(V), ...set(v),
        ...loop([...get(p), ...get(P), ...(sd ? get(S) : i32(164 * 8)), ADD, GEU], [
          ...step, ...inc(p, 8), ...(sd ? [...get(v), ...get(D), ADD, ...set(v)] : inc(v, 256)),
        ]),
        ...store, ...inc(V, 32), ...inc(Y, 32),
      ]),
    ],
  };
}

/** The bytes of the SIMD (default) or scalar module. */
export function simdCoreBytes({ simd = true } = {}) {
  return moduleBytes(functions(simd));
}

/** Whether this engine runs WebAssembly SIMD128 (validates the SIMD module). */
export const simdSupported = () => typeof WebAssembly !== 'undefined' && WebAssembly.validate(simdCoreBytes({ simd: true }));

const fftSize = (n) => {
  if (!(Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0)) throw new RangeError(`fft size ${n} is not a power of two`);
  return n;
};

/** Twiddles for radix2_fft_f32 of size n (power of two): Float32Array(2 · (n − 1)), computed in f64. */
export function fftTwiddles(n) {
  fftSize(n);
  const out = new Float32Array(2 * Math.max(n - 1, 0));
  for (let half = 1; half < n; half <<= 1) {
    for (let k = 0; k < half; k++) {
      const a = (-Math.PI * k) / half;
      out[half - 1 + k] = Math.cos(a);
      out[n - 1 + half - 1 + k] = Math.sin(a);
    }
  }
  return out;
}

function wrap(instance, path) {
  const e = instance.exports, mem = e.memory;
  let cursor = 0;
  const reserve = (bytes) => {
    const need = cursor + bytes;
    if (need > mem.buffer.byteLength) mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
    const at = cursor; cursor = need + ((16 - (need % 16)) % 16); return at;
  };
  const put = (data) => { const at = reserve(data.length * 4); new Float32Array(mem.buffer, at, data.length).set(data); return at; };
  const take = (at, n) => new Float32Array(mem.buffer, at, n).slice();
  const scoped = (fn) => { cursor = 0; return fn(); };
  return Object.freeze({
    path, exports: e, memory: mem,
    simd: () => e.simd() === 1,
    dot: (a, b) => scoped(() => { if (a.length !== b.length) throw new Error('dot: length mismatch'); return e.dot(put(a), put(b), a.length); }),
    gemv: (w, x, rows, cols) => scoped(() => {
      if (w.length !== rows * cols || x.length !== cols) throw new Error('gemv: shape mismatch');
      const pw = put(w), px = put(x), py = reserve(rows * 4); e.gemv_f32(pw, px, py, rows, cols); return take(py, rows);
    }),
    conv1d: (x, w) => scoped(() => {
      const m = Math.max(0, x.length - w.length + 1), px = put(x), pw = put(w), py = reserve(m * 4);
      e.conv1d_f32(px, pw, py, x.length, w.length); return take(py, m);
    }),
    layernorm: (x, g, b, eps = 1e-5) => scoped(() => {
      const n = x.length;
      if (g.length !== n || b.length !== n) throw new RangeError(`layernorm: gamma (${g.length}) and beta (${b.length}) must have x's length ${n}`);
      const px = put(x), pg = put(g), pb = put(b), py = reserve(n * 4);
      e.layernorm_f32(px, pg, pb, py, n, eps); return take(py, n);
    }),
    fft: (re, im, twiddles = fftTwiddles(re.length)) => scoped(() => {
      const n = re.length;
      if (im.length !== n) throw new Error('fft: re / im length mismatch');
      fftSize(n);
      if (twiddles.length !== 2 * (n - 1)) throw new RangeError(`fft: ${twiddles.length} twiddles, size ${n} needs 2 · (n − 1) = ${2 * (n - 1)} (fftTwiddles(n))`);
      const pr = put(re), pi = put(im), pt = put(twiddles);
      e.radix2_fft_f32(pr, pi, n, pt); return { re: take(pr, n), im: take(pi, n) };
    }),
  });
}

// Relaxed SIMD may round twice on some runtimes. Accumulate -1 and
// (1+2^-23)*(1-2^-23) in the same lane across all three row tiles (4+2+1).
// Fresh memory is zeroed and the probe never enters a model's dispatch count.
function checkPanelFma({ exports: e, memory }, allowSplit = false) {
  const M = 7, K = 8, N = 16;
  const w = new Float32Array(memory.buffer, 0, N * K);
  const x = new Float32Array(memory.buffer, w.byteLength, M * K);
  const y = new Float32Array(memory.buffer, w.byteLength + x.byteLength, M * N);
  for (let n = 0; n < N; n++) { w[n * K] = -1; w[n * K + 4] = 1 + 2 ** -23; }
  for (let m = 0; m < M; m++) { x[m * K] = 1; x[m * K + 4] = 1 - 2 ** -23; }
  for (const [gemm, expected] of [[e.gemm_f32, 0], [e.gemm_fma_f32, -(2 ** -46)]]) {
    y.fill(NaN);
    gemm(w.byteOffset, x.byteOffset, y.byteOffset, M, K, N);
    if (allowSplit && expected !== 0 && y.every(v => v === 0) && splitMadd()) return false;
    if (!y.every(v => v === expected)) throw new Error(allowSplit ? 'Unexpected FLAN S6 rounding' : 'Unexpected SD GEMM rounding');
  }
  w.fill(0); x.fill(0); y.fill(0);
  return true;
}

// Confirm double rounding independently. A missing write, bad tail or
// zeroed result on a fused host must not look like a missing capability.
function splitMadd() {
  const body = [...get(0), ...splat, ...get(1), ...splat, ...get(2), ...splat, 0xfd, 0x85, 2, ...lane(0)];
  const bytes = moduleBytes([{ name:'probe', type:[[F32, F32, F32], [F32]], locals:[], body }]);
  const { probe } = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  return probe(2, 3, 4) === 10 && probe(1 + 2 ** -23, 1 - 2 ** -23, -1) === 0;
}

function checkedFlan6(core, ordinary = () => createSimdCore({ batchedGemm:true })) {
  const e = core.exports;
  if (!core.simd() || !(e.memory instanceof WebAssembly.Memory) ||
      typeof e.gemm_f32 !== 'function' || typeof e.gemm_fma_f32 !== 'function' ||
      e.gemm_fma_f32 === e.gemm_f32 || typeof e.gemv_f32 !== 'function')
    throw new Error('FLAN S6 FMA probe failed: invalid SIMD exports');
  if (!checkPanelFma(core, true)) return ordinary();
  return Object.freeze(Object.defineProperty({ ...core }, 'flan6FmaReady', { value:true }));
}

// The SDK owns the whole memory. A graph may already follow the first
// page. Do not grow memory, accept borrowed views or replace the buffer.
function flan6Buffer(memory) {
  if (!memory || Object.getPrototypeOf(memory) !== WebAssembly.Memory.prototype ||
      Object.hasOwn(memory, 'buffer')) throw new TypeError('Invalid FLAN S6 memory');
  const getBuffer = Object.getOwnPropertyDescriptor(WebAssembly.Memory.prototype, 'buffer').get;
  const buffer = getBuffer.call(memory);
  if (Object.getPrototypeOf(buffer) !== ArrayBuffer.prototype || Object.hasOwn(buffer, 'byteLength') ||
      Object.hasOwn(buffer, 'resizable') || buffer.resizable || buffer.byteLength < 65536)
    throw new TypeError('Expected private fixed FLAN S6 memory with one free page');
  return buffer;
}

function bindFlanSnapshot(bytes, memory, batch) {
  const buffer = flan6Buffer(memory);
  function load(module) {
    const env = batch ? { memory, flan16Batch:batch } : { memory };
    const core = wrap(new WebAssembly.Instance(module, { env }), 'simd128');
    if (core.memory !== memory || core.exports.memory !== memory || !core.simd() ||
        typeof core.exports.gemm_f32 !== 'function' || typeof core.exports.gemv_f32 !== 'function' ||
        flan6Buffer(memory) !== buffer) throw Error('FLAN S6 memory or SIMD exports changed');
    return core;
  }
  function ordinary() {
    const plain = moduleBytes([...functions(true), gemmPanel()], true);
    return load(new WebAssembly.Module(plain));
  }
  let module;
  try {
    module = new WebAssembly.Module(bytes);
  } catch (error) {
    if (error instanceof WebAssembly.CompileError && lacksRelaxedMadd()) return ordinary();
    throw error;
  }
  const core = load(module);
  // checkPanelFma uses W[16,8], X[7,8] and Y[7,16] starting at byte zero.
  const scratch = new Uint8Array(buffer, 0, (16*8 + 7*8 + 7*16)*4);
  const saved = scratch.slice();
  try {
    scratch.fill(0);
    return checkedFlan6(core, ordinary);
  } finally {
    const current = flan6Buffer(memory);
    new Uint8Array(current, 0, saved.length).set(saved);
    if (current !== buffer) throw Error('FLAN S6 memory changed during probe');
  }
}

// A CompileError can also mean malformed generated code. Test the one
// extra instruction independently of the encoder, only on that error path.
function lacksRelaxedMadd() {
  try {
    return WebAssembly.validate(new Uint8Array([
      0, 97, 115, 109, 1, 0, 0, 0,            // WebAssembly v1
      1, 6, 1, 0x60, 1, 0x7b, 1, 0x7b,       // (v128) -> v128
      3, 2, 1, 0,                            // one function of type 0
      10, 13, 1, 11, 0,                      // code, no locals
      0x20, 0, 0x20, 0, 0x20, 0,             // local.get 0 three times
      0xfd, 0x85, 0x02, 0x0b,                // f32x4.relaxed_madd, end
    ])) === false;
  } catch {
    return false; // Inconclusive. Preserve the original compilation error.
  }
}

// Probe the actual packed kernel before exposing it. Nine rows run the
// five-row tile once and the scalar row tail four times in both panels.
// Separate multiply and add would round the cancellation to zero.
function checkedVitFma(core) {
  const { exports: e, memory } = core;
  if (!core.simd() || typeof e.gemm_packed_f32 !== 'function')
    throw new Error('ViT FMA probe failed: missing packed SIMD kernel');
  const M = 9, K = 8, N = 32;
  const w = new Float32Array(memory.buffer, 0, N * K);
  const x = new Float32Array(memory.buffer, w.byteLength, M * K);
  const y = new Float32Array(memory.buffer, x.byteOffset + x.byteLength, M * N);
  const panel = new Float32Array(memory.buffer, y.byteOffset + y.byteLength, K * 16);
  try {
    y.fill(NaN); panel.fill(NaN);
    for (let n = 0; n < N; n++) { w[n * K] = -1; w[n * K + 4] = 1 + 2 ** -23; }
    for (let m = 0; m < M; m++) { x[m * K] = 1; x[m * K + 4] = 1 - 2 ** -23; }
    e.gemm_packed_f32(0, x.byteOffset, y.byteOffset, M, K, N, panel.byteOffset);
    const fused = -(2 ** -46);
    if (!y.every(v => v === fused || v === 0)) throw new Error('ViT FMA probe failed: invalid result');
    if (y.includes(0)) throw new Error('ViT FMA unavailable: non-fused rounding');
  } finally {
    w.fill(0); x.fill(0); y.fill(0); panel.fill(0);
  }
  return Object.freeze(Object.defineProperty({ ...core }, 'vitFmaReady', { value: true }));
}

// SD 1.5 full-resolution self attention only. The caller has already computed
// QK in [rows,4096]. Scale in f64 pairs as in JS and store f32. Center on the
// rounded max so even extreme finite scores yield nonpositive exponents.
const sdKeys = 4096;
const sdScale = 1 / Math.sqrt(40);
function sdSoftmaxPanel() {
  const ptr = 0, rows = 1, scale = 2, p = 3, end = 4;
  const max = 5, magnitude = 6, x = 7, z = 8, n = 9, r = 10, y = 11;
  const sumLo = 12, sumHi = 13, factor = 14, shifted = 15;
  const F64 = 0x7c;
  const simd = op => [0xfd, ...uleb(op)];
  const promote = simd(0x5f), demote = simd(0x5e), splat64 = simd(0x14);
  const add64 = simd(0xf0), mul64 = simd(0xf2), abs = simd(0xe0), vmax = simd(0xe9);
  const madd = simd(0x105), shl = simd(0xab), iadd = simd(0xae);
  const c = v => [...f32(v), ...splat];
  const high = a => [...get(a), ...get(a), ...simd(0x0d), 8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7];
  const max4 = a => [
    ...get(a), ...lane(0), ...get(a), ...lane(1), 0x97,
    ...get(a), ...lane(2), ...get(a), ...lane(3), 0x97, 0x97,
  ];
  const pass = instructions => [...get(ptr), ...set(p),
    ...loop([...get(p), ...get(end), GEU], [...instructions, ...inc(p, 16)])];
  const first = [
    ...get(p), ...vld, ...set(x),
    ...get(magnitude), ...get(x), ...abs, ...vmax, ...set(magnitude),
    ...get(p),
    ...get(x), ...promote, ...get(factor), ...mul64, ...demote,
    ...high(x), ...promote, ...get(factor), ...mul64, ...demote,
    ...simd(0x0d), 0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,
    ...tee(z), ...vst, ...get(max), ...get(z), ...vmax, ...set(max),
  ];
  // For -80 <= z <= 0, adding 1.5*2^23 rounds z/log(2) to signed integer
  // n in [-115,0]. Its low bits shifted by 23 give the exponent offset.
  // Subtract ln2 in high and low parts and approximate exp on [-ln2/2,ln2/2].
  const bias = 1.5 * 2 ** 23, lnHi = 0.693359375;
  const exp = [
    ...get(p), ...vld, ...get(max), ...VSUB, ...c(-80), ...vmax, ...set(z),
    ...get(z), ...c(Math.LOG2E), ...VMUL, ...c(bias), ...VADD, ...tee(shifted),
    ...c(bias), ...VSUB, ...set(n),
    ...get(n), ...c(-lnHi), ...get(z), ...madd, ...set(r),
    ...get(n), ...c(lnHi - Math.LN2), ...get(r), ...madd, ...set(r),
    ...c(1 / 5040),
    ...[1 / 720, 1 / 120, 1 / 24, 1 / 6, 1 / 2, 1, 1].flatMap(a => [...get(r), ...c(a), ...madd]),
    ...get(shifted), ...i32(23), ...shl, ...c(1), ...iadd, ...VMUL, ...set(y),
    ...get(p), ...get(y), ...vst,
    ...get(sumLo), ...get(y), ...promote, ...add64, ...set(sumLo),
    ...get(sumHi), ...high(y), ...promote, ...add64, ...set(sumHi),
  ];
  return {
    name: 'sd_softmax_f32', type: [[I32, I32, F64], [I32]], locals: [[2, I32], [11, V128]],
    body: [
      ...get(scale), ...splat64, ...set(factor),
      ...loop([...get(rows), EQZ], [
        ...get(ptr), ...i32(sdKeys * 4), ADD, ...set(end),
        ...c(-Infinity), ...set(max), ...vzero, ...set(magnitude),
        ...pass(first),
        // NaN or infinity aborts this panel. The caller must discard it.
        ...max4(magnitude), ...f32(Infinity), 0x5d, EQZ, 0x04, EMPTY, ...i32(1), 0x0f, 0x0b,
        ...max4(max), ...splat, ...set(max), ...vzero, ...set(sumLo), ...vzero, ...set(sumHi),
        ...pass(exp),
        // Sum the four f64 lanes, divide in f64 and scale by a single f32 reciprocal.
        ...get(sumLo), ...get(sumHi), ...add64, ...set(sumLo),
        ...f32(1), 0xbb, ...get(sumLo), ...simd(0x21), 0, ...get(sumLo), ...simd(0x21), 1,
        0xa0, 0xa3, 0xb6, ...splat, ...set(y),
        ...pass([...get(p), ...get(p), ...vld, ...get(y), ...VMUL, ...vst]),
        ...get(end), ...set(ptr), ...inc(rows, -1),
      ]),
      ...i32(0),
    ],
  };
}

function checkedSdSoftmax(core) {
  const e = core.exports, run = e.sd_softmax_f32;
  if (typeof run !== 'function' || run === e.gemm_f32 || run === e.gemm_fma_f32)
    throw new Error('SD softmax unavailable: missing SIMD export');
  // Validate before WASM coerces arguments to i32. Even an exclusive end
  // exactly at 4 GiB would wrap to zero in the fixed-width pass above.
  function sd_softmax_f32(ptr, rows, scale) {
    if (!Number.isSafeInteger(ptr) || ptr < 0 || ptr % 4 !== 0 ||
        !Number.isInteger(rows) || rows < 1 || rows > 64 || scale !== sdScale ||
        ptr + rows * sdKeys * 4 >= 2 ** 32 || ptr + rows * sdKeys * 4 > core.memory.buffer.byteLength)
      throw new RangeError('Invalid SD softmax panel');
    return run(ptr, rows, scale);
  }
  return Object.freeze({ ...core, exports: Object.freeze({ ...e, sd_softmax_f32 }) });
}

/** Synchronous load (Node, workers; small enough for the main-thread sync-compile limit). */
export function createSimdCore(options = {}, memory = undefined) {
  const { forceScalar = false, batchedGemm = false, packedGemm = false, wavPv = false, sdPv = false,
    sdFma = false, sdSoftmax = false, vitFma = false, flan6Fma = false } = options;
  const batch = flan16Options.get(options);
  if (memory !== undefined && flan6Fma !== true) throw new TypeError('Memory import requires FLAN S6 FMA');
  if (typeof flan6Fma !== 'boolean' || (flan6Fma && (batchedGemm !== true ||
      [forceScalar, packedGemm, wavPv, sdPv, sdFma, sdSoftmax, vitFma].some(x => x !== false))))
    throw new TypeError('FLAN S6 FMA requires batched GEMM alone');
  if (typeof vitFma !== 'boolean' || (vitFma && (batchedGemm !== true || packedGemm !== true ||
      forceScalar !== false || wavPv !== false || sdPv !== false || sdFma !== false || sdSoftmax !== false)))
    throw new TypeError('ViT FMA requires packed and batched GEMM alone');
  if (typeof sdSoftmax !== 'boolean' || (sdSoftmax && sdFma !== true))
    throw new TypeError('SD softmax requires SD FMA');
  const simd = !forceScalar && simdSupported();
  if (flan6Fma && !simd) throw new Error('FLAN S6 FMA requires SIMD128');
  if (vitFma && !simd) throw new Error('ViT FMA unavailable: requires SIMD128');
  if (sdFma && (!simd || batchedGemm !== true || packedGemm || wavPv || sdPv))
    throw new Error('SD FMA unavailable: requires SIMD128 and batched GEMM alone');
  const bytes = simd && batchedGemm === true
    ? moduleBytes([...functions(true), gemmPanel(), ...(sdFma === true || flan6Fma ? [gemmPanel(true, !!batch)] : []),
      ...(sdSoftmax ? [sdSoftmaxPanel()] : []),
      ...(packedGemm === true ? [packedProjection(vitFma)] : []),
      ...(wavPv === true ? [pvTile()] : []), ...(sdPv === true ? [pvTile(true)] : [])], memory !== undefined, !!batch)
    : simdCoreBytes({ simd });
  if (memory !== undefined) return bindFlanSnapshot(bytes, memory, batch);
  let module;
  try {
    module = new WebAssembly.Module(bytes);
    const imports = batch ? { env:{ flan16Batch:batch } } : {};
    const core = wrap(new WebAssembly.Instance(module, imports), simd ? 'simd128' : 'scalar');
    if (vitFma) return checkedVitFma(core);
    if (flan6Fma) return checkedFlan6(core);
    if (sdFma) checkPanelFma(core);
    return sdSoftmax ? checkedSdSoftmax(core) : core;
  } catch (cause) {
    // Only the compilation step can signal missing relaxed SIMD here.
    // Allocation failures and faults in an instantiated export must propagate.
    if (flan6Fma && !module && cause instanceof WebAssembly.CompileError && lacksRelaxedMadd())
      return createSimdCore({ batchedGemm:true });
    if (vitFma && !module && cause instanceof WebAssembly.CompileError && lacksRelaxedMadd())
      throw new Error('ViT FMA unavailable: relaxed SIMD compilation failed', { cause });
    if (!sdFma) throw cause;
    throw new Error('SD FMA unavailable: relaxed SIMD or fused rounding check failed', { cause });
  }
}
/** Asynchronous load. */
export async function loadSimdCore({ forceScalar = false } = {}) {
  const simd = !forceScalar && simdSupported();
  const { instance } = await WebAssembly.instantiate(simdCoreBytes({ simd }), {});
  return wrap(instance, simd ? 'simd128' : 'scalar');
}
