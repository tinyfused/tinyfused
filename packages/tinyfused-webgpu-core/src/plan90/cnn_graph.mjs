// SPDX-License-Identifier: MIT
// Shared NHWC graph checks. A slot can be overwritten by a projection or an
// addition, so validate its current shape before replacing it with the result.
const positive = n => Number.isSafeInteger(n) && n > 0 && n <= 0x7fffffff;
const nonnegative = n => n === 0 || positive(n);

function check(condition, message) {
  if (!condition) throw new RangeError('CNN ' + message);
}

function outputSize(n, k, stride, pad, dilation) {
  check(positive(k) && positive(stride) && nonnegative(pad) && positive(dilation), 'invalid window');
  const size = Math.floor((n + 2 * pad - dilation * (k - 1) - 1) / stride) + 1;
  check(positive(size) && n + 2 * pad <= 0x7fffffff, 'invalid window size');
  return size;
}

// Read the actual view range without invoking properties on a subclass.
// The plain view also keeps upload and the WASM reader on the same bytes.
const typed = Object.getPrototypeOf(Float32Array.prototype);
const getter = key => Object.getOwnPropertyDescriptor(typed, key).get;
const type = getter(Symbol.toStringTag), length = getter('length');
const buffer = getter('buffer'), offset = getter('byteOffset');

export function checkCnnGraph(c, { B, H, W, x }) {
  const invalid = 'expected finite Float32 NHWC input';
  check([B, H, W, c.in_c].every(positive), invalid);
  const count = B * H * W * c.in_c;
  check(positive(count) && type.call(x) === 'Float32Array' && length.call(x) === count, invalid);
  const view = new Float32Array(buffer.call(x), offset.call(x), count);
  check(positive(c.num_slots) && Array.isArray(c.ops), 'invalid graph');
  const shapes = new Map([[0, { h: H, w: W, channels: c.in_c }]]);
  function read(slot) {
    check(shapes.has(slot), 'missing input slot');
    return shapes.get(slot);
  }
  for (const op of c.ops) {
    const t = op.type;
    check(nonnegative(t) && t <= 11, `operator ${t} unsupported`);
    if ((t === 5 || t === 6) && op.eps !== undefined) {
      const eps = typeof op.eps === 'number' ? Math.fround(op.eps) : NaN;
      check(Number.isFinite(eps) && eps > 0, 'invalid normalization epsilon');
    }
    check(nonnegative(op.out) && op.out < c.num_slots, 'invalid output slot');
    check([op.act ?? 0, op.act2 ?? 0].every(a => nonnegative(a) && a <= 8), 'invalid activation');
    let { h, w, channels } = read(op.in0);
    if (t <= 2) {
      check(!op.same_pad, 'dynamic padding unsupported');
      check(t === 0 || ((op.dh ?? 1) === 1 && (op.dw ?? 1) === 1), 'unsupported dilation');
      h = outputSize(h, op.kh, op.sh, op.ph, op.dh ?? 1);
      w = outputSize(w, op.kw, op.sw, op.pw, op.dw ?? 1);
      if (t === 2) {
        check((op.mode === 0 || op.mode === 1) && op.ph < op.kh && op.pw < op.kw, 'invalid pooling');
      } else {
        check(op.c_in === channels && (t !== 1 || op.c_out === channels), 'incorrect input channels');
      }
    }
    if (t === 0 || t === 9) {
      check(positive(op.c_out) && positive(op.c_out_pad) && op.c_out_pad >= op.c_out, 'invalid output channels');
      channels = op.c_out;
    } else if (t === 3) {
      h = w = 1;
    } else if (t === 4) {
      check(positive(op.c_mid), 'invalid squeeze channels');
    } else if (t === 6) {
      check(positive(op.groups) && channels % op.groups === 0, 'invalid group count');
    } else if (t === 7) {
      check(positive(op.sh) && positive(op.sw), 'invalid upsample scale');
      h *= op.sh; w *= op.sw;
    } else if (t === 8) {
      const rhs = read(op.in1);
      check(h === rhs.h && w === rhs.w, 'invalid concat shape');
      channels += rhs.channels;
    } else if (t === 11) {
      check(nonnegative(op.c_start) && positive(op.c_out) && op.c_start + op.c_out <= channels, 'invalid channel slice');
      channels = op.c_out;
    }
    if (t === 10 || (t === 0 && op.in1 >= 0)) {
      const rhs = read(op.in1);
      check(h === rhs.h && w === rhs.w && channels === rhs.channels, 'residual shape mismatch');
    }
    check(positive(B * h * w * channels), 'invalid output size');
    shapes.set(op.out, { h, w, channels });
  }
  const last = read(c.out_slot);
  check(c.out_dim == null || last.channels === c.out_dim, 'invalid output channel count');
  check(c.out_is_spatial !== 0 || (last.h === 1 && last.w === 1), 'expected pooled output');
  return view;
}
