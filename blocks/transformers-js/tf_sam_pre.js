// tf_sam_pre.js — E761: an exact fused SAM image preprocess for @tinyfused/transformers (0.3-dev).
// SPDX-License-Identifier: MIT
// (tinyfused code). Behaviour reproduced from transformers.js 4.3.2
// ImageProcessor.preprocess (Apache-2.0; read, not copied): rgb() → resize() → Float32Array → rescale (rf · p) →
// normalise ((x − mean) / std) → pad (constant 0, top-left) → HWC → CHW.
// The same rgb() and this.resize() calls run unchanged (the browser canvas resize stays the original's); the four
// float passes become one pass through a per-channel 256-entry table holding exactly the original's values:
// fround((fround(rf · p) − mean[c]) / std[c]) — each original step is a JS f64 operation stored into a Float32Array.
// Only the default call (no overrides) on the expected config is taken; anything else → the original method.
// E1179-B: RGBA → RGB through rgb_fast.js (word-wise, byte-identical to tjs 4.3.2 rgb() for 4-channel u8 data).
import { rgbaToRgb, LITTLE_ENDIAN } from './rgb_fast.js';
import { transformersDisableReason } from './tf_status.js';

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const perChannel = (v, n) => Array.isArray(v) ? (v.length === n && v.every(isNum) ? v : null) : (isNum(v) ? new Array(n).fill(v) : null);
const hasDisallowedFlag = (ip) => Boolean(ip.do_crop_margin || ip.do_thumbnail || ip.do_center_crop || ip.do_flip_channel_order || ip.do_convert_grayscale);
const hasRequiredFlags = (ip) => Boolean(ip.do_convert_rgb && ip.do_resize && ip.do_rescale && ip.do_normalize && ip.do_pad);
const validPadSize = (ps) => Boolean(ps && typeof ps === 'object' && Number.isInteger(ps.width) && Number.isInteger(ps.height) && ps.width > 0 && ps.height > 0);
const hasValidMeanStd = (ip) => Boolean(perChannel(ip.image_mean, 3) && perChannel(ip.image_std, 3));

export function eligibleConfig(ip) {
  if (!ip || hasDisallowedFlag(ip)) return 'config: crop / thumbnail / flip / grayscale';
  if (!hasRequiredFlags(ip)) return 'config: rgb / resize / rescale / normalize / pad not all on';
  if (!validPadSize(ip.pad_size)) return 'config: pad_size';
  if (!isNum(ip.rescale_factor)) return 'config: rescale_factor';
  if (!hasValidMeanStd(ip)) return 'config: image_mean / image_std';
  if (typeof ip.resize !== 'function') return 'config: resize';
  return null;
}

export function makeLut(ip) {
  const rf = ip.rescale_factor, mean = perChannel(ip.image_mean, 3), std = perChannel(ip.image_std, 3);
  const lut = new Float32Array(3 * 256);
  for (let c = 0; c < 3; c++) for (let p = 0; p < 256; p++) lut[c * 256 + p] = Math.fround((Math.fround(rf * p) - mean[c]) / std[c]);
  return lut;
}

/* E1178-B: tjs 4.3.2's browser RawImage.resize = toCanvas() (clone() + rgba() at full resolution + putImageData) →
   drawImage(w, h) on a second OffscreenCanvas → getImageData → convert(numChannels). preprocess runs rgb() in place
   first, so for a decoded RGBA image the RGBA bytes already existed: rgba(rgb(x)) == x with alpha set to 255. This
   feeds the canvas from those stashed bytes (copied with alpha 255 only if some alpha < 255) and otherwise runs the
   same canvas calls in the same order. Any other argument shape → the original method. */
const HAS_CANVAS = typeof OffscreenCanvas === 'function' && typeof ImageData === 'function';
function opaqueRGBA(buf, n) {
  const a = buf instanceof Uint8ClampedArray ? buf : new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.length);
  for (let i = 3; i < 4 * n; i += 4) {
    if (a[i] !== 255) { const c = a.slice(); for (let j = i; j < 4 * n; j += 4) c[j] = 255; return c; }
  }
  return a;
}
const fastRgbOk = (d, n) => LITTLE_ENDIAN && d instanceof Uint8ClampedArray && d.length === 4 * n;
function canUseStashResize(width, height, im, W0, H0) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) return false;
  return im.channels === 3 && im.width === W0 && im.height === H0 && (width !== W0 || height !== H0);
}
function stashResize(T, stash, W0, H0, status) {
  const proto = T.RawImage.prototype.resize;
  return async function (width, height, ...rest) {
    if (!canUseStashResize(width, height, this, W0, H0)) return proto.call(this, width, height, ...rest);
    const src = new OffscreenCanvas(W0, H0);
    src.getContext('2d').putImageData(new ImageData(opaqueRGBA(stash, W0 * H0), W0, H0), 0, 0);
    const ctx = new OffscreenCanvas(width, height).getContext('2d');
    ctx.drawImage(src, 0, 0, width, height);
    status.stash_resize++;
    const rd = ctx.getImageData(0, 0, width, height).data;
    if (fastRgbOk(rd, width * height)) { status.fast_rgb++; return new T.RawImage(rgbaToRgb(rd, width * height), width, height, 3); }
    return new T.RawImage(rd, width, height, 4).convert(3);
  };
}

function hasOverrides(overrides) {
  return overrides !== undefined && overrides !== null &&
    (typeof overrides !== 'object' || Object.keys(overrides).length > 0);
}

function preprocessSkipReason(image, overrides) {
  const dis = transformersDisableReason();
  if (dis) return dis;
  if (hasOverrides(overrides)) return 'overrides';
  if (!image || typeof image.rgb !== 'function') return 'not a RawImage';
  return null;
}

function canFastRgb(image, T, d0, count) {
  return image.channels === 4 && image.rgb === T.RawImage.prototype.rgb &&
    typeof image._update === 'function' && fastRgbOk(d0, count);
}

function canStashRgba(image, d0, count) {
  return HAS_CANVAS && image.channels === 4 && d0 &&
    d0.BYTES_PER_ELEMENT === 1 && d0.length === count * 4 ? d0 : null;
}

function freezeOptionalObj(v) {
  return v && typeof v === 'object' ? Object.freeze({ ...v }) : v;
}

const PRIVATE_ACCESS_RE = /(?:\?\.|\.)\s*#[A-Za-z_$\u0080-\uffff]|(?:^|[^\w$"'`])#[A-Za-z_$\u0080-\uffff][\w$\u0080-\uffff]*\s+in\b/;
const SKIP_PROTO_KEYS = new Set(['constructor', 'preprocess']);
const SKIP_CTOR_KEYS = new Set(['length', 'name', 'prototype']);

function stripQuotedAndComments(src) {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, ' ')
    .replace(/'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"/g, '""');
}

function fnNeedsDirectReceiver(fn) {
  if (typeof fn !== 'function') return false;
  try {
    const src = Function.prototype.toString.call(fn);
    if (/\bnative code\b/.test(src)) return true;
    return PRIVATE_ACCESS_RE.test(stripQuotedAndComments(src));
  } catch (_) {
    return true;
  }
}

function descNeedsDirectReceiver(d) {
  return Boolean(d && (fnNeedsDirectReceiver(d.value) || fnNeedsDirectReceiver(d.get) || fnNeedsDirectReceiver(d.set)));
}

function objMethodsNeedDirectReceiver(obj, skipKeys) {
  for (const key of Reflect.ownKeys(obj)) {
    if (skipKeys.has(key)) continue;
    if (descNeedsDirectReceiver(Object.getOwnPropertyDescriptor(obj, key))) return true;
  }
  return false;
}

function usesPrivateOrNativeReceiver(ip) {
  for (let cur = ip; cur && cur !== Object.prototype; cur = Object.getPrototypeOf(cur)) {
    if (objMethodsNeedDirectReceiver(cur, SKIP_PROTO_KEYS)) return true;
  }
  const ctor = ip.constructor;
  return typeof ctor === 'function' && ctor !== Object && objMethodsNeedDirectReceiver(ctor, SKIP_CTOR_KEYS);
}

function propViolatesProxyGet(ip, key, value) {
  const d = Object.getOwnPropertyDescriptor(ip, key);
  if (!d || d.configurable) return false;
  if ('value' in d) return !d.writable && !Object.is(d.value, value);
  return d.get === undefined;
}

function receiverSkipReason(ip, props) {
  if (Object.isFrozen(ip)) return 'receiver: frozen processor';
  for (const key of Object.keys(props)) {
    if (propViolatesProxyGet(ip, key, props[key])) return `receiver: non-configurable ${key}`;
  }
  if (usesPrivateOrNativeReceiver(ip)) return 'receiver: private or native method';
  return null;
}

function canPatchPreprocess(ip) {
  if (!Object.isExtensible(ip) && !Object.hasOwn(ip, 'preprocess')) return false;
  const d = Object.getOwnPropertyDescriptor(ip, 'preprocess');
  return !d || d.configurable || ('value' in d && d.writable);
}

function isNonConfigurableReadOnlyData(target, key) {
  const d = Object.getOwnPropertyDescriptor(target, key);
  return Boolean(d && !d.configurable && 'value' in d && !d.writable);
}

function makeResizeReceiver(ip, props) {
  return new Proxy(ip, {
    get(target, key, receiver) {
      if (Object.hasOwn(props, key)) return props[key];
      const val = Reflect.get(target, key, target);
      if (typeof val !== 'function' || isNonConfigurableReadOnlyData(target, key)) return val;
      return val.bind(receiver);
    },
  });
}

async function convertAndResize(image, T, status, req) {
  const srcW = image.width, srcH = image.height, d0 = image.data, count = srcW * srcH;
  const stash = canStashRgba(image, d0, count);
  let im;
  if (canFastRgb(image, T, d0, count)) { // only the library's own rgb() is replaced; a subclass override still runs
    image._update(rgbaToRgb(d0, count), srcW, srcH, 3); // = the tail of tjs 4.3.2 rgb() for 4 channels
    im = image; status.fast_rgb++;
  } else im = image.rgb();
  if (stash && im === image && im.channels === 3 && im.data !== stash) {
    im.resize = stashResize(T, stash, srcW, srcH, status); // own property on the user's image for this one call
    try { return await req.resize.call(req.resizeReceiver, im); } finally { delete image.resize; }
  }
  return req.resize.call(req.resizeReceiver, im);
}

function applyLutAndPad(im, lut, PH, PW) {
  const H = im.height, W = im.width, d = im.data;
  const out = new Float32Array(3 * PH * PW); // zeros = the pad value (constant 0)
  const plane = PH * PW, l0 = 0, l1 = 256, l2 = 512;
  for (let y = 0; y < H; y++) {
    let s = y * W * 3, o = y * PW;
    for (let x = 0; x < W; x++, s += 3, o++) {
      out[o] = lut[l0 + d[s]]; out[plane + o] = lut[l1 + d[s + 1]]; out[2 * plane + o] = lut[l2 + d[s + 2]];
    }
  }
  return out;
}

function sameVec3(a, b) {
  return Object.is(a[0], b[0]) && Object.is(a[1], b[1]) && Object.is(a[2], b[2]);
}

function syncLutSnapshot(rf, mean, std, cached) {
  if (cached && Object.is(cached.rf, rf) && sameVec3(cached.mean, mean) && sameVec3(cached.std, std)) return cached;
  const meanCopy = Object.freeze([mean[0], mean[1], mean[2]]);
  const stdCopy = Object.freeze([std[0], std[1], std[2]]);
  return Object.freeze({
    rf,
    mean: meanCopy,
    std: stdCopy,
    lut: makeLut({ rescale_factor: rf, image_mean: meanCopy, image_std: stdCopy }),
  });
}

function buildSnapshotProps(ip, cached) {
  const rf = ip.rescale_factor;
  const mean = perChannel(ip.image_mean, 3), std = perChannel(ip.image_std, 3);
  const lutSnap = syncLutSnapshot(rf, mean, std, cached);
  const pad_size = Object.freeze({ height: ip.pad_size.height, width: ip.pad_size.width });
  const props = { rescale_factor: rf, image_mean: lutSnap.mean, image_std: lutSnap.std, pad_size };
  if ('size' in ip) props.size = freezeOptionalObj(ip.size);
  if ('resample' in ip) props.resample = ip.resample;
  if ('size_divisibility' in ip) props.size_divisibility = ip.size_divisibility;
  return { lutSnap, pad_size, props };
}

function captureRequestSnapshot(ip, cached) {
  const { lutSnap, pad_size, props } = buildSnapshotProps(ip, cached);
  const skip = receiverSkipReason(ip, props);
  if (skip) return { skip, lutSnap };
  return Object.freeze({
    skip: null,
    lutSnap,
    lut: lutSnap.lut,
    ph: pad_size.height,
    pw: pad_size.width,
    resize: ip.resize,
    resizeReceiver: makeResizeReceiver(ip, props),
  });
}

function validResizedImage(im, pw, ph) {
  const d = im.data;
  return im.channels === 3 && im.height <= ph && im.width <= pw && Boolean(d) && d.length === im.height * im.width * 3;
}

/* Patch one image processor instance. Returns a status object; T = the original transformers.js module (Tensor). */
export function patchPreprocess(ip, T) {
  const status = { accelerated: 0, original: 0, fallbacks: [], stash_resize: 0, fast_rgb: 0 };
  const why0 = eligibleConfig(ip);
  if (why0) { status.disabled = why0; return status; }
  if (!canPatchPreprocess(ip)) { status.disabled = 'config: non-writable preprocess'; return status; }
  const orig = ip.preprocess.bind(ip);
  let cachedLut = buildSnapshotProps(ip, null).lutSnap;
  const note = (w) => { status.original++; if (status.fallbacks.length < 50) status.fallbacks.push(w); };
  ip.preprocess = async function (image, overrides) {
    const skip = preprocessSkipReason(image, overrides) || eligibleConfig(ip);
    if (skip) { note(skip); return orig(image, overrides); }
    const req = captureRequestSnapshot(ip, cachedLut);
    cachedLut = req.lutSnap;
    if (req.skip) { note(req.skip); return orig(image, overrides); }
    const srcW = image.width, srcH = image.height;
    const im = await convertAndResize(image, T, status, req);
    if (!validResizedImage(im, req.pw, req.ph)) { note(`resized image ${im.width}x${im.height}x${im.channels}`); return orig(image, overrides); }
    const out = applyLutAndPad(im, req.lut, req.ph, req.pw);
    status.accelerated++;
    return { original_size: [srcH, srcW], reshaped_input_size: [im.height, im.width], pixel_values: new T.Tensor('float32', out, [3, req.ph, req.pw]) };
  };
  return status;
}
