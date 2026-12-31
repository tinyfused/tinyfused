// SPDX-License-Identifier: MIT
import { matchesDigest } from './onnx.js';
const digest = 'fd15fbf1b8b086ae341c8f5fc205de2fabf66e409d54fdd42033044a3e130c76';

export function loudCompiler(ort, size) {
  if (size !== 84330676 || ort.env.versions.web !== '1.31.1') return;
  return async (bytes, session, backend) => {
    if (!(await matchesDigest(bytes, digest))) return;
    const { compile } = await import('./loudkit.js');
    return compile(ort, bytes, backend);
  };
}

function sameField(value, shape, key) {
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  return (
    descriptor?.enumerable === Object.prototype.propertyIsEnumerable.call(shape, key) &&
    exact(descriptor.value, shape[key])
  );
}

export function exact(value, shape) {
  if (!shape || typeof shape !== 'object') return value === shape;
  if (!value || Object.getPrototypeOf(value) !== Object.getPrototypeOf(shape)) return false;
  const keys = Reflect.ownKeys(shape);
  return (
    Reflect.ownKeys(value).length === keys.length && keys.every((key) => sameField(value, shape, key))
  );
}

// The release graph uses channels first. Never silently change ORT layout or device.
export function gpuOptions() {
  return {
    executionProviders: [{ name: 'webgpu', preferredLayout: 'NCHW' }],
    extra: { session: { disable_cpu_ep_fallback: '1' } },
  };
}
// ORT writes two defaults into the supplied options during create(). A caller
// that spreads one object for several sessions passes on only the nested one.
export function requested(options) {
  const initial = options();
  const session = { ...initial.extra?.session, use_ort_model_bytes_directly: '1' };
  const shapes = [initial, { ...initial, extra: { session } }]
    .flatMap((shape) => [shape, { ...shape, enableMemPattern: false }]);
  return (value) => shapes.some((shape) => exact(value, shape));
}
const channelsFirst = requested(gpuOptions);

export function nchw(ort, size, options) {
  const compile = loudCompiler(ort, size);
  if (compile && channelsFirst(options)) return { backend: 'webgpu', compile };
}
