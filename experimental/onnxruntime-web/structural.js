// SPDX-License-Identifier: MIT
// Models that are known by their structure instead of the digest of the file.
// ADDING-A-FAMILY.md explains how to add one.
import { fixedPlan, yolo11n } from './plans.js';
import { sha256, Unsupported } from './onnx.js';

// `sizes` is checked before anything is read, so that other models cost nothing.
// `outline` digests the shapes of the convolution weights. It says which model a
// file holds, for the speed that was measured and for a useful reason. It never
// says that the answers will be right. `match` and `rewrite` have to do that.
// `backends` lists the providers that may use it. A provider on which ORT was as
// fast or faster keeps the model.
export const families = [
  {
    name: 'YOLO11n',
    sizes: [10_600_000, 11_100_000],
    outline: '10d539a5a28cf52208c81259383b9f5cc4c985e0a538e9b71724c00f82bf6e5b',
    backends: ['webgpu'],
    spec: yolo11n,
    load: () => import('./yolo_structures.js'),
    sample: () => Float32Array.from({ length: 3 * 640 * 640 }, (_, i) => ((i * 7) % 251) / 250),
  },
  {
    name: 'WeSpeaker ResNet34',
    sizes: [26_500_000, 26_600_000],
    outline: '0bf43847eb3e80f0b2ecd6b66f69126151d7dc8acd53fc7af53750e30b1165bc',
    backends: [],
    async rewrite(model) {
      const { replaceShortcuts } = await import('./pointwise.js');
      return replaceShortcuts(model, [[64, 32], [128, 64], [256, 128]]);
    },
  },
];

const candidate = (size, backend) => ({ sizes: [low, high], backends }) =>
  low <= size && size <= high && backends.includes(backend);

const text = new TextEncoder();
export async function outline({ graph }) {
  const shapes = graph.initializer.filter(({ dims }) => dims.length === 4).map(({ dims }) => dims.join());
  return sha256(text.encode(shapes.sort().join(';')));
}

// A weight belongs to the kernels, or it is a constant with a known value.
// The kernels have to read every one of theirs.
class Weights extends Map {
  unread = new Set(this.keys());
  get(name) {
    this.unread.delete(name);
    return super.get(name);
  }
}

export async function match(model, { roles, graphs }) {
  const { describe, fingerprint, tensorBytes } = await import('./structure.js');
  const structure = describe(model);
  const constants = graphs[await fingerprint(structure)];
  if (!constants) throw new Unsupported('its graph differs from the exports that TinyFused knows');
  const named = [];
  for (const [slot, tensor] of structure.weights.entries()) {
    const value = constants[slot];
    if (!value) named.push([roles[named.length], tensor]);
    else if ((await sha256(tensorBytes(tensor))) !== value)
      throw new Unsupported(`the constant ${tensor.name || slot} has another value`);
  }
  if (named.length !== roles.length) throw Error('Every weight needs one role');
  return new Weights(named);
}

// The weights are the caller's own. One run in both shows whether the kernels
// can handle their values. It is no proof that the graph is the right one.
async function compare(session, plan, sample, Tensor) {
  const feeds = { [plan.input]: new Tensor('float32', sample.slice(), plan.shape.slice()) };
  const { data: expected } = (await session.run(feeds))[plan.output];
  const actual = await plan.predict(sample);
  let error = 0, norm = 0;
  for (let i = 0; i < expected.length; i++) {
    error += (actual[i] - expected[i]) ** 2;
    norm += expected[i] ** 2;
  }
  if (expected.length === actual.length && Math.sqrt(error / norm) < 3e-4) return;
  throw new Unsupported('TinyFused\'s kernels and ORT disagree on a test input');
}

const reason = ({ name }, { message }) => `ORT runs this session. The model looks like ${name}, but ${message}.`;

// Frees a plan that fails its check. The reason counts more than a failure to
// free the memory, which a refused or lost GPU can also cause.
export async function checked(plan, check) {
  try {
    await check();
    return plan;
  } catch (error) {
    try {
      await plan.dispose?.();
    } catch {}
    throw error;
  }
}

// For the kernels of a whole graph. The caller has already created ORT's session.
export function structuralCompiler(size, backend) {
  const family = families.filter(({ spec }) => spec).find(candidate(size, backend));
  return family && (async (bytes, session, _, env, Tensor) => {
    // The adapter already owns these bytes. Wait for the parser only on a hit.
    const { decode } = await import('./structure.js');
    const model = decode(bytes);
    if ((await outline(model)) !== family.outline) return;
    try {
      const weights = await match(model, await family.load());
      const plan = await fixedPlan(family.spec, weights, session, backend, env);
      return await checked(plan, () => {
        if (weights.unread.size) throw Error('The kernels ignore ' + [...weights.unread].join());
        return compare(session, plan, family.sample(), Tensor);
      });
    } catch (error) {
      if (error instanceof Unsupported) throw new Unsupported(reason(family, error));
      throw error;
    }
  });
}

// For models that ORT still runs, after a change that keeps their function.
// Returns nothing at once for a model of another size, and otherwise a promise
// of the original file plus the new file or the reason why there is none.
export function rewritten(model, backend) {
  const family = families.filter(({ rewrite }) => rewrite).find(candidate(model.byteLength, backend));
  if (!family) return;
  // The decoder may hand the rewrite views into its input. Keep rollback
  // independent of both those views and subsequent writes by the caller.
  const original = snapshot(model);
  return change(family, original).then((result) => ({ ...result, original }));
}

function snapshot(bytes) {
  return new Uint8Array(bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : bytes);
}

// A rewrite precedes ORT creation, so the caller may still own these bytes.
// Snapshot them before waiting for the parser, including views into a Buffer.
export async function change(family, bytes) {
  let kind, result;
  try {
    const copy = snapshot(bytes);
    const { decode, encode } = await import('./structure.js');
    const model = decode(copy);
    kind = outline(model);
    await family.rewrite(model);
    result = { bytes: encode(model) };
  } catch (error) {
    if (error instanceof Unsupported) result = { reason: reason(family, error) };
  }
  if ((await kind) === family.outline) return result;
}
