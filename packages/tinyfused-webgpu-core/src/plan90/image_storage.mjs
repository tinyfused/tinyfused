// SPDX-License-Identifier: MIT
import { checkCnnGraph } from './cnn_graph.mjs';

// Native packs have no format tag and retain FP16 filters/projections.
// Explicit tags are never inferred from the family, version or input size.
function storage(tfw, inputs, gpu, name, key, legacyVersion, config = tfw.config, shape = inputs) {
  const manifest = tfw.manifest ?? {};
  if (!('format' in manifest)) {
    if ('version' in manifest && manifest.version !== legacyVersion)
      throw Error(`Unsupported ${name} mixed weight version`);
    return { fp32: false, matrix: (id, count) => gpu ? gpu.wF16(tfw, id, count) : tfw.f16(id, count) };
  }
  const kind = name.toLowerCase();
  if (manifest.version !== 2 || manifest.format !== `plan90_${kind}_fp32` || tfw.arch !== `hf_${kind}`)
    throw Error(`Unsupported ${name} weight format`);
  const { B, H, W } = shape;
  if (!Number.isInteger(B) || B < 1 || B > 32 || H !== 224 || W !== 224 || config.in_c !== 3 ||
      Object.keys(inputs).some(k => !['B', 'H', 'W', key].includes(k)))
    throw Error(`Unsupported ${name} NHWC input`);

  return { fp32: true, matrix: (id, count) => gpu ? gpu.wF32(tfw, id, count) : tfw.f32(id, count) };
}

// TfwWeights bounds individual reads against the file, not the next record.
// Check the current offsets before any upload, including on weight-cache hits.
function fp32Records(tfw, name) {
  const { tensors, bytes } = tfw;
  const offsets = Object.values(tensors).sort((a, b) => a - b);
  const capacity = new Map();
  for (let i = 0; i < offsets.length; i++) {
    const start = offsets[i], end = offsets[i + 1] ?? bytes.byteLength;
    if (!Number.isSafeInteger(start) || start < 0 || start % 4 || start >= end)
      throw Error(`Invalid ${name} FP32 record layout at offset ${start}`);
    capacity.set(start, (end - start) / 4);
  }
  return (id, count) => {
    if (typeof id !== 'string' || !Object.hasOwn(tensors, id) || !Number.isSafeInteger(count) ||
        count <= 0 || !(count <= capacity.get(tensors[id])))
      throw Error(`Invalid ${name} FP32 matrix layout: ${id}`);
  };
}

function cnnRecords(c, check) {
  // Graph validation has already checked the spatial and residual shapes.
  // Only channel counts are needed to size projections after slot reuse.
  const channels = [c.in_c];
  for (const op of c.ops) {
    const n = channels[op.in0];
    let out = n;
    if (op.type === 0 || op.type === 9) {
      out = op.c_out;
      check(op.w0, op.c_out_pad * n * (op.type === 0 ? op.kh * op.kw : 1));
      check(op.b0, out);
      if (op.type === 0 && op.bn_scale) check(op.bn_scale, out);
      if (op.type === 0 && op.gamma) check(op.gamma, out);
    } else if (op.type === 1) {
      check(op.w0, n * op.kh * op.kw);
      check(op.b0, n);
    } else if (op.type === 4) {
      check(op.w0, n * op.c_mid);
      check(op.b0, op.c_mid);
      check(op.w1, n * op.c_mid);
      check(op.b1, n);
    } else if (op.type === 5 || op.type === 6) {
      check(op.w0, n);
      check(op.b0, n);
    } else if (op.type === 8) {
      out += channels[op.in1];
    } else if (op.type === 11) {
      out = op.c_out;
    }
    channels[op.out] = out;
  }
}

// Include inherited and non-enumerable model fields, without reading user metadata.
const cnnFields = [
  'type', 'in0', 'in1', 'out', 'act', 'act2', 'w0', 'b0', 'w1', 'b1',
  'c_in', 'c_out', 'c_out_pad', 'c_mid', 'c_start', 'bn_scale', 'gamma',
  'kh', 'kw', 'sh', 'sw', 'ph', 'pw', 'dh', 'dw', 'same_pad', 'mode', 'groups', 'eps',
];

// Validate and execute the same flat records, even if a weight read changes the source.
export function snapshotCnnConfig(tfw) {
  const { in_c, num_slots, out_slot, out_dim, out_is_spatial, ops } = tfw.config ?? {};
  if (!Array.isArray(ops)) throw new RangeError('CNN invalid graph');
  const records = Array.from(ops, op => {
    const record = Object.create(null);
    for (const key of cnnFields) record[key] = op?.[key];
    return record;
  });
  return { in_c, num_slots, out_slot, out_dim, out_is_spatial, ops: records };
}

export function prepareCnn(tfw, inputs, gpu, c) {
  // Keep the original key check, but read each operand only once per stage.
  const { B, H, W, x } = inputs;
  const frame = { B, H, W, x };
  const { matrix, fp32 } = storage(tfw, inputs, gpu, 'ResNet', 'x', 1, c, frame);
  if (fp32 && (c.out_dim !== 1000 || c.out_is_spatial !== 0))
    throw Error('Unsupported ResNet classifier output');
  const view = checkCnnGraph(c, frame);
  if (fp32 && tfw.bytes) cnnRecords(c, fp32Records(tfw, 'ResNet'));
  // User-provided offsets can change or detach the input during validation.
  if (!view.length || !view.every(Number.isFinite)) throw new RangeError('CNN expected finite Float32 NHWC input');
  return { c, matrix, B, H, W, x: view };
}

function swinRecords(c, check) {
  function pair(prefix, outputs, inputs = 1) {
    check(prefix + '.w', outputs * inputs);
    check(prefix + '.b', outputs);
  }
  pair('stem', c.embed_dim, c.patch_size ** 2 * c.in_c);
  pair('stem.ln', c.embed_dim);
  let side = 224 / c.patch_size;
  for (const [s, stage] of c.stages.entries()) {
    const { dim, depth, heads, mlp_dim, win_size } = stage;
    const pairs = win_size ** 4;
    for (let b = 0; b < depth; b++) {
      const p = `S${s}.B${b}.`;
      pair(p + 'ln1', dim);
      pair(p + 'qkv', 3 * dim, dim);
      pair(p + 'proj', dim, dim);
      check(p + 'rpb', heads * pairs);
      if (side > win_size && b % 2) check(p + 'mask', (side / win_size) ** 2 * pairs);
      pair(p + 'ln2', dim);
      pair(p + 'fc1', mlp_dim, dim);
      pair(p + 'fc2', dim, mlp_dim);
    }
    if (stage.has_merge) {
      pair(`S${s}.M.ln`, 4 * dim);
      check(`S${s}.M.fc.w`, 2 * dim * 4 * dim);
      side /= 2;
    }
  }
  const last = c.stages.at(-1).dim;
  pair('fin.ln', last);
  pair('head', c.num_classes, last);
}

export function swinMatrix(tfw, inputs, gpu) {
  const { matrix, fp32 } = storage(tfw, inputs, gpu, 'Swin', 'img', 2);
  if (!fp32) return matrix;
  const { B, H, W, img } = inputs;
  if (!(img instanceof Float32Array) || img.length !== B * H * W * 3 || !img.every(Number.isFinite))
    throw Error('Expected finite Swin NHWC input');
  const c = tfw.config;
  if (c.mode !== 0 || c.model_type !== 'swin' || c.patch_size !== 4 || c.window_size !== 7 ||
      c.embed_dim !== 96 || c.is_classifier !== 1 || c.num_classes !== 1000 || c.num_classes_pad !== 1000 ||
      c.hidden_act !== 'gelu' || c.ln_eps !== 1e-5 || c.stages?.length !== 4)
    throw Error('Unsupported Swin Tiny classifier configuration');
  for (let s = 0; s < 4; s++) {
    const sc = c.stages[s], depth = [2, 2, 6, 2][s], dim = 96 << s;
    if (sc?.dim !== dim || sc.heads !== dim / 32 || sc.depth !== depth || sc.mlp_dim !== dim * 4 ||
        c.depths?.[s] !== depth || c.num_heads?.[s] !== sc.heads ||
        sc.win_size !== 7 || sc.has_merge !== Number(s < 3))
      throw Error('Unsupported Swin Tiny stage ' + s);
    for (let b = 0; b < depth; b++) {
      // The final 7x7 stage is a single window and must never be shifted.
      if (tfw.has(`S${s}.B${b}.mask`) !== (s < 3 && b % 2 === 1))
        throw Error(`Invalid Swin shifted mask at S${s}.B${b}`);
    }
  }
  if (tfw.bytes) swinRecords(c, fp32Records(tfw, 'Swin'));
  return matrix;
}
