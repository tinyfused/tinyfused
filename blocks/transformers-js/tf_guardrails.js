// SPDX-License-Identifier: MIT
import { requestCoreDevice } from './webgpu_core/runtime.mjs';
import { createTextGpu, TextGpuLimitError } from './v02_text_guardrails_gpu.js';
import { createTextWasm, textPlan, TOKEN_OUTPUT, weightSource } from './v02_text_guardrails_ref.js';

const INT32_MAX = 0x7fffffff;

function asIds(values) {
  if (values instanceof Uint32Array) {
    for (const id of values) if (id > INT32_MAX) throw new RangeError(`Invalid token ID: ${id}`);
    return values;
  }
  return Uint32Array.from(values, (id) => {
    if (!Number.isSafeInteger(id) || id < 0 || id > INT32_MAX) throw new RangeError(`Invalid token ID: ${id}`);
    return id;
  });
}

export function lengthBuckets(lengths, { maxTokens = 4096, maxBatchSize = 32 } = {}) {
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || maxTokens > INT32_MAX
    || !Number.isSafeInteger(maxBatchSize) || maxBatchSize < 1) throw new RangeError('Invalid batch budget');
  const order = Array.from(lengths, (n, index) => {
    if (!Number.isSafeInteger(n) || n < 1 || n > maxTokens) throw new RangeError(`Invalid sequence length: ${n}`);
    return index;
  }).sort((a, b) => lengths[a] - lengths[b]);
  const buckets = [];
  let group = [], size = 0;
  for (const index of order) {
    const n = lengths[index];
    if (size + n > maxTokens || group.length === maxBatchSize) {
      buckets.push(group); group = []; size = 0;
    }
    group.push(index);
    size += n;
  }
  if (group.length) buckets.push(group);
  return buckets;
}

export function packSequences(sequences, tokenTypes) {
  if (!sequences.length || (tokenTypes && tokenTypes.length !== sequences.length)) throw new RangeError('Invalid sequence batch');
  const cu = new Uint32Array(sequences.length + 1);
  for (let b = 0; b < sequences.length; b++) {
    const n = sequences[b]?.length;
    if (!Number.isSafeInteger(n) || n < 1 || n + cu[b] > INT32_MAX || (tokenTypes && tokenTypes[b]?.length !== n)) {
      throw new RangeError(`Invalid sequence length at row ${b}`);
    }
    cu[b + 1] = cu[b] + n;
  }
  const ids = new Uint32Array(cu.at(-1)), typeIds = tokenTypes ? new Uint32Array(ids.length) : undefined;
  for (let i = 0; i < sequences.length; i++) {
    ids.set(asIds(sequences[i]), cu[i]);
    if (typeIds) typeIds.set(asIds(tokenTypes[i]), cu[i]);
  }
  return { ids, cu, typeIds };
}

function checkPacked(batch, maxSeq) {
  const ids = asIds(batch.ids), cu = asIds(batch.cu);
  const typeIds = batch.typeIds == null ? undefined : asIds(batch.typeIds);
  const positions = batch.positions == null ? undefined : asIds(batch.positions);
  if (cu.length < 2 || cu[0] !== 0 || cu.at(-1) !== ids.length
    || (typeIds && typeIds.length !== ids.length) || (positions && positions.length !== ids.length)) {
    throw new RangeError('cu must span the packed input_ids, token_type_ids, and positions');
  }
  for (let i = 1; i < cu.length; i++) {
    if (cu[i] <= cu[i - 1] || cu[i] - cu[i - 1] > maxSeq) throw new RangeError('Invalid packed sequence length');
    if (positions) for (let t = cu[i - 1]; t < cu[i]; t++) {
      if (positions[t] >= maxSeq || (t > cu[i - 1] && positions[t] <= positions[t - 1])) {
        throw new RangeError('Expected increasing positions within the sequence limit');
      }
    }
  }
  return { ids, cu, typeIds, positions };
}

function maskRows(rows, masks, types) {
  const B = rows.length, S = rows[0]?.length;
  if (!B || !S || masks.length !== B || (types && types.length !== B)) throw new RangeError('Invalid padded shape');
  const offsets = [], ids = [], typeIds = types && [];
  let compact = true;
  for (let b = 0; b < B; b++) {
    if (rows[b].length !== S || masks[b]?.length !== S || (types && types[b]?.length !== S)) {
      throw new RangeError('Expected rectangular input_ids, masks, and token_type_ids');
    }
    const row = [], tt = [];
    for (let s = 0; s < S; s++) {
      const valid = masks[b][s];
      if (valid !== 0 && valid !== 1 && valid !== false && valid !== true) throw new RangeError('Expected a binary attention mask');
      if (valid) {
        if (row.length !== s) compact = false;
        row.push(rows[b][s]);
        offsets.push(b * S + s);
        if (types) tt.push(types[b][s]);
      }
    }
    ids.push(row);
    if (types) typeIds.push(tt);
  }
  return { offsets, positions: compact ? undefined : Uint32Array.from(offsets, (offset) => offset % S), ids, typeIds, B, S };
}

async function makeExecutor(backend, device, precision, subgroupMatrix, forceScalar) {
  if (backend !== 'wasm') {
    let owned;
    try {
      if (device) return createTextGpu(device, { precision, subgroupMatrix });
      const adapter = await globalThis.navigator?.gpu?.requestAdapter();
      if (!adapter) throw new Error('No WebGPU adapter available');
      const gpu = await requestCoreDevice(adapter, { f16: precision !== 'f32', subgroupMatrix });
      owned = gpu.device;
      return createTextGpu(owned, { precision, subgroupMatrix, ownDevice: true });
    } catch (error) {
      owned?.destroy();
      if (backend === 'webgpu') throw error;
    }
  }
  return createTextWasm(forceScalar);
}

/** Load a native text_enc .tfw + JSON manifest, or a map of named float tensors.
 *  Token scores use [totalTokens, labels] for forwardPacked and [B, S, labels]
 *  for forwardPadded. The latter writes zero at masked slots.
 */
export async function createTextGuardrails({
  config, manifest, weights, backend = 'auto', device, precision,
  subgroupMatrix = true, forceScalar = false,
}) {
  if (!['auto', 'webgpu', 'wasm'].includes(backend)) throw new RangeError(`Unknown backend: ${backend}`);
  const c = structuredClone(config ?? manifest?.config);
  if (!c || !weights || !Number.isSafeInteger(c.max_seq_len) || c.max_seq_len < 1
    || !Number.isSafeInteger(c.num_layers) || c.num_layers < 0) throw new TypeError('Invalid text encoder configuration or weights');
  const source = weightSource(weights, manifest, c);
  let executor = await makeExecutor(backend, device, precision, subgroupMatrix, forceScalar);
  const tokenOutput = c.pool_mode === TOKEN_OUTPUT;
  let closed = false;

  function close() {
    executor.close?.();
    closed = true;
  }

  async function forwardPacked(batch, { normalize } = {}) {
    if (closed) throw new Error('Text encoder is disposed');
    const packed = checkPacked(batch, c.max_seq_len);
    const active = executor;
    const plan = textPlan(c, packed, source, normalize, active.wordLimit);
    let data;
    try {
      data = await active.forward(plan);
    } catch (error) {
      if (backend !== 'auto' || !(error instanceof TextGpuLimitError)) throw error;
      if (closed) throw new Error('Text encoder is disposed');
      if (executor === active) {
        const fallback = createTextWasm(forceScalar);
        active.close();
        executor = fallback;
      }
      data = await executor.forward(plan);
    }
    return { data, shape: plan.shape, cu: packed.cu };
  }

  return {
    get backend() { return executor.backend; },
    forwardPacked,
    get stats() { return executor.stats; },
    async forwardPadded(ids, mask, { tokenTypeIds, ...options } = {}) {
      const rows = maskRows(ids, mask, tokenTypeIds);
      const packed = packSequences(rows.ids, rows.typeIds);
      const result = await forwardPacked({ ...packed, positions: rows.positions }, options);
      if (!tokenOutput) return result;
      const labels = result.shape[1];
      const data = new Float32Array(rows.B * rows.S * labels);
      for (const [t, offset] of rows.offsets.entries()) {
        data.set(result.data.subarray(t * labels, (t + 1) * labels), offset * labels);
      }
      return { data, shape: [rows.B, rows.S, labels] };
    },
    async forwardBucketed(sequences, { maxTokens, maxBatchSize, tokenTypeIds, ...options } = {}) {
      const lengths = Array.from(sequences, (row) => row.length);
      const buckets = lengthBuckets(lengths, { maxTokens, maxBatchSize });
      if (!buckets.length || (tokenTypeIds && tokenTypeIds.length !== lengths.length) || lengths.some((n) => n > c.max_seq_len)) {
        throw new RangeError('Invalid bucketed sequence batch');
      }
      const cu = new Uint32Array(lengths.length + 1);
      for (let i = 0; i < lengths.length; i++) {
        const next = cu[i] + lengths[i];
        if (next > INT32_MAX) throw new RangeError('Bucketed token count exceeds int32');
        cu[i + 1] = next;
      }
      const rows = tokenOutput ? cu.at(-1) : lengths.length;
      let output;
      for (const group of buckets) {
        const packed = packSequences(group.map((i) => sequences[i]), tokenTypeIds && group.map((i) => tokenTypeIds[i]));
        const result = await forwardPacked(packed, options);
        const cols = result.shape[1];
        output ??= { data: new Float32Array(rows * cols), shape: [rows, cols], cu };
        for (const [i, index] of group.entries()) {
          const start = tokenOutput ? packed.cu[i] : i;
          const end = tokenOutput ? packed.cu[i + 1] : i + 1;
          const dest = tokenOutput ? cu[index] : index;
          output.data.set(result.data.subarray(start * cols, end * cols), dest * cols);
        }
      }
      return output;
    },
    close,
    dispose: close,
  };
}

/** Fetch an exported text_enc .tfw and its manifest. */
export async function loadTextGuardrails(url, options = {}) {
  const weightsUrl = new URL(url, globalThis.location?.href);
  const manifestUrl = new URL(weightsUrl);
  manifestUrl.pathname += '.json';
  const [wr, mr] = await Promise.all([fetch(weightsUrl), fetch(manifestUrl)]);
  if (!wr.ok || !mr.ok) throw new Error(`Could not load text encoder weights (${wr.status}, ${mr.status})`);
  const [weights, manifest] = await Promise.all([wr.arrayBuffer(), mr.json()]);
  return createTextGuardrails({ ...options, weights, manifest });
}
