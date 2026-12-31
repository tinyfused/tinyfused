// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { loadPrimary, variants } from './tf_embedding_variants.js';
import {
  acceleratedStatus, announce, fallbackStatus, lazyOriginal, loadGuards,
  optionReasons, pipelineLifetime, disposeAll, setStatus, short, strictErrors, tfOptions, throwIfStrict, transformersDisableReason, watchDeviceLost,
} from './tf_status.js';

import { miniReasons, loadMiniLM } from './tf_minilm.js';
import { CONFIGS } from './config.js';

// Only pairs with a checked pooling contract enter the drop-in.
const poolingByModel = {
  'all-MiniLM-L6-v2': 'mean',
  'bge-small-en-v1.5': 'cls',
  'multilingual-e5-small': 'mean',
  'bge-base-en-v1.5': 'cls',
  'paraphrase-multilingual-MiniLM-L12-v2': 'mean',
  'gte-small': 'mean',
};
export const MODELS = Object.fromEntries(
  Object.entries(poolingByModel).map(([name, pooling]) => {
    const { repo, revision, maxLength } = CONFIGS[name];
    return [repo, { name, pooling, rev: revision, maxLength, weights: 'fp16' }];
  }),
);
// E570 checks the alias against its own upstream pipeline.
MODELS['onnx-community/all-MiniLM-L6-v2-ONNX'] = { ...MODELS['Xenova/all-MiniLM-L6-v2'], rev: null };

// E570d selected fp16 over the int8 token table. Explicit fp32 uses the full export.
const weightsFor = (model, options, dtype) => options.weights ?? (dtype === 'fp32' ? 'fp32' : model.weights);
const DEFAULT_FE_MODEL = 'Xenova/all-MiniLM-L6-v2';
const FE_DTYPES = [undefined, 'fp32', 'fp16', 'auto'];

const isEmbeddingTask = task => task === 'feature-extraction' || task === 'embeddings';

function loadReasons(task, id, opts, tinyfused) {
  const reasons = optionReasons(id, opts, tinyfused, { models: MODELS, dtypes: FE_DTYPES });
  if (isEmbeddingTask(task)) return reasons;
  const other = reasons.filter(reason => !reason.startsWith(`model ${id} (`));
  other.splice(tinyfused.accelerate === false ? 1 : 0, 0, `task ${task} (accelerated: feature-extraction)`);
  return other;
}

function downloadProgress(callback, name, file) {
  if (!callback) return null;
  return (path, loaded, total) => {
    if (path !== file) return;
    const progress = total ? 100 * loaded / total : 0;
    callback({ status: 'progress', name, file, progress, loaded, total });
  };
}

function unsupportedCall(model, { pooling = 'none', normalize = false, quantize = false }) {
  if (pooling !== model.pooling) return `pooling ${pooling} (accelerated: ${model.pooling})`;
  if (normalize !== true) return 'normalize is not true';
  if (quantize) return 'quantize';
}

function tensor(rows, count, dim) {
  if (rows.length !== count) throw new Error('inconsistent embedding shape');
  const data = new Float32Array(count * dim);
  for (let i = 0; i < count; i++) {
    const row = rows[i];
    if (!(row instanceof Float32Array) || row.length !== dim) {
      throw new Error('inconsistent embedding shape');
    }
    if (!row.every(Number.isFinite)) throw new Error('nonfinite embedding');
    data.set(row, i * dim);
  }
  return new T.Tensor('float32', data, [count, dim]);
}

function watchEncoder(primary, status) {
  primary.lost?.then(error => {
    Object.assign(status, fallbackStatus(['WASM worker failed: ' + short(error)]));
  });
}

function announceEmbedding(task, id, primary) {
  announce(task, id, true, [], primary.backend === 'wasm' ? 'WASM' : 'WebGPU');
}

function embeddingForward(primary, choices, status, tinyfused, note) {
  async function execute(choice, list) {
    const result = tensor(await choice.embed(list), list.length, primary.dim);
    status.calls[choice.counter]++;
    return result;
  }

  return async function forward(list, lengths, embed) {
    const choice = choices.find(candidate => candidate.supports(lengths));
    if (choice) {
      try { return await execute(choice, list); }
      catch (error) {
        if (strictErrors(tinyfused)) throw error;
        note(`${choice.name} failed, WebGPU used: ${short(error)}`);
      }
    }
    return execute({ counter: 'accelerated', embed }, list);
  };
}

function createPipeline({ task, id, tokenizer, primary, original, choices, status, tinyfused, lifetime }) {
  const model = MODELS[id];
  const note = why => { if (status.fallbacks.length < 50) status.fallbacks.push(why); };

  async function fallback(why, texts, options) {
    status.calls.original++;
    note(why);
    return (await original.get())(texts, options);
  }

  const forward = embeddingForward(primary, choices, status, tinyfused, note);

  function pipe(texts, options = {}) {
    return lifetime.run(() => predict(texts, options));
  }

  async function predict(texts, options) {
    const dis = transformersDisableReason();
    const why = dis ?? (status.accelerated ? unsupportedCall(model, options) : status.reason);
    if (why) return fallback(why, texts, options);
    const list = Array.isArray(texts) ? texts : [texts];
    if (!list.length || list.some(text => typeof text !== 'string')) {
      return fallback('expected a string or a non-empty list of strings', texts, options);
    }
    try {
      const lengths = list.map(text => pipe.tokenizer(text).input_ids.dims.at(-1));
      const longest = lengths.reduce((a, b) => Math.max(a, b), 0);
      if (longest > model.maxLength) {
        return fallback(`input of ${longest} tokens > ${model.maxLength}`, texts, options);
      }
      return await forward(list, lengths, pipe.embed);
    } catch (error) {
      throwIfStrict(tinyfused, `${task} ${id}`, error);
      return fallback('accelerated path failed: ' + short(error), texts, options);
    }
  }

  return Object.assign(pipe, {
    task, model: id, tokenizer, tinyfused: status, embed: texts => primary.embed(texts),
    dispose: lifetime.dispose,
  });
}

async function preparePipeline({ primary, spec, task, id, model, opts, tinyfused, file }) {
  const cb = opts.progress_callback;
  const original = lazyOriginal(() => T.pipeline(task, model, opts));
  const choices = [];
  const lifetime = pipelineLifetime(() => disposeAll([primary, original, ...choices]));
  try {
    cb?.({ status: 'done', name: id, file });
    const tokenizer = primary.tokenizer ?? await T.AutoTokenizer.from_pretrained(id, { revision: opts.revision, progress_callback: cb });
    const status = acceleratedStatus({
      weights: primary.weights, calls: { accelerated: 0, original: 0, cpu: 0 }, fallbacks: [],
      backend: primary.backend, b1: primary.backend === 'wasm' ? 'cpu' : 'gpu',
    });
    watchDeviceLost(primary.device, status);
    watchEncoder(primary, status);
    for (const prepare of primary.backend === 'wasm' ? [] : variants) {
      const choice = await prepare(spec, tinyfused, status);
      if (choice) choices.push(choice);
    }
    const pipe = createPipeline({ task, id, tokenizer, primary, original, choices, status, tinyfused, lifetime });
    cb?.({ status: 'ready', task, model: id });
    announceEmbedding(task, id, primary);
    return pipe;
  } catch (error) {
    await lifetime.dispose().catch(() => {}); // preserve the load error
    throw error;
  }
}

async function embeddingPlan(task, id, model, opts, tinyfused) {
  if (task === 'feature-extraction' && model === DEFAULT_FE_MODEL && opts.dtype === 'fp32') {
    return {
      reasons: miniReasons(opts, tinyfused),
      load: (spec, weights, progress) => loadMiniLM(id, spec, opts, progress),
    };
  }
  const reasons = loadReasons(task, id, opts, tinyfused);
  if (!reasons.length) reasons.push(...await loadGuards(T, opts));
  return { reasons, load: (spec, weights, progress) => loadPrimary(spec, tinyfused, weights, progress) };
}

export async function embeddingPipeline(task, model, options) {
  const { tinyfused, opts } = tfOptions(options);
  const id = model ?? (isEmbeddingTask(task) ? DEFAULT_FE_MODEL : undefined);
  const { reasons, load } = await embeddingPlan(task, id, model, opts, tinyfused);

  async function fallback() {
    announce(task, id, false, reasons);
    const result = await T.pipeline(task, model, opts);
    setStatus(result, fallbackStatus(reasons));
    return result;
  }

  if (reasons.length) return fallback();
  const spec = MODELS[id];
  const weights = weightsFor(spec, tinyfused, opts.dtype);
  const file = weights === 'fp32' ? 'onnx/model.onnx' : 'onnx/model_fp16.onnx';
  const cb = opts.progress_callback;
  cb?.({ status: 'initiate', name: id, file });
  let primary;
  try {
    const progress = downloadProgress(cb, id, file);
    primary = await load(spec, weights, progress);
  } catch (error) {
    reasons.push('tinyfused load failed: ' + short(error));
    return fallback();
  }
  return preparePipeline({ primary, spec, task, id, model, opts, tinyfused, file });
}
