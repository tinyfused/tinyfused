// SPDX-License-Identifier: MIT
import { BASE, TINY } from './moonshine_models.js';
import {
  acceleratedStatus,
  announce,
  disposeAll,
  fallbackStatus,
  pipelineLifetime,
  setStatus,
  short,
  throwIfStrict,
  transformersDisableReason,
  watchDeviceLost,
} from './tf_status.js';

export const moonshineModels = {
  [BASE.repo]: {
    ...BASE,
    weights: 'fp16',
    create: async () => (await import('./moonshine.js')).createMoonshine(),
  },
  [TINY.repo]: {
    ...TINY,
    weights: 'fp32',
    arraysOnly: true,
    create: async () =>
      (await import('./moont_moonshine.js')).createMoonshine({
        many: true,
        one: false,
        weights: 'fp32',
        encTY: 'f32',
        manyTY: 'f32',
        manyCT: 'dense32',
      }),
  },
};

const sampleRate = 16000;
const isSamples = (x) => x instanceof Float32Array || x instanceof Float64Array;
const isAddress = (x) => typeof x === 'string' || x instanceof URL;

function prepare(input, opts, settings, spec) {
  const array = Array.isArray(input);
  const clips = array ? Array.from(input) : [input];
  const batch = clips.length >= 2 && settings.batch !== false;
  const supported =
    !Reflect.ownKeys(opts).length &&
    clips.length > 0 &&
    (batch || !spec.arraysOnly) &&
    clips.every((x) => isSamples(x) || isAddress(x));
  return supported ? { clips, batch, array } : null;
}

// Transformers.js 4.3.2 decodes and resamples addresses with the same function, all before the first clip.
function readClips(T, clips) {
  return Promise.all(clips.map((x) => (isAddress(x) ? T.read_audio(x, sampleRate) : x)));
}

function acceptedLength(x) {
  return x.length >= sampleRate && x.length <= 30 * sampleRate;
}

async function execute(engine, clips, { batch, array }) {
  const pcm = clips.map((x) => (x instanceof Float64Array ? Float32Array.from(x) : x));
  // Transformers.js 4.3.2 computes this separately for each clip.
  const budgets = pcm.map((x) => Math.floor(x.length / sampleRate) * 6);
  let texts;
  if (batch) {
    texts = await engine.transcribeMany(pcm, { maxNewTokens: budgets, batch: true });
  } else {
    texts = [];
    for (const [i, x] of pcm.entries()) texts.push(await engine.transcribe(x, { maxNewTokens: budgets[i] }));
  }
  if (
    !Array.isArray(texts) ||
    texts.length !== pcm.length ||
    Array.from(texts).some((t) => typeof t !== 'string')
  )
    throw TypeError('Expected one transcript per clip');
  return array ? texts.map((text) => ({ text })) : { text: texts[0] };
}

function attach(T, pipe, spec, engine, settings) {
  const { model, tokenizer, processor, _call_moonshine: original, dispose } = pipe;
  const generate = model.generate;
  const calls = { accelerated: 0, original: 0, batched: 0 },
    fallbacks = [];
  const status = acceleratedStatus({
    calls,
    fallbacks,
    backend: 'webgpu',
    moonshine: {
      repository: spec.repo,
      revision: spec.rev,
      weights: spec.weights,
      arraysOnly: !!spec.arraysOnly,
    },
  });
  watchDeviceLost(engine.device, status);
  const lifetime = pipelineLifetime(async () => {
    const gpu = engine.device;
    engine = null;
    await disposeAll([{ dispose: () => gpu?.destroy?.() }, { dispose: () => dispose.call(pipe) }]);
  });
  async function route(self, audio, opts) {
    function delegate(reason, input = audio) {
      calls.original += Array.isArray(audio) ? audio.length : 1;
      if (fallbacks.length < 50) fallbacks.push(reason);
      return original.call(self, input, opts);
    }
    const dis0 = transformersDisableReason();
    if (dis0) return delegate(dis0);
    if (!status.accelerated) return delegate(status.reason);
    if (
      self !== pipe ||
      model !== pipe.model ||
      model.generate !== generate ||
      tokenizer !== pipe.tokenizer ||
      processor !== pipe.processor
    )
      return delegate('SDK components changed');
    const request = prepare(audio, opts, settings, spec);
    if (!request) return delegate('unsupported Moonshine request');
    let clips;
    try {
      clips = await readClips(T, request.clips);
    } catch (error) {
      return delegate('Moonshine audio: ' + short(error));
    }
    // The original keeps samples as they are, so an address is not read twice.
    const samples = request.array ? clips : clips[0];
    // The device can be lost or disabled while an address is read.
    const dis1 = transformersDisableReason();
    if (dis1) return delegate(dis1, samples);
    if (!status.accelerated) return delegate(status.reason, samples);
    if (!clips.every(acceptedLength)) return delegate('unsupported Moonshine request', samples);
    try {
      const result = await execute(engine, clips, request);
      calls.accelerated += clips.length;
      if (request.batch) calls.batched++;
      return result;
    } catch (error) {
      throwIfStrict(settings, spec.repo, error);
      return delegate('Moonshine execution: ' + short(error), samples);
    }
  }
  pipe._call_moonshine = function (audio, opts = {}) {
    return lifetime.run(() => route(this, audio, opts));
  };
  pipe.dispose = lifetime.dispose;
  setStatus(pipe, status);
}

// Keep the real pipeline, its model and its tokenizer available to callers.
// Only the Moonshine ASR method is routed. Standalone generate remains the SDK's.
export async function moonshinePipeline(T, task, spec, opts, settings, reasons) {
  const pipe = await T.pipeline(task, spec.repo, opts);
  for (const key of Object.keys(opts))
    if (!['device', 'dtype', 'revision', 'subfolder', 'progress_callback'].includes(key)) reasons.push(key);
  if (T.env.allowLocalModels || T.env.useCustomCache) reasons.push('custom or local model source');
  if (
    !Object.isExtensible(pipe) ||
    typeof pipe._call_moonshine !== 'function' ||
    pipe.model?.config?.model_type !== 'moonshine'
  )
    reasons.push('unsupported SDK pipeline');
  if (!reasons.length) {
    let engine;
    try {
      engine = await spec.create();
      attach(T, pipe, spec, engine, settings);
    } catch (e) {
      engine?.device?.destroy?.();
      reasons.push('Moonshine preparation: ' + short(e));
    }
  }
  if (reasons.length) setStatus(pipe, fallbackStatus(reasons));
  announce(task, spec.repo, !reasons.length, reasons);
  return pipe;
}
