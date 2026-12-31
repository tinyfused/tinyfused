// SPDX-License-Identifier: MIT
import {
  acceleratedStatus,
  disposeAll,
  pipelineLifetime,
  setStatus,
  short,
  throwIfStrict,
  transformersDisableReason,
  watchDeviceLost,
} from '../tf_status.js';

export function speechRoute({ name, counter, eligible, forwards }) {
  return function attach(Tensor, pipe, backend, weights, device, settings) {
    const { model } = pipe;
    const { generate, dispose } = model;
    const snapshot = [
      'sessions',
      'forward',
      '_forward',
      'prepare_inputs_for_generation',
      '_prepare_encoder_decoder_kwargs_for_generation',
    ].map((k) => [k, model[k]]);
    const sessions = Object.entries(model.sessions ?? {});
    const calls = { accelerated: 0, original: 0 },
      fallbacks = [],
      work = { encoder: 0, decoder: 0, relaxed: !!backend.relaxed };
    const status = acceleratedStatus({
      calls,
      fallbacks,
      backend: device,
      weights: 'fp32',
      [counter]: work,
    });
    watchDeviceLost(backend.device, status);
    const lifetime = pipelineLifetime(async () => {
      const owned = backend;
      backend = null;
      weights = null;
      let released;
      await disposeAll([
        owned,
        {
          async dispose() {
            released = await dispose.call(model);
          },
        },
      ]);
      return released;
    });
    async function routed(self, args) {
      const original = (reason) => {
        calls.original++;
        if (fallbacks.length < 50) fallbacks.push(reason);
        return generate.apply(self, args);
      };
      const dis = transformersDisableReason();
      if (dis) return original(dis);
      if (!status.accelerated) return original(status.reason);
      if (
        self !== model ||
        args.length !== 1 ||
        !eligible(Tensor, args[0], model) ||
        sessions.some(([k, v]) => model.sessions?.[k] !== v) ||
        !snapshot.every(([k, v]) => model[k] === v)
      )
        return original('unsupported ' + name + ' generation');
      const local = { encoder: 0, decoder: 0 };
      const view = Object.assign(Object.create(model), forwards(Tensor, backend, weights, local));
      try {
        const result = await generate.call(view, args[0]);
        if (local.encoder === 1 && local.decoder > 0) {
          work.encoder += local.encoder;
          work.decoder += local.decoder;
          calls.accelerated++;
        } else calls.original++;
        return result;
      } catch (error) {
        throwIfStrict(settings, name, error);
        return original(name + ' execution: ' + short(error));
      }
    }
    model.generate = async function (inputs) {
      return lifetime.run(() => routed(this, arguments));
    };
    model.dispose = lifetime.dispose;
    setStatus(pipe, status);
  };
}
