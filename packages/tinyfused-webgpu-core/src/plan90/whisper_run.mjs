// SPDX-License-Identifier: MIT
// Greedy English transcription without timestamps, openai-whisper 20250625.
// The two suppression sets come from DecodingTask.logit_filters (whisper_full.py).
const prefix = [50258, 50259, 50359, 50363];
const eos = 50257, vocab = 51865, melSize = 80 * 3000;
const suppressed = new Uint8Array(vocab);
for (const id of [
  1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31,
  58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359, 503, 522,
  542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246,
  3253, 3268, 3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428,
  10929, 11938, 12033, 12331, 12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362,
  18956, 20075, 21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865,
  42863, 47425, 49870, 50254, 50258, 50358, 50359, 50360, 50361, 50362,
]) suppressed[id] = 1;
const first = suppressed.slice();
first[220] = first[eos] = 1; // SuppressBlank at the initial prediction only.

const typed = Object.getPrototypeOf(Float32Array.prototype);
const length = Object.getOwnPropertyDescriptor(typed, 'length').get;
const kind = Object.getOwnPropertyDescriptor(typed, Symbol.toStringTag).get;
function snapshot(value, n, label) {
  if (kind.call(value) !== 'Float32Array' || length.call(value) !== n)
    throw Error('Invalid Whisper ' + label);
  const x = new Float32Array(value);
  if (x.length !== n) throw Error('Changed Whisper ' + label);
  for (let i = 0; i < n; i++)
    if (!Number.isFinite(x[i])) throw Error('Nonfinite Whisper ' + label);
  return x;
}

// Internal single-row primitive. The caller owns an immutable mel snapshot.
// A decoder can recycle its logit buffer on the very next call.
export async function whisperRow(encoder, decoder, mel) {
  const hidden = snapshot(await encoder.run(mel), 1500 * 384, 'hidden');
  await decoder.start(hidden);
  for (let i = 0; i < prefix.length - 1; i++)
    if (await decoder.step(prefix[i]) !== null) throw Error('Unexpected Whisper prefix logits');
  const tokens = [], steps = [];
  let id = prefix.at(-1);
  while (steps.length < 64) {
    const logits = snapshot(await decoder.step(id), vocab, 'logits');
    const mask = steps.length ? suppressed : first;
    steps.push(logits);
    let best = -1;
    for (let i = 0; i < vocab; i++)
      if (!mask[i] && (best < 0 || logits[i] > logits[best])) best = i;
    if (best === eos) return {hidden, steps, tokens, finalId:best};
    if (best < 0 || best >= eos) throw Error('Unexpected Whisper non-text token');
    tokens.push(best);
    id = best;
  }
  throw Error('Whisper did not reach EOS');
}

function counts(engine) {
  const {dispatches, submits} = engine.work();
  if (![dispatches, submits].every(n => Number.isSafeInteger(n) && n >= 0))
    throw Error('Invalid Whisper work counters');
  return {dispatches, submits};
}

export function whisperRunner(encoder, decoder, gpu) {
  let pending, closing, failed = false, rows = 0, predictions = 0;
  let enc = counts(encoder), dec = counts(decoder);
  function check(before, after) {
    if (after.dispatches <= before.dispatches ||
        (gpu ? after.submits <= before.submits : after.submits !== 0))
      throw Error('Missing or inconsistent Whisper work');
  }
  // A prefill alone must not count as decoding. Snapshot a single stage at
  // each boundary, including the last failed launch. A reporting error must
  // never turn that launch into a different exception or permit replay.
  let incomplete = false;
  async function measured(isEncoder, invoke) {
    const before = isEncoder ? enc : dec;
    function observe() {
      try {
        const after = counts(isEncoder ? encoder : decoder);
        if (after.dispatches < before.dispatches || after.submits < before.submits)
          throw Error('Decreasing Whisper work counters');
        if (isEncoder) enc = after;
        else dec = after;
        return after;
      } catch (error) {
        incomplete = true;
        throw error;
      }
    }
    let result;
    try {
      result = await invoke();
    } catch (primary) {
      try { observe(); } catch { /* Last known counts are marked incomplete. */ }
      throw primary;
    }
    check(before, observe());
    return result;
  }
  const inputStage = {run:x => measured(true, () => encoder.run(x))};
  const textStage = {
    start:x => measured(false, () => decoder.start(x)),
    step:id => measured(false, () => decoder.step(id)),
  };
  async function processBatch(input, batch) {
    const results = [];
    for (let i = 0; i < batch; i++) {
      const row = await whisperRow(inputStage, textStage, input.subarray(i*melSize, (i+1)*melSize));
      results.push(row);
      rows++;
      predictions += row.steps.length;
    }
    return results;
  }
  return {
    work: () => ({dispatches:enc.dispatches + dec.dispatches, submits:enc.submits + dec.submits,
      rows, predictions, ...(incomplete ? {incomplete:true} : {}), encoder:{...enc}, decoder:{...dec}}),
    async run(mel, batch) {
      if (closing || failed) throw Error('Whisper closed');
      if (pending) throw Error('Whisper busy');
      if (![1,2,4,8,16,32].includes(batch)) throw Error('Invalid Whisper input batch');
      const input = snapshot(mel, batch * melSize, 'input');
      pending = Promise.resolve().then(() => processBatch(input, batch));
      try {
        return await pending;
      } catch (error) {
        failed = true;
        throw error;
      } finally {
        pending = null;
      }
    },
    close() {
      return closing ??= (async () => {
        await pending?.catch(() => {});
        const errors = [];
        for (const stage of [decoder, encoder])
          try { await stage.close(); } catch (error) { errors.push(error); }
        decoder = encoder = null;
        if (errors.length === 1) throw errors[0];
        if (errors.length) throw new AggregateError(errors, 'Whisper cleanup failed');
      })();
    },
  };
}
