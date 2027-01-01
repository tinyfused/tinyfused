# @tinyfused/parakeet

Faster WebGPU kernels for NVIDIA Parakeet TDT 0.6B (v2 and v3) speech recognition in
[parakeet.js](https://www.npmjs.com/package/parakeet.js), behind the same API.

[Install from source](../../docs/from-source.md#other-javascript-packages). For a published release, use npm.

```sh
npm install --save-exact parakeet.js@1.4.4 @tinyfused/parakeet
```

```js
import { fromHub } from '@tinyfused/parakeet'; // instead of 'parakeet.js'

const model = await fromHub('parakeet-tdt-0.6b-v3', { backend: 'webgpu-hybrid', encoderQuant: 'fp16', decoderQuant: 'fp32' });
try {
  const { utterance_text } = await model.transcribe(pcm16k, 16000); // Float32Array at 16 kHz
  console.log(utterance_text, model.tinyfused.calls ?? model.tinyfused.reason);
} finally {
  await model.dispose?.();
}
```

Check which counter increased after `transcribe()`. `accelerated` counts WebGPU calls
and `original` counts calls delegated to parakeet.js. See `model.tinyfused.fallbacks`
for the reasons. If the model loaded directly in parakeet.js, check `model.tinyfused.reason`.

## Speed

Speedup is the median of 8–24 paired ratios after three warm-up calls. It can differ
from the ratio of the two median times. Timings exclude model loading.

parakeet.js 1.4.4 against this package, Parakeet v2 on WebGPU, Apple M3 Pro, Chrome 159, equal transcripts
(TinyFused 0.1.0).

| Speech | Original | TinyFused | Speedup |
|---|---:|---:|---:|
| 3.3 s | 108 ms | 42.6 ms | 2.5 |
| 13.2 s | 198 ms | 110 ms | 1.8 |

On the first call, shader compilation brought the time to 227 ms with TinyFused and 173 ms with the original.

## What is accelerated

- `transcribe()` with up to 80 s of speech, also with `returnTimestamps: true`, for v2 and v3 on WebGPU.
- The INT8 encoder of v3 with `backend: 'wasm'`. This path has no published timing.

The adapter loads parakeet.js on demand for `returnConfidences`, streaming, `transcribeLongAudio`,
longer clips, other models and unsupported quantizations. Set `tinyfused: { accelerate: false }` to use
parakeet.js directly. Keep the 1.4.4 version pin. The [compatibility check](DETAILS.md) detects changes
to the SDK exports, but some other releases have the same exports.

GPU memory is higher than the original's, 1.16 times on an Apple M1. [DETAILS.md](DETAILS.md) has the word error rates,
the options and the limits.

The WASM loader uses browser blob URLs and cannot transcribe under native Node. This ESM package requires Node.js 24+ for Node tools. Node supports both `import` and `require(esm)`.

## Licence

MIT, see `LICENSE`. The Parakeet models by NVIDIA are CC-BY-4.0 and are downloaded from their repositories. parakeet.js is
MIT. `ATTRIBUTION.md` names the sources.
