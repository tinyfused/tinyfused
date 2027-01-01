# @tinyfused/kokoro

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) text to speech in the browser with faster WebGPU kernels and the
API of kokoro-js 1.2.1.

[Install from source](../../docs/from-source.md#other-javascript-packages). For a published release, use npm.

```sh
npm install --save-exact @tinyfused/kokoro
```

```js
import { KokoroTTS } from '@tinyfused/kokoro'; // instead of 'kokoro-js'

const tts = await KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX', { dtype: 'fp32', device: 'webgpu' });
const audio = await tts.generate('Life is like a box of chocolates.', { voice: 'af_heart' });

console.log(tts.tinyfused?.calls, tts.tinyfused?.reason)
```

## Speed

Speedup is the median of 8–24 paired ratios after three warm-up calls. It can differ
from the ratio of the two median times. Timings exclude model loading.

kokoro-js 1.2.1 against this package, Apple M3 Pro, Chrome 159, FP32 (TinyFused 0.1.0).

| Speech | kokoro-js, WebGPU | TinyFused | Speedup |
|---|---:|---:|---:|
| 1.9 s | 284 ms | 123 ms | 2.3 |
| 9 s | 1246 ms | 458 ms | 2.7 |

On the first call, shader compilation brought the time to 567 ms with TinyFused and 384 ms with the original.

## What differs from kokoro-js

- **Pronunciation.** Text becomes phonemes through Kokoro's own G2P (Misaki, ported to JavaScript) instead of eSpeak NG.
  The package therefore contains no GPL code, and some words sound different.
- **Download.** `model.onnx`, 325 MB, as in kokoro-js with `fp32`, and 29 MB more for the text part.
- **`stream('a string')`** ends after the last sentence. In kokoro-js 1.2.1 it does not end.

## When the original path runs

ONNX Runtime Web computes the first part of the model, and the kernels of this package the rest. The whole model runs in
Transformers.js instead for another `dtype`, `device` or model, for a `speed` other than 1, for more than 102 s of speech
in one call, after a lost GPU device, or with `tinyfused: { accelerate: false }`. The 28 English voices of kokoro-js
work. Other languages do not, as in kokoro-js.

The accelerated path was tested in Chrome on Apple GPUs. It remains unverified on NVIDIA, Safari and Node. [DETAILS.md](DETAILS.md)
has all options, comparisons and limits.

This ESM package requires Node.js 24+ for Node tools. Node supports both `import` and `require(esm)`.

On Linux, use separate Node processes for Kokoro and Transformers.js 4 if their native ONNX Runtime versions conflict.

## Licence

MIT, see `LICENSE`. Kokoro-82M, Misaki and the API design of kokoro-js are Apache-2.0. `THIRD_PARTY_LICENSES.md` names
every source.
