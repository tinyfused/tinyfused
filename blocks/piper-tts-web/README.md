# @tinyfused/piper-tts-web

Piper text to speech in the browser with WebGPU kernels and the API of
[`@mintplex-labs/piper-tts-web`](https://github.com/Mintplex-Labs/piper-tts-web) 1.0.5.

[Install from source](../../docs/from-source.md#other-javascript-packages). For a published release, use npm.

```sh
npm install --save-exact @mintplex-labs/piper-tts-web@1.0.5 onnxruntime-web@1.18.0 @tinyfused/piper-tts-web
```

```js
import * as tts from '@tinyfused/piper-tts-web'; // instead of '@mintplex-labs/piper-tts-web'

const session = await tts.TtsSession.create({ voiceId: 'en_US-ljspeech-medium' });
const wav = await session.predict('The last train leaves at nine.'); // a WAV Blob

console.log(session.tinyfused?.calls, session.tinyfused?.reason)
```

## Speed

Speedup is the median of 8–24 paired ratios after three warm-up calls. It can differ
from the ratio of the two median times. Timings exclude model loading.

The original on WASM, its only path, against this package on WebGPU, voice `en_US-ljspeech-medium`, Apple M3 Pro,
Chrome 159 (TinyFused 0.1.0).

| Text | Original | TinyFused | Speedup |
|---|---:|---:|---:|
| short sentence | 166 ms | 31.0 ms | 5.2 |
| several sentences | 439 ms | 44.9 ms | 9.8 |

## What is accelerated

WebGPU acceleration requires at least 16 KB of workgroup storage. It supports
`en_US-ljspeech-medium`, `en_US-lessac-medium`, `en_US-amy-medium` and `en_US-ryan-medium`. Other voices, browsers without WebGPU and a text part with more than 1,024 phoneme ids go to the
original. So does every call after a lost GPU device, or with another version of the original.

`download`, `remove`, `stored`, `flush` and `voices` are the original's functions, and downloaded voices are shared with
it. [DETAILS.md](DETAILS.md) has the comparisons, start-up times and limits.

Speech synthesis runs in a browser. This ESM package requires Node.js 24+ for Node tools. Node supports both `import` and `require(esm)`.

## Licence

MIT, see `LICENSE`. This package does not contain eSpeak NG (GPL-3.0); like the original, it loads the original's build of
it at run time. The voices are downloaded under their own terms. **`en_US-lessac-medium` allows research only and
`en_US-ryan-medium` is CC BY-NC-SA 4.0 (non-commercial).** The terms of `en_US-amy-medium` are not clear from its model
card. `THIRD_PARTY_LICENSES.md` names every source.
