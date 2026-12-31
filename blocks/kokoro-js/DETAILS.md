# Details of @tinyfused/kokoro

Kokoro-82M text-to-speech in the browser (Chrome), through the same API as kokoro-js 1.2.1.

A call has two parts. ONNX Runtime Web computes the first one from the original graph, on WebGPU: durations, pitch,
energy and the spectrum of the excitation signal. The second one, the network that turns them into sound, runs in FP32
on tinyfused's own WebGPU kernels.

The FP32 path uses the same 325 MB `model.onnx` as kokoro-js. Rounding in the excitation signal
can change the waveform, so the first stage keeps the original FP32 graph.

Misaki converts text into phonemes. Pronunciations can differ from eSpeak NG, especially for
unfamiliar British English words. The package contains and loads no GPL code.

## Switch in one line

```bash
npm install @tinyfused/kokoro
```

Then change the import where you want it: `import { KokoroTTS } from "@tinyfused/kokoro"` instead of
`"kokoro-js"`. To switch back, change the import back (or `npm uninstall @tinyfused/kokoro`); nothing else changes.
The package accelerates only with the transformers.js version it was tested with (3.5.1, installed as its own
dependency); if your app or import map gives it another version, it runs the plain transformers.js path and says why
in `tts.tinyfused.reasons`. Zero-code alternative: `npm install kokoro-js@npm:@tinyfused/kokoro` (an npm alias; this
package does not import kokoro-js, so the alias does not conflict). Load the model as kokoro-js recommends for WebGPU:

```js
const tts = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", { dtype: "fp32", device: "webgpu" });
const audio = await tts.generate("Life is like a box of chocolates. You never know what you're gonna get.", { voice: "af_heart" });
tts.tinyfused;   // { accelerated: true, path: "tinyfused", reason: null, reasons: [], calls: {...}, fallbacks: [] }
```

## Compatibility

| call / option | what runs | notes |
|---|---|---|
| `from_pretrained(<id>, { dtype: "fp32", device: "webgpu" })`, or without `dtype` | first part in ONNX Runtime Web on WebGPU, network on tinyfused kernels | no `shader-f16` needed |
| the same with a `model.onnx` other than the tested one | transformers.js | the graph is cut at named tensors; `tts.tinyfused.reasons` gives the SHA-256 |
| any other `dtype` / `device`, other model ids | transformers.js (`StyleTextToSpeech2Model`) on Misaki phonemes | `tts.tinyfused.reasons` says why |
| `device: "webgpu"` on a browser without WebGPU | throws the same error kokoro-js throws there | use `device: "wasm"` |
| `speed` ≠ 1 | transformers.js, per call | loaded on first use (a second model session) |
| `speed` ≠ 1 with `{ tinyfused: { acceleratedSpeed: true } }` | accelerated (experimental) | non-finite or ≤ 0 speeds, and outputs over the frame cap, still go to transformers.js |
| any error in either part | transformers.js, per call | logged once; `tts.tinyfused.fallbacks` |
| the BART unknown-word model cannot load (no ONNX Runtime entry starts, network, CSP) | Misaki's rule-based fallback for out-of-lexicon words; synthesis unchanged | `tts.tinyfused.text.bart` = `"unavailable: …"` |
| `{ tinyfused: { bart: false } }` | rule-based fallback for out-of-lexicon words, BART never loaded | `tts.tinyfused.text.bart` = `"off: …"` |
| GPU device lost, an uncaptured GPU error, or no result within 30 s + 50 ms per token | transformers.js for that call and every later one | `tts.tinyfused` becomes `{ path: 'original', accelerated: false, reason }`; our GPU device is destroyed and the first part's session released first |
| `{ tinyfused: { accelerate: false } }` | transformers.js | |
| `generate`, `generate_from_ids`, `stream` (string or `TextSplitterStream`), `list_voices`, `voices`, `TextSplitterStream`, `env` | same names, signatures and return types as kokoro-js 1.2.1 | additions only: exports `ACCEL_MODEL`, `VOICES`, `WATCHDOG_MS`, `TESTED_TRANSFORMERS` |
| `stream("a string")` | ends after the last sentence | kokoro-js 1.2.1 never ends such a stream and withholds the last sentence; a pushed `TextSplitterStream` keeps kokoro-js's semantics |
| voices | the 28 English voices of kokoro-js 1.2.1 (`a*` US, `b*` GB) | other languages: not supported (as in kokoro-js) |

### Module format, Node and bundlers

- The package is ESM only (`"type": "module"`) and declares `engines.node >= 24`. On Node 24, `require('@tinyfused/kokoro')`
  loads it through Node's `require(esm)` support and returns the same exports as `import`. Toolchains that need a
  CommonJS build, such as Jest without ESM support or webpack 4, are not supported.
- `@tinyfused/kokoro/package.json` is exported for tooling that reads it.

## Speed

Measured on one Apple M3 Pro in Chrome 159 against kokoro-js 1.2.1 in FP32 on WebGPU, on seven texts of 20 to 395 token IDs.

| | this package | kokoro-js | |
|---|---:|---:|---|
| **loading**, files already on disk | **1,683 ms** | **805 ms** | **slower**; 1,273 to 1,586 against 778 to 869 ms in four other runs |
| first call, 20 ids | 517 ms | 389 ms | slower here, faster in four other runs (14 ids: 123 to 238 against 282 to 398 ms) |
| later call, 20 ids | 133 ms | 308 ms | 2.3x faster |
| later call, 164 ids | 459 ms | 1,225 ms | 2.7x faster |
| later call, 395 ids | 949 ms | 2,736 ms | 2.9x faster |
| GPU buffers, at most | 1.93 GB | 2.94 GB | |

Checking the SHA-256 digest of `model.onnx` (325 MB) takes about 0.6 s on the M3 Pro. On a computer
whose processor has no instructions for SHA-256 it took 3.3 to 11.7 s: loading was 6.1 to 19.0 s there, against 2.3 to
3.8 s for kokoro-js. An Apple M1 took 1.92 against 0.89 s. For a single short sentence the original can be done sooner.

## Equivalence

The sound is compared sample by sample with stock kokoro-js in FP32 on WebGPU. On seven new texts the relative L2 was at
most 3.4e-5 (limit 3e-4).
The WASM and PyTorch backends can produce different waveforms. The phoneme and fallback tests below
compare the text path and the public API separately from the waveform comparison.

| Check | Comparison | Result |
|---|---|---|
| phonemes | byte-exact phonemes and Kokoro token ids vs the pinned Python misaki 0.8.1 reference (fallback disabled), 8 files × US / GB | **25 076 / 25 076** identical, 0 crashes |
| API | export / signature diff vs kokoro-js 1.2.1; no GPL resource requested | additions only; 0 requests to kokoro-js / phonemizer / eSpeak |
| fallback synthesis | ours (fallback) vs kokoro-js's synthesis on the same ids | 8 / 8 bitwise (maxabs 0) |
| end to end | Whisper round trip (Xenova/whisper-base.en) on 30 IMDB texts per dialect with ≥ 2 out-of-lexicon words each; ours vs kokoro-js; rule: WER on in-lexicon words ≤ +1.0 pt, hit rate on out-of-lexicon words ≥ −10 pt | **US: WER 2.89 vs 3.12 % (−0.23 [−0.72, 0.23]), OOV hit 65 vs 64 % (+1.0 [−4.3, 6.1]), 12 / 30 transcripts identical. GB: WER 3.41 vs 2.94 % (+0.47 [0.00, 0.95]), OOV hit 62.6 vs 65.4 % (−2.8 [−10.2, 3.4]), 6 / 30 identical** |
| fallback | the transformers.js fallback = kokoro-js's synthesis on 22 items | 22 / 22 bitwise |
| splitter | `TextSplitterStream` vs kokoro-js on 720 cases (240 texts × 3 push modes) + sync iteration | 720 / 720, 240 / 240 |

The speech recognition test used a different synthesis implementation. Its word error rates
describe that setup only. Use the same WebGPU implementation for waveform comparisons.

## Download

- `model.onnx`, 325 MB, the same file that kokoro-js loads for `fp32`. It is kept in transformers.js's browser cache
  under its own address, so a call that falls back does not load it again.
- One voice, 0.5 MB, and ONNX Runtime's WebAssembly file, 21.6 MB, as in kokoro-js. Both runtimes on the page read the
  same WebAssembly file.
- The text path, 29 MB more than kokoro-js needs: lexicons 6.1, spaCy 6.4, BART G2P 16.6. If BART runs on ONNX Runtime's
  smaller entry, its file adds 11.2 MB.

## Limits

- Misaki and eSpeak can pronounce the same word differently. Check unfamiliar names and British English words with your target voice.
- `speed` ≠ 1 is not accelerated by default (opt-in, experimental). English only. Node / Deno
  with a WebGPU binding not tested.
- One accelerated call gives at most 102 seconds of speech (4,096 frames). A longer one runs transformers.js.
- Under Vite the unknown-word G2P runs on ONNX Runtime's main entry; esbuild, Rollup and webpack were not tested with it.
  Where BART cannot load, unknown words use the rule-based fallback and `tts.tinyfused.text.bart` says so.
- The accelerated route is tested in Chrome on Apple M3 Pro only, with up to 395 token ids. Not tested: `stream()` in a
  browser, Safari, and longer texts on new inputs.
- NVIDIA accuracy remains unverified. On an RTX 3090 kokoro-js itself returned wrong, very loud sound for three texts in one of four
  runs. This package gave the right sound each time, but its first part uses the same runtime, so it may have the same
  fault.
- If ONNX Runtime's GPU device is lost while it creates the first session of a page, loading does not end. kokoro-js
  has the same weakness. A loss at any later time sends the calls to the original.
  If it comes in the middle of a call, ONNX Runtime leaves an uncaught `AbortError` in the page. After such a loss
  the page has to be reloaded before the accelerated path can run again. A new `from_pretrained` runs the original.
- `tts.model.dispose()` frees both parts. A call after it loads the original model again.

## Credits and licences

Kokoro-82M by hexgrad (Apache-2.0); the ONNX export by the onnx-community; misaki by hexgrad (Apache-2.0), ported to
JavaScript here; MisakiSwift by mlalma (Apache-2.0) and the LoudReader app's GPL-free text front-end, from which the
number and fallback rules were ported; spaCy and thinc by Explosion AI (MIT); mini-bart-g2p by Cisco AI (Apache-2.0);
ONNX Runtime Web by Microsoft (MIT); transformers.js by Hugging Face (Apache-2.0); the API follows kokoro-js by
hexgrad / Xenova (Apache-2.0). Details per file: THIRD_PARTY_LICENSES.md. tinyfused code: MIT.
