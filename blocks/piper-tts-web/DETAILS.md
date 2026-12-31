# Details of @tinyfused/piper-tts-web

A drop-in replacement for [`@mintplex-labs/piper-tts-web`](https://github.com/Mintplex-Labs/piper-tts-web) 1.0.5.
Install it beside the original, then change the import where you want it:

```bash
npm install --save-exact @mintplex-labs/piper-tts-web@1.0.5 onnxruntime-web@1.18.0 @tinyfused/piper-tts-web
```

`import * as tts from '@tinyfused/piper-tts-web';` instead of `'@mintplex-labs/piper-tts-web'`. To switch back, change
the import back; nothing else changes. The original is a peer dependency pinned to 1.0.5, the version this package
was tested with (npm installs it if it is missing). If another version is loaded (an import map, `--legacy-peer-deps`),
every session runs in the original library. Check `session.tinyfused.reason` for details.
Keep the original package name available because TinyFused imports it for fallback.
An npm alias replacing the original with TinyFused would create a circular import.

The original library's default call loads ONNX Runtime 1.18.0's files from a CDN, while npm installs a newer
onnxruntime-web for its peer range; on a fresh install either add `onnxruntime-web@1.18.0` or pass
`wasmPaths.onnxWasm` for the installed version. This is true of the original alone; both ways were tested
with this package under Vite.

## Start-up time

On a returning visit the browser can reuse the voice file and compiled assets.
On one Apple M1 in Chrome 158, a cached ljspeech voice with an empty GPU pipeline cache
took **141.1 ms** (140.9–146.7) from page open to first audio, versus **1693.0 ms**
(1688.9–1809.0) with the original 1.0.5 WASM implementation. This was a separate
cache test on 2026-12-07 with three interleaved pages per implementation.
It excludes the first download. See the [package benchmark](README.md#speed)
for warm calls with TinyFused 0.1.0.

### Browser cache in OPFS

TinyFused stores compiled voice data under `tinyfused-piper` in the origin private file system.
The original library stores downloaded voices in its own `piper` directory.

| file | size (ljspeech) | written | read | key |
|---|---|---|---|---|
| `<sha>-<PACK_VERSION>-h.pack` (or `-f` without `shader-f16`) | ≈ 60 MB (f16) / 62.4 MB (f32) | once, 5 s after the first audio of a visit that missed it | at `init()`: GPU weight buffers are filled from it and the ONNX graph is not parsed | the supported model's sha256, the packing version, the precision path |
| `phon-<hash>-<len>.data` | 18.1 MB | once, 6 s after the first audio of a visit that missed it | at `init()`, instead of the HTTP cache (≈ 25 vs 124–144 ms on the M1) | the phonemizer data URL; only for URLs with an exact version (`@x.y.z/`, as the default jsDelivr URL), never for self-hosted, `@latest` or range URLs |

- **Validation.** TinyFused checks the pack version, length and source model. Invalid packs
  trigger a rebuild from the model. After a successful write TinyFused removes obsolete packs.
- **Storage.** A cached voice takes about 63.5 MB for the original plus 60 MB for the FP16 pack.
  A pinned phonemizer URL adds 18.1 MB shared across voices. The FP32 pack has its own cache key.
- **Clearing data.** The original library's `remove()` and `flush()` leave TinyFused files in place.
  To clear all TinyFused Piper files for the current origin, run this in the browser.

```js
const root = await navigator.storage.getDirectory()
await root.removeEntry('tinyfused-piper', { recursive: true })
```

- **Filling the cache ahead of time (optional additions).** `buildPackCache(voiceId)` downloads a supported voice, checks its
  sha256 and writes its pack, without creating a GPU device (no pipelines are compiled). It returns
  `{ ok, bytes?, items?, why? }`; `ok` is `false` without WebGPU, for a voice that is not accelerated, or on a sha
  mismatch. `buildPhonCache(url)` copies the phonemizer data at `url` into the cache and returns `{ bytes }` (`-1` if
  the write failed). Both exist so a page (or a benchmark of the returning visit) can prepare the cache before the
  first `predict()`; neither is needed for normal use.

## What changes and what does not

- The same exports, signatures, defaults and return values: `TtsSession` (singleton, `create`, `init`, `predict` →
  WAV `Blob`), `predict({ text, voiceId }, progress)`, `download`, `remove`, `stored`, `flush`, `voices`, `HF_BASE`,
  `PATH_MAP`, `WASM_BASE`, `ONNX_BASE`, `INFERENCE_PROGRESS_URL`. Everything except `TtsSession` and `predict` is
  re-exported from the original. Measured: the export list equals the original's.
- Same text handling: the original's 400-character chunking, its phonemizer (piper-phonemize / eSpeak NG, loaded from
  the original's own files), the same voice config and model file, the same OPFS cache (downloads are shared).
- Phoneme ids fed to the model are bitwise identical to the library's on 25 / 25 test chunks per voice, and stable
  over 1000 / 1000 repeated calls.
- Added, optional: `session.tinyfused = { path, accelerated, reason, calls, f16 }` says which path ran and why; the path is also
  printed once with `console.info`.
- Inside: the audio comes from hand-written WebGPU kernels (f16 where the adapter has `shader-f16`, all-f32 otherwise),
  and the phonemizer is instantiated per chunk from a cached compiled module instead of being downloaded and compiled
  again for every chunk (≈ 81 → 7.6 ms per chunk on the M1).

## Compatibility

| call / option | accelerated | otherwise |
|---|---|---|
| `TtsSession.create / new TtsSession` + `predict(text)`, one of the four voices, WebGPU adapter present | yes (f16 or f32 path) | — |
| any other voice id (incl. multi-speaker voices) | no | original library |
| model bytes differ from the verified file (sha256 per voice in `tf_piper.js`) | no | original library |
| no WebGPU / no adapter / < 16 KB workgroup storage | no | original library — measured: audio returned, one `console.info` line with the reason (simulated on the M1 on these files) |
| no `shader-f16` | yes, all-f32 kernels (as on both NVIDIA cards) | — |
| `wasmPaths`, `progress`, `logger` | honoured (same meaning) | — |
| `download`, `remove`, `stored`, `flush`, `voices` | not touched (re-exported) | original |
| a GPU device loss, or GPU work that the browser refuses | no | that call and later ones go to the original |
| any other error during a call, such as a part with more than 1,024 phoneme ids | no | that call goes to the original, which stays loaded; later calls are accelerated again. `session.tinyfused.fallbacks` names the reasons |
| bundled app (the original's internal phonemizer file cannot be resolved) | yes, path `tinyfused-tap` (9.11x vs as shipped, esbuild bundle, M1; ids identical); needs `onnxruntime-web` resolved to ONE copy for both packages (the peer dependency) | original library, if the original's session cannot be captured or its model bytes differ (code read; not simulated) |
| Node / Deno / Bun | not supported (the original is browser-only) | — |

### Module format, Node and bundlers

- The package is ESM only (`"type": "module"`) and declares `engines.node >= 24`. This differs from the original, whose `exports` map has only an `import` condition, so `require('@mintplex-labs/piper-tts-web')` fails. On Node 24, `require('@tinyfused/piper-tts-web')`
  loads it through Node's `require(esm)` support and returns the same exports as `import`. Toolchains that need a
  CommonJS build, such as Jest without ESM support or webpack 4, are not supported.
- `@tinyfused/piper-tts-web/package.json` is exported for tooling that reads it.

## Numbers

Use the [paired browser results](README.md#speed) for the
ljspeech voice in Chrome on an Apple M3 Pro. The original library uses WASM.
Startup, warmed inference and download time measure different parts of a request.

## Equivalence

- The model samples random noise on every call (VITS), so the original never returns the same audio twice. Ours
  draws its noise from a seeded generator of the same N(0, 1) distribution, on the GPU.
- Tolerance (stated before the runs): audio relative L2 ≤ 1e-3 against ONNX Runtime fp32 with the same noise, and
  identical phoneme durations. Per voice, 16 / 16 cases pass: ljspeech 4.1e-4–6.0e-4, lessac 2.4e-4–4.2e-4, amy
  3.2e-4–6.2e-4, ryan 3.4e-4–5.1e-4 (M1). ljspeech also on the RTX 3090 / GTX 1080 Ti f32 path.
- Phoneme ids: bitwise identical to the library's (25 / 25 chunks per voice, 1000 / 1000 calls).
- Intelligibility: 100 LibriSpeech test-clean transcripts (1879 words) spoken by the original twice (two independent
  noise draws, O1 / O2) and by ours once (T), transcribed by Whisper base.en fp32, paired bootstrap (95 %):

| voice | WER O1 / O2 / ours | ours − O1 | the original against itself (O2 − O1) | transcripts identical: ours vs O1 / O2 vs O1 | files |
|---|---|---|---|---|---|
| ljspeech | 5.22 / 5.06 / 4.84 % | −0.38 [−1.40, 0.56] | −0.16 [−1.14, 0.64] | 55 / 54 | 0.1.0 entry |
| lessac | 4.90 / 4.10 / 4.10 % | −0.80 [−2.07, 0.17] | −0.80 [−2.02, 0.24] | 58 / 61 | 0.1.1 |
| amy | 3.19 / 3.30 / 3.30 % | +0.11 [−0.44, 0.86] | +0.11 [−0.42, 0.57] | 82 / 83 | 0.1.1 |
| ryan | 27.51 / 26.98 / 11.02 % ¹ | −16.49 [−66.21, 1.09] | −0.53 [−3.02, 1.13] | 49 / 45 | 0.1.1 |

¹ ryan's pooled numbers are dominated by one utterance ("come come returned hawkeye …", 60 words): Whisper loops on both
renditions by the original (354 and 342 word errors) and not on ours (46). Without that utterance (computed after the
run, not part of the pre-registered check) the original is ≈ 8.96 % and ours ≈ 8.85 %. This is an ASR artefact, not
evidence that ours is more intelligible. Every differing utterance is listed in the result files.

## Limits

- Only the four voices listed in [Compatibility](#compatibility) can run on WebGPU.
- One part of a text (up to 400 characters) may have at most 1,024 phoneme ids. A longer part, for example one full of
  long numbers, sends the call to the original.
- The phonemizer is eSpeak NG (GPL-3, through the original's piper-phonemize build). This package does not bundle it;
  it loads the original files at runtime. See `THIRD_PARTY_LICENSES.md`.
- Bundlers must resolve a single copy of `onnxruntime-web` for both packages.
  The bundled path was checked with esbuild and Vite. Verify `session.tinyfused.accelerated`
  in your production bundle.
- `predict()` returns a complete WAV file. Playback cannot start until synthesis finishes.

## Licences and credits

- `@mintplex-labs/piper-tts-web` (MIT), a fork of `@diffusion-studio/vits-web`, is the library this package replaces
  and depends on; its behaviour (chunking, cache, WAV writer) is reproduced here.
- piper-phonemize / eSpeak NG (GPL-3): loaded at run time from the original's files, not redistributed.
- Voices (rhasspy/piper-voices; Piper by rhasspy defined the model and voice format; VITS, Kim et al., 2021, is the
  architecture). All are downloaded at run time by the original library's code; none is redistributed here. Training
  data licences, from the upstream model cards (read 2026-11-27, re-read 2026-12-06):
  - `en_US-ljspeech-medium`: LJ Speech (public domain).
  - `en_US-lessac-medium`: Blizzard Challenge 2013 Lessac data — research-only licence, no commercial use.
  - `en_US-amy-medium`: MycroftAI mimic3-voices data — the card says "see URL"; not settled.
  - `en_US-ryan-medium`: RyanSpeech — CC BY-NC-SA 4.0 (non-commercial).
- Our code: MIT.
