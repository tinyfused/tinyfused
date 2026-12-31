# Third-party licences (@tinyfused/piper-tts-web 0.1.0)

tinyfused's own code is MIT (`LICENSE`).

| part | where it comes from | licence |
|---|---|---|
| `tf_piper.js`: the OPFS cache helpers, the 400-character text chunking and the WAV writer | re-implemented to behave like `@mintplex-labs/piper-tts-web` 1.0.5 (`dist/`), whose helpers are not exported; changed (rewritten around our kernels) | MIT (below) |
| `piper.js`, `pk.js`, `pk_enc.js`, `pk_dp.js`, `onnx_tap.js` | tinyfused (`@tinyfused/piper-webgpu` 0.1.0-rc modules) | MIT (`LICENSE`) |

Dependencies, not bundled (installed by npm, loaded at run time):

- `@mintplex-labs/piper-tts-web` 1.0.5 (a peer dependency since 0.1.4; up to 0.1.3 an alias dependency `piper-tts-web-original`): MIT, declared in its `package.json`
  (author field: team@mintplexlabs.com). Neither the 1.0.5 tarball nor the repository has a LICENSE file; the notice
  below is the standard MIT text for it. It is a fork of `@diffusion-studio/vits-web` (MIT).
- Its phonemizer (piper-phonemize built with eSpeak NG): **GPL-3.0**, a run-time dependency of the peer package.
  Loaded from the original package's own files at run time, never copied into this package; it keeps its own GPL-3.0
  terms. Listed here for transparency (licence policy decided 2026-12-06: upstream licences verbatim, our code MIT).
- `onnxruntime-web` (peer dependency of the original): MIT, Microsoft. Not loaded on the accelerated path.

## Voices (fetched at run time from rhasspy/piper-voices, not redistributed)

The package accelerates four voices. It ships none of them: the original package downloads the voice you choose, and
the voice's own terms apply to you, not this package's MIT licence. **Three of the four are trained on data whose
terms do not allow commercial use (or do not state that they do).** Check the voice's model card before using its
audio in a product.

| voice | training data, as its `MODEL_CARD` states (read 2026-12-06) | terms |
|---|---|---|
| `en_US-ljspeech-medium` | LJ Speech | public domain data; voice files MIT |
| `en_US-lessac-medium` | Blizzard Challenge 2013 Lessac data (cstr.ed.ac.uk, `lessac_blizzard2013`) | **research use only**: the data licence excludes "any commercial purpose", including speech products |
| `en_US-ryan-medium` | RyanSpeech (kaggle `roholazandie/ryanspeech`) | **CC BY-NC-SA 4.0** (non-commercial, share-alike) |
| `en_US-amy-medium` | points to `MycroftAI/mimic3-voices` ("License: See URL") | **not stated**: that repository is CC-BY-SA-4.0 and lists no `amy` voice; treat as unclear, not as permission for commercial use |

Any other Piper voice runs on the original package and keeps its own terms.

## MIT License (@mintplex-labs/piper-tts-web, @diffusion-studio/vits-web)

Upstream has no copyright line to copy: neither github.com/Mintplex-Labs/piper-tts-web nor
github.com/diffusion-studio/vits-web contains a LICENSE file, and GitHub shows no licence for either (both checked
2026-12-06). Each declares `"license": "MIT"` in its `package.json`, with `"author": "team@mintplexlabs.com"`
(piper-tts-web 1.0.5, kept byte-exact as `package.json.upstream`) and `"author": "mail@konstantinpaulus.de"`
(vits-web, `main`). The MIT text below is the standard one; its copyright line names those authors as their
package.json files do, not a line copied from a LICENSE file.

```
MIT License

Copyright (c) Mintplex Labs (team@mintplexlabs.com), piper-tts-web
Copyright (c) mail@konstantinpaulus.de (package.json author), diffusion-studio/vits-web

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

