# Changes relative to @mintplex-labs/piper-tts-web 1.0.5

`@tinyfused/piper-tts-web` is a drop-in replacement for `@mintplex-labs/piper-tts-web` 1.0.5 (MIT). It copies no
upstream source file.

- `tf_piper.js` keeps the original's exported API. Its OPFS voice cache helpers, 400-character text chunking and WAV
  writer are re-implemented to behave like the original's `dist/` code, which does not export them.
- The VITS forward pass for supported voices runs on new tinyfused WebGPU kernels (`piper.js`, `pk*.js`). Every other
  voice, option or device goes to the original package, which is loaded at run time.
- Text to phonemes is unchanged: the original's phonemizer is loaded from the original package at run time and is not
  bundled.
- Types: hand-written to match the original's exported `dist/index.d.ts`.
- Voices are fetched at run time and not redistributed (see THIRD_PARTY_LICENSES.md for their licences).
