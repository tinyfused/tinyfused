# Changes relative to parakeet.js 1.4.4

`@tinyfused/parakeet` is an opt-in wrapper around `parakeet.js` 1.4.4 (MIT). It copies no upstream source file. The
original is a dependency, imported at run time and re-exported unchanged.

- `tf_parakeet.js` wraps the original's `fromHub`. With the tinyfused option on a supported model and device, the
  encoder and TDT decoder run on new tinyfused WebGPU kernels. Everything else goes to the original.
- The GPU log-mel front end mirrors the original's `JsPreprocessor` and reads its filterbank and window tables from the
  original at run time (`createMelFilterbank`, `createPaddedHannWindow`).
- Types: hand-written; they re-export the original's types and add the optional tinyfused option and status.
- Model weights are fetched at run time and not redistributed (see ATTRIBUTION.md).
