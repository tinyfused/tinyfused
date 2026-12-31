# Changes relative to upstream (kokoro-js 1.2.1, hexgrad/kokoro, hexgrad/misaki, MisakiSwift)

`@tinyfused/kokoro` is a drop-in replacement for `kokoro-js` 1.2.1 (Apache-2.0) with Kokoro's own G2P in place of
eSpeak NG. Files ported from Apache-2.0 projects keep that licence, say in their header what they were ported from,
and state that they were changed. THIRD_PARTY_LICENSES.md lists each file.

- `tf_kokoro_032.js`: new code written to kokoro-js 1.2.1's public type declarations (same class, methods, options
  and return types). No kokoro-js code copied.
- `tf_splitter.js`: kokoro-js 1.2.1 `TextSplitterStream` re-expressed, and checked against the original on 720 cases.
- `misaki_en.js`: hexgrad/misaki 0.8.1 `misaki/en.py` and `misaki/token.py` translated from Python to JavaScript. The
  part-of-speech tagger it calls is the spaCy port below, in place of spaCy itself.
- `kokoro_g2p_v2.js`: the English chunking path of hexgrad/kokoro `kokoro/pipeline.py` translated to JavaScript, joined
  with new tinyfused entry code.
- `num2words_en.js`, `fallback_en.js`: mlalma/MisakiSwift `EnglishNum2Word.swift` and `EnglishFallbackNetwork.swift`
  (as vendored in LoudReader, with its rule-based fallback patch) translated from Swift to JavaScript.
- `spacy_tok.js`, `spacy_tagger_v2.js`, `spacy_tagger_v3.js` (MIT upstream): spaCy's tokenizer and the
  `en_core_web_sm` tok2vec + tagger forward pass translated to JavaScript (v3 runs it on WebGPU).
- The Kokoro-82M forward pass runs on new tinyfused WebGPU kernels. Inputs or devices the kernels do not support go to
  `@huggingface/transformers` (a declared dependency), as kokoro-js does.
- Weights, lexicons and the optional G2P model are fetched at run time and not redistributed.
