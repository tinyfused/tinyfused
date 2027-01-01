# @tinyfused/transformers

Use WebGPU kernels for supported [Transformers.js](https://github.com/huggingface/transformers.js) pipeline calls. Transformers.js handles other models and options.

```sh
npm install --save-exact @tinyfused/transformers @huggingface/transformers@4.4.0
```

In a browser with WebGPU, change the pipeline import. The MiniLM example below needs an adapter with `shader-f16`, even with FP32 weights.

```js
import { pipeline } from '@tinyfused/transformers';

const embed = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
  device: 'webgpu', dtype: 'fp32',
});
try {
  const before = { ...embed.tinyfused?.calls };
  const vectors = await embed(['A short query.', 'Another text.'], {
    pooling: 'mean', normalize: true,
  });
  const status = embed.tinyfused;
  console.log(vectors.dims, before, status?.calls);
  console.log(status?.fallbacks, status?.reason);
} finally {
  await embed.dispose();
}
```

Look for `[2, 384]` and an increase in `calls.accelerated`. A call without mean pooling or normalization increases `calls.original` on this wrapper. Check `fallbacks` for the first 50 reasons. With the optional short-text CPU path, check `calls.cpu` too. The pipeline can still show `accelerated: true` when a particular input uses the original.

On the accelerated MiniLM pipeline, `embed.model` is the model ID. Use the original SDK if you call the underlying model object directly.

To keep your imports as they are, use the build plugins of [`tinyfused`](../../packages/tinyfused-js/README.md).

## Speed

Speedup is the median of 8–24 paired ratios after three warm-up calls. It can differ
from the ratio of the two median times. Timings exclude model loading.

Transformers.js 4.3.2 against this package, both on WebGPU in FP32, Apple M3 Pro, Chrome 159
(TinyFused 0.1.0).

| Call | Original | TinyFused | Speedup |
|---|---:|---:|---:|
| Whisper tiny.en, 11 s of speech | 406.9 ms | 47.3 ms | 8.6 |
| all-MiniLM-L6-v2, 1 text | 5.26 ms | 1.89 ms | 2.8 |
| all-MiniLM-L6-v2, 32 texts | 21.8 ms | 7.70 ms | 2.8 |
| ms-marco-MiniLM-L6-v2, 20 pairs | 11.9 ms | 6.38 ms | 1.9 |

The first call includes shader compilation and can take longer.

## Without a GPU

Omit `device` in browsers without WebGPU. Transformers.js rejects `device: 'webgpu'` there.
Most calls run in Transformers.js by default. It was faster in most CPU tests.

- **Silero VAD in a browser** is accelerated by default, 1.3 to 1.7 times as fast with equal probabilities.
- `tinyfused: { accelerate: true }` asks for the WASM kernels of MiniLM, DINOv2 Small, T5-small, MarianMT, BART and
  Florence-2 in FP32. Measure first: on an ordinary page MiniLM with 8 or more texts gained 20 %, and other tested workloads were slower.

## Supported models

Pass `device: 'webgpu'`. Set `dtype: 'fp32'` for the FP32 MiniLM path shown above.
When you omit `dtype`, supported text encoders can load FP16 weights.
For the following two models, specify the precision explicitly.
`onnx-community/bge-reranker-v2-m3-ONNX` needs `dtype: 'fp16'`, and `onnx-community/grounding-dino-tiny-ONNX` needs an
explicit `dtype: 'fp32'`.

| Task | Models |
|---|---|
| Text embeddings | `Xenova/all-MiniLM-L6-v2`, `onnx-community/all-MiniLM-L6-v2-ONNX`, `Xenova/bge-small-en-v1.5`, `Xenova/bge-base-en-v1.5`, `Xenova/multilingual-e5-small`, `Xenova/paraphrase-multilingual-MiniLM-L12-v2`, `Supabase/gte-small`, `Xenova/all-mpnet-base-v2`, `nomic-ai/nomic-embed-text-v1.5`, `Snowflake/snowflake-arctic-embed-m-v2.0` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2`, `Xenova/ms-marco-MiniLM-L-6-v2`, `mixedbread-ai/mxbai-rerank-xsmall-v1`, `onnx-community/bge-reranker-v2-m3-ONNX` |
| Speech recognition | Whisper `tiny`, `tiny.en`, `base`, `base.en` and `small` from `Xenova` (the first four also from `onnx-community`), `onnx-community/moonshine-base-ONNX`, `onnx-community/moonshine-tiny-ONNX` (arrays of clips) |
| Image features | `Xenova/dinov2-small`, `Xenova/dinov2-base`, `Xenova/clip-vit-base-patch32`, `Xenova/clip-vit-base-patch16`, `Xenova/clip-vit-large-patch14`, `Xenova/siglip-base-patch16-224`, `Xenova/siglip-base-patch16-384` |
| Depth, segmentation, background | `onnx-community/depth-anything-v2-small`, `onnx-community/depth-anything-v2-base`, `Xenova/slimsam-77-uniform`, `briaai/RMBG-1.4` |
| Captions | `onnx-community/Florence-2-base-ft` |
| Speaker, voice activity | `onnx-community/wespeaker-voxceleb-resnet34-LM`, `onnx-community/silero-vad` |
| Text to text (only with `tinyfused: { accelerate: true }`, because no gain was measured) | `Xenova/opus-mt-en-de`, `Xenova/t5-small`, `Xenova/bart-large-mnli` |
| Detection (only with `tinyfused: { accelerate: true }`, because the original is as fast) | `onnx-community/grounding-dino-tiny-ONNX` |
| Audio labels (only with `tinyfused: { accelerate: true }`) | `Xenova/clap-htsat-unfused` |

Some models need the WebGPU feature `shader-f16` or `subgroups`. Unsupported call options, such as beam search or Whisper
timestamps, go to the original call by call. [DETAILS.md](DETAILS.md) lists the options, the comparisons with the
original and the limits per model. `await diagnostics()` lists what your browser can use.

`Xenova/bge-m3` and `Snowflake/snowflake-arctic-embed-l-v2.0` in FP16 run on the original, because the answers of the
kernels differed from it by more than the limit of 1 %. [DETAILS.md](DETAILS.md) has the numbers.

RMBG-1.4 is licensed for non-commercial use. Check the licence of every model that you use.

## Control and errors

- `tinyfused: { accelerate: false }` in the model or pipeline options runs the original.
- `.tinyfused` on the model or pipeline holds `accelerated`, `reason`, the `calls` counters and `fallbacks`.
- Tested with Transformers.js 4.3.2 and 4.4.0. With another version the original runs and `reason` says so. Pin the
  version, so that an update of Transformers.js does not switch the acceleration off.

This ESM package requires Node.js 24+ for Node tools. Node supports both `import` and `require(esm)`.

### Errors after the accelerated path started

If an accelerated call fails, the original repeats it and `.tinyfused.fallbacks` names the error. With
`tinyfused: { strictErrors: true }` the call rejects instead. [More about errors](DETAILS.md#errors-after-the-accelerated-path-started).

## Licence

MIT, see `LICENSE`. Transformers.js is Apache-2.0 and stays your own dependency. Model weights are downloaded from their
repositories under their own licences. `ATTRIBUTION.md` names the sources.
