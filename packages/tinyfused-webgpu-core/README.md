# @tinyfused/webgpu-core

Use this package to build WebGPU and WASM inference engines. To accelerate an existing app,
use the [JavaScript adapters](../tinyfused-js/README.md) instead.

- **WGSL generators** that return kernel specs: WGSL source, bindings, a uniform packer and a dispatch-grid function.
- **A single-submit runtime**: one command encoder and one `queue.submit()` per forward pass, a scratch arena,
  bind-group and pipeline caches, and fallback when the device is lost.
- **A WASM SIMD128 core** with a scalar fallback, for small kernels where a GPU submit costs more than the work.

It has zero runtime dependencies. It is ESM, MIT-licensed, and ships TypeScript declarations for every entrypoint.

## Entrypoints

Import model runners from `@tinyfused/webgpu-core/plan90` or `@tinyfused/webgpu-core/plan90/wasm`.
The main entry point loads only the shared building blocks.

| Import | Contents | Needs lib `dom` (TypeScript) |
|---|---|---|
| `@tinyfused/webgpu-core` | kernel generators, WebGPU runtime and WASM SIMD core | yes |
| `@tinyfused/webgpu-core/wgsl` | kernel generators, `*Params()` helpers, Q8_0 / Q4_0 packers, binary16 helpers | no |
| `@tinyfused/webgpu-core/runtime` | `CommandBatch`, `ScratchArena`, `BindGroupCache`, `PipelineCache`, `GpuContext`, `requestCoreDevice`, `watchDeviceLost` | yes |
| `@tinyfused/webgpu-core/wasm` | `createSimdCore` / `loadSimdCore`: `dot`, `gemv`, `conv1d`, `layernorm`, `fft` | no |
| `@tinyfused/webgpu-core/plan90` | WebGPU and WASM model runners | yes |
| `@tinyfused/webgpu-core/plan90/wasm` | WASM model runners and the `.tfw` weight loader | no |
| `@tinyfused/webgpu-core/reference` | CPU references for every kernel (f64 math), used by the tests | no |

## Kernels

Every generator takes `precision: 'f16' | 'f32'`. That is the storage type of the buffers. Accumulation is always in
f32.

| Generator | Variants |
|---|---|
| `gemmKernel` | Register-tiled `large` (64×64, 8×4 per thread) / `small` (32×32) tiles with a prefetched K slab. Scalar or vec4 (`aligned`, see `gemmAligned`) loads. Opt-in `subgroupMatrix` (see below). Batch on workgroup z. Epilogues `NONE`, `BIAS`, `BIAS_GELU` (exact erf), `BIAS_SILU`, `BIAS_RELU`, `BIAS_RESIDUAL_ADD` |
| `gemmQ8Kernel`, `gemmQ4Kernel` | Weight-only quantized GEMM (`gemmKernel({ weights: 'q8_0' \| 'q4_0' })`): C = A · Wᵀ with W [N, K] in the GEMV's Q8_0 / Q4_0 layout (`quantizeQ8_0` / `quantizeQ4_0`, group 32 along K, binary16 scales, K % 32 == 0). Weights are dequantized in registers into the shared B tile; tiles, `subgroupMatrix`, epilogues and batching as `gemmKernel` |
| `gemvKernel` | Weight formats `f32`, `f16`, `q8_0`, `q4_0`, dequantized in registers. Reduction through subgroups or a shared-memory tree |
| `flashAttnKernel` | FlashAttention-2 forward for head_dim 32, 48, 64, 80, 96 and 128. Causal (including KV-cache offset), key-padding mask, GQA / MQA. A fully masked row returns exactly 0. 64 query rows per workgroup, K / V tiles of at most 8 KiB, four keys per online-softmax step. `mask: false` builds a variant without the mask binding |
| `layerNormKernel`, `rmsNormKernel` | Optional fused residual (`h = x + resid`, also written out). Subgroup or tree reduction. `vec4` loads when D % 4 == 0 (`pickNormVec4`) |
| `ropeKernel` | In place. `half` (rotate_half) or `interleaved` pairs. 1D, or 2D (y / x halves) |
| `swigluKernel` | `split` (two buffers) or `concat` (`[M, 2F]`). `vec4` when F % 4 == 0 (`pickSwigluVec4`) |
| `winogradKernels` | 3×3 stride-1 conv as F(4×4, 3×3): input transform, 36 batched GEMMs, output transform. The GEMM takes `aligned` (when `winogradPlan(shape).aligned`) and `subgroupMatrix` |
| `depthwiseConvKernel`, `patchEmbedKernel`, `resizeKernel` | Depthwise K×K with stride, opt-in `tiled` shared-halo path (`pickDepthwiseTiled`). ViT patch projection as an implicit GEMM (`pickPatchEmbedTile`; `direct` for tiny images) with position embedding. Nearest / bilinear / bilinear align-corners |
| `imagePreprocessKernel` | Fused image ingestion: `texture_2d<f32>` (from `copyExternalImageToTexture` / `writeTexture`) → half-pixel bilinear resize (no antialias) → `(rgb · valueScale − mean) / std`, optional BGR → NCHW `[3, outH, outW]`. The source extent comes from `textureDimensions`; no JS pixel loop, a 4-byte texel upload. 3.2–5.2× GPU vs resize of pre-normalized planes, plus the 1.3–3.1 ms JS loop it removes |
| `fusedResidualNormKernel` | `h = (x + bias) + resid`, `y = LayerNorm / RMSNorm(h) · gamma (+ beta)`, optional `hOut`, one dispatch. Rows up to `maxD` (default 1024) in registers, wider rows streamed. LayerNorm statistics in coordinates shifted by the row's first element (a 2^24 DC offset still centres). vec4 bindings (`vectorized`, default) or any D. Bind group compatible with `layerNormKernel({ residual })`. 1.0–1.8× vs the vec4 `normKernel` |
| `fusedQkvRopeKernel` | Packed QKV → rotated Q `[B, Hq, S, D]` + K / V scattered into the caches at `posOffset`. 1D / 2D RoPE, `half` / `interleaved`, positions from a buffer, partial rotary, any D (odd D bounded). 3.1–3.9× vs split + RoPE + scatter (3 dispatches) |

The `pick*` helpers return the variant that measured fastest for a shape on Apple M3 Pro (Chrome 158). The defaults
stay the portable kernels, so every option is opt-in.

### Subgroup matrices

`gemmKernel`, `patchEmbedKernel` and `winogradKernels` take `subgroupMatrix: true`. That variant runs the multiply
on 8×8×8 f32 subgroup matrices and needs Chrome's `chromium-experimental-subgroup-matrix` feature. Check for it with
`hasSubgroupMatrixF32(adapter)` and request it with `requestCoreDevice(adapter, { subgroupMatrix: true })`. Operands
stay in their storage type and are converted to f32 in shared memory: the f16 × f16 configuration accumulates in
f16, which would break the f32-accumulation contract. On M3 Pro it ran f32 GEMMs 1.4-1.8× faster than the
portable kernel, and f16 GEMMs 1.2-1.3×.

### Winograd with f16 storage

With `precision: 'f16'`, `winogradKernels` reads and writes x and y in f16. The intermediates U, V and M stay in
f32 by default. The two Aᵀ passes amplify any rounding of the intermediates by up to 8 × 8. Measured with f16
intermediates, the error is 1–1.5 % of max|y| at 16 to 64 channels, against about 0.03 % with f32 intermediates.
`intermediate: 'f16'` halves the intermediate memory traffic, so use it only where that error is acceptable.

## Runtime contract

```js
import { GpuContext, gemmKernel, gemmParams } from '@tinyfused/webgpu-core';

const ctx = new GpuContext(device, { status });       // status turns into the fallback in place on device.lost
const spec = gemmKernel({ precision: 'f16', epilogue: 'BIAS_GELU' });
const pipeline = await ctx.pipelines.get(spec);       // compiled once; WGSL errors are thrown with line:col
const batch = ctx.batch();                            // throws DeviceLostError after a loss; resets the arena
try {
  const out = ctx.arena.alloc(M * N * 2);             // 256-byte aligned slice of one persistent buffer
  const group = ctx.bindGroups.get('gemm', 0, out.generation, () => device.createBindGroup(/* … */));
  batch.dispatch(pipeline, group, spec.dispatch(gemmParams({ M, N, K })));
  batch.submit();                                     // the forward's only queue.submit()
} finally {
  batch.discard();                                    // no-op after submit(); releases the context after a failure
}
```

- **One forward at a time per context.** `batch()` resets the arena, so it throws while the previous batch is neither
  submitted nor discarded. Two async forwards that interleave on one context would otherwise get the same slices.
  Queue concurrent forwards on one promise chain per context, or give each its own context.

- `ScratchArena` grows to the high-water mark. Later forwards with the same allocation sequence create no buffers and
  get the same offsets. `generation` changes whenever the buffer or the slice layout changes, so key cached bind groups
  on it.
- `CommandBatch.copy` closes the open compute pass. It refuses a copy within one buffer, which WebGPU forbids. Two
  arena slices usually share a buffer.
- On `device.lost`, `GpuContext` drops its pipelines and bind groups and destroys the arena. From then on every
  `batch()`, every `ctx.arena.alloc()` and every op on a batch that was open when the device was lost throws
  `DeviceLostError`. The same happens when WebGPU refuses a `gpuWork()` call of any engine on the device; the error
  then names the refusal. To recover, create a new device and a new `GpuContext`.
