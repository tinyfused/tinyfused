// SPDX-License-Identifier: MIT
import { loadSimdCore } from './webgpu_core/wasm/simd_core.mjs';
import { createDoclingGpu } from './v02_docling_gpu.js';
import { doclingReference, sampleToken } from './v02_doc_ocr_ref.js';

async function openDocling(config, tensors, { backend, ...options }) {
  if (backend === 'webgpu' || (backend === 'auto' &&
      (options.device || options.adapter || globalThis.navigator?.gpu))) {
    // An explicitly requested device must report device errors to its owner.
    if (backend === 'webgpu' || options.device || options.adapter) {
      return createDoclingGpu(config, tensors, options);
    }
    const adapter = await globalThis.navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (adapter) return createDoclingGpu(config, tensors, { adapter, ...options });
  }
  const wasm = await loadSimdCore({ forceScalar: options.forceScalar });
  return doclingReference(config, tensors, { wasm, ...options });
}

/**
 * Open Granite Docling using Hugging Face config and a map of named FP32 tensors.
 * Use normalized RGB tiles in NCHW order and token IDs from the matching Idefics3
 * processor, including all image placeholders. Supply a tokenizer to return text.
 */
export async function createDocOcr({ config, tensors, backend = 'auto', tokenizer, ...options }) {
  if (!['auto', 'webgpu', 'wasm'].includes(backend)) throw new TypeError(`Unknown OCR backend ${backend}`);
  const model = await openDocling(config, tensors, { backend, ...options });
  const capacity = options.maxSequence ?? config.text_config.max_position_embeddings;
  let busy = false, closed = false;
  function close() {
    if (busy) throw new Error('Generation is still active');
    closed = true;
    model.close?.();
  }
  return {
    path: model.path,
    async generate({ inputIds, pixelValues, maxNewTokens = 64, eosTokenIds = [config.eos_token_id], ...sample }) {
      if (closed) throw new Error('Document OCR is closed');
      if (busy) throw new Error('A generation is already active');
      if (!inputIds?.length || !Number.isSafeInteger(maxNewTokens) || maxNewTokens < 0 ||
          inputIds.length + Math.max(0, maxNewTokens - 1) > capacity) {
        throw new RangeError('Prompt and requested generation must fit the KV cache');
      }
      busy = true;
      try {
        const ids = [], eos = new Set(eosTokenIds);
        if (maxNewTokens) {
          let logits;
          if (pixelValues && model.prefillWithImages) {
            logits = await model.prefillWithImages(inputIds, pixelValues);
          } else {
            const image = pixelValues ? await model.encodeImages(pixelValues) : undefined;
            logits = await model.prefill(inputIds, image);
          }
          for (let i = 0; i < maxNewTokens; i++) {
            const id = sampleToken(logits, sample);
            if (id < 0) break;
            ids.push(id);
            if (eos.has(id) || i + 1 === maxNewTokens) break;
            logits = await model.step(id);
          }
        }
        const tokenIds = Int32Array.from(ids);
        return tokenizer ? { tokenIds, text: await tokenizer.decode(ids) } : { tokenIds };
      } finally {
        busy = false;
      }
    },
    close,
    dispose: close,
  };
}

async function openSurya({ backend = 'auto', ...options }) {
  if (!['auto', 'webgpu', 'wasm'].includes(backend)) throw new TypeError(`Unknown OCR backend ${backend}`);
  let { adapter } = options;
  if (backend === 'auto' && !options.device && !adapter) {
    adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  }
  if (backend === 'webgpu' || (backend === 'auto' && (adapter || options.device))) {
    return { gpu: await import('./v02_surya_gpu.js'), options: { ...options, adapter } };
  }
  return { wasm: await loadSimdCore({ forceScalar: options.forceScalar }), options };
}

/** Run Surya page-layout or text-line heatmap inference on normalized CHW pixels. */
export async function createSuryaDetector({ config, tensors, ...settings }) {
  const { gpu, wasm, options } = await openSurya(settings);
  if (gpu) return gpu.createSuryaDetectionGpu(config, tensors, options);
  const { suryaDetectionReference } = await import('./v02_doc_ocr_ref.js');
  const detect = suryaDetectionReference(config, tensors, { wasm });
  return { path: `wasm-${wasm.path}`, detect, close() {}, dispose() {} };
}

/** Open Surya rec2 line encoding and cached recognition on WebGPU or WASM. */
export async function createSuryaRecognizer({ config, tensors, ...settings }) {
  const { gpu, wasm, options } = await openSurya(settings);
  if (gpu) return gpu.createSuryaRecognitionGpu(config, tensors, options);
  const { suryaRecognitionReference } = await import('./v02_doc_ocr_ref.js');
  let model = suryaRecognitionReference(config, tensors, { ...options, wasm });
  function open() {
    if (!model) throw new Error('Surya recognizer is closed');
    return model;
  }
  return {
    path: model.path,
    encodeLine(pixels) { return open().encodeLine(pixels); },
    prefill(ids, context) { return open().prefill(ids, context); },
    step(id) { return open().step(id); },
    close() { model = null; },
    dispose() { model = null; },
  };
}
