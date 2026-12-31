// SPDX-License-Identifier: MIT
import type { InferenceSession } from 'onnxruntime-web';
export * from 'onnxruntime-web';
export interface SessionStatus {
  readonly webgpu: number;
  readonly wasm: number;
  readonly original: number;
  readonly released: boolean;
}
/** Successful kernel calls and calls routed to ORT for this session. A call also counts
 * as a kernel call if ORT ran a graph that TinyFused had changed.
 * Undefined when no plan attached, including several ORT threads, unavailable
 * relaxed SIMD or failed model compilation. */
export function status(session: InferenceSession): SessionStatus | undefined;
/** Reports a permanent setup or GPU refusal, a live disable or version change,
 * or the latest admitted call's delegation reason. A successful kernel call
 * clears a previous per-call refusal. After kernel execution starts, failure
 * rejects that call. A GPU refusal routes subsequent calls to the original.
 *
 * Set TINYFUSED_DISABLE on globalThis or process.env to 1, true, yes, on,
 * or a comma-separated list containing onnxruntime-web or its TinyFused
 * package name. Creation while disabled keeps the original session.
 * The root entry supports registered profiles on ORT Web 1.22.0 and 1.31.1.
 * The dedicated WebGPU entry requires 1.31.1. */
export function reason(session: InferenceSession): string | undefined;
declare const runtime: typeof import('onnxruntime-web');
export default runtime;
