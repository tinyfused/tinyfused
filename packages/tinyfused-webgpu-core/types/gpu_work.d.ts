// SPDX-License-Identifier: MIT
/** Our GPU work failed: WebGPU refused a command, or a buffer is over the device's limit. */
export declare class GpuWorkError extends Error {}
/** The GPU work of one call. `read` and `valid` reject if anything submitted before them was refused. */
export interface GpuWork {
  /** Runs commands that submit, inside one error scope. */
  run<T>(commands: () => T): T;
  submit(encode: () => GPUCommandBuffer[]): void;
  read(buffer: GPUBuffer, offset?: number, size?: number): Promise<void>;
  valid(): Promise<void>;
}
export declare function gpuWork(device: GPUDevice): GpuWork;
/** createBindGroup() that throws the size, the limit and `name` for a storage buffer over the device's limit. */
export declare function bindGroup(device: GPUDevice, name: string, descriptor: GPUBindGroupDescriptor): GPUBindGroup;
/** Resolves when `device` is lost, or when a gpuWork() on it failed. */
export declare function deviceEnd(device: GPUDevice): Promise<GPUDeviceLostInfo | GpuWorkError>;
export { lostReason } from './runtime.js';
