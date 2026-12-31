// SPDX-License-Identifier: MIT
import type { TinyfusedOptions } from './index.js';

export interface WithTinyfusedOptions extends TinyfusedOptions {
  /** Add the Turbopack loader rule (default true). */
  turbopack?: boolean;
}
export declare const TURBOPACK_GLOB: string;
/** Wraps a Next.js config object or config function; every field you set is kept. */
export declare function withTinyfused<C extends object, A extends unknown[]>(nextConfig: (...args: A) => C | Promise<C>, options?: WithTinyfusedOptions): (...args: A) => Promise<C>;
export declare function withTinyfused<C extends object>(nextConfig: C, options?: WithTinyfusedOptions): C;
export default withTinyfused;
