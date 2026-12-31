// SPDX-License-Identifier: MIT
import type { Resolver, TinyfusedOptions } from './index.js';

/** The subset of Rollup's plugin context the hook uses. */
export interface ResolveContextLike {
  resolve(source: string, importer: string | undefined, options?: { skipSelf?: boolean; [key: string]: unknown }): Promise<ResolvedIdLike | null>;
}
export interface ResolvedIdLike { id: string; external?: boolean | 'absolute' | 'relative' }

export interface TinyfusedRollupPlugin {
  name: string;
  resolveId(this: ResolveContextLike, source: string, importer: string | undefined, options: { [key: string]: unknown }): Promise<ResolvedIdLike | null>;
  api: { resolver: Resolver };
}
export declare const PLUGIN_NAME: 'tinyfused';
export declare function rollupHooks(options?: TinyfusedOptions): Pick<TinyfusedRollupPlugin, 'resolveId'> & { resolver: Resolver };
export default function tinyfused(options?: TinyfusedOptions): TinyfusedRollupPlugin;
