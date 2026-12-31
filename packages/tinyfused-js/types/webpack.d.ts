// SPDX-License-Identifier: MIT
import type { Resolver, ResolverOptions } from './index.js';

/** The subset of a webpack 5 / Rspack Compiler the plugin uses. */
export interface CompilerLike {
  context?: string;
  options?: { context?: string };
  hooks: { normalModuleFactory: { tap(name: string, fn: (factory: any) => void): void } };
}
export declare class TinyfusedWebpackPlugin {
  constructor(options?: ResolverOptions);
  readonly options: ResolverOptions;
  readonly resolver: Resolver;
  apply(compiler: CompilerLike): void;
}
export default function tinyfused(options?: ResolverOptions): TinyfusedWebpackPlugin;
