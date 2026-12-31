// SPDX-License-Identifier: MIT
import type { TinyfusedOptions } from './index.js';

/** The subset of esbuild's PluginBuild the plugin uses. */
export interface PluginBuildLike {
  onResolve(options: { filter: RegExp; namespace?: string }, callback: (args: OnResolveArgsLike) => Promise<OnResolveResultLike | undefined> | OnResolveResultLike | undefined): void;
  resolve(path: string, options: { kind?: any; resolveDir?: string; importer?: string; namespace?: string; pluginData?: any; with?: Record<string, string> }): Promise<{ errors: readonly unknown[]; path: string; namespace: string; external: boolean; sideEffects: boolean; suffix: string }>;
}
export interface OnResolveArgsLike { path: string; importer: string; namespace: string; resolveDir: string; kind: any; pluginData: any; with?: Record<string, string> }
export interface OnResolveResultLike { path?: string; namespace?: string; external?: boolean; sideEffects?: boolean; suffix?: string }
export interface TinyfusedEsbuildPlugin { name: string; setup(build: PluginBuildLike): void }
export default function tinyfused(options?: TinyfusedOptions): TinyfusedEsbuildPlugin;
