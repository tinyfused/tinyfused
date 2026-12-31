// SPDX-License-Identifier: MIT
import type { TinyfusedOptions } from './index.js';
import type { TinyfusedRollupPlugin } from './rollup.js';

export interface TinyfusedVitePlugin extends TinyfusedRollupPlugin {
  enforce: 'pre';
  /** Adds a fresh tinyfused plugin to every web-worker build (config.worker.plugins, set in place, the user's kept). */
  config(this: unknown, config: { root?: string; worker?: { plugins?: unknown } }): void;
}
export default function tinyfused(options?: TinyfusedOptions): TinyfusedVitePlugin;
