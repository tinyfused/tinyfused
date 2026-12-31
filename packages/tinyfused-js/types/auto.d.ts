// SPDX-License-Identifier: MIT
import type { TinyfusedOptions } from './index.js';

export interface Installation {
  runtime: 'node' | 'bun';
  mode: 'registerHooks' | 'register' | 'Bun.plugin';
  targets: Readonly<Record<string, string>>;
  deregister?: () => void;
}
/** TINYFUSED_ONLY / TINYFUSED_EXCLUDE as options. */
export declare function envOptions(env?: Readonly<Record<string, string | undefined>>): TinyfusedOptions;
export declare function install(options?: TinyfusedOptions): Installation;
/** The installation made when tinyfused/auto was imported. */
export declare const installed: Installation;
