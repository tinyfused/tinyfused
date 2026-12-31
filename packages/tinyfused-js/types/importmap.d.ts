// SPDX-License-Identifier: MIT
import type { TinyfusedOptions } from './index.js';

export interface ImportMap {
  imports: Record<string, string>;
  scopes: Record<string, Record<string, string>>;
}
export type PackageUrl = string | { url: string; scope?: string };
export interface ImportMapOptions extends TinyfusedOptions {
  packages?: Readonly<Record<string, PackageUrl>>;
  disabled?: boolean;
  env?: Readonly<Record<string, string | undefined>>;
  imports?: Readonly<Record<string, string>>;
  scopes?: Readonly<Record<string, Readonly<Record<string, string>>>>;
}
export declare function generateImportMap(options?: ImportMapOptions): ImportMap;
export declare function renderImportMap(map: ImportMap, options?: { indent?: number }): string;
export declare function packagesFromNodeModules(options?: TinyfusedOptions & { root?: string; base?: string }): Promise<Record<string, { url: string; scope: string }>>;
