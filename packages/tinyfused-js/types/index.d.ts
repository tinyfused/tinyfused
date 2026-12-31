// SPDX-License-Identifier: MIT
/** Upstream npm package -> its tinyfused drop-in. */
export declare const DEFAULT_TARGETS: Readonly<{
  '@huggingface/transformers': '@tinyfused/transformers';
  'kokoro-js': '@tinyfused/kokoro';
  'parakeet.js': '@tinyfused/parakeet';
  '@mintplex-labs/piper-tts-web': '@tinyfused/piper-tts-web';
}>;
export type UpstreamPackage = keyof typeof DEFAULT_TARGETS;
export type DropInPackage = (typeof DEFAULT_TARGETS)[UpstreamPackage];

export type Category = 'embeddings' | 'rerank' | 'asr' | 'tts' | 'audio' | 'vision' | 'ocr' | 'nlp';
/** Category alias -> the upstream packages it selects. */
export declare const CATEGORIES: Readonly<Record<Category, readonly UpstreamPackage[]>>;
export declare const TINYFUSED_SCOPE: '@tinyfused/';

/** A filter entry: a category, an upstream package, a drop-in package, or (with custom targets) any of their names. */
export type FilterEntry = Category | UpstreamPackage | DropInPackage | (string & {});

export interface TinyfusedOptions {
  /** Keep only the packages these entries name. */
  only?: FilterEntry | readonly FilterEntry[];
  /** Then drop the packages these entries name. */
  exclude?: FilterEntry | readonly FilterEntry[];
  /** Replace the upstream -> drop-in table (default DEFAULT_TARGETS). */
  targets?: Readonly<Record<string, string>>;
}

export interface ResolverOptions extends TinyfusedOptions {
  /** Directory availability is checked from when there is no importer (default process.cwd()). */
  root?: string;
  /** Environment read for TINYFUSED_DISABLE on every decision (default process.env, live). */
  env?: Readonly<Record<string, string | undefined>>;
}

export interface Resolver {
  readonly targets: Readonly<Record<string, string>>;
  readonly upstream: readonly string[];
  /** Matches exactly the selected upstream specifiers. */
  readonly filter: RegExp;
  readonly root: string;
  match(specifier: string): string | null;
  isDisabled(): boolean;
  isSelfImport(importer: string | null | undefined): boolean;
  isAvailable(target: string, fromDir?: string): boolean;
  /** The drop-in to load instead of `specifier`, or null to leave it alone. */
  resolve(specifier: string, importer?: string | null): string | null;
}

export declare function createResolver(options?: ResolverOptions): Resolver;
/** TINYFUSED_DISABLE is 1 / true / yes / on (case-insensitive). */
export declare function isDisabled(env?: Readonly<Record<string, string | undefined>>): boolean;
export declare function selectTargets(options?: TinyfusedOptions): Readonly<Record<string, string>>;
export declare function isTinyfusedImporter(importer: string | null | undefined): boolean;
/** The conditions isInstalled() uses by default: a Node ES module import (`types` is never a runtime entry). */
export declare const NODE_IMPORT_CONDITIONS: readonly string[];
/** Whether `target`'s main entry, as a host with `conditions` picks it (first matching key in object order), is an
 *  existing file in the nearest node_modules from `fromDir`. The fallback for hosts with no resolver of their own. */
export declare function isInstalled(target: string, fromDir: string, conditions?: readonly string[]): boolean;
export declare function clearCaches(): void;

/** TINYFUSED_QUANT values; 'auto' (default) and 'fp16' are lossless, 'q8' / 'bf12' / 'q4' are opt-in and change precision. */
export type QuantMode = 'auto' | 'fp16' | 'q8' | 'bf12' | 'q4';
/** Unset or empty -> 'auto'; case and surrounding space are ignored; any other value throws a TypeError. */
export declare function parseQuant(value?: string | null): QuantMode;

export interface DoctorOptions {
  /** Where navigator.gpu is read (default globalThis.navigator; null = none). */
  navigator?: { readonly gpu?: unknown } | null;
  /** Environment for TINYFUSED_DISABLE / _ONLY / _EXCLUDE / _QUANT (default process.env). */
  env?: Readonly<Record<string, string | undefined>>;
  /** Directory packages are resolved from (default process.cwd()). */
  root?: string;
  /** Quant mode; overrides TINYFUSED_QUANT. */
  quant?: string;
  only?: FilterEntry | readonly FilterEntry[];
  exclude?: FilterEntry | readonly FilterEntry[];
  /** Also load each installed drop-in and include its own diagnostics(). */
  engines?: boolean;
}
export type DoctorWebGPU =
  | { available: false; reason: string }
  | {
    available: true;
    adapter: { vendor: string | null; architecture: string | null; device: string | null; description: string | null; is_fallback_adapter: boolean | null };
    features: string[];
    shader_f16: boolean;
    subgroups: boolean;
    limits: Record<string, number | null>;
  };
export interface DoctorTarget {
  id: string;
  kind: 'drop-in';
  drop_in: string;
  status: 'active' | 'skipped';
  /** '' when active; otherwise the first reason it would not accelerate. */
  reason: string;
  activation: 'default';
  default_active: true;
  categories: string[];
}
export interface DoctorReport {
  schema: 1;
  runtime: { name: 'node' | 'bun' | 'deno' | 'browser' | 'unknown'; version: string | null };
  webgpu: DoctorWebGPU;
  wasm: { available: boolean; simd128: boolean; reason?: string };
  upstream: Record<string, string | null>;
  packages: Record<string, string | null>;
  quant: { mode: QuantMode; setting: string | null; source: 'option' | 'TINYFUSED_QUANT' | 'default'; lossless: boolean; precision_changing: boolean; modes: QuantMode[] };
  targets: DoctorTarget[];
  /** Per installed drop-in: its diagnostics() result, or why it could not be read. null unless `engines: true`. */
  engines: Record<string, unknown> | null;
  errors: { source: string; message: string }[];
}
/** Diagnose this runtime for tinyfused; never throws when WebGPU, a package or a setting is missing or invalid. */
export declare function doctor(options?: DoctorOptions): Promise<DoctorReport>;
