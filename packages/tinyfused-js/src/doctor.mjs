// SPDX-License-Identifier: MIT
// doctor(): what this runtime offers tinyfused and what tinyfused would route here, and why not. Never throws for a
// missing GPU, a missing package or a bad setting: each is a field or an `errors` entry. Facts that tests (and
// callers) may want to substitute are options: `navigator`, `env`, `root`.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

import { CATEGORIES, DEFAULT_TARGETS, LOSSLESS_QUANT, QUANT_MODES, TESTED_UPSTREAM, envOptions, parseQuant, resolveDisable, selectTargets } from './core.mjs';
import { installedPackage, isInstalled } from './node.mjs';

export const DOCTOR_SCHEMA = 1;
/** Runtimes the upstream packages run on, besides the upstream packages themselves. */
const RUNTIME_PACKAGES = ['onnxruntime-web', 'onnxruntime-node', 'onnxruntime-common'];
const LIMITS = ['maxComputeWorkgroupStorageSize', 'maxStorageBufferBindingSize', 'maxBufferSize',
  'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxStorageBuffersPerShaderStage'];
const INFO = ['vendor', 'architecture', 'device', 'description'];
// A module with one function returning a v128.const: valid only where WASM SIMD128 is supported.
const SIMD_MODULE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1, 20, 0, 253, 12, ...new Array(16).fill(0), 11]);

const message = (e) => String((e && e.message) || e).slice(0, 300);
const read = (obj, key) => { try { return obj?.[key]; } catch { return undefined; } };

function runtime() {
  const g = globalThis;
  if (g.Deno?.version?.deno) return { name: 'deno', version: g.Deno.version.deno };
  if (g.Bun?.version) return { name: 'bun', version: g.Bun.version };
  if (g.process?.versions?.node) return { name: 'node', version: g.process.versions.node };
  if (typeof g.window === 'object' || typeof g.WorkerGlobalScope === 'function') return { name: 'browser', version: g.navigator?.userAgent ?? null };
  return { name: 'unknown', version: null };
}

/** WebGPU as this navigator exposes it. A real GPUAdapter's info / limits are prototype getters and `features` is
 *  set-like, so every field is read by name (spreading them gives {}). */
async function webgpu(nav) {
  const gpu = read(nav, 'gpu');
  if (!gpu || typeof gpu.requestAdapter !== 'function') return { available: false, reason: 'navigator.gpu is not available in this runtime' };
  let adapter;
  try { adapter = await gpu.requestAdapter(); } catch (e) { return { available: false, reason: `requestAdapter() failed: ${message(e)}` }; }
  if (!adapter) return { available: false, reason: 'requestAdapter() returned no adapter' };
  const info = read(adapter, 'info') ?? {};
  let features = [];
  try { features = [...(read(adapter, 'features') ?? [])].map(String).sort(); } catch { /* no feature list */ }
  const limits = read(adapter, 'limits') ?? {};
  return {
    available: true,
    adapter: { ...Object.fromEntries(INFO.map((k) => [k, read(info, k) ?? null])), is_fallback_adapter: read(adapter, 'isFallbackAdapter') ?? null },
    features,
    shader_f16: features.includes('shader-f16'),
    subgroups: features.includes('subgroups'),
    limits: Object.fromEntries(LIMITS.map((k) => [k, read(limits, k) ?? null])),
  };
}

function wasm() {
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') return { available: false, simd128: false, reason: 'WebAssembly is not available in this runtime' };
  try { return { available: true, simd128: WebAssembly.validate(SIMD_MODULE) }; } catch (e) { return { available: true, simd128: false, reason: message(e) }; }
}

function quant(option, env, errors) {
  const [setting, source] = option !== undefined ? [option, 'option'] : env.TINYFUSED_QUANT !== undefined ? [env.TINYFUSED_QUANT, 'TINYFUSED_QUANT'] : [null, 'default'];
  let mode = 'auto';
  try { mode = parseQuant(setting); } catch (e) { errors.push({ source: source === 'option' ? 'quant option' : 'TINYFUSED_QUANT', message: message(e) }); }
  const lossless = LOSSLESS_QUANT.includes(mode);
  return { mode, setting: setting ?? null, source, lossless, precision_changing: !lossless, modes: [...QUANT_MODES] };
}

function selection(options, env, errors) {
  const fromOptions = options.only !== undefined || options.exclude !== undefined;
  const filters = fromOptions ? { only: options.only, exclude: options.exclude } : envOptions(env);
  const label = fromOptions ? 'only / exclude options' : 'TINYFUSED_ONLY / TINYFUSED_EXCLUDE';
  try { return { selected: selectTargets(filters), label }; } catch (e) {
    errors.push({ source: label, message: message(e) });
    return { selected: Object.freeze({}), label };
  }
}

function disableState(env, errors) {
  const d = resolveDisable(env);
  if (d.invalid) errors.push({ source: 'TINYFUSED_DISABLE', message: message(d.error) });
  return { disabledAll: d.all, disabledTargets: new Set(d.targets), disableInvalid: d.invalid };
}

function ownVersion() {
  try { return JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version ?? null; } catch { return null; }
}

// Drop-ins that also have WASM kernels, for some models. The others need WebGPU.
const WASM_DROP_INS = new Set(['@tinyfused/transformers', '@tinyfused/parakeet']);

/** Whether a drop-in can accelerate, and what limits it. The first reason that a request would meet counts. */
function targetState(upstream, dropIn, ctx) {
  const reason = blocker(upstream, dropIn, ctx);
  if (reason) return { status: 'skipped', reason };
  if (ctx.webgpu.available) return { status: 'active', reason: '' };
  const why = `no WebGPU adapter (${ctx.webgpu.reason})`;
  if (ctx.wasm.simd128 && WASM_DROP_INS.has(dropIn)) return { status: 'active', reason: `${why}; only eligible WASM calls can accelerate` };
  return { status: 'skipped', reason: `${why}; calls fall back to the original` };
}

/** What keeps a drop-in from being used at all; '' when nothing does. */
function blocker(upstream, dropIn, ctx) {
  if (ctx.disableInvalid) return 'disabled: invalid TINYFUSED_DISABLE';
  if (ctx.disabledAll || ctx.disabledTargets.has(upstream)) return 'disabled: TINYFUSED_DISABLE';
  if (!Object.hasOwn(ctx.selected, upstream)) return `not selected by ${ctx.label}`;
  if (!ctx.upstream[upstream]) return `upstream library not installed: ${upstream}`;
  if (!isInstalled(dropIn, ctx.root)) return `drop-in not installed: ${dropIn}`;
  return '';
}

const vkey = (v) => String(v).split('+')[0].split(/[^0-9]+/).filter(Boolean).map(Number);
const vcmp = (a, b) => { const x = vkey(a), y = vkey(b); for (let i = 0; i < Math.max(x.length, y.length); i++) { const d = (x[i] ?? 0) - (y[i] ?? 0); if (d) return d; } return 0; };

/** Where each installed upstream sits in the tested version matrix (TESTED_UPSTREAM). */
export function compatibility(upstream) {
  return Object.entries(TESTED_UPSTREAM).map(([pkg, tested]) => {
    const sorted = [...tested].sort(vcmp), oldest = sorted[0], latest = sorted[sorted.length - 1];
    const installed = upstream[pkg] ?? null;
    const status = installed === null ? 'not-installed' : tested.some((v) => vcmp(v, installed) === 0) ? 'tested'
      : vcmp(installed, oldest) < 0 ? 'older-than-oldest' : vcmp(installed, latest) > 0 ? 'newer-than-latest' : 'untested';
    const message = status === 'tested' || status === 'not-installed' ? '' : `calls use the original ${pkg} (tinyfused is tested on ${tested.join(', ')})`;
    return { package: pkg, installed, oldest, stable: latest, latest, status, message };
  });
}

/** Each installed drop-in's own diagnostics() (loads it, and with it the upstream library): opt-in. */
async function engines(ctx, nav) {
  const out = {};
  for (const dropIn of Object.values(DEFAULT_TARGETS)) {
    const info = installedPackage(dropIn, ctx.root);
    if (!info) continue;
    try {
      if (!info.entry) throw new Error('no entry file for a Node ES module import');
      const m = await import(pathToFileURL(info.entry).href);
      out[dropIn] = typeof m.diagnostics === 'function' ? await m.diagnostics({ navigator: nav }) : { error: 'the drop-in exports no diagnostics()' };
    } catch (e) { out[dropIn] = { error: message(e) }; }
  }
  return out;
}

/**
 * The diagnostics report: runtime, WebGPU, WASM SIMD128, installed upstream and tinyfused packages, quant mode, and a
 * target per upstream package with its status ('active' | 'skipped') and the exact reason. `engines: true` also loads
 * each installed drop-in and merges its own diagnostics().
 */
export async function doctor(options = {}) {
  const errors = [];
  const env = options.env ?? globalThis.process?.env ?? {};
  const nav = Object.hasOwn(options, 'navigator') ? options.navigator : globalThis.navigator;
  const root = options.root ?? globalThis.process?.cwd?.() ?? '/';
  const version = (name) => { try { return installedPackage(name, root)?.version ?? null; } catch { return null; } };
  const gpu = await webgpu(nav);
  const upstream = Object.fromEntries([...Object.keys(DEFAULT_TARGETS), ...RUNTIME_PACKAGES].map((n) => [n, version(n)]));
  const packages = { tinyfused: ownVersion(), ...Object.fromEntries([...Object.values(DEFAULT_TARGETS), '@tinyfused/webgpu-core'].map((n) => [n, version(n)])) };
  const q = quant(options.quant, env, errors);
  const ctx = { ...selection(options, env, errors), ...disableState(env, errors), upstream, root, webgpu: gpu, wasm: wasm() };
  const targets = Object.entries(DEFAULT_TARGETS).map(([up, dropIn]) => {
    let state;
    try { state = targetState(up, dropIn, ctx); } catch (e) { state = { status: 'skipped', reason: `check failed: ${message(e)}` }; }
    return {
      id: up, kind: 'drop-in', drop_in: dropIn, ...state,
      activation: 'default', default_active: true,
      categories: Object.keys(CATEGORIES).filter((c) => CATEGORIES[c].includes(up)),
    };
  });
  return {
    schema: DOCTOR_SCHEMA, runtime: runtime(), webgpu: gpu, wasm: ctx.wasm, upstream, packages, quant: q, targets,
    engines: options.engines ? await engines(ctx, nav) : null, errors, compatibility: compatibility(upstream),
  };
}
