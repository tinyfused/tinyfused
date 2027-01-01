# tinyfused (npm)

Keep your existing model imports. Install `tinyfused` alongside your library and its adapter, then
add one line to your build configuration or start Node.js with the loader.

For a Transformers.js app on Node.js 24 or later, install the loader and the adapter.

```sh
npm install --save-exact tinyfused @tinyfused/transformers @huggingface/transformers@4.4.0
node --import tinyfused/auto app.mjs
```

On CPU, MiniLM uses the original library unless you [request WASM](../../docs/getting-started.md#wasm-in-node) when creating the pipeline. The loader only changes where imports resolve.

| Upstream | Drop-in |
|---|---|
| `@huggingface/transformers` | `@tinyfused/transformers` |
| `kokoro-js` | `@tinyfused/kokoro` |
| `parakeet.js` | `@tinyfused/parakeet` |
| `@mintplex-labs/piper-tts-web` | `@tinyfused/piper-tts-web` |

Zero runtime dependencies, ESM, MIT, TypeScript declarations for every entrypoint.

## Setup

| Environment | One line |
|---|---|
| Vite (React, Vue, SvelteKit, Astro, Nuxt, Vitest, Tauri) | `plugins: [tinyfused()]` with `import tinyfused from 'tinyfused/vite'` |
| Rollup | `plugins: [tinyfused()]` with `import tinyfused from 'tinyfused/rollup'` |
| esbuild (Wrangler, Electron, tsup) | `plugins: [tinyfused()]` with `import tinyfused from 'tinyfused/esbuild'` |
| webpack 5 / Rspack | `plugins: [tinyfused()]` with `import tinyfused from 'tinyfused/webpack'` |
| Next.js (webpack and Turbopack) | `export default withTinyfused(nextConfig)` with `import { withTinyfused } from 'tinyfused/next'` |
| Node.js 20.6+ | `node --import tinyfused/auto app.js` |
| Bun | `preload = ["tinyfused/auto"]` in `bunfig.toml`, or `bun --preload tinyfused/auto app.js` |
| Plain HTML | `generateImportMap()` from `tinyfused/importmap` |

Options (every adapter): `tinyfused({ only: ['embeddings', 'asr'], exclude: ['kokoro-js'] })`. Entries are
categories (`embeddings`, `rerank`, `asr`, `tts`, `audio`, `vision`, `ocr`, `nlp`), upstream package names or drop-in
names. A whole package is routed or not, so `only: ['tts']` keeps `@huggingface/transformers` stock. An unknown entry
throws. `tinyfused/auto` reads the same lists from `TINYFUSED_ONLY` and `TINYFUSED_EXCLUDE` (comma-separated).

## Guarantees

- **No self-import loop.** A module inside `@tinyfused/*` always gets the genuine upstream. The owner of a file is read
  from its path inside `node_modules` (npm, Yarn, Bun, pnpm's `.pnpm/` store) and otherwise from the nearest named
  `package.json` after following symlinks, so a workspace checkout linked into `node_modules` counts as the drop-in and
  your own directories do not.
- **Fail-closed.** An upstream is routed only when its drop-in resolves from the importing module; otherwise it
  resolves stock, with no error. Each host decides with its own resolver (Node, Bun, webpack, Rollup, Vite, esbuild),
  so a partial install, a broken publish (a `.d.ts` without its `.js`) or an entry only for other conditions stays
  stock too. The Next.js loader additionally requires the drop-in's Node ESM entry (`node`, `import`, `default`;
  never `types`) to exist, because a loader cannot know which conditions the importing compile uses.
- **Kill-switch.** `TINYFUSED_DISABLE=1` (or `true`, `yes`, `on`) routes everything stock. Bundler hooks read it on
  every resolution; webpack and Next.js add it to their cache keys so a warm cache never replays the other state.

## Per-environment notes

- **Node.js.** On Node 22.15+ and 23.5+ the hooks run in-thread (`module.registerHooks`), so changes to
  `TINYFUSED_DISABLE` at run time apply to later imports. On older Node the hooks run off-thread (`module.register`)
  and read the environment as it was at startup. `require()` is covered too.
- **Load it first.** ES modules resolve their whole static graph before running, so `import 'tinyfused/auto'` at the
  top of `app.js` only affects later dynamic `import()`; use `--import` or a preload.
- **Bun** does not report bare `node_modules` specifiers to runtime `onResolve`, so the Bun path rewrites the
  specifiers in your own modules (files outside `node_modules`) at load time. Third-party packages keep the upstream.
- **Source rewrite (Bun, Next.js).** Only real module specifiers are rewritten: `from '…'`, `import '…'`,
  `import('…')` and `require('…')`, with comments such as webpack magic comments allowed in between. Text inside
  strings, comments, template literals and regex literals is left alone, and so is a template-literal specifier.
- **Next.js.** Turbopack's `resolveAlias` cannot see the importer, so an alias would make the drop-in import itself.
  Both bundlers instead get a loader that rewrites the specifier in source, skipping `@tinyfused/*`. The rewrite has to
  happen in source because Next externalizes `@huggingface/transformers` on the server and webpack decides externals
  from the request as written. If you set a Turbopack rule for the same glob, Turbopack stays stock and a warning says so.
- **webpack externals** match the request as written. If you list the upstream in `externals` yourself, list the
  drop-in as well.
- **Import maps** cannot see the importer either. `generateImportMap({ packages })` maps the upstream to the drop-in and
  adds a `scopes` entry under the drop-in's URL that maps the upstream back to the genuine one.
  `packagesFromNodeModules({ root, base })` builds `packages` from an installed `node_modules`.

## Diagnose

Run `npx tinyfused doctor` in your app directory. For each installed adapter it reports
`active` or `skipped` with the reason. Check your model's call counters to confirm acceleration.

- `--engines` loads each installed adapter and runs its diagnostics.
- `--json` prints machine-readable results. You can also call `doctor(options)` from `tinyfused`.
- The report lists library versions, WebGPU features and limits, WASM SIMD128 and quantization.
  The default is `auto`. Modes `q8`, `bf12` and `q4` change precision.
- A missing adapter or invalid setting appears in the report. The command still exits with status 0.

On Linux, if Kokoro and Transformers.js 4 report a missing ONNX Runtime symbol version,
[run them in separate Node processes](../../docs/from-source.md#kokoro-and-transformersjs-on-linux).
