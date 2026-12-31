// SPDX-License-Identifier: MIT
// Next.js: `export default withTinyfused(nextConfig)` in next.config.mjs.
// Both bundlers get one loader (next_loader.cjs) that rewrites the upstream specifiers in modules whose source
// mentions them, skipping every file inside @tinyfused/*:
//  - Turbopack (Next 16 default): its resolveAlias cannot see the importer, so an alias would make the drop-in import
//    itself; the loader rule is the loop-free route.
//  - webpack (`--webpack`): a `pre` rule, plus the issuer-aware webpack plugin. The rewrite must happen in the source
//    because Next externalizes @huggingface/transformers on the server (its server-external-packages list) and
//    webpack decides externals from the request as written, before any resolver hook.
// The drop-in is then bundled (it is not on Next's external list) and its own import of the upstream stays external.
// The user's own webpack function and Turbopack rules are kept.
import { fileURLToPath } from 'node:url';

import { isDisabled, selectTargets } from './core.mjs';
import { TinyfusedWebpackPlugin } from './webpack.mjs';

export const TURBOPACK_GLOB = '*.{js,jsx,mjs,cjs,ts,tsx,mts,cts}';
const LOADER = fileURLToPath(new URL('./next_loader.cjs', import.meta.url));

const escape = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');

export function withTinyfused(nextConfig = {}, options = {}) {
  const { turbopack: turbo = true, ...resolverOptions } = options;
  const targets = selectTargets(resolverOptions);         // validates only / exclude now, at config time
  const upstream = Object.keys(targets);
  // `state` (the kill-switch when the config is loaded, i.e. at build / dev-server start) makes the loader options,
  // and so Turbopack's and webpack's cache keys for every rewritten module, differ between routing states.
  const loaderOptions = { only: resolverOptions.only ?? null, exclude: resolverOptions.exclude ?? null, targets: resolverOptions.targets ?? null, state: isDisabled() ? 'off' : 'on' };
  const wrap = (config) => {
    const userWebpack = config.webpack;
    const out = {
      ...config,
      webpack(webpackConfig, context) {
        const result = typeof userWebpack === 'function' ? userWebpack(webpackConfig, context) : webpackConfig;
        result.plugins = [...(result.plugins ?? []), new TinyfusedWebpackPlugin(resolverOptions)];
        if (upstream.length) {
          result.module = { ...(result.module ?? {}) };
          result.module.rules = [...(result.module.rules ?? []), { test: /\.[cm]?[jt]sx?$/, enforce: 'pre', use: [{ loader: LOADER, options: loaderOptions }] }];
        }
        return result;
      },
    };
    if (turbo && upstream.length) {
      const rules = { ...(config.turbopack?.rules ?? {}) };
      if (Object.hasOwn(rules, TURBOPACK_GLOB)) {
        console.warn(`tinyfused/next: turbopack.rules['${TURBOPACK_GLOB}'] is already set; Turbopack builds stay stock`);
      } else {
        rules[TURBOPACK_GLOB] = {
          condition: { content: new RegExp(upstream.map(escape).join('|')) },
          loaders: [{ loader: LOADER, options: loaderOptions }],
        };
      }
      out.turbopack = { ...(config.turbopack ?? {}), rules };
    }
    return out;
  };
  if (typeof nextConfig === 'function') return async (...args) => wrap(await nextConfig(...args));
  return wrap(nextConfig);
}

export default withTinyfused;
