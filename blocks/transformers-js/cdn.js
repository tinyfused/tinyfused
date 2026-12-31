// SPDX-License-Identifier: MIT
// tinyfused (MIT): third-party CDN code is opt-in. Two optional paths can assemble or load code from jsDelivr: the
// SlimSAM ORT decoder (slimsam.js createDecoder, unused by tf_sam.js, which runs its own WGSL decoder) and wabt for a CPU
// embedder module that is not pre-assembled (embedder_wasm_v3.js; the shipped configurations are baked). By default
// they refuse before any request and throw CdnDisabled, which their callers turn into the original / GPU path with a
// reason. Allow them with globalThis.TINYFUSED_ALLOW_CDN = true (browser) or TINYFUSED_ALLOW_CDN=1 (Node), or pass a
// URL you host.

const CDN_HOSTS = /(^|\.)(jsdelivr\.net|unpkg\.com|esm\.sh|skypack\.dev|cdnjs\.cloudflare\.com)$/;

export class CdnDisabled extends Error {
  constructor(what, url) {
    super(`${what}: loading ${url} from a third-party CDN is disabled (set globalThis.TINYFUSED_ALLOW_CDN = true, or TINYFUSED_ALLOW_CDN=1 in Node, to allow it, or pass a URL you host)`);
    this.name = 'CdnDisabled';
    this.code = 'cdn-disabled';
  }
}

export function cdnAllowed() {
  if (globalThis.TINYFUSED_ALLOW_CDN === true) return true;
  try { return typeof process !== 'undefined' && process.env != null && process.env.TINYFUSED_ALLOW_CDN === '1'; } catch (_) { return false; }
}

export function isThirdPartyCdn(url) {
  try { return CDN_HOSTS.test(new URL(String(url)).hostname); } catch (_) { return false; }
}

// Throws CdnDisabled, before any request, for a third-party CDN URL unless CDN loading is allowed.
export function assertCdnAllowed(url, what) {
  if (isThirdPartyCdn(url) && !cdnAllowed()) throw new CdnDisabled(what, url);
}

export async function importExternal(url, what) {
  assertCdnAllowed(url, what);
  return import(/* @vite-ignore */ /* webpackIgnore: true */ String(url));
}
