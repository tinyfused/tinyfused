// Minimal detokeniser for Moonshine's tokenizer.json (Llama-style SentencePiece BPE: '▁' → ' ', <0xNN> byte fallback,
// SPDX-License-Identifier: MIT
// strip one leading space; special added tokens skipped). Copied verbatim from the lab's Moonshine detok.js (MIT).
export function makeDetok(tj) {
  const inv = [], special = new Set();
  for (const [p, i] of Object.entries(tj.model.vocab)) inv[i] = p;
  for (const a of tj.added_tokens || []) { inv[a.id] = a.content; if (a.special) special.add(a.id); }
  const td = new TextDecoder('utf-8');
  const byteRe = /^<0x([0-9A-Fa-f]{2})>$/;
  return {
    size: inv.length,
    decode(ids, { skipSpecial = true } = {}) {
      let out = '', bytes = [];
      const flush = () => { if (bytes.length) { out += td.decode(new Uint8Array(bytes)); bytes = []; } };
      for (const id of ids) {
        if (skipSpecial && special.has(id)) continue;
        const p = inv[id]; if (p === undefined) continue;
        const b = byteRe.exec(p); if (b) { bytes.push(parseInt(b[1], 16)); continue; }
        flush(); out += p.replaceAll('▁', ' ');
      }
      flush();
      return out.startsWith(' ') ? out.slice(1) : out;
    },
  };
}
