#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// `npx tinyfused doctor [--json] [--engines]`: print doctor()'s report for the current directory and exit 0.
// --json prints only the JSON report on stdout (anything a loaded drop-in logs goes to stderr).
import { doctor } from './doctor.mjs';

const USAGE = 'usage: tinyfused doctor [--json] [--engines]\n'
  + '  --json     print the report as JSON\n'
  + '  --engines  also load each installed drop-in and include its diagnostics()\n';

const versions = (o) => Object.entries(o).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(', ') || 'none';

function webgpuLine(g) {
  if (!g.available) return `unavailable (${g.reason})`;
  const a = g.adapter, name = [a.vendor, a.architecture, a.description].filter(Boolean).join(' ') || 'adapter';
  return `${name}; shader-f16: ${g.shader_f16 ? 'yes' : 'no'}, subgroups: ${g.subgroups ? 'yes' : 'no'}; `
    + `maxComputeWorkgroupStorageSize ${g.limits.maxComputeWorkgroupStorageSize}, maxStorageBufferBindingSize ${g.limits.maxStorageBufferBindingSize}`;
}

const compatLine = (rows) => rows.filter((x) => x.status !== 'tested' && x.status !== 'not-installed')
  .map((x) => `${x.package} ${x.installed} ${x.status} (tested ${x.oldest}..${x.latest})`).join('; ') || 'all installed versions tested';

export function renderDoctor(r) {
  const q = r.quant;
  const lines = [
    'tinyfused doctor',
    `Runtime     ${r.runtime.name} ${r.runtime.version ?? ''}`.trimEnd(),
    `WebGPU      ${webgpuLine(r.webgpu)}`,
    `WASM        ${r.wasm.available ? `SIMD128: ${r.wasm.simd128 ? 'yes' : 'no'}` : `unavailable (${r.wasm.reason})`}`,
    `Quant       ${q.mode} (${q.lossless ? 'lossless' : 'precision-changing, opt-in'}) from ${q.source}`,
    `Packages    ${versions(r.packages)}`,
    `Upstream    ${versions(r.upstream)}`,
    `Compat      ${compatLine(r.compatibility ?? [])}`,
    'Targets',
  ];
  const w = Math.max(...r.targets.map((t) => t.id.length));
  for (const t of r.targets) lines.push(`  ${t.id.padEnd(w)}  ${t.status.padEnd(8)}  -> ${t.drop_in}${t.reason ? `  ${t.reason}` : ''}`);
  if (r.engines) {
    lines.push('Engines');
    for (const [pkg, d] of Object.entries(r.engines)) {
      if (d.error) { lines.push(`  ${pkg}: ${d.error}`); continue; }
      for (const e of d.engines ?? []) lines.push(`  ${pkg} ${e.id}  ${e.status}${e.reason ? `  ${e.reason}` : ''}`);
    }
  }
  if (r.errors.length) lines.push('Errors', ...r.errors.map((e) => `  ${e.source}: ${e.message}`));
  return lines.join('\n') + '\n';
}

async function main(argv) {
  const [command, ...flags] = argv;
  if (command === '-h' || command === '--help') { process.stdout.write(USAGE); return 0; }
  const unknown = flags.filter((f) => f !== '--json' && f !== '--engines');
  if (command !== 'doctor' || unknown.length) { process.stderr.write(USAGE); return 2; }
  // a drop-in loaded by --engines may log; stdout carries only the report
  for (const k of ['log', 'info', 'debug']) console[k] = (...a) => console.error(...a);
  const report = await doctor({ engines: flags.includes('--engines') });
  process.stdout.write(flags.includes('--json') ? JSON.stringify(report, null, 2) + '\n' : renderDoctor(report));
  return 0;
}

process.exitCode = await main(process.argv.slice(2));
