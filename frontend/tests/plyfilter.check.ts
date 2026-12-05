// Self-check for filterPly against a real job's splats:  node tests/plyfilter.check.ts <job output dir>
// Cross-checks every kept row byte-for-byte and the rewritten header.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { filterPly } from '../src/plyfilter.ts';

const ok = (c: boolean, what: string) => { if (!c) throw new Error('failed: ' + what); };

const dir = process.argv[2];
const src = new Uint8Array(readFileSync(join(dir, 'splats.ply')));
const labels = new Uint8Array(readFileSync(join(dir, 'splat_labels.u8')));
const present = [...new Set(labels)].sort((a, b) => a - b);
const hidden = present[0];
const out = filterPly(src, labels, new Set(present.slice(1)))!;

const hdr = (b: Uint8Array) => { const t = new TextDecoder().decode(b.subarray(0, 8192)); return t.slice(0, t.indexOf('end_header\n') + 11); };
const h0 = hdr(src), h1 = hdr(out);
const n = labels.length, stride = (src.length - h0.length) / n;
const kept = labels.filter(l => l !== hidden).length;
ok(h1 === h0.replace(/element vertex \d+/, `element vertex ${kept}`), 'header');
ok(out.length === h1.length + kept * stride, 'size');
for (let i = 0, k = 0; i < n; i++) {
  if (labels[i] === hidden) continue;
  const a = src.subarray(h0.length + i * stride, h0.length + (i + 1) * stride);
  const b = out.subarray(h1.length + k * stride, h1.length + ++k * stride);
  if (!a.every((v, j) => v === b[j])) throw new Error(`row ${i} differs`);
}
ok(filterPly(src, labels, new Set(present)) === src, 'all visible returns src');
ok(filterPly(src, labels, new Set()) === null, 'none visible returns null');
ok(filterPly(src, labels.subarray(1), new Set([hidden])) === src, 'label count mismatch returns src');
console.log(`ok: ${n} splats, stride ${stride} B, hid class ${hidden} (${n - kept} rows) -> ${kept} rows`);
