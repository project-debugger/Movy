#!/usr/bin/env node
// Runs tools/bench.html in headless Chromium for each animal and prints a table.
//   node tools/bench.mjs [--animals dog,wolf] [--model models/Movy-Animals.gguf] [--rt runtime/web] [--hz 60] [--json out.json]
// --rt and --model are paths relative to the repository root (so a saved copy of an older runtime can be compared).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const animals = arg('animals', 'dog,wolf,cat,rabbit').split(',');
const rt = arg('rt', 'runtime/web'), model = arg('model', 'models/Movy-Animals.gguf'), hz = arg('hz', '60'), secs = arg('t', '40');
const page = arg('page', 'tools/bench.html');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  const p = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' }); fs.createReadStream(p).pipe(res);
});
await new Promise((r) => server.listen(0, r));
const port = server.address().port;
const browser = await chromium.launch();
const rows = [];
for (const a of animals) {
  const pg = await browser.newPage();
  let failed = null; pg.on('pageerror', (e) => { failed = e.message; console.error(a, 'pageerror', e.message); });
  await pg.goto(`http://localhost:${port}/${page}?animal=${a}&rt=/${rt}&model=/${model}&hz=${hz}&t=${secs}${arg('debug', '') ? '&debug=1' : ''}${arg('query', '')}`);
  for (let i = 0; i < 1200 && !failed && !(await pg.evaluate(() => !!window.RESULT)); i++) await new Promise((r) => setTimeout(r, 250));
  const r = failed ? { animal: a, error: failed } : await pg.evaluate(() => window.RESULT);
  rows.push(r); await pg.close();
  console.log(JSON.stringify(r.groups ? { animal: r.animal, checksum: r.checksum, groups: r.groups } : r)); if (r.events) console.log(JSON.stringify(r.events.slice(0, 20)));
}
await browser.close(); server.close();
const keys = ['animal', 'cost_ms', 'net_ms', 'rig_ms', 'fx_ms', 'cost_p95', 'accel', 'jerk', 'stepjerk', 'pops', 'slide', 'netslide', 'turn_s', 'stop_s', 'failures'];
console.log('\n' + keys.join('\t'));
for (const r of rows) console.log(keys.map((k) => r[k]).join('\t'));
const avg = (k) => rows.reduce((s, r) => s + (r[k] ?? 0), 0) / rows.length;
console.log(['MEAN', ...keys.slice(1).map((k) => +avg(k).toFixed(4))].join('\t'));
const j = arg('json', null); if (j) fs.writeFileSync(j, JSON.stringify(rows, null, 1));
