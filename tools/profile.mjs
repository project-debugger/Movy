#!/usr/bin/env node
// CPU profile of one bench run (tools/bench.html): top functions by self time.  node tools/profile.mjs --animal horse
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';
import { fileURLToPath } from 'node:url'; import { createRequire } from 'node:module';
const require = createRequire(import.meta.url); const { chromium } = require('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const server = http.createServer((req, res) => { const p = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname)); if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; } res.writeHead(200, { 'content-type': p.endsWith('.js') ? 'text/javascript' : p.endsWith('.html') ? 'text/html' : 'application/octet-stream' }); fs.createReadStream(p).pipe(res); });
await new Promise((r) => server.listen(0, r));
const b = await chromium.launch(), pg = await b.newPage(), cdp = await pg.context().newCDPSession(pg);
await cdp.send('Profiler.enable'); await cdp.send('Profiler.setSamplingInterval', { interval: 50 }); await cdp.send('Profiler.start');
await pg.goto(`http://localhost:${server.address().port}/tools/bench.html?animal=${arg('animal', 'dog')}&model=/${arg('model', 'models/Movy-Animals.gguf')}&t=${arg('t', '40')}`);
await pg.waitForFunction(() => window.RESULT, null, { timeout: 600000 });
const { profile } = await cdp.send('Profiler.stop'); await b.close(); server.close();
const self = new Map(), dt = profile.timeDeltas, byId = new Map(profile.nodes.map((n) => [n.id, n]));
profile.samples.forEach((id, i) => { const n = byId.get(id), f = n.callFrame, k = `${f.functionName || '(anon)'} ${path.basename(f.url)}:${f.lineNumber + 1}`; self.set(k, (self.get(k) || 0) + (dt[i] || 0)); });
const tot = [...self.values()].reduce((a, c) => a + c, 0);
[...self.entries()].sort((a, c) => c[1] - a[1]).slice(0, +arg('top', 30)).forEach(([k, v]) => console.log((v / 1000).toFixed(1).padStart(8), 'ms', (100 * v / tot).toFixed(1).padStart(5), '%', k));
