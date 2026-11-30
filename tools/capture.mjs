#!/usr/bin/env node
// Renders the demo (index.html) with a controlled clock and saves frames, a contact sheet or an mp4, to look at motion.
//   node tools/capture.mjs --animal horse --keys KeyW,ShiftLeft --seconds 3 --every 4 --out /tmp/frames [--mp4 out.mp4]
// --keys: held keys for the whole capture (WASD, ShiftLeft = gallop / run, KeyZ = walk); --warm: seconds simulated first.
// --cam yaw,pitch,dist[,look height] sets the orbit camera; --w/--h the viewport.
// --script "1.5=KeyA,ShiftLeft;3=" changes the held keys at those times (seconds after the warm-up); !Space presses a key
// once (a one-shot: jump, ...) instead of holding it.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const animal = arg('animal', 'dog'), keys = arg('keys', 'KeyW').split(',').filter(Boolean), seconds = +arg('seconds', 3), every = +arg('every', 4);
const warm = +arg('warm', 2), out = arg('out', '/tmp/frames'), mp4 = arg('mp4', null), W = +arg('w', 640), H = +arg('h', 400), cam = arg('cam', null);
const page = arg('page', 'index.html'), query = arg('query', '');
fs.mkdirSync(out, { recursive: true });
const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' };
const server = http.createServer((req, res) => {
  const p = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' }); fs.createReadStream(p).pipe(res);
});
await new Promise((r) => server.listen(0, r));
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const pg = await browser.newPage({ viewport: { width: W, height: H } });
pg.on('pageerror', (e) => console.error('pageerror', e.message));
// manual clock: requestAnimationFrame callbacks run only when we step
await pg.addInitScript(() => {
  let q = []; window.requestAnimationFrame = (cb) => { q.push(cb); return q.length; }; window.cancelAnimationFrame = () => {};
  if (new URLSearchParams(location.search).get('nofx')) window.MOVY_NO_FX = 1; // (body effects off, for comparisons)
  if (new URLSearchParams(location.search).get('nodqs')) window.MOVY_NO_DQS = 1; // (linear blend skinning, for comparisons)
  if (new URLSearchParams(location.search).get('notorso')) window.MOVY_NO_TORSOFIX = 1; // (belly reweighting off, for comparisons)
  window.__step = (t) => { const c = q; q = []; c.forEach((cb) => cb(t)); };
});
await pg.goto(`http://localhost:${server.address().port}/${page}?animal=${animal}${query}`);
await pg.waitForFunction(() => window.MOVY && (window.MOVY.animal || window.MOVY.human), null, { timeout: 120000, polling: 100 });
await pg.evaluate(({ keys, cam }) => { for (const k of keys) window.MOVY.keys.add(k); if (cam && window.MOVY.cam) { const [y, p, d, l] = cam.split(',').map(Number); Object.assign(window.MOVY.cam, { yaw: y, pitch: p, dist: d }, Number.isFinite(l) ? { look: l } : {}); } }, { keys, cam });
let t = 1000;
const step = async (n) => { await pg.evaluate(({ t0, n }) => { for (let i = 0; i < n; i++) window.__step(t0 + i * 1000 / 60); }, { t0: t, n }); t += n * 1000 / 60; };
await step(Math.round(warm * 60));
const frames = [], script = (arg('script', '') || '').split(';').filter(Boolean).map((e) => { const [t, k] = e.split('='); return { t: +t, keys: (k || '').split(',').filter(Boolean), done: false }; });
for (let i = 0; i < Math.round(seconds * 60); i += every) {
  for (const e of script) if (!e.done && i / 60 >= e.t) { e.done = true; await pg.evaluate((k) => { window.MOVY.keys.clear(); for (const x of k) if (x[0] === '!') dispatchEvent(new KeyboardEvent('keydown', { code: x.slice(1) })); else window.MOVY.keys.add(x); }, e.keys); }
  await step(every);
  const f = path.join(out, `f${String(frames.length).padStart(4, '0')}.png`); await pg.screenshot({ path: f }); frames.push(f);
}
await browser.close(); server.close();
if (mp4) execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(60 / every), '-i', path.join(out, 'f%04d.png'), '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', mp4]);
console.log(`${frames.length} frames -> ${out}${mp4 ? `, ${mp4}` : ''}`);
