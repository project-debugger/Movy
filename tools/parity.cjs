// Parity test: the C runtime (runtime/c) and the web runtime (runtime/web) must move the character identically.
// Builds runtime/c/tests/parity_dump.c, plays the scripted input of runtime/c/tests/script.h through both (walk, turn,
// jog, jump, sprint, stop, crouch-walk, strafe, diagonal), and compares every joint of every frame.
//   node tools/parity.cjs [fps] [Style]  (needs a C compiler and Playwright's Chromium; with a style, e.g. Zombie, the
//   script switches to it at 17 s and goes on: stand, walk, turn, run, side-step)
const { chromium } = require('playwright'); const http = require('http'), fs = require('fs'), path = require('path'), os = require('os');
const { execFileSync } = require('child_process');
const root = path.resolve(__dirname, '..'), FPS = +(process.argv[2] || 60), STYLE = process.argv[3] || '';
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'movy-parity-')), exe = path.join(tmp, 'parity_dump');
execFileSync(process.env.CC || 'cc', ['-O2', '-DMOVY_DEBUG_API', path.join(root, 'runtime/c/tests/parity_dump.c'), path.join(root, 'runtime/c/movy.c'), '-lm', '-o', exe]);
const cLines = execFileSync(exe, [path.join(root, 'models/Movy-Moves.gguf'), String(FPS), ...(STYLE ? [path.join(root, `models/styles/${STYLE}.gguf`)] : [])], { maxBuffer: 1 << 28 }).toString().trim().split('\n');
const server = http.createServer((req, res) => { const p = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname)); if (!fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; } res.writeHead(200, { 'content-type': p.endsWith('.js') ? 'text/javascript' : p.endsWith('.html') ? 'text/html' : 'application/octet-stream' }); fs.createReadStream(p).pipe(res); });
server.listen(0, async () => {
  const b = await chromium.launch(); const pg = await b.newPage(); pg.on('pageerror', (e) => console.error('ERR', e.message));
  await pg.goto(`http://localhost:${server.address().port}/tools/bench.html?animal=dog&t=0.1`);
  await pg.waitForFunction(() => window.RESULT, null, { timeout: 60000 });
  const out = await pg.evaluate(async ([FPS, STYLE]) => {
    const THREE = await import('three'); const { readMovyNet } = await import('/runtime/web/gguf.js'); const { DogNet } = await import('/runtime/web/animalnet.js'); const { NeuralHuman } = await import('/runtime/web/humannet.js');
    const { MotionDB, readMovyMoves, readMovyStyle } = await import('/runtime/web/motionmatch.js');
    const { meta, buffer } = readMovyNet(await (await fetch('/models/Movy-Humans.gguf')).arrayBuffer());
    const moves = new MotionDB(readMovyMoves(await (await fetch('/models/Movy-Moves.gguf')).arrayBuffer()));
    const style = STYLE ? moves.addStyle(await readMovyStyle(await (await fetch(`/models/styles/${STYLE}.gguf`)).arrayBuffer())) : 0;
    const h = new NeuralHuman(THREE, new THREE.Scene(), new DogNet(meta, buffer), { moves });
    const G = ['walk', 'jog', 'run', 'sprint', 'crouch'];
    const at = (t) => {
      const c = { move: [0, 0], gait: 'walk' };
      if (t < 1) return c;
      if (t < 4) return { move: [0, 1], gait: 'walk' };
      if (t < 6) return { move: [1, 0], gait: 'walk' };
      if (t < 8) return { move: [1, 0], gait: 'jog' };
      if (t < 9) return { move: [1, 0], gait: 'jog', action: t < 8.02 ? 'jump' : undefined };
      if (t < 11) return { move: [Math.fround(0.7), Math.fround(-0.7)], gait: 'sprint' };
      if (t < 12) return c;
      if (t < 14) return { move: [0, 1], gait: 'crouch' };
      if (t < 16) return { move: [1, 0], face: [0, 1], gait: 'walk' };
      if (t < 17) return { move: [Math.fround(0.6), Math.fround(0.6)], face: [0, 1], gait: 'jog' };
      if (t < 18) return c;
      if (t < 20) return { move: [0, 1], gait: 'walk' };
      if (t < 21.5) return { move: [-1, 0], gait: 'walk' };
      if (t < 23) return { move: [-1, 0], gait: 'run' };
      if (t < 24.5) return { move: [0, 1], face: [-1, 0], gait: 'walk' };
      if (t < 26.5) return { move: [0, 1], gait: 'crouch' };
      return c;
    };
    const dt = 1 / FPS, lines = [];
    let styled = false;
    for (let i = 0; i * dt < (style ? 27 : 17); i++) {
      if (style && !styled && i * dt >= 17) { h.setStyle(style); styled = true; }
      h.update(at(i * dt), Math.fround(dt));
      lines.push([i, h.mm.f, h.mm.mir, ...Array.from(h.Wi, (x) => x.toFixed(6))].join(' '));
    }
    return lines.join('\n');
  }, [FPS, STYLE]);
  await b.close(); server.close();
  const jLines = out.trim().split('\n'); let worst = 0, frameDiff = -1;
  for (let i = 0; i < Math.min(cLines.length, jLines.length); i++) {
    const a = cLines[i].split(' ').map(Number), j = jLines[i].split(' ').map(Number);
    if (frameDiff < 0 && (a[1] !== j[1] || a[2] !== j[2])) frameDiff = i;
    for (let k = 3; k < a.length; k++) worst = Math.max(worst, Math.abs(a[k] - j[k]));
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  console.log(`${FPS} fps, ${jLines.length} frames: largest joint difference ${(worst * 1000).toFixed(4)} mm` + (frameDiff >= 0 ? `, first different recording frame at step ${frameDiff}` : ', same recording frames throughout'));
  process.exit(cLines.length === jLines.length && worst < 1e-4 ? 0 : 1);
});
