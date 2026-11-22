#!/usr/bin/env node
// Checks the JS network against PyTorch: node tools/parity.mjs model.gguf parity.json (from training/parity.py)
import fs from 'node:fs';
import { readMovyNet } from '../runtime/web/gguf.js';
const [gg, pj] = process.argv.slice(2);
const b = fs.readFileSync(gg), { meta, buffer } = readMovyNet(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
globalThis.atob ??= (s) => Buffer.from(s, 'base64').toString('binary');
const { DogNet } = await import('../runtime/web/animalnet.js');
const T = JSON.parse(fs.readFileSync(pj, 'utf8'));
for (const simd of [true, false]) {
  globalThis.SOMA_NO_SIMD = !simd;
  const net = new DogNet(meta, buffer); let err = 0, mag = 0;
  T.g.forEach((g, i) => { const y = net.forward(Float32Array.from(g), Float32Array.from(T.x[i])); y.forEach((v, j) => { err = Math.max(err, Math.abs(v - T.y[i][j])); mag = Math.max(mag, Math.abs(T.y[i][j])); }); });
  console.log(`${simd && net.simd ? 'wasm simd' : 'plain js'}: max abs error ${err.toExponential(2)} (outputs up to ${mag.toFixed(2)}), ${meta.arch}, ${b.length} bytes`);
}
