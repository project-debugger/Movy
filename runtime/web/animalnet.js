// Trained animal motion: a mode-adaptive neural network (gating network + 4 expert MLPs) trained on
// 41 minutes of dog motion capture (training/train_mann.py), evaluated every frame (WebAssembly SIMD, plain JS fallback).
// The network predicts the next pose, the root motion, the future path and paw contacts from the
// current pose and a 2 s path (1 s of history, 1 s of blended prediction and player input).
// Other species reuse the dog-trained motion, re-proportioned to their bodies and time-scaled by size
// (larger animals step more slowly, as in nature). Bodies are smooth primitives placed on the joints.
import { SPECIES } from './animals.js';
import { RabbitGait } from './rabbitgait.js';
import { DOG_D, DOG_HORIZON, dogQuery } from './dogmatch.js';
import { decay } from './motionmatch.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const wrapA = (a) => Math.atan2(Math.sin(a), Math.cos(a));

function half2float(buf, offset, n) {
  const h = new Uint16Array(buf, offset, n), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  return out;
}

// WebAssembly SIMD kernel for the expert-blended layers (build/tools/mix_simd.wat, built by build_simd.cjs):
// the same sums 4 floats per instruction, about 3x faster than plain JS. Browsers without SIMD use the JS path.
const SIMD_MIX = 'AGFzbQEAAAABDAFgCH9/f39/f39/AAMCAQAFAwEAAQcNAgNtZW0CAANtaXgAAArmAgHjAgQDfwF9AXsDfyAGQQJ0IQ5BACEKAkADQCAKIA5PDQEgBCAKav0MAAAAAAAAAAAAAAAAAAAAAP0LBAAgCkEQaiEKDAALC0EAIQgCQANAIAggB08NASACIAhBAnRqKgIAIQsgC/0TIQwgASAIIA5saiEPQQAhCgJAA0AgCiAOTw0BIAQgCmogBCAKav0ABAAgDCAPIApq/QAEAP3mAf3kAf0LBAAgCkEQaiEKDAALCyAAIAggBWwgDmxqIQ1BACEJAkADQCAJIAVPDQEgCyADIAlBAnRqKgIAlP0TIQxBACEKAkADQCAKIA5PDQEgBCAKaiAEIApq/QAEACAMIA0gCmr9AAQA/eYB/eQB/QsEACAEIApBEGpqIAQgCkEQamr9AAQAIAwgDSAKQRBqav0ABAD95gH95AH9CwQAIApBIGohCgwACwsgDSAOaiENIAlBAWohCQwACwsgCEEBaiEIDAALCws=';
function simdKernel(net) {
  try {
    if (typeof WebAssembly === 'undefined' || globalThis.SOMA_NO_SIMD) return null;
    const bytes = Uint8Array.from(atob(SIMD_MIX), (c) => c.charCodeAt(0));
    if (!WebAssembly.validate(bytes)) return null;
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}), mem = inst.exports.mem;
    const pad = (n) => Math.ceil(n / 8) * 8, K = net.K;
    let off = 0; const alloc = (floats) => { const o = off; off += Math.ceil(floats / 4) * 16; return o; };
    const layers = net.layers.map((L) => ({ ...L, noP: pad(L.o), w: alloc(K * L.i * pad(L.o)), b: alloc(K * pad(L.o)) }));
    const maxN = pad(Math.max(net.nx, ...net.layers.map((L) => L.o))), al = alloc(K), a = alloc(maxN), b = alloc(maxN);
    mem.grow(Math.max(0, Math.ceil(off / 65536) - mem.buffer.byteLength / 65536));
    const F = new Float32Array(mem.buffer);
    for (const L of layers) for (let k = 0; k < K; k++) {
      for (let i = 0; i < L.i; i++) F.set(L.W.subarray((k * L.i + i) * L.o, (k * L.i + i + 1) * L.o), (L.w >> 2) + (k * L.i + i) * L.noP);
      F.set(L.B.subarray(k * L.o, (k + 1) * L.o), (L.b >> 2) + k * L.noP);
    }
    return { mix: inst.exports.mix, F, layers, al, a, b };
  } catch { return null; }
}

// Inputs are kept within 8 standard deviations of the training data (5 also capped sprint speed): harsh input (reversals, direction changes every
// few tenths of a second) otherwise fed the network states it never saw and its pose/trajectory feedback diverged.
const Z_MAX = 8, clampZ = (z) => (z > Z_MAX ? Z_MAX : z < -Z_MAX ? -Z_MAX : z);

// int8 codes -> float32 with one scale per (expert, output): W[k][i][o] = q * scale[k][o]
function dequant(buf, t, scale) {
  const [K, I, O] = t.shape, q = new Int8Array(buf, t.offset, K * I * O), out = new Float32Array(K * I * O);
  for (let k = 0; k < K; k++) for (let i = 0; i < I; i++) { const r = (k * I + i) * O, s = k * O; for (let o = 0; o < O; o++) out[r + o] = q[r + o] * scale[s + o]; }
  return out;
}

export class DogNet {
  constructor(meta, buffer) {
    this.meta = meta; const T = {};
    for (const t of meta.tensors) if (t.dtype !== 'i8') T[t.name] = { data: half2float(buffer, t.offset, t.shape.reduce((a, b) => a * b, 1)), shape: t.shape };
    for (const t of meta.tensors) if (t.dtype === 'i8') T[t.name] = { data: dequant(buffer, t, T[`${t.name}.scale`].data), shape: t.shape };
    this.T = T; this.K = meta.experts; this.H = meta.hidden;
    this.gate = [['gate.0.weight', 'gate.0.bias'], ['gate.2.weight', 'gate.2.bias'], ['gate.4.weight', 'gate.4.bias']].map(([w, b]) => ({ w: T[w].data, b: T[b].data, o: T[w].shape[0], i: T[w].shape[1] }));
    this.layers = [0, 1, 2].map((l) => ({ W: T[`W.${l}`].data, B: T[`B.${l}`].data, i: T[`W.${l}`].shape[1], o: T[`W.${l}`].shape[2] }));
    this.xm = T.x_mean.data; this.xs = T.x_std.data; this.ym = T.y_mean.data; this.ys = T.y_std.data; this.gm = T.g_mean.data; this.gs = T.g_std.data;
    this.nx = this.xm.length; this.ny = this.ym.length; this.ng = this.gm.length;
    this.bufA = new Float32Array(Math.max(this.nx, this.H, this.ny)); this.bufB = new Float32Array(Math.max(this.nx, this.H, this.ny));
    this.alpha = new Float32Array(this.K);
    this.simd = simdKernel(this);
  }
  forward(g, x) {
    // gating network -> expert blend
    let h = new Float32Array(this.ng); for (let i = 0; i < this.ng; i++) h[i] = clampZ((g[i] - this.gm[i]) / this.gs[i]);
    this.gate.forEach((L, li) => {
      const o = new Float32Array(L.o);
      for (let r = 0; r < L.o; r++) { let s = L.b[r]; const off = r * L.i; for (let c = 0; c < L.i; c++) s += L.w[off + c] * h[c]; o[r] = li < 2 ? (s > 0 ? s : Math.exp(s) - 1) : s; }
      h = o;
    });
    let mx = -Infinity; for (const v of h) mx = Math.max(mx, v);
    let sum = 0; for (let k = 0; k < this.K; k++) { this.alpha[k] = Math.exp(h[k] - mx); sum += this.alpha[k]; }
    for (let k = 0; k < this.K; k++) this.alpha[k] /= sum;
    // motion network with expert-blended layers
    if (this.simd) {
      const S = this.simd, F = S.F;
      F.set(this.alpha, S.al >> 2);
      let ip = S.a, op = S.b;
      for (let i = 0; i < this.nx; i++) F[(ip >> 2) + i] = clampZ((x[i] - this.xm[i]) / this.xs[i]);
      S.layers.forEach((L, li) => {
        S.mix(L.w, L.b, S.al, ip, op, L.i, L.noP, this.K);
        if (li < 2) for (let o = op >> 2, e = o + L.o; o < e; o++) { const v = F[o]; F[o] = v > 0 ? v : Math.exp(v) - 1; }
        const t = ip; ip = op; op = t;
      });
      const y = new Float32Array(this.ny), base = ip >> 2;
      for (let i = 0; i < this.ny; i++) y[i] = F[base + i] * this.ys[i] + this.ym[i];
      return y;
    }
    let inp = this.bufA, out = this.bufB;
    for (let i = 0; i < this.nx; i++) inp[i] = clampZ((x[i] - this.xm[i]) / this.xs[i]);
    this.layers.forEach((L, li) => {
      const { W, B, i: ni, o: no } = L;
      out.fill(0, 0, no);
      for (let k = 0; k < this.K; k++) {
        const a = this.alpha[k], base = k * ni * no;
        for (let o = 0; o < no; o++) out[o] += a * B[k * no + o];
        for (let i = 0; i < ni; i++) {
          const xi = a * inp[i]; if (xi === 0) continue;
          const row = base + i * no;
          for (let o = 0; o < no; o++) out[o] += xi * W[row + o];
        }
      }
      if (li < 2) for (let o = 0; o < no; o++) { const v = out[o]; out[o] = v > 0 ? v : Math.exp(v) - 1; }
      const t = inp; inp = out; out = t;
    });
    const y = new Float32Array(this.ny);
    for (let i = 0; i < this.ny; i++) y[i] = inp[i] * this.ys[i] + this.ym[i];
    return y;
  }
}

// ---------------------------------------------------------------- controller + body
// How strongly the player's input steers the network: the path's spring half-life (s), how fast the path's heading
// follows the input (1/s), and the player path's weight in the network's nearest future sample. Measured
// (in the MotionBricks playground), before (0.22 s, 7/s, 0.1) -> now: 90 deg turns dog 0.7-1.4 -> 0.48-0.62 s, horse
// 1.6-2.5 -> 0.83-0.93 s, elephant 1.5-2.4 -> 1.05-1.23 s; stops dog 1.17 -> 0.57 s, horse 1.8 -> 1.08 s (the elephant
// did not stop within 2 s). Stable under ?stress=1 for every species thanks to the input clamp (Z_MAX).
const BOUND_LAG = [4, 2]; // 60 Hz steps: front paws land ~67 ms apart, hind feet ~33 ms (real rabbits: staggered front, near-paired hind)
export const RESPONSE = { pathHalfLife: 0.08, yawRate: 20, nearWeight: 0.7 };
const DOG_SPEED = { walk: 0.9, run: 2.0, sprint: 3.6, crouch: 0.6 }; // m/s in the dog's own scale
const DOG_HIP = 0.469;

export class NeuralAnimal {
  // opts.moves: a DogMotionDB (dogmatch.js): moving and turning then play back real recorded dog motion (motion
  // matching); the network plays the actions (lying down, sitting, leaping, rearing up) and hands over both ways
  constructor(THREE, scene, key, net, model = null, opts = {}) {
    this.THREE = THREE; this.key = key; this.sp = SPECIES[key]; this.net = net; this.model = model; const m = net.meta;
    this.names = m.points; this.parents = m.parents; this.rest = m.rest_lengths; this.P = this.names.length;
    this.ix = Object.fromEntries(this.names.map((n, i) => [n, i]));
    const sp = this.sp;
    this.scale = (model ? model.hips : sp.hip) / DOG_HIP; this.size = model ? model.hips * 1.05 : Math.max(sp.hip, sp.sh); this.timeScale = 1 / Math.sqrt(this.scale);
    this.style = model?.cfg.style || {}; this.timeScale *= this.style.cadence || 1; // per-species step rate on top of size
    const mv = opts.moves; this.moves = mv && !this.style.bound && this.style.gait !== 'rabbit' && mv.names.length === m.points.length && mv.names.every((n, i) => n === m.points[i]) ? mv : null;
    // per-bone length factors: legs, body, neck/head, tail follow the species proportions
    const dogFront = 0.152 + 0.178 + 0.072, dogHind = 0.16 + 0.18 + 0.108;
    const legF = (sp.front[0] + sp.front[1] + sp.front[2]) / (this.scale * dogFront), legH = (sp.hind[0] + sp.hind[1] + sp.hind[2]) / (this.scale * dogHind);
    const bodyK = sp.len / (this.scale * 0.42), neckK = Math.max(0.35, sp.neck[0] / (this.scale * 0.225)), headK = Math.max(0.5, (sp.head[0] * 2 + sp.head[1]) / (this.scale * 0.31));
    const tailK = Math.max(0.1, sp.tail[0] / (this.scale * 0.31));
    this.boneK = this.names.map((n) => {
      if (/Hand|ForeArm|Arm$/.test(n) && !/Shoulder/.test(n)) return legF;
      if (/Leg|Foot/.test(n)) return legH;
      if (/Spine1|Shoulder|UpLeg/.test(n)) return bodyK;
      if (/Neck/.test(n)) return neckK;
      if (/Head/.test(n)) return headK;
      if (/Tail/.test(n)) return tailK;
      return 1;
    });
    if (model) { // a skinned model: bone lengths measured on it, so the network's paws land under the model's
      const L = model.legLengths(), reach = model.cfg.style?.legReach || 1, kF = reach * L.front / (0.402 * this.scale), kH = reach * L.hind / (0.448 * this.scale);
      this.boneK = this.names.map((n) => (/Arm|Hand/.test(n) ? kF : /Leg|Foot/.test(n) && !/UpLeg/.test(n) ? kH : 1));
      // longer (shorter) front legs than the dog's: pitch the body up (down) so all four paws stand on the ground
      const lp0 = this.localPose(m.start_pose), avg = (a, b, k) => (lp0[this.ix[a] * 3 + k] + lp0[this.ix[b] * 3 + k]) / 2;
      const yf = avg('LeftHandEnd', 'RightHandEnd', 1), zf = avg('LeftHandEnd', 'RightHandEnd', 2), yh = avg('LeftFootEnd', 'RightFootEnd', 1), zh = avg('LeftFootEnd', 'RightFootEnd', 2);
      this.pitch = Math.atan2(yh - yf, zf - zh);
      const sp0 = m.start_pose, Q = (n) => { const i = this.ix[n] * 3; return new THREE.Vector3(sp0[i], sp0[i + 1], sp0[i + 2]); };
      const x = Q('Spine1').sub(Q('Hips')).normalize(), l = Q('LeftUpLeg').sub(Q('RightUpLeg')), z = l.addScaledVector(x, -l.dot(x)).normalize();
      const Pn0 = new THREE.Matrix4().makeBasis(x, z.clone().cross(x), z).transpose();
      const cx = Q('Neck').sub(Q('Spine1')).normalize(), cl = Q('LeftShoulder').sub(Q('RightShoulder')), cz = cl.addScaledVector(cx, -cl.dot(cx)).normalize();
      const Cn0 = new THREE.Matrix4().makeBasis(cx, cz.clone().cross(cx), cz).transpose();
      this.netRest = { tailLocal: Q('Tail1End').sub(Q('Tail')).normalize().applyMatrix4(Pn0),
        neckLocal: Q('Head').sub(Q('Neck')).normalize().applyMatrix4(Cn0), headLocal: Q('HeadEnd').sub(Q('Head')).normalize().applyMatrix4(Cn0) };
      this.Wi = new Float32Array(this.P * 3);
    }
    this.root = new THREE.Group(); scene.add(this.root);
    if (model) this.root.add(model.group); else this.buildBody();
    this.reset(0, 0, 0);
    // rabbits: the network steers, the legs and back follow a rabbit's own gait (rabbitgait.js)
    if (model && this.style.gait === 'rabbit') { this.proc = new RabbitGait(this); this.procW = 0; }
    if (!model) this.dims = this.measureBody(this.world);
  }
  // body blob sizes and anchors from the network's own standing skeleton (yaw 0 faces +Z): the chest reaches just past
  // the shoulder joints and down to the elbows, the rump covers the hip joints; species ratios set width and length
  measureBody(w) {
    const T = this.THREE, sp = this.sp, P = (n) => { const i = this.ix[n] * 3; return new T.Vector3(w[i], w[i + 1], w[i + 2]); };
    const mid = (a, b) => P(a).add(P(b)).multiplyScalar(0.5);
    const hips = P('Hips'), withers = mid('LeftShoulder', 'RightShoulder'), shJ = mid('LeftArm', 'RightArm'), elbow = mid('LeftForeArm', 'RightForeArm');
    const hipJ = mid('LeftUpLeg', 'RightUpLeg'), stifle = mid('LeftLeg', 'RightLeg');
    const { sF, sU, sX } = this.spineFrame(hips, P('LeftShoulder'), P('RightShoulder'), P('LeftUpLeg'), P('RightUpLeg'));
    const deep = sp.heavy || sp.column ? 1.22 : 1, torso = Math.hypot(shJ.x - hipJ.x, shJ.z - hipJ.z), wd = withers.y - elbow.y;
    const top = withers.y + 0.26 * wd, cy = (top - (elbow.y - 0.06 * wd)) / 2 * deep, cx = cy * sp.rC[0] / sp.rC[1], cz = torso * sp.rC[2] / sp.len * 1.1;
    const chest = new T.Vector3(withers.x, top - cy, shJ.z + 0.25 * cz - cz);
    const hTop = hips.y + 0.2 * wd, ry = (hTop - (hipJ.y - 0.6 * (hipJ.y - stifle.y))) / 2 * deep, rx = ry * sp.rH[0] / sp.rH[1], rz = torso * sp.rH[2] / sp.len * 1.1;
    const rump = new T.Vector3(hips.x, hTop - ry, hipJ.z - 0.45 * rz + rz);
    const off = (p, o) => { const d = p.clone().sub(o); return [d.dot(sF), d.dot(sU), d.dot(sX)]; };
    return { cx, cy, cz, rx, ry, rz, chestOff: off(chest, withers), hipOff: off(rump, hips) };
  }
  // the spine's frame: forward from the pelvis to the shoulder blades, up, left
  spineFrame(hips, lS, rS, lH, rH) {
    const withers = lS.clone().add(rS).multiplyScalar(0.5), sF = withers.sub(hips).normalize();
    const across = lS.clone().sub(rS).add(lH.clone().sub(rH)).normalize();
    const sU = sF.clone().cross(across).normalize(); if (sU.y < 0) sU.multiplyScalar(-1);
    return { sF, sU, sX: sU.clone().cross(sF).normalize() };
  }
  // ---------------------------------------------------------------- state
  reset(x, z, yaw) {
    this.prevPos = null; this.rXZ = null;
    const P = this.P, m = this.net.meta;
    this.pos = [x, z]; this.yaw = yaw; this.rootVel = [0, 0]; this.lieS = 0; this.rearAt = -10; this.moveDir = undefined; this.turnSign = 0;
    // start from a neutral standing pose: the mean pose the network was trained on
    const xm = this.net.xm, poseOff = m.offsets.length * (6 + m.labels.length);
    this.pose = new Float32Array(P * 3); this.vel = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) this.pose[i] = m.start_pose ? m.start_pose[i] : xm[poseOff + i];
    this.nL = m.labels.length;
    this.hist = []; for (let k = 0; k < 61; k++) this.hist.push({ x, z, yaw, vx: 0, vz: 0, lab: new Array(this.nL).fill(0) });
    this.future = m.future.map((o) => ({ x: x + Math.sin(yaw) * 0, z, dx: Math.sin(yaw), dz: Math.cos(yaw), vx: 0, vz: 0 }));
    this.contacts = [1, 1, 1, 1]; this.pawC = this.contacts; this.pawS = [1, 1, 1, 1]; this.prevPawS = [1, 1, 1, 1]; this.pawW = [1, 1, 1, 1]; this.acc = 0; this.lie = 0; this.jumpAt = -10; this.clock = 0;
    this.poseHist = []; this.contactHist = []; // bounding gait: the right legs replay the left legs a few steps later
    this.ground = 0; this.speed = 0;
    this.locks = [0, 1, 2, 3].map(() => ({ on: false, p: null, w: 0, off: [0, 0, 0] })); this.plantYaw = undefined;
    this.world = this.toWorldPose(); this.prevWorld = this.world; this.prev2World = this.world;
    this.tailPts = null; this.mode = 'stand'; this.action = null; this.mm = null; this.mmActive = false;
    if (this.proc) { this.proc.planted = false; this.procW = 0; }
  }
  teleport(x, z, yaw) { this.reset(x / this.scale, z / this.scale, yaw); }
  worldXZ() { return [this.pos[0] * this.scale, this.pos[1] * this.scale]; }
  renderXZ() { return this.rXZ || this.worldXZ(); }
  dispose() { this.root.removeFromParent(); }
  setVisible(v) { this.root.visible = v; }
  placeFeet() { /* the network plants the feet itself */ }
  trigger(name) {
    if (this.sp.column && (name === 'jump' || name === 'dodge')) name = 'block'; // elephants do not jump: they rear up instead
    if (name === 'jump' || name === 'jab' || name === 'cross' || name === 'hook' || name === 'uppercut' || name === 'front_kick' || name === 'roundhouse' || name === 'dodge') {
      if (this.clock - this.jumpAt > 1.0) { this.jumpAt = this.clock; this.jumpKind = name === 'dodge' ? 'side' : name === 'jump' ? 'up' : 'pounce'; }
    } else if (name === 'duck' || name === 'sit') { this.lie = this.lie > 0.5 ? 0 : 1; }
    else if (name === 'stand_up') { this.lie = 0; }
    else if (name === 'block') { if (this.lie > 0.5) this.lie = 0; else if (this.clock - this.rearAt > 1.8 && this.clock - this.jumpAt > 1.6) this.rearAt = this.clock + (this.speed > 1.1 * this.scale ? 0.45 : 0); } // from a run: pull up first, then rear; never straight out of a leap
  }
  // ---------------------------------------------------------------- per-frame update
  update(cmd, dt) {
    if (dt <= 0) return;
    if (cmd.action) this.trigger(cmd.action);
    this.cmd = cmd;
    this.acc += dt * this.timeScale;
    const step = 1 / 60; let n = 0;
    while (this.acc >= step && n < 4) {
      this.prev2World = this.prevWorld; this.prevWorld = this.world; this.prevPawS = this.pawS.slice(); this.prevPos = this.pos.slice();
      this.step(step); this.acc -= step; n++;
    }
    if (n === 4) this.acc = 0;
    const f = clamp(this.acc / step, 0, 1);
    // where the body is drawn this frame (between the last two steps), for a camera to follow
    const pp = this.prevPos || this.pos; this.rXZ = [lerp(pp[0], this.pos[0], f) * this.scale, lerp(pp[1], this.pos[1], f) * this.scale];
    for (let k = 0; k < 4; k++) this.pawW[k] = lerp(this.prevPawS[k], this.pawS[k], f);
    this.render(this.prevWorld, this.world, f, dt);
  }
  // pose between the last two network steps: cubic Hermite with backward-difference tangents, so joint velocities are
  // continuous across steps (linear blending made every 60 Hz step - ~34 Hz in real time for a horse - a small jolt)
  interp(A, B, f, out) {
    const C = this.prev2World || A, f2 = f * f, f3 = f2 * f;
    const h00 = 2 * f3 - 3 * f2 + 1, h10 = f3 - 2 * f2 + f, h01 = 3 * f2 - 2 * f3, h11 = f3 - f2;
    for (let i = 0; i < out.length; i++) { const a = A[i], b = B[i]; out[i] = h00 * a + h10 * (a - C[i]) + h01 * b + h11 * (b - a); }
    return out;
  }
  desired() {
    const c = this.cmd || { move: [0, 0], gait: 'run' }, mag = Math.min(1, Math.hypot(c.move[0], c.move[1]));
    const rearing = this.clock - this.rearAt > -0.6 && this.clock - this.rearAt < 1.5; // animals stand still to rear up
    if (this.lie > 0.5 || mag < 0.05 || rearing) { this.moveDir = undefined; this.turnSign = 0; this.turnW = 0; return { v: [0, 0], yaw: this.yaw, moving: false }; }
    const gait = this.style.maxGait === 'run' && c.gait === 'sprint' ? 'run' : c.gait; // e.g. elephants never gallop
    let sp = (DOG_SPEED[gait] ?? DOG_SPEED.run) * (this.style.speed || 1) * (this.style.gaitSpeed?.[gait] ?? 1) * (gait === 'walk' || gait === 'crouch' ? 1 : mag > 0.6 ? 1 : 0.6);
    // The wanted direction turns at a limited rate, faster the slower the animal goes (3.5 rad/s standing or walking,
    // ~2.2 at a trot, 1.6 at a gallop), so asking for a new direction carves a curve (faster from a standstill, the
    // network spun the body on the spot with its legs barely stepping). An instant reversal asked the network for a path no animal runs: it braked, spun on stiff legs and only
    // started stepping again once it faced the new way.
    let yaw = Math.atan2(c.move[0], c.move[1]);
    const v = Math.hypot(this.rootVel[0], this.rootVel[1]), cur = this.moveDir ?? this.yaw;
    let d = wrapA(yaw - cur);
    if (Math.abs(d) > 2.9 && this.turnSign) d = this.turnSign * Math.abs(d); // a U-turn keeps the side it started on
    // (per network step. Big animals step on a slower clock, so in real time they turn more slowly and carve wider,
    // heavier arcs, at the same curvature for their size as the dog's: let turn as sharply as a dog per real second,
    // a bear or wolf was asked for circles tighter than any in the dog data, and stepped up and down on the spot,
    // its paws travelling 0.4-0.5 hip heights a step against 1.2-1.4 walking straight. Smaller animals keep the
    // dog's rate per real second.)
    // On the move a big animal's turn also keeps a radius of up to ~1.9 hip heights (0.9 in the network's dog units), as in the
    // dog's own circles: the network's space is the dog's for every species, so a big animal's steady circle in real
    // time (its clock runs slower) is a tighter one to the network - a bear walking a circle the dog walks with
    // 1.2-hip-height steps pivoted on the spot. Standing turns still pivot freely
    // (only for animals whose clock is slower than the dog's: the dog, fox and cat turn as sharply as the data has it -
    // limited for every species, turns read as a ship's)
    const free = clamp(4.5 / Math.max(v, 0.1), 1.6, 3.5), big = clamp((1 - this.timeScale) / 0.1, 0, 1), slow = clamp((1 - this.timeScale) / 0.35, 0, 1);
    // (walking, fully for any big animal - its paws need the room; trotting and faster only for the biggest, the bear:
    // the wolf turns quickly at speed, 1.1 s for 90 degrees against 1.35 limited)
    const wR = clamp((v - 0.3) / 0.4, 0, 1) * big * lerp(1, slow > 0.9 ? 1 : 0, clamp((v - 1.0) / 0.6, 0, 1));
    const rate = lerp(free, Math.min(free, v / 0.9), wR) * (this.style.turnRate || 1), mx = rate / 60 / Math.sqrt(Math.max(1, this.timeScale));
    if (Math.abs(d) > mx) { this.turnSign = Math.sign(d); yaw = cur + Math.sign(d) * mx; } else this.turnSign = 0;
    const dirRate = Math.abs(wrapA(yaw - cur)) * 60;
    this.turnW = (this.turnW ?? 0) + (dirRate - (this.turnW ?? 0)) * (1 - Math.exp(-1 / 60 / 0.3));
    this.moveDir = wrapA(yaw);
    // ...and the animal slows for a tight turn as real ones do (speed x turn rate <= 2.2 body-units/s^2, never below a
    // walk): the dog data has no gallops round tight circles, and asked for one (a stick held round on a phone) the
    // network's legs stalled while the body slid on (59% of a galloping circle; now none)
    sp = Math.min(sp, Math.max(DOG_SPEED.walk * (this.style.speed || 1), 2.2 / Math.max(this.turnW, 0.05)));
    return { v: [Math.sin(yaw) * sp, Math.cos(yaw) * sp], yaw, moving: true };
  }
  step(dt) {
    const net = this.net, m = net.meta, P = this.P, offs = m.offsets, fut = m.future;
    this.clock += dt;
    const des = this.desired();
    // ---- jump / pounce schedule: labels in the near future, plus a velocity burst for a pounce
    const sinceJump = this.clock - this.jumpAt, jumping = sinceJump >= 0 && sinceJump < 0.9, sinceRear = this.clock - this.rearAt;
    const jumpLabel = (tAhead) => { const s = sinceJump + tAhead; return s > 0.05 && s < 0.75 ? 1 : 0; };
    const rearLabel = (tAhead) => { const s = sinceRear + tAhead; return s > 0.05 && s < 1.6 ? 1 : 0; };
    // labels for a path sample tAhead seconds from now, in the order the network was trained with
    const labelsAt = (tAhead) => m.labels.map((n) => (n === 'lie' ? (tAhead <= 0 ? this.lieS : lerp(this.lieS, this.lie, Math.min(1, tAhead / 0.67))) : n === 'jump' ? jumpLabel(tAhead) : n === 'rear' ? rearLabel(tAhead) : 0));
    let dv = des.v.slice(), dyaw = des.yaw;
    if (jumping && this.jumpKind !== 'up') {
      const k = Math.sin(Math.PI * clamp(sinceJump / 0.8, 0, 1));
      if (this.jumpKind === 'pounce') { dv = [dv[0] + Math.sin(this.yaw) * 2.6 * k, dv[1] + Math.cos(this.yaw) * 2.6 * k]; }
      else { dv = [dv[0] + Math.cos(this.yaw) * 2.0 * k, dv[1] - Math.sin(this.yaw) * 2.0 * k]; }
    }
    this.lieS += (this.lie - this.lieS) * (1 - Math.exp(-dt * 2.5));
    // moving and turning: real recorded dog motion (motion matching), unless an action is playing or about to
    if (this.moves && this.lie < 0.5 && this.lieS < 0.04 && !(sinceJump > -0.1 && sinceJump < 1.1) && !(sinceRear > -0.7 && sinceRear < 1.9)) { this.mmStep(dt, des, labelsAt); return; }
    // handing over from the recordings to the network (an action starting): the network's first poses can sit a few
    // centimetres from the recorded one; that offset decays over ~0.2 s instead of snapping
    if (this.mmActive && this.mm?.out) { this.netBlend = { from: this.pose.slice(), fromPrev: this.mm.prevOut || this.pose.slice(), started: false }; }
    this.mmActive = false;
    // ---- desired path (critically damped spring from the current root velocity)
    const want = [], hl = RESPONSE.pathHalfLife; // player's path: critically damped spring toward the command
    { let px = this.pos[0], pz = this.pos[1], vx = this.rootVel[0], vz = this.rootVel[1], ax = 0, az = 0, y = this.yaw;
      const om = 2 / hl;
      for (let k = 1; k <= 60; k++) {
        const e = Math.exp(-om * dt);
        const jx = vx - dv[0], jz = vz - dv[1], j1x = ax + jx * om, j1z = az + jz * om;
        vx = e * (jx + j1x * dt) + dv[0]; vz = e * (jz + j1z * dt) + dv[1]; ax = e * (ax - j1x * om * dt); az = e * (az - j1z * om * dt);
        px += vx * dt; pz += vz * dt;
        const tgtYaw = Math.hypot(vx, vz) > 0.25 ? Math.atan2(vx, vz) : (des.moving ? dyaw : y);
        y = y + wrapA(tgtYaw - y) * (1 - Math.exp(-dt * RESPONSE.yawRate));
        if (k % 10 === 0) want.push({ x: px, z: pz, yaw: y, vx, vz });
      }
    }
    // blend the network's own future with the player's path (more player toward the end)
    const futW = fut.map((o, i) => {
      const p = this.future[i], w = want[i], b = Math.min(0.97, RESPONSE.nearWeight + (0.95 - RESPONSE.nearWeight) * Math.pow(o / 60, 0.6));
      const dx = lerp(p.dx, Math.sin(w.yaw), b), dz = lerp(p.dz, Math.cos(w.yaw), b), dn = Math.hypot(dx, dz) || 1;
      return { x: lerp(p.x, w.x, b), z: lerp(p.z, w.z, b), dx: dx / dn, dz: dz / dn, vx: lerp(p.vx, w.vx, b), vz: lerp(p.vz, w.vz, b) };
    });
    // ---- network input (root frame: facing -> +Z)
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    const toR = (x, z) => [c * x - s * z, s * x + c * z];
    const X = new Float32Array(net.nx); let q = 0; const TS = 6 + this.nL;
    for (const o of offs) {
      let sx, sz, fx, fz, vx, vz, lab;
      if (o < 0) { const h = this.hist[this.hist.length - 1 + o]; sx = h.x; sz = h.z; fx = Math.sin(h.yaw); fz = Math.cos(h.yaw); vx = h.vx; vz = h.vz; lab = h.lab; }
      else if (o === 0) { sx = this.pos[0]; sz = this.pos[1]; fx = s; fz = c; vx = this.rootVel[0]; vz = this.rootVel[1]; lab = labelsAt(0); }
      else { const f = futW[fut.indexOf(o)]; sx = f.x; sz = f.z; fx = f.dx; fz = f.dz; vx = f.vx; vz = f.vz; lab = labelsAt(o / 60); }
      const [px, pz] = toR(sx - this.pos[0], sz - this.pos[1]), [dx, dz] = toR(fx, fz), [rvx, rvz] = toR(vx, vz);
      X[q++] = px; X[q++] = pz; X[q++] = dx; X[q++] = dz; X[q++] = rvx; X[q++] = rvz;
      for (const v of lab) X[q++] = v;
    }
    X.set(this.netIn || this.pose, q); q += P * 3; X.set(this.vel, q);
    // gating input: paw velocities, root velocity, path velocity at +0.5 s and +1 s, labels now and in 0.5 s
    const G = new Float32Array(net.ng); let g = 0;
    for (const pn of m.paws) { const j = this.ix[pn]; G[g++] = this.vel[j * 3]; G[g++] = this.vel[j * 3 + 1]; G[g++] = this.vel[j * 3 + 2]; }
    const [rvx, rvz] = toR(this.rootVel[0], this.rootVel[1]); G[g++] = rvx; G[g++] = rvz;
    const tI = (o) => offs.indexOf(o) * TS;
    G[g++] = X[tI(30) + 4]; G[g++] = X[tI(30) + 5]; G[g++] = X[tI(60) + 4]; G[g++] = X[tI(60) + 5];
    for (let l = 0; l < this.nL; l++) G[g++] = X[tI(0) + 6 + l];
    for (let l = 0; l < this.nL; l++) G[g++] = X[tI(30) + 6 + l];
    const Y = net.forward(G, X);
    for (let i = 0; i < Y.length; i++) if (!Number.isFinite(Y[i])) { this.failures = (this.failures || 0) + 1; this.reset(this.pos[0], this.pos[1], this.yaw); return; }
    // ---- outputs
    let r = 0; const nP = new Float32Array(P * 3), nV = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) nP[i] = Y[r++];
    for (let i = 0; i < P * 3; i++) nV[i] = Y[r++];
    let vRx = Y[r++], vRz = Y[r++], yawRate = clamp(Y[r++], -6, 6);
    const vm = Math.hypot(vRx, vRz); if (vm > 7) { vRx *= 7 / vm; vRz *= 7 / vm; }
    // standing still: with no input the network's root keeps creeping at about 0.06 m/s (dog scale; 26 cm in 5 s for
    // the dog), dragging planted paws along; that creep is removed (none below 0.07 m/s, fading up to 0.17 m/s), so the
    // animal settles and stays put while its pose keeps breathing and shifting. Real stops are faster and untouched.
    // (eased in and out over ~0.15 s, so starting an action or a move never snaps the body)
    const still = !des.moving && sinceJump > 1 ? 1 : 0; // rearing up included: it never carries the body forward
    this.stillW = (this.stillW ?? 0) + (still - (this.stillW ?? 0)) * (1 - Math.exp(-dt / 0.15));
    if (this.stillW > 1e-3 && !globalThis.MOVY_NO_STILL) {
      const k = 1 - this.stillW * (1 - clamp((vm - 0.07) / 0.1, 0, 1)); vRx *= k; vRz *= k;
      yawRate *= 1 - this.stillW * (1 - clamp((Math.abs(yawRate) - 0.1) / 0.2, 0, 1));
    }
    // root motion (root frame of t) -> world; the yaw follows the predicted turn rate
    const wvx = c * vRx + s * vRz, wvz = -s * vRx + c * vRz;
    const oldPos = this.pos.slice(), oldYaw = this.yaw;
    this.pos[0] += wvx * dt; this.pos[1] += wvz * dt; this.yaw = wrapA(this.yaw + yawRate * dt);
    this.rootVel = [wvx, wvz];
    const c1 = Math.cos(this.yaw), s1 = Math.sin(this.yaw);
    const toW1 = (x, z) => [c1 * x + s1 * z, -s1 * x + c1 * z];
    this.future = fut.map((o) => {
      const px = Y[r++], pz = Y[r++], fx = Y[r++], fz = Y[r++], vx = Y[r++], vz = Y[r++];
      const [wx, wz] = toW1(px, pz), [dx, dz] = toW1(fx, fz), [wvx2, wvz2] = toW1(vx, vz), dn = Math.hypot(dx, dz) || 1;
      return { x: this.pos[0] + wx, z: this.pos[1] + wz, dx: dx / dn, dz: dz / dn, vx: wvx2, vz: wvz2 };
    });
    this.contacts = [Y[r++], Y[r++], Y[r++], Y[r++]];
    if (this.style.bound) { // hopping: the right legs land BOUND_LAG steps after the left ones (front pair more staggered)
      this.contactHist.push(this.contacts.slice()); if (this.contactHist.length > 8) this.contactHist.shift();
      const ago = (n) => this.contactHist[Math.max(0, this.contactHist.length - 1 - n)];
      this.pawC = [this.contacts[0], ago(BOUND_LAG[0])[0], this.contacts[2], ago(BOUND_LAG[1])[2]];
    } else this.pawC = this.contacts;
    // contact weight for the rig (paw flattening, sole height): the network's contacts can swing from swing to stance in
    // one step; a short asymmetric filter (lands in ~25 ms, lifts in ~45 ms) keeps the paw's roll continuous
    for (let k = 0; k < 4; k++) { const c = clamp(this.pawC[k], 0, 1), up = c > this.pawS[k]; this.pawS[k] += (c - this.pawS[k]) * (1 - Math.exp(-dt / (up ? 0.025 : 0.045))); }
    // pose: average of the predicted pose and the previous pose advanced by the predicted velocity
    const prevW = this.toWorldPoseRaw(this.netIn || this.pose, oldPos, oldYaw);
    for (let j = 0; j < P; j++) {
      const wx = prevW[j * 3] + (c1 * nV[j * 3] + s1 * nV[j * 3 + 2]) * dt, wy = prevW[j * 3 + 1] + nV[j * 3 + 1] * dt, wz = prevW[j * 3 + 2] + (-s1 * nV[j * 3] + c1 * nV[j * 3 + 2]) * dt;
      const dx = wx - this.pos[0], dz = wz - this.pos[1], lx = c1 * dx - s1 * dz, lz = s1 * dx + c1 * dz;
      nP[j * 3] = lerp(lx, nP[j * 3], 0.5); nP[j * 3 + 1] = lerp(wy, nP[j * 3 + 1], 0.5); nP[j * 3 + 2] = lerp(lz, nP[j * 3 + 2], 0.5);
    }
    // keep the dog's bone lengths
    for (let j = 1; j < P; j++) {
      const p = this.parents[j], L = this.rest[j];
      let dx = nP[j * 3] - nP[p * 3], dy = nP[j * 3 + 1] - nP[p * 3 + 1], dz = nP[j * 3 + 2] - nP[p * 3 + 2]; const d = Math.hypot(dx, dy, dz);
      if (L < 1e-6) { nP[j * 3] = nP[p * 3]; nP[j * 3 + 1] = nP[p * 3 + 1]; nP[j * 3 + 2] = nP[p * 3 + 2]; continue; }
      if (d < 1e-6) continue;
      nP[j * 3] = nP[p * 3] + dx / d * L; nP[j * 3 + 1] = nP[p * 3 + 1] + dy / d * L; nP[j * 3 + 2] = nP[p * 3 + 2] + dz / d * L;
    }
    // (the network reads its own last pose, unblended: fed the blended one, it fought the offset and the legs shook)
    this.netIn = nP.slice();
    if (this.netBlend) {
      const B = this.netBlend, P3 = P * 3;
      if (!B.started) { B.started = true; B.off = new Float32Array(P3); B.offV = new Float32Array(P3); for (let i = 0; i < P3; i++) B.off[i] = B.from[i] - nP[i]; }
      let mx = 0; for (let i = 0; i < P3; i++) { const [x, v] = decay(B.off[i], B.offV[i], 0.2, dt); B.off[i] = x; B.offV[i] = v; nP[i] += x; mx = Math.max(mx, Math.abs(x)); }
      if (mx < 1e-4) this.netBlend = null;
    }
    this.lastPose = this.pose;
    this.pose = nP; this.vel = nV;
    if (this.style.bound) { this.poseHist.push(nP.slice()); if (this.poseHist.length > 8) this.poseHist.shift(); }
    this.hist.push({ x: this.pos[0], z: this.pos[1], yaw: this.yaw, vx: wvx, vz: wvz, lab: labelsAt(0) });
    if (this.hist.length > 61) this.hist.shift();
    this.speed = Math.hypot(wvx, wvz) * this.timeScale * this.scale; // world m/s (dog units x size, Froude-slowed time)
    this.world = this.plantPaws(this.toWorldPose(), dt / this.timeScale);
    if (this.proc) this.procPose(dt / this.timeScale);
  }
  // rabbit: its own gait for walking and running; the network's pose takes over (cross-faded) for the actions
  procPose(dtReal) {
    const sinceJump = this.clock - this.jumpAt, sinceRear = this.clock - this.rearAt;
    const acting = this.lie > 0.5 || this.lieS > 0.05 || (sinceJump >= 0 && sinceJump < 0.85) || (sinceRear >= 0 && sinceRear < 1.6);
    this.procW += ((acting ? 0 : 1) - this.procW) * (1 - Math.exp(-dtReal / 0.12));
    const Wp = this.proc.update(dtReal), Wn = this.world, k = this.procW;
    if (k < 0.05) this.proc.plantAll(Wn); // keep the gait's paws where the network put them, to blend back without a jump
    const out = new Float32Array(Wn.length);
    for (let i = 0; i < out.length; i++) out[i] = Wn[i] + (Wp[i] - Wn[i]) * k;
    this.world = out;
    this.pawC = this.pawC.map((c, i) => c + (this.proc.contacts[i] - c) * k);
  }
  // ---------------------------------------------------------------- motion matching (real recorded dog motion)
  // one 60 Hz step (in the animal's own clock): the player's path is a "simulation" point on a spring toward the wanted
  // velocity and facing; the animal plays its recording, moves to a better-matching recorded moment when one is found
  // (ten searches a second, at once when the input changes sharply), the move blended away over ~0.1 s, and is pulled
  // gently toward the simulation so it answers the stick without drifting from it
  mmStep(dt, des, labelsAt) {
    const M = this.moves, P = this.P;
    let mm = this.mm;
    if (!mm) mm = this.mm = { f: M.standFrame, mir: 0, t: 1, off: new Float32Array(P * 3), offV: new Float32Array(P * 3), out: null, outV: new Float32Array(P * 3),
      q: new Float32Array(DOG_D), lastV: [0, 0], lastYaw: this.yaw, tmp: new Float32Array(P * 3), tmp2: new Float32Array(P * 3), hl: 0.1, lastSwitch: -1, sim: null };
    if (!this.mmActive) {
      // (re)entering, at the start or after an action: carry on from the pose the body has now
      mm.sim = { x: this.pos[0], z: this.pos[1], vx: this.rootVel[0], vz: this.rootVel[1], ax: 0, az: 0, yaw: this.yaw };
      // (the joints keep the speed they had: started from rest, the legs jerked as a leap's landing handed over)
      mm.out = this.pose.slice(); if (this.lastPose) for (let i = 0; i < P * 3; i++) mm.outV[i] = (this.pose[i] - this.lastPose[i]) / dt; else mm.outV.fill(0);
      mm.t = 1; mm.enter = true; this.mmActive = true; this.netBlend = null; this.netIn = null;
    }
    const sim = mm.sim;
    const springV = (st, tv, hl, h) => { const om = 2 / hl, e = Math.exp(-om * h), jx = st.vx - tv[0], jz = st.vz - tv[1], j1x = st.ax + jx * om, j1z = st.az + jz * om;
      st.vx = e * (jx + j1x * h) + tv[0]; st.vz = e * (jz + j1z * h) + tv[1]; st.ax = e * (st.ax - j1x * om * h); st.az = e * (st.az - j1z * om * h); };
    const hl = des.moving ? 0.25 : 0.3, yawK = (h) => 1 - Math.exp(-h * 5);
    springV(sim, des.v, hl, dt); sim.x += sim.vx * dt; sim.z += sim.vz * dt; sim.yaw = wrapA(sim.yaw + wrapA(des.yaw - sim.yaw) * yawK(dt));
    { const dx = sim.x - this.pos[0], dz = sim.z - this.pos[1], d = Math.hypot(dx, dz), mx = 0.3; if (d > mx) { sim.x = this.pos[0] + dx / d * mx; sim.z = this.pos[1] + dz / d * mx; } }
    // the wanted path from the simulation, 1/3, 2/3 and 1 s ahead (and the network's future, for a hand-over)
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw), path = [], fut = [], st = { ...sim };
    for (let h = 1; h <= 60; h++) {
      springV(st, des.v, hl, 1 / 60); st.x += st.vx / 60; st.z += st.vz / 60; st.yaw = wrapA(st.yaw + wrapA(des.yaw - st.yaw) * yawK(1 / 60));
      if (DOG_HORIZON.includes(h)) { const px = st.x - this.pos[0], pz = st.z - this.pos[1]; path.push({ x: c * px - s * pz, z: s * px + c * pz, yaw: wrapA(st.yaw - this.yaw) }); }
      if (h % 10 === 0) fut.push({ x: st.x, z: st.z, dx: Math.sin(st.yaw), dz: Math.cos(st.yaw), vx: st.vx, vz: st.vz });
    }
    // search
    mm.t += dt;
    const sharp = Math.hypot(des.v[0] - mm.lastV[0], des.v[1] - mm.lastV[1]) > 0.35 || Math.abs(wrapA(des.yaw - mm.lastYaw)) > 0.35;
    if (mm.enter || mm.t >= 0.1 || mm.f >= M.clipEnd[mm.f] - 1 || sharp) {
      mm.t = 0; mm.lastV = des.v.slice(); mm.lastYaw = des.yaw;
      const q = dogQuery(this.pose, this.vel, this.ix, path, mm.q), sp = Math.hypot(des.v[0], des.v[1]);
      // (never frames about to go much faster than asked: the first strides of a gallop fit a walk or a stand well)
      const maxFut = !des.moving ? 0.7 : sp > 3 ? Infinity : sp * 1.4 + 0.3;
      let [bf, bm, bc] = M.search(q, mm.enter ? null : [mm.f, mm.mir], maxFut);
      if (bf < 0) [bf, bm, bc] = M.search(q, mm.enter ? null : [mm.f, mm.mir]);
      const cur = !mm.enter && M.ok[mm.f] && M.futMax[mm.f] <= maxFut ? M.costOf(q, mm.f, mm.mir) : Infinity;
      if (bf >= 0 && (cur === Infinity || (bc < cur * 0.85 - 0.05 && this.clock - mm.lastSwitch >= 0.2))) {
        mm.lastSwitch = this.clock;
        // inertialization: the old pose's offset from the new one, and its velocity, decay on a critically damped spring
        const nw = M.pose(bf, bm, mm.tmp), nx = M.pose(Math.min(bf + 1, M.clipEnd[bf]), bm, mm.tmp2);
        for (let i = 0; i < P * 3; i++) { mm.off[i] = mm.out[i] - nw[i]; mm.offV[i] = mm.outV[i] - (nx[i] - nw[i]) * 60; }
        mm.hl = mm.enter ? 0.18 : 0.1; mm.f = bf; mm.mir = bm;
      }
      mm.enter = false;
    }
    // play on: the recording's root motion, pulled toward the simulation (position half-life ~0.2 s, facing ~0.15 s)
    const [dx, dz, dy] = M.rootDelta(mm.f, mm.mir), oldPos = this.pos.slice(), oldYaw = this.yaw, oldPose = this.pose;
    this.pos[0] += c * dx + s * dz; this.pos[1] += -s * dx + c * dz; this.yaw = wrapA(this.yaw + dy);
    const kp = 1 - Math.exp(-dt / 0.2), ky = 1 - Math.exp(-dt / 0.15);
    this.pos[0] += (sim.x - this.pos[0]) * kp; this.pos[1] += (sim.z - this.pos[1]) * kp; this.yaw = wrapA(this.yaw + wrapA(sim.yaw - this.yaw) * ky);
    if (mm.f < M.clipEnd[mm.f]) mm.f++;
    const base = M.pose(mm.f, mm.mir, mm.tmp), out = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) { const [x, v] = decay(mm.off[i], mm.offV[i], mm.hl, dt); mm.off[i] = x; mm.offV[i] = v; out[i] = base[i] + x; }
    for (let j = 1; j < P; j++) {
      const p = this.parents[j], L = this.rest[j], ax = out[j * 3] - out[p * 3], ay = out[j * 3 + 1] - out[p * 3 + 1], az = out[j * 3 + 2] - out[p * 3 + 2], d = Math.hypot(ax, ay, az);
      if (d > 1e-6) { out[j * 3] = out[p * 3] + ax / d * L; out[j * 3 + 1] = out[p * 3 + 1] + ay / d * L; out[j * 3 + 2] = out[p * 3 + 2] + az / d * L; }
    }
    for (let i = 0; i < P * 3; i++) mm.outV[i] = (out[i] - mm.out[i]) / dt;
    // (the blends between recordings start from the pose before the levelling below: started from the levelled one, each
    // move to a new recording applied the levelling twice for a moment - a small jolt at every move)
    mm.prevOut = mm.out; mm.out = out.slice();
    // level on average: the recorded dog carries its body rolled ~4 degrees to one side on the whole (standing and
    // walking; the network, trained on both mirror images, stands level), which read as a crooked animal. The slow
    // average roll of the hips and shoulders (over ~1 s moving, ~0.1 s standing, as the recorded dog shifts its weight) is
    // taken out, about the ground under the body; the roll that comes and goes with each step stays.
    // (hips and shoulders apart, blended along the body: the recordings roll them by different amounts)
    // (each measured as the rig frames the body: the left-right line made square to the spine, Hips -> Spine1 for the
    // hips, Spine1 -> Neck for the shoulders; a sideways curve of the back otherwise left the pelvis rolled 3-5 degrees)
    if (!globalThis.MOVY_NO_ROLL) { const ix = this.ix, k = 1 - Math.exp(-dt / lerp(0.8, 0.4, this.stillW ?? 0)), J = (j) => [out[j * 3], out[j * 3 + 1], out[j * 3 + 2]];
      const rl = (l, r, a, b) => { const L = J(l), R = J(r), A = J(a), B = J(b), f = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], fl = Math.hypot(...f) || 1;
        const s = [L[0] - R[0], L[1] - R[1], L[2] - R[2]], d = (s[0] * f[0] + s[1] * f[1] + s[2] * f[2]) / (fl * fl), q = [s[0] - f[0] * d, s[1] - f[1] * d, s[2] - f[2] * d];
        return Math.atan2(q[1], Math.hypot(q[0], q[2]) * Math.sign(q[0] || 1)); };
      const rH = rl(ix.LeftUpLeg, ix.RightUpLeg, ix.Hips, ix.Spine1), rF = rl(ix.LeftShoulder, ix.RightShoulder, ix.Spine1, ix.Neck);
      // (the slow average, then a critically damped spring toward it: corrected at once, the levelling itself shook the
      // spine, head and tail - their jerk up 40%)
      mm.avgH = (mm.avgH ?? rH) + (rH - (mm.avgH ?? rH)) * k; mm.avgF = (mm.avgF ?? rF) + (rF - (mm.avgF ?? rF)) * k;
      const spr = (x, v, tgt) => { const om = 2 / 0.35, e = Math.exp(-om * dt), j = x - tgt, j1 = v + j * om; return [tgt + e * (j + j1 * dt), e * (v - j1 * om * dt)]; };
      [mm.rollH, mm.rollHV] = spr(mm.rollH ?? mm.avgH, mm.rollHV ?? 0, mm.avgH); [mm.rollF, mm.rollFV] = spr(mm.rollF ?? mm.avgF, mm.rollFV ?? 0, mm.avgF);
      const zH = 0.5 * (out[ix.LeftUpLeg * 3 + 2] + out[ix.RightUpLeg * 3 + 2]), zF = 0.5 * (out[ix.LeftArm * 3 + 2] + out[ix.RightArm * 3 + 2]), dz = zF - zH || 1;
      for (let j = 0; j < P; j++) {
        const u = clamp((out[j * 3 + 2] - zH) / dz, 0, 1), a = -lerp(mm.rollH, mm.rollF, u), cr = Math.cos(a), sr = Math.sin(a), x = out[j * 3], y = out[j * 3 + 1];
        out[j * 3] = cr * x - sr * y; out[j * 3 + 1] = sr * x + cr * y;
      } }
    // joint velocities as the network has them (world motion in the new body frame), for the network's hand-over
    const pw = this.toWorldPoseRaw(oldPose, oldPos, oldYaw), nw = this.toWorldPoseRaw(out, this.pos, this.yaw), c1 = Math.cos(this.yaw), s1 = Math.sin(this.yaw), vel = new Float32Array(P * 3);
    for (let j = 0; j < P; j++) { const vx = (nw[j * 3] - pw[j * 3]) / dt, vz = (nw[j * 3 + 2] - pw[j * 3 + 2]) / dt; vel[j * 3] = c1 * vx - s1 * vz; vel[j * 3 + 1] = (nw[j * 3 + 1] - pw[j * 3 + 1]) / dt; vel[j * 3 + 2] = s1 * vx + c1 * vz; }
    this.pose = out; this.vel = vel;
    // contacts: the recording's, softened over +-3 frames (on/off flags; the network's rise and fall over a few frames,
    // and the paw planting and the rig's sole roll are tuned to that)
    { const cs = [0, 0, 0, 0]; let n = 0; const c0 = M.db.meta.clips[M.clipOf[mm.f]][0], e0 = M.clipEnd[mm.f];
      for (let k = -3; k <= 3; k++) { const g = Math.min(e0, Math.max(c0, mm.f + k)), cc = M.contacts(g, mm.mir); for (let i = 0; i < 4; i++) cs[i] += cc[i]; n++; }
      this.contacts = cs.map((v) => v / n); this.pawC = this.contacts; }
    for (let k = 0; k < 4; k++) { const cc = clamp(this.pawC[k], 0, 1), up = cc > this.pawS[k]; this.pawS[k] += (cc - this.pawS[k]) * (1 - Math.exp(-dt / (up ? 0.025 : 0.045))); }
    const wvx = (this.pos[0] - oldPos[0]) / dt, wvz = (this.pos[1] - oldPos[1]) / dt;
    this.rootVel = [wvx, wvz]; this.future = fut;
    this.hist.push({ x: this.pos[0], z: this.pos[1], yaw: this.yaw, vx: wvx, vz: wvz, lab: labelsAt(0) }); if (this.hist.length > 61) this.hist.shift();
    this.stillW = (this.stillW ?? 0) + ((des.moving ? 0 : 1) - (this.stillW ?? 0)) * (1 - Math.exp(-dt / 0.15));
    this.speed = Math.hypot(wvx, wvz) * this.timeScale * this.scale;
    this.world = this.plantPaws(this.toWorldPose(), dt / this.timeScale);
    if (this.proc) this.procPose(dt / this.timeScale);
  }
  toWorldPoseRaw(pose, pos, yaw) {
    const c = Math.cos(yaw), s = Math.sin(yaw), out = new Float32Array(this.P * 3);
    for (let j = 0; j < this.P; j++) { const x = pose[j * 3], z = pose[j * 3 + 2]; out[j * 3] = pos[0] + c * x + s * z; out[j * 3 + 1] = pose[j * 3 + 1]; out[j * 3 + 2] = pos[1] - s * x + c * z; }
    return out;
  }
  // species-proportioned world joints: scale about the root, re-length bones by body part, plant on the ground
  // root-frame pose re-lengthed bone by bone, pitched about the hips so a species' front and hind paws stand level
  localPose(pose) {
    const P = this.P, S = this.scale, lp = new Float32Array(P * 3);
    lp[0] = pose[0] * S; lp[1] = pose[1] * S; lp[2] = pose[2] * S;
    for (let j = 1; j < P; j++) {
      const p = this.parents[j], dx = pose[j * 3] - pose[p * 3], dy = pose[j * 3 + 1] - pose[p * 3 + 1], dz = pose[j * 3 + 2] - pose[p * 3 + 2], k = S * this.boneK[j];
      lp[j * 3] = lp[p * 3] + dx * k; lp[j * 3 + 1] = lp[p * 3 + 1] + dy * k; lp[j * 3 + 2] = lp[p * 3 + 2] + dz * k;
    }
    if (this.style.bound) { // hopping gait: each pair of legs moves together, the right leg BOUND_LAG steps behind the left
      [['Arm', ['ForeArm', 'Hand', 'HandEnd'], BOUND_LAG[0]], ['UpLeg', ['Leg', 'Foot', 'FootEnd'], BOUND_LAG[1]]].forEach(([root, chain, lag]) => {
        const H = this.poseHist || [], src = H.length ? H[Math.max(0, H.length - 1 - lag)] : pose, lr = this.ix['Left' + root], rr = this.ix['Right' + root] * 3;
        let prev = lr;
        for (const n of chain) {
          const l = this.ix['Left' + n], r = this.ix['Right' + n] * 3, pl = this.parents[l], k = S * this.boneK[l];
          // the delayed left segment, mirrored across the body (x), hung from the right joint above it
          const dx = (src[l * 3] - src[pl * 3]) * k, dy = (src[l * 3 + 1] - src[pl * 3 + 1]) * k, dz = (src[l * 3 + 2] - src[pl * 3 + 2]) * k;
          const rp = prev === lr ? rr : this.ix['Right' + chain[chain.indexOf(n) - 1]] * 3;
          lp[r] = lp[rp] - dx; lp[r + 1] = lp[rp + 1] + dy; lp[r + 2] = lp[rp + 2] + dz; prev = l;
        }
      });
    }
    if (this.pitch) {
      const c = Math.cos(this.pitch), s = Math.sin(this.pitch), py = lp[1], pz = lp[2];
      for (let j = 0; j < P; j++) { const y = lp[j * 3 + 1] - py, z = lp[j * 3 + 2] - pz; lp[j * 3 + 1] = py + y * c + z * s; lp[j * 3 + 2] = pz - y * s + z * c; }
    }
    return lp;
  }
  toWorldPose() {
    const P = this.P, c = Math.cos(this.yaw), s = Math.sin(this.yaw), S = this.scale, lp = this.localPose(this.pose);
    // ground: the lowest paw that the network says is in contact sits on the floor (smoothed)
    let low = Infinity; this.net.meta.paws.forEach((pn, i) => { const y = lp[this.ix[pn] * 3 + 1]; if (this.pawC[i] > 0.5) low = Math.min(low, y); });
    if (low === Infinity) { let mn = Infinity; for (const pn of this.net.meta.paws) mn = Math.min(mn, lp[this.ix[pn] * 3 + 1]); low = Math.min(mn, this.ground + 0.0); }
    const pawR = this.model ? this.model.pawR : 0.012 * S;
    this.ground += (low - pawR - this.ground) * 0.25;
    const out = new Float32Array(P * 3), wx = this.pos[0] * S, wz = this.pos[1] * S;
    for (let j = 0; j < P; j++) { const x = lp[j * 3], z = lp[j * 3 + 2]; out[j * 3] = wx + c * x + s * z; out[j * 3 + 1] = lp[j * 3 + 1] - this.ground; out[j * 3 + 2] = wz - s * x + c * z; }
    return out;
  }
  // paw planting: a paw the network marks as in contact stays where it landed, sliding only when it falls more than
  // maxLag behind the network's paw or the leg cannot reach it; the leg is re-solved with two-bone IK. On lift-off the
  // remaining offset fades out while the paw is already moving fast, so nothing pops.
  plantPaws(w, dt) {
    const chains = [['LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHandEnd'], ['RightArm', 'RightForeArm', 'RightHand', 'RightHandEnd'],
      ['LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftFootEnd'], ['RightUpLeg', 'RightLeg', 'RightFoot', 'RightFootEnd']];
    const G = (j) => [w[j * 3], w[j * 3 + 1], w[j * 3 + 2]], Set3 = (j, v) => { w[j * 3] = v[0]; w[j * 3 + 1] = v[1]; w[j * 3 + 2] = v[2]; };
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], len = (a) => Math.hypot(a[0], a[1], a[2]);
    const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k], maxLag = (globalThis.MOVY_MAXLAG ?? 0.2) * this.scale;
    // Turning, the network often keeps a paw marked as planted while the body swings round over it (from a stand or
    // in a reversal: the front legs stood frozen 18-28% of a standing turn, the body pivoting on them, then slid).
    // A planted paw that falls stepLag behind the network's while the body turns takes a quick step instead: it lifts
    // on an arc and lands where the network's paw is (~0.2 s), never both of a pair at once
    const yr = this.plantYaw === undefined ? 0 : Math.abs(Math.atan2(Math.sin(this.yaw - this.plantYaw), Math.cos(this.yaw - this.plantYaw))) / Math.max(dt, 1e-4);
    const yrs = this.plantYaw === undefined ? 0 : Math.atan2(Math.sin(this.yaw - this.plantYaw), Math.cos(this.yaw - this.plantYaw)) / Math.max(dt, 1e-4);
    this.plantYaw = this.yaw;
    // turn foot placement: a swinging paw aims for where it belongs once the body has turned on (yaw rate x turnLead),
    // so it reaches out into the turn and lands there; the network's own swings march in place under a pivoting body
    // (not with motion matching: the recorded steps already turn as a real dog's do)
    const turnLead = this.style.turnLead ?? 0.2, cxw = this.pos[0] * this.scale, czw = this.pos[1] * this.scale;
    const dl = this.mmActive ? 0 : clamp(yrs * turnLead, -0.45, 0.45), cdl = Math.cos(dl), sdl = Math.sin(dl);
    const stepLag = (this.style.stepLag ?? 0.06) * this.scale, lift = 0.07 * this.scale, dur = 0.2, dragLag = 0.75 * maxLag;
    const swingClear = (this.style.swingClear ?? 0.07) * this.scale, pawR = this.model ? this.model.pawR : 0.012 * this.scale;
    if (this.pawC === this.contacts) this.pawC = this.contacts.slice();
    // track width (style.track): trotting and galloping, each paw moves toward (or away from) the body's midline, the
    // leg re-solved below; walking keeps the network's own width
    const tk = this.style.track ?? 1, ds = this.speed / Math.max(1e-6, this.scale * this.timeScale), tw = (1 - tk) * clamp((ds - 0.7) / 0.8, 0, 1);
    if (tw) {
      const lx = Math.cos(this.yaw), lz = -Math.sin(this.yaw), cx = this.pos[0] * this.scale, cz = this.pos[1] * this.scale;
      for (const names of chains) {
        const pw = this.ix[names[3]], lat = (w[pw * 3] - cx) * lx + (w[pw * 3 + 2] - cz) * lz, sh = -lat * tw;
        for (const n of [names[2], names[3]]) { const j = this.ix[n]; w[j * 3] += lx * sh; w[j * 3 + 2] += lz * sh; }
      }
    }
    chains.forEach((names, k) => {
      const [u, kn, an, pw] = names.map((n) => this.ix[n]), L = this.locks[k], p = G(pw);
      let c = this.pawC[k], up = 0;
      const A = G(u), Kp = G(kn), An0 = G(an), l1 = len(sub(Kp, A)), l2 = len(sub(An0, Kp)), reach = (l1 + l2) * 0.995;
      const RX = p[0] - cxw, RZ = p[2] - czw, leadT = [cdl * RX + sdl * RZ - RX, 0, -sdl * RX + cdl * RZ - RZ];
      if (!L.lead) L.lead = [0, 0, 0];
      if (L.re) {
        // stepping: from where it stood to the network's paw, on an arc; the rig sees it lifted
        L.re.u = Math.min(1, L.re.u + dt / dur); const e = L.re.u * L.re.u * (3 - 2 * L.re.u);
        L.p = [lerp(L.re.from[0], p[0] + leadT[0], e), p[1], lerp(L.re.from[2], p[2] + leadT[2], e)]; up = lift * Math.sin(Math.PI * L.re.u);
        c = Math.min(c, 1 - Math.sin(Math.PI * L.re.u)); this.pawC[k] = c;
        if (L.re.u >= 1) { L.re = null; L.p = add(p, leadT); L.p[1] = p[1]; L.since = 0; L.lead = [0, 0, 0]; }
      } else {
        if (L.rel) { L.relT = (L.relT || 0) + dt; if (c < 0.35 || L.relT > 0.3) { L.rel = false; L.relT = 0; } else { c = Math.min(c, 0.3); this.pawC[k] = c; } }
        if (!L.on && !L.rel && c > 0.5) { L.on = true; L.p = add(p, L.lead); L.p[1] = p[1]; L.since = 0; }
        else if (L.on && c < 0.35) { L.on = false; L.off = sub(L.p, p); }
        if (L.on) {
          L.since = (L.since || 0) + dt;
          const dx = p[0] - L.p[0], dz = p[2] - L.p[2], d = Math.hypot(dx, dz), mate = this.locks[k ^ 1];
          // (only a paw that is stuck: planted over half a second while the body turns, or left far behind; firing on
          // every lag, it added ~one step to every one of the network's own in a turn and the dog hopped about)
          const stuck = (L.since > 0.5 && d > stepLag) || d > 2.5 * stepLag;
          // (style.stepTurn: species whose network legs can stall in a turn - the dog's own turning steps are the data's)
          if (stuck && this.style.stepTurn !== undefined && yr > this.style.stepTurn && !mate.re && (mate.on || this.pawC[k ^ 1] > 0.5)) L.re = { u: 0, from: L.p.slice() };
          // a planted paw the body has moved away from is lifted and placed, not dragged over the ground (dragged paws
          // were 40-70% of the paw slide in turns), and so is one the straightened leg can no longer reach (it was pulled
          // along); only if its mate is not stepping too, else it slides as before
          else if (!globalThis.MOVY_NO_RESTEP && (d > dragLag || len(sub(add(An0, sub(L.p, p)), A)) > reach)) {
            // late in the stance (the network about to lift it) the paw just lifts off early and follows the network's
            // own swing; earlier, it takes a quick step - a quick step for each, it added a step to most of the network's
            if (c < 0.8 || mate.re) { L.on = false; L.rel = true; L.off = sub(L.p, p); }
            else L.re = { u: 0, from: L.p.slice() };
          }
          else { if (d > maxLag) { const f = 1 - maxLag / d; L.p[0] += dx * f; L.p[2] += dz * f; } L.p[1] = p[1]; }
        }
        else L.p = add(p, L.off);
      }
      // swing clearance: a paw swinging forward (moving fast over the ground, not planted) clears it by swingClear, so it
      // lifts and is placed rather than skimming the floor (the network's swings can stay within 1-4 cm of the ground)
      const vh = L.pp ? Math.hypot(p[0] - L.pp[0], p[2] - L.pp[2]) / Math.max(dt, 1e-4) / this.scale : 0; L.pp = p.slice();
      const sw = !L.on && !L.re ? Math.max(L.rel ? 0.5 : 0, clamp((vh - 0.4) / 0.8, 0, 1)) : 0, clr = Math.max(0, swingClear * sw * sw * (3 - 2 * sw) - (p[1] - pawR));
      L.up = (L.up || 0) + (clr - (L.up || 0)) * Math.min(1, dt / 0.035);
      if (!L.re && L.up > 1e-4 && !globalThis.MOVY_NO_LIFT) up = L.up;
      if (!L.on && !L.re) { const kl = Math.min(1, dt / 0.06); L.lead[0] += (leadT[0] - L.lead[0]) * kl; L.lead[2] += (leadT[2] - L.lead[2]) * kl; }
      const ld = L.re ? 0 : 1 - L.w, hasLead = ld > 1e-3 && Math.abs(L.lead[0]) + Math.abs(L.lead[2]) > 1e-5;
      const goal = L.on || L.re ? 1 : 0; L.w += (goal - L.w) * (1 - Math.exp(-dt / (L.on ? 0.02 : 0.07)));
      if ((L.w < 1e-3 && !up && !hasLead) || !L.p) return;
      let delta = mul(sub(L.p, p), L.w); if (hasLead) { delta[0] += L.lead[0] * ld; delta[2] += L.lead[2] * ld; }
      // keep the wrist/ankle within reach of the shoulder/hip: shorten the correction (and let the plant slide) if needed
      if (len(sub(add(An0, delta), A)) > reach) {
        let lo = 0, hi = 1; for (let it = 0; it < 14; it++) { const m = (lo + hi) / 2; if (len(sub(add(An0, mul(delta, m)), A)) > reach) hi = m; else lo = m; }
        delta = mul(delta, lo); if (L.on && L.w > 0.5) { L.p[0] = p[0] + delta[0] / L.w; L.p[2] = p[2] + delta[2] / L.w; }
      }
      if (up) delta[1] += L.re ? up * L.w : up;
      const An = add(An0, delta);
      Set3(pw, add(p, delta)); Set3(an, An);
      // re-solve the knee/elbow: keep segment lengths, bend toward where it was
      const d = sub(An, A), dist = Math.min(Math.max(len(d), Math.abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4);
      const dn = d.map((v) => v / (len(d) || 1)), a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
      const pole = sub(Kp, A), pd = pole[0] * dn[0] + pole[1] * dn[1] + pole[2] * dn[2], pp = sub(pole, dn.map((v) => v * pd)), pn = len(pp) || 1;
      Set3(kn, [A[0] + dn[0] * a + pp[0] / pn * h, A[1] + dn[1] * a + pp[1] / pn * h, A[2] + dn[2] * a + pp[2] / pn * h]);
    });
    return w;
  }
  get target() { const w = this.world, h = this.ix.Spine1; return new this.THREE.Vector3(w[h * 3], this.model ? this.model.hips * 0.9 : Math.max(this.sp.hip, this.sp.sh) * 0.9, w[h * 3 + 2]); }
  // ---------------------------------------------------------------- body
  buildBody() {
    const T = this.THREE, sp = this.sp;
    const mat = (c, r = 0.85, extra = {}) => new T.MeshStandardMaterial({ color: c, roughness: r, ...extra });
    this.mBody = mat(sp.col[0]); this.mBelly = mat(sp.col[1]); this.mDark = mat(sp.col[2], 0.5); this.mEye = mat('#0d0a08', 0.2);
    this.mFoot = sp.hooves ? mat(sp.hooves, 0.6) : sp.socks ? mat(sp.socks) : this.mBody;
    this.sphere = new T.SphereGeometry(1, 22, 16); this.capsule = new T.CapsuleGeometry(1, 1, 8, 14); this.cone = new T.ConeGeometry(1, 1, 14);
    const mesh = (geo, m) => { const o = new T.Mesh(geo, m); o.castShadow = true; o.receiveShadow = true; this.root.add(o); return o; };
    this.bodyParts = { hip: mesh(this.sphere, this.mBody), mid: mesh(this.capsule, this.mBody), chest: mesh(this.sphere, this.mBody), belly: mesh(this.capsule, this.mBelly), front: mesh(this.sphere, this.mBelly) };
    this.neck = mesh(this.capsule, this.mBody); this.skull = mesh(this.sphere, this.mBody); this.snout = mesh(this.capsule, sp.trunk ? this.mBody : this.mBelly);
    this.nose = mesh(this.sphere, this.mDark); this.eyes = [0, 1].map(() => mesh(this.sphere, this.mEye));
    this.ears = [0, 1].map(() => mesh(sp.ears === 'floppy' ? this.capsule : sp.ears === 'elephant' || sp.ears === 'round' ? this.sphere : this.cone, this.mBody));
    this.legs = ['Left', 'Right'].flatMap((side) => [['Arm', 'ForeArm', 'Hand', 'HandEnd'], ['UpLeg', 'Leg', 'Foot', 'FootEnd']].map((ch) => ({ pts: ch.map((n) => this.ix[side + n]), segs: [0, 1, 2].map((k) => mesh(this.capsule, k === 2 ? this.mFoot : this.mBody)), pad: mesh(this.sphere, sp.hooves || sp.socks ? this.mFoot : sp.column ? this.mBody : this.mDark), front: ch[0] === 'Arm' })));
    this.tailN = sp.tail[3] === 'stub' || sp.tail[3] === 'puff' ? 2 : 6;
    this.tail = Array.from({ length: this.tailN }, (_, k) => mesh(sp.tail[3] === 'puff' ? this.sphere : this.capsule, (sp.tail[4] && k === this.tailN - 1) ? mat(sp.tail[4]) : sp.tail[3] === 'hair' ? mat(sp.mane || sp.col[2], 0.95) : this.mBody));
    if (sp.mane) this.mane = [0, 1, 2, 3].map(() => mesh(this.sphere, mat(sp.mane, 0.95)));
    if (sp.maneHead) this.maneHead = mesh(this.sphere, mat(sp.maneHead, 0.95));
    if (sp.antlers) this.antlers = Array.from({ length: 8 }, () => mesh(this.capsule, mat(sp.antlers, 0.7)));
    if (sp.trunk) this.trunk = Array.from({ length: 6 }, () => mesh(this.capsule, this.mBody));
    if (sp.tusks) this.tusks = [0, 1].map(() => mesh(this.capsule, mat(sp.tusks, 0.4)));
  }
  render(A, B, f, dt) {
    if (this.model) { const W = this.interp(A, B, f, this.Wi); if (!globalThis.SOMA_ANIMAL_REST) { this.model.apply(W, this.ix, this.netRest, this.pawW, dt); this.model.body?.update(this.pawW, this.speed, dt); } return; }
    const T = this.THREE, V = (x, y, z) => new T.Vector3(x, y, z), sp = this.sp, Wp = this.interp(A, B, f, this.Wp || (this.Wp = new Float32Array(A.length)));
    const J = (n) => { const i = this.ix[n] * 3; return V(Wp[i], Wp[i + 1], Wp[i + 2]); };
    const limb = (o, a, b, r, flat = 1) => { const d = b.clone().sub(a), len = Math.max(1e-4, d.length()); o.position.copy(a).add(b).multiplyScalar(0.5); o.quaternion.setFromUnitVectors(V(0, 1, 0), d.multiplyScalar(1 / len)); o.scale.set(r, (len + 1.4 * r) / 3, r * flat); };
    const blob = (o, p, rx, ry, rz, dir, up) => { o.position.copy(p); o.scale.set(rx, ry, rz); const z = dir.clone().normalize(), x = up.clone().cross(z).normalize(), y = z.clone().cross(x); o.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x, y, z)); };
    const hips = J('Hips'), head = J('Head'), headEnd = J('HeadEnd');
    const lS = J('LeftShoulder'), rS = J('RightShoulder'), lH = J('LeftUpLeg'), rH = J('RightUpLeg'), withers = lS.clone().add(rS).multiplyScalar(0.5);
    const { sF, sU, sX } = this.spineFrame(hips, lS, rS, lH, rH), D = this.dims;
    const at = (o, off) => o.clone().addScaledVector(sF, off[0]).addScaledVector(sU, off[1]).addScaledVector(sX, off[2]);
    const chestC = at(withers, D.chestOff), hipC = at(hips, D.hipOff);
    const fwd = chestC.clone().sub(hipC).normalize(), up = sU.clone().addScaledVector(fwd, -sU.dot(fwd)).normalize();
    const breath = 1 + 0.02 * Math.sin(this.clock * 2 * Math.PI * (0.3 + 0.6 * Math.min(1, this.speed / sp.speeds[2])));
    const B0 = this.bodyParts;
    blob(B0.hip, hipC, D.rx, D.ry, D.rz, fwd, up); blob(B0.chest, chestC, D.cx * breath, D.cy * breath, D.cz, fwd, up);
    limb(B0.mid, hipC, chestC, Math.min(D.ry, D.cy) * 0.95 * breath); B0.mid.scale.x = (D.rx + D.cx) / 2 * breath;
    const bellyA = hipC.clone().addScaledVector(up, -D.ry * 0.35), bellyB = chestC.clone().addScaledVector(up, -D.cy * 0.42); limb(B0.belly, bellyA, bellyB, (D.ry + D.cy) * 0.3);
    blob(B0.front, chestC.clone().addScaledVector(fwd, D.cz * 0.6).addScaledVector(up, -D.cy * 0.18), D.cx * 0.72, D.cy * 0.7, D.cz * 0.42, fwd, up);
    // neck & head
    const neckBase = J('Neck').lerp(chestC, 0.3);
    const hr = sp.head[0], hl = sp.head[1], hw = sp.head[2];
    const hDir = headEnd.clone().sub(head).normalize(), hUp = up.clone().sub(hDir.clone().multiplyScalar(up.dot(hDir))).normalize(), hSide = hDir.clone().cross(hUp).normalize();
    const skullP = head.clone().addScaledVector(hUp, hr * 0.15);
    limb(this.neck, neckBase, skullP, (D.cx * 0.5 + hr * 0.5) * 0.75);
    blob(this.skull, skullP, hr, hr * 0.92, hr * 1.1, hDir, hUp);
    const snA = skullP.clone().addScaledVector(hDir, hr * 0.5).addScaledVector(hUp, -hr * 0.2), snB = snA.clone().addScaledVector(hDir, hl * 0.85);
    limb(this.snout, snA, snB, hw);
    this.nose.position.copy(snB).addScaledVector(hDir, hw * 0.5); this.nose.scale.setScalar(hw * 0.45); this.nose.visible = !sp.trunk;
    this.eyes.forEach((o, k) => { o.position.copy(skullP).addScaledVector(hDir, hr * 0.62).addScaledVector(hSide, (k ? 1 : -1) * hr * 0.55).addScaledVector(hUp, hr * 0.22); o.scale.setScalar(hr * 0.13); });
    this.ears.forEach((o, k) => {
      const sgn = k ? 1 : -1, es = sp.earSize, base = skullP.clone().addScaledVector(hSide, sgn * hr * 0.55).addScaledVector(hUp, hr * 0.7);
      if (sp.ears === 'floppy') { const tip = base.clone().addScaledVector(hSide, sgn * es * 0.35).addScaledVector(hUp, -es * 0.9); limb(o, base, tip, es * 0.32, 0.4); }
      else if (sp.ears === 'elephant') { blob(o, skullP.clone().addScaledVector(hSide, sgn * hr).addScaledVector(hDir, -hr * 0.3), es * 0.6, es * 0.75, es * 0.15, hSide.clone().multiplyScalar(sgn), hUp); }
      else if (sp.ears === 'round') { blob(o, base, es, es * 0.85, es * 0.5, hDir, hUp); }
      else { const dir = hUp.clone().addScaledVector(hSide, sgn * 0.35).addScaledVector(hDir, sp.ears === 'long' ? -0.45 : -0.2).normalize(); o.position.copy(base).addScaledVector(dir, es * 0.5); o.scale.set(es * (sp.ears === 'oval' ? 0.32 : 0.28), es, es * (sp.ears === 'long' ? 0.15 : 0.18)); o.quaternion.setFromUnitVectors(V(0, 1, 0), dir); }
    });
    if (this.mane) this.mane.forEach((o, k) => { const p = neckBase.clone().lerp(skullP, (k + 0.5) / 4).addScaledVector(up, D.cx * 0.35); blob(o, p, D.cx * 0.18, D.cx * 0.25, sp.neck[0] * 0.15, skullP.clone().sub(neckBase), up); });
    if (this.maneHead) blob(this.maneHead, skullP.clone().addScaledVector(hDir, -hr * 0.45), hr * 1.75, hr * 1.7, hr * 1.25, hDir, hUp);
    if (this.antlers) this.antlers.forEach((o, k) => { const sgn = k < 4 ? 1 : -1, j = k % 4, base = skullP.clone().addScaledVector(hSide, sgn * hr * 0.35).addScaledVector(hUp, hr * 0.75); const beam = hUp.clone().addScaledVector(hSide, sgn * 0.45).addScaledVector(hDir, -0.35).normalize(); const a = base.clone().addScaledVector(beam, j === 0 ? 0 : 0.12 + 0.07 * j); const d = j === 0 ? beam : hUp.clone().addScaledVector(hSide, sgn * 0.25).addScaledVector(hDir, 0.45 - 0.2 * j).normalize(); limb(o, a, a.clone().addScaledVector(d, j === 0 ? 0.32 : 0.13), 0.012 + (j === 0 ? 0.006 : 0)); });
    if (this.trunk) { let p = snB.clone(), d = hDir.clone(); this.trunk.forEach((o, k) => { d = d.clone().lerp(V(Math.sin(this.clock * 1.1 + k) * 0.15, -1, 0.1), 0.45).normalize(); const q2 = p.clone().addScaledVector(d, 0.19); limb(o, p, q2, 0.11 * (1 - k * 0.11)); p = q2; }); }
    if (this.tusks) this.tusks.forEach((o, k) => { const sgn = k ? 1 : -1, a = snA.clone().addScaledVector(hSide, sgn * hw * 0.8).addScaledVector(hUp, -hw * 0.3); limb(o, a, a.clone().addScaledVector(hDir, 0.45).add(V(0, -0.12, 0)).addScaledVector(hSide, sgn * 0.05), 0.045); });
    // legs from the network's joints (the hidden shoulder/hip segment is inside the body)
    for (const L of this.legs) {
      const [a, b, c2, d] = L.pts.map((i) => J(this.names[i]));
      const thick = (L.front ? sp.front[0] + sp.front[1] : sp.hind[0] + sp.hind[1]) * 0.13 * (sp.heavy ? 1.3 : 1);
      limb(L.segs[0], a, b, thick * 1.05); limb(L.segs[1], b, c2, thick * 0.78); limb(L.segs[2], c2, d, thick * (sp.hooves ? 0.62 : 0.55));
      L.pad.position.copy(d).add(V(0, thick * 0.3, 0)); L.pad.scale.set(thick * 0.85, thick * 0.45, thick * 1.1); L.pad.quaternion.setFromUnitVectors(V(0, 0, 1), V(fwd.x, 0, fwd.z).normalize());
    }
    // tail: the network's tail bones, extended by a lagging spring chain to the species' length
    const t0 = J('Tail'), t1 = J('Tail1'), t2 = J('Tail1End'), segL = sp.tail[0] / this.tailN, style = sp.tail[3];
    const base = hipC.clone().addScaledVector(fwd, -D.rz * 0.85).addScaledVector(up, D.ry * 0.35);
    const dir0 = t2.clone().sub(t0).normalize();
    if (!this.tailPts) this.tailPts = Array.from({ length: this.tailN + 1 }, (_, k) => base.clone().addScaledVector(dir0, segL * k));
    const pts = this.tailPts; pts[0].copy(base);
    for (let k = 1; k <= this.tailN; k++) {
      const rest = base.clone().addScaledVector(dir0, segL * k);
      pts[k].lerp(rest, 1 - Math.exp(-dt * (style === 'hair' ? 8 : 14)));
      const d = pts[k].clone().sub(pts[k - 1]); d.setLength(segL); pts[k].copy(pts[k - 1]).add(d);
    }
    this.tail.forEach((o, k) => {
      const tr = sp.tail[2], taper = style === 'bushy' ? (0.6 + Math.sin(Math.PI * (k + 0.5) / this.tailN) * 0.9) : style === 'puff' ? 1.6 : style === 'tuft' && k === this.tailN - 1 ? 2.4 : 1 - 0.6 * k / this.tailN;
      if (style === 'puff') { o.position.copy(pts[k]).add(pts[k + 1]).multiplyScalar(0.5); o.scale.setScalar(tr * taper); }
      else limb(o, pts[k], pts[k + 1], tr * taper);
    });
    void t1;
  }
}
