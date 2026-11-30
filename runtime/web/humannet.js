// Human locomotion: Movy's human network (training/train_human.py: 100STYLE and CMU motion capture) driving a realistic
// clothed character (humanmesh.js, MakeHuman CC0 assets) or, without one, a body built from shapes.
// The same mode-adaptive network as the animals (DogNet: gating network + expert MLPs, WebAssembly SIMD), with a
// biped controller: the player's move direction and an optional facing direction become a 2 s path (spring-smoothed,
// blended with the network's own prediction), the network steps at 60 Hz, feet are planted from its heel / ball
// contacts with two-bone leg IK, and the rendered pose is interpolated between steps with C1-continuous Hermite curves.
//
//   const human = new NeuralHuman(THREE, scene, net, { model });  // net = new DogNet(meta, buffer) from models/Movy-Humans.gguf,
//                                                                 // model = await loadHumanModel(THREE, fetchBuffer) (optional)
//   human.update({ move: [x, z], gait: 'walk' | 'run' | 'sprint' | 'crouch', face: null | [x, z], action: null | 'jump' }, dt);
// (jump: motion matching only; it is a one-shot, kept until the next step takes it)
//   (face: keep looking that way while moving - strafing and walking backwards; null faces the travel direction)

import { HumanRig } from './humanmesh.js';
import { D as MM_D, decay, LOCO, JUMP, CROUCH } from './motionmatch.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const wrapA = (a) => Math.atan2(Math.sin(a), Math.cos(a));

// responsiveness: the path's spring half-life (s), the facing turn rate (1/s), the player path's weight near and far
// (stopHalfLife: the path's half-life when slowing to a stop - people take one or two steps, ~0.6-0.9 s, to stop)
export const HUMAN_RESPONSE = { pathHalfLife: 0.16, stopHalfLife: 0.3, yawRate: 9, nearWeight: 0.6, farWeight: 0.95 };

// Strafing (moving while facing elsewhere), as action games do it: the hips and legs turn toward the travel and run a
// forward stride, the legs passing one another, while the chest and head twist back to keep facing (the rig applies
// the twist). 85% of the way, at most 69 degrees: walking or running straight sideways the legs stride 21 degrees off
// their line instead of side-stepping (the recorded side-steps read as a skipping gallop at a jog); past ~100 degrees
// the hips come back round and the recorded back-pedals take over. Returns the hips' turn from the facing (radians).
export function strafeHips(off) {
  const a = Math.abs(off), fw = clamp((2.0 - a) / 0.3, 0, 1) * clamp(a / 0.15, 0, 1);
  return Math.sign(off) * Math.min(0.85 * a, 1.2) * fw;
}

export class NeuralHuman {
  constructor(THREE, scene, net, opts = {}) {
    this.THREE = THREE; this.net = net; const m = net.meta;
    if (m.arch !== 'mann-biped') throw new Error(`not a human network: ${m.arch}`);
    this.names = m.points; this.parents = m.parents; this.rest = m.rest_lengths; this.P = this.names.length;
    this.ix = Object.fromEntries(this.names.map((n, i) => [n, i]));
    this.feet = m.feet.map((n) => this.ix[n]); // L heel (ankle), L ball (toe), R heel, R ball
    const sp = m.speeds || {}, cmu = sp.CMU_run !== undefined;
    // m/s. Networks trained with CMU's runs walk at 1.6 m/s (~1.45 reached; crouch: the slowest walk, below ~1.2 m/s the network
    // stutters or glides) and run at 3.5-3.9; a run asked
    // for below ~3.3 m/s falls between the recorded jogs and runs and stutters, so runs never ask for less, and a run
    // starts from a walk, as people break into a run (runFrom: once the body has walked at this speed for a quarter
    // second (averaged speed), the run starts off the next planted foot, about 1.5 s after setting off; see gaitNow).
    // Older 100STYLE-only networks: below ~0.95 m/s they glide instead of stepping, runs 1.9-2.2 m/s.
    this.speeds = cmu ? { crouch: 1.25, walk: 1.75, run: 3.5, sprint: 4.3, ...opts.speeds } : { crouch: 1.0, walk: 1.2, run: 2.2, sprint: 2.4, ...opts.speeds };
    this.runFrom = opts.runFrom ?? (cmu ? 0.7 * this.speeds.walk : 0); this.runIn = 0;
    this.footRoot = opts.footRoot ?? (cmu ? 0.4 : 0); this.runTurn = opts.runTurn ?? (cmu ? 3 : 0);
    this.straight = opts.straight ?? 0.85; // share of sideways drift taken out walking / running straight
    this.maxLag = opts.maxLag ?? (cmu ? 0.15 : 0.1); // m: how far a planted foot may fall behind the network's before it re-steps
    this.nL = m.labels.length; this.TS = 6 + this.nL; // path sample: pos 2, facing 2, velocity 2, labels
    // labels each gait asks for: "run" (walk 0 / run 1) and, for networks trained with them, "style:<name>" (the manner of
    // moving: walking is the neutral recording, running the rushed one, so the network never averages a relaxed jog's
    // bent arms with a run's stride); this.gaitLabels[gait][label] = target, unlisted labels 0
    this.labels = m.labels;
    this.gaitLabels = { walk: { run: 0 }, crouch: { run: 0 }, run: { run: 1, 'style:Rushed': 1 }, jog: { run: 1, 'style:Rushed': 1 }, sprint: { run: 1, 'style:Rushed': 1 }, ...opts.gaitLabels };
    this.scale = opts.scale || 1; this.size = 1.0 * this.scale; // hip height: frames the camera like the animals
    this.root = new THREE.Group(); scene.add(this.root);
    this.style = opts.style || {};
    // motion matching (opts.moves, a MotionDB): real recorded motion instead of the network's poses
    if (opts.moves) {
      this.moves = opts.moves; this.runFrom = 0; this.footRoot = 0; this.straight = 0;
      this.speeds = { crouch: 0.9, walk: 1.5, jog: 2.7, run: 3.3, sprint: 4.4, ...opts.speeds }; // (walk 1.5 m/s: brisk, not strolling)
      this.baseSpeeds = { ...this.speeds }; this.style = 0;
    }
    if (opts.model) this.rig = new HumanRig(THREE, opts.model, this.root, this.ix, m.start_pose);
    // real recorded motion needs none of the posture help the network's stiff walk gets (lean, wider arm swing, bent elbows)
    if (this.moves && this.rig) {
      // measured against a real walker filmed from the side (the same pose tracker on both): the recorded arms swung
      // half as far (28 against 56 degrees) and hung behind the body (5 forward / 23 back against 34 / 22), elbows
      // bent more (29 against 16): swing x2.4 about its own average, 2 degrees forward, elbows 15 degrees straighter.
      // Measured again after: swing 52 (32 forward / 20 back), elbows 20, 109 steps a minute (the walker 107), trunk and
      // head as the walker's
      // (then tightened at the user's request, "too loose and relaxed": a purposeful game walk swings the arms less and
      // keeps more elbow bend, the torso steadier: swing x1.7, elbows 5 degrees straighter than recorded, twist x1.25)
      this.rig.posture = { lean: 1.5, swing: 1.7, elbow: -5, fwd: 2 }; this.rig.shrug = 0.8; this.rig.twistGain = 1.25; // (the database's shoulders are calibrated)
      this.rig.wrist = 0; // the hand stays in line with the forearm: the recorded hands flop, the wrist cocking back on every forward swing
      this.basePosture = { posture: { ...this.rig.posture }, shrug: this.rig.shrug, twistGain: this.rig.twistGain, wrist: this.rig.wrist };
    }
    else this.buildBody();
    this.reset(0, 0, 0);
  }
  // ---------------------------------------------------------------- state
  reset(x, z, yaw) {
    const P = this.P, m = this.net.meta;
    this.pos = [x, z]; this.yaw = yaw; this.rootVel = [0, 0]; this.faceYaw = yaw; this.prevPos = null; this.rXZ = null; this.faceS = yaw;
    const poseOff = m.offsets.length * (6 + m.labels.length);
    this.pose = new Float32Array(P * 3); this.vel = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) this.pose[i] = m.start_pose ? m.start_pose[i] : this.net.xm[poseOff + i];
    this.hist = []; for (let k = 0; k < 61; k++) this.hist.push({ x, z, yaw, vx: 0, vz: 0, lab: new Array(this.nL).fill(0) });
    this.labS = new Array(this.nL).fill(0);
    this.future = m.future.map(() => ({ x, z, dx: Math.sin(yaw), dz: Math.cos(yaw), vx: 0, vz: 0 }));
    this.contacts = [1, 1, 1, 1]; this.cS = [1, 1, 1, 1]; this.runIn = 0; this.speedAvg = 0; this.footCorr = [0, 0]; this.acc = 0; this.clock = 0; this.speed = 0; this.ground = 0; this.stillW = 1;
    this.locks = [0, 1].map(() => ({ on: false, a: [0, 0], t: [0, 0], off: [0, 0], gx: 0, gz: 0, re: null }));
    if (this.moves) this.mmReset();
    this.rig?.resetState?.();
    this.world = this.toWorldPose(); this.plantFeet(this.world, 1 / 60);
    this.prevWorld = this.world; this.prev2World = this.world; this.Wi = new Float32Array(P * 3);
    this.X = new Float32Array(this.net.nx); this.G = new Float32Array(this.net.ng);
    // idle life (breathing, sway, weight shifts, glances) and where the head looks; seeded so runs repeat
    this.seed = 20251; this.idleT = 0; this.breath = 0;
    this.shift = { x: 0, v: 0, target: 0, next: 2.5 }; this.glance = { yaw: 0, vy: 0, pitch: 0, vp: 0, ty: 0, tp: 0, next: 1.5 };
  }
  teleport(x, z, yaw) { this.reset(x / this.scale, z / this.scale, yaw); }
  worldXZ() { return [this.pos[0] * this.scale, this.pos[1] * this.scale]; }
  renderXZ() { return this.rXZ || this.worldXZ(); }
  dispose() { this.root.removeFromParent(); }
  setVisible(v) { this.root.visible = v; }
  get target() { const i = this.ix.Chest2 * 3, w = this.world; return new this.THREE.Vector3(w[i], w[i + 1], w[i + 2]); }
  // ---------------------------------------------------------------- per frame
  update(cmd, dt) {
    if (!(dt > 0)) return;
    this.cmd = cmd; this.acc += dt; if (cmd.action && this.moves) this.act = cmd.action;
    const step = 1 / 60; let n = 0;
    while (this.acc >= step && n < 4) { this.prev2World = this.prevWorld; this.prevWorld = this.world; this.prevPos = this.pos.slice(); this.step(step); this.acc -= step; n++; }
    if (n === 4) this.acc = 0;
    const f = clamp(this.acc / step, 0, 1), A = this.prevWorld, B = this.world, C = this.prev2World, W = this.Wi;
    // where the body is drawn this frame (between the last two steps), for a camera to follow: the root itself moves in
    // 60 Hz steps, which shook the whole character on screen at other frame rates (1-3 cm a frame at 120 Hz)
    const pp = this.prevPos || this.pos; this.rXZ = [lerp(pp[0], this.pos[0], f) * this.scale, lerp(pp[1], this.pos[1], f) * this.scale];
    // facing smoothed over ~0.12 s: what the head holds to (see humanmesh.js)
    this.faceS = this.faceS === undefined ? this.yaw : this.faceS + wrapA(this.yaw - this.faceS) * (1 - Math.exp(-dt / 0.12));
    // C1 Hermite between the last two steps (tangents: backward differences), so velocities do not jump at 60 Hz
    const f2 = f * f, f3 = f2 * f, h00 = 2 * f3 - 3 * f2 + 1, h10 = f3 - 2 * f2 + f, h01 = 3 * f2 - 2 * f3, h11 = f3 - f2;
    for (let i = 0; i < W.length; i++) { const a = A[i], b = B[i]; W[i] = h00 * a + h10 * (a - C[i]) + h01 * b + h11 * (b - a); }
    this.render(W, dt);
  }
  // the gait this step: run and sprint wait for a walking stride first (runFrom), and a half-pushed stick walks
  gaitNow(dt) {
    // speed averaged over ~0.35 s (walking speed rises and falls 20-30% within each step)
    this.speedAvg = (this.speedAvg ?? 0) + (this.speed - (this.speedAvg ?? 0)) * (1 - Math.exp(-dt / 0.35));
    const c = this.cmd || { move: [0, 0], gait: 'walk' }, mag = Math.hypot(c.move[0], c.move[1]), g = c.gait || 'walk';
    const fast = g === 'run' || g === 'jog' || g === 'sprint';
    if (!fast || mag < 0.05) { this.runIn = 0; return g; }
    if (this.runFrom && mag <= 0.6) { this.runIn = 0; return 'walk'; }
    if (!this.runFrom) return g;
    if (this.runIn >= 1) {
      // a run that slips into the stutter (its speed, averaged over ~0.4 s, under 75% of the run's for 0.3 s) is entered
      // again off the next planted foot
      this.slip = this.speedAvg < 0.75 * this.speeds[g] * this.scale ? (this.slip || 0) + dt : 0;
      if (this.slip > 0.3) { this.runIn = 0.25; this.slip = 0; this.wasSingle = true; }
      else return g;
    }
    // walking at speed for a quarter second, then the run begins off a planted foot: on the first frame of single
    // support (one foot's heel and ball down, the other foot off the ground). Begun late in a stance or in double
    // support the network falls into a stutter between its jog and its run.
    if (this.runIn >= 0.25) {
      const on = this.contacts.map((q) => q > 0.5), single = (on[0] && on[1] && !on[2] && !on[3]) || (on[2] && on[3] && !on[0] && !on[1]);
      if (single && !this.wasSingle) { this.runIn = 1; this.speedAvg = this.speeds[g] * this.scale; this.enterRun(g); }
      this.wasSingle = single;
      if (this.runIn >= 1) return g;
    } else this.wasSingle = true;
    this.runIn = this.speedAvg >= this.runFrom * this.scale ? this.runIn + dt : 0;
    return 'walk';
  }
  // Entering a run: the network has learnt to keep running (from runs it has seen at speed) far better than to break
  // into one from a walk (only a few recordings do), and started from walking it often falls into a stutter between its
  // jog and its run. So on the step the run begins, its memory of the last second (the path it reads as its own
  // momentum: positions, velocities, gait label) becomes that of a run at the asked speed in the facing direction;
  // the pose itself is left alone, and the network takes it from the walking pose into its run within a stride.
  enterRun(g) {
    const v = this.speeds[g] ?? this.speeds.run, f = [Math.sin(this.yaw), Math.cos(this.yaw)], n = this.hist.length;
    for (let k = 0; k < n; k++) {
      const age = (n - 1 - k) / 60, e = this.hist[k];
      e.x = this.pos[0] - f[0] * v * age; e.z = this.pos[1] - f[1] * v * age; e.yaw = this.yaw; e.vx = f[0] * v; e.vz = f[1] * v;
      e.lab = this.labels.map((l) => (l === 'run' ? 1 : 0));
    }
    this.rootVel = [f[0] * v, f[1] * v]; this.labS = this.labels.map((l) => (l === 'run' ? 1 : this.labS[this.labels.indexOf(l)]));
  }
  // A style (MotionDB.addStyle; 0: the base). The character then stands, walks and runs in that style, at the style's own
  // recorded paces (forward, sideways, backward; jog, run and sprint all at its run's pace: 100STYLE has one run a style);
  // jumps and crouching stay the base's. The finishing touches tuned for the base walk (wider arm swing, trunk lean,
  // hip tone, straightened wrists, run form) are off: a style plays as recorded (an Aeroplane's arms stay wings).
  setStyle(i) {
    const M = this.moves; if (!M) return;
    i = M.styles[i] ? i : 0; if (i === this.style) return; this.style = i;
    const sp = M.styles[i].speeds, b = this.baseSpeeds;
    if (i === 0 || !sp) { this.speeds = { ...b }; this.strafe = null; }
    else {
      const walk = sp.walk || b.walk, run = Math.max(sp.run || b.jog, walk * 1.2);
      this.speeds = { crouch: b.crouch, walk, jog: run, run, sprint: run };
      this.strafe = { side: sp.sideWalk || walk * 0.7, back: sp.backWalk || walk * 0.6, sideRun: sp.sideRun || run * 0.6, backRun: sp.backRun || run * 0.5, maxWalk: (walk + run) / 2 };
    }
    if (this.rig && this.basePosture) {
      const bp = this.basePosture, raw = i !== 0;
      this.rig.posture = raw ? { lean: 0, swing: 1, elbow: 0, fwd: 0 } : { ...bp.posture };
      this.rig.shrug = raw ? 1 : bp.shrug; this.rig.twistGain = raw ? 1 : bp.twistGain; this.rig.wrist = raw ? 0.3 : bp.wrist;
    }
    if (this.mm) this.mm.t = 1; // look for the new style's frames at once
    // the style's arms to crouch with, from its own standing recording (until it has played)
    this.styleArms = null;
    if (i) { const st = M.styles[i], c = M.db.meta.clips.find(([s0, , n]) => s0 >= st.start && s0 < st.end && /_ID\./.test(n)); this.styleArms = this.armsInChest(M.pose(c ? c[0] + 30 : st.start, 0, new Float32Array(this.P * 3))); }
  }
  desired() {
    const c = this.cmd || { move: [0, 0], gait: 'walk' }, mag = Math.min(1, Math.hypot(c.move[0], c.move[1])), g = this.gait || c.gait;
    const face = c.face && Math.hypot(c.face[0], c.face[1]) > 1e-3 ? Math.atan2(c.face[0], c.face[1]) : null; this.strafing = face !== null;
    if (mag < 0.05) { this.aimYaw = 0; return { v: [0, 0], yaw: face ?? this.faceYaw, moving: false }; }
    let sp = g === 'walk' || g === 'crouch' ? Math.max(this.style ? 0 : this.speeds.crouch, (this.speeds[g] ?? this.speeds.walk) * Math.max(0.7, mag))
      : (this.speeds[g] ?? this.speeds.walk) * (mag > 0.6 ? 1 : 0.6);
    let dir = Math.atan2(c.move[0], c.move[1]);
    // motion matching: side and back steps go at the recorded side-steppers' pace (~0.6 m/s); asked for more, the body
    // was dragged faster than its feet stepped
    // (with the side-stepping run and backward jog recorded too: walking ~1.0 m/s sideways and ~0.85 back, jogging ~1.6
    // sideways and ~1.25 back)
    if (this.moves && face !== null) {
      // (the side and back steps' pace applies to what the hips' turn toward the travel leaves sideways, below)
      const off = Math.abs(wrapA(dir - face)) - Math.abs(strafeHips(wrapA(dir - face))), k = clamp((off - 0.5) / 0.7, 0, 1), back = clamp((Math.abs(wrapA(dir - face)) - 2.0) / 0.6, 0, 1), fast = g === 'jog' || g === 'run' || g === 'sprint';
      const st = this.strafe, cap = lerp(fast ? (st?.sideRun ?? 1.6) : (st?.side ?? 1.0), fast ? (st?.backRun ?? 1.25) : (st?.back ?? 0.85), back) * this.scale; sp = lerp(sp, Math.min(sp, cap), k);
    }
    // running, the path's direction turns at a limited rate (runTurn rad/s: at 3.5 m/s a curve of ~1.2 m radius), as a
    // runner curves through a turn; asked to turn on the spot at speed the network loses its run
    if ((g === 'run' || g === 'jog' || g === 'sprint') && this.runTurn && face === null) {
      const cur = this.runDir ?? this.yaw, d = wrapA(dir - cur), mx = this.runTurn * (this.dtStep || 1 / 60);
      dir = cur + clamp(d, -mx, mx); this.runDir = dir;
    } else this.runDir = undefined;
    // moving diagonally forward while facing a direction (strafing, first person), the hips turn most of the way
    // toward the travel (70%) and the upper body twists back to face it (this.aimYaw, applied by the rig): a forward walk
    // then carries the diagonal on its own feet; nobody records walking diagonally sideways, and the side-steps slid
    let yaw = face ?? dir; this.aimYaw = 0;
    if (this.moves && face !== null) { const h = strafeHips(wrapA(dir - face)); yaw = face + h; this.aimYaw = -h; }
    return { v: [Math.sin(dir) * sp, Math.cos(dir) * sp], yaw, moving: true };
  }
  // ---------------------------------------------------------------- motion matching
  mmReset() {
    const M = this.moves, P = this.P, c0 = M.db.meta.clips[M.idleClip >= 0 ? M.idleClip : 0];
    this.mm = { f: c0[0] + 30, mir: 0, t: 1, off: new Float32Array(P * 3), offV: new Float32Array(P * 3), out: new Float32Array(P * 3), outV: new Float32Array(P * 3),
      sim: { x: this.pos[0], z: this.pos[1], vx: 0, vz: 0, ax: 0, az: 0, yaw: this.yaw }, q: new Float32Array(MM_D), lastV: [0, 0], lastYaw: this.yaw, tmp: new Float32Array(P * 3), tmp2: new Float32Array(P * 3),
      hl: 0.1, lock: null, rv: [0, 0] };
    this.act = null; this.canCrouch = M.tag.includes(CROUCH); this.hipT = null;
    M.pose(this.mm.f, 0, this.mm.out); this.pose = Float32Array.from(this.mm.out);
    const c = M.contacts(this.mm.f, 0); this.contacts = c.map(Number);
  }
  // one 60 Hz step of motion matching: the player's path is a "simulation" point on a spring toward the wanted velocity
  // and facing; the character plays its recording, jumps to a better-matching frame when one is found (search 10 times
  // a second, and at once when the input changes sharply), and is pulled gently toward the simulation so it answers
  // the stick without drifting from it.
  mmStep(dt) {
    const M = this.moves, mm = this.mm, P = this.P, sim = mm.sim;
    this.clock += dt; this.gait = this.gaitNow(dt);
    const des = this.desired(); this.faceYaw = des.yaw;
    // simulation: critically damped velocity spring, facing turning toward the wanted facing
    const springV = (st, tv, hl, h) => { const om = 2 / hl, e = Math.exp(-om * h), jx = st.vx - tv[0], jz = st.vz - tv[1], j1x = st.ax + jx * om, j1z = st.az + jz * om;
      st.vx = e * (jx + j1x * h) + tv[0]; st.vz = e * (jz + j1z * h) + tv[1]; st.ax = e * (st.ax - j1x * om * h); st.az = e * (st.az - j1z * om * h); };
    const hl = des.moving ? 0.22 : 0.3, yawK = (h) => 1 - Math.exp(-h * 6);
    // crouch-walk while crouch is held (if the database has crouch-walks); a jump is a one-shot
    const want = this.gait === 'crouch' && this.canCrouch ? CROUCH : LOCO, jump = this.act === 'jump' && mm.lock === null; this.act = null;
    if (mm.lock === null) {
      springV(sim, des.v, hl, dt); sim.x += sim.vx * dt; sim.z += sim.vz * dt; sim.yaw += wrapA(des.yaw - sim.yaw) * yawK(dt);
      // the simulation stays within 0.25 m of the character (it cannot run away while the character turns or stops)
      const dx = sim.x - this.pos[0], dz = sim.z - this.pos[1], d = Math.hypot(dx, dz), mx = 0.25 * this.scale; if (d > mx) { sim.x = this.pos[0] + dx / d * mx; sim.z = this.pos[1] + dz / d * mx; }
    }
    // search (not while a jump plays: it runs from its wind-up to shortly after landing as recorded, like a game's
    // jump: no steering in the air)
    mm.t += dt;
    const sharp = Math.hypot(des.v[0] - mm.lastV[0], des.v[1] - mm.lastV[1]) > 0.4 * this.scale || Math.abs(wrapA(des.yaw - mm.lastYaw)) > 0.35;
    if (jump || (mm.lock === null && (mm.t >= 0.1 || mm.f >= M.clipEnd[mm.f] - 1 || sharp))) {
      mm.t = 0; mm.lastV = des.v.slice(); mm.lastYaw = des.yaw;
      const q = mm.q; M.featureOf(Math.min(mm.f, M.F - 1), mm.mir, q);
      // the wanted path, from the simulation's predicted future, in the character's frame
      const c = Math.cos(this.yaw), s = Math.sin(this.yaw), st = { ...sim }; let k = 0, h = 0;
      for (const H of [20, 40, 60]) {
        for (; h < H; h++) { springV(st, des.v, hl, 1 / 60); st.x += st.vx / 60; st.z += st.vz / 60; st.yaw += wrapA(des.yaw - st.yaw) * yawK(1 / 60); }
        const px = (st.x - this.pos[0]) / this.scale, pz = (st.z - this.pos[1]) / this.scale, d = st.yaw - this.yaw;
        q[15 + k * 2] = c * px - s * pz; q[16 + k * 2] = s * px + c * pz; q[21 + k * 2] = Math.sin(d); q[22 + k * 2] = Math.cos(d); k++;
      }
      // a jump: the best-matching wind-up among the jump recordings (standing, forward and running jumps: the wanted
      // path picks which); otherwise frames of the wanted kind
      // (walking never picks frames about to run: the first steps of a run from standing; jogging never those about to
      // sprint)
      const sty = this.style || 0, R = M.range ? M.range(sty, want) : { start: 0, end: M.F };
      const maxFut = sty ? (this.gait === 'walk' ? this.strafe.maxWalk : Infinity) : { walk: 2.0, crouch: 1.7, jog: 3.6 }[this.gait] ?? Infinity;
      const noBack = !this.strafing;
      let [bf, bm, bc] = jump ? M.searchVaried(q, JUMP, () => this.rnd()) : M.search(q, [mm.f, mm.mir], want, maxFut, sty, noBack);
      // (a style with nothing under the speed limit: any of its frames; then the base's)
      if (bf < 0 && !jump && sty) [bf, bm, bc] = M.search(q, [mm.f, mm.mir], want, Infinity, sty, noBack);
      if (bf < 0 && !jump && sty) [bf, bm, bc] = M.search(q, [mm.f, mm.mir], want, maxFut, 0, noBack);
      // only move when the match is clearly better than playing on (every move is a blend; most searches should keep
      // the recording going), or when the recording is about to end or is of the wrong kind (crouched when standing up,
      // and back; a jump's recording plays on after landing for as long as it suits)
      const kind = M.tag[mm.f], inStyle = kind !== LOCO || (mm.f >= R.start && mm.f < R.end);
      const fits = (kind === want || (kind === JUMP && want === LOCO)) && M.futMax[mm.f] <= maxFut && inStyle && !(noBack && M.back?.[mm.f]);
      const cur = M.ok[mm.f] && fits && !jump ? M.costOf(q, mm.f, mm.mir) : Infinity;
      // (and at most one move every 0.2 s unless it must: moving again while the last blend still ran stacked blends,
      // the arms whipping up to ~40 degrees in a frame as the stick swept round)
      if (bf >= 0 && (jump || cur === Infinity || (bc < cur * 0.85 - 0.05 && this.clock - (mm.lastSwitch ?? -1) >= 0.2))) {
        mm.lastSwitch = this.clock;
        // inertialization: carry the old pose's offset from the new one, and its velocity, and let both decay (over
        // ~0.1 s; 0.2 s crouching down or standing up: the hips move up to 12 cm)
        const nw = M.pose(bf, bm, mm.tmp), nx = M.pose(Math.min(bf + 1, M.clipEnd[bf]), bm, mm.tmp2);
        for (let i = 0; i < P * 3; i++) { mm.off[i] = mm.out[i] - nw[i]; mm.offV[i] = mm.outV[i] - (nx[i] - nw[i]) * 60; }
        mm.hl = (M.tag[bf] === CROUCH) !== (kind === CROUCH) ? 0.2 : 0.1;
        if (jump) {
          // played through to 0.1 s after landing (then the matcher carries the landing on into a walk, a run or a
          // stop as the player asks; the actors often stopped after landing); the body's speed blends into the
          // recording's over ~0.1 s
          mm.lock = Math.min(M.landOf[bf] + 6, M.clipEnd[bf]);
          const [rx, rz] = M.rootDelta(bf, bm), c = Math.cos(this.yaw), s = Math.sin(this.yaw), S = this.scale * 60;
          mm.rv = [this.rootVel[0] - (c * rx + s * rz) * S, this.rootVel[1] - (-s * rx + c * rz) * S];
        }
        mm.f = bf; mm.mir = bm;
      }
    }
    // play on
    const [dx, dz, dy] = M.rootDelta(mm.f, mm.mir), c = Math.cos(this.yaw), s = Math.sin(this.yaw), S = this.scale;
    const ox = this.pos[0], oz = this.pos[1];
    this.pos[0] += (c * dx + s * dz) * S; this.pos[1] += (-s * dx + c * dz) * S; this.yaw = wrapA(this.yaw + dy);
    if (mm.rv[0] || mm.rv[1]) { const k = Math.exp(-dt / 0.06); this.pos[0] += mm.rv[0] * dt; this.pos[1] += mm.rv[1] * dt; mm.rv[0] *= k; mm.rv[1] *= k; if (Math.hypot(mm.rv[0], mm.rv[1]) < 1e-3) mm.rv = [0, 0]; }
    if (mm.lock !== null) {
      // a jump: the recording alone moves the body; the simulation waits where the body is, moving with it
      sim.vx = (this.pos[0] - ox) / dt; sim.vz = (this.pos[1] - oz) / dt; sim.ax = sim.az = 0; sim.x = this.pos[0]; sim.z = this.pos[1]; sim.yaw = this.yaw;
      if (mm.f >= mm.lock) { mm.lock = null; mm.t = 1; }
    } else {
      // pulled toward the simulation (position half-life ~0.2 s, facing ~0.15 s)
      const kp = 1 - Math.exp(-dt / 0.2), ky = 1 - Math.exp(-dt / 0.15);
      this.pos[0] += (sim.x - this.pos[0]) * kp; this.pos[1] += (sim.z - this.pos[1]) * kp; this.yaw = wrapA(this.yaw + wrapA(sim.yaw - this.yaw) * ky);
    }
    if (mm.f < M.clipEnd[mm.f]) mm.f++;
    const base = M.pose(mm.f, mm.mir, mm.tmp);
    for (let i = 0; i < P * 3; i++) { const [x, v] = decay(mm.off[i], mm.offV[i], mm.hl, dt); mm.off[i] = x; mm.offV[i] = v; }
    const out = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) out[i] = base[i] + mm.off[i];
    // the actor's bone lengths
    for (let j = 1; j < P; j++) {
      const p = this.parents[j], L = this.rest[j], ax = out[j * 3] - out[p * 3], ay = out[j * 3 + 1] - out[p * 3 + 1], az = out[j * 3 + 2] - out[p * 3 + 2], d = Math.hypot(ax, ay, az);
      if (d > 1e-6) { out[j * 3] = out[p * 3] + ax / d * L; out[j * 3 + 1] = out[p * 3 + 1] + ay / d * L; out[j * 3 + 2] = out[p * 3 + 2] + az / d * L; }
    }
    for (let i = 0; i < P * 3; i++) mm.outV[i] = (out[i] - mm.out[i]) / dt;
    mm.out = out; this.pose = this.gaitTone(this.crouchDeep(out, M.tag[mm.f] === CROUCH, dt), dt);
    this.contacts = M.contacts(mm.f, mm.mir).map(Number);
    for (let k = 0; k < 4; k++) this.cS[k] += (this.contacts[k] - this.cS[k]) * (1 - Math.exp(-dt / 0.03));
    this.rootVel = [(this.pos[0] - ox) / dt, (this.pos[1] - oz) / dt]; this.speed = Math.hypot(this.rootVel[0], this.rootVel[1]);
    this.stillW += ((des.moving || mm.lock !== null ? 0 : 1) - this.stillW) * (1 - Math.exp(-dt / 0.2));
    const w = this.toWorldPose();
    this.world = this.plantFeet(w, dt);
  }
  // A game's combat crouch is deeper than the recorded bent-knee walk (hips ~9 cm below standing, torso upright): while
  // crouched the hips sink a further crouchDrop (m) and the torso tips crouchLean (degrees) forward about them, eased in
  // and out over ~0.2 s; the feet stay where they are and the leg solver bends the knees to reach them. (The pose that
  // is matched against stays the recorded one: this layer only changes what is drawn.)
  // A man's walk, not a catwalk: measured on the character, the recordings' pelvis turned ~11 degrees and dropped ~11
  // side to side each stride (front-view tracking of a filmed man: his hips tilt ~6); gait-lab norms for men are ~7-8
  // degrees of pelvic turn and ~6 of tilt, women's ~11 and ~9. Swivelling, dropping hips read as a sway. The hip joints
  // turn back about their midpoint by a share of their swing about its slow mean (hipYawKeep / hipRollKeep of it kept,
  // the correction at most a few degrees so a pelvis leading a quick turn is left alone); the chest above keeps its own
  // turn (so the shoulders counter-rotate a little more against the hips, as men's do), the legs follow through the leg
  // solver, the feet stay where they land. (Draw-only, like crouchDeep: matching sees the recording.)
  gaitTone(pose, dt) {
    if (this.style) return pose; // (a style keeps its own hips)
    const ix = this.ix, lh = ix.LeftHip * 3, rh = ix.RightHip * 3, out = pose === this.mm?.out ? Float32Array.from(pose) : pose;
    const mx = (out[lh] + out[rh]) / 2, my = (out[lh + 1] + out[rh + 1]) / 2, mz = (out[lh + 2] + out[rh + 2]) / 2;
    const vx = out[lh] - mx, vy = out[lh + 1] - my, vz = out[lh + 2] - mz, len = Math.hypot(vx, vy, vz);
    const yaw = Math.atan2(vz, vx), roll = Math.atan2(vy, Math.hypot(vx, vz));
    const g = this.hipT || (this.hipT = { yaw, roll }), k = 1 - Math.exp(-dt / 0.6);
    g.yaw += (yaw - g.yaw) * k; g.roll += (roll - g.roll) * k;
    const lim = (x, m) => m * Math.tanh(x / m), D = Math.PI / 180;
    const ny = yaw - lim((1 - (this.hipYawKeep ?? 0.6)) * (yaw - g.yaw), 4 * D), nr = roll - lim((1 - (this.hipRollKeep ?? 0.75)) * (roll - g.roll), 5 * D);
    const ux = Math.cos(nr) * Math.cos(ny) * len, uz = Math.cos(nr) * Math.sin(ny) * len, uy = Math.sin(nr) * len;
    out[lh] = mx + ux; out[lh + 1] = my + uy; out[lh + 2] = mz + uz; out[rh] = mx - ux; out[rh + 1] = my - uy; out[rh + 2] = mz - uz;
    return out;
  }
  crouchDeep(pose, on, dt) {
    this.crouchW = (this.crouchW ?? 0) + ((on ? 1 : 0) - (this.crouchW ?? 0)) * (1 - Math.exp(-dt / 0.2));
    // a style's arms (folded, raised, on the hips, behind the back...), remembered in the chest's frame while it plays,
    // so crouching in that style (the crouch itself is the base's recording) keeps them
    if (this.style && !on && this.moves.tag[this.mm.f] !== CROUCH) this.styleArms = this.armsInChest(pose);
    else if (!this.style) this.styleArms = null;
    const w = this.crouchW; if (w < 1e-3) return pose;
    const ix = this.ix, P = this.P, out = Float32Array.from(pose), drop = (this.crouchDrop ?? 0.18) * w, th = (this.crouchLean ?? 25) * w * Math.PI / 180;
    const legs = this.legSet || (this.legSet = new Set(['LeftKnee', 'LeftAnkle', 'LeftToe', 'LeftToeEnd', 'RightKnee', 'RightAnkle', 'RightToe', 'RightToeEnd'].map((n) => ix[n])));
    const hipsSet = this.hipsSet || (this.hipsSet = new Set(['Hips', 'LeftHip', 'RightHip'].map((n) => ix[n])));
    const h = ix.Hips * 3, hy = out[h + 1] - drop, hz = out[h + 2], c = Math.cos(th), sn = Math.sin(th);
    for (let j = 0; j < P; j++) {
      if (legs.has(j)) continue;
      out[j * 3 + 1] -= drop;
      if (hipsSet.has(j)) continue;
      const y = out[j * 3 + 1] - hy, z = out[j * 3 + 2] - hz; // tip forward (+z) about the hips
      out[j * 3 + 1] = hy + y * c - z * sn; out[j * 3 + 2] = hz + z * c + y * sn;
    }
    if (this.styleArms) { this.armsFromChest(out, this.styleArms, w); return out; }
    // the arms keep hanging from the shoulders instead of tipping forward with the torso (tipped, the hands went down
    // into the thighs)
    for (const S of ['Left', 'Right']) {
      const sh = ix[`${S}Shoulder`] * 3, sy = out[sh + 1], sz = out[sh + 2];
      // (and a little forward and out, as people crouch: hanging straight down the hands sat on top of the thighs)
      const fa = 18 * w * Math.PI / 180, oa = 12 * w * Math.PI / 180 * (S === 'Left' ? 1 : -1);
      const c2 = Math.cos(fa), s2 = Math.sin(fa), c3 = Math.cos(oa), s3 = Math.sin(oa), sx = out[sh];
      for (const n of ['Elbow', 'Wrist', 'WristEnd']) {
        const j = ix[`${S}${n}`] * 3; let y = out[j + 1] - sy, z = out[j + 2] - sz, x = out[j] - sx;
        [y, z] = [y * c + z * sn, z * c - y * sn];            // undo the torso's tip
        [y, z] = [y * c2 - z * s2, z * c2 + y * s2];          // forward
        [x, y] = [x * c3 - y * s3, y * c3 + x * s3];          // out (body x: left)
        out[j] = sx + x; out[j + 1] = sy + y; out[j + 2] = sz + z;
      }
      // and the arms hang nearly straight (the recorded bent-knee walk carries its hands up in front on bent elbows):
      // the forearm and hand turn most of the way into line with the upper arm, keeping their lengths
      const e = ix[`${S}Elbow`] * 3, ue = [out[e] - out[sh], out[e + 1] - out[sh + 1], out[e + 2] - out[sh + 2]], ul = Math.hypot(...ue) || 1;
      for (const n of ['Wrist', 'WristEnd']) {
        const j = ix[`${S}${n}`] * 3, v = [out[j] - out[e], out[j + 1] - out[e + 1], out[j + 2] - out[e + 2]], vl = Math.hypot(...v) || 1, k = 0.8 * w;
        const d = v.map((x, i) => x / vl * (1 - k) + ue[i] / ul * k), dl = Math.hypot(...d) || 1;
        for (let i = 0; i < 3; i++) out[j + i] = out[e + i] + d[i] / dl * vl;
      }
      // and they swing as the legs step, each arm with the opposite leg (the recorded bent-knee walk carries its hands
      // nearly still, 7 cm of swing against a walk's 26): up to 12 degrees forward and back about the shoulder (the rig
      // widens a moving arm's swing further: ~30 cm of hand travel, a little under a walk's 36)
      const opp = ix[`${S === 'Left' ? 'Right' : 'Left'}Ankle`] * 3, h0 = ix.Hips * 3;
      const sw = clamp((out[opp + 2] - out[h0 + 2]) / 0.35, -1, 1) * 12 * w * Math.PI / 180, cs = Math.cos(sw), ss = Math.sin(sw);
      for (const n of ['Elbow', 'Wrist', 'WristEnd']) {
        const j = ix[`${S}${n}`] * 3, y = out[j + 1] - sy, z = out[j + 2] - sz;
        out[j + 1] = sy + y * cs + z * ss; out[j + 2] = sz + z * cs - y * ss;
      }
    }
    return out;
  }
  // arm joints (shoulder to hand) as offsets from the upper chest in the chest's own frame (up: chest to neck; left:
  // collar to collar), and back onto a pose (blended in by w)
  chestFrame(p) {
    const ix = this.ix, g = (n) => [p[ix[n] * 3], p[ix[n] * 3 + 1], p[ix[n] * 3 + 2]], nm = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
    const c3 = g('Chest3'), nk = g('Neck'), lc = g('LeftCollar'), rc = g('RightCollar'), y = nm([nk[0] - c3[0], nk[1] - c3[1], nk[2] - c3[2]]);
    let x = [lc[0] - rc[0], lc[1] - rc[1], lc[2] - rc[2]]; const d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; x = nm(x.map((v, i) => v - y[i] * d));
    const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    return { o: g('Chest4'), x, y, z };
  }
  armsInChest(p) {
    const F = this.chestFrame(p), out = {};
    for (const S of ['Left', 'Right']) for (const n of ['Shoulder', 'Elbow', 'Wrist', 'WristEnd']) {
      const j = this.ix[`${S}${n}`] * 3, v = [p[j] - F.o[0], p[j + 1] - F.o[1], p[j + 2] - F.o[2]];
      out[`${S}${n}`] = [F.x, F.y, F.z].map((a) => a[0] * v[0] + a[1] * v[1] + a[2] * v[2]);
    }
    return out;
  }
  armsFromChest(p, arms, w) {
    const F = this.chestFrame(p);
    for (const [n, l] of Object.entries(arms)) {
      const j = this.ix[n] * 3;
      for (let i = 0; i < 3; i++) p[j + i] += (F.o[i] + F.x[i] * l[0] + F.y[i] * l[1] + F.z[i] * l[2] - p[j + i]) * w;
    }
  }
  step(dt) {
    if (this.moves) { this.mmStep(dt); return; }
    const net = this.net, m = net.meta, P = this.P, offs = m.offsets, fut = m.future, R = HUMAN_RESPONSE;
    this.clock += dt; this.dtStep = dt;
    this.gait = this.gaitNow(dt);
    const des = this.desired(); this.faceYaw = des.yaw;
    // labels (run, style), eased in so the network can blend a change over a stride; standing keeps the walk's style
    const gl = this.gaitLabels[this.gait] || this.gaitLabels.walk, ease = 1 - Math.exp(-dt / 0.2);
    const labT = this.labels.map((n) => (n === 'run' && !des.moving ? 0 : this.cmd?.labels?.[n] ?? (n === 'run' && this.cmd?.run !== undefined ? this.cmd.run : gl[n] ?? 0)));
    for (let l = 0; l < this.nL; l++) this.labS[l] += (labT[l] - this.labS[l]) * ease;
    const labAt = (tAhead, l) => (tAhead <= 0 ? this.labS[l] : lerp(this.labS[l], labT[l], Math.min(1, tAhead / 0.5)));
    // player's path: critically damped spring on velocity toward the command; facing turns toward the wanted yaw
    const want = [];
    { let px = this.pos[0], pz = this.pos[1], vx = this.rootVel[0], vz = this.rootVel[1], ax = 0, az = 0, y = this.yaw;
      const om = 2 / (des.moving ? R.pathHalfLife : R.stopHalfLife), dv = des.v;
      for (let k = 1; k <= 60; k++) {
        const e = Math.exp(-om * dt), jx = vx - dv[0], jz = vz - dv[1], j1x = ax + jx * om, j1z = az + jz * om;
        vx = e * (jx + j1x * dt) + dv[0]; vz = e * (jz + j1z * dt) + dv[1]; ax = e * (ax - j1x * om * dt); az = e * (az - j1z * om * dt);
        px += vx * dt; pz += vz * dt;
        y = y + wrapA(des.yaw - y) * (1 - Math.exp(-dt * R.yawRate));
        if (k % 10 === 0) want.push({ x: px, z: pz, yaw: y, vx, vz });
      }
    }
    const futW = fut.map((o, i) => {
      const p = this.future[i], w = want[i], b = Math.min(0.97, R.nearWeight + (R.farWeight - R.nearWeight) * Math.pow(o / 60, 0.6));
      const dx = lerp(p.dx, Math.sin(w.yaw), b), dz = lerp(p.dz, Math.cos(w.yaw), b), dn = Math.hypot(dx, dz) || 1;
      return { x: lerp(p.x, w.x, b), z: lerp(p.z, w.z, b), dx: dx / dn, dz: dz / dn, vx: lerp(p.vx, w.vx, b), vz: lerp(p.vz, w.vz, b) };
    });
    // ---- network input (root frame: facing -> +Z)
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw), X = this.X, G = this.G;
    let q = 0;
    for (const o of offs) {
      let sx, sz, fx, fz, vx, vz, lab = null;
      if (o < 0) { const h = this.hist[this.hist.length - 1 + o]; sx = h.x; sz = h.z; fx = Math.sin(h.yaw); fz = Math.cos(h.yaw); vx = h.vx; vz = h.vz; lab = h.lab; }
      else if (o === 0) { sx = this.pos[0]; sz = this.pos[1]; fx = s; fz = c; vx = this.rootVel[0]; vz = this.rootVel[1]; }
      else { const f = futW[fut.indexOf(o)]; sx = f.x; sz = f.z; fx = f.dx; fz = f.dz; vx = f.vx; vz = f.vz; }
      const px = sx - this.pos[0], pz = sz - this.pos[1];
      X[q++] = c * px - s * pz; X[q++] = s * px + c * pz; X[q++] = c * fx - s * fz; X[q++] = s * fx + c * fz; X[q++] = c * vx - s * vz; X[q++] = s * vx + c * vz;
      for (let l = 0; l < this.nL; l++) X[q++] = lab ? lab[l] : labAt(o / 60, l);
    }
    X.set(this.pose, q); q += P * 3; X.set(this.vel, q);
    let g = 0;
    for (const j of this.feet) { G[g++] = this.vel[j * 3]; G[g++] = this.vel[j * 3 + 1]; G[g++] = this.vel[j * 3 + 2]; }
    G[g++] = c * this.rootVel[0] - s * this.rootVel[1]; G[g++] = s * this.rootVel[0] + c * this.rootVel[1];
    const tI = (o) => offs.indexOf(o) * this.TS;
    G[g++] = X[tI(30) + 4]; G[g++] = X[tI(30) + 5]; G[g++] = X[tI(60) + 4]; G[g++] = X[tI(60) + 5];
    G[g++] = X[tI(30) + 2]; G[g++] = X[tI(30) + 3]; G[g++] = X[tI(60) + 2]; G[g++] = X[tI(60) + 3];
    for (let l = 0; l < this.nL; l++) G[g++] = X[tI(0) + 6 + l];
    for (let l = 0; l < this.nL; l++) G[g++] = X[tI(30) + 6 + l];
    const Y = net.forward(G, X);
    for (let i = 0; i < Y.length; i++) if (!Number.isFinite(Y[i])) { this.failures = (this.failures || 0) + 1; this.reset(this.pos[0], this.pos[1], this.yaw); return; }
    // ---- outputs
    let r = 0; const nP = new Float32Array(P * 3), nV = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) nP[i] = Y[r++];
    for (let i = 0; i < P * 3; i++) nV[i] = Y[r++];
    let vRx = Y[r++], vRz = Y[r++], yawRate = clamp(Y[r++], -8, 8);
    const vm = Math.hypot(vRx, vRz); if (vm > 4) { vRx *= 4 / vm; vRz *= 4 / vm; }
    // stopping and standing: the network brakes from a walk in a quarter of a second and then never quite stops (it
    // creeps on at 0.13-0.18 m/s: 78 cm in 5 s). With no input the body follows its own critically damped stop instead
    // (half-life stopHalfLife: ~0.75 s from a walk to rest, one or two steps) and then stays put; the network keeps
    // animating the steps. Eased in and out over 0.2 s, so starting to move again hands back smoothly.
    this.stillW += ((des.moving ? 0 : 1) - this.stillW) * (1 - Math.exp(-dt / 0.2));
    if (des.moving || !this.stopV) this.stopV = { v: this.rootVel.slice(), a: [0, 0] };
    else {
      const om = 2 / R.stopHalfLife, e = Math.exp(-om * dt), sv = this.stopV;
      for (let i = 0; i < 2; i++) { const j1 = sv.a[i] + sv.v[i] * om; sv.v[i] = e * (sv.v[i] + j1 * dt); sv.a[i] = e * (sv.a[i] - j1 * om * dt); }
    }
    if (this.stillW > 1e-3 && !globalThis.MOVY_NO_STILL) {
      const k = this.stillW, sx = c * this.stopV.v[0] - s * this.stopV.v[1], sz = s * this.stopV.v[0] + c * this.stopV.v[1]; // planned stop, root frame
      vRx = lerp(vRx, sx, k); vRz = lerp(vRz, sz, k);
      yawRate *= 1 - k * (1 - clamp((Math.abs(yawRate) - 0.15) / 0.35, 0, 1));
    }
    let wvx = c * vRx + s * vRz, wvz = -s * vRx + c * vRz; const oldPos = this.pos.slice(), oldYaw = this.yaw;
    // straight lines: walking straight, the network crabs a little (its travel 2-3 degrees off its facing: 35 cm sideways
    // over 8 s, weaving 9 cm). While facing and travel agree with the asked direction (not turning, not strafing), most
    // of the sideways part of the body's motion is taken out; the body's own sway stays in the pose
    const dvm = Math.hypot(des.v[0], des.v[1]);
    if (des.moving && dvm > 0.3 && !this.cmd?.face) {
      const ux = des.v[0] / dvm, uz = des.v[1] / dvm, along = wvx * ux + wvz * uz, lx = wvx - along * ux, lz = wvz - along * uz;
      const turn = Math.abs(wrapA(des.yaw - this.yaw)), k = this.straight * (1 - clamp((turn - 0.1) / 0.25, 0, 1));
      wvx -= k * lx; wvz -= k * lz; this.travelDir = k > 0 ? [ux, uz] : null;
    } else this.travelDir = null;
    this.pos[0] += wvx * dt; this.pos[1] += wvz * dt; this.yaw = wrapA(this.yaw + yawRate * dt); this.rootVel = [wvx, wvz];
    const c1 = Math.cos(this.yaw), s1 = Math.sin(this.yaw);
    this.future = fut.map(() => {
      const px = Y[r++], pz = Y[r++], fx = Y[r++], fz = Y[r++], vx = Y[r++], vz = Y[r++], dn = Math.hypot(fx, fz) || 1;
      return { x: this.pos[0] + c1 * px + s1 * pz, z: this.pos[1] - s1 * px + c1 * pz, dx: (c1 * fx + s1 * fz) / dn, dz: (-s1 * fx + c1 * fz) / dn, vx: c1 * vx + s1 * vz, vz: -s1 * vx + c1 * vz };
    });
    this.contacts = [Y[r++], Y[r++], Y[r++], Y[r++]];
    for (let k = 0; k < 4; k++) { const cc = clamp(this.contacts[k], 0, 1); this.cS[k] += (cc - this.cS[k]) * (1 - Math.exp(-dt / (cc > this.cS[k] ? 0.025 : 0.045))); }
    // pose: average of the predicted pose and the previous pose carried forward by the predicted velocities
    const oc = Math.cos(oldYaw), os = Math.sin(oldYaw);
    for (let j = 0; j < P; j++) {
      const x0 = this.pose[j * 3], z0 = this.pose[j * 3 + 2];
      const wx = oldPos[0] + oc * x0 + os * z0 + (c1 * nV[j * 3] + s1 * nV[j * 3 + 2]) * dt, wy = this.pose[j * 3 + 1] + nV[j * 3 + 1] * dt;
      const wz = oldPos[1] - os * x0 + oc * z0 + (-s1 * nV[j * 3] + c1 * nV[j * 3 + 2]) * dt;
      const dx = wx - this.pos[0], dz = wz - this.pos[1];
      const bw = globalThis.MOVY_HUMAN_BLEND ?? 0.5;
      nP[j * 3] = lerp(c1 * dx - s1 * dz, nP[j * 3], bw); nP[j * 3 + 1] = lerp(wy, nP[j * 3 + 1], bw); nP[j * 3 + 2] = lerp(s1 * dx + c1 * dz, nP[j * 3 + 2], bw);
    }
    // keep the actor's bone lengths
    for (let j = 1; j < P; j++) {
      const p = this.parents[j], L = this.rest[j];
      const dx = nP[j * 3] - nP[p * 3], dy = nP[j * 3 + 1] - nP[p * 3 + 1], dz = nP[j * 3 + 2] - nP[p * 3 + 2], d = Math.hypot(dx, dy, dz);
      if (d < 1e-6) continue;
      nP[j * 3] = nP[p * 3] + dx / d * L; nP[j * 3 + 1] = nP[p * 3 + 1] + dy / d * L; nP[j * 3 + 2] = nP[p * 3 + 2] + dz / d * L;
    }
    // root motion from the feet: the network predicts the body's motion and the pose separately, and the two do not
    // quite agree (walking, the body glided on at 0.43 m/s over a planted foot, which then re-stepped 2.5 times a second).
    // Part of how far the planted heel and ball would slide this step (weighted by contact; footRoot, 0.4) is taken off
    // the body's motion and fed back to the network as its own: 0.25 m/s, 1.9 re-steps a second. Taking all of it
    // slows the walk to the legs' pace and unsettles the network (it then sees itself slower than it stepped).
    let fvx = wvx, fvz = wvz;
    // (only moving forward at a walk's pace or faster: slow walks and side or back steps rely on feet that shift under
    // the body, and lose most of their motion to it)
    const kf = (globalThis.MOVY_FOOT_ROOT ?? this.footRoot) * (this.cmd?.face ? 0 : clamp((this.speedAvg - 1.1 * this.scale) / (0.4 * this.scale), 0, 1));
    if (kf > 0) {
      let sx = 0, sz = 0, sw = 0;
      for (let k = 0; k < 4; k++) {
        const w = clamp((this.contacts[k] - 0.5) / 0.4, 0, 1); if (w <= 0) continue;
        const j = this.feet[k] * 3, ox = oldPos[0] + oc * this.pose[j] + os * this.pose[j + 2], oz = oldPos[1] - os * this.pose[j] + oc * this.pose[j + 2];
        const nx = this.pos[0] + c1 * nP[j] + s1 * nP[j + 2], nz = this.pos[1] - s1 * nP[j] + c1 * nP[j + 2];
        sx += w * (nx - ox); sz += w * (nz - oz); sw += w;
      }
      // the slide as a velocity (m/s), capped and smoothed over ~0.08 s so contact changes do not jolt the body
      let cx = 0, cz = 0;
      if (sw > 0) { const k = kf * Math.min(1, sw); cx = k * sx / sw / dt; cz = k * sz / sw / dt; const cm = Math.hypot(cx, cz), cap = 0.8 * this.scale; if (cm > cap) { cx *= cap / cm; cz *= cap / cm; } }
      if (this.travelDir) { const [ux, uz] = this.travelDir, a = cx * ux + cz * uz; cx = a * ux; cz = a * uz; } // along the travel only: it must not push the body sideways
      const cs = this.footCorr || (this.footCorr = [0, 0]), e = 1 - Math.exp(-dt / 0.08);
      cs[0] += (cx - cs[0]) * e; cs[1] += (cz - cs[1]) * e;
      this.pos[0] -= cs[0] * dt; this.pos[1] -= cs[1] * dt; fvx -= cs[0]; fvz -= cs[1];
      if (!globalThis.MOVY_FOOT_ROOT_RENDER_ONLY) this.rootVel = [fvx, fvz];
    }
    this.pose = nP; this.vel = nV;
    this.hist.push({ x: this.pos[0], z: this.pos[1], yaw: this.yaw, vx: fvx, vz: fvz, lab: this.labS.slice() }); if (this.hist.length > 61) this.hist.shift();
    this.speed = Math.hypot(fvx, fvz) * this.scale;
    const w = this.toWorldPose(); this.alive(w, dt, des);
    this.world = this.plantFeet(w, dt);
  }
  toWorldPose() {
    const P = this.P, c = Math.cos(this.yaw), s = Math.sin(this.yaw), S = this.scale, out = new Float32Array(P * 3), wx = this.pos[0] * S, wz = this.pos[1] * S;
    for (let j = 0; j < P; j++) { const x = this.pose[j * 3] * S, z = this.pose[j * 3 + 2] * S; out[j * 3] = wx + c * x + s * z; out[j * 3 + 1] = this.pose[j * 3 + 1] * S; out[j * 3 + 2] = wz - s * x + c * z; }
    return out;
  }
  rnd() { this.seed = (this.seed * 1664525 + 1013904223) >>> 0; return this.seed / 4294967296; }
  // A person standing still is never still: the network settles into one fixed pose, so on top of it the body breathes
  // (~14 breaths a minute), sways a few millimetres over the ankles, every few seconds settles its weight onto one leg
  // (pelvis toward it, the other hip dropping, that knee softening) and now and then glances around. All of it fades
  // in over a second after stopping and out as soon as the character moves. While moving, the head leads turns: it
  // looks toward where the body is turning before the body gets there. Feet are untouched (planting keeps them down).
  alive(w, dt, des) {
    const ix = this.ix, S = this.scale, c = Math.cos(this.yaw), sn = Math.sin(this.yaw), still = this.stillW;
    this.idleT = still > 0.9 ? this.idleT + dt : 0;
    const k = still * clamp(this.idleT / 1.2, 0, 1) ** 2 * (3 - 2 * clamp(this.idleT / 1.2, 0, 1));
    this.breath = (this.breath + dt * 2 * Math.PI * 0.23) % (2 * Math.PI);
    // events: weight shifts and glances (seeded random timing)
    const sh = this.shift, gl = this.glance;
    if (k > 0.5) {
      sh.next -= dt; if (sh.next <= 0) { const r = this.rnd(); sh.target = r < 0.4 ? -1 : r < 0.8 ? 1 : 0; sh.next = 3.5 + 5 * this.rnd(); }
      gl.next -= dt; if (gl.next <= 0) {
        const back = Math.abs(gl.ty) > 0.05; gl.ty = back ? 0 : (this.rnd() < 0.5 ? -1 : 1) * (0.25 + 0.45 * this.rnd()); gl.tp = back ? 0 : (this.rnd() - 0.6) * 0.25;
        gl.next = back ? 2 + 4 * this.rnd() : 0.8 + 1.6 * this.rnd();
      }
    } else { sh.target = 0; gl.ty = 0; gl.tp = 0; sh.next = Math.max(sh.next, 1.5); gl.next = Math.max(gl.next, 1); }
    // head leads turns while moving: a share of the remaining turn, up to 45 degrees
    const lead = des.moving ? clamp(Math.atan2(Math.sin(des.yaw - this.yaw), Math.cos(des.yaw - this.yaw)) * 0.6, -0.8, 0.8) : 0;
    const spring = (o, x, v, t, w2) => { const a = w2 * w2 * (t - o[x]) - 2 * w2 * o[v]; o[v] += a * dt; o[x] += o[v] * dt; };
    spring(sh, 'x', 'v', sh.target, 3.2); spring(gl, 'yaw', 'vy', gl.ty * k + lead, 7); spring(gl, 'pitch', 'vp', gl.tp * k, 6);
    if (k < 1e-3 && Math.abs(sh.x) < 1e-4) return;
    // body frame: left (+x local) and forward (+z local) in world
    const L = [c, -sn], F = [sn, c], feet = new Set(['LeftAnkle', 'LeftToe', 'LeftToeEnd', 'RightAnkle', 'RightToe', 'RightToeEnd'].map((n) => ix[n]));
    const ank = [(w[ix.LeftAnkle * 3] + w[ix.RightAnkle * 3]) / 2, (w[ix.LeftAnkle * 3 + 1] + w[ix.RightAnkle * 3 + 1]) / 2, (w[ix.LeftAnkle * 3 + 2] + w[ix.RightAnkle * 3 + 2]) / 2];
    const t = this.clock, n1 = 0.6 * Math.sin(2 * Math.PI * 0.13 * t) + 0.4 * Math.sin(2 * Math.PI * 0.31 * t + 1.7), n2 = 0.6 * Math.sin(2 * Math.PI * 0.11 * t + 0.4) + 0.4 * Math.sin(2 * Math.PI * 0.27 * t + 2.9);
    const ap = k * 0.008 * n1 * S, ml = k * 0.006 * n2 * S, shift = sh.x * 0.03 * S, hipH = w[ix.Hips * 3 + 1] - ank[1];
    const upper = new Set(['Chest3', 'Chest4', 'Neck', 'Head', 'HeadEnd', 'LeftCollar', 'RightCollar', 'LeftShoulder', 'RightShoulder', 'LeftElbow', 'RightElbow', 'LeftWrist', 'RightWrist', 'LeftWristEnd', 'RightWristEnd'].map((n) => ix[n]));
    const br = Math.sin(this.breath) * k; this.breathS = br;
    for (let j = 0; j < this.P; j++) {
      if (feet.has(j)) continue;
      const hgt = clamp((w[j * 3 + 1] - ank[1]) / Math.max(1e-3, hipH), 0, 1.8); // sway grows with height above the ankles
      const dx = (ml * hgt + shift * Math.min(1, hgt)), dz = ap * hgt;
      w[j * 3] += L[0] * dx + F[0] * dz; w[j * 3 + 2] += L[1] * dx + F[1] * dz;
      if (upper.has(j)) { w[j * 3 + 1] += 0.0035 * S * br; if (j === ix.Chest3 || j === ix.Chest4) { w[j * 3] += F[0] * 0.002 * S * br; w[j * 3 + 2] += F[1] * 0.002 * S * br; } }
    }
    // weight on one leg: that hip rises a little, the other drops (its knee softens through the leg IK)
    const drop = sh.x * 0.012 * S; w[ix.LeftHip * 3 + 1] += drop; w[ix.RightHip * 3 + 1] -= drop;
  }
  // Foot planting: while the heel or the ball of a foot is on the ground (network contacts), that foot stays where it
  // landed; if the network's foot gets maxLag (10-15 cm) away (it turns the body on planted feet in sharp turns) the foot
  // takes a quick small step there instead of sliding; the ankle target follows the planted
  // heel, or hangs from the planted ball when the heel has lifted (push-off), and the leg is re-solved with two-bone
  // IK, the knee bending in its own plane. On lift-off the remaining offset fades out quickly while the foot is moving.
  plantFeet(w, dt) {
    // how fast the body is turning (rad/s), for the feet's steps in a turn-round
    this.turnRate = this.pfYaw === undefined ? 0 : Math.abs(wrapA(this.yaw - this.pfYaw)) / Math.max(dt, 1e-4); this.pfYaw = this.yaw;
    // (motion matching: the recordings' heel contacts are on / off; the ankle's switch from the heel to rolling on the
    // ball eases over ~0.06 s instead of jumping in one frame)
    if (this.moves) { this.heelS ||= [1, 1]; const kh = 1 - Math.exp(-dt / 0.06); for (let k = 0; k < 2; k++) this.heelS[k] += (this.contacts[k * 2] - this.heelS[k]) * kh; }
    const S = this.scale, maxLag = (globalThis.MOVY_HUMAN_MAXLAG ?? this.maxLag ?? 0.1) * S, ix = this.ix;
    for (let side = 0; side < 2; side++) {
      const sd = side ? 'Right' : 'Left', h = ix[`${sd}Hip`], k = ix[`${sd}Knee`], a = ix[`${sd}Ankle`], t = ix[`${sd}Toe`], e = ix[`${sd}ToeEnd`];
      const L = this.locks[side], heel = this.contacts[side * 2], ball = this.contacts[side * 2 + 1], on = Math.max(heel, ball);
      const Ax = w[a * 3], Ay = w[a * 3 + 1], Az = w[a * 3 + 2], Tx = w[t * 3], Tz = w[t * 3 + 2];
      if (!L.on && on > 0.5) { L.on = true; L.a = [Ax, Az]; L.t = [Tx, Tz]; }
      else if (L.on && on < 0.3) { L.on = false; L.re = null; L.off = [L.gx - Ax, L.gz - Az]; }
      let gx, gz, lift = 0;
      if (L.on && L.re) {
        // a quick re-step: the foot lifts a little and is placed where the network's foot now is (instead of sliding)
        L.re.u = Math.min(1, L.re.u + dt / L.re.dur); const e2 = L.re.u * L.re.u * (3 - 2 * L.re.u);
        gx = lerp(L.re.a[0], Ax, e2); gz = lerp(L.re.a[1], Az, e2); lift = 0.03 * S * Math.sin(Math.PI * L.re.u);
        if (L.re.u >= 1) { L.re = null; L.a = [Ax, Az]; L.t = [Tx, Tz]; }
      } else if (L.on) {
        // heel strike before the ball is down: the ball follows the foot's shape; once down it stays
        if (ball < 0.5) { L.t[0] = L.a[0] + (Tx - Ax); L.t[1] = L.a[1] + (Tz - Az); }
        // the network's foot moves on while planted (it turns the body on its feet in sharp turns): rather than sliding
        // the planted foot after it, take a quick small step to where it should be once it falls stepLag behind
        const dx = Tx - L.t[0], dz = Tz - L.t[1], d = Math.hypot(dx, dz);
        // (pushing off - heel up, ball down - the foot is about to lift anyway: a re-step there is a visible hop, so the
        // ball stays pinned unless the foot falls twice as far behind)
        if (this.moves) {
          // real recorded motion: its feet already stay put; the hold only takes out the few centimetres blends and
          // steering add, easing toward the recording's foot (~0.4 s) instead of pinning it and snapping it on with a
          // re-step (which looked like the legs being forced into place)
          const k = 1 - Math.exp(-dt / 0.4);
          L.a[0] += (Ax - L.a[0]) * k; L.a[1] += (Az - L.a[1]) * k; L.t[0] += (Tx - L.t[0]) * k; L.t[1] += (Tz - L.t[1]) * k;
          // turning round fast (the body swung over its planted feet, which then slid after it, 0.3 m/s in a turn-round):
          // a planted foot that falls 8 cm behind the recording's takes a quick step there, never both at once
          const other = this.locks[1 - side];
          if (this.turnRate > 1.5 && d > 0.08 * S && !other.re && other.on) L.re = { u: 0, dur: 0.22, a: L.a.slice() };
        } else if (d > maxLag * (heel < 0.5 ? 2 : 1)) L.re = { u: 0, dur: 0.2, a: L.a.slice() };
        // heel down: the ankle stays; heel up (push-off): the ankle rolls about the planted ball with the network's foot
        const hw = clamp(((this.moves ? this.heelS[side] : heel) - 0.3) / 0.4, 0, 1), px = L.t[0] + (Ax - Tx), pz = L.t[1] + (Az - Tz);
        gx = lerp(px, L.a[0], hw); gz = lerp(pz, L.a[1], hw); L.a[0] = gx; L.a[1] = gz;
        if (L.re) L.re.a = [gx, gz];
      } else {
        const fade = Math.exp(-dt / 0.08); L.off[0] *= fade; L.off[1] *= fade; gx = Ax + L.off[0]; gz = Az + L.off[1];
      }
      L.gx = gx; L.gz = gz;
      // hip-knee-ankle: ankle to its goal (soft reach), the foot keeps its shape, the knee bends in the network's plane
      const Hx = w[h * 3], Hy = w[h * 3 + 1], Hz = w[h * 3 + 2], Kx = w[k * 3], Ky = w[k * 3 + 1], Kz = w[k * 3 + 2];
      const l1 = this.rest[k] * S, l2 = this.rest[a] * S, reach = l1 + l2; // thigh, shin
      // soft reach only beyond what the network's own leg does (at least 97%, at most 99.5% of full extension): legs
      // straighten at heel strike as recorded (a fixed 5% soft zone kept every knee bent 17-25 degrees: a crouched,
      // floaty glide), while a planted foot pulled out of reach is still eased in instead of snapping the knee straight
      const netDist = Math.hypot(Ax - Hx, Ay - Hy, Az - Hz), hard = Math.min(reach * 0.995, Math.max(netDist, reach * 0.97)), soft = reach - hard;
      let nx = gx - Hx, ny = Ay + lift - Hy, nz = gz - Hz; const dist = Math.hypot(nx, ny, nz) || 1e-6;
      const dd = dist > hard ? hard + soft * (1 - Math.exp(-(dist - hard) / soft)) : dist; nx /= dist; ny /= dist; nz /= dist;
      const Ex = Hx + nx * dd, Ey = Hy + ny * dd, Ez = Hz + nz * dd, sx = Ex - Ax, sy = Ey - Ay, sz = Ez - Az;
      for (const j of [a, t, e]) { w[j * 3] += sx; w[j * 3 + 1] += sy; w[j * 3 + 2] += sz; }
      const cl = clamp(dd, Math.abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4), aa = (l1 * l1 - l2 * l2 + cl * cl) / (2 * cl), hh = Math.sqrt(Math.max(0, l1 * l1 - aa * aa));
      // the knee bends toward where the recorded / predicted knee is, plus a little of the body's forward: on a nearly
      // straight leg the knee lies almost on the hip-ankle line and its sideways direction is noise; alone it flicked
      // the knee sideways or backwards for a frame or two (leg snaps up to ~1000 m/s^2 in turns)
      // (crouched, the knees also push out over the toes, as people crouch; drawn straight from the recorded bent-knee
      // walk sunk deeper, they caved in and touched)
      const fb = 0.15 * l1, ko = (this.crouchW ?? 0) * 0.2 * l1 * (side ? -1 : 1);
      const px = Kx - Hx + Math.sin(this.yaw) * fb + Math.cos(this.yaw) * ko, py = Ky - Hy, pz = Kz - Hz + Math.cos(this.yaw) * fb - Math.sin(this.yaw) * ko, pd = px * nx + py * ny + pz * nz, qx = px - nx * pd, qy = py - ny * pd, qz = pz - nz * pd, qn = Math.hypot(qx, qy, qz) || 1;
      w[k * 3] = Hx + nx * aa + qx / qn * hh; w[k * 3 + 1] = Hy + ny * aa + qy / qn * hh; w[k * 3 + 2] = Hz + nz * aa + qz / qn * hh;
    }
    // feet never below the floor
    for (const n of ['LeftToeEnd', 'RightToeEnd', 'LeftToe', 'RightToe']) { const j = ix[n]; if (w[j * 3 + 1] < 0.004 * S) w[j * 3 + 1] = 0.004 * S; }
    return w;
  }
  // ---------------------------------------------------------------- body
  // A person built from shapes, sized from the skeleton's bone lengths: one skinned torso (pelvis, waist and chest bones,
  // so it bends and twists with the spine), limbs turned on a lathe with real muscle profiles, a t-shirt, trousers and
  // sneakers, hair. style: { skin, shirt, pants, shoes, hair } colours.
  buildBody() {
    const T = this.THREE, S = this.scale, st = this.style, ix = this.ix;
    const mat = (c, r) => new T.MeshStandardMaterial({ color: c, roughness: r, metalness: 0 });
    this.mSkin = mat(st.skin || '#c99a7a', 0.55); this.mShirt = mat(st.shirt || '#4f6d8f', 0.82); this.mPants = mat(st.pants || '#2f3644', 0.88);
    this.mShoe = mat(st.shoes || '#ebe7df', 0.6); this.mSole = mat('#3b3734', 0.75); this.mHair = mat(st.hair || '#3a2a1f', 0.8); this.mDark = mat('#1f1c1b', 0.35);
    this.sphere = new T.SphereGeometry(1, 28, 18);
    const mesh = (geo, m) => { const o = new T.Mesh(geo, m); o.castShadow = true; o.receiveShadow = false; this.root.add(o); return o; }; // no self-shadowing: overlapping parts made shadow-map stairs
    this.buildTorso();
    this.parts = { head: mesh(this.sphere, this.mSkin), jaw: mesh(this.sphere, this.mSkin), nose: mesh(this.sphere, this.mSkin), hair: mesh(this.sphere, this.mHair) };
    this.parts.eyes = [0, 1].map(() => mesh(this.sphere, this.mDark));
    this.parts.ears = [0, 1].map(() => mesh(this.sphere, this.mSkin));
    // limbs: lathe-turned at the bone's (fixed) length; profile = [[fraction along the bone, radius (m)], ...]
    this.limbs = [];
    const L = (a, b, prof, m, from = 0, to = 1) => {
      const len = this.rest[ix[b]] * S, pts = prof.filter(([u]) => u >= from - 1e-6 && u <= to + 1e-6).map(([u, r]) => new T.Vector2(r * S, u * len));
      this.limbs.push({ a: ix[a], b: ix[b], len, o: mesh(new T.LatheGeometry(pts, 22), m) });
    };
    L('Neck', 'Head', [[0, 0.056], [0.6, 0.05], [1, 0.047]], this.mSkin);
    for (const sd of ['Left', 'Right']) {
      L(`${sd}Collar`, `${sd}Shoulder`, [[0, 0.05], [1, 0.06]], this.mShirt);
      L(`${sd}Shoulder`, `${sd}Elbow`, [[0, 0.05], [0.3, 0.051], [0.6, 0.043], [0.88, 0.038], [1, 0.036]], this.mSkin);
      L(`${sd}Shoulder`, `${sd}Elbow`, [[0, 0.059], [0.35, 0.057], [0.42, 0.056]], this.mShirt);           // short sleeve
      L(`${sd}Elbow`, `${sd}Wrist`, [[0, 0.037], [0.2, 0.041], [0.55, 0.034], [0.85, 0.027], [1, 0.025]], this.mSkin);
      L(`${sd}Hip`, `${sd}Knee`, [[0, 0.088], [0.25, 0.082], [0.6, 0.068], [0.9, 0.056], [1, 0.055]], this.mPants);
      L(`${sd}Knee`, `${sd}Ankle`, [[0, 0.055], [0.3, 0.054], [0.7, 0.05], [1, 0.048]], this.mPants);         // straight trouser leg
    }
    const jr = [['Shoulder', 0.06, this.mShirt], ['Elbow', 0.037, this.mSkin], ['Wrist', 0.026, this.mSkin], ['Knee', 0.056, this.mPants]];
    this.joints = jr.flatMap(([n, r, m]) => ['Left', 'Right'].map((sd) => ({ j: ix[sd + n], r: r * S, o: mesh(this.sphere, m) })));
    this.hands = ['Left', 'Right'].map((sd) => ({ a: ix[`${sd}Wrist`], b: ix[`${sd}WristEnd`], o: mesh(this.sphere, this.mSkin), thumb: mesh(this.sphere, this.mSkin), side: sd === 'Left' ? 1 : -1 }));
    this.footM = ['Left', 'Right'].map((sd) => ({ a: ix[`${sd}Ankle`], t: ix[`${sd}Toe`], e: ix[`${sd}ToeEnd`], foot: mesh(this.sphere, this.mShoe), toes: mesh(this.sphere, this.mShoe), sole: mesh(this.sphere, this.mSole) }));
    this.tmp = { a: new T.Vector3(), b: new T.Vector3(), c: new T.Vector3(), d: new T.Vector3(), x: new T.Vector3(), y: new T.Vector3(), z: new T.Vector3(), m: new T.Matrix4(), up: new T.Vector3(0, 1, 0) };
    this.v = Object.fromEntries(['hips', 'chest', 'neckB', 'head', 'headE', 'left', 'leftC', 'upP', 'fwdP', 'upC', 'fwdC', 'ch2', 'hUp', 'hF', 'hL', 'e', 'bf', 'bu', 'heel', 'fu', 'lw', 'uw'].map((k) => [k, new T.Vector3()]));
  }
  // the torso: a lathe-like shell with elliptical rings (hips, waist, chest, shoulders), skinned to three bones that
  // follow the network's pelvis, waist and chest
  buildTorso() {
    const T = this.THREE, S = this.scale, R = (n) => this.rest[this.ix[n]] * S;
    const yW = R('Chest') + R('Chest2'), yC = yW + R('Chest3') + R('Chest4'), yN = yC + R('Neck');
    this.torsoY = [0, yW, yC];
    // [height as a fraction of hips-to-neck, half width (m), depth / width, forward offset (m)]
    const prof = [[-0.24, 0.03, 0.8, -0.01], [-0.215, 0.1, 0.72, -0.012], [-0.15, 0.158, 0.7, -0.016], [-0.06, 0.168, 0.68, -0.012], [0.06, 0.16, 0.64, -0.004],
      [0.22, 0.142, 0.62, 0.004], [0.4, 0.145, 0.63, 0.008], [0.58, 0.163, 0.66, 0.014], [0.74, 0.176, 0.66, 0.016], [0.87, 0.184, 0.62, 0.008],
      [0.95, 0.158, 0.66, 0.0], [1.0, 0.09, 0.85, 0.0], [1.04, 0.058, 1.0, 0.0]];
    const at = (f, k) => { let i = 1; while (i < prof.length - 1 && prof[i][0] < f) i++; const a = prof[i - 1], b = prof[i], u = clamp((f - a[0]) / (b[0] - a[0]), 0, 1), e = u * u * (3 - 2 * u); return lerp(a[k], b[k], e); };
    const rings = 52, seg = 30, f0 = prof[0][0], f1 = prof[prof.length - 1][0], pos = [], idx = [], si = [], sw = [];
    const wts = (y) => { // pelvis -> waist -> chest, smooth
      const a = clamp((y - 0.08 * yN) / (yW - 0.08 * yN), 0, 1), b = clamp((y - yW) / (yC - yW), 0, 1), sa = a * a * (3 - 2 * a), sb = b * b * (3 - 2 * b);
      return y < yW ? [1 - sa, sa, 0] : [0, 1 - sb, sb];
    };
    for (let r = 0; r <= rings; r++) {
      const f = f0 + (f1 - f0) * r / rings, y = f * yN, hw = at(f, 1) * S, dr = at(f, 2), zo = at(f, 3) * S, w = wts(y);
      for (let k = 0; k <= seg; k++) { const th = (k / seg) * Math.PI * 2; pos.push(hw * Math.cos(th), y, zo + hw * dr * Math.sin(th)); si.push(0, 1, 2, 0); sw.push(w[0], w[1], w[2], 0); }
    }
    // trousers below the shirt's hem, shirt above: one shell, two materials (two overlapping shells flickered)
    const hem = Math.round(rings * (0.02 - f0) / (f1 - f0));
    for (let r = 0; r < rings; r++) for (let k = 0; k < seg; k++) { const a = r * (seg + 1) + k, b = a + seg + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); }
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setIndex(idx);
    g.addGroup(0, hem * seg * 6, 0); g.addGroup(hem * seg * 6, (rings - hem) * seg * 6, 1);
    g.setAttribute('skinIndex', new T.Uint16BufferAttribute(si, 4)); g.setAttribute('skinWeight', new T.Float32BufferAttribute(sw, 4)); g.computeVertexNormals();
    const bones = this.torsoY.map((y) => { const b = new T.Bone(); b.position.set(0, y, 0); return b; });
    const m = new T.SkinnedMesh(g, [this.mPants, this.mShirt]); m.castShadow = true; m.frustumCulled = false; bones.forEach((b) => m.add(b)); m.updateMatrixWorld(true);
    m.bind(new T.Skeleton(bones)); this.root.add(m); this.torso = { mesh: m, bones };
  }
  render(W, dt) {
    if (this.rig) {
      // hands close loosely as the body speeds up into a run
      this.grip = (this.grip ?? 0) + ((this.style ? 0 : clamp(((this.speedAvg ?? 0) / this.scale - 1.8) / 1.2, 0, 1)) - (this.grip ?? 0)) * 0.05;
      const g = this.glance, look = this.look || (this.look = {}); look.yaw = g.yaw; look.pitch = g.pitch; look.face = this.faceS;
      look.move = clamp(((this.speedAvg ?? 0) / this.scale - 0.2) / 0.9, 0, 1); look.dt = dt ?? 1 / 60; // 0 standing - 1 at a walk's pace
      look.contacts = this.cS; // heel / ball contacts (smoothed), for the leg muscles
      look.aim = this.aim || 0; // first-person view pitch (set by the game), the upper body follows
      this.aimYawS = (this.aimYawS ?? 0) + ((this.aimYaw || 0) - (this.aimYawS ?? 0)) * (1 - Math.exp(-(dt ?? 1 / 60) / 0.15)); look.aimYaw = this.aimYawS;
      // the spine's own dynamics: the chest leans into speeding up (forward) and slowing down (back), and into a turn
      // (toward its inside, more at speed: the centripetal pull), on an underdamped spring (~2.2 Hz, damping 0.45) so it
      // overshoots a little and settles, as a real torso does
      { const v = this.rootVel || [0, 0], pv = this.spV || v, h = Math.max(dt ?? 1 / 60, 1e-3), s = this.spS || (this.spS = { p: 0, pv: 0, r: 0, rv: 0, ax: 0, az: 0 });
        this.spV = v.slice(); const k = 1 - Math.exp(-h / 0.08); s.ax += ((v[0] - pv[0]) / h * this.scale - s.ax) * k; s.az += ((v[1] - pv[1]) / h * this.scale - s.az) * k;
        const f = this.yaw, aF = s.ax * Math.sin(f) + s.az * Math.cos(f), aL = s.ax * Math.cos(f) - s.az * Math.sin(f);
        const tp = clamp(aF * 0.025, -0.14, 0.14), tr = clamp(-aL * 0.025, -0.16, 0.16), w = 2 * Math.PI * 2.2, z = 0.45;
        s.pv += (w * w * (tp - s.p) - 2 * z * w * s.pv) * h; s.p += s.pv * h; s.rv += (w * w * (tr - s.r) - 2 * z * w * s.rv) * h; s.r += s.rv * h;
        look.spine = { pitch: s.p, roll: s.r }; }
      // running form (motion matching), set against a filmed runner and sprinter: the trunk leans further into a run
      // (+3 degrees at a jog's pace, +8 at a sprint's), the arms swing wider and further back
      if (this.moves) { const v = this.style ? 0 : (this.speedAvg ?? 0) / this.scale; look.sprint = clamp((v - 3.4) / 1.0, 0, 1); look.runLean = 4 * clamp((v - 2.0) / 0.8, 0, 1) + 7 * look.sprint;
        look.runArms = this.runArms || (this.runArms = { gain: 1.9, back: 18, sprintGain: 1.3, sprintBack: 12 }); }
      this.rig.pose(W, look, this.grip); return;
    }
    const T = this.tmp, S = this.scale, V = (j, out) => out.set(W[j * 3], W[j * 3 + 1], W[j * 3 + 2]);
    const blob = (o, p, fwd, up, rx, ry, rz) => { // ellipsoid at p: z along fwd, y along up (uses T.x, T.y, T.z, T.m)
      T.z.copy(fwd).normalize(); T.x.crossVectors(up, T.z).normalize(); T.y.crossVectors(T.z, T.x); T.m.makeBasis(T.x, T.y, T.z);
      o.position.copy(p); o.quaternion.setFromRotationMatrix(T.m); o.scale.set(rx, ry, rz);
    };
    // bone frame: x = left, y = up (along the spine), z = forward
    const frame = (b, p, left, up) => { T.y.copy(up).normalize(); T.x.copy(left).addScaledVector(T.y, -left.dot(T.y)).normalize(); T.z.crossVectors(T.x, T.y); T.m.makeBasis(T.x, T.y, T.z); b.position.copy(p); b.quaternion.setFromRotationMatrix(T.m); };
    const ix = this.ix, p = this.parts, v = this.v;
    const hips = V(ix.Hips, v.hips), neckB = V(ix.Neck, v.neckB), head = V(ix.Head, v.head), headE = V(ix.HeadEnd, v.headE);
    const left = v.left.subVectors(V(ix.LeftHip, T.a), V(ix.RightHip, T.b)).normalize(), leftC = v.leftC.subVectors(V(ix.LeftShoulder, T.a), V(ix.RightShoulder, T.b)).normalize();
    const upP = v.upP.subVectors(V(ix.Chest, T.a), hips).normalize(), fwdP = v.fwdP.crossVectors(left, upP).normalize();
    const chest = V(ix.Chest3, v.chest), upC = v.upC.subVectors(neckB, chest).normalize(), fwdC = v.fwdC.crossVectors(leftC, upC).normalize();
    // torso bones: pelvis, waist (between), chest; the chest breathes
    const [b0, b1, b2] = this.torso.bones;
    frame(b0, hips, left, upP);
    frame(b1, V(ix.Chest2, v.ch2), v.lw.copy(left).add(leftC), v.uw.subVectors(V(ix.Chest3, T.c), V(ix.Chest, T.d)));
    frame(b2, V(ix.Chest4, T.c), leftC, upC);
    const br = 1 + 0.012 * (this.breathS || 0); b2.scale.set(br, 1 + 0.004 * (this.breathS || 0), br);
    // head: up along Head -> HeadEnd, facing the chest's forward, turned where it looks
    const hUp = v.hUp.subVectors(headE, head).normalize(), hF = v.hF.copy(fwdC).addScaledVector(hUp, -fwdC.dot(hUp)).normalize();
    { // the recorded actor walks looking a little down: carry the head ~10 degrees higher, plus any glance
      const yaw = this.glance?.yaw || 0, pitch = (this.glance?.pitch || 0) - 0.17;
      hF.applyAxisAngle(hUp, yaw); const side = v.hL.crossVectors(hUp, hF).normalize();
      hF.applyAxisAngle(side, pitch); hUp.applyAxisAngle(side, pitch);
    }
    const hL = v.hL.crossVectors(hUp, hF);
    const hc = T.d.copy(head).addScaledVector(hUp, 0.085 * S).addScaledVector(hF, 0.012 * S);
    blob(p.head, hc, hF, hUp, 0.074 * S, 0.098 * S, 0.092 * S);
    blob(p.hair, T.a.copy(hc).addScaledVector(hUp, 0.018 * S).addScaledVector(hF, -0.016 * S), hF, hUp, 0.08 * S, 0.092 * S, 0.094 * S);
    blob(p.jaw, T.a.copy(hc).addScaledVector(hUp, -0.048 * S).addScaledVector(hF, 0.018 * S), hF, hUp, 0.054 * S, 0.046 * S, 0.058 * S);
    blob(p.nose, T.a.copy(hc).addScaledVector(hUp, -0.01 * S).addScaledVector(hF, 0.09 * S), hF, hUp, 0.011 * S, 0.019 * S, 0.016 * S);
    p.eyes.forEach((o, k) => { o.position.copy(hc).addScaledVector(hUp, 0.014 * S).addScaledVector(hF, 0.078 * S).addScaledVector(hL, (k ? -1 : 1) * 0.031 * S); o.scale.setScalar(0.0095 * S); });
    p.ears.forEach((o, k) => blob(o, T.a.copy(hc).addScaledVector(hL, (k ? -1 : 1) * 0.073 * S).addScaledVector(hF, -0.004 * S), hF, hUp, 0.011 * S, 0.026 * S, 0.018 * S));
    // limbs and joints
    for (const l of this.limbs) {
      const a = V(l.a, T.a), d = V(l.b, T.b).sub(a), len = d.length() || 1e-6;
      l.o.position.copy(a); l.o.quaternion.setFromUnitVectors(T.up, d.multiplyScalar(1 / len)); l.o.scale.set(1, len / l.len, 1);
    }
    for (const j of this.joints) { V(j.j, j.o.position); j.o.scale.setScalar(j.r); }
    for (const h of this.hands) {
      const a = V(h.a, T.a), d = V(h.b, T.b).sub(a), n = d.length();
      blob(h.o, T.c.copy(a).addScaledVector(d, 0.42), d, fwdC, 0.022 * S, 0.044 * S, n * 0.45);
      blob(h.thumb, T.c.copy(a).addScaledVector(d, 0.25).addScaledVector(fwdC, 0.02 * S), d, fwdC, 0.012 * S, 0.012 * S, n * 0.18);
    }
    // feet: sneakers, rigid with the ankle -> ball bone (the heel sits 9 cm "below" the ankle in the foot's frame, so the
    // foot rolls as one piece at push-off), toe box along the ball -> toe-tip segment, a darker sole under both
    for (const f of this.footM) {
      const a = V(f.a, T.a), t = V(f.t, T.b), e = V(f.e, v.e);
      const fd = T.c.subVectors(t, a).normalize(), fu = v.fu.crossVectors(fd, left).normalize();
      const heel = v.heel.copy(a).addScaledVector(fu, -0.09 * S).addScaledVector(fd, -0.012 * S), d = T.c.subVectors(t, heel), dl = d.length();
      blob(f.foot, T.d.copy(heel).add(t).multiplyScalar(0.5).addScaledVector(fu, 0.026 * S), d, fu, 0.048 * S, 0.046 * S, dl * 0.5 + 0.032 * S);
      blob(f.sole, T.d.copy(heel).add(t).multiplyScalar(0.5).addScaledVector(fu, -0.004 * S).addScaledVector(d, 0.08), d, fu, 0.05 * S, 0.016 * S, dl * 0.62 + 0.04 * S);
      const d2 = T.c.subVectors(e, t);
      blob(f.toes, T.d.copy(t).addScaledVector(d2, 0.35).addScaledVector(fu, 0.008 * S), d2, fu, 0.046 * S, 0.028 * S, d2.length() * 0.5 + 0.028 * S);
    }
  }
}
