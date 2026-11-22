// Rabbit locomotion. The animal network learned from a dog, and a dog's legs are the wrong pattern for a rabbit: rabbits
// move both hind legs together (they hop) and run with a half-bound. So for the rabbit the network keeps steering (where
// the body goes, how fast, how it turns, and the leap / lie down / rear up actions), and this file poses the legs and
// back procedurally from what is known of rabbit gaits:
//
//   slow (hop-walk): the front paws step one after the other, then both hind feet come forward together (lifting only
//     once both front paws are down) and land under the body; at least two feet are always down, and the back rounds
//     as the hind feet come through.
//   fast (half-bound): both hind feet push off together into a flight; the front paws land one after the other (the
//     second about a twelfth of a stride after the first); the back curls so the hind feet swing forward past the body
//     and land beside the front paws while those are still down, then the back stretches out at push-off. Hind feet
//     stay down longer than the front paws, and rabbits move on their toes (the heel lifts through the push).
//
// Everything between the two blends with speed (body lengths per second): stance shortens, the front paws' stagger
// shrinks, the back flexes more and the hops come faster. Planted paws stay exactly where they landed, in world space.
//
// The output is the network's own skeleton (27 points, world space), so the rig (animalmesh.js) drives the skinned
// rabbit from it as it does every other animal.

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const frac = (x) => x - Math.floor(x);
const sstep = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const TAU = Math.PI * 2, DEG = Math.PI / 180;
// did the phase pass x while moving from p0 by d (0 <= d < 1)?
const passed = (p0, d, x) => d > 0 && frac(x - p0) > 0 && frac(x - p0) <= d;

// footfall pattern per speed blend s (0 slow hop-walk, 1 half-bound), phases of one stride (front-left lands at 0)
function pattern(s) {
  return {
    td: [0, lerp(0.22, 0.08, s), lerp(0.43, 0.28, s), lerp(0.44, 0.30, s)], // touchdown: LF, RF, LH, RH
    duty: [lerp(0.42, 0.24, s), lerp(0.42, 0.24, s), lerp(0.79, 0.30, s), lerp(0.78, 0.30, s)],
  };
}

export class RabbitGait {
  constructor(animal) {
    this.a = animal; const ix = animal.ix, m = animal.net.meta;
    this.ix = ix; this.P = animal.P;
    // rest pose in the body frame (x left, y up, z forward), lowest paw on the ground. With a skinned model it is the
    // model's own skeleton (its bind pose): the dog-shaped network skeleton put a rabbit's shoulders 5-6 cm too far
    // forward and gave it the dog's long forearm and short paw, so the real front legs stretched out or folded inside
    // the chest to reach the paws the gait planted
    const lp = animal.localPose(m.start_pose), paws = ['LeftHandEnd', 'RightHandEnd', 'LeftFootEnd', 'RightFootEnd'].map((n) => ix[n]);
    if (animal.model) this.fromModel(lp, animal.model);
    const low = Math.min(...paws.map((j) => lp[j * 3 + 1]));
    for (let j = 0; j < this.P; j++) lp[j * 3 + 1] -= low;
    this.rest = lp;
    const R = (n) => { const j = ix[n] * 3; return [lp[j], lp[j + 1], lp[j + 2]]; }, d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    this.R = R; this.len = (a, b) => d(R(a), R(b));
    this.Lb = d(R('Hips'), R('Neck'));                              // body length (pelvis to neck)
    const hipJ = (R('LeftUpLeg')[1] + R('RightUpLeg')[1]) / 2, armJ = (R('LeftArm')[1] + R('RightArm')[1]) / 2;
    this.legs = [
      { front: true, side: 'Left' }, { front: true, side: 'Right' }, { front: false, side: 'Left' }, { front: false, side: 'Right' },
    ].map((L) => {
      const S = L.side, ch = L.front ? [`${S}Arm`, `${S}ForeArm`, `${S}Hand`, `${S}HandEnd`] : [`${S}UpLeg`, `${S}Leg`, `${S}Foot`, `${S}FootEnd`];
      const j = ch.map((n) => ix[n]), tip = R(ch[3]), root = R(ch[0]);
      return { ...L, j, l1: this.len(ch[0], ch[1]), l2: this.len(ch[1], ch[2]), l3: this.len(ch[2], ch[3]),
        // paw's neutral spot: sideways as at rest; fore-aft relative to its hip / shoulder - hind toes a little ahead of
        // the hip (the long hind foot sits under the body), front paws a little ahead of the shoulder
        off: [tip[0], L.front ? 0.05 * (this.len(ch[0], ch[1]) + this.len(ch[1], ch[2])) + 0.55 * this.len(ch[2], ch[3]) : tip[2] - root[2] + 0.2 * this.len(ch[2], ch[3])],
        stance: true, p: [0, 0], lift: [0, 0], land: [0, 0], liftPhase: 0, y: 0 };
    });
    // heights while moving, from the leg lengths: hips over a crouched hind leg (knee and hock bent, heel up about 30
    // degrees), shoulders over a front leg standing nearly straight with the paw at about 45 degrees - rump high, as
    // in a hopping rabbit. Standing still, the hips return toward the model's own resting height.
    const H = this.legs[2], F = this.legs[0];
    this.hipRest = hipJ; this.hipH = 0.82 * (H.l1 + H.l2) + 0.5 * H.l3; this.armH = armJ;
    this.armStand = 0.93 * (F.l1 + F.l2) + 0.7 * F.l3;
    { const a = R(`LeftFoot`), b = R(`LeftFootEnd`); this.restBetaH = Math.asin(clamp((a[1] - b[1]) / Math.max(1e-6, H.l3), 0, 1)); }
    this.hipZ = (R('LeftUpLeg')[2] + R('RightUpLeg')[2]) / 2; this.armZ = (R('LeftArm')[2] + R('RightArm')[2]) / 2; // updated by pose()
    this.hipZ0 = this.hipZ; this.armZ0 = this.armZ; // at rest (where paws settle when the rabbit stops)
    this.phase = 0; this.s = 0; this.moving = false; this.contacts = [1, 1, 1, 1];
    this.out = new Float32Array(this.P * 3); this.planted = false;
  }
  // network points moved onto the model's bones at rest (model space: upright, facing +Z, metres), centred between
  // the hip and shoulder joints; the tail keeps the network's shape, hung from the model's pelvis
  fromModel(lp, model) {
    const ix = this.ix, get = (n) => { const j = ix[n] * 3; return [lp[j], lp[j + 1], lp[j + 2]]; };
    const set = (n, v) => { const j = ix[n] * 3; lp[j] = v[0]; lp[j + 1] = v[1]; lp[j + 2] = v[2]; };
    const R = (o) => { const p = model.restP.get(o); return [p.x, p.y, p.z]; }, V = (p) => [p.x, p.y, p.z];
    const tail = ['Tail', 'Tail1', 'Tail1End'].map((n) => { const a = get(n), h = get('Hips'); return [a[0] - h[0], a[1] - h[1], a[2] - h[2]]; });
    const pts = { Hips: R(model.pelvis), Spine: R(model.pelvis), Spine1: V(model.spine1), Neck: R(model.neck[0]), Head: R(model.head), HeadEnd: V(model.nose0) };
    for (const [S, s] of [['Left', 'L'], ['Right', 'R']]) {
      const f = model.front[s].bones, h = model.hind[s].bones;
      pts[`${S}Shoulder`] = R(f[0] || f[1]); pts[`${S}Arm`] = R(f[1]); pts[`${S}ForeArm`] = R(f[2]); pts[`${S}Hand`] = f[3] ? R(f[3]) : V(model.front[s].tip0); pts[`${S}HandEnd`] = V(model.front[s].tip0);
      pts[`${S}UpLeg`] = R(h[0]); pts[`${S}Leg`] = R(h[1]); pts[`${S}Foot`] = h[2] ? R(h[2]) : V(model.hind[s].tip0); pts[`${S}FootEnd`] = V(model.hind[s].tip0);
    }
    const hz = (pts.LeftUpLeg[2] + pts.RightUpLeg[2]) / 2, sz = (pts.LeftArm[2] + pts.RightArm[2]) / 2, cx = (pts.LeftUpLeg[0] + pts.RightUpLeg[0]) / 2, cz = (hz + sz) / 2;
    for (const [n, v] of Object.entries(pts)) set(n, [v[0] - cx, v[1], v[2] - cz]);
    const hp = get('Hips'); ['Tail', 'Tail1', 'Tail1End'].forEach((n, k) => set(n, [hp[0] + tail[k][0], hp[1] + tail[k][1], hp[2] + tail[k][2]]));
  }
  // body frame -> world (same convention as NeuralAnimal.toWorldPose)
  frame() { const a = this.a, c = Math.cos(a.yaw), s = Math.sin(a.yaw), S = a.scale; return { c, s, x: a.pos[0] * S, z: a.pos[1] * S }; }
  toW(f, x, z) { return [f.x + f.c * x + f.s * z, f.z - f.s * x + f.c * z]; }
  // put every paw down where it stands in the rest pose (also used to hand back from a network-driven action)
  plantAll(fromWorld = null) {
    const f = this.frame();
    for (const L of this.legs) {
      const tip = L.j[3];
      L.p = fromWorld ? [fromWorld[tip * 3], fromWorld[tip * 3 + 2]] : this.toW(f, this.rest[tip * 3], this.rest[tip * 3 + 2]);
      L.stance = true; L.y = 0;
    }
    this.planted = true;
  }
  // dt: real seconds; returns the world pose (Float32Array, P x 3); this.contacts: LF, RF, LH, RH (0 / 1)
  update(dt) {
    const a = this.a, f = this.frame(), Lb = this.Lb, S = a.scale;
    if (!this.planted) this.plantAll();
    // ---- speed, gait blend, stride rate
    const vx = a.rootVel[0] * S * a.timeScale, vz = a.rootVel[1] * S * a.timeScale, v = Math.hypot(vx, vz);
    const vb = v / Lb, sT = sstep((vb - 2) / 4);                     // body lengths per second: < 2 hop-walk, > 6 half-bound
    this.s += (sT - this.s) * (1 - Math.exp(-dt / 0.25));
    const s = this.s, pat = pattern(s);
    // strides per second: ~1.7-2 Hz hop-walk (strides of about a body length), 3.4-4 Hz bounding
    const freq = Math.max(lerp(1.7, 3.4, s) + 0.06 * Math.max(0, vb - 6), (1 - s) * v / (1.15 * Lb));
    // anchors: where each paw belongs now (its hip / shoulder over the ground, plus its neutral offset)
    // anchors: where a paw lands (its hip / shoulder over the ground now, which surges with the hops) or, standing
    // still, where it rests
    const anchor = (L, still = false) => { const r = L.front ? (still ? this.armZ0 : this.armZ) : (still ? this.hipZ0 : this.hipZ); return this.toW(f, L.off[0], r + L.off[1]); };
    // stop only with every paw down and near its resting spot (else keep stepping: settles the feet, turns on the spot)
    const farOf = (L) => { const q = anchor(L, true); return Math.hypot(L.p[0] - q[0], L.p[1] - q[1]) > 0.25 * Lb; };
    const going = v > 0.35 * Lb, wantMove = going || this.legs.some(farOf);
    if (wantMove) this.moving = true;
    else if (this.legs.every((L) => L.stance)) this.moving = false;
    const dPh = this.moving ? Math.min(0.25, freq * dt) : 0, p0 = this.phase;
    this.phase = frac(p0 + dPh);
    // ---- body: hip and shoulder heights, back flex, from the stride phase
    const tdH = pat.td[2], dH = pat.duty[2], mid = frac(tdH + dH + (1 - dH) / 2), foreMid = (pat.td[1] + pat.duty[1]) / 2;
    const act = this.moving ? 1 : 0;
    this.act = lerp(this.act ?? 0, act, 1 - Math.exp(-dt / 0.12)); const A = this.act, ph = this.phase;
    const hipY = lerp(this.hipRest * 0.97, this.hipH * lerp(1, 0.95, s), A) * (1 + A * lerp(0.03, 0.09, s) * Math.cos(TAU * (ph - mid))); // highest in the hop / flight
    const armY = this.armStand * (lerp(1.0, 0.95, s) + A * lerp(0.02, 0.05, s) * Math.cos(TAU * (ph - foreMid - 0.5))); // lowest on the front paws
    const flex = A * lerp(14, 24, s) * DEG * Math.cos(TAU * (ph - tdH));                                   // + rounded (gathered), - stretched
    // surge: the body moves fastest while the hind feet are in the air (mid hind swing) and nearly stops while they are
    // planted, around a steady average (the network's path); without it the planted hind feet trail far behind
    const surge = A * lerp(0.08, 0.04, s) * Lb * Math.sin(TAU * (ph - frac(tdH - (1 - dH) / 2)));
    this.pose(hipY, armY, flex, s, surge);
    // ---- paws: planted paws stay; swinging paws arc from lift-off to a landing spot half a stance ahead of their anchor
    const stanceT = (k) => pat.duty[k] / freq;
    this.legs.forEach((L, k) => {
      const on = pat.td[k], off = frac(on + pat.duty[k]);
      // stopping: a paw that is down stays down unless it is out of place (the hop-walk never has all four down at once)
      if (L.stance && this.moving && (going || farOf(L)) && passed(p0, dPh, off)) { L.stance = false; L.lift = L.p.slice(); L.liftPhase = off; L.landSet = false; }
      else if (!L.stance && (passed(p0, dPh, on) || !this.moving)) { L.stance = true; L.p = L.land.slice(); L.y = 0; }
      if (!L.stance) {
        const span = frac(on - L.liftPhase) || 1, u = clamp(frac(this.phase - L.liftPhase) / span, 0, 1);
        const tLeft = (1 - u) * span / freq, ahead = 0.5 * v * stanceT(k);
        // the landing spot follows the body early in the swing and is fixed for the last third, so the paw slows to
        // a stop as it lands instead of skidding with the body
        if (u < 0.67 || !L.landSet) {
          const q = anchor(L, v < 0.35 * Lb); L.land = [q[0] + vx * tLeft + (v > 1e-4 ? vx / v : 0) * ahead, q[1] + vz * tLeft + (v > 1e-4 ? vz / v : 0) * ahead];
          L.landSet = u >= 0.67;
        }
        const land = L.land;
        const e = sstep(u), legLen = L.l1 + L.l2 + L.l3, h = (L.front ? lerp(0.16, 0.24, s) : lerp(0.12, 0.26, s)) * legLen;
        L.p = [lerp(L.lift[0], land[0], e), lerp(L.lift[1], land[1], e)]; L.y = h * Math.sin(Math.PI * u); L.u = u;
      } else L.u = 0;
      // stance progress (heel lift on the hind feet)
      L.sp = L.stance ? clamp(frac(this.phase - on) / Math.max(1e-3, pat.duty[k]), 0, 1) : 0;
      this.contacts[k] = L.stance ? 1 : 0;
    });
    // ---- legs: paw -> wrist / ankle (paw angle by phase) -> two-bone IK to the shoulder / hip
    const W = this.out, fw = [f.s, f.c];
    for (const L of this.legs) {
      const [r0, r1, r2, r3] = L.j, T = [L.p[0], L.y, L.p[1]];
      // paw segment angle above the ground (radians): hind feet land fairly flat and rise onto the toes through the
      // push; in swing the paw folds back, then reaches forward before landing. Front paws stand steeper.
      let beta;
      if (L.front) beta = L.stance ? lerp(lerp(38, 45, s), lerp(65, 85, s), L.sp) * DEG : lerp(lerp(65, 85, s), lerp(38, 45, s), sstep(L.u)) * DEG + Math.sin(Math.PI * L.u) * lerp(50, 70, s) * DEG;
      else beta = L.stance ? lerp(lerp(28, 32, s), lerp(45, 70, s), L.sp * L.sp) * DEG : lerp(lerp(45, 70, s), lerp(28, 32, s), sstep(L.u)) * DEG + Math.sin(Math.PI * L.u) * lerp(25, 45, s) * DEG;
      if (!this.moving && L.stance && !L.front) beta = lerp(beta, this.restBetaH, 1 - A); // standing still: the model's own foot angle
      const wx = T[0] - fw[0] * Math.cos(beta) * L.l3, wy = T[1] + Math.sin(beta) * L.l3, wz = T[2] - fw[1] * Math.cos(beta) * L.l3;
      const root = [W[r0 * 3], W[r0 * 3 + 1], W[r0 * 3 + 2]];
      // knee / stifle points forward on hind legs, the elbow backward on front legs
      const pole = L.front ? [-fw[0], -0.3, -fw[1]] : [fw[0], -0.2, fw[1]];
      const [K, Wr] = ik(root, [wx, wy, wz], L.l1, L.l2, pole);
      W[r1 * 3] = K[0]; W[r1 * 3 + 1] = K[1]; W[r1 * 3 + 2] = K[2];
      W[r2 * 3] = Wr[0]; W[r2 * 3 + 1] = Wr[1]; W[r2 * 3 + 2] = Wr[2];
      // the paw hangs from where the wrist / ankle really is (short of the target if the leg could not reach)
      W[r3 * 3] = Wr[0] + (T[0] - wx); W[r3 * 3 + 1] = Math.max(0, Wr[1] + (T[1] - wy)); W[r3 * 3 + 2] = Wr[2] + (T[2] - wz);
    }
    return W;
  }
  // body points (everything but the legs below the hips / shoulders), world space
  pose(hipY, armY, flex, s, surge = 0) {
    const ix = this.ix, rest = this.rest, W = this.out, f = this.frame(), P = this.P;
    const R = (n) => { const j = ix[n] * 3; return [rest[j], rest[j + 1], rest[j + 2]]; };
    const rot = (v, th) => [v[0], v[1] * Math.cos(th) + v[2] * Math.sin(th), v[2] * Math.cos(th) - v[1] * Math.sin(th)]; // pitch, + nose up
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    const hips0 = R('Hips'), sp10 = R('Spine1'), neck0 = R('Neck');
    const hipJ0 = sub(R('LeftUpLeg'), hips0)[1] / 2 + sub(R('RightUpLeg'), hips0)[1] / 2;
    // pelvis and chest pitch: the back's flex splits between them; the whole body pitches so the shoulders sit at armY
    const place = (pitch) => {
      const thP = pitch + flex / 2, thC = pitch - flex / 2;
      const hips = [hips0[0], 0, hips0[2] + flex * this.Lb * 0.12 + surge];       // a gathered back pulls the hips forward
      hips[1] = hipY - rot([0, hipJ0, 0], thP)[1];
      const sp1 = add(hips, rot(sub(sp10, hips0), thP));
      return { thP, thC, hips, sp1 };
    };
    let pitch = 0, b = place(0);
    for (let it = 0; it < 2; it++) {                                            // two Newton steps on the shoulder height
      const armRel = rot(sub(R('LeftArm'), sp10), b.thC), arm = add(b.sp1, armRel), dz = arm[2] - b.hips[2];
      pitch += Math.atan2(armY - arm[1], Math.max(0.05, dz)); pitch = clamp(pitch, -0.6, 0.6); b = place(pitch);
    }
    const local = new Float32Array(P * 3), setL = (n, v) => { const j = ix[n] * 3; local[j] = v[0]; local[j + 1] = v[1]; local[j + 2] = v[2]; };
    const pel = (n) => add(b.hips, rot(sub(R(n), hips0), b.thP)), che = (n) => add(b.sp1, rot(sub(R(n), sp10), b.thC));
    for (const n of ['Hips', 'Spine', 'LeftUpLeg', 'RightUpLeg', 'Tail', 'Tail1', 'Tail1End']) setL(n, pel(n));
    for (const n of ['Spine1', 'Neck', 'LeftShoulder', 'RightShoulder', 'LeftArm', 'RightArm']) setL(n, che(n));
    // head: held steadier than the body (most of the chest's pitch, and all of the rest pose's levelling pitch, is taken
    // out at the neck); carried a little high when hopping slowly, lower and forward at speed
    const neck = che('Neck'), thH = b.thC * 0.3 - (this.a.pitch || 0) + lerp(8, -4, s) * DEG;
    for (const n of ['Head', 'HeadEnd']) setL(n, add(neck, rot(sub(R(n), neck0), thH)));
    this.hipZ = (local[ix.LeftUpLeg * 3 + 2] + local[ix.RightUpLeg * 3 + 2]) / 2; this.armZ = (local[ix.LeftArm * 3 + 2] + local[ix.RightArm * 3 + 2]) / 2;
    for (let j = 0; j < P; j++) { const [x, z] = this.toW(f, local[j * 3], local[j * 3 + 2]); W[j * 3] = x; W[j * 3 + 1] = local[j * 3 + 1]; W[j * 3 + 2] = z; }
  }
}

// two-bone IK: from root toward target with lengths l1, l2, bending toward pole; returns [joint, end] (end is short of
// the target when it is out of reach, with a soft approach so the joint never snaps straight)
function ik(root, target, l1, l2, pole) {
  let d = [target[0] - root[0], target[1] - root[1], target[2] - root[2]]; const dist0 = Math.hypot(...d) || 1e-6;
  d = d.map((v) => v / dist0);
  const reach = l1 + l2, soft = 0.06 * reach, hard = reach - soft;
  const dist = Math.max(Math.abs(l1 - l2) + 1e-4, dist0 > hard ? hard + soft * (1 - Math.exp(-(dist0 - hard) / soft)) : dist0);
  const a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  const pd = pole[0] * d[0] + pole[1] * d[1] + pole[2] * d[2]; let p = [pole[0] - d[0] * pd, pole[1] - d[1] * pd, pole[2] - d[2] * pd];
  const pn = Math.hypot(...p) || 1; p = p.map((v) => v / pn);
  const joint = [root[0] + d[0] * a + p[0] * h, root[1] + d[1] * a + p[1] * h, root[2] + d[2] * a + p[2] * h];
  const end = [root[0] + d[0] * dist, root[1] + d[1] * dist, root[2] + d[2] * dist];
  return [joint, end];
}
