// A realistic human for the human network: MakeHuman's CC0 character (tools/make_human_model.py -> assets/models/human.glb,
// a young man in a t-shirt, jeans and sneakers on MakeHuman's 53-bone game skeleton), posed every frame from the
// network's 28 joint positions.
//
// How the 28 points become bone rotations:
//  - pelvis, spine, neck, head, collar bones, feet and toes turn by how much the network's matching segment turned away
//    from the network's own standing pose (its start pose): standing, the character stands in its natural rest posture,
//    and every lean, twist, bob and foot roll is carried over (the two bodies need not agree on how a spine curves);
//  - legs: two-bone IK with the character's own thigh and shin, the ankle placed so that the ball of its foot sits on the
//    network's ball of the foot (where a planted foot is pinned), the knee bending toward the network's knee;
//  - arms: upper arm, forearm and hand point where the network's do, elbows bending in the network's arm plane;
//  - fingers rest in a relaxed curl; the head adds the controller's glances.
// Bones in the glTF have identity rest rotations (tools/make_human_model.py), so world rotations are set directly.

import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export async function loadHumanModel(THREE, fetchBuffer, file = 'assets/models/human.glb') {
  return new GLTFLoader().parseAsync(await fetchBuffer(file), '');
}

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// relaxed hand: curl (degrees) of the three joints of each finger; GRIP: how much more a runner's loosely closed
// hand curls (blended in with speed)
const CURL = { index: [18, 28, 14], middle: [22, 32, 16], ring: [26, 36, 18], pinky: [30, 38, 20], thumb: [8, 16, 12] }; // (a relaxed hand: the fingers curl more toward the little finger)
const GRIP = { index: [30, 38, 22], middle: [34, 42, 24], ring: [36, 44, 26], pinky: [38, 44, 26], thumb: [10, 18, 10] };

export class HumanRig {
  constructor(THREE, gltf, parent, ix, standPose) {
    const T = THREE; this.T = T; this.ix = ix;
    this.scene = gltf.scene; parent.add(this.scene);
    this.b = {}; this.meshes = [];
    this.scene.traverse((o) => {
      if (o.isBone) this.b[o.name] = o;
      if (o.isMesh) {
        o.castShadow = true; o.receiveShadow = false; o.frustumCulled = false; this.meshes.push(o);
        const m = o.material;
        if (m.alphaTest > 0) { m.alphaTest = 0.4; m.side = T.DoubleSide; }
        if (o.name === 'body' || m.name === 'skin') m.roughness = 0.6;
      }
    });
    const v3 = (a) => new T.Vector3(a[0], a[1], a[2]);
    this.head = {}; this.tail = {}; this.off = {};
    for (const [n, b] of Object.entries(this.b)) { this.head[n] = v3(b.userData.head); this.tail[n] = v3(b.userData.tail); this.off[n] = b.position.clone(); }
    this.order = []; const visit = (o) => { if (o.isBone) this.order.push(o.name); o.children.forEach(visit); }; visit(this.b.Root);
    this.qW = Object.fromEntries(this.order.map((n) => [n, new T.Quaternion()]));
    this.tmp = Array.from({ length: 12 }, () => new T.Vector3()); this.m = new T.Matrix4(); this.q1 = new T.Quaternion(); this.q2 = new T.Quaternion();
    this.up = new T.Vector3(0, 1, 0);
    // the network's standing pose (root frame: facing +Z, left +X, like the character)
    const P = standPose.length / 3; this.stand = new Float32Array(standPose);
    const S = (n) => v3([this.stand[ix[n] * 3], this.stand[ix[n] * 3 + 1], this.stand[ix[n] * 3 + 2]]);
    this.standQ = {};
    for (const [bone, def] of Object.entries(this.relDefs())) this.standQ[bone] = this.frameQ(def(S), new T.Quaternion()).invert();
    // feet: the character's ankle relative to the ball of its foot, and how high its ball joint sits above the network's
    this.footC = {};
    for (const sd of ['l', 'r']) {
      const ball = this.head[`ball_${sd}`], ank = this.head[`foot_${sd}`], netToe = S(sd === 'l' ? 'LeftToe' : 'RightToe');
      this.footC[sd] = { ball: new T.Vector3(0, ball.y - netToe.y, 0), ankle: ank.clone().sub(ball).add(new T.Vector3(0, ball.y - netToe.y, 0)) };
    }
    // rest directions and elbow / knee bend directions of the character
    this.restDir = Object.fromEntries(this.order.map((n) => [n, this.tail[n].clone().sub(this.head[n]).normalize()]));
    this.L = {}; for (const sd of ['l', 'r']) { this.L[`thigh_${sd}`] = this.head[`calf_${sd}`].distanceTo(this.head[`thigh_${sd}`]); this.L[`calf_${sd}`] = this.head[`foot_${sd}`].distanceTo(this.head[`calf_${sd}`]); }
    const fwd = new T.Vector3(0, 0, 1), back = new T.Vector3(0, 0, -1);
    this.restQ = {};
    for (const sd of ['l', 'r']) {
      for (const n of ['thigh', 'calf']) this.restQ[`${n}_${sd}`] = this.frameQ([this.restDir[`${n}_${sd}`], fwd], new T.Quaternion()).invert();
      for (const n of ['upperarm', 'lowerarm', 'hand']) this.restQ[`${n}_${sd}`] = this.frameQ([this.restDir[`${n}_${sd}`], back], new T.Quaternion()).invert();
    }
    // finger curl axes (local = rest world axes): toward the palm, which faces down in the rest A-pose
    this.curl = {};
    for (const sd of ['l', 'r']) {
      const hd = this.restDir[`hand_${sd}`], across = this.head[`index_01_${sd}`].clone().sub(this.head[`pinky_01_${sd}`]);
      const palm = new T.Vector3().crossVectors(hd, across).normalize(); if (palm.y > 0) palm.negate();
      for (const [f, deg] of Object.entries(CURL)) for (let k = 0; k < 3; k++) {
        const n = `${f}_0${k + 1}_${sd}`; if (!this.b[n]) continue;
        const axis = new T.Vector3().crossVectors(this.restDir[n], f === 'thumb' ? palm.clone().add(across.clone().normalize().multiplyScalar(sd === 'l' ? -0.5 : 0.5)) : palm).normalize();
        this.curl[n] = new T.Quaternion().setFromAxisAngle(axis, (deg[k] * Math.PI) / 180);
        (this.grip ||= {})[n] = { axis, a: (deg[k] * Math.PI) / 180, b: ((deg[k] + GRIP[f][k]) * Math.PI) / 180 };
      }
    }
    // the model's hands are modelled with the fingers spread wide: a relaxed hand rests them together. Each finger's base
    // joint turns 75% of the way toward the middle finger's direction, about the palm's normal
    this.spreadQ = {};
    for (const sd of ['l', 'r']) {
      const h = this.head, m1 = h[`middle_01_${sd}`], m2 = h[`middle_02_${sd}`]; if (!m1 || !m2) continue;
      const hd = this.restDir[`hand_${sd}`], across = h[`index_01_${sd}`].clone().sub(h[`pinky_01_${sd}`]);
      const palm = new T.Vector3().crossVectors(hd, across).normalize(), proj = (v) => v.addScaledVector(palm, -v.dot(palm)).normalize();
      const dm = proj(m2.clone().sub(m1));
      for (const f of ['index', 'ring', 'pinky']) {
        const a = h[`${f}_01_${sd}`], b2 = h[`${f}_02_${sd}`]; if (!a || !b2) continue;
        const df = proj(b2.clone().sub(a)), ang = Math.atan2(new T.Vector3().crossVectors(df, dm).dot(palm), df.dot(dm));
        this.spreadQ[`${f}_01_${sd}`] = new T.Quaternion().setFromAxisAngle(palm, 0.75 * ang);
      }
      // and the thumb rests along the index finger instead of sticking out from the hand (60% of the way, about the
      // axis square to both)
      const t1 = h[`thumb_01_${sd}`], t2 = h[`thumb_02_${sd}`], i1 = h[`index_01_${sd}`], i2 = h[`index_02_${sd}`];
      if (t1 && t2 && i1 && i2) {
        const dt = t2.clone().sub(t1).normalize(), di = i2.clone().sub(i1).normalize(), ax = new T.Vector3().crossVectors(dt, di);
        if (ax.lengthSq() > 1e-6) this.spreadQ[`thumb_01_${sd}`] = new T.Quaternion().setFromAxisAngle(ax.normalize(), 0.6 * dt.angleTo(di));
      }
    }
    this.pelvisFromHips = this.head.pelvis.clone().sub(this.head.thigh_l.clone().add(this.head.thigh_r).multiplyScalar(0.5));
    // how much lower the character's hips sit than the network's when both stand: its ankles sit lower over the shoe
    // soles, so with its hips at the network's height its legs had to reach ~4 cm further and locked straight (knee bend
    // on screen 2 degrees typical, against 23 in the network's walk and 29-36 in the recordings)
    const netHipY = (this.stand[ix.LeftHip * 3 + 1] + this.stand[ix.RightHip * 3 + 1]) / 2, mhHipY = (this.head.thigh_l.y + this.head.thigh_r.y) / 2;
    this.hipDrop = mhHipY - netHipY;
    this.shrug = 0.5; this.wrist = 0.3; // share of the network's collarbone turn and of its wrist bend that is used
    this.buildMuscles();
    this.buildColliders();
    // each hand's palm direction in its own bone frame (the bind pose: across the knuckles x along the hand, toward where
    // the fingers curl), for keeping the palms facing the body
    { const sk = this.meshes.find((m) => m.isSkinnedMesh)?.skeleton; this.palmLocal = {};
      if (sk) for (const sd of ['l', 'r']) {
        const i = sk.bones.findIndex((x) => x.name === `hand_${sd}`), h = this.head;
        if (i < 0 || !h[`index_01_${sd}`] || !h[`pinky_01_${sd}`] || !h[`middle_01_${sd}`]) continue;
        const along = h[`middle_01_${sd}`].clone().sub(h[`hand_${sd}`]).normalize(), across = h[`index_01_${sd}`].clone().sub(h[`pinky_01_${sd}`]).normalize();
        const palm = new T.Vector3().crossVectors(along, across).normalize(); if (sd === 'r') palm.negate();
        if (h[`middle_03_${sd}`] && palm.dot(h[`middle_03_${sd}`].clone().sub(h[`middle_01_${sd}`])) < 0) palm.negate();
        const q = new T.Quaternion(); new T.Matrix4().copy(sk.boneInverses[i]).decompose(new T.Vector3(), q, new T.Vector3());
        this.palmLocal[sd] = palm.applyQuaternion(q).normalize();
      } }
    this.posture = { lean: 5, swing: 1.5, elbow: 10 }; // at walking pace: trunk lean (degrees), arm swing gain, extra elbow bend (degrees)
  }
  // Muscles that work: the biceps swells in its belly as the elbow bends (more with effort: running), the forearm's
  // muscles tighten as the hand grips. Per vertex (skin and the t-shirt's sleeves alike, so a swelling arm moves its
  // sleeve instead of poking through it): how much of each muscle lies under it, from the bind pose (where along the
  // bone, and which side of it); a shader pushes the vertex out along its normal by that much of each muscle's
  // contraction (uFlex: left biceps, left forearm, right biceps, right forearm), before skinning. Legs the same way
  // (uFlex2: left quadriceps, left calf, right quadriceps, right calf): the quadriceps on the front of the thigh tense
  // while that leg carries the body on a bent knee, the calf on the back of the shin as the heel lifts off a planted
  // foot (push-off) and on landing; the jeans move with them.
  buildMuscles() {
    const T = this.T, bell = (t, c, w) => Math.max(0, 1 - ((t - c) / w) ** 2);
    const fwd = new T.Vector3(0, 0, 1), P = new T.Vector3(), N = new T.Vector3(), seg = new T.Vector3(), rel = new T.Vector3();
    const boneIx = (m, n) => m.skeleton.bones.findIndex((b) => b.name === n);
    this.flex = new T.Vector4(0, 0, 0, 0); this.flex2 = new T.Vector4(0, 0, 0, 0); this.muscleMats = []; // (a Vector4 starts at w = 1: a metre-thick right forearm)
    for (const m of this.meshes) {
      if (!m.isSkinnedMesh || !(m.name === 'body' || /casualsuit/.test(m.name))) continue;
      const g = m.geometry, pos = g.attributes.position, nor = g.attributes.normal, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, n = pos.count;
      const attr = new Float32Array(n * 4), attr2 = new Float32Array(n * 4), dent = new Float32Array(n); let any = 0;
      const armBones = new Set(m.skeleton.bones.map((x, i) => [x.name, i]).filter(([nm]) => /clavicle|upperarm|lowerarm|hand|thumb|index|middle|ring|pinky/.test(nm)).map(([, i]) => i));
      const arms = ['l', 'r'].map((sd) => ({ ua: boneIx(m, `upperarm_${sd}`), fa: boneIx(m, `lowerarm_${sd}`), sd }));
      const legs = ['l', 'r'].map((sd) => ({ th: boneIx(m, `thigh_${sd}`), ca: boneIx(m, `calf_${sd}`), sd }));
      for (let v = 0; v < n; v++) {
        P.fromBufferAttribute(pos, v); N.fromBufferAttribute(nor, v);
        arms.forEach(({ ua, fa, sd }, k) => {
          let wu = 0, wf = 0; for (let c = 0; c < 4; c++) { const b = si.getComponent(v, c), w = sw.getComponent(v, c); if (b === ua) wu += w; if (b === fa) wf += w; }
          if (wu > 0.3) { // biceps: the front of the upper arm, its belly ~60% of the way to the elbow
            const h = this.head[`upperarm_${sd}`], tl = this.head[`lowerarm_${sd}`]; seg.subVectors(tl, h); const L = seg.length(); seg.multiplyScalar(1 / L);
            const t = rel.subVectors(P, h).dot(seg) / L, front = Math.max(0, N.dot(fwd) - 0.1) / 0.9;
            attr[v * 4 + k * 2] = wu * bell(t, 0.6, 0.3) * Math.pow(front, 1.3);
          }
          if (wf > 0.3) { // forearm flexors and brachioradialis: the upper third of the forearm, all round
            const h = this.head[`lowerarm_${sd}`], tl = this.head[`hand_${sd}`]; seg.subVectors(tl, h); const L = seg.length(); seg.multiplyScalar(1 / L);
            const t = rel.subVectors(P, h).dot(seg) / L; attr[v * 4 + k * 2 + 1] = wf * bell(t, 0.25, 0.25);
          }
          any += attr[v * 4 + k * 2] + attr[v * 4 + k * 2 + 1];
        });
        { let wa = 0; for (let c = 0; c < 4; c++) if (armBones.has(si.getComponent(v, c))) wa += sw.getComponent(v, c); dent[v] = Math.max(0, 1 - 2 * wa); }
        legs.forEach(({ th, ca, sd }, k) => {
          let wt = 0, wc = 0; for (let c = 0; c < 4; c++) { const b = si.getComponent(v, c), w = sw.getComponent(v, c); if (b === th) wt += w; if (b === ca) wc += w; }
          if (wt > 0.3) { // quadriceps: the front of the thigh, its belly ~55% of the way to the knee (vastus bulge above it)
            const h = this.head[`thigh_${sd}`], tl = this.head[`calf_${sd}`]; seg.subVectors(tl, h); const L = seg.length(); seg.multiplyScalar(1 / L);
            const t = rel.subVectors(P, h).dot(seg) / L, front = Math.max(0, N.dot(fwd) - 0.05) / 0.95;
            attr2[v * 4 + k * 2] = wt * bell(t, 0.6, 0.35) * Math.pow(front, 1.2);
          }
          if (wc > 0.3) { // calf (gastrocnemius): the back of the shin, its belly ~30% of the way down
            const h = this.head[`calf_${sd}`], tl = this.head[`foot_${sd}`]; seg.subVectors(tl, h); const L = seg.length(); seg.multiplyScalar(1 / L);
            const t = rel.subVectors(P, h).dot(seg) / L, back = Math.max(0, -N.dot(fwd) - 0.05) / 0.95;
            attr2[v * 4 + k * 2 + 1] = wc * bell(t, 0.3, 0.25) * Math.pow(back, 1.2);
          }
          any += attr2[v * 4 + k * 2] + attr2[v * 4 + k * 2 + 1];
        });
      }
      if (!any) continue;
      g.setAttribute('aMuscle', new T.BufferAttribute(attr, 4)); g.setAttribute('aMuscle2', new T.BufferAttribute(attr2, 4)); g.setAttribute('aDent', new T.BufferAttribute(dent, 1));
      const mat = m.material, flex = this.flex, flex2 = this.flex2;
      // soft body: where a hand or forearm presses into the body, legs or clothes, the surface gives way around it
      // (vertices inside its capsule are pushed out to its surface, after skinning; the arms and hands never dent)
      // (capsules, pairs of [end a + radius, end b]: left hand, right hand, left forearm, right forearm; the surface is
      // pushed to a capsule's skin with a soft 2 cm shoulder, so the dent has no crease at its rim)
      const caps = Array.from({ length: 8 }, () => new T.Vector4(0, -100, 0, 0)); (this.dents ||= []).push({ mesh: m, caps });
      const patch = (sh) => {
        sh.uniforms.uFlex = { value: flex }; sh.uniforms.uFlex2 = { value: flex2 }; sh.uniforms.uCaps = { value: caps };
        sh.vertexShader = sh.vertexShader.replace('#include <common>', `#include <common>
attribute vec4 aMuscle;
attribute vec4 aMuscle2;
attribute float aDent;
uniform vec4 uFlex;
uniform vec4 uFlex2;
uniform vec4 uCaps[8];
vec3 dentCap(vec3 p, vec4 a, vec3 b) {
  vec3 ab = b - a.xyz; float t = clamp(dot(p - a.xyz, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0); vec3 c = a.xyz + ab * t, dv = p - c;
  float d = length(dv), k = 0.02, h = max(k - abs(d - a.w), 0.0) / k, want = max(d, a.w) + h * h * k * 0.25;
  return p + dv / max(d, 1e-4) * (want - d);
}`)
          .replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed += normal * (dot(aMuscle, uFlex) + dot(aMuscle2, uFlex2));')
          .replace('#include <skinning_vertex>', `#include <skinning_vertex>
if (aDent > 0.0) { vec3 p0 = transformed, p = p0; for (int i = 0; i < 4; i++) p = dentCap(p, uCaps[i * 2], uCaps[i * 2 + 1].xyz); transformed = mix(p0, p, aDent); }`);
      };
      mat.onBeforeCompile = patch;
      mat.customProgramCacheKey = () => 'human-muscle-4'; mat.needsUpdate = true; this.muscleMats.push(mat);
      // the shadow: drawn with its own depth material, which knew neither the muscles nor the dents
      const depth = new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking }), dist = new T.MeshDistanceMaterial();
      for (const dm of [depth, dist]) { dm.onBeforeCompile = patch; dm.customProgramCacheKey = () => 'human-shadow-4'; }
      m.customDepthMaterial = depth; m.customDistanceMaterial = dist;
    }
  }
  // The body's volume, for keeping the hands out of it: capsules along the torso (pelvis to neck) and each thigh, their
  // radii measured from the character's own mesh in its bind pose (skin and clothes: the 75th / 55th percentile of how far the
  // vertices each part's bones carry lie from its axis), so a heavier or slimmer body would fit itself.
  buildColliders() {
    const T = this.T, h = this.head, segDist = (p, a, b) => { const ab = b.clone().sub(a), t = Math.max(0, Math.min(1, p.clone().sub(a).dot(ab) / ab.lengthSq())); return p.distanceTo(a.clone().addScaledVector(ab, t)); };
    const parts = { torso: { bones: ['pelvis', 'spine_01', 'spine_02', 'spine_03'], a: h.pelvis, b: h.neck_01 }, thigh_l: { bones: ['thigh_l'], a: h.thigh_l, b: h.calf_l }, thigh_r: { bones: ['thigh_r'], a: h.thigh_r, b: h.calf_r } };
    const d = Object.fromEntries(Object.keys(parts).map((k) => [k, []])), P = new T.Vector3();
    for (const m of this.meshes) {
      if (!m.isSkinnedMesh || !(m.name === 'body' || /casualsuit/.test(m.name))) continue;
      const g = m.geometry, pos = g.attributes.position, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, names = m.skeleton.bones.map((x) => x.name);
      for (let v = 0; v < pos.count; v++) {
        let best = -1, bw = 0; for (let c = 0; c < 4; c++) { const w = sw.getComponent(v, c); if (w > bw) { bw = w; best = si.getComponent(v, c); } }
        const bn = names[best]; P.fromBufferAttribute(pos, v);
        for (const [k, pt] of Object.entries(parts)) if (pt.bones.includes(bn)) d[k].push(segDist(P, pt.a, pt.b));
      }
    }
    const q = (a, f) => { a.sort((x, y) => x - y); return a.length ? a[Math.floor(a.length * f)] : 0.1; };
    // (thighs: the median-ish, the bone also carries the hip and buttock; and 80% of that: the jeans hang loose over the
    // leg, and a hand brushing past them is pressed in by the soft body rather than pushed out, the arms swinging wide)
    // (the torso likewise 80%: a single capsule from hips to neck is as wide at the waist as at the chest, and kept the
    // walking hands ~5 cm further out than they swing)
    this.colR = { torso: 0.8 * q(d.torso, 0.75), thigh: 0.8 * (q(d.thigh_l, 0.55) + q(d.thigh_r, 0.55)) / 2 };
  }
  // keep a point (a hand, a wrist, an elbow) outside the body's capsules (world space, from the posed joints G); r: the
  // point's own radius. Returns how far it was pushed.
  pushOut(p, G, r) {
    const caps = [[G('Hips'), G('Neck'), this.colR.torso], [G('LeftHip'), G('LeftKnee'), this.colR.thigh], [G('RightHip'), G('RightKnee'), this.colR.thigh]];
    let moved = 0;
    for (const [a, b, R] of caps) {
      const ab = b.clone().sub(a), t = Math.max(0, Math.min(1, p.clone().sub(a).dot(ab) / ab.lengthSq())), c = a.addScaledVector(ab, t), v = p.clone().sub(c), l = v.length(), need = R + r;
      if (l < need) { const n = l > 1e-5 ? v.multiplyScalar(1 / l) : new this.T.Vector3(0, 0, 1); p.copy(c).addScaledVector(n, need); moved += need - l; }
    }
    return moved;
  }
  // forget the frame-to-frame state (foot and toe side axes, knee directions, finger springs): after a teleport
  resetState() {
    for (const k of Object.keys(this.sideMem || {})) delete this.sideMem[k];
    this.toeFwd = {}; this.toeSide = {}; this.kneeS = {}; this.elbowS = {}; this.armS = {}; this.armMean = {}; this.colQ = {}; this.armQ = {}; this.toeW = { l: 1, r: 1 }; this.fState = null;
  }
  // Fingers (3 joints each, thumbs included): the relaxed curl, closing loosely with effort (running), and alive: they
  // trail the hand's swing as real ones do (a hand swinging forward flicks them open a little, slowing it lets them
  // curl back; a damped spring on the wrist's forward speed, ~6 degrees at a walk, the fingertips moving most), and each
  // drifts on its own a few degrees, slowly (most visible standing). Each finger has its own timing, so no two move
  // together.
  fingers(W, look, grip) {
    const dt = look?.dt ?? 1 / 60, ix = this.ix; this.fT = (this.fT ?? 0) + dt;
    const yaw = look?.face ?? 0, fx = Math.sin(yaw), fz = Math.cos(yaw), still = 1 - (look?.move ?? 0);
    const fs = (this.fState ||= { l: { pw: null, v: 0, vs: 0, s: 0, sv: 0 }, r: { pw: null, v: 0, vs: 0, s: 0, sv: 0 } });
    const FW = { index: 0.8, middle: 1, ring: 1.1, pinky: 1.25, thumb: 0.4 }, JW = [0.55, 1, 1.25], PH = { index: 0.3, middle: 1.7, ring: 3.1, pinky: 4.4, thumb: 5.6 };
    for (const [sd, S] of [['l', 'Left'], ['r', 'Right']]) {
      const st = fs[sd], j = ix[`${S}Wrist`] * 3, x = W[j], z = W[j + 2];
      const v = st.pw ? ((x - st.pw[0]) * fx + (z - st.pw[1]) * fz) / dt : 0; st.pw = [x, z];
      st.vs += (v - st.vs) * (1 - Math.exp(-dt / 0.12));
      // spring (~3 Hz, lightly damped) toward the lag between the hand's speed and its recent average
      const target = Math.max(-1, Math.min(1, (st.vs - v) * 0.9)), w0 = 2 * Math.PI * 3;
      st.sv += (w0 * w0 * (target - st.s) - 2 * 0.5 * w0 * st.sv) * dt; st.s += st.sv * dt;
      for (const [n, g] of Object.entries(this.grip)) {
        if (!n.endsWith(`_${sd}`)) continue;
        const f = n.split('_')[0], k = +n.split('_')[1] - 1;
        const fid = (0.6 + 1.2 * still) * (Math.sin(this.fT * (1.1 + 0.37 * PH[f]) + PH[f] + (sd === 'l' ? 0 : 2.1)) * 0.6 + Math.sin(this.fT * (0.53 + 0.11 * PH[f]) + 2 * PH[f]) * 0.4);
        const deg = (st.s * 1.5 + fid * 1.2) * FW[f] * JW[k]; // (a strong flick open on the forward swing read as a limp, flapping hand)
        this.curl[n].setFromAxisAngle(g.axis, Math.max(0, g.a + (g.b - g.a) * grip + deg * Math.PI / 180));
        if (this.spreadQ?.[n]) this.curl[n].premultiply(this.spreadQ[n]); // (fingers closed together, not splayed)
      }
    }
  }
  // segments of the network whose turning (relative to standing) turns a bone: [primary direction, secondary direction]
  relDefs() {
    const d = (a, b) => (G) => G(b).sub(G(a));
    const across = (G) => G('LeftHip').sub(G('RightHip')), acrossS = (G) => G('LeftShoulder').sub(G('RightShoulder'));
    const mix = (k) => (G) => across(G).normalize().multiplyScalar(1 - k).add(acrossS(G).normalize().multiplyScalar(k));
    const T = this.T, up = new T.Vector3(0, 1, 0), mem = (this.sideMem = {});
    const footSide = (key, dirFn) => (G) => {
      const p = dirFn(G), a = across(G).normalize(), lat = new T.Vector3().crossVectors(up, p.clone().normalize()), l = lat.length();
      const prev = mem[key] || a;
      if (a.dot(prev) < 0) a.negate();
      if (l > 1e-6) { lat.multiplyScalar(1 / l); if (lat.dot(prev) < 0) lat.negate(); }
      const k = l > 1e-6 ? Math.min(1, Math.max(0, (l - 0.35) / 0.3)) : 0, sd = a.multiplyScalar(1 - k).addScaledVector(lat, k).normalize();
      mem[key] = sd.clone(); return [p, sd];
    };
    return {
      // the pelvis tilts with its hip joints (the hip line exact, up as near the lower spine as square to it allows):
      // taken from the lower spine instead, every side-bend of the waist rocked the hips with it, an 11-12 degree
      // hip drop each stride (a real pelvis tilts ~6 walking; the lumbar spine bends against it, keeping the trunk up)
      pelvis: (G) => { const a = across(G), u = d('Hips', 'Chest')(G); u.addScaledVector(a, -u.dot(a) / Math.max(1e-9, a.lengthSq())); return [u, a]; },
      spine_01: (G) => [d('Chest', 'Chest2')(G), mix(0.33)(G)],
      spine_02: (G) => [d('Chest2', 'Chest3')(G), mix(0.66)(G)],
      spine_03: (G) => [d('Chest3', 'Neck')(G), acrossS(G)],
      neck_01: (G) => [d('Neck', 'Head')(G), acrossS(G)],
      head: (G) => [d('Head', 'HeadEnd')(G), acrossS(G)],
      clavicle_l: (G) => [d('LeftCollar', 'LeftShoulder')(G), d('Chest3', 'Neck')(G)],
      clavicle_r: (G) => [d('RightCollar', 'RightShoulder')(G), d('Chest3', 'Neck')(G)],
      // feet and toes: their side axis is the foot's own (level, square to where it points), kept continuous from frame
      // to frame, easing to the hips' side axis only as the foot points steeply down (push-off, a running swing: up x
      // toe alone flips there). The hips' axis alone flipped the foot and toes in sharp turns, when a planted foot
      // points nearly along it (toes snapping up to ~100 degrees in a frame)
      foot_l: footSide('foot_l', d('LeftAnkle', 'LeftToe')),
      foot_r: footSide('foot_r', d('RightAnkle', 'RightToe')),
      ball_l: footSide('ball_l', d('LeftToe', 'LeftToeEnd')),
      ball_r: footSide('ball_r', d('RightToe', 'RightToeEnd')),
    };
  }
  // rotation whose y axis is p and x axis is s made perpendicular to p
  frameQ([p, s], out) {
    const y = this.tmp[10].copy(p).normalize(), x = this.tmp[11].copy(s).addScaledVector(y, -s.dot(y) / Math.max(1e-9, y.lengthSq())).normalize();
    const z = this.tmp[9].crossVectors(x, y);
    this.m.makeBasis(x, y, z); return out.setFromRotationMatrix(this.m);
  }
  // world rotation of `bone` from a network segment relative to the standing pose
  rel(bone, G, out) { return this.frameQ(this.defs[bone](G), out).multiply(this.standQ[bone]); }
  // world rotation of a limb bone pointing along p, bend reference s (rest: thigh / calf forward, arm bones backward)
  dir(bone, p, s, out) { return this.frameQ([p, s], out).multiply(this.restQ[bone]); }
  // direction a joint bends toward (b's offset from the a-c line), falling back to `fb` while nearly straight
  // (a joint bent the wrong way - a knee locked slightly backward at heel strike, as real walkers do - counts as straight:
  // read as a bend, it swivelled the whole leg round, 27 degrees of frame-to-frame thigh shake)
  // lo / hi: how far off the a-c line (fraction of its length) b must be before its own direction counts
  bend(a, b, c, fb, out, lo = 0.01, hi = 0.035) {
    const d = this.tmp[8].subVectors(c, a), m = out.subVectors(b, a); const dl = d.lengthSq() || 1e-9;
    m.addScaledVector(d, -m.dot(d) / dl); const ml = m.length();
    const f = fb.clone().addScaledVector(d, -fb.dot(d) / dl).normalize();
    const align = ml > 1e-9 ? m.dot(f) / ml : 0, k = smooth(lo, hi, ml / Math.sqrt(dl)) * smooth(-0.1, 0.4, align);
    m.normalize().multiplyScalar(k); f.multiplyScalar(1 - k);
    return out.copy(m).add(f).normalize();
  }
  // W: world positions [P*3] (after foot planting); look: { yaw, pitch } head glance (radians), aim (first-person view
  // pitch, radians, + down); grip 0 (relaxed) - 1 (running)
  pose(W, look, grip = 0) {
    const T = this.T, ix = this.ix, b = this.b, qW = this.qW, t = this.tmp;
    this.defs = this.defs || this.relDefs();
    const G = (n) => new T.Vector3(W[ix[n] * 3], W[ix[n] * 3 + 1], W[ix[n] * 3 + 2]);
    for (const n of ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head', 'clavicle_l', 'clavicle_r', 'foot_l', 'foot_r']) this.rel(n, G, qW[n]);
    // toes: as real ones, flat on the ground while the ball of the foot is down (the heel rolling up over them at
    // push-off), in line with the foot in the air. The recordings' toe joints (small, hard-to-track markers) are noise:
    // followed, the toes flicked 10-40 degrees in a frame
    { const c = look?.contacts || [1, 1, 1, 1];
      for (const [sd, S, k] of [['l', 'Left', 1], ['r', 'Right', 3]]) {
        // level toe direction: square to the foot's (stable) side axis, pointing the way the foot does. (The foot's own
        // direction, levelled, is tiny and noisy when it points nearly straight down at push-off: the toes spun round)
        const f = G(`${S}Toe`).sub(G(`${S}Ankle`)).normalize(), fsd = this.sideMem[`foot_${sd}`] || G('LeftHip').sub(G('RightHip'));
        const side = t[1].set(fsd.x, 0, fsd.z).normalize(), flat = t[0].set(side.z, 0, -side.x);
        // (its sign held from frame to frame - kicked up behind at push-off, the foot itself points backwards - and taken
        // afresh from the foot whenever it is planted and level, so a wrong sign never sticks)
        const tf = (this.toeFwd ||= {}), cw = Math.min(1, Math.max(0, c[k - 1] ?? 0, c[k] ?? 0));
        const ref = !tf[sd] || (cw > 0.5 && Math.hypot(f.x, f.z) > 0.6) ? t[2].set(f.x, 0, f.z) : tf[sd];
        if (flat.dot(ref) < 0) flat.negate(); tf[sd] = flat.clone();
        // (contact eased over ~0.08 s: the recordings' contacts switch in a frame, and so did the toes)
        const tw = (this.toeW ||= { l: 1, r: 1 }); tw[sd] += (Math.min(1, Math.max(0, c[k])) - tw[sd]) * (1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.08));
        const w = tw[sd], p = flat.multiplyScalar(w).addScaledVector(f, 1 - w).normalize();
        this.frameQ([p, side], qW[`ball_${sd}`]).multiply(this.standQ[`ball_${sd}`]);
      } }
    // walking posture: the network's walk averages 100STYLE's upright, slow-walking actor with CMU's walkers and comes
    // out stiff (trunk 2 degrees off vertical, against 7-10 in CMU's recordings): moving, the trunk leans into the
    // walk, a little more low in the back than at the shoulders (fading as a run's own lean takes over)
    const mv = look?.move ?? 0, lean = (this.posture.lean * mv * (1 - 0.5 * grip) + (look?.runLean || 0)) * Math.PI / 180; // (runLean: forward lean of a run, degrees)
    if (lean) {
      const left = t[0].set(1, 0, 0).applyQuaternion(qW.pelvis);
      for (const [n, k] of [['spine_01', 0.45], ['spine_02', 0.75], ['spine_03', 1], ['neck_01', 1], ['head', 1], ['clavicle_l', 1], ['clavicle_r', 1]]) qW[n].premultiply(this.q1.setFromAxisAngle(left, k * lean));
    }
    // a living spine: the shoulders counter-rotate against the hips more than the recordings show (x1.6: a walker's chest
    // turns ~7 degrees against the pelvis each step), and look.spine { pitch, roll } (radians: leaning into speeding
    // up and into a turn, on a spring; see humannet.js) bends it, shared up the spine; the head keeps most of its own
    if (look?.spine || this.twistGain) {
      const up = t[0].set(0, 1, 0), yawOf = (q) => { const f = t[1].set(0, 0, 1).applyQuaternion(q); return Math.atan2(f.x, f.z); };
      const tw = Math.atan2(Math.sin(yawOf(qW.spine_03) - yawOf(qW.pelvis)), Math.cos(yawOf(qW.spine_03) - yawOf(qW.pelvis))) * ((this.twistGain ?? 1.6) - 1) * mv;
      const sp = look?.spine || { pitch: 0, roll: 0 }, f = look?.face ?? yawOf(qW.pelvis), left = t[2].set(Math.cos(f), 0, -Math.sin(f)), fwd = t[3].set(Math.sin(f), 0, Math.cos(f));
      for (const [n, k] of [['spine_01', 0.25], ['spine_02', 0.55], ['spine_03', 0.85], ['neck_01', 0.9], ['head', 0.7], ['clavicle_l', 0.85], ['clavicle_r', 0.85]]) {
        qW[n].premultiply(this.q1.setFromAxisAngle(up, tw * Math.min(k, 0.85))).premultiply(this.q1.setFromAxisAngle(left, sp.pitch * k)).premultiply(this.q1.setFromAxisAngle(fwd, sp.roll * k));
      }
    }
    // the recorded walkers watch the floor ahead (the head tips 20-30 degrees down at a walk): a downward gaze beyond
    // ~7 degrees is mostly taken back, so the character looks ahead
    {
      // (and running, the recorded runners raise the chin: an upward gaze beyond ~4 degrees likewise)
      const f = t[0].set(0, 0, 1).applyQuaternion(qW.head), el = Math.asin(Math.max(-1, Math.min(1, f.y))), lo = -0.12, hi = 0.07;
      const ex = el < lo ? el - lo : el > hi ? el - hi : 0;
      if (ex) { const side = t[1].set(1, 0, 0).applyQuaternion(qW.head); qW.head.premultiply(this.q1.setFromAxisAngle(side, 0.8 * ex)); } // (+ about the left axis tips the face down)
    }
    // a steady head, as in games: the network gives the head no turn of its own (it follows the shoulders, which swing
    // 7 degrees either way running), so neck and head turn back toward where the body travels (look.face, the
    // smoothed facing) and the head is kept level; the chest keeps a little of its counter-swing
    if (look && look.face !== undefined) {
      const fy = look.face;
      for (const [n, k] of [['spine_03', 0.25], ['neck_01', 0.55], ['head', 0.85]]) {
        const f = t[0].set(0, 0, 1).applyQuaternion(qW[n]), dy = Math.atan2(Math.sin(fy - Math.atan2(f.x, f.z)), Math.cos(fy - Math.atan2(f.x, f.z)));
        qW[n].premultiply(this.q1.setFromAxisAngle(this.up, k * dy));
      }
      const side = t[1].set(1, 0, 0).applyQuaternion(qW.head), fwd = t[2].set(0, 0, 1).applyQuaternion(qW.head), roll = Math.asin(Math.max(-1, Math.min(1, side.y)));
      qW.head.premultiply(this.q1.setFromAxisAngle(fwd, -0.7 * roll));
    }
    if (look && (look.yaw || look.pitch)) {
      const up = t[0].set(0, 1, 0).applyQuaternion(qW.head), side = t[1].set(1, 0, 0).applyQuaternion(qW.head);
      qW.head.premultiply(this.q1.setFromAxisAngle(up, look.yaw || 0)).premultiply(this.q2.setFromAxisAngle(side, look.pitch || 0));
    }
    // aiming (first person: look.aim, radians, + looking down): the upper body follows the view up and down, the bend
    // shared up the spine (most in the neck and head) while the legs keep walking
    if (look?.aim) {
      const f = look.face ?? 0, left = t[0].set(Math.cos(f), 0, -Math.sin(f));
      for (const [n, k] of [['spine_02', 0.1], ['spine_03', 0.22], ['neck_01', 0.5], ['head', 1]]) qW[n].premultiply(this.q1.setFromAxisAngle(left, look.aim * k));
    }
    // the upper body twisting back to face where it looks while the hips point along a diagonal (look.aimYaw, radians):
    // shared up the spine, the shoulders and head turning most
    if (look?.aimYaw) {
      const up = t[0].set(0, 1, 0);
      for (const [n, k] of [['spine_01', 0.2], ['spine_02', 0.45], ['spine_03', 0.75], ['clavicle_l', 0.75], ['clavicle_r', 0.75], ['neck_01', 0.9], ['head', 1]]) qW[n].premultiply(this.q1.setFromAxisAngle(up, look.aimYaw * k));
    }
    // pelvis placed so the character's hip joints sit on the network's
    const mid = G('LeftHip').add(G('RightHip')).multiplyScalar(0.5); mid.y += this.hipDrop;
    const pelvisPos = mid.add(t[2].copy(this.pelvisFromHips).applyQuaternion(qW.pelvis));
    b.Root.position.copy(pelvisPos).sub(this.off.pelvis); qW.Root.identity();
    // legs
    const chestFwd = t[3].set(0, 0, 1).applyQuaternion(qW.pelvis);
    for (const sd of ['l', 'r']) {
      const S = sd === 'l' ? 'Left' : 'Right', fc = this.footC[sd];
      const hip = t[4].copy(this.off[`thigh_${sd}`]).applyQuaternion(qW.pelvis).add(pelvisPos);
      const ankleGoal = G(`${S}Toe`).add(t[5].copy(fc.ankle).applyQuaternion(qW[`foot_${sd}`]));
      const l1 = this.L[`thigh_${sd}`], l2 = this.L[`calf_${sd}`];
      // the knee faces where the foot points (and the hips face) while the leg is nearly straight; a clear bend (over ~3%
      // of the leg's length off straight) turns it toward that bend. A straight leg's knee was a few millimetres off the
      // hip-ankle line in whatever direction the foot solver left it, and the thigh flipped round to follow (up to 90
      // degrees in a frame)
      // (only a foot pointing forward counts: kicked up behind at push-off it points back)
      const toe = G(`${S}Toe`).sub(G(`${S}Ankle`)); toe.y = 0; toe.normalize();
      const kneeFb = toe.multiplyScalar(Math.max(0, toe.dot(chestFwd))).add(chestFwd).normalize();
      const kneeRaw = this.bend(G(`${S}Hip`), G(`${S}Knee`), G(`${S}Ankle`), kneeFb, t[6], 0.03, 0.07);
      // the knee's pointing direction eases over ~0.04 s: bending past the straight-leg threshold in a sharp turn (the
      // recorded knee then pointing sideways) swung the thigh up to 30 degrees in one frame
      const ks = (this.kneeS ||= {}), kd = ks[sd] ? ks[sd].lerp(kneeRaw, 1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.04)).normalize() : (ks[sd] = kneeRaw.clone()), kneeDir = t[6].copy(kd);
      const d = ankleGoal.clone().sub(hip); let dist = d.length(); d.multiplyScalar(1 / (dist || 1));
      dist = Math.min(Math.max(dist, Math.abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4);
      const a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
      const pole = kneeDir.clone().addScaledVector(d, -kneeDir.dot(d)).normalize();
      const knee = hip.clone().addScaledVector(d, a).addScaledVector(pole, h), ankle = hip.clone().addScaledVector(d, dist);
      this.dir(`thigh_${sd}`, knee.clone().sub(hip), pole, qW[`thigh_${sd}`]);
      this.dir(`calf_${sd}`, ankle.clone().sub(knee), pole, qW[`calf_${sd}`]);
    }
    // shoulders: half the recorded shrug (CMU's runners heave them up 15-20 degrees; the shirt then bunches up over them)
    for (const n of ['clavicle_l', 'clavicle_r']) {
      const loc = this.q1.copy(qW.spine_03).invert().multiply(qW[n]);
      loc.slerp(this.q2.identity(), 1 - this.shrug); qW[n].copy(qW.spine_03).multiply(loc);
    }
    // arms
    const back = t[7].set(0, 0, -1).applyQuaternion(qW.spine_03);
    const down = t[8].set(0, -1, 0).applyQuaternion(qW.spine_03), swing = 1 - 0.25 * grip;
    for (const sd of ['l', 'r']) {
      const S = sd === 'l' ? 'Left' : 'Right', sh = G(`${S}Shoulder`);
      let el = G(`${S}Elbow`), wr = G(`${S}Wrist`), we = G(`${S}WristEnd`);
      if (swing < 1) {
        // running, the arms pump in a tighter arc (75% of the recorded swing about hanging straight down; the
        // recorded runners swing their hands up to the chin and far back, which also strained the shoulders' skin):
        // the whole arm turns together, so the elbow keeps its bend
        const ua = el.clone().sub(sh).normalize(), tgt = down.clone().lerp(ua, swing).normalize(), r = this.q2.setFromUnitVectors(ua, tgt);
        el = el.sub(sh).applyQuaternion(r).add(sh); wr = wr.sub(sh).applyQuaternion(r).add(sh); we = we.sub(sh).applyQuaternion(r).add(sh);
        // and the elbows bend at most ~95 degrees, so the forearms pump forward rather than up to the chin
        const u = el.clone().sub(sh).normalize(), f = wr.clone().sub(el), fl = f.length(); f.multiplyScalar(1 / (fl || 1));
        const flex = Math.acos(Math.max(-1, Math.min(1, u.dot(f)))), mx = (95 + 85 * (1 - grip)) * Math.PI / 180;
        if (flex > mx) {
          const axis = new T.Vector3().crossVectors(u, f).normalize(), r2 = this.q2.setFromAxisAngle(axis, mx - flex);
          wr = wr.sub(el).applyQuaternion(r2).add(el); we = we.sub(el).applyQuaternion(r2).add(el);
        }
      }
      // walking, the arms swing wider about their own average (the network swings them through ~21 degrees, the
      // recorded walkers 20-39) and the elbows bend a little more (15 degrees against 29): hanging nearly still and
      // straight they looked stiff
      if (mv > 0 || (look?.runArms && grip > 0)) {
        const left = t[9].set(1, 0, 0).applyQuaternion(qW.spine_03), up = this.tmp[1].set(0, 1, 0).applyQuaternion(qW.spine_03), fw = this.tmp[2].set(0, 0, 1).applyQuaternion(qW.spine_03);
        const ua = el.clone().sub(sh).normalize(), ang0 = Math.atan2(ua.dot(fw), -ua.dot(up)), am = this.armMean || (this.armMean = {}), as = this.armS || (this.armS = {});
        // (the swing is widened from a smoothed copy of the arm's angle, ~0.06 s: widening the raw angle widened every
        // frame-to-frame wobble and every blend between recordings with it, up to ~60 degrees of hand snap in a frame)
        as[sd] = as[sd] === undefined ? ang0 : as[sd] + (ang0 - as[sd]) * (1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.06)); const ang = as[sd];
        am[sd] = am[sd] === undefined ? ang : am[sd] + (ang - am[sd]) * (1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.8));
        const k = mv * (1 - grip);
        let d = (this.posture.swing - 1) * (ang - am[sd]) * k + (this.posture.fwd || 0) * k * Math.PI / 180;
        // running (look.runArms = { gain, back } at a sprint's share look.sprint): measured against a filmed runner and
        // sprinter, the recorded runners' arms swung too little and never behind the body (35 degrees, 47 forward / 12
        // forward, against 62: 48 / 14 back running, 153: 104 / 49 back sprinting): wider about their average, centred back
        if (look?.runArms && grip > 0) { const ra = look.runArms, sp = look.sprint || 0; d += grip * mv * ((ra.gain + ra.sprintGain * sp - 1) * (ang - am[sd]) - (ra.back + ra.sprintBack * sp) * Math.PI / 180); }
        const r1 = this.q2.setFromAxisAngle(left, -d);
        el = el.sub(sh).applyQuaternion(r1).add(sh); wr = wr.sub(sh).applyQuaternion(r1).add(sh); we = we.sub(sh).applyQuaternion(r1).add(sh);
        const r2 = this.q2.setFromAxisAngle(left, -this.posture.elbow * k * Math.PI / 180);
        wr = wr.sub(el).applyQuaternion(r2).add(el); we = we.sub(el).applyQuaternion(r2).add(el);
      }
      // the hand stays out of the body (a wider arm swing, a deep crouch, a turn: the hands went through the hips and
      // thighs): if the character's own hand (its arm bones are not the recording's lengths) would be inside, the whole
      // arm turns out about the shoulder just far enough, keeping its shape; that turn eases in and out over ~0.05 s (as
      // a hard push it switched on and off from frame to frame: the arms snapped)
      if (this.colR && !globalThis.MOVY_NO_COLLIDE) {
        const al = this.armLen || (this.armLen = Object.fromEntries(['l', 'r'].map((x) => [x, [this.head[`lowerarm_${x}`].distanceTo(this.head[`upperarm_${x}`]), this.head[`hand_${x}`].distanceTo(this.head[`lowerarm_${x}`]), this.head[`middle_01_${x}`] ? this.head[`middle_01_${x}`].distanceTo(this.head[`hand_${x}`]) : 0.09]])));
        const target = new T.Quaternion(), e1 = el.clone(), w1 = wr.clone(), h1 = we.clone();
        for (let it = 0; it < 3; it++) {
          const du = e1.clone().sub(sh).normalize(), df = w1.clone().sub(e1).normalize(), dh2 = h1.clone().sub(w1).normalize(), [lu, lf, lh] = al[sd];
          const hc = sh.clone().addScaledVector(du, lu).addScaledVector(df, lf).addScaledVector(dh2, lh * 0.6), hp = hc.clone();
          const ec = sh.clone().addScaledVector(du, lu), ep = ec.clone(), pushH = this.pushOut(hp, G, 0.02), pushE = this.pushOut(ep, G, 0.04);
          if (!(pushH > 0) && !(pushE > 0)) break;
          const r = pushH >= pushE ? this.q2.setFromUnitVectors(hc.sub(sh).normalize(), hp.sub(sh).normalize()) : this.q2.setFromUnitVectors(ec.sub(sh).normalize(), ep.sub(sh).normalize());
          target.premultiply(r); for (const v of [e1, w1, h1]) v.sub(sh).applyQuaternion(r).add(sh);
        }
        const cq = (this.colQ ||= {}); cq[sd] = cq[sd] || new T.Quaternion();
        cq[sd].slerp(target, 1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.05));
        // (never less than what keeps the hand out: easing out is free, easing in may not lag into the body)
        const use = cq[sd].angleTo(new T.Quaternion()) < target.angleTo(new T.Quaternion()) * 0.85 ? cq[sd].copy(target).slerp(cq[sd], 0.15) : cq[sd];
        for (const v of [el, wr, we]) v.sub(sh).applyQuaternion(use).add(sh);
      }
      (this.handPts ||= {})[sd] = wr.clone().lerp(we, 0.55);
      // the elbow's bend direction eases over ~0.05 s (a nearly straight elbow's own direction is noise: the forearm
      // and upper arm flipped round it)
      const ebRaw = this.bend(sh, el, wr, back, t[6]), es = (this.elbowS ||= {});
      const elbowDir = es[sd] ? es[sd].lerp(ebRaw, 1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.05)).normalize() : (es[sd] = ebRaw.clone());
      this.dir(`upperarm_${sd}`, el.clone().sub(sh), elbowDir, qW[`upperarm_${sd}`]);
      this.dir(`lowerarm_${sd}`, wr.clone().sub(el), elbowDir, qW[`lowerarm_${sd}`]);
      // the wrist stays mostly in line with the forearm: the recorded hand points are noisy (flopping hands)
      const fore = wr.clone().sub(el).normalize(), hand = we.clone().sub(wr).normalize();
      this.dir(`hand_${sd}`, fore.lerp(hand, this.wrist), elbowDir, qW[`hand_${sd}`]);
      // palms toward the body: walking, the recorded forearms turn the palms forward and up on the forward swing (up to 60
      // degrees; a walker's stay toward the thigh within ~15): a beckoning, limp-handed look. Three quarters of the palm's
      // turn away from facing inward is taken out by rolling the hand about the forearm (and the forearm half as much)
      if (this.palmLocal) {
        const pl = this.palmLocal[sd], fa = qW[`hand_${sd}`], palm = t[0].copy(pl).applyQuaternion(fa), ax = t[1].copy(fore).normalize();
        const f = look?.face ?? 0, medial = t[2].set(Math.cos(f), 0, -Math.sin(f)).multiplyScalar(sd === 'l' ? -1 : 1), fwd = t[3].set(Math.sin(f), 0, Math.cos(f));
        const proj = (v) => v.addScaledVector(ax, -v.dot(ax));
        const pp = proj(palm.clone()), mm = proj(medial.clone()), ff = proj(fwd.clone());
        if (pp.lengthSq() > 1e-4 && mm.lengthSq() > 1e-4) {
          const ang = Math.atan2(pp.dot(ff.normalize()), pp.dot(mm.normalize())), k = 0.75 * (this.palmFix ?? 1);
          if (Math.abs(ang) > 0.05) {
            // the roll that turns the palm back toward the body (sign found by trying it)
            const r = this.q1.setFromAxisAngle(ax, -ang * k), test = pp.clone().applyQuaternion(r);
            const ok = Math.abs(Math.atan2(test.dot(ff), test.dot(mm))) < Math.abs(ang) ? r : this.q1.setFromAxisAngle(ax, ang * k);
            qW[`hand_${sd}`].premultiply(ok); qW[`lowerarm_${sd}`].premultiply(this.q2.copy(ok).slerp(new T.Quaternion(), 0.5));
          }
        }
      }
      // a speed limit on the arm bones (14 degrees a frame at 60 Hz, 840 a second: faster than any real arm swing, a
      // sprinter's peaks ~500): what is left of the recordings' glitches and of blends between them can no longer flick
      // an arm or a hand in a single frame
      { const aq = (this.armQ ||= {}), mx = (14 * Math.PI / 180) * (look?.dt ?? 1 / 60) * 60;
        for (const n of [`upperarm_${sd}`, `lowerarm_${sd}`, `hand_${sd}`]) { if (aq[n]) { aq[n].rotateTowards(qW[n], mx); qW[n].copy(aq[n]); } else aq[n] = qW[n].clone(); } }
    }
    // muscles: biceps by elbow bend (a little more with effort), forearm by grip; eased so they swell and relax over
    // ~0.1 s like real muscle rather than following every frame
    if (this.muscleMats.length) {
      const k = 1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.1), f = this.flex;
      ['l', 'r'].forEach((sd, i) => {
        const ua = t[0].copy(this.restDir[`upperarm_${sd}`]).applyQuaternion(qW[`upperarm_${sd}`]), fa = t[1].copy(this.restDir[`lowerarm_${sd}`]).applyQuaternion(qW[`lowerarm_${sd}`]);
        const bendAng = ua.angleTo(fa), bic = smooth(0.25, 2.0, bendAng) * (0.75 + 0.25 * grip) * 0.012, fore = (0.25 + 0.75 * grip) * 0.004;
        const cur = i ? [f.z, f.w] : [f.x, f.y], nb = cur[0] + (bic - cur[0]) * k, nf = cur[1] + (fore - cur[1]) * k;
        if (i) { f.z = nb; f.w = nf; } else { f.x = nb; f.y = nf; }
      });
      // legs: quadriceps by load (that foot down) x knee bend, calf by push-off (ball down, heel up) or landing load
      const c = look?.contacts || [1, 1, 1, 1], f2 = this.flex2, kl = 1 - Math.exp(-(look?.dt ?? 1 / 60) / 0.08);
      ['l', 'r'].forEach((sd, i) => {
        const th = t[0].copy(this.restDir[`thigh_${sd}`]).applyQuaternion(qW[`thigh_${sd}`]), ca = t[1].copy(this.restDir[`calf_${sd}`]).applyQuaternion(qW[`calf_${sd}`]);
        const knee = th.angleTo(ca), heel = c[i * 2], ball = c[i * 2 + 1], load = Math.max(heel, ball);
        const quad = load * (0.3 + 0.7 * smooth(0.05, 0.7, knee)) * 0.007, calf = (ball * (1 - heel) + 0.35 * load) * 0.005;
        const cur = i ? [f2.z, f2.w] : [f2.x, f2.y], nq = cur[0] + (quad - cur[0]) * kl, nc = cur[1] + (calf - cur[1]) * kl;
        if (i) { f2.z = nq; f2.w = nc; } else { f2.x = nq; f2.y = nc; }
      });
    }
    // the same speed limit for the feet and toes (18 degrees a frame, 1080 a second: a running foot's swing peaks ~800):
    // mid-air, at a blend between recordings or a bad recorded frame, a foot flicked up to ~50 degrees in one frame
    { const aq = (this.armQ ||= {}), mx = (18 * Math.PI / 180) * (look?.dt ?? 1 / 60) * 60;
      for (const n of ['foot_l', 'ball_l', 'foot_r', 'ball_r']) { if (aq[n]) { aq[n].rotateTowards(qW[n], mx); qW[n].copy(aq[n]); } else aq[n] = qW[n].clone(); } }
    this.fingers(W, look, grip);
    // world -> local, parents first; fingers keep their relaxed curl
    for (const n of this.order) {
      const bone = b[n], p = bone.parent && bone.parent.isBone ? qW[bone.parent.name] : null;
      if (this.curl[n]) { qW[n].copy(p).multiply(this.curl[n]); bone.quaternion.copy(this.curl[n]); continue; }
      if (!(n in this.standQ) && !(n in this.restQ) && n !== 'Root') { qW[n].copy(p || qW.Root); bone.quaternion.identity(); continue; }
      bone.quaternion.copy(p ? this.q1.copy(p).invert().multiply(qW[n]) : qW[n]);
    }
    this.updateDents();
  }
  // The soft body's contact shapes, from the bones as posed: per arm a capsule from the wrist to past the middle
  // fingertip (the whole hand, fingers included: a sphere at the palm left the fingers poking into the jeans) and one
  // from the elbow to the wrist (the forearm brushing the hip), each mesh's own space
  updateDents() {
    if (!this.dents) return;
    const T = this.T, b = this.b, W = (n, out) => (b[n] ? b[n].getWorldPosition(out) : null), v = this.dv || (this.dv = Array.from({ length: 5 }, () => new T.Vector3()));
    const root = b.Root || Object.values(b)[0]; root?.updateMatrixWorld(true);
    for (const { mesh, caps } of this.dents) {
      mesh.updateMatrixWorld(); const inv = this.m4 || (this.m4 = new T.Matrix4()); inv.copy(mesh.matrixWorld).invert();
      ['l', 'r'].forEach((sd, k) => {
        const el = W(`lowerarm_${sd}`, v[0]), wr = W(`hand_${sd}`, v[1]), m2 = W(`middle_02_${sd}`, v[2]), m3 = W(`middle_03_${sd}`, v[3]);
        if (!el || !wr) return;
        const tip = m3 && m2 ? v[4].copy(m3).sub(m2).multiplyScalar(1.1).add(m3) : v[4].copy(wr).sub(el).normalize().multiplyScalar(0.17).add(wr);
        for (const p of [el, wr, tip]) p.applyMatrix4(inv);
        // (radii: a hand's half-thickness and a little; a forearm's)
        caps[k * 2].set(wr.x, wr.y, wr.z, 0.04); caps[k * 2 + 1].set(tip.x, tip.y, tip.z, 0);
        caps[4 + k * 2].set(el.x, el.y, el.z, 0.042); caps[4 + k * 2 + 1].set(wr.x, wr.y, wr.z, 0);
      });
    }
  }
}
