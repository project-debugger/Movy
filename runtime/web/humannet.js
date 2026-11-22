// Human locomotion: Movy's human network (training/train_human.py, 100STYLE motion capture) driving a mannequin body.
// The same mode-adaptive network as the animals (DogNet: gating network + expert MLPs, WebAssembly SIMD), with a
// biped controller: the player's move direction and an optional facing direction become a 2 s path (spring-smoothed,
// blended with the network's own prediction), the network steps at 60 Hz, feet are planted from its heel / ball
// contacts with two-bone leg IK, and the rendered pose is interpolated between steps with C1-continuous Hermite curves.
//
//   const human = new NeuralHuman(THREE, scene, net);           // net = new DogNet(meta, buffer) from models/Movy-Humans.gguf
//   human.update({ move: [x, z], gait: 'walk' | 'run' | 'sprint', face: null | [x, z] }, dt);
//   (face: keep looking that way while moving - strafing and walking backwards; null faces the travel direction)

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const wrapA = (a) => Math.atan2(Math.sin(a), Math.cos(a));

// responsiveness: the path's spring half-life (s), the facing turn rate (1/s), the player path's weight near and far
export const HUMAN_RESPONSE = { pathHalfLife: 0.16, yawRate: 9, nearWeight: 0.6, farWeight: 0.95 };

export class NeuralHuman {
  constructor(THREE, scene, net, opts = {}) {
    this.THREE = THREE; this.net = net; const m = net.meta;
    if (m.arch !== 'mann-biped') throw new Error(`not a human network: ${m.arch}`);
    this.names = m.points; this.parents = m.parents; this.rest = m.rest_lengths; this.P = this.names.length;
    this.ix = Object.fromEntries(this.names.map((n, i) => [n, i]));
    this.feet = m.feet.map((n) => this.ix[n]); // L heel (ankle), L ball (toe), R heel, R ball
    const sp = m.speeds || {};
    // m/s. Below ~0.95 m/s the network stops stepping and glides in its standing pose, so walks never ask for less
    // (crouch is the slowest walk); runs: 1.9-2.2 m/s
    this.speeds = { crouch: 1.0, walk: 1.15, run: Math.max(2.0, (sp.FR || 1.8) * 1.2), sprint: 2.4, ...opts.speeds };
    this.nL = m.labels.length; this.TS = 6 + this.nL; // path sample: pos 2, facing 2, velocity 2, labels (run)
    this.scale = opts.scale || 1; this.size = 1.0 * this.scale; // hip height: frames the camera like the animals
    this.root = new THREE.Group(); scene.add(this.root);
    this.style = opts.style || {};
    this.buildBody();
    this.reset(0, 0, 0);
  }
  // ---------------------------------------------------------------- state
  reset(x, z, yaw) {
    const P = this.P, m = this.net.meta;
    this.pos = [x, z]; this.yaw = yaw; this.rootVel = [0, 0]; this.faceYaw = yaw;
    const poseOff = m.offsets.length * (6 + m.labels.length);
    this.pose = new Float32Array(P * 3); this.vel = new Float32Array(P * 3);
    for (let i = 0; i < P * 3; i++) this.pose[i] = m.start_pose ? m.start_pose[i] : this.net.xm[poseOff + i];
    this.hist = []; for (let k = 0; k < 61; k++) this.hist.push({ x, z, yaw, vx: 0, vz: 0, run: 0 });
    this.runS = 0;
    this.future = m.future.map(() => ({ x, z, dx: Math.sin(yaw), dz: Math.cos(yaw), vx: 0, vz: 0 }));
    this.contacts = [1, 1, 1, 1]; this.cS = [1, 1, 1, 1]; this.acc = 0; this.clock = 0; this.speed = 0; this.ground = 0;
    this.locks = [0, 1].map(() => ({ on: false, a: [0, 0], t: [0, 0], off: [0, 0], gx: 0, gz: 0 }));
    this.world = this.toWorldPose(); this.plantFeet(this.world, 1 / 60);
    this.prevWorld = this.world; this.prev2World = this.world; this.Wi = new Float32Array(P * 3);
    this.X = new Float32Array(this.net.nx); this.G = new Float32Array(this.net.ng);
  }
  teleport(x, z, yaw) { this.reset(x / this.scale, z / this.scale, yaw); }
  worldXZ() { return [this.pos[0] * this.scale, this.pos[1] * this.scale]; }
  dispose() { this.root.removeFromParent(); }
  setVisible(v) { this.root.visible = v; }
  get target() { const i = this.ix.Chest2 * 3, w = this.world; return new this.THREE.Vector3(w[i], w[i + 1], w[i + 2]); }
  // ---------------------------------------------------------------- per frame
  update(cmd, dt) {
    if (!(dt > 0)) return;
    this.cmd = cmd; this.acc += dt;
    const step = 1 / 60; let n = 0;
    while (this.acc >= step && n < 4) { this.prev2World = this.prevWorld; this.prevWorld = this.world; this.step(step); this.acc -= step; n++; }
    if (n === 4) this.acc = 0;
    const f = clamp(this.acc / step, 0, 1), A = this.prevWorld, B = this.world, C = this.prev2World, W = this.Wi;
    // C1 Hermite between the last two steps (tangents: backward differences), so velocities do not jump at 60 Hz
    const f2 = f * f, f3 = f2 * f, h00 = 2 * f3 - 3 * f2 + 1, h10 = f3 - 2 * f2 + f, h01 = 3 * f2 - 2 * f3, h11 = f3 - f2;
    for (let i = 0; i < W.length; i++) { const a = A[i], b = B[i]; W[i] = h00 * a + h10 * (a - C[i]) + h01 * b + h11 * (b - a); }
    this.render(W, dt);
  }
  desired() {
    const c = this.cmd || { move: [0, 0], gait: 'walk' }, mag = Math.min(1, Math.hypot(c.move[0], c.move[1]));
    const face = c.face && Math.hypot(c.face[0], c.face[1]) > 1e-3 ? Math.atan2(c.face[0], c.face[1]) : null;
    if (mag < 0.05) return { v: [0, 0], yaw: face ?? this.faceYaw, moving: false };
    const sp = c.gait === 'walk' || c.gait === 'crouch' ? Math.max(this.speeds.crouch, (this.speeds[c.gait] ?? this.speeds.walk) * Math.max(0.7, mag))
      : (this.speeds[c.gait] ?? this.speeds.walk) * (mag > 0.6 ? 1 : 0.6);
    const dir = Math.atan2(c.move[0], c.move[1]);
    return { v: [Math.sin(dir) * sp, Math.cos(dir) * sp], yaw: face ?? dir, moving: true };
  }
  step(dt) {
    const net = this.net, m = net.meta, P = this.P, offs = m.offsets, fut = m.future, R = HUMAN_RESPONSE;
    this.clock += dt;
    const des = this.desired(); this.faceYaw = des.yaw;
    // gait label: run (1) or walk (0), eased in so the network can blend the change over a stride
    const runT = !des.moving ? 0 : this.cmd?.run ?? (this.cmd?.gait === 'run' || this.cmd?.gait === 'sprint' ? 1 : 0);
    this.runS += (runT - this.runS) * (1 - Math.exp(-dt / 0.2));
    const runAt = (tAhead) => (tAhead <= 0 ? this.runS : lerp(this.runS, runT, Math.min(1, tAhead / 0.5)));
    // player's path: critically damped spring on velocity toward the command; facing turns toward the wanted yaw
    const want = [];
    { let px = this.pos[0], pz = this.pos[1], vx = this.rootVel[0], vz = this.rootVel[1], ax = 0, az = 0, y = this.yaw;
      const om = 2 / R.pathHalfLife, dv = des.v;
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
      let sx, sz, fx, fz, vx, vz, run;
      if (o < 0) { const h = this.hist[this.hist.length - 1 + o]; sx = h.x; sz = h.z; fx = Math.sin(h.yaw); fz = Math.cos(h.yaw); vx = h.vx; vz = h.vz; run = h.run; }
      else if (o === 0) { sx = this.pos[0]; sz = this.pos[1]; fx = s; fz = c; vx = this.rootVel[0]; vz = this.rootVel[1]; run = runAt(0); }
      else { const f = futW[fut.indexOf(o)]; sx = f.x; sz = f.z; fx = f.dx; fz = f.dz; vx = f.vx; vz = f.vz; run = runAt(o / 60); }
      const px = sx - this.pos[0], pz = sz - this.pos[1];
      X[q++] = c * px - s * pz; X[q++] = s * px + c * pz; X[q++] = c * fx - s * fz; X[q++] = s * fx + c * fz; X[q++] = c * vx - s * vz; X[q++] = s * vx + c * vz;
      if (this.nL) X[q++] = run;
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
    let vRx = Y[r++], vRz = Y[r++]; const yawRate = clamp(Y[r++], -8, 8);
    const vm = Math.hypot(vRx, vRz); if (vm > 4) { vRx *= 4 / vm; vRz *= 4 / vm; }
    const wvx = c * vRx + s * vRz, wvz = -s * vRx + c * vRz, oldPos = this.pos.slice(), oldYaw = this.yaw;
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
      nP[j * 3] = lerp(c1 * dx - s1 * dz, nP[j * 3], 0.5); nP[j * 3 + 1] = lerp(wy, nP[j * 3 + 1], 0.5); nP[j * 3 + 2] = lerp(s1 * dx + c1 * dz, nP[j * 3 + 2], 0.5);
    }
    // keep the actor's bone lengths
    for (let j = 1; j < P; j++) {
      const p = this.parents[j], L = this.rest[j];
      const dx = nP[j * 3] - nP[p * 3], dy = nP[j * 3 + 1] - nP[p * 3 + 1], dz = nP[j * 3 + 2] - nP[p * 3 + 2], d = Math.hypot(dx, dy, dz);
      if (d < 1e-6) continue;
      nP[j * 3] = nP[p * 3] + dx / d * L; nP[j * 3 + 1] = nP[p * 3 + 1] + dy / d * L; nP[j * 3 + 2] = nP[p * 3 + 2] + dz / d * L;
    }
    this.pose = nP; this.vel = nV;
    this.hist.push({ x: this.pos[0], z: this.pos[1], yaw: this.yaw, vx: wvx, vz: wvz, run: this.runS }); if (this.hist.length > 61) this.hist.shift();
    this.speed = Math.hypot(wvx, wvz) * this.scale;
    this.world = this.plantFeet(this.toWorldPose(), dt);
  }
  toWorldPose() {
    const P = this.P, c = Math.cos(this.yaw), s = Math.sin(this.yaw), S = this.scale, out = new Float32Array(P * 3), wx = this.pos[0] * S, wz = this.pos[1] * S;
    for (let j = 0; j < P; j++) { const x = this.pose[j * 3] * S, z = this.pose[j * 3 + 2] * S; out[j * 3] = wx + c * x + s * z; out[j * 3 + 1] = this.pose[j * 3 + 1] * S; out[j * 3 + 2] = wz - s * x + c * z; }
    return out;
  }
  // Foot planting: while the heel or the ball of a foot is on the ground (network contacts), that foot stays where it
  // landed (sliding only when it falls more than 6 cm behind the network's foot); the ankle target follows the planted
  // heel, or hangs from the planted ball when the heel has lifted (push-off), and the leg is re-solved with two-bone
  // IK, the knee bending in its own plane. On lift-off the remaining offset fades out quickly while the foot is moving.
  plantFeet(w, dt) {
    const S = this.scale, maxLag = (globalThis.MOVY_HUMAN_MAXLAG ?? 0.1) * S, ix = this.ix;
    for (let side = 0; side < 2; side++) {
      const sd = side ? 'Right' : 'Left', h = ix[`${sd}Hip`], k = ix[`${sd}Knee`], a = ix[`${sd}Ankle`], t = ix[`${sd}Toe`], e = ix[`${sd}ToeEnd`];
      const L = this.locks[side], heel = this.contacts[side * 2], ball = this.contacts[side * 2 + 1], on = Math.max(heel, ball);
      const Ax = w[a * 3], Ay = w[a * 3 + 1], Az = w[a * 3 + 2], Tx = w[t * 3], Tz = w[t * 3 + 2];
      if (!L.on && on > 0.5) { L.on = true; L.a = [Ax, Az]; L.t = [Tx, Tz]; }
      else if (L.on && on < 0.3) { L.on = false; L.off = [L.gx - Ax, L.gz - Az]; }
      let gx, gz;
      if (L.on) {
        // heel strike before the ball is down: the ball follows the foot's shape; once down it stays
        if (ball < 0.5) { L.t[0] = L.a[0] + (Tx - Ax); L.t[1] = L.a[1] + (Tz - Az); }
        // the planted foot slides (as a whole) only when the network's foot gets too far ahead
        const dx = Tx - L.t[0], dz = Tz - L.t[1], d = Math.hypot(dx, dz);
        if (d > maxLag) { const f = 1 - maxLag / d; L.t[0] += dx * f; L.t[1] += dz * f; L.a[0] += dx * f; L.a[1] += dz * f; }
        // heel down: the ankle stays; heel up (push-off): the ankle rolls about the planted ball with the network's foot
        const hw = clamp((heel - 0.3) / 0.4, 0, 1), px = L.t[0] + (Ax - Tx), pz = L.t[1] + (Az - Tz);
        gx = lerp(px, L.a[0], hw); gz = lerp(pz, L.a[1], hw); L.a[0] = gx; L.a[1] = gz;
      } else {
        const fade = Math.exp(-dt / 0.08); L.off[0] *= fade; L.off[1] *= fade; gx = Ax + L.off[0]; gz = Az + L.off[1];
      }
      L.gx = gx; L.gz = gz;
      // hip-knee-ankle: ankle to its goal (soft reach), the foot keeps its shape, the knee bends in the network's plane
      const Hx = w[h * 3], Hy = w[h * 3 + 1], Hz = w[h * 3 + 2], Kx = w[k * 3], Ky = w[k * 3 + 1], Kz = w[k * 3 + 2];
      const l1 = Math.hypot(Kx - Hx, Ky - Hy, Kz - Hz), l2 = Math.hypot(Ax - Kx, Ay - Ky, Az - Kz), reach = l1 + l2, soft = 0.05 * reach, hard = reach - soft;
      let nx = gx - Hx, ny = Ay - Hy, nz = gz - Hz; const dist = Math.hypot(nx, ny, nz) || 1e-6;
      // soft reach: a target near full extension is eased in, so the knee never snaps straight
      const dd = dist > hard ? hard + soft * (1 - Math.exp(-(dist - hard) / soft)) : dist; nx /= dist; ny /= dist; nz /= dist;
      const Ex = Hx + nx * dd, Ey = Hy + ny * dd, Ez = Hz + nz * dd, sx = Ex - Ax, sy = Ey - Ay, sz = Ez - Az;
      for (const j of [a, t, e]) { w[j * 3] += sx; w[j * 3 + 1] += sy; w[j * 3 + 2] += sz; }
      const cl = clamp(dd, Math.abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4), aa = (l1 * l1 - l2 * l2 + cl * cl) / (2 * cl), hh = Math.sqrt(Math.max(0, l1 * l1 - aa * aa));
      const px = Kx - Hx, py = Ky - Hy, pz = Kz - Hz, pd = px * nx + py * ny + pz * nz, qx = px - nx * pd, qy = py - ny * pd, qz = pz - nz * pd, qn = Math.hypot(qx, qy, qz) || 1;
      w[k * 3] = Hx + nx * aa + qx / qn * hh; w[k * 3 + 1] = Hy + ny * aa + qy / qn * hh; w[k * 3 + 2] = Hz + nz * aa + qz / qn * hh;
    }
    // feet never below the floor
    for (const n of ['LeftToeEnd', 'RightToeEnd', 'LeftToe', 'RightToe']) { const j = ix[n]; if (w[j * 3 + 1] < 0.004 * S) w[j * 3 + 1] = 0.004 * S; }
    return w;
  }
  // ---------------------------------------------------------------- mannequin body
  buildBody() {
    const T = this.THREE, S = this.scale;
    const mat = (c, r) => new T.MeshStandardMaterial({ color: c, roughness: r, metalness: 0 });
    this.mSkin = mat(this.style.color || '#d9b48f', 0.62); this.mJoint = mat(this.style.joint || '#b88d68', 0.55); this.mDark = mat('#3b3633', 0.5);
    this.sphere = new T.SphereGeometry(1, 28, 18);
    const mesh = (geo, m) => { const o = new T.Mesh(geo, m); o.castShadow = true; o.receiveShadow = false; this.root.add(o); return o; }; // no self-shadowing: overlapping parts made shadow-map stairs
    this.parts = {
      pelvis: mesh(this.sphere, this.mSkin), belly: mesh(this.sphere, this.mSkin), chest: mesh(this.sphere, this.mSkin),
      head: mesh(this.sphere, this.mSkin), jaw: mesh(this.sphere, this.mSkin), nose: mesh(this.sphere, this.mSkin),
    };
    this.parts.eyes = [0, 1].map(() => mesh(this.sphere, this.mDark));
    // limbs: tapered tubes built at the skeleton's (fixed) bone lengths, capped by ball joints - an artist's mannequin
    this.limbs = [];
    const L = (a, b, ra, rb) => {
      const len = this.rest[this.ix[b]] * S, g = new T.CylinderGeometry(rb * S, ra * S, len, 20, 1, true); g.translate(0, len / 2, 0);
      this.limbs.push({ a: this.ix[a], b: this.ix[b], len, o: mesh(g, this.mSkin) });
    };
    L('Neck', 'Head', 0.052, 0.046);
    for (const sd of ['Left', 'Right']) {
      L(`${sd}Collar`, `${sd}Shoulder`, 0.045, 0.054); L(`${sd}Shoulder`, `${sd}Elbow`, 0.05, 0.037); L(`${sd}Elbow`, `${sd}Wrist`, 0.036, 0.026);
      L(`${sd}Hip`, `${sd}Knee`, 0.078, 0.05); L(`${sd}Knee`, `${sd}Ankle`, 0.049, 0.033);
    }
    const jr = { Shoulder: 0.056, Elbow: 0.038, Wrist: 0.027, Hip: 0.078, Knee: 0.051, Ankle: 0.035 };
    this.joints = Object.entries(jr).flatMap(([n, r]) => ['Left', 'Right'].map((sd) => ({ j: this.ix[sd + n], r: r * S, o: mesh(this.sphere, this.mJoint) })));
    this.hands = ['Left', 'Right'].map((sd) => ({ a: this.ix[`${sd}Wrist`], b: this.ix[`${sd}WristEnd`], o: mesh(this.sphere, this.mSkin) }));
    this.footM = ['Left', 'Right'].map((sd) => ({ a: this.ix[`${sd}Ankle`], t: this.ix[`${sd}Toe`], e: this.ix[`${sd}ToeEnd`], foot: mesh(this.sphere, this.mSkin), toes: mesh(this.sphere, this.mSkin) }));
    this.tmp = { a: new T.Vector3(), b: new T.Vector3(), c: new T.Vector3(), d: new T.Vector3(), x: new T.Vector3(), y: new T.Vector3(), z: new T.Vector3(), m: new T.Matrix4(), up: new T.Vector3(0, 1, 0) };
    this.v = Object.fromEntries(['hips', 'chest', 'neckB', 'head', 'headE', 'left', 'leftC', 'upP', 'fwdP', 'upC', 'fwdC', 'ch2', 'hUp', 'hF', 'hL', 'e', 'bf', 'bu', 'heel', 'fu'].map((k) => [k, new T.Vector3()]));
  }
  render(W) {
    const T = this.tmp, S = this.scale, V = (j, out) => out.set(W[j * 3], W[j * 3 + 1], W[j * 3 + 2]);
    const blob = (o, p, fwd, up, rx, ry, rz) => { // ellipsoid at p: z along fwd, y along up (uses T.x, T.y, T.z, T.m)
      T.z.copy(fwd).normalize(); T.x.crossVectors(up, T.z).normalize(); T.y.crossVectors(T.z, T.x); T.m.makeBasis(T.x, T.y, T.z);
      o.position.copy(p); o.quaternion.setFromRotationMatrix(T.m); o.scale.set(rx, ry, rz);
    };
    const ix = this.ix, p = this.parts, v = this.v;
    // body frames: left from the hips / shoulders, up along the spine, forward = left x up
    const hips = V(ix.Hips, v.hips), neckB = V(ix.Neck, v.neckB), head = V(ix.Head, v.head), headE = V(ix.HeadEnd, v.headE);
    const left = v.left.subVectors(V(ix.LeftHip, T.a), V(ix.RightHip, T.b)).normalize(), leftC = v.leftC.subVectors(V(ix.LeftShoulder, T.a), V(ix.RightShoulder, T.b)).normalize();
    const upP = v.upP.subVectors(V(ix.Chest, T.a), hips).normalize(), fwdP = v.fwdP.crossVectors(left, upP).normalize();
    const chest = V(ix.Chest3, v.chest), upC = v.upC.subVectors(neckB, chest).normalize(), fwdC = v.fwdC.crossVectors(leftC, upC).normalize();
    // torso: pelvis, abdomen and ribcage
    blob(p.pelvis, T.d.copy(hips).addScaledVector(upP, 0.015 * S), fwdP, upP, 0.155 * S, 0.115 * S, 0.11 * S);
    const ch2 = V(ix.Chest2, v.ch2), bu = v.bu.copy(upC).lerp(upP, 0.5).normalize(), bf = v.bf.copy(fwdC).lerp(fwdP, 0.5).normalize();
    blob(p.belly, T.d.copy(ch2).addScaledVector(bu, -0.035 * S).addScaledVector(bf, 0.008 * S), bf, bu, 0.135 * S, 0.13 * S, 0.1 * S);
    blob(p.chest, T.d.copy(chest).addScaledVector(upC, 0.075 * S).addScaledVector(fwdC, 0.012 * S), fwdC, upC, 0.165 * S, 0.17 * S, 0.118 * S);
    // head: up along Head -> HeadEnd, facing the chest's forward
    const hUp = v.hUp.subVectors(headE, head).normalize(), hF = v.hF.copy(fwdC).addScaledVector(hUp, -fwdC.dot(hUp)).normalize(), hL = v.hL.crossVectors(hUp, hF);
    const hc = T.d.copy(head).addScaledVector(hUp, 0.085 * S).addScaledVector(hF, 0.012 * S);
    blob(p.head, hc, hF, hUp, 0.077 * S, 0.1 * S, 0.094 * S);
    blob(p.jaw, T.a.copy(hc).addScaledVector(hUp, -0.052 * S).addScaledVector(hF, 0.032 * S), hF, hUp, 0.058 * S, 0.05 * S, 0.062 * S);
    blob(p.nose, T.a.copy(hc).addScaledVector(hUp, -0.008 * S).addScaledVector(hF, 0.094 * S), hF, hUp, 0.012 * S, 0.02 * S, 0.016 * S);
    p.eyes.forEach((o, k) => { o.position.copy(hc).addScaledVector(hUp, 0.018 * S).addScaledVector(hF, 0.08 * S).addScaledVector(hL, (k ? -1 : 1) * 0.032 * S); o.scale.setScalar(0.011 * S); });
    // limbs and joints
    for (const l of this.limbs) {
      const a = V(l.a, T.a), d = V(l.b, T.b).sub(a), len = d.length() || 1e-6;
      l.o.position.copy(a); l.o.quaternion.setFromUnitVectors(T.up, d.multiplyScalar(1 / len)); l.o.scale.set(1, len / l.len, 1);
    }
    for (const j of this.joints) { V(j.j, j.o.position); j.o.scale.setScalar(j.r); }
    for (const h of this.hands) { const a = V(h.a, T.a), d = V(h.b, T.b).sub(a); blob(h.o, T.c.copy(a).addScaledVector(d, 0.42), d, fwdC, 0.024 * S, 0.045 * S, d.length() * 0.46); }
    // feet: rigid with the ankle -> ball bone (the heel sits 9 cm "below" the ankle in the foot's own frame, so the foot
    // rolls as one piece at push-off), toes along the ball -> toe-tip segment
    for (const f of this.footM) {
      const a = V(f.a, T.a), t = V(f.t, T.b), e = V(f.e, v.e);
      const fd = T.c.subVectors(t, a).normalize(), fu = v.fu.crossVectors(fd, left).normalize();
      const heel = v.heel.copy(a).addScaledVector(fu, -0.09 * S).addScaledVector(fd, -0.012 * S), d = T.c.subVectors(t, heel);
      blob(f.foot, T.d.copy(heel).add(t).multiplyScalar(0.5).addScaledVector(fu, 0.022 * S), d, fu, 0.046 * S, 0.042 * S, d.length() * 0.5 + 0.03 * S);
      const d2 = T.c.subVectors(e, t);
      blob(f.toes, T.d.copy(t).addScaledVector(d2, 0.4).addScaledVector(fu, 0.004 * S), d2, fu, 0.043 * S, 0.022 * S, d2.length() * 0.5 + 0.022 * S);
    }
  }
}
