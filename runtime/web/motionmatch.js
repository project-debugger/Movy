// Motion matching for the human: plays back real recorded motion (models/Movy-Moves.gguf, built by
// training/build_motion_db.py from CMU and 100STYLE motion capture), the way current AAA games move their characters.
//
// Ten times a second (and whenever the player's input changes sharply or a recording runs out) the matcher looks for the
// recorded frame whose feet, hips and next second of travel best match the character's current step and where the
// player wants to go, and continues from there; the jump is blended away over ~0.1 s (inertialization: the old pose's
// offset and velocity decay on a critically damped spring, so nothing pops). Between searches the recording simply
// plays on. Every recording is also used mirrored left-right, so a turn recorded one way serves both.
// Each frame is tagged with its kind (moving, jump, crouch): searches look only at the kind wanted, and a jump is
// entered only at a recording's wind-up (see humannet.js mmStep).
//
//   const moves = new MotionDB(readMovyMoves(await fetchBuffer('models/Movy-Moves.gguf')));
//   new NeuralHuman(THREE, scene, net, { model, moves });   // humannet.js then steps the matcher instead of the network

import { parseGGUF } from './gguf.js';

export function readMovyMoves(buf) {
  const g = parseGGUF(buf), meta = JSON.parse(g.kv['movy-moves.meta_json']), t = Object.fromEntries(g.tensors.map((x) => [x.name, x]));
  const F = t.pose.dims[1], P3 = t.pose.dims[0];
  return { meta, F, P3, pose: new Int16Array(buf, t.pose.offset, F * P3), root: new Int16Array(buf, t.root.offset, F * 3), contact: new Int8Array(buf, t.contact.offset, F * 4) };
}

// search features per frame (in the body's frame): feet positions (2x3), feet velocities (2x3), hip velocity (3),
// root position (2) and facing (2) 1/3, 2/3 and 1 s ahead; weights per group
const HORIZON = [20, 40, 60];
const GROUPS = [['feetPos', 6, 0.75], ['feetVel', 6, 1.0], ['hipVel', 3, 1.0], ['trajPos', 6, 1.4], ['trajDir', 6, 1.5]];
export const D = GROUPS.reduce((a, g) => a + g[1], 0);
// kinds of frame (MotionDB.tag)
export const LOCO = 0, JUMP = 1, CROUCH = 2;

export class MotionDB {
  constructor(db) {
    this.db = db; const m = db.meta; this.names = m.points; this.P = this.names.length; this.F = db.F;
    this.ix = Object.fromEntries(this.names.map((n, i) => [n, i]));
    this.swap = this.names.map((n) => this.names.indexOf(n.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right')));
    this.clipOf = new Int32Array(this.F); this.clipEnd = new Int32Array(this.F);
    m.clips.forEach(([s, n], c) => { for (let f = s; f < s + n; f++) { this.clipOf[f] = c; this.clipEnd[f] = s + n - 1; } });
    this.idleClip = m.clips.findIndex((c) => /^Neutral_ID\./.test(c[2]));
    this.buildFeatures();
    this.buildTags();
  }
  // What each frame may be used for (this.tag): LOCO walking, running, turning, standing; CROUCH crouched standing and
  // walking; JUMP the jump recordings. A jump is only ever entered at its wind-up (this.jumpStart: from 0.47 s to 0.17 s
  // before take-off), and this.landOf[f] gives the frame its feet touch down again. (Older databases: all LOCO.)
  buildTags() {
    const F = this.F, m = this.db.meta, L = new Float32Array(this.P * 3), hip = this.ix.Hips, hy = new Float32Array(F), fps = m.fps;
    for (let f = 0; f < F; f++) { this.pose(f, 0, L); hy[f] = L[hip * 3 + 1]; }
    const stand = hy[m.clips[Math.max(0, this.idleClip)][0]] || 0.99;
    this.tag = new Uint8Array(F); this.jumpStart = new Uint8Array(F); this.landOf = new Int32Array(F).fill(-1);
    // the top speed each frame's recording reaches over the next 1.5 s (m/s, smoothed over 1/6 s): a walk must not be
    // matched to the first steps of a run (they fit a standstill well; the character surged to 2 m/s and slowed again)
    const sp = new Float32Array(F); this.futMax = new Float32Array(F);
    for (let f = 0; f < F; f++) { const [dx, dz] = this.rootDelta(f, false); sp[f] = Math.hypot(dx, dz) * fps; }
    for (const [s0, n] of m.clips) {
      const sm = new Float32Array(n); for (let i = 0; i < n; i++) { let a = 0, k = 0; for (let j = Math.max(0, i - 5); j <= Math.min(n - 1, i + 5); j++) { a += sp[s0 + j]; k++; } sm[i] = a / k; }
      for (let i = 0; i < n; i++) { let mx = 0; for (let j = i; j <= Math.min(n - 1, i + 90); j++) mx = Math.max(mx, sm[j]); this.futMax[s0 + i] = mx; }
    }
    m.clips.forEach(([s, n, , kind = 'loco']) => {
      if (kind === 'crouch') this.tag.fill(CROUCH, s, s + n);
      else if (kind === 'jump') {
        this.tag.fill(JUMP, s, s + n);
        // the jump: the longest stretch with both feet off the ground that lifts the hips well above standing
        let best = null;
        for (let f = s, a = -1; f <= s + n; f++) {
          const air = f < s + n && this.contacts(f, 0).every((c) => !c);
          if (air && a < 0) a = f;
          if (!air && a >= 0) { let top = 0; for (let g = a; g < f; g++) top = Math.max(top, hy[g]); if (top > stand + 0.1 && (!best || f - a > best[1] - best[0])) best = [a, f]; a = -1; }
        }
        if (!best) return;
        const [up, down] = best;
        for (let f = Math.max(s, up - 28); f <= up - 10; f++) if (this.ok[f]) this.jumpStart[f] = 1;
        for (let f = s; f < down; f++) this.landOf[f] = down;
      }
    });
  }
  // body-frame pose of frame f (metres), mirrored left-right if mir
  pose(f, mir, out) {
    const P = this.P, src = this.db.pose, o = f * P * 3;
    for (let j = 0; j < P; j++) {
      const k = (mir ? this.swap[j] : j) * 3;
      out[j * 3] = (mir ? -1 : 1) * src[o + k] * 1e-3; out[j * 3 + 1] = src[o + k + 1] * 1e-3; out[j * 3 + 2] = src[o + k + 2] * 1e-3;
    }
    return out;
  }
  // root motion from frame f to f+1 in f's body frame: [dx, dz (m), dyaw (rad)]
  rootDelta(f, mir) { const r = this.db.root; return [(mir ? -1 : 1) * r[f * 3] * 1e-3, r[f * 3 + 1] * 1e-3, (mir ? -1 : 1) * r[f * 3 + 2] * 1e-4]; }
  contacts(f, mir) { const c = this.db.contact, o = f * 4; return mir ? [c[o + 2], c[o + 3], c[o], c[o + 1]] : [c[o], c[o + 1], c[o + 2], c[o + 3]]; }
  buildFeatures() {
    const F = this.F, P = this.P, ix = this.ix, fps = this.db.meta.fps;
    const raw = new Float32Array(F * D), ok = new Uint8Array(F);
    const L = new Float32Array(P * 3);
    // root path of every recording, integrated from its per-frame motion
    const rx = new Float32Array(F), rz = new Float32Array(F), ry = new Float32Array(F);
    for (const [s, n] of this.db.meta.clips) {
      let x = 0, z = 0, y = 0;
      for (let f = s; f < s + n; f++) {
        rx[f] = x; rz[f] = z; ry[f] = y; const [dx, dz, dy] = this.rootDelta(f, false), c = Math.cos(y), si = Math.sin(y);
        x += c * dx + si * dz; z += -si * dx + c * dz; y += dy;
      }
    }
    const world = (f, j, out) => { this.pose(f, false, L); const c = Math.cos(ry[f]), s = Math.sin(ry[f]), x = L[j * 3], z = L[j * 3 + 2];
      out[0] = rx[f] + c * x + s * z; out[1] = L[j * 3 + 1]; out[2] = rz[f] - s * x + c * z; return out; };
    const a = [0, 0, 0], b = [0, 0, 0];
    for (let f = 0; f < F; f++) {
      const s0 = f === 0 || this.clipOf[f - 1] !== this.clipOf[f] ? f : f - 1, s1 = f === F - 1 || this.clipOf[f + 1] !== this.clipOf[f] ? f : f + 1;
      ok[f] = this.clipEnd[f] - f >= HORIZON[HORIZON.length - 1] ? 1 : 0;
      const c = Math.cos(ry[f]), s = Math.sin(ry[f]), toBody = (wx, wz) => [c * wx - s * wz, s * wx + c * wz];
      let q = f * D;
      this.pose(f, false, L);
      for (const j of [ix.LeftAnkle, ix.RightAnkle]) { raw[q++] = L[j * 3]; raw[q++] = L[j * 3 + 1]; raw[q++] = L[j * 3 + 2]; }
      for (const j of [ix.LeftAnkle, ix.RightAnkle, ix.Hips]) {
        world(s1, j, a); world(s0, j, b); const k = fps / Math.max(1, s1 - s0), [vx, vz] = toBody((a[0] - b[0]) * k, (a[2] - b[2]) * k);
        raw[q++] = vx; raw[q++] = (a[1] - b[1]) * k; raw[q++] = vz;
      }
      for (const h of HORIZON) { const g = Math.min(f + h, this.clipEnd[f]), [px, pz] = toBody(rx[g] - rx[f], rz[g] - rz[f]); raw[q++] = px; raw[q++] = pz; }
      for (const h of HORIZON) { const g = Math.min(f + h, this.clipEnd[f]), d = ry[g] - ry[f]; raw[q++] = Math.sin(d); raw[q++] = Math.cos(d); }
    }
    // normalise each group by its own spread (over usable frames), then weight it
    this.mean = new Float32Array(D); this.scale = new Float32Array(D);
    let n = 0; for (let f = 0; f < F; f++) if (ok[f]) { n++; for (let d = 0; d < D; d++) this.mean[d] += raw[f * D + d]; }
    for (let d = 0; d < D; d++) this.mean[d] /= n;
    let d0 = 0;
    for (const [, size, w] of GROUPS) {
      let v = 0; for (let f = 0; f < F; f++) if (ok[f]) for (let d = d0; d < d0 + size; d++) v += (raw[f * D + d] - this.mean[d]) ** 2;
      const sd = Math.sqrt(v / (n * size)) || 1; for (let d = d0; d < d0 + size; d++) this.scale[d] = w / sd; d0 += size;
    }
    // mirrored features: x components negated, left and right feet swapped (mirror the mean too: features are compared
    // after normalisation, so both copies share it)
    this.feat = new Float32Array(F * 2 * D); this.ok = ok;
    const mirror = (src, dst) => {
      dst.set(src);
      for (const [o1, o2] of [[0, 3], [6, 9]]) for (let k = 0; k < 3; k++) { dst[o1 + k] = src[o2 + k]; dst[o2 + k] = src[o1 + k]; }
      for (const o of [0, 3, 6, 9, 12]) dst[o] = -dst[o];
      for (let h = 0; h < 3; h++) { dst[15 + h * 2] = -dst[15 + h * 2]; dst[21 + h * 2] = -dst[21 + h * 2]; }
      return dst;
    };
    const tmp = new Float32Array(D), m2 = new Float32Array(D);
    for (let f = 0; f < F; f++) for (let mir = 0; mir < 2; mir++) {
      for (let d = 0; d < D; d++) tmp[d] = raw[f * D + d];
      const src = mir ? mirror(tmp, m2) : tmp, o = (f * 2 + mir) * D;
      for (let d = 0; d < D; d++) this.feat[o + d] = (src[d] - this.mean[d]) * this.scale[d];
    }
    this.rawFeat = raw;
  }
  // feature vector of entry (f, mir), unnormalised, into out
  featureOf(f, mir, out) { const o = (f * 2 + mir) * D; for (let d = 0; d < D; d++) out[d] = this.feat[o + d] / this.scale[d] + this.mean[d]; return out; }
  // cost of one entry for a query (unnormalised features)
  costOf(q, f, mir) {
    const o = (f * 2 + mir) * D; let c = 0;
    for (let d = 0; d < D; d++) { const t = this.feat[o + d] - (q[d] - this.mean[d]) * this.scale[d]; c += t * t; }
    return c;
  }
  // best entry for a query (unnormalised features); returns [frame, mirrored, cost]
  // ban: [frame, mirrored] currently playing: the frames just behind and ahead of it in its own recording are not
  // candidates (jumping back a few frames again and again made a recording loop on the spot)
  // want: LOCO or CROUCH (frames of that kind) or JUMP (jump wind-ups only)
  // maxFut: only frames whose recording stays below this speed for the next 1.5 s (see futMax)
  search(q, ban = null, want = LOCO, maxFut = Infinity) {
    const D_ = D, qn = this.qn || (this.qn = new Float32Array(D_)), feat = this.feat, ok = this.ok;
    const allow = want === JUMP ? this.jumpStart : this.tag, wv = want === JUMP ? 1 : want;
    for (let d = 0; d < D_; d++) qn[d] = (q[d] - this.mean[d]) * this.scale[d];
    let best = -1, bc = Infinity, lo = -1, hi = -1, bm = -1;
    if (ban) { const c = this.db.meta.clips[this.clipOf[ban[0]]]; lo = Math.max(c[0], ban[0] - 45); hi = Math.min(c[0] + c[1] - 1, ban[0] + 15); bm = ban[1]; }
    for (let e = 0, n = this.F * 2; e < n; e++) {
      const f = e >> 1;
      if (!ok[f] || allow[f] !== wv || this.futMax[f] > maxFut || ((e & 1) === bm && f >= lo && f <= hi)) continue;
      let c = 0; const o = e * D_;
      for (let d = 0; d < D_ && c < bc; d++) { const t = feat[o + d] - qn[d]; c += t * t; }
      if (c < bc) { bc = c; best = e; }
    }
    return [best >> 1, best & 1, bc];
  }
  // variety: the best entry of each recording of the wanted kind, then one picked at random among those within `slack`
  // of the best (several jumps fit a run-up about equally well; always taking the single best played the same jump
  // every time). rnd: a () => [0, 1) function.
  searchVaried(q, want, rnd, slack = 1.35) {
    const qn = this.qn || (this.qn = new Float32Array(D)), feat = this.feat, ok = this.ok;
    for (let d = 0; d < D; d++) qn[d] = (q[d] - this.mean[d]) * this.scale[d];
    const allow = want === JUMP ? this.jumpStart : this.tag, wv = want === JUMP ? 1 : want, per = new Map();
    for (let e = 0, n = this.F * 2; e < n; e++) {
      const f = e >> 1; if (!ok[f] || allow[f] !== wv) continue;
      let c = 0; const o = e * D; for (let d = 0; d < D; d++) { const t = feat[o + d] - qn[d]; c += t * t; }
      const k = this.clipOf[f] * 2 + (e & 1), b = per.get(k); if (!b || c < b[2]) per.set(k, [f, e & 1, c]);
    }
    if (!per.size) return [-1, 0, Infinity];
    const all = [...per.values()].sort((a, b) => a[2] - b[2]), good = all.filter((x) => x[2] <= all[0][2] * slack + 0.05);
    return good[Math.floor(rnd() * good.length) % good.length];
  }
}

// critically damped decay of an offset (x) and its velocity (v) with the given half-life (s)
export function decay(x, v, halfLife, dt) {
  const y = (4 * 0.69314718) / (halfLife + 1e-5) / 2, j1 = v + x * y, e = Math.exp(-y * dt);
  return [e * (x + j1 * dt), e * (v - j1 * y * dt)];
}
