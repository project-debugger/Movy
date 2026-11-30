// Motion matching for the four-legged animals: their moving and turning play back real recorded dog motion
// (models/Movy-Dog-Moves.gguf, built by training/build_dog_moves.py from the MANN dog motion capture, the data the
// animal network learned from) instead of the network's prediction, as the human plays back real human motion
// (motionmatch.js). Every few frames the matcher looks for the recorded moment whose four paws, hips and next second of
// travel best match the animal's current step and where the player steers it, and plays on from there; each jump is
// blended away over ~0.1 s (inertialization). Every recording is also used mirrored left-right, so a turn recorded one
// way serves both. Standing, walking, trotting, cantering, galloping and turning are recorded; lying down, sitting,
// leaping and rearing up stay the network's (animalnet.js hands over between the two).
//
//   const dogMoves = new DogMotionDB(await readMovyStyle(await fetchBuffer('models/Movy-Dog-Moves.gguf')));
//   new NeuralAnimal(THREE, scene, key, net, model, { moves: dogMoves });

// search features per frame (in the body's frame): paw positions (4x3), paw velocities (4x3), hip velocity (3), root
// position (2) and facing (2) 1/3, 2/3 and 1 s ahead; weights per group
const HORIZON = [20, 40, 60], BLOCK = 16;
const GROUPS = [['pawPos', 12, 0.75], ['pawVel', 12, 1.0], ['hipVel', 3, 1.0], ['trajPos', 6, 1.4], ['trajDir', 6, 1.5]];
export const DOG_D = GROUPS.reduce((a, g) => a + g[1], 0);
export const DOG_PAWS = ['LeftHandEnd', 'RightHandEnd', 'LeftFootEnd', 'RightFootEnd'];

export class DogMotionDB {
  constructor(db) {
    this.db = db; const m = db.meta; this.names = m.points; this.P = this.names.length; this.F = db.F; this.fps = m.fps;
    this.ix = Object.fromEntries(this.names.map((n, i) => [n, i]));
    this.swap = this.names.map((n) => this.names.indexOf(n.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right')));
    this.paws = DOG_PAWS.map((n) => this.ix[n]);
    this.clipOf = new Int32Array(this.F); this.clipEnd = new Int32Array(this.F);
    m.clips.forEach(([s, n], c) => { for (let f = s; f < s + n; f++) { this.clipOf[f] = c; this.clipEnd[f] = s + n - 1; } });
    this.feat = new Float32Array(this.F * 2 * DOG_D); this.ok = new Uint8Array(this.F);
    this.buildFeatures();
    this.buildFutMax();
    this.buildBlocks();
    // a quiet standing frame to start from: the slowest frame of the longest still stretch
    let best = 0, bv = Infinity;
    for (let f = 0; f < this.F; f++) { if (!this.ok[f]) continue; const v = this.futMax[f]; if (v < bv) { bv = v; best = f; } }
    this.standFrame = best;
  }
  // body-frame pose of frame f (dog metres), mirrored left-right if mir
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
  // paws on the ground: front left, front right, hind left, hind right
  contacts(f, mir) { const c = this.db.contact, o = f * 4; return mir ? [c[o + 1], c[o], c[o + 3], c[o + 2]] : [c[o], c[o + 1], c[o + 2], c[o + 3]]; }
  // the top speed each frame's recording reaches over the next 1.5 s (m/s, smoothed over 1/6 s): a walk must not be
  // matched to the first strides of a gallop (they fit a standstill or a walk well)
  buildFutMax() {
    this.futMax = new Float32Array(this.F);
    for (const [s0, n] of this.db.meta.clips) {
      const sp = new Float32Array(n);
      for (let i = 0; i < n; i++) { const [dx, dz] = this.rootDelta(s0 + i, 0); sp[i] = Math.hypot(dx, dz) * this.fps; }
      const sm = new Float32Array(n); for (let i = 0; i < n; i++) { let a = 0, k = 0; for (let j = Math.max(0, i - 5); j <= Math.min(n - 1, i + 5); j++) { a += sp[j]; k++; } sm[i] = a / k; }
      for (let i = 0; i < n; i++) { let mx = 0; for (let j = i; j <= Math.min(n - 1, i + 90); j++) mx = Math.max(mx, sm[j]); this.futMax[s0 + i] = mx; }
    }
  }
  buildFeatures() {
    const P = this.P, F = this.F, fps = this.fps, raw = new Float32Array(F * DOG_D), L = new Float32Array(P * 3), ok = this.ok;
    const rx = new Float32Array(F), rz = new Float32Array(F), ry = new Float32Array(F);
    for (const [s, n] of this.db.meta.clips) {
      let x = 0, z = 0, y = 0;
      for (let f = s; f < s + n; f++) {
        rx[f] = x; rz[f] = z; ry[f] = y; const [dx, dz, dy] = this.rootDelta(f, 0), c = Math.cos(y), si = Math.sin(y);
        x += c * dx + si * dz; z += -si * dx + c * dz; y += dy;
      }
    }
    const world = (f, j, out) => { this.pose(f, 0, L); const c = Math.cos(ry[f]), s = Math.sin(ry[f]), x = L[j * 3], z = L[j * 3 + 2];
      out[0] = rx[f] + c * x + s * z; out[1] = L[j * 3 + 1]; out[2] = rz[f] - s * x + c * z; return out; };
    const a = [0, 0, 0], b = [0, 0, 0], H = HORIZON[HORIZON.length - 1];
    for (let f = 0; f < F; f++) {
      const s0 = f === 0 || this.clipOf[f - 1] !== this.clipOf[f] ? f : f - 1, s1 = f === F - 1 || this.clipOf[f + 1] !== this.clipOf[f] ? f : f + 1;
      ok[f] = this.clipEnd[f] - f >= H ? 1 : 0;
      const c = Math.cos(ry[f]), s = Math.sin(ry[f]), toBody = (wx, wz) => [c * wx - s * wz, s * wx + c * wz];
      let q = f * DOG_D;
      this.pose(f, 0, L);
      for (const j of this.paws) { raw[q++] = L[j * 3]; raw[q++] = L[j * 3 + 1]; raw[q++] = L[j * 3 + 2]; }
      for (const j of [...this.paws, this.ix.Hips]) {
        world(s1, j, a); world(s0, j, b); const kk = fps / Math.max(1, s1 - s0), [vx, vz] = toBody((a[0] - b[0]) * kk, (a[2] - b[2]) * kk);
        raw[q++] = vx; raw[q++] = (a[1] - b[1]) * kk; raw[q++] = vz;
      }
      for (const h of HORIZON) { const g = Math.min(f + h, this.clipEnd[f]), [px, pz] = toBody(rx[g] - rx[f], rz[g] - rz[f]); raw[q++] = px; raw[q++] = pz; }
      for (const h of HORIZON) { const g = Math.min(f + h, this.clipEnd[f]), d = ry[g] - ry[f]; raw[q++] = Math.sin(d); raw[q++] = Math.cos(d); }
    }
    // normalise each group by its own spread (over usable frames), then weight it
    this.mean = new Float32Array(DOG_D); this.scale = new Float32Array(DOG_D);
    let n = 0; for (let f = 0; f < F; f++) if (ok[f]) { n++; for (let d = 0; d < DOG_D; d++) this.mean[d] += raw[f * DOG_D + d]; }
    for (let d = 0; d < DOG_D; d++) this.mean[d] /= n;
    // (x components are mirrored: their mean is taken as 0 so a frame and its mirror normalise alike)
    for (const d of DOG_MIRROR_X) this.mean[d] = 0;
    let d0 = 0;
    for (const [, size, w] of GROUPS) {
      let v = 0; for (let f = 0; f < F; f++) if (ok[f]) for (let d = d0; d < d0 + size; d++) v += (raw[f * DOG_D + d] - this.mean[d]) ** 2;
      const sd = Math.sqrt(v / (n * size)) || 1; for (let d = d0; d < d0 + size; d++) this.scale[d] = w / sd; d0 += size;
    }
    const tmp = new Float32Array(DOG_D), m2 = new Float32Array(DOG_D);
    for (let f = 0; f < F; f++) for (let mir = 0; mir < 2; mir++) {
      for (let d = 0; d < DOG_D; d++) tmp[d] = raw[f * DOG_D + d];
      const src = mir ? mirrorFeatures(tmp, m2) : tmp, o = (f * 2 + mir) * DOG_D;
      for (let d = 0; d < DOG_D; d++) this.feat[o + d] = (src[d] - this.mean[d]) * this.scale[d];
    }
  }
  // search acceleration: per block of BLOCK frames (each mirror apart), the box bounding its features; a block whose box
  // is already farther from the query than the best match so far is skipped whole
  buildBlocks() {
    const D = DOG_D, nb = Math.ceil(this.F / BLOCK); this.nb = nb;
    this.bmin = new Float32Array(nb * 2 * D).fill(Infinity); this.bmax = new Float32Array(nb * 2 * D).fill(-Infinity);
    for (let f = 0; f < this.F; f++) {
      if (!this.ok[f]) continue;
      for (let mir = 0; mir < 2; mir++) {
        const b = ((f / BLOCK | 0) * 2 + mir) * D, o = (f * 2 + mir) * D;
        for (let d = 0; d < D; d++) { const v = this.feat[o + d]; if (v < this.bmin[b + d]) this.bmin[b + d] = v; if (v > this.bmax[b + d]) this.bmax[b + d] = v; }
      }
    }
  }
  costOf(q, f, mir) {
    const o = (f * 2 + mir) * DOG_D; let c = 0;
    for (let d = 0; d < DOG_D; d++) { const t = this.feat[o + d] - (q[d] - this.mean[d]) * this.scale[d]; c += t * t; }
    return c;
  }
  // best entry for a query (unnormalised features): [frame, mirrored, cost]. ban: [frame, mirrored] playing now (the
  // frames just behind and ahead of it in its own recording are not candidates: jumping back a few frames again and
  // again loops a recording on the spot); maxFut: only frames whose recording stays below this speed for 1.5 s
  search(q, ban = null, maxFut = Infinity) {
    const D = DOG_D, qn = this.qn || (this.qn = new Float32Array(D)), feat = this.feat, ok = this.ok, fm = this.futMax, bmin = this.bmin, bmax = this.bmax;
    for (let d = 0; d < D; d++) qn[d] = (q[d] - this.mean[d]) * this.scale[d];
    let best = -1, bc = Infinity, lo = -1, hi = -1, bm = -1;
    if (ban) { const c = this.db.meta.clips[this.clipOf[ban[0]]]; lo = Math.max(c[0], ban[0] - 45); hi = Math.min(c[0] + c[1] - 1, ban[0] + 15); bm = ban[1]; }
    // (every other frame: neighbouring frames at 60 Hz differ by little; the frame playing on is compared by the caller)
    for (let blk = 0; blk < this.nb; blk++) for (let mir = 0; mir < 2; mir++) {
      const b = (blk * 2 + mir) * D; let lb = 0;
      for (let d = 0; d < D && lb < bc; d++) { const v = qn[d], t = v < bmin[b + d] ? bmin[b + d] - v : v > bmax[b + d] ? v - bmax[b + d] : 0; lb += t * t; }
      if (lb >= bc) continue;
      const f1 = Math.min(this.F, (blk + 1) * BLOCK);
      for (let f = blk * BLOCK; f < f1; f += 2) {
        if (!ok[f] || fm[f] > maxFut || (mir === bm && f >= lo && f <= hi)) continue;
        let c = 0; const o = (f * 2 + mir) * D;
        for (let d = 0; d < D && c < bc; d++) { const t = feat[o + d] - qn[d]; c += t * t; }
        if (c < bc) { bc = c; best = f * 2 + mir; }
      }
    }
    return [best >> 1, best & 1, bc];
  }
}

// feature indices whose sign flips in a mirror image (x components, sines of turns)
const DOG_MIRROR_X = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 31, 33, 35, 37];
function mirrorFeatures(src, dst) {
  dst.set(src);
  // swap left and right paws (front pair, hind pair) in positions and velocities
  for (const base of [0, 12]) for (const [a, b] of [[0, 3], [6, 9]]) for (let k = 0; k < 3; k++) { dst[base + a + k] = src[base + b + k]; dst[base + b + k] = src[base + a + k]; }
  for (const d of DOG_MIRROR_X) dst[d] = -dst[d];
  return dst;
}

// The query for the animal's current state: paws and hips from its pose and joint velocities (body frame, dog units),
// the wanted path from `path` ([{x, z, yaw}] at HORIZON frames, in the body frame)
export function dogQuery(pose, vel, ix, path, out) {
  let q = 0;
  for (const n of DOG_PAWS) { const j = ix[n]; out[q++] = pose[j * 3]; out[q++] = pose[j * 3 + 1]; out[q++] = pose[j * 3 + 2]; }
  for (const n of [...DOG_PAWS, 'Hips']) { const j = ix[n]; out[q++] = vel[j * 3]; out[q++] = vel[j * 3 + 1]; out[q++] = vel[j * 3 + 2]; }
  for (const p of path) { out[q++] = p.x; out[q++] = p.z; }
  for (const p of path) { out[q++] = Math.sin(p.yaw); out[q++] = Math.cos(p.yaw); }
  return out;
}
export const DOG_HORIZON = HORIZON;
