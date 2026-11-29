// Ambient wind and footsteps for Movy, from real recordings (assets/sounds/, CC0 - see NOTICE), with Web Audio.
//
//   const sound = new MovySound();
//   sound.load(fetchBuffer);                 // (path) => ArrayBuffer; loads assets/sounds/*.m4a
//   addEventListener('pointerdown', () => sound.start(), { once: true });   // browsers only start audio from a tap / key
//   sound.update(dt, { contacts: [l, r], speed, run: 0..1, crouch: 0..1, soft: false });   // every frame
//   sound.setMuted(true);
//
// Footsteps on concrete: on each foot's landing (its contact rising past 0.5) one of five recorded hard-soled steps
// on stone, never the same twice in a row, each a little different in pitch (+-6%) and level; running a touch higher
// and louder, crouched softer and duller; animals (soft: paws) a low padded version of the same.
// Wind: two recorded wind loops layered out of step with each other, their levels wandering slowly, and a recorded gust
// (whoosh) swelling in every 6-14 s.

const STEP_FILES = [1, 2, 3, 4, 5].map((i) => `step_concrete_${i}.m4a`);
const WIND_FILES = ['wind_a.m4a', 'wind_b.m4a', 'wind_gust.m4a'];

export class MovySound {
  constructor() { this.ctx = null; this.muted = false; this.prev = []; this.raw = {}; this.buf = {}; this.lastStep = -1; this.nextGust = 5; this.gustT = 0; this.windT = 0; }
  // fetch the recordings (before or after start(); they are decoded once the audio context exists)
  async load(fetchBuffer, base = 'assets/sounds/') {
    // each recording as AAC (.m4a) and Ogg Vorbis (.ogg): whichever this browser decodes
    await Promise.all([...STEP_FILES, ...WIND_FILES].flatMap((f) => [f, f.replace('.m4a', '.ogg')]).map(async (f) => { try { this.raw[f] = await fetchBuffer(base + f); } catch { /* missing: silent */ } }));
    if (this.ctx) await this.decode();
  }
  async decode() {
    for (const f of [...STEP_FILES, ...WIND_FILES]) {
      if (this.buf[f]) continue;
      for (const v of [f, f.replace('.m4a', '.ogg')]) {
        const ab = this.raw[v]; if (!ab) continue;
        try { this.buf[f] = await this.ctx.decodeAudioData(ab.slice(0)); break; } catch { /* this format not supported here: try the other */ }
      }
    }
    this.loaded = Object.keys(this.buf).length;
    this.startWind();
  }
  start() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume(); return; }
    const AC = globalThis.AudioContext || globalThis.webkitAudioContext; if (!AC) return;
    const ctx = (this.ctx = new AC());
    this.master = ctx.createGain(); this.master.gain.value = this.muted ? 0 : 1; this.master.connect(ctx.destination);
    this.decode();
  }
  startWind() {
    if (this.windOn || !this.buf['wind_a.m4a']) return; this.windOn = true;
    const ctx = this.ctx, layer = (name, rate, offset) => {
      const b = this.buf[name]; if (!b) return null;
      const s = ctx.createBufferSource(); s.buffer = b; s.loop = true; s.playbackRate.value = rate;
      const g = ctx.createGain(); g.gain.value = 0; s.connect(g).connect(this.master); s.start(0, offset % b.duration); return g;
    };
    this.windA = layer('wind_a.m4a', 1.0, 0); this.windB = layer('wind_b.m4a', 0.93, 2.7); this.gust = layer('wind_gust.m4a', 1.0, 1.3);
  }
  setMuted(m) { this.muted = m; if (this.master) this.master.gain.setTargetAtTime(m ? 0 : 1, this.ctx.currentTime, 0.05); }
  // one footstep: level 0..1, run 0..1, crouch 0..1, soft: paws
  step(level, run = 0, crouch = 0, soft = false) {
    const ctx = this.ctx; if (!ctx || this.muted) return;
    const names = STEP_FILES.filter((f) => this.buf[f]); if (!names.length) return;
    let k = Math.floor(Math.random() * names.length); if (names.length > 1 && k === this.lastStep) k = (k + 1) % names.length; this.lastStep = k;
    const s = ctx.createBufferSource(); s.buffer = this.buf[names[k]];
    s.playbackRate.value = (0.94 + 0.12 * Math.random()) * (1 + 0.06 * run) * (soft ? 0.6 : 1);
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = soft ? 900 : 9000 - 5000 * crouch;
    const g = ctx.createGain(); g.gain.value = level * (0.85 + 0.3 * Math.random()) * (1 - 0.45 * crouch) * (soft ? 0.7 : 1) * 0.9;
    s.connect(f).connect(g).connect(this.master); s.start(ctx.currentTime + 0.003);
  }
  // every frame: feet contacts (0..1 each), ground speed (m/s), run / crouch shares, soft paws
  update(dt, { contacts = [], speed = 0, run = 0, crouch = 0, soft = false } = {}) {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    if (this.windA) {
      this.windT -= dt; this.nextGust -= dt; this.gustT = Math.max(0, this.gustT - dt);
      if (this.nextGust <= 0) { this.gustT = 2.5 + 2 * Math.random(); this.nextGust = 6 + 8 * Math.random(); }
      if (this.windT <= 0) {
        this.windT = 0.5 + 0.6 * Math.random();
        this.windA.gain.setTargetAtTime(0.22 + 0.12 * Math.random(), now, 0.9);
        if (this.windB) this.windB.gain.setTargetAtTime(0.12 + 0.12 * Math.random(), now, 1.1);
        if (this.gust) this.gust.gain.setTargetAtTime(this.gustT > 0 ? 0.25 + 0.15 * Math.random() : 0.02, now, 0.7);
      }
    }
    for (let i = 0; i < contacts.length; i++) {
      const c = contacts[i] ?? 0, p = this.prev[i] ?? c;
      if (p < 0.5 && c >= 0.5 && speed > 0.15) this.step(Math.min(1, 0.45 + speed * 0.15), run, crouch, soft);
      this.prev[i] = c;
    }
  }
}
