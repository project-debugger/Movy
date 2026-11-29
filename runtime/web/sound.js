// Ambient wind and footsteps, made in the browser with Web Audio (no sound files): ~2% of one core.
//
//   const sound = new MovySound();           // nothing plays until start() runs inside a tap / key press (browsers' rule)
//   addEventListener('pointerdown', () => sound.start(), { once: true });
//   sound.update(dt, { contacts: [l, r], speed, run: 0..1, crouch: 0..1, soft: false });   // every frame
//   sound.setMuted(true);
//
// Wind: looping noise through a band-pass whose centre and level wander slowly (a random walk retargeted every few
// tenths of a second) with now and then a gust (louder, brighter, ~2-4 s), plus a faint high whistle layer.
// Footsteps on concrete: on each foot's landing (its contact rising past 0.5), a short gritty scuff (high-passed
// noise, ~60 ms, brighter and louder running) over a low thump (a sine dropping in pitch, ~80 ms, the body's weight);
// each step slightly different in pitch and level, as real ones are. Crouched steps are softer and duller; soft
// (animal paws) drop the scuff for a padded thud.

export class MovySound {
  constructor() { this.ctx = null; this.muted = false; this.prev = []; this.t = 0; this.gust = 0; this.nextGust = 4; }
  start() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume(); return; }
    const AC = globalThis.AudioContext || globalThis.webkitAudioContext; if (!AC) return;
    const ctx = (this.ctx = new AC()), sr = ctx.sampleRate;
    this.master = ctx.createGain(); this.master.gain.value = this.muted ? 0 : 0.9; this.master.connect(ctx.destination);
    // a couple of seconds of white noise, shared by wind and steps
    const buf = ctx.createBuffer(1, sr * 2, sr), d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    this.noise = buf;
    // pink-ish noise for the wind (smoother than white)
    const pb = ctx.createBuffer(1, sr * 4, sr), p = pb.getChannelData(0); let b0 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < p.length; i++) { const w = Math.random() * 2 - 1; b0 = 0.997 * b0 + 0.03 * w; b1 = 0.985 * b1 + 0.06 * w; b2 = 0.95 * b2 + 0.12 * w; p[i] = (b0 + b1 + b2) * 0.6; }
    const src = ctx.createBufferSource(); src.buffer = pb; src.loop = true;
    this.windBP = ctx.createBiquadFilter(); this.windBP.type = 'bandpass'; this.windBP.frequency.value = 380; this.windBP.Q.value = 0.6;
    this.windLP = ctx.createBiquadFilter(); this.windLP.type = 'lowpass'; this.windLP.frequency.value = 1400;
    this.windG = ctx.createGain(); this.windG.gain.value = 0;
    src.connect(this.windBP).connect(this.windLP).connect(this.windG).connect(this.master); src.start();
    // the faint whistle of a gust through something
    const s2 = ctx.createBufferSource(); s2.buffer = pb; s2.loop = true; s2.playbackRate.value = 1.7;
    this.whBP = ctx.createBiquadFilter(); this.whBP.type = 'bandpass'; this.whBP.frequency.value = 1500; this.whBP.Q.value = 6;
    this.whG = ctx.createGain(); this.whG.gain.value = 0;
    s2.connect(this.whBP).connect(this.whG).connect(this.master); s2.start();
    this.windT = 0;
  }
  setMuted(m) { this.muted = m; if (this.master) this.master.gain.setTargetAtTime(m ? 0 : 0.9, this.ctx.currentTime, 0.05); }
  // a footstep: level 0..1, run 0..1 (sharper, louder), crouch 0..1 (softer), soft: paws (no scuff)
  step(level, run = 0, crouch = 0, soft = false) {
    const ctx = this.ctx; if (!ctx || this.muted) return;
    const t = ctx.currentTime + 0.005, v = level * (1 - 0.5 * crouch) * (0.85 + 0.3 * Math.random());
    if (!soft) {
      // scuff: grit of a sole on concrete
      const n = ctx.createBufferSource(); n.buffer = this.noise; n.playbackRate.value = 0.9 + 0.3 * Math.random();
      const hp = ctx.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 900 + 900 * run - 400 * crouch;
      const bp = ctx.createBiquadFilter(); bp.type = 'peaking'; bp.frequency.value = 3000 + 1500 * Math.random(); bp.gain.value = 6;
      const g = ctx.createGain(), dur = 0.05 + 0.03 * Math.random() + 0.04 * (1 - run);
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.35 * v, t + 0.004); g.gain.exponentialRampToValueAtTime(0.001, t + dur);
      n.connect(hp).connect(bp).connect(g).connect(this.master); n.start(t, Math.random() * 1.5, dur + 0.02);
    }
    // thump: the body's weight landing
    const o = ctx.createOscillator(), og = ctx.createGain(), f0 = (soft ? 70 : 95) * (0.9 + 0.2 * Math.random()) * (1 + 0.25 * run);
    o.type = 'sine'; o.frequency.setValueAtTime(f0, t); o.frequency.exponentialRampToValueAtTime(f0 * 0.55, t + 0.08);
    og.gain.setValueAtTime(0, t); og.gain.linearRampToValueAtTime((soft ? 0.45 : 0.3) * v, t + 0.006); og.gain.exponentialRampToValueAtTime(0.001, t + 0.1);
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = soft ? 220 : 380 - 150 * crouch;
    o.connect(lp).connect(og).connect(this.master); o.start(t); o.stop(t + 0.12);
  }
  // every frame: feet contacts (0..1 each), ground speed (m/s), run / crouch shares, soft paws
  update(dt, { contacts = [], speed = 0, run = 0, crouch = 0, soft = false } = {}) {
    if (!this.ctx) return;
    const ctx = this.ctx, now = ctx.currentTime;
    // wind: a slow random walk of colour and level, gusts every 6-14 s
    this.t += dt; this.windT -= dt;
    if (this.windT <= 0) {
      this.windT = 0.35 + 0.4 * Math.random();
      this.nextGust -= this.windT; if (this.nextGust <= 0) { this.gust = 2.5 + 2 * Math.random(); this.nextGust = 6 + 8 * Math.random(); }
      const g = this.gust > 0 ? 1 : 0, lvl = 0.05 + 0.03 * Math.random() + 0.07 * g, f = 260 + 220 * Math.random() + 380 * g;
      this.windG.gain.setTargetAtTime(lvl, now, 0.6); this.windBP.frequency.setTargetAtTime(f, now, 0.8);
      this.whG.gain.setTargetAtTime(g ? 0.006 + 0.008 * Math.random() : 0.0008, now, 0.9); this.whBP.frequency.setTargetAtTime(1200 + 900 * Math.random(), now, 1.2);
    }
    this.gust = Math.max(0, this.gust - dt);
    // steps: a foot landing (contact rising past 0.5) while moving
    for (let i = 0; i < contacts.length; i++) {
      const c = contacts[i] ?? 0, p = this.prev[i] ?? c;
      if (p < 0.5 && c >= 0.5 && speed > 0.15) this.step(Math.min(1, 0.35 + speed * 0.18), run, crouch, soft);
      this.prev[i] = c;
    }
  }
}
