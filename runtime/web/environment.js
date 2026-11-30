// The demo's world light: a sky with sun, moon and stars, a day-night cycle (20 s a day by default) with real-time shadows
// from the sun by day and the moon by night, and quality levels from phones to desktops. "Phone friendly ray tracing"
// in practice: ground-truth ambient occlusion (GTAO, three.js's GTAOPass), the screen-space approximation of the soft
// contact shadows a ray tracer gives where things meet (paws on the floor, an arm against the body), plus soft,
// high-resolution shadow maps kept tight around the character.
//
//   const env = new MovyEnvironment(THREE, { renderer, scene, camera });
//   env.update(dt, focusX, focusZ);   // every frame: advances the day, aims the light and its shadow at the character
//   env.render();                     // instead of renderer.render(scene, camera)
//   env.setQuality('auto' | 'low' | 'medium' | 'high' | 'ultra'); env.paused = true; env.daylight  // 0 night .. 1 day
//
// Quality: low (phones start here) hard 1024 shadows, no occlusion, 1x pixels; medium (a phone's ceiling) soft 2048
// shadows, occlusion with 8 samples, up to 1.5x pixels; high (desktops by default) soft 2048 shadows over a tighter area,
// occlusion with 12 samples, up to 2x pixels; ultra soft 4096 shadows, 16 samples. 'auto' starts phones on low and
// desktops on high, steps up after 5 s at a full 60 fps (to medium on a phone) and down after 2 s under 50 fps.

import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const LEVELS = {
  low: { shadow: 1024, soft: false, extent: 8, ao: 0, ratio: 1 },
  medium: { shadow: 2048, soft: true, extent: 6, ao: 8, ratio: 1.5 },
  high: { shadow: 2048, soft: true, extent: 5, ao: 12, ratio: 2 },
  ultra: { shadow: 4096, soft: true, extent: 4, ao: 16, ratio: 2 },
};
export const QUALITY_LEVELS = ['low', 'medium', 'high', 'ultra'];

const SKY_VS = `varying vec3 vDir; void main() { vDir = normalize(position); vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position = p.xyww; }`;
const SKY_FS = `
uniform vec3 uZenith, uHorizon, uGround, uSunDir, uSunCol; uniform float uNight, uTime;
varying vec3 vDir;
float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
void main() {
  vec3 d = normalize(vDir); float h = d.y;
  vec3 col = h > 0.0 ? mix(uHorizon, uZenith, pow(h, 0.55)) : mix(uHorizon, uGround, min(1.0, -h * 6.0));
  float sd = dot(d, uSunDir), md = dot(d, -uSunDir);
  // the sun: a disc and its glow (redder low down); the moon opposite it at night
  col += uSunCol * (smoothstep(0.9993, 0.9997, sd) * 6.0 + pow(max(sd, 0.0), 220.0) * 1.2 + pow(max(sd, 0.0), 8.0) * 0.18) * step(-0.05, uSunDir.y);
  col += vec3(0.75, 0.8, 0.95) * smoothstep(0.9994, 0.9997, md) * uNight * 1.4 + vec3(0.3, 0.35, 0.5) * pow(max(md, 0.0), 300.0) * uNight;
  // stars: a sparse hash over the sky's directions, twinkling, fading in at night and toward the zenith
  vec3 q = floor(d * 420.0); float s = hash(q);
  if (s > 0.9975 && h > 0.0) col += vec3(0.9, 0.92, 1.0) * (s - 0.9975) / 0.0025 * uNight * smoothstep(0.0, 0.25, h) * (0.65 + 0.35 * sin(uTime * 3.0 + s * 900.0));
  gl_FragColor = vec4(col, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const C = (T, hex) => new T.Color(hex);
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export class MovyEnvironment {
  constructor(THREE, { renderer, scene, camera, period = 20, quality = 'auto', startPhase = 0.3 }) {
    const T = THREE; this.T = T; this.renderer = renderer; this.scene = scene; this.camera = camera;
    this.period = period; this.phase = startPhase; this.paused = false; this.daylight = 1; this.time = 0;
    renderer.shadowMap.enabled = true;
    // lights: one shadow-casting directional light (the sun by day, the moon by night, swapped while both are faint at
    // the horizon), a sky / ground hemisphere fill
    this.light = new T.DirectionalLight('#fff4e5', 2.4); this.light.castShadow = true; this.light.shadow.normalBias = 0.02; this.light.shadow.bias = -0.0002;
    this.hemi = new T.HemisphereLight('#f4f7fb', '#7c705f', 1.6);
    scene.add(this.light, this.light.target, this.hemi);
    // the sky dome (drawn at the far plane, follows the camera)
    this.skyU = { uZenith: { value: C(T, '#6e9ddb') }, uHorizon: { value: C(T, '#dde4ec') }, uGround: { value: C(T, '#8a8070') }, uSunDir: { value: new T.Vector3(0, 1, 0) }, uSunCol: { value: C(T, '#fff4e5') }, uNight: { value: 0 }, uTime: { value: 0 } };
    this.sky = new T.Mesh(new T.SphereGeometry(100, 32, 16), new T.ShaderMaterial({ uniforms: this.skyU, vertexShader: SKY_VS, fragmentShader: SKY_FS, side: T.BackSide, depthWrite: false, fog: false }));
    this.sky.frustumCulled = false; this.sky.renderOrder = -1; scene.add(this.sky); scene.background = null;
    if (!scene.fog) scene.fog = new T.Fog('#dde4ec', 25, 70);
    // colours over the day (sun elevation): day, sunset, night
    this.col = { zD: C(T, '#6e9ddb'), hD: C(T, '#d6e0ea'), zS: C(T, '#4b5c96'), hS: C(T, '#f0a868'), zN: C(T, '#03060f'), hN: C(T, '#0e1630'),
      sunLow: C(T, '#ff9447'), sunHigh: C(T, '#fff4e5'), moon: C(T, '#a9bcff'), skyD: C(T, '#f4f7fb'), skyN: C(T, '#334066'), gD: C(T, '#7c705f'), gN: C(T, '#1a1a22') };
    this.tmpC = [new T.Color(), new T.Color(), new T.Color()];
    this.composer = null; this.fps = { t: 0, n: 0, low: 0 };
    this.setQuality(quality);
  }
  // 'auto' | 'low' | 'medium' | 'high' | 'ultra'
  setQuality(q) {
    this.auto = q === 'auto';
    const phone = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
    // (auto: phones start on low and earn their way up - a smooth 60 fps matters more than ambient occlusion; desktops
    // start on high; neither goes above its ceiling on its own)
    this.ceiling = phone ? 'medium' : 'high';
    this.level = this.auto ? (phone ? 'low' : 'high') : q; this.apply();
  }
  apply() {
    const T = this.T, L = LEVELS[this.level], r = this.renderer, max = r.capabilities.maxTextureSize || 4096;
    r.setPixelRatio(Math.min(L.ratio, globalThis.devicePixelRatio || 1));
    r.shadowMap.type = L.soft ? T.PCFSoftShadowMap : T.PCFShadowMap; r.shadowMap.needsUpdate = true;
    const sz = Math.min(L.shadow, max), sh = this.light.shadow;
    if (sh.mapSize.x !== sz) { sh.mapSize.set(sz, sz); if (sh.map) { sh.map.dispose(); sh.map = null; } }
    Object.assign(sh.camera, { left: -L.extent, right: L.extent, top: L.extent, bottom: -L.extent, near: 0.5, far: 60 }); sh.camera.updateProjectionMatrix();
    sh.radius = L.soft ? 3 : 1;
    // ambient occlusion
    const w = innerWidth, h = innerHeight;
    if (L.ao) {
      if (!this.composer) {
        this.composer = new EffectComposer(r); this.composer.addPass(new RenderPass(this.scene, this.camera));
        this.gtao = new GTAOPass(this.scene, this.camera, w, h); this.gtao.output = GTAOPass.OUTPUT.Default; this.composer.addPass(this.gtao);
        this.composer.addPass(new OutputPass());
      }
      this.gtao.updateGtaoMaterial({ radius: 0.18, distanceExponent: 2, thickness: 0.6, scale: 1.0, samples: L.ao, distanceFallOff: 0.4, screenSpaceRadius: false });
      this.gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: L.ao });
      this.gtao.blendIntensity = 1.0;
      this.composer.setPixelRatio(r.getPixelRatio()); this.composer.setSize(w, h);
    }
    this.useAO = !!L.ao;
  }
  resize(w, h) { this.renderer.setSize(w, h); if (this.composer) { this.composer.setPixelRatio(this.renderer.getPixelRatio()); this.composer.setSize(w, h); } }
  render() { if (this.useAO && this.composer) this.composer.render(); else this.renderer.render(this.scene, this.camera); }
  // the sun's direction for a phase of the day (0 sunrise, 0.25 noon, 0.5 sunset, 0.75 midnight): a tilted arc
  sunDir(phase, out) { const a = phase * 2 * Math.PI; return out.set(Math.cos(a) * 0.82, Math.sin(a), Math.cos(a) * 0.35 + 0.45).normalize(); }
  update(dt, fx = 0, fz = 0) {
    const T = this.T, c = this.col, [c1, c2] = this.tmpC;
    this.time += dt; if (!this.paused) this.phase = (this.phase + dt / this.period) % 1;
    const sun = this.sunDir(this.phase, this.skyU.uSunDir.value), e = sun.y;
    const day = smooth(-0.1, 0.15, e), dusk = 1 - smooth(0.0, 0.35, Math.abs(e)), night = 1 - smooth(-0.2, 0.02, e);
    this.daylight = day;
    // sky and fog
    const z = c1.copy(c.zN).lerp(c.zD, day).lerp(c.zS, dusk * 0.6), hz = c2.copy(c.hN).lerp(c.hD, day).lerp(c.hS, dusk * 0.75);
    this.skyU.uZenith.value.copy(z); this.skyU.uHorizon.value.copy(hz); this.skyU.uGround.value.copy(hz).multiplyScalar(0.55);
    this.skyU.uNight.value = night; this.skyU.uTime.value = this.time;
    this.skyU.uSunCol.value.copy(c.sunLow).lerp(c.sunHigh, smooth(0.05, 0.5, e));
    if (this.scene.fog) this.scene.fog.color.copy(hz);
    // the light: the sun above the horizon, else the moon (opposite it); each fades out toward the horizon, so the swap
    // happens while both are faint
    const useSun = e > -0.04, dir = useSun ? sun.clone() : sun.clone().negate();
    const sunI = 2.6 * smooth(-0.02, 0.2, e), moonI = 0.45 * smooth(-0.02, 0.25, -e);
    this.light.color.copy(useSun ? this.skyU.uSunCol.value : c.moon); this.light.intensity = useSun ? sunI : moonI;
    this.light.castShadow = this.light.intensity > 0.02;
    this.hemi.color.copy(c.skyN).lerp(c.skyD, day).lerp(c.hS, dusk * 0.25); this.hemi.groundColor.copy(c.gN).lerp(c.gD, day);
    this.hemi.intensity = 0.35 + 1.25 * day;
    this.renderer.toneMappingExposure = 1 + 0.45 * night;
    // aim at the character; the shadow camera snapped to whole shadow-map texels (no shimmer as it moves)
    const L = LEVELS[this.level], texel = (2 * L.extent) / this.light.shadow.mapSize.x;
    const up = Math.abs(dir.y) > 0.99 ? new T.Vector3(1, 0, 0) : new T.Vector3(0, 1, 0), rgt = new T.Vector3().crossVectors(up, dir).normalize(), u2 = new T.Vector3().crossVectors(dir, rgt);
    const f = new T.Vector3(fx, 0, fz), a = Math.round(f.dot(rgt) / texel) * texel, b = Math.round(f.dot(u2) / texel) * texel, d = f.dot(dir);
    const tgt = new T.Vector3().addScaledVector(rgt, a).addScaledVector(u2, b).addScaledVector(dir, d);
    this.light.target.position.copy(tgt); this.light.position.copy(tgt).addScaledVector(dir, 25);
    this.sky.position.copy(this.camera.position);
    // auto quality: a level down if the frame rate stays under ~50 fps for 2 s; a level up (to the device's ceiling) after
    // 5 s at 58 fps or more; never back up to a level it had to leave
    if (this.auto && dt > 0) {
      const F = this.fps; F.t += dt; F.n++;
      if (F.t >= 1) { const fps = F.n / F.t, i = QUALITY_LEVELS.indexOf(this.level); F.low = fps < 50 ? F.low + 1 : 0; F.high = fps >= 58 ? (F.high || 0) + 1 : 0; F.t = 0; F.n = 0;
        if (F.low >= 2 && i > 0) { this.cap = i - 1; this.level = QUALITY_LEVELS[i - 1]; this.apply(); F.low = 0; }
        else if (F.high >= 5 && i < Math.min(QUALITY_LEVELS.indexOf(this.ceiling), this.cap ?? 9)) { this.level = QUALITY_LEVELS[i + 1]; this.apply(); F.high = 0; } }
    }
  }
}
