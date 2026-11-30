// Realistic animal bodies: skinned glTF models (Creative Commons, from Sketchfab via the Objaverse mirror; credits in
// ANIMAL_MODELS and NOTICE) driven by the trained animal network (animalnet.js).
//
// Every driven bone is turned rigidly from its rest pose so that its piece of the body lines up with the network's
// joints, with the body's left axis fixing the twist. The spine and tail bend progressively between the network's
// pelvis and chest (and tail) frames, the neck and head keep the model's own shape, and a two-bone IK pass puts each
// wrist / ankle exactly where the network (after paw planting) put it. Limb lengths are measured on the model and fed
// back to the network's retargeting, so the network's paws and the model's paws coincide.
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const K = (s) => String(s).toLowerCase().replace(/[^a-z0-9]/g, '');
const DOG_HIP = 0.469, DOG_HIND = 0.448; // network rest: Hips height, hind leg chain (UpLeg..FootEnd)
const HIND_PLANT = 0.5; // planted hind feet half-flat (the heel lifts); lifted paws flex at most style.pawFlex (default 100 deg)
const TWIST_MAX = 12 * Math.PI / 180, HEAD_ROLL_MAX = 10 * Math.PI / 180;
// head and neck relative to the chest (degrees) and the smoothing time constant (s)
const HEAD_LIMIT = { yaw: 40, up: 30, down: 50, roll: 10 }, NECK_LIMIT = { yaw: 25, up: 25, down: 40, roll: 6 }, LOOK_SMOOTH = 0.08;

// rig: bone names as written in the GLB (matched case- and punctuation-insensitively)
//   root    bone that receives the world translation (topmost driven bone; may be the pelvis itself)
//   pelvis  network Hips; spine: pelvis->chest bones; neck: neck bones (first one = network Neck); head + nose tip
//   front.L/R: [scapula|null, upper arm, forearm, metacarpus|null] + tip (toe tip, one name or several averaged)
//   hind.L/R:  [thigh, shin, metatarsus|null] + tip; tail: base to tip
// carriage: 'model' keeps the species' own neck/head carriage (moved by the network's neck motion, at most carriageLimit degrees),
//   default is the dog's; headLift (degrees) raises the dog's neck and head for species that carry the head higher
//   (negative: lower, as a bear's, at or below its shoulder hump); skinSeparate: skin weighted to two legs at once is
//   moved onto the body (see separateLimbs; only where the model needs it: the cat)
// style: speed (gait speed factor), cadence (step-rate factor on top of size), maxGait 'run' (no gallop), bound (paired legs: hopping),
//   legReach (network legs longer than the model's: straighter legs), metaStiff (0-1: lower leg pulled toward the body's down axis),
//   gait 'rabbit' (legs and back from rabbitgait.js: hop-walk and half-bound), gaitSpeed ({ walk, run, sprint } speed factors),
//   pawFlex (degrees a lifted paw may curl, default 100), muscle / belly (strength of the muscle and belly-sway effects),
//   spineFlex (0-1: how much of the dog's back bend a stiffer-backed species keeps), scapula (0-1: shoulder-blade swing kept), tail ({ hz: [root, tip], damping, inertia }: follow-through),
//   track (paws' distance from the midline trotting and galloping, 1 = the dog's: foxes and wolves single-track, placing
//   their paws almost in one line under the body), hindPlant (0-1 how flat a planted hind foot lies: bears walk flat on
//   their soles, plantigrade; dogs and cats on their toes, the heel up),
//   soleStep (long-heeled hind paws: sole height tracked only through the flat stance), stepTurn (turn rate, rad/s, above which a
//   planted paw stuck behind takes a quick step: lower for slow, heavy turners; the dog and fox only in sharp pivots)
export const ANIMAL_MODELS = {
  dog: {
    name: 'Dog', file: 'dog.glb', hips: 0.40, muscleType: 'canid', style: { stepTurn: 1.5 },
    credit: { title: 'Animated Dog, Shiba Inu', author: 'quander', license: 'CC BY 4.0', url: 'https://sketchfab.com/3d-models/9abfce885a834399b2c3ccaed51cd474' },
    rig: {
      root: 'COG_jnt.5_03', pelvis: 'pelvis_jnt.6_04', spine: ['spine_1_jnt.35_033', 'spine_2_jnt.36_034', 'chest_jnt.37_035'],
      neck: ['neck_base_jnt.38_036', 'neck_mid_jnt.39_037'], head: 'head_jnt.40_038', nose: ['L_nostril_jnt.70_066', 'R_nostril_jnt.69_065'],
      front: { L: [['L_clavicle_jnt.104_0100', 'L_shoulder_jnt.105_0101', 'L_elbow_jnt.106_0102', 'L_wrist_jnt.107_0103'], 'LF_mid_jnt.112_0108'],
        R: [['R_clavicle_jnt.114_0110', 'R_shoulder_jnt.115_0111', 'R_elbow_jnt.116_0112', 'R_wrist_jnt.117_0113'], 'RF_mid_jnt.122_0119'] },
      hind: { L: [['L_hip_jnt.24_022', 'L_knee_jnt.25_023', 'L_ankle_jnt.26_024'], 'LB_mid_jnt.31_029'],
        R: [['R_hip_jnt.14_012', 'R_knee_jnt.15_013', 'R_ankle_jnt.16_014'], 'RB_mid_jnt.21_019'] },
      tail: ['tail_1_jnt.7_05', 'tail_2_jnt.8_06', 'tail_3_jnt.9_07', 'tail_4_jnt.10_08', 'tail_5_jnt.11_09', 'tail_6_jnt.12_010', 'tail_7_jnt.13_011'],
    },
  },
  wolf: {
    name: 'Wolf', file: 'wolf.glb', hips: 0.72, muscleType: 'canid', style: { track: 0.55, soleStep: true, stepTurn: 0.3, tail: { hz: [5, 2], damping: 0.45 } },
    credit: { title: 'Wolf', author: 'HiagoTadeu', license: 'CC BY 4.0', url: 'https://sketchfab.com/3d-models/9e7aceacef0f4486b605abdf1f62e4ac' },
    rig: {
      root: 'Root_01', pelvis: 'Spine_06_02', spine: ['Spine_05_03', 'Spine_04_04', 'Spine_03_05', 'Spine_02_06', 'Spine_01_07'],
      neck: ['Neck_08'], head: 'Head_09', nose: ['JawnUp_end_068'],
      front: { L: [[null, 'UperArmFront_L_022', 'LowerArmFront_L_023', 'WristFront_L_024'], 'Clawn_02_Front_L_end_080'],
        R: [[null, 'UperArmFront_R_031', 'LowerArmFront_R_032', 'WristFront_R_033'], 'Clawn_02_Front_R_end_076'] },
      hind: { L: [['UperArmBack_L_039', 'LowerArmBack_L_040', 'WristBack_L_041'], 'Clawn_02_Back_L_end_087'],
        R: [['UperArmBack_R_048', 'LowerArmBack_R_049', 'WristBack_R_050'], 'Clawn_02_Back_R_end_073'] },
      tail: ['Tail_01_056', 'Tail_02_057', 'Tail_03_058', 'Tail_04_059', 'Tail_05_060', 'Tail_06_061', 'Tail_07_062', 'Tail_08_063', 'Tail_09_064', 'Tail_10_065'],
    },
  },
  fox: {
    name: 'Fox', file: 'fox.glb', hips: 0.36, muscleType: 'canid', style: { cadence: 1.02, scapula: 0.6, track: 0.45, stepTurn: 1.5, tail: { hz: [5, 2], damping: 0.45 } },
    credit: { title: 'Fox', author: 'alexanders823', license: 'CC BY 4.0', url: 'https://sketchfab.com/3d-models/4e37c303f8a241aaa2511bd9f3019273' },
    rig: {
      root: 'Fox__01', pelvis: 'Fox_ Pelvis_02', spine: ['Fox_ Spine_011', 'Fox_ Spine1_012'],
      neck: ['Fox_ Neck_013', 'Fox_ Neck1_014', 'Fox_ Neck2_015'], head: 'Fox_ Head_016', nose: null,
      // (the fox has shoulder blades - Clavicle bones - left unmapped before: its front legs swung from a frozen shoulder)
      front: { L: [['Fox_ L Clavicle_018', 'Fox_ L UpperArm_00', 'Fox_ L Forearm_019', 'Fox_ L Hand_020'], 'Fox_ L Finger0_end_034'],
        R: [['Fox_ R Clavicle_022', 'Fox_ R UpperArm_023', 'Fox_ R Forearm_024', 'Fox_ R Hand_025'], 'Fox_ R Finger0_end_036'] },
      hind: { L: [['Fox_ L Thigh_03', 'Fox_ L Calf_04', 'Fox_ L HorseLink_05'], 'Fox_ L Foot_end_033'],
        R: [['Fox_ R Thigh_07', 'Fox_ R Calf_08', 'Fox_ R HorseLink_09'], 'Fox_ R Foot_end_035'] },
      tail: ['Fox_ Tail_027', 'Fox_ Tail1_028', 'Fox_ Tail2_029', 'Fox_ Tail3_030', 'Fox_ Tail4_031', 'Fox_ Tail5_032'],
    },
  },
  cat: {
    name: 'Cat', file: 'cat.glb', hips: 0.25, muscleType: 'felid', style: { cadence: 0.91, track: 0.65, stepTurn: 0.5, skinSeparate: true },
    credit: { title: 'Cat - Walking', author: 'pamoan10', license: 'CC BY-NC 4.0', url: 'https://sketchfab.com/3d-models/827aa2c7951747599629700703050673' },
    rig: {
      root: 'CATRigHub001_01', pelvis: 'CATRigHub001_01', spine: ['CATRigSpine1_010', 'CATRigSpine7_011', 'CATRigSpine8_012', 'CATRigSpine4_013', 'CATRigSpine5_014', 'CATRigHub002_015'],
      neck: ['CATRigSpine6_016', 'CATRigSpine2_017', 'CATRigSpine3_018'], head: 'CATRigHub003_019', nose: null,
      front: { L: [[null, 'CATRigLArm1_021', 'CATRigLArm2_00', 'CATRigLArmPalm_022'], 'CATRigLPalmBone001_023'],
        R: [[null, 'CATRigRArm1_025', 'CATRigRArm2_026', 'CATRigRArmPalm_027'], 'CATRigRPalmBone001_028'] },
      hind: { L: [['CATRigLLeg1_02', 'CATRigLLeg2_03', 'CATRigLLegAnkle_04'], 'CATRigLAnkleBone001_05'],
        R: [['CATRigRLeg1_06', 'CATRigRLeg2_07', 'CATRigRLegAnkle_08'], 'CATRigRAnkleBone001_09'] },
      tail: ['CATRigTail1_029', 'CATRigTail2_030', 'CATRigTail3_031', 'CATRigTail4_032', 'CATRigTail5_033'],
    },
  },
  bear: {
    name: 'Brown bear', file: 'bear.glb', hips: 0.95, muscleType: 'ursid', headLift: -18, style: { speed: 0.85, cadence: 0.92, legReach: 1.05, spineFlex: 0.35, scapula: 0.6, pawFlex: 40, muscle: 0.7, belly: 1.4, hindPlant: 1, track: 1.1, soleStep: true, stepTurn: 0.25, skinSeparate: true },
    credit: { title: 'Bear', author: 'Nyilonelycompany', license: 'CC BY 4.0', url: 'https://sketchfab.com/3d-models/ce0d5eb86cf5459bb6bd20244cb44b27' },
    rig: {
      root: 'spine.004_02', pelvis: 'spine.004_02', spine: ['spine.005_04', 'spine.006_05', 'spine.007_06', 'spine.008_07'],
      neck: ['spine.009_08', 'spine.010_09'], head: 'spine.011_010', nose: ['nose.003_015'],
      front: { L: [['shoulder.L_0101', 'front_thigh.L_0102', 'front_shin.L_0103', 'front_foot.L_0104'], 'f_middle.03.L_end_0212'],
        R: [['shoulder.R_0123', 'front_thigh.R_0124', 'front_shin.R_0125', 'front_foot.R_0126'], 'f_middle.03.R_end_0216'] },
      hind: { L: [['thigh.L_0148', 'shin.L_0149', 'foot.L_0150'], 'r_middle.03.L_end_0223'], R: [['thigh.R_0168', 'shin.R_0169', 'foot.R_0170'], 'r_middle.03.R_end_0227'] },
      tail: ['spine.003_03'],
    },
  },
  rabbit: {
    name: 'Rabbit', file: 'rabbit.glb', hips: 0.17, muscleType: 'leporid', style: { muscle: 0.5, gait: 'rabbit', cadence: 1.15, gaitSpeed: { walk: 0.45, sprint: 1.25 } },
    credit: { title: 'Rabbit Rigged', author: 'FourthGreen', license: 'CC BY 4.0', url: 'https://sketchfab.com/3d-models/e7213589744d436b9d96e2dbb31198a5' },
    rig: {
      root: 'Root_M_02', pelvis: 'Root_M_02', spine: ['Spine1_M_011', 'Spine2_M_012', 'Chest_M_013'],
      neck: ['Neck_M_019'], head: 'Head_M_020', nose: ['NoseEnd_M_022'],
      front: { L: [['frontRump_L_032', 'frontHip_L_033', 'frontKnee_L_034', 'frontAnkle_L_035'], 'frontToes_L_036'],
        R: [['frontRump_R_014', 'frontHip_R_015', 'frontKnee_R_00', 'frontAnkle_R_016'], 'frontToes_R_017'] },
      hind: { L: [['backHip_L_038', 'backKnee_L_039', 'backAnkle_L_040'], 'backToes1_L_042'], R: [['backHip_R_03', 'backKnee_R_04', 'backAnkle_R_05'], 'backToes1_R_07'] },
      tail: ['Tail0_M_08', 'Tail1_M_09', 'Tail2_M_010'],
    },
  },
};

export async function loadAnimalModel(THREE, key, fetchBuffer) {
  const cfg = ANIMAL_MODELS[key];
  if (!cfg) return null;
  const buf = await fetchBuffer(`assets/models/${cfg.file}`);
  const gltf = await new GLTFLoader().parseAsync(buf, '');
  // fur and skin are not metal: a material marked fully metallic with no metalness map (the cat's) reflects only its
  // surroundings, and with none here it rendered as a flat black silhouette
  gltf.scene.traverse((o) => { for (const m of o.isMesh ? [].concat(o.material) : []) if (m.metalness > 0.3 && !m.metalnessMap) m.metalness = 0; });
  return new AnimalModel(THREE, gltf, cfg);
}

// Put the skeleton in its bind pose: the pose the skin was made in, where the mesh is undeformed. The node pose stored
// in a file is whatever frame the author exported (a lying fox, a galloping horse, mid-stride cats); rest directions,
// twists and toe angles measured on it were wrong, which bent paws sideways and twisted the skin. Each joint's bind
// rotation relative to its parent joint comes from the inverse bind matrices (IBM_parent * IBM_joint^-1), which does
// not depend on the files' unit and axis conventions; joint offsets keep their stored lengths. Returns the number of
// joints changed.
export function toBindPose(T, root, only = null) {
  root.updateMatrixWorld(true);
  const ibm = new Map();
  root.traverse((o) => { if (o.isSkinnedMesh) o.skeleton.bones.forEach((b, i) => { if (!ibm.has(b)) ibm.set(b, o.skeleton.boneInverses[i]); }); });
  const depth = (o) => { let d = 0; for (let p = o.parent; p; p = p.parent) d++; return d; };
  const p = new T.Vector3(), q = new T.Quaternion(), s = new T.Vector3(); let n = 0;
  for (const b of [...ibm.keys()].sort((x, y) => depth(x) - depth(y))) {
    if (!ibm.has(b.parent) || (only && !only.has(b))) continue; // top joint keeps its placement; unlisted bones their authored pose
    ibm.get(b.parent).clone().multiply(ibm.get(b).clone().invert()).decompose(p, q, s);
    if (b.quaternion.angleTo(q) > 1e-4) n++;
    b.quaternion.copy(q);
  }
  root.updateMatrixWorld(true);
  return n;
}
// Rotate a model so its body stands upright and faces +Z: spine (pelvis -> neck) forward, legs (hip -> toe tip) down.
function standUpright(T, scene, group, pelvis, neck, legs) {
  group.updateMatrixWorld(true);
  const P = (o) => o.getWorldPosition(new T.Vector3());
  const down = legs.reduce((acc, [a, tip]) => acc.add(P(tip).sub(P(a)).normalize()), new T.Vector3()).normalize();
  const fwd = P(neck).sub(P(pelvis)); fwd.addScaledVector(down, -fwd.dot(down)).normalize();
  const M = new T.Matrix4().makeBasis(new T.Vector3().crossVectors(down.clone().negate(), fwd), down.clone().negate(), fwd);
  const R = new T.Quaternion().setFromRotationMatrix(M).invert();
  scene.quaternion.premultiply(R); scene.position.applyQuaternion(R); group.updateMatrixWorld(true);
}

// Muscles, breathing and soft tissue for the skinned animals. Every skin vertex gets two numbers at load time, from the
// model's own bones in its rest pose: where it sits on its leg segment's muscle belly (0 at the joints and down the
// paws and hooves, 1 over the belly of the thigh, upper arm, shoulder, calf and forearm muscles) and how far it hangs
// below the spine (the belly's underside). Per frame each leg's muscles tense with the weight on that leg, how bent its
// joints are and the effort of the gait, eased over ~0.1 s (they do not pulse with each step); the chest breathes
// (faster and deeper when running) and the belly sways under its own weight on a damped spring driven by the body's
// vertical bounce. Displacement is along the surface normal, in the vertex shader, before skinning.
// style.muscle and style.belly scale the two effects per species.
const bell = (t, c, w) => { const x = (t - c) / w; return x <= -1 || x >= 1 ? 0 : (1 - x * x) * (1 - x * x); };
// Muscle groups, as in a real quadruped's legs: each leg segment's muscles are split into the group in front of the bone
// (cranial: the flexors and protractors that swing the leg forward - brachiocephalicus over the shoulder, biceps,
// quadriceps, the shin's tibialis) and the group behind it (caudal: the extensors that carry the weight and push off -
// triceps, the hamstrings and gluteals, the calf's gastrocnemius and the forearm's flexors). The caudal group tenses
// through the stance (most at push-off, the joints bent under load), the cranial group as the leg swings forward, so
// muscles roll from back to front with every stride instead of the whole limb swelling at once.
// Per species (relative strength, as anatomy has it): fShoulder / fUpper / fLower, hUpper / hLower: [cranial, caudal];
// ridge: the shoulder blades' top edges rising above the back under load (cats walk with them showing); hump: the
// muscle mass over the shoulders that a bear's front legs dig with
const MUSCLE_TYPES = {
  // canids: lean runners: triceps and hamstrings well defined, long tendons below (the lower legs barely swell)
  canid: { fShoulder: [0.8, 0.6], fUpper: [0.6, 1.0], fLower: [0.35, 0.45], hUpper: [0.8, 1.0], hLower: [0.3, 0.8], ridge: 0.2, hump: 0 },
  // cats: supple, a powerful hind push (hamstrings and calf) and shoulder blades that ride up with each step
  felid: { fShoulder: [0.7, 0.5], fUpper: [0.55, 0.8], fLower: [0.45, 0.55], hUpper: [0.75, 1.1], hLower: [0.35, 1.0], ridge: 1.0, hump: 0 },
  // bears: digging forelimbs: a heavy shoulder hump and forearms, under a thick fat layer (muscles soften: style.muscle)
  ursid: { fShoulder: [1.0, 0.9], fUpper: [0.7, 1.0], fLower: [0.7, 0.7], hUpper: [0.7, 0.9], hLower: [0.3, 0.6], ridge: 0, hump: 1.0 },
  // rabbits: everything in the hind legs (thighs and calves that throw the body forward); slight front legs
  leporid: { fShoulder: [0.4, 0.3], fUpper: [0.35, 0.4], fLower: [0.25, 0.3], hUpper: [1.0, 1.3], hLower: [0.4, 1.2], ridge: 0, hump: 0 },
};
class AnimalBodyFX {
  constructor(T, scene, model) {
    this.T = T; this.m = model; this.enabled = !globalThis.MOVY_NO_FX; this.phase = 0; this.effort = 0; this.jig = 0; this.jigV = 0; this.prevY = null; this.prevVy = 0;
    this.tension = new Map(); this.kM = model.cfg.style?.muscle ?? 1; this.kB = model.cfg.style?.belly ?? 1;
    this.mt = MUSCLE_TYPES[model.cfg.muscleType] || MUSCLE_TYPES.canid; this.swingT = new Map(); this.prevTip = new Map();
    const cat = new Map(), put = (o, c) => { if (o && !cat.has(o)) cat.set(o, c); };
    const P = (o) => model.restP.get(o), seg = new Map(); // limb bone -> [rest start, rest end]
    // the body's forward axis at rest (hips toward shoulders), to tell a muscle in front of a bone from one behind it
    const fwd0 = new T.Vector3().subVectors(P(model.front.L.bones.find(Boolean)), P(model.hind.L.bones[0])).setY(0).normalize();
    this.fwd0 = fwd0; const up0 = new T.Vector3(0, 1, 0);
    for (const l of [model.front.L, model.front.R]) {
      const b = l.bones, pts = [...b.map((o) => o && P(o)), l.tip0];
      const next = (k) => { for (let j = k + 1; j < pts.length; j++) if (pts[j]) return pts[j]; return l.tip0; };
      put(b[0], 'shoulder'); put(b[1], 'upper'); put(b[2], 'lower');
      [0, 1, 2].forEach((k) => b[k] && seg.set(b[k], [P(b[k]), next(k)]));
    }
    for (const l of [model.hind.L, model.hind.R]) {
      const b = l.bones, pts = [...b.map((o) => o && P(o)), l.tip0];
      const next = (k) => { for (let j = k + 1; j < pts.length; j++) if (pts[j]) return pts[j]; return l.tip0; };
      put(b[0], 'upper'); put(b[1], 'lower'); [0, 1].forEach((k) => b[k] && seg.set(b[k], [P(b[k]), next(k)]));
    }
    model.spine.forEach((o, i) => put(o, model.spineU[i] > 0.5 ? 'chest' : 'belly'));
    put(model.neck[0], 'chest'); put(model.pelvis, 'belly');
    this.cat = cat; this.limbs = [['front', 'L', 0], ['front', 'R', 1], ['hind', 'L', 2], ['hind', 'R', 3]];
    // muscle belly position along each kind of segment: [centre, half width] as fractions of the segment
    const belly = { shoulder: [0.45, 0.55], upper: [0.38, 0.45], lower: [0.22, 0.32] };
    this.meshes = [];
    const v = new T.Vector3(), h = model.hips;
    scene.traverse((o) => {
      if (!o.isSkinnedMesh || !o.material) return;
      // a bone belongs to the nearest driven bone at or above it; only categorised driven bones (legs, chest, belly) move
      const drivenSet = new Set(model.driven), bones = o.skeleton.bones;
      const owner = bones.map((b) => { for (let x = b; x; x = x.parent) if (drivenSet.has(x)) return cat.has(x) ? x : null; return null; });
      // per vertex: muscle-belly weight (x) and belly underside weight (y), from its strongest bone's owner
      const g = o.geometry, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, n = g.attributes.position.count, attr = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        let best = 0, bw = -1; for (let k = 0; k < 4; k++) { const w = sw.getComponent(i, k); if (w > bw) { bw = w; best = si.getComponent(i, k); } }
        const ow = owner[best]; if (!ow) continue;
        const c = cat.get(ow); o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld);
        if (c === 'chest' || c === 'belly') {
          attr[i * 3] = c === 'chest' ? 1 : 0.6;
          attr[i * 3 + 1] = Math.max(0, Math.min(1, (P(ow).y - v.y) / (0.35 * h))); // the lower it hangs, the more it sways
        } else {
          const [a0, a1] = seg.get(ow), dx = a1.x - a0.x, dy = a1.y - a0.y, dz = a1.z - a0.z, L2 = dx * dx + dy * dy + dz * dz || 1;
          const t = ((v.x - a0.x) * dx + (v.y - a0.y) * dy + (v.z - a0.z) * dz) / L2, wb = bell(t, belly[c][0], belly[c][1]);
          // in front of the bone (cranial) or behind it (caudal): the offset from the bone's axis against the body's
          // forward made square to the bone; the flanks share both groups
          const ax = new T.Vector3(dx, dy, dz).normalize(), off = new T.Vector3(v.x - a0.x - dx * t, v.y - a0.y - dy * t, v.z - a0.z - dz * t);
          const fw = fwd0.clone().addScaledVector(ax, -fwd0.dot(ax)); if (fw.lengthSq() < 1e-6) fw.copy(up0); fw.normalize();
          const side = off.lengthSq() > 1e-12 ? off.normalize().dot(fw) : 0, cr = Math.max(0, Math.min(1, 0.5 + side)), ca = 1 - cr;
          // the shoulder's top edge (scapula ridge / bear hump): skin above the shoulder joint joins the caudal group
          const top = c === 'shoulder' ? Math.max(0, Math.min(1, (v.y - a0.y) / (0.12 * h))) : 0;
          attr[i * 3] = wb * cr; attr[i * 3 + 2] = Math.min(1, wb * ca + top * (this.mt.ridge + this.mt.hump) * 0.8);
        }
      }
      g.setAttribute('aMuscle', new T.BufferAttribute(attr, 3));
      const data = new Float32Array(bones.length * 4), tex = new T.DataTexture(data, bones.length, 1, T.RGBAFormat, T.FloatType);
      tex.needsUpdate = true;
      const pv = model.pelvis, bi = bones.indexOf(pv) >= 0 ? bones.indexOf(pv) : 0;
      const k = new T.Vector3().setFromMatrixScale(bones[bi].matrixWorld.clone().multiply(o.skeleton.boneInverses[bi]).multiply(o.bindMatrix)).x;
      // dual-quaternion skinning (as in current games): linear blending of bone matrices loses volume where a joint bends
      // or twists (shoulders and hips pinch, a twisted limb thins like a sweet wrapper); blending the bones as dual
      // quaternions keeps them round. Per bone: rotation quaternion, dual part, uniform scale (3 texels), refreshed from
      // the skeleton's bone matrices before each draw; a model whose bones scale unevenly keeps linear blending.
      const nb = bones.length, dqData = new Float32Array(nb * 12), dqTex = new T.DataTexture(dqData, nb * 3, 1, T.RGBAFormat, T.FloatType);
      const uni = { uMuscleTex: { value: tex }, uMuscleUnit: { value: 1 / Math.max(1e-9, k) }, uDQ: { value: dqTex }, uUseDQ: { value: globalThis.MOVY_NO_DQS ? 0 : 1 } };
      const mm = new T.Matrix4(), qq = new T.Quaternion(), c0 = new T.Vector3(), c1 = new T.Vector3(), c2 = new T.Vector3();
      o.onBeforeRender = () => {
        const bm = o.skeleton.boneMatrices; if (!bm) return; let uneven = 0;
        for (let b = 0; b < nb; b++) {
          const e = b * 16; c0.set(bm[e], bm[e + 1], bm[e + 2]); c1.set(bm[e + 4], bm[e + 5], bm[e + 6]); c2.set(bm[e + 8], bm[e + 9], bm[e + 10]);
          const sx = c0.length(), sy = c1.length(), sz = c2.length(), sc = (sx + sy + sz) / 3 || 1; uneven = Math.max(uneven, Math.abs(sx - sy) / sc, Math.abs(sx - sz) / sc);
          mm.set(c0.x / sc, c1.x / sc, c2.x / sc, 0, c0.y / sc, c1.y / sc, c2.y / sc, 0, c0.z / sc, c1.z / sc, c2.z / sc, 0, 0, 0, 0, 1); qq.setFromRotationMatrix(mm);
          const tx = bm[e + 12], ty = bm[e + 13], tz = bm[e + 14], o2 = b * 12;
          dqData[o2] = qq.x; dqData[o2 + 1] = qq.y; dqData[o2 + 2] = qq.z; dqData[o2 + 3] = qq.w;
          dqData[o2 + 4] = 0.5 * (tx * qq.w + ty * qq.z - tz * qq.y); dqData[o2 + 5] = 0.5 * (-tx * qq.z + ty * qq.w + tz * qq.x);
          dqData[o2 + 6] = 0.5 * (tx * qq.y - ty * qq.x + tz * qq.w); dqData[o2 + 7] = -0.5 * (tx * qq.x + ty * qq.y + tz * qq.z);
          dqData[o2 + 8] = sc;
        }
        uni.uUseDQ.value = globalThis.MOVY_NO_DQS || uneven > 0.02 ? 0 : 1; dqTex.needsUpdate = true;
      };
      // the shader patch: dual-quaternion skinning and the muscles, for the body as drawn AND for its shadow (the shadow
      // pass draws with its own depth material; left to three.js's it skinned the old linear way and without muscles,
      // so the shadow showed the stretched, pinched body the colour pass had fixed)
      const patch = (sh) => {
          Object.assign(sh.uniforms, uni);
          const DQ = `#ifdef USE_SKINNING
            vec4 dq_q = vec4(0.0), dq_d = vec4(0.0); float dq_s = 0.0;
            if (uUseDQ > 0.5) {
              ivec4 bi = ivec4(skinIndex) * 3; vec4 q0 = texelFetch(uDQ, ivec2(bi.x, 0), 0);
              for (int k = 0; k < 4; k++) {
                int b = bi[k]; float w = skinWeight[k]; vec4 q = texelFetch(uDQ, ivec2(b, 0), 0), d = texelFetch(uDQ, ivec2(b + 1, 0), 0);
                if (dot(q, q0) < 0.0) { q = -q; d = -d; }
                dq_q += q * w; dq_d += d * w; dq_s += texelFetch(uDQ, ivec2(b + 2, 0), 0).x * w;
              }
              float l = length(dq_q); dq_q /= l; dq_d /= l;
            }
          #endif`;
          sh.vertexShader = 'uniform sampler2D uMuscleTex;\nuniform float uMuscleUnit;\nuniform sampler2D uDQ;\nuniform float uUseDQ;\nattribute vec3 aMuscle;\n' + sh.vertexShader
            .replace('#include <skinbase_vertex>', `#include <skinbase_vertex>
          ${DQ}`)
            .replace('#include <skinnormal_vertex>', `#ifdef USE_SKINNING
            if (uUseDQ > 0.5) { vec3 n = (bindMatrix * vec4(objectNormal, 0.0)).xyz; n += 2.0 * cross(dq_q.xyz, cross(dq_q.xyz, n) + dq_q.w * n); objectNormal = normalize((bindMatrixInverse * vec4(n, 0.0)).xyz);
              #ifdef USE_TANGENT
              vec3 tg = (bindMatrix * vec4(objectTangent, 0.0)).xyz; tg += 2.0 * cross(dq_q.xyz, cross(dq_q.xyz, tg) + dq_q.w * tg); objectTangent = normalize((bindMatrixInverse * vec4(tg, 0.0)).xyz);
              #endif
            } else {
          #endif
          #include <skinnormal_vertex>
          #ifdef USE_SKINNING
            }
          #endif`)
            .replace('#include <skinning_vertex>', `#ifdef USE_SKINNING
            if (uUseDQ > 0.5) {
              vec3 p = (bindMatrix * vec4(transformed, 1.0)).xyz * dq_s;
              p += 2.0 * cross(dq_q.xyz, cross(dq_q.xyz, p) + dq_q.w * p) + 2.0 * (dq_q.w * dq_d.xyz - dq_d.w * dq_q.xyz + cross(dq_q.xyz, dq_d.xyz));
              transformed = (bindMatrixInverse * vec4(p, 1.0)).xyz;
            } else {
          #endif
          #include <skinning_vertex>
          #ifdef USE_SKINNING
            }
          #endif`)
            .replace('#include <begin_vertex>', `#include <begin_vertex>
          #ifdef USE_SKINNING
          { vec4 a = texelFetch(uMuscleTex, ivec2(int(skinIndex.x), 0), 0) * skinWeight.x + texelFetch(uMuscleTex, ivec2(int(skinIndex.y), 0), 0) * skinWeight.y
                   + texelFetch(uMuscleTex, ivec2(int(skinIndex.z), 0), 0) * skinWeight.z + texelFetch(uMuscleTex, ivec2(int(skinIndex.w), 0), 0) * skinWeight.w;
            transformed += normal * (a.r * aMuscle.x + a.g * aMuscle.y + a.b * aMuscle.z) * uMuscleUnit; }
          #endif`);
      };
      for (const mat of [].concat(o.material)) {
        mat.onBeforeCompile = patch;
        mat.customProgramCacheKey = () => 'animal-body-fx-5-groups';
        mat.needsUpdate = true;
      }
      const depth = new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking }), dist = new T.MeshDistanceMaterial();
      for (const dm of [depth, dist]) { dm.onBeforeCompile = patch; dm.customProgramCacheKey = () => 'animal-shadow-fx-5'; }
      o.customDepthMaterial = depth; o.customDistanceMaterial = dist;
      this.meshes.push({ data, tex, owner });
    });
  }
  // contacts: paw contact weights (front L/R, hind L/R); speed in m/s
  update(contacts, speed, dt) {
    if (!(dt > 0)) return;
    const T = this.T, m = this.m, h = m.hips, val = new Map(), sway = new Map(), val2 = new Map();
    if (this.enabled) {
      const effT = Math.min(1, speed / (4.5 * h + 0.5));
      this.effort += (effT - this.effort) * (1 - Math.exp(-dt / 0.6));
      const E = this.effort, rate = 0.35 + 1.9 * E * E; // breaths per second: 0.35 resting, ~2.2 panting
      this.phase = (this.phase + dt * rate * 2 * Math.PI) % (2 * Math.PI);
      const breath = (0.004 + 0.009 * E) * h * (0.5 - 0.5 * Math.cos(this.phase));
      // belly: a damped spring driven by the pelvis' vertical acceleration (lags and settles after each footfall)
      const y = m.pelvis.getWorldPosition(new T.Vector3()).y;
      if (this.prevY !== null) {
        const vy = (y - this.prevY) / dt, ay = Math.max(-40, Math.min(40, (vy - this.prevVy) / dt)); this.prevVy = vy;
        const w = 2 * Math.PI * 4, z = 0.5;
        this.jigV += (-w * w * this.jig - 2 * z * w * this.jigV - ay) * dt; this.jig += this.jigV * dt;
        this.jig = Math.max(-0.01 * h, Math.min(0.01 * h, this.jig));
      }
      this.prevY = y;
      for (const [o, c] of this.cat) if (c === 'chest' || c === 'belly') { val.set(o, breath); sway.set(o, -this.jig * this.kB); }
      // legs: muscles tense with load, joint bend and effort - eased, so they tense and relax rather than pulse
      const ease = 1 - Math.exp(-dt / 0.09);
      for (const [kind, s, k] of this.limbs) {
        const l = m[kind][s], b = l.bones.filter(Boolean), load = contacts ? Math.max(0, Math.min(1, (contacts[k] - 0.2) / 0.5)) : 0;
        const u = kind === 'front' ? b[b.length - 3] || b[0] : b[0], lo = kind === 'front' ? b[b.length - 2] : b[1], end = kind === 'front' ? b[b.length - 1] : b[2];
        let flex = 0;
        if (u && lo && end) { const P = (o) => o.getWorldPosition(new T.Vector3()); flex = Math.min(1, P(lo).sub(P(u)).angleTo(P(end).sub(P(lo))) / 1.6); }
        // caudal (extensors): carrying the weight, most on a bent, loaded leg; cranial (flexors / protractors): swinging
        // the paw forward (its speed forward relative to the body, against the gait's pace)
        const tip = l.tip[0].getWorldPosition(new T.Vector3()), hipW = m.pelvis.getWorldPosition(new T.Vector3()), rel = tip.sub(hipW);
        const pt = this.prevTip.get(l); this.prevTip.set(l, rel.clone());
        const fw = this.fwd0.clone().applyQuaternion(m.pelvis.getWorldQuaternion(new T.Quaternion())).setY(0).normalize();
        const vf = pt ? rel.clone().sub(pt).dot(fw) / dt : 0, swing = Math.max(0, Math.min(1, vf / (1.5 * h + 0.6 * speed + 0.05)));
        const target = load * (0.45 + 0.55 * flex) * (0.7 + 0.3 * E) + 0.25 * E, prev = this.tension.get(l) ?? target, tn = prev + (target - prev) * ease;
        const sT = (1 - load) * swing * (0.45 + 0.55 * E) + 0.15 * E, sp = this.swingT.get(l) ?? sT, ts = sp + (sT - sp) * ease;
        this.tension.set(l, tn); this.swingT.set(l, ts);
        const mt = this.mt, base = h * this.kM, cau = base * (0.0025 + 0.0085 * tn), cra = base * (0.002 + 0.0085 * ts);
        const set = (o, w) => { if (o) { val.set(o, cra * w[0]); val2.set(o, cau * w[1]); } };
        if (kind === 'front') { set(u, mt.fUpper); set(lo, mt.fLower); if (l.bones[0]) set(l.bones[0], [mt.fShoulder[0], mt.fShoulder[1] + 0.5 * (mt.ridge + mt.hump) * tn]); }
        else { set(u, mt.hUpper); set(lo, mt.hLower); }
      }
    }
    for (const me of this.meshes) {
      let changed = false;
      me.owner.forEach((o, i) => { const v = o ? val.get(o) || 0 : 0, g = o ? sway.get(o) || 0 : 0, c2 = o ? val2.get(o) ?? v : 0;
        if (me.data[i * 4] !== v || me.data[i * 4 + 1] !== g || me.data[i * 4 + 2] !== c2) { me.data[i * 4] = v; me.data[i * 4 + 1] = g; me.data[i * 4 + 2] = c2; changed = true; } });
      if (changed) me.tex.needsUpdate = true;
    }
  }
}

// Skin belongs to one leg at most. Some models weight skin to two legs at once: the bear's belly sides to its front and
// hind thigh and shin bones together (0.36 / 0.24 / 0.21 / 0.19), its crotch to both hind shins; when the legs swing
// apart such skin is pulled between them (edges stretched up to 70x: the jagged flaps between the bear's legs).
// Stray pieces: some models carry a few loose triangles far from the bone they are weighted to (the bear: one bound to
// its nose lying under the floor between the hind paws, seen as a dark sliver on the ground). A piece of at most 8
// points standing farther than 0.6 hip heights from all its bones is collapsed to a point (degenerate: not drawn).
function hideStrays(T, scene, m) {
  const v = new T.Vector3(), bp = new T.Vector3();
  scene.traverse((o) => {
    if (!o.isSkinnedMesh || !o.geometry.index) return;
    const g = o.geometry, n = g.attributes.position.count, idx = g.index.array, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, bones = o.skeleton.bones;
    const par = new Int32Array(n).map((_, i) => i), f = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    for (let t = 0; t < idx.length; t += 3) { const A = f(idx[t]), B = f(idx[t + 1]); par[B] = A; par[f(idx[t + 2])] = A; }
    const comp = new Map(); for (let i = 0; i < n; i++) { const r = f(i); if (!comp.has(r)) comp.set(r, []); comp.get(r).push(i); }
    let hidden = 0;
    for (const vs of comp.values()) {
      if (vs.length > 8) continue;
      let far = true;
      for (const i of vs) { o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld); for (let k = 0; k < 4; k++) if (sw.getComponent(i, k) > 0.05 && bones[si.getComponent(i, k)].getWorldPosition(bp).distanceTo(v) < 0.6 * m.hips) far = false; }
      if (!far) continue;
      const x = g.attributes.position.getX(vs[0]), y = g.attributes.position.getY(vs[0]), z = g.attributes.position.getZ(vs[0]);
      for (const i of vs) { g.attributes.position.setXYZ(i, x, y, z); for (let k = 0; k < 4; k++) { si.setComponent(i, k, si.getComponent(vs[0], k)); sw.setComponent(i, k, sw.getComponent(vs[0], k)); } }
      hidden++;
    }
    if (hidden) { g.attributes.position.needsUpdate = true; si.needsUpdate = true; sw.needsUpdate = true; }
    if (globalThis.MOVY_DEBUG_SKIN) console.log('hideStrays', o.name, 'pieces', comp.size, 'hidden', hidden);
  });
}

// Skin pulled by two legs (over 10% each) is body skin: all its leg weight moves to the body bone (pelvis or spine)
// nearest it, and the next two rings of skin around it move 60% and 30% of theirs, so the legs' skin blends into the
// body's instead of tearing at a seam. Done once on the first posed frame,
// each changed point's rest position solved again so that, standing, it sits exactly where it was.
const MIN_SHARE = 0.1, RINGS = [0.6, 0.3];
function separateLimbs(T, scene, m) {
  const legs = [m.front.L, m.front.R, m.hind.L, m.hind.R], limbOf = new Map();
  legs.forEach((l, k) => { const b0 = l.bones.find(Boolean); if (b0) b0.traverse((x) => limbOf.set(x, k)); });
  const torso = [m.pelvis, ...m.spine].filter(Boolean), tp = torso.map((b) => b.getWorldPosition(new T.Vector3())), v = new T.Vector3();
  scene.traverse((o) => {
    if (!o.isSkinnedMesh) return;
    const g = o.geometry, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, n = g.attributes.position.count, bones = o.skeleton.bones, pos = g.attributes.position;
    const tIdx = torso.map((b) => bones.indexOf(b)), limb = bones.map((b) => limbOf.get(b) ?? -1);
    if (!tIdx.some((x) => x >= 0)) return;
    // weld seams (one id per rest position) and gather each point's weights
    const key = new Map(), id = new Int32Array(n); let ng = 0;
    for (let i = 0; i < n; i++) { const k = `${Math.round(pos.getX(i) * 1e5)},${Math.round(pos.getY(i) * 1e5)},${Math.round(pos.getZ(i) * 1e5)}`; let gi = key.get(k); if (gi === undefined) { gi = ng++; key.set(k, gi); } id[i] = gi; }
    const W = new Array(ng), first = new Int32Array(ng).fill(-1), world = new Array(ng);
    for (let i = 0; i < n; i++) { const gi = id[i]; if (first[gi] >= 0) continue; first[gi] = i; const mp = new Map(); for (let k = 0; k < 4; k++) { const w = sw.getComponent(i, k); if (w > 0) mp.set(si.getComponent(i, k), (mp.get(si.getComponent(i, k)) || 0) + w); } W[gi] = mp; o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld); world[gi] = v.clone(); }
    const nearestTorso = (gi) => { let best = -1, bd = Infinity; tIdx.forEach((bi, k) => { if (bi < 0) return; const d = tp[k].distanceToSquared(world[gi]); if (d < bd) { bd = d; best = bi; } }); return best; };
    const limbSums = (mp) => { const L = [0, 0, 0, 0]; for (const [b, w] of mp) if (limb[b] >= 0) L[limb[b]] += w; return L; };
    const toTorso = (gi, share, keepLimb) => { // move `share` of the weight on legs other than keepLimb (all legs if keepLimb < 0) to the body
      const mp = W[gi], tb = nearestTorso(gi); if (tb < 0) return false; let moved = 0;
      for (const [b, w] of mp) if (limb[b] >= 0 && limb[b] !== keepLimb) { mp.set(b, w * (1 - share)); moved += w * share; }
      if (moved < 1e-4) return false; mp.set(tb, (mp.get(tb) || 0) + moved); return true; };
    const changed = new Uint8Array(ng), shared = new Uint8Array(ng);
    // (body height only, above the knees: low down it is paw skin, and a stray paw point weighted to two legs pinned to the
    // spine drew a long spike from the paw)
    const low = 0.35 * m.hips;
    for (let gi = 0; gi < ng; gi++) { const L = limbSums(W[gi]); if (world[gi].y > low && L.filter((x) => x > MIN_SHARE).length > 1) shared[gi] = 1; }
    // rings around the shared skin, for a gradient back onto the legs
    const nb = Array.from({ length: ng }, () => new Set()), idx = g.index ? g.index.array : null, tri = idx ? idx.length : n;
    for (let t = 0; t < tri; t += 3) { const a = id[idx ? idx[t] : t], b = id[idx ? idx[t + 1] : t + 1], c = id[idx ? idx[t + 2] : t + 2]; nb[a].add(b).add(c); nb[b].add(a).add(c); nb[c].add(a).add(b); }
    const dist = new Uint8Array(ng).fill(255); let front = []; for (let gi = 0; gi < ng; gi++) if (shared[gi]) { dist[gi] = 0; front.push(gi); }
    for (let r = 1; r <= RINGS.length; r++) { const nx = []; for (const gi of front) for (const j of nb[gi]) if (dist[j] === 255) { dist[j] = r; nx.push(j); } front = nx; }
    for (let gi = 0; gi < ng; gi++) { const f = dist[gi] === 0 ? 1 : dist[gi] <= RINGS.length && world[gi].y > low ? RINGS[dist[gi] - 1] : 0; if (f && toTorso(gi, f, -1)) changed[gi] = 1; }
    const seam = shared;
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      const gi = id[i]; if (!changed[gi]) continue;
      const top = [...W[gi]].filter((x) => x[1] > 1e-5).sort((x, y) => y[1] - x[1]).slice(0, 4), sum = top.reduce((a, x) => a + x[1], 0) || 1;
      const b = [0, 1, 2, 3].map((k) => (top[k] ? top[k][0] : 0)), w = [0, 1, 2, 3].map((k) => (top[k] ? top[k][1] / sum : 0));
      for (let k = 0; k < 4; k++) { sw.setComponent(i, k, w[k]); si.setComponent(i, k, b[k]); }
      resolveRest(T, o, i, b, w, world[gi]); cnt++;
    }
    if (globalThis.MOVY_DEBUG_SKIN) console.log('separateLimbs', o.name, 'points', n, 'changed', cnt, 'seams', seam.reduce((a, x) => a + x, 0));
    if (cnt) { sw.needsUpdate = true; si.needsUpdate = true; pos.needsUpdate = true; if (g.attributes.normal) g.attributes.normal.needsUpdate = true; }
  });
}

// a skinned point's rest position (and normal) solved so that, with its new bones and weights and the skeleton as posed
// now, it lands at `keep` (world): the blend of bone matrices (mesh space, as three.js skins), inverted
function resolveRest(T, o, i, b, w, keep) {
  const g = o.geometry, bones = o.skeleton.bones, M = new T.Matrix4().set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), Bk = new T.Matrix4();
  for (let k = 0; k < 4; k++) if (w[k] > 0) { Bk.multiplyMatrices(bones[b[k]].matrixWorld, o.skeleton.boneInverses[b[k]]); for (let e = 0; e < 16; e++) M.elements[e] += Bk.elements[e] * w[k]; }
  const S = new T.Matrix4().multiplyMatrices(o.bindMatrixInverse, M).multiply(o.bindMatrix), Si = S.clone().invert();
  const rest = keep.clone().applyMatrix4(new T.Matrix4().copy(o.matrixWorld).invert()).applyMatrix4(Si);
  g.attributes.position.setXYZ(i, rest.x, rest.y, rest.z);
  if (g.attributes.normal) { const nn = new T.Vector3().fromBufferAttribute(g.attributes.normal, i); nn.applyMatrix3(new T.Matrix3().setFromMatrix4(Si)).normalize(); g.attributes.normal.setXYZ(i, nn.x, nn.y, nn.z); }
}

// Belly skin that hangs from the legs: some models weight the underside of the torso, between the legs, to the leg
// bones (the bear's belly ~40% to its right legs' thigh and shin bones, the cat's ~37% to its legs), so every stride
// dragged the belly after a leg and it ballooned down toward the ground. Skin on the torso's centre strip, between
// the front and hind leg roots, has its leg weights moved to the nearest spine or pelvis bone (fully on the centre
// line and mid-body, fading out by 60% of the way to the legs and toward the leg roots, so the legs' own skin is
// untouched); a real belly hangs from the
// body and sways with it. Done once, on the first frame the rig has posed the animal standing: each changed point's
// rest position is solved again so that, standing, it sits exactly where it was (only how it follows the bones
// changes; moved without this, the bear's belly sank a quarter of its hip height).
function fixTorsoSkin(T, scene, m) {
  const P = (o) => o.getWorldPosition(new T.Vector3()), legs = [m.front.L, m.front.R, m.hind.L, m.hind.R], limb = new Set();
  for (const l of legs) for (const b of l.bones) if (b) b.traverse((x) => limb.add(x));
  const torso = [m.pelvis, ...m.spine].filter(Boolean), tp = torso.map(P);
  const root = (l) => P(l.bones.find(Boolean)), F = root(m.front.L).add(root(m.front.R)).multiplyScalar(0.5), H = root(m.hind.L).add(root(m.hind.R)).multiplyScalar(0.5);
  const ax = new T.Vector3().subVectors(F, H).setY(0), L = ax.length(); if (L < 1e-6) return; ax.normalize();
  const lat = new T.Vector3(ax.z, 0, -ax.x), half = Math.max(1e-6, 0.5 * (Math.abs(root(m.front.L).sub(root(m.front.R)).dot(lat)) + Math.abs(root(m.hind.L).sub(root(m.hind.R)).dot(lat))) / 2);
  const v = new T.Vector3();
  scene.traverse((o) => {
    if (!o.isSkinnedMesh) return;
    const g = o.geometry, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, bones = o.skeleton.bones, tIdx = torso.map((b) => bones.indexOf(b));
    let changed = 0;
    for (let i = 0; i < g.attributes.position.count; i++) {
      o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld);
      const d = v.clone().sub(H), t = (d.x * ax.x + d.z * ax.z) / L, side = Math.abs(d.x * lat.x + d.z * lat.z) / half;
      if (t < 0.2 || t > 0.85 || side > 0.6) continue;
      // (faded in along the body too, from the hind leg roots and toward the front ones: cut off sharply 15% of the way
      // from the hips, the bear's inner thigh skin next to the cut stayed on the leg and tore into a hanging flap)
      const sm = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
      const f = Math.min(1, Math.max(0, (0.6 - side) / 0.3)) * sm(0.2, 0.42, t) * sm(0.85, 0.68, t); if (!f) continue;
      const keep = v.clone(); // where it is now, standing (world)
      let moved = 0; const w = [0, 1, 2, 3].map((k) => sw.getComponent(i, k)), b = [0, 1, 2, 3].map((k) => si.getComponent(i, k));
      for (let k = 0; k < 4; k++) if (w[k] > 0 && limb.has(bones[b[k]])) { moved += w[k] * f; w[k] *= 1 - f; }
      if (moved < 1e-4) continue;
      // to the torso bone nearest the vertex (already one of its four slots, or the slot with the smallest weight)
      let best = -1, bd = Infinity; tIdx.forEach((bi, k) => { if (bi < 0) return; const dd = tp[k].distanceToSquared(v); if (dd < bd) { bd = dd; best = bi; } });
      if (best < 0) continue;
      let slot = b.indexOf(best); if (slot < 0) { slot = w.indexOf(Math.min(...w)); b[slot] = best; w[slot] = 0; }
      w[slot] += moved;
      for (let k = 0; k < 4; k++) { sw.setComponent(i, k, w[k]); si.setComponent(i, k, b[k]); }
      // the new blend of bone matrices (mesh space, as three.js skins), inverted onto the kept position
      const M = new T.Matrix4().set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), Bk = new T.Matrix4();
      for (let k = 0; k < 4; k++) if (w[k] > 0) { Bk.multiplyMatrices(bones[b[k]].matrixWorld, o.skeleton.boneInverses[b[k]]); for (let e = 0; e < 16; e++) M.elements[e] += Bk.elements[e] * w[k]; }
      const S = new T.Matrix4().multiplyMatrices(o.bindMatrixInverse, M).multiply(o.bindMatrix), Si = S.clone().invert();
      const local = keep.applyMatrix4(new T.Matrix4().copy(o.matrixWorld).invert()), rest = local.applyMatrix4(Si);
      g.attributes.position.setXYZ(i, rest.x, rest.y, rest.z);
      if (g.attributes.normal) { const n = new T.Vector3().fromBufferAttribute(g.attributes.normal, i); const N = new T.Matrix3().setFromMatrix4(Si); n.applyMatrix3(N).normalize(); g.attributes.normal.setXYZ(i, n.x, n.y, n.z); }
      changed++;
    }
    if (changed) { sw.needsUpdate = true; si.needsUpdate = true; g.attributes.position.needsUpdate = true; if (g.attributes.normal) g.attributes.normal.needsUpdate = true; }
  });
}

export class AnimalModel {
  constructor(THREE, gltf, cfg) {
    const T = THREE; this.T = T; this.cfg = cfg; this.group = new T.Group(); this.group.add(gltf.scene);
    const nodes = {}; gltf.scene.traverse((o) => { const k = K(o.name); if (k && !(k in nodes)) nodes[k] = o; });
    const B = (n) => { if (n == null) return null; const o = nodes[K(n)]; if (!o) throw new Error(`${cfg.name}: no bone ${n}`); return o; };
    const r = cfg.rig;
    this.root = B(r.root); this.pelvis = B(r.pelvis); this.spine = r.spine.map(B); this.neck = r.neck.map(B); this.head = B(r.head);
    this.noseB = r.nose ? [].concat(r.nose).map(B) : []; this.tail = (r.tail || []).map(B);
    const limb = ([bones, tip]) => ({ bones: bones.map(B), tip: [].concat(tip).map(B) });
    this.front = { L: limb(r.front.L), R: limb(r.front.R) }; this.hind = { L: limb(r.hind.L), R: limb(r.hind.R) };
    // reference pose: the skin's bind pose, standing upright (see toBindPose)
    // the driven chains, their ancestors and the toes down to the tips go to the bind pose; faces, ears and manes keep
    // the authored expression (some bind poses have the mouth wide open)
    const chainSet = new Set(), up = (o) => { for (let x = o; x && x !== gltf.scene; x = x.parent) chainSet.add(x); };
    [this.root, this.pelvis, ...this.spine, ...this.neck, this.head, ...this.tail].forEach((o) => o && up(o));
    for (const l of [this.front.L, this.front.R, this.hind.L, this.hind.R]) { l.bones.forEach((o) => o && up(o)); l.tip.forEach(up); }
    this.bindJoints = cfg.filePose ? 0 : toBindPose(T, gltf.scene, chainSet);
    const legRoots = [this.front.L, this.front.R, this.hind.L, this.hind.R].map((l) => [l.bones.find(Boolean), l.tip[0]]);
    if (!cfg.filePose) standUpright(T, gltf.scene, this.group, this.pelvis, this.neck[0], legRoots);
    gltf.scene.traverse((o) => { if (o.isMesh) { o.frustumCulled = false; o.castShadow = true; } });
    // scale: the model's hind leg is as long, relative to its hips height, as the dog's
    this.group.updateMatrixWorld(true);
    const P = (o) => o.getWorldPosition(new T.Vector3()), tipP = (l) => l.tip.reduce((a, o) => a.add(P(o)), new T.Vector3()).multiplyScalar(1 / l.tip.length);
    const chainLen = (l) => { const pts = [...l.bones.filter(Boolean).map(P), tipP(l)]; let s = 0; for (let i = 1; i < pts.length; i++) s += pts[i].distanceTo(pts[i - 1]); return s; };
    const hind0 = (chainLen(this.hind.L) + chainLen(this.hind.R)) / 2;
    this.hips = cfg.hips; this.s = cfg.hips * (DOG_HIND / DOG_HIP) / hind0;
    this.group.scale.setScalar(this.s); this.group.updateMatrixWorld(true);
    // rest pose (world, metres) of every driven bone
    this.driven = []; const add = (o) => { if (o && !this.driven.includes(o)) this.driven.push(o); };
    [this.root, this.pelvis, ...this.spine, ...this.neck, this.head, ...this.tail].forEach(add);
    for (const l of [this.front.L, this.front.R, this.hind.L, this.hind.R]) l.bones.forEach(add);
    const depth = (o) => { let d = 0; for (let p = o.parent; p; p = p.parent) d++; return d; };
    this.driven.sort((a, b) => depth(a) - depth(b));
    this.restQ = new Map(this.driven.map((o) => [o, o.getWorldQuaternion(new T.Quaternion())]));
    this.restP = new Map(this.driven.map((o) => [o, P(o)]));
    this.restLocal = new Map(this.driven.map((o) => [o, { p: o.position.clone(), q: o.quaternion.clone() }]));
    // helper bones placed on a driven joint but parented elsewhere (e.g. the horse's hip bone hangs off the second spine
    // bone while it sits on the pelvis): they follow the joint they sit on, else the skin there tears when the back bends
    const skinned = new Set(); gltf.scene.traverse((o) => { if (o.isSkinnedMesh) o.skeleton.bones.forEach((b) => skinned.add(b)); });
    const tol = 0.02 * cfg.hips; this.followers = [];
    for (const b of skinned) {
      if (this.restP.has(b)) continue;
      const pb = P(b); let best = null, bd = Infinity;
      for (const d of this.driven) { const dd = this.restP.get(d).distanceTo(pb); if (dd < bd) { bd = dd; best = d; } }
      if (best && bd < tol && best !== b.parent && !this.driven.some((d) => this.isAncestor(b, d))) { // never a bone above a driven one
        const off = this.restQ.get(best).clone().invert().multiply(b.getWorldQuaternion(new T.Quaternion()));
        this.followers.push({ b, to: best, off });
      }
    }
    for (const l of [this.front.L, this.front.R, this.hind.L, this.hind.R]) {
      l.tip0 = tipP(l); const e = l.bones[l.bones.length - 1]; l.metaLen = e ? l.tip0.distanceTo(this.restP.get(e)) : 0;
      // toe bone between the paw bone and the tip: kept at its standing angle while the paw is planted
      const end = e || l.bones[l.bones.length - 2]; let t = l.tip[0];
      while (t && t.parent && t.parent !== end) t = t.parent;
      if (t && t.parent === end && t !== l.tip[0]) {
        l.toe = t; l.toeP0 = P(t); l.toeQ0 = t.getWorldQuaternion(new T.Quaternion()); l.toeL0 = t.quaternion.clone();
        const d = l.tip0.clone().sub(l.toeP0).normalize(); l.toeElev0 = Math.asin(Math.max(-1, Math.min(1, d.y)));
      }
    }
    const fwd0 = P(this.head).sub(P(this.pelvis)).setY(0).normalize();
    this.nose0 = this.noseB.length ? this.noseB.reduce((a, o) => a.add(P(o)), new T.Vector3()).multiplyScalar(1 / this.noseB.length) : this.autoNose(gltf.scene, this.head, fwd0);
    // torso chain pelvis -> spine -> first neck bone, and the point matching the network's Spine1 (0.19 of 0.415)
    const chain = [this.pelvis, ...this.spine, this.neck[0]].map((o) => this.restP.get(o));
    const cum = [0]; for (let i = 1; i < chain.length; i++) cum.push(cum[i - 1] + chain[i].distanceTo(chain[i - 1]));
    this.torsoLen = cum[cum.length - 1];
    const at = (u) => { const d = u * this.torsoLen; let i = 1; while (i < cum.length - 1 && cum[i] < d) i++; return chain[i - 1].clone().lerp(chain[i], (d - cum[i - 1]) / Math.max(1e-6, cum[i] - cum[i - 1])); };
    this.spine1 = at(0.19 / 0.415);
    this.spineU = this.spine.map((o) => { const p = this.restP.get(o); let best = 0, bd = Infinity; for (let k = 0; k <= 40; k++) { const d = at(k / 40).distanceTo(p); if (d < bd) { bd = d; best = k / 40; } } return best; });
    const lr = (a, b) => this.restP.get(a).clone().sub(this.restP.get(b)).normalize();
    this.hindL0 = lr(this.hind.L.bones[0], this.hind.R.bones[0]);
    this.frontL0 = lr(this.front.L.bones[1], this.front.R.bones[1]);
    { const x = this.restP.get(this.neck[0]).clone().sub(this.spine1).normalize(), z = this.frontL0.clone().addScaledVector(x, -this.frontL0.dot(x)).normalize();
      this.qCm0inv = new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(x, z.clone().cross(x), z)).invert(); }
    // paw pad: how far the toe-tip joints sit above the lowest point of the mesh
    let lowest = Infinity; gltf.scene.traverse((o) => { if (o.isSkinnedMesh) { o.computeBoundingBox(); lowest = Math.min(lowest, o.boundingBox.clone().applyMatrix4(o.matrixWorld).min.y); } });
    const tipY = Math.min(...[this.front.L, this.front.R, this.hind.L, this.hind.R].map((l) => l.tip0.y));
    this.pawR = Math.max(0, Math.min(0.06 * cfg.hips, tipY - (Number.isFinite(lowest) ? lowest : tipY)));
    this.tmp = { q: new T.Quaternion(), q2: new T.Quaternion(), m: new T.Matrix4(), m2: new T.Matrix4(), v: new T.Vector3(), v2: new T.Vector3(), dv: new T.Vector3(), ds: new T.Vector3() };
    this.torsoFix = true; // (done on the first posed frame: see fixTorsoSkin)
    this.body = new AnimalBodyFX(T, gltf.scene, this);
    // soles: how far below each toe-tip joint the paw's skin reaches in the flat reference pose (so a planted paw's
    // sole, not its tip joint, meets the ground)
    const vtx = new T.Vector3();
    for (const l of [this.front.L, this.front.R, this.hind.L, this.hind.R]) {
      const bones = l.bones.filter(Boolean), under = new Set(); bones[bones.length - 1].traverse((o) => under.add(o));
      let lo = Infinity; const cand = [];
      gltf.scene.traverse((o) => { if (!o.isSkinnedMesh) return; const si = o.geometry.attributes.skinIndex, sw = o.geometry.attributes.skinWeight, n = o.geometry.attributes.position.count;
        for (let i = 0; i < n; i++) { let w = 0; for (let k = 0; k < 4; k++) if (under.has(o.skeleton.bones[si.getComponent(i, k)])) w += sw.getComponent(i, k);
          if (w > 0.6) { o.getVertexPosition(i, vtx).applyMatrix4(o.matrixWorld); cand.push([vtx.y, o, i]); if (vtx.y < lo) lo = vtx.y; } } });
      // the sole can sit above the tip joint (the fox's toe-end bones reach below its paws)
      l.sole = Number.isFinite(lo) ? Math.max(-0.15 * cfg.hips, Math.min(0.15 * cfg.hips, l.tip0.y - lo)) : 0;
      // the skin points that can be the paw's lowest - in the reference pose and with the paw tipped toes-down or
      // heel-down (lifting, the claws and toes go lowest: watching only the flat pose's pads, the wolf's and bear's
      // toes went 3-5 cm through the floor) - skinned each frame to measure the real sole height
      const fw = new T.Vector3().subVectors(this.front.L.tip0, this.hind.L.tip0).setY(0).normalize(), pick = new Set();
      for (const deg of [-90, -60, -30, 0, 30, 60]) {
        const c = Math.cos(deg * Math.PI / 180), s2 = Math.sin(deg * Math.PI / 180);
        cand.map((e) => { e[1].getVertexPosition(e[2], vtx).applyMatrix4(e[1].matrixWorld); const dx = vtx.x - l.tip0.x, dy = vtx.y - l.tip0.y, dz = vtx.z - l.tip0.z, along = dx * fw.x + dz * fw.z;
          return [dy * c + along * s2, e]; }).sort((a, b) => a[0] - b[0]).slice(0, 24).forEach(([, e]) => pick.add(e));
      }
      l.soleV = [...pick].map(([, o, i]) => { const si = o.geometry.attributes.skinIndex, sw = o.geometry.attributes.skinWeight;
        return { o, v: new T.Vector3().fromBufferAttribute(o.geometry.attributes.position, i), b: [0, 1, 2, 3].map((k) => si.getComponent(i, k)), w: [0, 1, 2, 3].map((k) => sw.getComponent(i, k)) }; });
      l.under = bones[bones.length - 1];
    }
    this.netPlantY = [null, null, null, null]; this.soleCorr = [0, 0, 0, 0]; this.soleBase = [0, 0, 0, 0]; this.swingLift = [0, 0, 0, 0]; this.drop = 0; this.look = {}; this.skinM = new T.Matrix4();
  }
  // leg chain lengths (metres) from the shoulder / hip joint to the toe tip, averaged over both sides; the network's
  // legs are scaled uniformly to these, so its paws are within reach of the model's legs
  legLengths() {
    const P = (o) => this.restP.get(o), len = (l, from) => { const pts = [...l.bones.slice(from).filter(Boolean).map(P), l.tip0]; let d = 0; for (let i = 1; i < pts.length; i++) d += pts[i].distanceTo(pts[i - 1]); return d; };
    return { front: (len(this.front.L, 1) + len(this.front.R, 1)) / 2, hind: (len(this.hind.L, 0) + len(this.hind.R, 0)) / 2 };
  }
  // R such that R * (rest aim, rest left) = (aim, left): rigid rotation of a body part from its rest pose
  align(a0, l0, a1, l1, out) {
    const T = this.T, f = (a, l, m) => { const x = a.clone().normalize(); let z = l.clone().addScaledVector(x, -l.dot(x)); if (z.lengthSq() < 1e-8) z = new T.Vector3(0, 1, 0).cross(x); z.normalize(); const y = z.clone().cross(x); return m.makeBasis(x, y, z); };
    const F0 = f(a0, l0, new T.Matrix4()), F1 = f(a1, l1, new T.Matrix4());
    return out.setFromRotationMatrix(F1.multiply(F0.transpose()));
  }
  isAncestor(a, b) { for (let x = b.parent; x; x = x.parent) if (x === a) return true; return false; }
  // World transforms are kept fresh by hand (parents before children), so reads need not walk up the hierarchy:
  // Object3D.getWorldPosition / getWorldQuaternion recompute every ancestor's matrix on each call.
  wp(o, out) { return out.setFromMatrixPosition(o.matrixWorld); }
  wq(o, out) { o.matrixWorld.decompose(this.tmp.dv, out, this.tmp.ds); return out; }
  // o's world rotation set to q; o's parent must be fresh (its matrixWorld current)
  setWorldQ(o, q) { const pq = this.wq(o.parent, this.tmp.q2); o.quaternion.copy(pq.invert().multiply(q)); o.updateWorldMatrix(false, false); }
  // undriven bones between a driven bone and the driven bone above it (e.g. a wolf's shoulder blade): refreshed before
  // the driven bone below them is set, since their parent moved this frame
  gapOf(o) {
    if (!this.gaps) this.gaps = new Map();
    let g = this.gaps.get(o);
    if (!g) { g = []; for (let x = o.parent; x && !this.restQ.has(x) && x !== this.group; x = x.parent) g.unshift(x); if (g.length && !this.driven.some((d) => this.isAncestor(d, o))) g = []; this.gaps.set(o, g); }
    return g;
  }
  // W: network joint positions (world, model proportions), ix: name -> index, rest: { pelvis frame and tail direction at rest }
  apply(W, ix, rest, contacts, dt = 1 / 60) {
    const T = this.T, V = (n) => { const i = ix[n] * 3; return new T.Vector3(W[i], W[i + 1], W[i + 2]); };
    const hips = V('Hips'), sp1 = V('Spine1'), neck = V('Neck'), head = V('Head'), headEnd = V('HeadEnd');
    const hindL = V('LeftUpLeg').sub(V('RightUpLeg')).normalize(), frontL = V('LeftShoulder').sub(V('RightShoulder')).normalize();
    const R = new Map(), rot = (a0, l0, a1, l1) => this.align(a0, l0, a1, l1, new T.Quaternion());
    const Rp = rot(this.spine1.clone().sub(this.restP.get(this.pelvis)), this.hindL0, sp1.clone().sub(hips), hindL);
    const Rc = rot(this.restP.get(this.neck[0]).clone().sub(this.spine1), this.frontL0, neck.clone().sub(sp1), frontL);
    // stiff-backed species (horse, elephant, bear) bend less than the dog the motion comes from: pelvis and chest turn
    // toward their average, which keeps the body's overall attitude (the leg IK absorbs the difference)
    const flex = this.cfg.style?.spineFlex ?? 1;
    if (flex !== 1) { const Rm = Rp.clone().slerp(Rc, 0.5); Rp.copy(Rm.clone().slerp(Rp, flex)); Rc.copy(Rm.slerp(Rc, flex)); }
    R.set(this.root, Rp); R.set(this.pelvis, Rp);
    this.spine.forEach((o, i) => { const u = this.spineU[i]; R.set(o, Rp.clone().slerp(Rc, u * u * (3 - 2 * u))); });
    if (this.cfg.carriage !== 'model' || !rest) { // neck and head along the network's (dog's) carriage
      const lift = (this.cfg.headLift || 0) * Math.PI / 180, up = (v, k) => (lift ? v.applyAxisAngle(frontL, -lift * k) : v); // species that carry the head higher than a dog
      const Rn = rot(this.restP.get(this.head).clone().sub(this.restP.get(this.neck[0])), this.frontL0, up(head.clone().sub(neck), 1), frontL);
      this.neck.forEach((o) => R.set(o, Rn));
      R.set(this.head, rot(this.nose0.clone().sub(this.restP.get(this.head)), this.frontL0, up(headEnd.clone().sub(head), 0.6), frontL));
    } else { // the species' own carriage, moved by how the network's neck and head turn relative to its chest
      const fr = (a, l) => { const x = a.clone().normalize(), z = l.clone().addScaledVector(x, -l.dot(x)).normalize(); return new T.Matrix4().makeBasis(x, z.clone().cross(x), z); };
      const Cn = fr(neck.clone().sub(sp1), frontL), CnT = Cn.clone().transpose(), qCn = new T.Quaternion().setFromRotationMatrix(Cn);
      const local = (d) => d.normalize().applyMatrix4(CnT);
      const dN = new T.Quaternion().setFromUnitVectors(rest.neckLocal, local(head.clone().sub(neck))), dH = new T.Quaternion().setFromUnitVectors(rest.headLocal, local(headEnd.clone().sub(head)));
      const lim = (this.cfg.carriageLimit || 180) * Math.PI / 180, clampQ = (q) => { const a = 2 * Math.acos(Math.min(1, Math.abs(q.w))); return a > lim ? new T.Quaternion().slerp(q, lim / a) : q; };
      dN.copy(clampQ(dN)); dH.copy(clampQ(dH));
      const toW = (d) => qCn.clone().multiply(d).multiply(this.qCm0inv);
      const Rn = toW(dN); this.neck.forEach((o) => R.set(o, Rn)); R.set(this.head, toW(dH));
    }
    // tail: the network's tail swing relative to its pelvis, applied on top of the model's own tail shape
    if (this.tail.length && rest) {
      const fr = (a, l) => { const x = a.clone().normalize(), z = l.clone().addScaledVector(x, -l.dot(x)).normalize(); return new T.Matrix4().makeBasis(x, z.clone().cross(x), z); };
      const Pn = fr(sp1.clone().sub(hips), hindL), d1 = V('Tail1End').sub(V('Tail')).normalize();
      const dl = d1.clone().applyMatrix4(Pn.clone().transpose()), delta = new T.Quaternion().setFromUnitVectors(rest.tailLocal, dl);
      const qPn = new T.Quaternion().setFromRotationMatrix(Pn), Rt = qPn.clone().multiply(delta).multiply(qPn.clone().invert()).multiply(Rp);
      const tgt = this.tail.map((o, i) => Rp.clone().slerp(Rt, (i + 1) / this.tail.length));
      this.tailSpring(tgt, hips, dt).forEach((q, i) => R.set(this.tail[i], q));
    }
    // limbs: each bone along its network segment
    const limbs = [['front', 'L', 'Left'], ['front', 'R', 'Right'], ['hind', 'L', 'Left'], ['hind', 'R', 'Right']];
    for (const [kind, s, S] of limbs) {
      const l = this[kind][s], P = (o) => this.restP.get(o), left = kind === 'front' ? frontL : hindL, left0 = kind === 'front' ? this.frontL0 : this.hindL0;
      const pts = kind === 'front' ? [`${S}Shoulder`, `${S}Arm`, `${S}ForeArm`, `${S}Hand`, `${S}HandEnd`] : [null, `${S}UpLeg`, `${S}Leg`, `${S}Foot`, `${S}FootEnd`];
      const bones = kind === 'front' ? l.bones : [null, ...l.bones];
      for (let k = 0; k < 4; k++) {
        const o = bones[k]; if (!o) continue;
        let nx = k + 1; while (nx < 4 && !bones[nx]) nx++;
        const restTo = nx < 4 ? P(bones[nx]) : l.tip0, netFrom = pts[k] ?? pts[k + 1], netTo = pts[nx] ?? pts[4];
        const Rb = rot(restTo.clone().sub(P(o)), left0, V(netTo).sub(V(netFrom)), left);
        // shoulder blade: species with a stiffer withers (horse, elephant) swing it less than the dog does
        if (kind === 'front' && k === 0 && this.cfg.style?.scapula !== undefined) Rb.copy(Rc.clone().slerp(Rb, this.cfg.style.scapula));
        R.set(o, Rb);
      }
    }
    // world rotations (parents first), then the root's translation so that the pelvis lands on the network's hips
    // head and neck: limited relative to the chest and smoothed (the dog data looks around fast; on other bodies the
    // head spun up to 500 deg/s and turned 50-90 deg sideways)
    const Rn0 = R.get(this.neck[0]), Rh0 = R.get(this.head);
    if (Rn0) { const Rn1 = this.limitLook(Rn0, Rc, NECK_LIMIT, 'neck', dt); this.neck.forEach((o) => R.set(o, Rn1)); }
    if (Rh0) R.set(this.head, this.limitLook(Rh0, Rc, HEAD_LIMIT, 'head', dt));
    for (const o of this.driven) {
      const q = R.get(o); if (!q) continue;
      for (const g of this.gapOf(o)) g.updateWorldMatrix(false, false);
      this.setWorldQ(o, q.clone().multiply(this.restQ.get(o)));
    }
    this.limitTwist(this.head, HEAD_ROLL_MAX, null, this.nose0.clone().sub(this.restP.get(this.head)));
    const hipNet = V('LeftUpLeg').add(V('RightUpLeg')).multiplyScalar(0.5), hipModel = this.wp(this.hind.L.bones[0], new T.Vector3()).add(this.wp(this.hind.R.bones[0], new T.Vector3())).multiplyScalar(0.5);
    const rootTo = this.wp(this.root, new T.Vector3()).add(hipNet.sub(hipModel)); rootTo.y -= this.drop; // legs that cannot reach the ground lower the body
    this.root.position.copy(this.root.parent.worldToLocal(rootTo)); this.root.updateMatrixWorld(true);
    // Paws: a planted paw stands flat in its bind orientation, turned to the body's heading; a lifted paw flexes as the
    // network's does (wrist -> toe tip direction), at most PAW_FLEX from flat and without twist. The two-bone IK then
    // puts the wrist / ankle where that paw reaches the network's toe tip. (Aiming the paw bone at the tip with a
    // minimal rotation bent paws 80-140 deg and twisted them 20-60 deg, because rigs and network split paws differently.)
    const yawOf = (Rq) => { const f = new T.Vector3(0, 0, 1).applyQuaternion(Rq); return new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 1, 0), Math.atan2(f.x, f.z)); };
    const yawF = yawOf(Rc), yawH = yawOf(Rp); let need = 0, slack = Infinity; const planted = [];
    for (const [kind, s, S] of limbs) {
      const l = this[kind][s], b = kind === 'front' ? l.bones.slice(1) : l.bones, [u, m, e] = b;
      const tipT = V(kind === 'front' ? `${S}HandEnd` : `${S}FootEnd`), wristN = V(kind === 'front' ? `${S}Hand` : `${S}Foot`);
      const li = limbs.findIndex((x) => x[0] === kind && x[1] === s), c = contacts ? contacts[li] : 0, w = Math.max(0, Math.min(1, (c - 0.3) / 0.4));
      // the network plants its toe tip at its own height; shift so this model's sole touches the ground when planted
      if (w > 0.9) this.netPlantY[li] = this.netPlantY[li] === null ? tipT.y : this.netPlantY[li] + (tipT.y - this.netPlantY[li]) * Math.min(1, dt / 0.25);
      const plantY = this.netPlantY[li] ?? tipT.y;
      tipT.y += l.sole - plantY + w * (plantY - tipT.y) + this.soleCorr[li] + this.swingLift[li]; // planted: sole on the ground; lifted: the network's lift
      let target = tipT, Qpaw = null;
      // the toe starts each frame at its rest angle on the paw, as the paw's aim below assumes (left where the last
      // frame turned it, the fox's long hind toes put the planted toe tip 6-8 cm off its spot: the paws slid)
      if (l.toe) l.toe.quaternion.copy(l.toeL0);
      if (e) {
        const metaDir = tipT.clone().sub(wristN).normalize(), stiff = this.cfg.style?.metaStiff || 0;
        if (stiff > 0) { const down = new T.Vector3(0, -1, 0).applyQuaternion(kind === 'front' ? Rc : Rp); metaDir.lerp(down, stiff).normalize(); } // standing cannon: along the body's down axis
        const restQ = this.restQ.get(e), restOff = l.tip0.clone().sub(this.restP.get(e)), yq = kind === 'front' ? yawF : yawH;
        const Qplant = yq.clone().multiply(restQ);
        const Qswing = new T.Quaternion().setFromUnitVectors(restOff.clone().applyQuaternion(yq).normalize(), metaDir).multiply(Qplant);
        const flexMax = (this.cfg.style?.pawFlex ?? 100) * Math.PI / 180; // bears and elephants barely curl their feet
        const ang = Qplant.angleTo(Qswing); if (ang > flexMax) Qswing.copy(Qplant.clone().slerp(Qswing, flexMax / ang));
        Qpaw = Qswing.clone().slerp(Qplant, w * (kind === 'front' ? 1 : this.cfg.style?.hindPlant ?? HIND_PLANT));
        target = tipT.clone().sub(restOff.clone().applyQuaternion(restQ.clone().invert()).applyQuaternion(Qpaw));
      }
      const A = this.wp(u, new T.Vector3()), Kn = this.wp(m, new T.Vector3());
      const C = e ? this.wp(e, new T.Vector3()) : this.tipNow(l, m);
      this.twoBone(u, m, A, Kn, C, target);
      if (Qpaw) this.setWorldQ(e, Qpaw);
      if (w > 0.5) { const l1 = Kn.distanceTo(A), l2 = C.distanceTo(Kn), d = target.distanceTo(A) - 0.98 * (l1 + l2); need = Math.max(need, d); slack = Math.min(slack, -d); }
      planted.push([l, li, w]);
      // no candy-wrapper: limb bones twist at most TWIST_MAX about their own axis (children keep their world rotation)
      this.limitTwist(u, TWIST_MAX, m); this.limitTwist(m, TWIST_MAX, e || null);
      // planted paw: toes back at their standing angle (the paw presses flat instead of pivoting as one block)
      if (l.toe && w > 0) {
        const t = l.toe; for (const x of [u, m, e, t]) x?.updateWorldMatrix(false, false); // the twist limits may have turned u or m since
        const tq = this.wq(t, new T.Quaternion()), tp = this.wp(t, new T.Vector3());
        const cur = l.tip0.clone().sub(l.toeP0).applyQuaternion(l.toeQ0.clone().invert()).applyQuaternion(tq).normalize();
        const h = new T.Vector3(cur.x, 0, cur.z); if (h.lengthSq() < 1e-6) continue; h.normalize();
        const want = h.multiplyScalar(Math.cos(l.toeElev0)).add(new T.Vector3(0, Math.sin(l.toeElev0), 0));
        const dir = cur.clone().lerp(want, w).normalize();
        const tq2 = new T.Quaternion().setFromUnitVectors(cur, dir).multiply(tq); this.setWorldQ(t, tq2); void tp;
        // turned about its base, the toe swung its tip off the planted spot: planted paws slid (fox 0.75 against its
        // network's 0.55 body lengths a second, dog 0.54 / 0.51). The leg is aimed once more so the tip lands where it
        // was meant to, the paw and toe keeping their world rotations (fox 0.57)
        const tipW = () => l.tip.reduce((acc, o) => { o.updateWorldMatrix(true, false); return acc.add(this.wp(o, new T.Vector3())); }, new T.Vector3()).multiplyScalar(1 / l.tip.length);
        const t0 = tipW(); this.setWorldQ(t, tq); const tipBefore = tipW(); this.setWorldQ(t, tq2);
        const off = t0.sub(tipBefore); // how far the toe's turn moved the tip
        if (off.lengthSq() > 1e-10) {
          const A2 = this.wp(u, new T.Vector3()), K2 = this.wp(m, new T.Vector3()), C2 = e ? this.wp(e, new T.Vector3()) : this.tipNow(l, m);
          this.twoBone(u, m, A2, K2, C2, target.clone().sub(off));
          for (const x of [u, m]) x.updateWorldMatrix(false, false);
          if (Qpaw) this.setWorldQ(e, Qpaw);
          t.updateWorldMatrix(false, false); this.setWorldQ(t, tq2);
        }
      }
    }
    this.applyFollowers();
    // planted paws the legs cannot reach lower the body; slack in every planted leg lets it rise again (next frame)
    const dropT = Math.max(0, Math.min(0.12 * this.hips, this.drop + (need > 0 ? need : Number.isFinite(slack) ? -slack : -this.drop)));
    this.drop += (dropT - this.drop) * Math.min(1, dt / 0.15);
    // real sole height of each planted paw (its lowest skin points): integrate it out of the paw's target
    // (each bone's skinning matrix is built once per paw, not once per vertex: 2 matrix products per bone instead of ~200)
    const skin = this.skinCache || (this.skinCache = new Map()), v = this.tmp.v, out = this.tmp.v2; this.skinPool ||= [];
    for (const [l, li, w] of planted) {
      if (!l.soleV.length) continue;
      l.under.updateMatrixWorld(true);
      let lo = Infinity; skin.clear();
      for (const sv of l.soleV) {
        const bones = sv.o.skeleton.bones, inv = sv.o.skeleton.boneInverses; out.set(0, 0, 0);
        for (let k = 0; k < 4; k++) {
          if (sv.w[k] <= 0) continue;
          const key = sv.o.id * 4096 + sv.b[k]; let M = skin.get(key);
          if (!M) { M = (this.skinPool[skin.size] ||= new this.T.Matrix4()).multiplyMatrices(bones[sv.b[k]].matrixWorld, inv[sv.b[k]]).multiply(sv.o.bindMatrix); skin.set(key, M); }
          out.addScaledVector(v.copy(sv.v).applyMatrix4(M), sv.w[k]);
        }
        if (out.y < lo) lo = out.y;
      }
      // (style.soleStep - long-heeled hind paws: tracked only while the paw is flat down, and through the push-off and
      // the swing eased back to the leg's settled mid-stance value: tracked through the push-off, when the heel rises,
      // the wolf's and bear's next steps landed 5 cm deep)
      const hb = this.hips * 0.15, sb = this.soleBase;
      if (!this.cfg.style?.soleStep) this.soleCorr[li] = Math.max(-hb, Math.min(hb, this.soleCorr[li] - lo * w * Math.min(1, dt / 0.08)));
      else if (w > 0.9) { this.soleCorr[li] = Math.max(-hb, Math.min(hb, this.soleCorr[li] - lo * w * Math.min(1, dt / 0.08))); sb[li] += (this.soleCorr[li] - sb[li]) * Math.min(1, dt / 0.5); }
      else this.soleCorr[li] += (sb[li] - this.soleCorr[li]) * Math.min(1, dt / 0.15);
      // a lifted paw whose lowest point dips under the floor (toes curled down on a short swing) is raised just enough
      // (and clears it by at least 5% of the hip height mid-swing: the wolf's and bear's hind paws skimmed 1-1.5 cm over it)
      const lt = (1 - w) * Math.max(0, 0.05 * this.hips - lo + this.swingLift[li]); this.swingLift[li] += (lt - this.swingLift[li]) * Math.min(1, dt / 0.1);
    }
    if (this.torsoFix) { this.torsoFix = false; this.group.updateMatrixWorld(true); hideStrays(this.T, this.group, this); if (this.cfg.style?.skinSeparate && !globalThis.MOVY_NO_LIMBSEP) separateLimbs(this.T, this.group, this); if (!globalThis.MOVY_NO_TORSOFIX) fixTorsoSkin(this.T, this.group, this); }
  }
  // Tail follow-through: every tail bone's rotation (world, from rest) chases its animated target on an underdamped
  // spring, stiff at the root and loose at the tip, so the tail lags turns, whips and settles; the body's acceleration
  // (from the hips) pushes it the other way, so it bobs with the stride. style.tail: { hz: [root, tip], damping, inertia }.
  tailSpring(targets, hips, dt) {
    const T = this.T, n = targets.length, cfg = { hz: [7, 2.6], damping: 0.42, inertia: 1, ...(this.cfg.style?.tail || {}) };
    const st = this.tailSt || (this.tailSt = { q: targets.map((q) => q.clone()), w: targets.map(() => new T.Vector3()), dir: this.tail.map((o, i) => {
      const a = this.restP.get(o), b = i + 1 < n ? this.restP.get(this.tail[i + 1]) : null;
      return b ? b.clone().sub(a).normalize() : (i ? a.clone().sub(this.restP.get(this.tail[i - 1])).normalize() : new T.Vector3(0, 0, -1));
    }), hp: hips.clone(), hv: new T.Vector3(), acc: new T.Vector3(), e: new T.Quaternion(), d: new T.Vector3(), f: new T.Vector3(), dq: new T.Quaternion() });
    if (!(dt > 0)) return st.q;
    // body acceleration at the hips (smoothed, clamped): the tail feels its opposite
    const v = hips.clone().sub(st.hp).multiplyScalar(1 / dt), a = v.clone().sub(st.hv).multiplyScalar(1 / dt);
    st.hp.copy(hips); st.hv.copy(v);
    const amax = 25 * this.hips; if (a.length() > amax) a.setLength(amax);
    st.acc.lerp(a, 1 - Math.exp(-dt / 0.03));
    if (v.length() > 20 * this.hips) { targets.forEach((q, i) => { st.q[i].copy(q); st.w[i].set(0, 0, 0); }); return st.q; } // teleported
    const sub = Math.max(1, Math.ceil(dt / (1 / 120))), h = dt / sub;
    for (let i = 0; i < n; i++) {
      const u = n > 1 ? i / (n - 1) : 0, om = 2 * Math.PI * (cfg.hz[0] + (cfg.hz[1] - cfg.hz[0]) * u), q = st.q[i], w = st.w[i];
      const kin = cfg.inertia * (0.6 + 0.8 * u) / Math.max(0.05, this.hips);
      for (let k = 0; k < sub; k++) {
        st.e.copy(targets[i]).multiply(st.dq.copy(q).invert()); if (st.e.w < 0) st.e.set(-st.e.x, -st.e.y, -st.e.z, -st.e.w);
        const sn = Math.hypot(st.e.x, st.e.y, st.e.z), ang = 2 * Math.atan2(sn, st.e.w);
        st.d.set(st.e.x, st.e.y, st.e.z).multiplyScalar(sn > 1e-9 ? ang / sn : 2); // rotation error, axis * angle
        st.f.copy(st.dir[i]).applyQuaternion(q).cross(st.acc).multiplyScalar(-kin);  // inertial push: d x (-a)
        w.addScaledVector(st.d, om * om * h).addScaledVector(w, -2 * cfg.damping * om * h).addScaledVector(st.f, h);
        if (w.length() > 40) w.setLength(40);
        const wl = w.length(); if (wl > 1e-9) { st.dq.setFromAxisAngle(st.d.copy(w).multiplyScalar(1 / wl), wl * h); q.premultiply(st.dq).normalize(); }
      }
      if (q.angleTo(targets[i]) > 1.1) q.copy(targets[i].clone().slerp(q, 1.1 / q.angleTo(targets[i]))); // never far from the pose
    }
    return st.q;
  }
  // rotation Rw (world, from rest) of the neck or head limited relative to the chest rotation Rc: yaw, pitch (positive =
  // nose down) and roll in the upright rest frame, then smoothed toward the limited target
  limitLook(Rw, Rc, lim, key, dt) {
    const T = this.T, rel = Rc.clone().invert().multiply(Rw), e = new T.Euler().setFromQuaternion(rel, 'YXZ'), r = Math.PI / 180;
    e.y = Math.max(-lim.yaw * r, Math.min(lim.yaw * r, e.y)); e.x = Math.max(-lim.up * r, Math.min(lim.down * r, e.x)); e.z = Math.max(-lim.roll * r, Math.min(lim.roll * r, e.z));
    const tgt = new T.Quaternion().setFromEuler(e), prev = this.look[key];
    const q = prev ? prev.clone().slerp(tgt, 1 - Math.exp(-dt / LOOK_SMOOTH)) : tgt;
    this.look[key] = q;
    return Rc.clone().multiply(q);
  }
  // helpers that sit on a driven joint: same world rotation change as that joint, kept on its position
  applyFollowers() {
    const T = this.T;
    for (const f of this.followers) {
      const q = f.to.getWorldQuaternion(new T.Quaternion()).multiply(f.off);
      this.setWorldQ(f.b, q);
      const pw = f.to.getWorldPosition(new T.Vector3()); f.b.position.copy(f.b.parent.worldToLocal(pw)); f.b.updateWorldMatrix(false, true);
    }
  }
  // clamp a bone's twist about its own axis (toward its child, or restAxisWorld) relative to the reference pose; the
  // given (IK-placed) child keeps its world rotation, every other child follows
  limitTwist(o, max, child = null, restAxisWorld = null) {
    const T = this.T, r = this.restLocal.get(o); if (!r) return;
    let axis;
    if (restAxisWorld) axis = restAxisWorld.clone().applyQuaternion(this.restQ.get(o).clone().invert()).normalize(); // into the bone's rest frame
    else { const ch = child && child.parent === o ? child : o.children.find((x) => this.restLocal.has(x)) || o.children.find((x) => x.isBone); if (!ch) return;
      axis = (this.restLocal.get(ch)?.p || ch.position).clone().applyQuaternion(r.q.clone().invert().multiply(r.q)).normalize(); }
    if (!(axis.lengthSq() > 0.5)) return;
    const D = r.q.clone().invert().multiply(o.quaternion), pr = D.x * axis.x + D.y * axis.y + D.z * axis.z;
    const tw = new T.Quaternion(axis.x * pr, axis.y * pr, axis.z * pr, D.w).normalize(); if (tw.w < 0) tw.set(-tw.x, -tw.y, -tw.z, -tw.w);
    const ang = 2 * Math.acos(Math.min(1, tw.w)); if (ang <= max) return;
    const swing = D.clone().multiply(tw.clone().invert()), keep = tw.clone().slerp(new T.Quaternion(), 1 - max / ang);
    if (child && child.parent === o) child.updateWorldMatrix(false, false); // o may have turned since the child was set
    const kids = child && child.parent === o ? [[child, this.wq(child, new T.Quaternion())]] : []; // only the IK-placed child stays put; helper and face bones follow
    o.quaternion.copy(r.q.clone().multiply(swing).multiply(keep)); o.updateWorldMatrix(false, false);
    for (const [x, q] of kids) this.setWorldQ(x, q);
  }
  // current toe tip, carried rigidly by bone o from its rest pose
  tipNow(l, o) {
    const T = this.T, wq = this.wq(o, new T.Quaternion()), rq = this.restQ.get(o).clone().invert();
    return l.tip0.clone().sub(this.restP.get(o)).applyQuaternion(rq).applyQuaternion(wq).add(this.wp(o, new T.Vector3()));
  }
  twoBone(u, m, A, Kn, C, target) {
    const T = this.T, l1 = Kn.distanceTo(A), l2 = C.distanceTo(Kn), d = target.clone().sub(A);
    const dist = Math.min(Math.max(d.length(), Math.abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4), dn = d.normalize();
    const a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
    const pole = Kn.clone().sub(A), pp = pole.addScaledVector(dn, -pole.dot(dn)); if (pp.lengthSq() < 1e-10) return;
    const K2 = A.clone().addScaledVector(dn, a).addScaledVector(pp.normalize(), h);
    const q1 = new T.Quaternion().setFromUnitVectors(Kn.clone().sub(A).normalize(), K2.clone().sub(A).normalize());
    this.setWorldQ(u, q1.multiply(this.wq(u, new T.Quaternion())));
    m.updateWorldMatrix(false, false);
    const Kw = this.wp(m, new T.Vector3()), Cw = C.clone().sub(A).applyQuaternion(new T.Quaternion().setFromUnitVectors(Kn.clone().sub(A).normalize(), K2.clone().sub(A).normalize())).add(A);
    const q2 = new T.Quaternion().setFromUnitVectors(Cw.sub(Kw).normalize(), A.clone().addScaledVector(dn, dist).sub(Kw).normalize());
    this.setWorldQ(m, q2.multiply(this.wq(m, new T.Quaternion())));
  }
  // snout tip of rigs without a nose bone: the frontmost rest vertex that mostly follows the head
  autoNose(scene, head, fwd) {
    const T = this.T, v = new T.Vector3(); let best = null, bd = -Infinity;
    const comp = (a, i, k) => (k === 0 ? a.getX(i) : k === 1 ? a.getY(i) : k === 2 ? a.getZ(i) : a.getW(i));
    scene.traverse((o) => {
      if (!o.isSkinnedMesh) return;
      const under = o.skeleton.bones.map((b) => { for (let p = b; p; p = p.parent) if (p === head) return true; return false; });
      const g = o.geometry, si = g.attributes.skinIndex, sw = g.attributes.skinWeight;
      for (let i = 0; i < g.attributes.position.count; i++) {
        let w = 0; for (let k = 0; k < 4; k++) if (under[comp(si, i, k)]) w += comp(sw, i, k);
        if (w < 0.5) continue;
        o.getVertexPosition(i, v); v.applyMatrix4(o.matrixWorld);
        const d = v.dot(fwd); if (d > bd) { bd = d; best = v.clone(); }
      }
    });
    return best || head.getWorldPosition(new T.Vector3()).addScaledVector(fwd, 0.15 * this.hips);
  }
  setVisible(v) { this.group.visible = v; }
}
