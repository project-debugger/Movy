# Movy

**Real-time character locomotion for games.** Movy gives your humans and animals realistic walking, running, turning,
strafing, jumping and crouching from a joystick and a gait. It runs on the CPU in well under a millisecond per
character, with no animation clips to author and no engine plug-in required.

- **Humans, by motion matching** on real motion capture. This is the technique current AAA games use. Every frame the
  character continues the recorded movement that best fits where the player is heading. Blends are inertialized and
  the feet stay planted through two-bone leg IK.
- **100 movement styles** from 100STYLE, from Zombie, Old and Proud to Robot, Drunk and Aeroplane. Each style is a
  small file of 140–260 kB (19 MB for all 100), loaded only when picked. A styled character stands, walks, runs,
  side-steps and turns in that style, at its own recorded pace.
- **Animals, by a compact neural network** (0.34 MB, 8-bit weights). One model drives a dog, wolf, cat and rabbit
  through walk, trot, gallop, leap, lie down and rear up.
- **Any engine, any language.** It ships as a browser runtime (three.js) and as a single-file portable C library. The
  C library has bindings for C++, Rust, Python, Go, Java / Kotlin / Android, C#, Unity, Unreal Engine, Godot, Ruby,
  PHP, Lua, Zig, Swift, Dart, Nim and Julia. The C library and the web runtime produce identical motion.
- **Production details.** Planted feet, procedural fingers and toes, muscle deformation, dual-quaternion skinning,
  spine dynamics, first-person support, footstep and ambient sound, deterministic playback at any frame rate.

![A dog, wolf, cat and rabbit, all driven live by the same Movy animal network](docs/images/animals.jpg)

*Six species, one 0.34 MB network, running live in the demo.*

![The human walking, jogging and sprinting by motion matching](docs/images/human.jpg)

*The human walking (1.5 m/s), jogging (2.7 m/s) and sprinting (4.4 m/s) on real motion capture. The character is built
from MakeHuman's public-domain (CC0) assets.*

## Try it

```bash
git clone https://github.com/project-debugger/Movy && cd Movy
python3 -m http.server 8000
# open http://localhost:8000
```

Pick a character in the menu: **Human**, or one of the animals (dog, wolf, cat, rabbit). With the human, the
second menu picks one of 100 movement styles (`?style=Zombie` in the address starts with one). Add `?animal=wolf` or `?animal=human` to the address to start with one. On a phone, a joystick
and buttons appear instead of the keys (animals: Gallop, Leap, Lie down, Rear up; human: Jog, Sprint, Jump, Crouch, Strafe, 1st for first person).

- **Animals**: `WASD` move, `Shift` gallop, `Z` walk, `Space` leap, `E` lie down, `L` rear up.
- **Human**: `WASD` walk, `Shift` jog, `R` sprint (from a standstill it walks a few steps and breaks into the run off a planted
  foot, about 1.5 s after setting off, as people do), `Space` jump (a standing, forward or running jump, whichever
  fits how it is moving), hold `X` to crouch (crouched standing and walking), hold `C` to strafe (keep facing where the
  camera looks, so `A`/`D` side-step and `S` walks backwards), `V` first person: the camera at the eyes (head bob
  mostly smoothed out), the body below it (look down to see the legs walking), always facing where you look while the
  legs walk any way, the upper body bending with the view up and down.
- Drag to turn the camera, wheel to zoom.

![The demo: a wolf trotting, with the animal picker, speed and per-frame cost](docs/images/demo.jpg)

## What's in the box

| Path | What it is |
|---|---|
| `models/Movy-Animals.gguf` | The animal model: 0.32 M weights (int8 experts, float16 rest) + metadata in one 0.34 MB [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file |
| `models/Movy-Humans.gguf` | The human model: 0.52 M weights, same format, 0.55 MB |
| `models/Movy-Dog-Moves.gguf` | The animals' motion database for motion matching: 26.5 minutes of real recorded dog standing, walking, trotting, cantering, galloping and turning (the MANN dog motion capture, locomotion only), 30 Hz pose + 60 Hz root and contacts, compressed, 2.4 MB |
| `models/Movy-Moves.gguf` | The human's motion database for motion matching: 8.6 minutes of real recorded walking, turning, running, stopping, side and back steps, standing, jumping and crouching (CMU and 100STYLE motion capture, retargeted), 16-bit, 5.5 MB |
| `models/styles/` | 100 movement styles (100STYLE, CC BY 4.0): one file each, 140–260 kB (19 MB in all), with `index.json` listing them with descriptions. Each holds the style's idle, walks and runs in every direction, and transitions, about two minutes stored at 30 fps and rebuilt to 60 on load (0.1 mm mean error), delta-coded and zlib-compressed |
| `runtime/web/motionmatch.js` | `MotionDB`: motion matching over that database (search features, mirrored copies, a 0.5 ms brute-force search, inertialized blends) |
| `runtime/web/dogmatch.js` | `DogMotionDB`: motion matching for the four-legged animals over that database (four paws, hips and the next second of travel as search features, mirrored copies, a block-bounded search of ~1 ms) |
| `runtime/web/animalnet.js` | `DogNet` (the network, shared by both models: WebAssembly SIMD with a plain-JS fallback) and `NeuralAnimal` (controller: input → path → network → pose, paw planting, actions) |
| `runtime/web/humannet.js` | `NeuralHuman`: the biped controller (walk / run / sprint, runs that start off a planted foot, facing separate from travel for strafing, smooth stops, root motion kept honest by the planted feet, heel-and-ball foot planting with soft two-bone IK and quick re-steps in sharp turns, idle breathing / sway / weight shifts / glances, the head leading turns) and, without a character file, a clothed body built from shapes |
| `runtime/web/humanmesh.js` | Poses the realistic human character (53-bone skeleton) from the network's 28 joints: spine, head and feet turn as the network's do relative to its standing pose, two-bone leg IK pins the ball of the foot where the network's is, elbows bend in the network's arm plane, fingers (3 joints each, thumbs too) rest in a relaxed curl, close loosely as it runs, trail the hand's swing like real ones and each drift on their own a little; biceps swell with elbow bend and forearms with grip (skin and sleeves alike), quadriceps tense while a leg carries the body on a bent knee and calves on push-off and landing (through the jeans) |
| `runtime/web/animalmesh.js` | Drives a skinned glTF animal from the network's joints: bone map per model, two-bone leg IK, flat planted paws, head and neck limits, twist limits, soles kept on the ground, tail follow-through springs, per-species back stiffness, muscles that tense in their bellies (not whole limbs) with load, joint bend and effort, breathing, a belly that sways under its own weight |
| `runtime/web/rabbitgait.js` | The rabbit's own gait (hop-walk and half-bound) for legs and back, steered by the network |
| `runtime/web/animals.js` | Per-species proportions, speeds and styles (also draws a simple primitive body when no model is loaded) |
| `runtime/web/gguf.js` | GGUF reader (float16 and int8 tensors, about 50 lines) |
| `runtime/web/wasm/` | Source of the SIMD kernel (`mix_simd.wat`) and the script that rebuilds the embedded module |
| `assets/models/` | 10 rigged animal models (glTF, 0.2–1.9 MB each), Creative Commons, credited in [NOTICE](NOTICE), and `human.glb`: a young man in a t-shirt, jeans and sneakers (2.9 MB, 17.5 k vertices, 53 bones), built from MakeHuman's CC0 assets by `tools/make_human_model.py` |
| `runtime/c/` | The human's motion matching as a portable C library (`movy.h` / `movy.c`, one file, no dependencies): the same controller as the web runtime, joint for joint (`tools/parity.cjs`), plus world positions and bone rotations for your own skeleton, Unity / Unreal axes, tests, CMake and Make builds |
| `runtime/bindings/` | Movy in C++, Rust, Python, Go, Java / Kotlin / Android, C# (.NET, Unity, Godot), Unreal, Ruby, PHP, Lua, Zig, Swift, Dart, Nim and Julia ([docs/INTEGRATION.md](docs/INTEGRATION.md)); `test_all.sh` runs each one's tests |
| `training/` | Everything to retrain both models from the raw motion capture and pack them (`cmudata.py`: CMU walks and runs retargeted onto the human skeleton) |
| `tools/` | Headless benchmarks and checks (cost, smoothness, foot sliding, responsiveness, JS/PyTorch parity), a frame capturer and a CPU profiler |
| `index.html` | The playable demo |

## Use it in your own page

```js
import * as THREE from 'three';
import { readMovyNet } from './runtime/web/gguf.js';
import { DogNet, NeuralAnimal } from './runtime/web/animalnet.js';
import { NeuralHuman } from './runtime/web/humannet.js';
import { loadAnimalModel } from './runtime/web/animalmesh.js';
import { loadHumanModel } from './runtime/web/humanmesh.js';

const load = async (url) => { const { meta, buffer } = readMovyNet(await (await fetch(url)).arrayBuffer()); return new DogNet(meta, buffer); };
const animalNet = await load('models/Movy-Animals.gguf');             // one network, shared by every animal
const humanNet = await load('models/Movy-Humans.gguf');               // one network, shared by every human

const fetchBuffer = async (p) => (await fetch(p)).arrayBuffer();
const model = await loadAnimalModel(THREE, 'wolf', fetchBuffer);  // or null for a simple primitive body
const wolf = new NeuralAnimal(THREE, scene, 'wolf', animalNet, model);
const body = await loadHumanModel(THREE, fetchBuffer);            // assets/models/human.glb (or leave it out: a body built from shapes)
const person = new NeuralHuman(THREE, scene, humanNet, { model: body });

// every frame: world-space direction (x, z), a gait, an optional one-shot action and (humans) facing
wolf.update({ move: [0, 1], gait: 'run', action: null }, dt);    // gaits 'walk' | 'run' | 'sprint'; actions 'jump', 'sit', 'block' (rear up)
person.update({ move: [1, 0], gait: 'walk', face: [0, 1] }, dt);  // gaits 'crouch' | 'walk' | 'run' | 'sprint'; face: null = face the travel direction;
                                                                  // with motion matching (opts.moves), action: 'jump' and 'crouch' crouches (else: slowest walk)
wolf.speed; person.speed;          // current ground speed, m/s
wolf.worldXZ(); person.worldXZ();  // position, for your camera
```

Both controllers step their network at a fixed 60 Hz and interpolate between steps, so they behave the same at
any frame rate. To use your own rigged animal, add an entry to `ANIMAL_MODELS` in `animalmesh.js`: the file name,
hip height, and the names of its pelvis, spine, neck, head, four leg chains and tail bones.

## Use it in your game, in any language

The human's motion matching also comes as a small portable C library (`runtime/c`). It needs one source file and runs
the same controller as the web runtime (identical to 0.001 mm on every joint and frame, `node tools/parity.cjs`). It
has bindings for C++, Rust, Python, Go, Java, Kotlin and Android, C#, Unity, Unreal, Godot, Ruby, PHP, Lua, Zig,
Swift, Dart, Nim and Julia. Every binding that has a toolchain here was run with its tests (`runtime/bindings/test_all.sh`):
C, C++, Rust, Python, Go, Java, C#, Ruby, PHP, Lua and Zig.

```rust
let db = movy::Database::load("models/Movy-Moves.gguf")?;
let mut hero = movy::Character::new(&db);
hero.update(&movy::Input { movement: [0.0, 1.0], gait: movy::Gait::Jog, ..Default::default() }, dt);
let joints = hero.positions();   // 28 world positions; hero.rotations(): 28 quaternions for your skeleton
```

See **[docs/INTEGRATION.md](docs/INTEGRATION.md)** for each language's snippet and for driving any rig:

- a retargeting recipe for any rest pose, T-pose or A-pose, verified numerically;
- ready-made components for a Unity Humanoid, an Unreal PoseableMesh and a Godot Skeleton3D;
- Unity and Unreal axes and units, converted for you;
- root motion, footsteps, threading and cost (about 85 µs per character per frame).

## How it works

The human has two drivers. By default the demo moves it with **motion matching** (the way current AAA games move their
characters): it plays real recorded motion from `models/Movy-Moves.gguf` and, ten times a second, jumps to the recorded
frame whose feet, hips and next second of travel best fit where the player wants to go, blending each jump away over
~0.1 s. What you see is real human motion, never an average of it. The neural network (below) is the small, file-light
alternative (`?human=net` in the demo) and the animals' only driver.

Both networks are **mode-adaptive neural networks** (after Zhang, Starke, Komura and Saito, *Mode-Adaptive Neural
Networks for Quadruped Motion Control*, SIGGRAPH 2018), trained from scratch in this project: the animal one on the
authors' dog motion capture, the human one on the 100STYLE human motion capture (Mason, Starke and Komura, I3D 2022)
and walks and runs from the CMU Graphics Lab Motion Capture Database.

```
joystick ─► desired path (spring, 1 s ahead) ─┐
past 1 s of root motion ──────────────────────┼─► gating net ─► blend of 4 experts ─► next pose,
current pose + joint velocities ──────────────┘   (24→64→64→4)   (279→128→128→205)    root motion, future path,
                                                                                       paw / foot contacts
                                       ▲                                                   │
                                       └────────────── autoregressive: fed back ───────────┘
```

- **Input (animals: 279 values)**: 13 path samples from 1 s in the past to 1 s in the future (position, facing,
  velocity, and three action labels: lie, jump, rear), then the 27 joint positions and velocities in the body's frame.
  **Humans (259 values)**: the same path with one gait label (walk / run), then 28 joints.
- **Gating network (24 inputs)**: paw or foot velocities, root velocity, path velocity (and, for humans, facing) at
  +0.5 s and +1 s, and the labels. It decides how much of each of the 4 experts to use, so walking, trotting,
  galloping, running and the actions get their own weights without anyone labelling gaits frame by frame.
- **Output (animals 205, humans 211 values)**: the next pose and joint velocities, root velocity and turn rate, the
  network's own prediction of the next 1 s of path (blended with the player's input on the next step), and 4 contacts
  (animals: paws; humans: heel and ball of each foot).
- **8-bit weights**: the expert weights are stored as int8 with one float16 scale per expert and output, after a
  short quantisation-aware fine-tune (`--quant int8`); the validation loss is unchanged by the rounding. The runtime
  expands them to float32 once, at load.
- **Runtime extras** (not learned): inputs clamped to 8 standard deviations so harsh input can't make the network
  diverge; bone lengths restored every step; planted paws and feet pinned until they fall 20 cm behind the network's
  (animals, at the recorded dog's size, scaled with the body) / 10 cm (humans); the player path's spring half-life is 0.08 s for animals and 0.16 s for humans.
- **Human running** comes from CMU's motion capture, retargeted onto the 100STYLE skeleton (`training/cmudata.py`:
  bones point where CMU's do at 100STYLE's lengths, feet keep their pitch, spine and neck angles are calibrated
  between the two marker sets, tilted floors levelled, planted feet unslid, the T-pose each file starts with dropped).
  CMU's room holds two or three running strides, too few for a network to learn to keep running on its own: each
  run's steady gait cycle is found (a cycle whose last frame matches its first) and repeated in place into an 8 s run,
  between the recording's own start and stop. A last training phase feeds the network its own predictions for 30
  frames at a time, so it learns to stay on its feet in its own loop. The network keeps a run going far better than it
  breaks into one, so the controller starts a run off a planted foot once the body walks at speed, telling the
  network on that step that it has been running for the last second; a run that still slips is re-entered the same
  way, and a running path turns at 3 rad/s (a curve, not a pivot).
- **Other species**: the dog's motion is re-proportioned to each body (leg lengths measured on the model)
  and time-scaled by size, so big animals step more slowly. Per-species styles sit on top: elephants never gallop,
  horses run faster, cats and foxes step quicker, and horses, elephants and bears keep a stiffer back and shoulder
  blades than the dog the motion comes from.
- **Rabbits** move their own way (`runtime/web/rabbitgait.js`): a dog's legs are the wrong pattern for an animal that
  hops, so the network only steers the rabbit (path, speed, turns, and the leap / lie down / rear up actions, which
  cross-fade in) while its legs and back follow a rabbit gait. Slowly, it hop-walks: the front paws step one after the
  other, then both hind feet come forward together under the body (lifting only once both front paws are down), the
  back rounding as they come through and the body surging forward with each hop. Fast, it half-bounds: both hind feet
  push off together into a flight, the front paws land one after the other, the back curls so the hind feet swing
  forward beside them, and it runs on its toes. Planted paws stay exactly where they landed; when it stops, it
  finishes its step and sits. Before (mirrored dog legs) and now:

  ![The rabbit before (dog legs) and now (hop-walk and half-bound)](docs/images/rabbit_before_after.jpg)

- **Planted paws** (all animals; found on the fox): each paw's toe bone starts every frame at its rest angle on the paw,
  as the paw's aim assumes. Left at the angle the last frame gave it, the fox's long hind toes held the planted toe tip
  6-8 cm off its spot, and its paws slid 0.75 body lengths a second against its network's 0.55. After the toe is
  levelled on the ground the leg is aimed once more, so the tip stays where it was planted. Paw slide: fox 0.59, dog
  0.52, wolf 0.41, bear 0.35 (before: 0.75, 0.54, 0.45, 0.37). The fox's shoulder blades also move with its front
  legs now (60% of the dog's swing); they were left out of its rig map.

- **The fox and the bear are gone**: their models' skinning (skin weighted to two legs at once, stray geometry) left
  them stretching and tearing in motion, beyond what fixing the weights in code could repair. The notes below that
  mention them record work done while they were in. With better-rigged models they can come back: the rig config in
  `runtime/web/animalmesh.js` (`ANIMAL_MODELS`) takes any rigged quadruped.
- **Smoother animals** (measured on the rendered bones over the 40 s benchmark script):
  - The levelling of the body (below) was blended from the levelled pose whenever the matcher moved to a new recording,
    so each move applied it twice for a moment; blends now start from the pose before levelling, and the levelling
    itself follows a critically damped spring. Spine, head and tail jerk back to their unlevelled values (dog spine 2376
    -> 1690).
  - Hand-overs: back from an action (a leap's landing) the recorded motion starts with the joints' own speed, not from
    rest; into an action (lying down, rearing up) the network's first poses are blended from the recorded one over
    ~0.2 s, on the drawn pose only (fed back to the network as its input, the blend made the wolf's leg shake).
  - Jerk: dog 3002 -> 2522, wolf 2208 -> 1950, cat 3774 -> 3367; the wolf's worst jolts (99.9th percentile) 158k -> 103k.
- **Skin and shadows** (all animals):
  - Shadows: the body is drawn with dual-quaternion skinning and its muscles, but the shadow was drawn with three.js's
    default depth material: linear skinning, no muscles, so the shadow showed a stretched, pinched body the animal
    itself did not have. The shadow (depth and distance materials) now runs the same shader patch.
  - Level bodies: the recorded dog carries its body rolled ~4 degrees to one side on average (standing and walking),
    so every animal on motion matching looked crooked from behind. The slow average roll of the hips and of the
    shoulders, each measured as the rig frames the body (the left-right line made square to the spine), is taken
    out (over ~1 s moving, ~0.1 s standing); the roll that comes and goes with each step stays. Standing tilt 3-4 ->
    within ~1.5 degrees, walking 4 -> within ~1.5.
  - Skin weighted to two legs at once (`style.skinSeparate`, the cat and the bear): the models weight some belly and
    crotch skin to two legs together (the cat's to both lower legs, the bear's to its front and hind legs, up to four
    leg bones on one point), so it was pulled between them and tore into flaps. Such skin, above the knees, is moved
    onto the nearest body bone, two rings around it 60% and 30%, each point's rest position solved again so the
    standing shape is unchanged. The cat's worst stretch 50x -> 11x (its 99th percentile 12.6x -> 4.5x); the bear's
    flap between the hind legs is gone. (Measured per skin edge, against standing; on the dog, wolf and fox it made
    things worse, so they keep their own weights.)
  - The belly re-weighting fades in from the leg roots (cut off sharply 15% of the way from the hips, the bear's
    inner thigh tore into a jagged flap next to the cut).
  - Stray pieces: a loose triangle in the bear model, weighted to its nose but lying under the floor between the hind
    paws (a dark sliver on the ground), is collapsed: pieces of at most 8 points farther than 0.6 hip heights from all
    their bones are not drawn.
  - The bear carries its head 18 degrees lower than the dog (`headLift: -18`), at or below its shoulder hump.
  - What is left is the models' own skinning: per skin edge, stretched past 1.5x walking and running, the dog and
    wolf 2.4%, the fox 4-11%, the bear 7%, the rabbit 8%, the cat 8%. Better-skinned models of those animals would
    take it further.
- **Real recorded dog motion (motion matching)** (dog, wolf, cat): moving and turning now play back the real
  dog motion capture the network learned from, the way the human plays back real human motion. Ten times a second the
  matcher (`runtime/web/dogmatch.js`) looks through 26.5 minutes of recorded standing, walking, trotting, cantering,
  galloping and turning (and their mirror images) for the moment whose four paws, hips and next second of travel best
  fit the animal's current step and where it is steered, and plays on from there, each move blended away over ~0.1 s.
  The network still plays lying down, sitting, leaping and rearing up, handing over both ways; the rabbit keeps its own
  hopping gait. `?animals=net` in the demo shows the network instead.
  - Turning on the spot the dog takes the real dog's turning steps: 39 steps in 10 s of standing turns against the
    network's 16, the paws stepping round as the body turns.
  - Paw slide: dog 0.13 -> 0.08, bear 0.11 -> 0.10; a 90-degree turn at a run 0.95 -> 0.78 s. No frozen legs. The
    recorded motion is crisper than the network's averaged poses (jerk +20-25%); stops take a little longer (0.66 ->
    0.95 s for the dog), as the recordings' own stops do.
  - The leg reach into turns (below) is the network's only: the recorded steps already turn as a real dog's do.
  - Search: ~1 ms (median 0.9 ms, at most ~2.4 ms on a desktop) over 95k frames, ten times a second.
- **Turning on the spot** (all animals): the network often keeps a paw marked as planted while the body swings round over
  it. Starting a turn from a stand, the front legs stood frozen 18-28% of the time (dog 25%, bear 28%) while the body
  pivoted on them, then slid. A planted paw that is stuck while the body turns now takes a quick step: it lifts on an
  arc and lands where the network's paw is, in about 0.2 s, never both of a pair at once. Stuck means held over 0.5 s
  more than 6 cm (of a dog's size) behind the network's paw, or 15 cm behind at any time, while the body turns faster
  than the species' `style.stepTurn` (dog and fox 1.5 rad/s, cat 0.5, wolf 0.3, bear 0.25).
  - A first version stepped any paw 6 cm behind, and so fired almost every stride: walking a circle the dog took 50 added
    steps on top of its own 55, overriding the gait the data has. Now the dog and fox circle on their own steps only
    (dog 1 added in 55, fox 0 in 64); quick steps come only in pivots and sharp cuts.
  - Frozen legs in standing turns, tight turns and reversals: 0% for the dog, cat and fox (fox hind 0.5% in reversals).
    The wolf's hind legs still pause in 9.5% of reversals and the bear's in 7% of standing turns, in the network's own
    pose (no paw is held there to step). Planted paws also slide less (dog 0.52 -> 0.45, fox 0.59 -> 0.39, cat
    0.89 -> 0.62, bear 0.35 -> 0.20).
  - Retraining with turning samples drawn more often (`train_mann.py --turn-weight`, 1 and 3, with and without input
    noise and a planted-paw loss) did not help: every version slid more (dog 0.81-1.16 against 0.45) or, running on its
    own output, stopped stepping in some circles. The shipped network is unchanged.
- **Step rates from the biomechanics literature**: across 16 species from mice to horses, stride frequency at equivalent
  speeds scales with about body mass^-0.15 (Heglund & Taylor 1988, J. Exp. Biol. 138:301). Taking the dog (~10 kg) as
  the reference, Movy's trotting step rates matched that for the wolf (~40 kg: 1.62 Hz, predicted 1.76) and bear
  (~250 kg: 1.29, predicted 1.34), but the cat (~4 kg) stepped 3.02 Hz against 2.49 and the fox (~6 kg) 2.47 against
  2.34. Their cadence is now set from it (cat 1.1 -> 0.91, fox 1.08 -> 1.02). Cat: paw slide 0.62 -> 0.48, jerk
  3650 -> 2560; fox: slide 0.39 -> 0.32. The wolf and bear keep theirs: faster steps for the wolf (+4-8%) froze its
  hind legs in reversals 9.5% -> 21-24% of the time. The walking footfall pattern is the dog data's for every species,
  which matches the literature for these animals (moderate and large mammals walk with ~25% footfall phase and a duty
  factor around 0.6-0.7; Usherwood & Self Davies 2017, eLife 6:e29495).
- **Paws lift and are placed, not slid** (all animals): split by cause, a turning paw slid for two reasons.
  - Dragged (40-70%): the body turned or moved away from a planted paw and the paw was pulled along, often by the
    straightened leg that could no longer reach it. Now a planted paw that falls 0.75 of maxLag behind, or out of the
    leg's reach, lifts: late in its stance (the network's contact under 0.8) it lifts off early and follows the network's
    own swing; earlier it takes a quick step on a 7 cm arc (dog size).
  - Skimming (30-80% walking): the network's swings can pass within 1-4 cm of the floor. A paw moving over the ground
    unplanted now clears it by 7 cm (dog size, scaled to the animal), easing in with its speed, so it lifts and lands.

  Paw slide (bench): dog 0.45 -> 0.08, fox 0.32 -> 0.08, cat 0.48 -> 0.17, wolf 0.23 -> 0.14, bear 0.14 -> 0.11; in a
  walking circle the dog's grounded paws 0.54 -> 0.02 m/s. Legs frozen in turns: 0% for all five (the wolf's reversals
  were 9.5%, the bear's standing turns 7%). Jerk unchanged (dog +3%).
- **Stepping into a turn** (all animals): turning, the network's swings marched in place under the pivoting body, the
  front legs staying tucked under it while it swung round. A swinging paw now aims for where it belongs once the body
  has turned on: its spot rotated about the body by the yaw rate x 0.2 s (`style.turnLead`, at most 26 degrees), so the
  leading leg reaches out into the turn and lands in the new direction; on touchdown it stays there and the lead fades.
- **Muscle groups** (as anatomy has them): each leg segment's muscles are split into the group in front of the bone
  and the group behind it, firing at different moments, so muscles roll from back to front with every stride.
  - In front: the flexors and protractors that swing the leg forward (brachiocephalicus over the shoulder, biceps,
    quadriceps, tibialis). They tense as the paw swings forward.
  - Behind: the extensors that carry the weight and push off (triceps, hamstrings and gluteals, gastrocnemius). They
    tense through the stance, most on a bent, loaded leg.
  - Per family:
    - canids (dog, wolf, fox): lean, defined triceps and hamstrings over long-tendoned lower legs;
    - the cat: a powerful hind push and shoulder blades that ride up over the back with each step;
    - the bear: a heavy shoulder hump and forearms under its fat;
    - the rabbit: everything in the hind thighs and calves.
- **Paws on the floor** (wolf, bear): the rig measures each planted paw's real sole height from its skin. Watching only
  the pads lowest in the flat rest pose, it missed the claws and toes going lowest as the paw tipped. And it tracked
  through the push-off, when the heel rises, so the next step landed 5 cm deep. The wolf's and bear's hind paws
  skimmed through the floor mid-swing.
  - The paw's possible lowest points are now taken at every tilt.
  - For long-heeled hind paws (`style.soleStep`) the correction follows only the flat stance and eases back between
    steps.
  - A lifted paw clears the floor by at least 5% of the hip height.

  Planted hind soles now sit within 2 cm of the floor (was 5), and swinging paws clear it by 4-5 cm.
- **Turning circles for every size**: the network's space is the dog's for every species, and a big animal's clock runs
  slower. So a bear or wolf following the stick round a steady circle was, to the network, turning far tighter than
  anything in the dog data, and it stepped up and down on the spot. Its paws travelled 0.4-0.5 hip heights a step,
  against 1.2-1.4 walking straight. On the move a turn now keeps a radius of at least ~1.9 hip heights, as in the
  dog's own circles; standing turns still pivot. Steps round a circle: wolf 0.52 -> 1.26, bear 0.50 -> 1.13 hip heights
  walking, bear trotting 0.54 -> 1.83, the dog's unchanged. Feet also slide less (dog 0.37 -> 0.17, cat 0.59 -> 0.28).
  Only animals with a slower clock than the dog's are limited: the dog, fox and cat turn as sharply as the data has it
  (limited for all, turns read as a ship's). The wolf is limited only walking (quick turns at speed: 1.1 s for 90
  degrees); the bear also trotting, on wide arcs.
- **Bellies that hang from the body**: some models weight the underside of the torso to the leg bones. The bear's belly
  was ~40% on its right legs' thigh and shin bones, the cat's ~37% on its legs, so every stride dragged the belly after a
  leg and it ballooned toward the ground. On the first standing frame the centre strip of the belly, between the leg
  roots, is moved onto the spine bones. Each point's rest position is solved again so the standing shape is unchanged.
  The bear's belly bounce against its body halved: walking 0.13 -> 0.07 hip heights, trotting 0.25 -> 0.15. The bear's
  back also bends half as much as the dog's (bears are stiff-backed).
- **Species traits from field observation**: foxes and wolves trot single-tracked, their paws placed almost in one line
  under the body (track 0.45 / 0.55 of the dog's width), and cats walk close to it. Bears walk wide and flat on their
  soles (plantigrade hind feet), where the canids and cats walk on their toes.

### Motion matching (the human)

- **Database** (`training/build_motion_db.py`): CMU subject 16 (walks, veers, 90-degree turns, slow stops; runs with
  veers, turns and sudden stops), 69 (walking and turning round, turning on the spot, walking backwards), 35, 104 and
  127 (straight walks and runs, fast runs, starts and stops), three steady runs looped into 8 s runs, and 100STYLE's
  standing and side-stepping; jumps (CMU 16: standing, high and forward jumps; 127: running jumps over an obstacle) and
  100STYLE's BentKnees style (standing and walking forwards, backwards, sideways and turning on bent knees, the torso
  upright: a game's crouch): 31,310 frames at
  60 fps, every one also used mirrored, so a turn recorded one way serves both. Positions in the body's frame in
  millimetres (int16), root motion per frame, heel and ball contacts, and each recording's kind (moving, jump, crouch).
- **Search** (`runtime/web/motionmatch.js`): 27 features per frame (feet positions and velocities, hip velocity, the
  root's position and facing a third, two thirds and one second ahead), each group normalised and weighted; a brute
  force pass over all 62,620 frames takes 0.5 ms; it only looks at frames of the kind wanted (crouched ones while
  crouch is held). It runs ten times a second, at once when the input changes sharply,
  and when a recording runs out; it jumps only when the new match is clearly better than playing on, and never to the
  frames just behind or ahead of the one playing (jumping back a few frames again and again made a recording loop on the
  spot). It jumps ~2 times a second.
- **Blends**: inertialization: at a jump the old pose's offset from the new one and its velocity decay on a critically
  damped spring (half-life 0.1 s; 0.2 s crouching down or standing up), so nothing pops and nothing cross-fades into
  mush.
- **Feet**: CMU's actors, retargeted, stepped ~3 cm narrower than 100STYLE's on the same skeleton (ankles 12.5 vs
  15.5 cm apart walking): on the character the knees brushed and the legs looked crossed, so the database moves each
  CMU lower leg out 1.5 cm. Planted feet are held softly: they ease toward the recording's foot over ~0.4 s, only
  taking out what blends and steering add, never pinned and snapped on with a quick re-step. The leg solver bends the
  knee toward the recorded knee plus a little of the body's forward: on a nearly straight leg the recorded knee lies
  almost on the hip-ankle line and its sideways direction is noise, which flicked the knee sideways or backwards for a
  frame or two in turns (knees snapping at up to ~1000 m/s^2; now ~210-300, as walking and running straight).
- **Spine**: CMU's walkers tip every spine segment ~4 degrees further forward than 100STYLE's (and even those tip the
  pelvis ~5 degrees from standing): a straight stand, a curved, forward-tipped walk. Real people keep their standing
  spine walking, leaning ~2 degrees; running ~7 from the ankles with a straight back. The database turns each segment
  (hips to lower spine ... neck to head) of every clip to that, judged on its walking (or else running) frames.
- **Against a filmed walker**: the same pose tracker (MediaPipe) run on a real man's casual walk filmed from the side and
  on the character rendered from the side: the arms swung half as far (28 against 56 degrees) and hung behind the body
  (5 forward / 23 back against 34 / 22), elbows bent more (29 against 16). The rig now swings the arms 2.4x about their
  own average, 2 degrees forward, elbows 15 straighter: swing 52 (32 / 20), elbows 20, 109 steps a minute against the
  walker's 107, trunk, head and hip bob as his.
- **A man's walk, from the front and behind**: the same tracker on a real man filmed from the front, and the
  character's walk measured in 3D. The recordings' pelvis swivelled 11 degrees and dropped 11.5 each stride, about what
  gait labs measure in women (11 and 9). In men the figures are about 7-8 and 6, and the swaying, swivelling hips read
  as a catwalk. Two changes fix it.
  - The rig now tilts the pelvis with its hip joints. It used to take the tilt from the lower spine, so every side-bend
    of the waist rocked the hips with it.
  - A draw-only layer (`gaitTone`) takes 40% out of the hips' swivel and 25% out of their drop about their slow mean,
    capped at a few degrees so a pelvis leading a quick turn is left alone.

  The walk now has 7 degrees of swivel and 5.6 of drop. The chest keeps its own turn, so the shoulders counter-rotate
  against the hips as men's do. The step width (feet ~20 cm apart) is already wider than the filmed man's, and the
  arms swing beside the body without crossing in front of it.
- **Movement styles**: each of 100STYLE's 100 styles is its own small file. `MotionDB.addStyle` appends one to the
  database; its frames are tagged with the style and use the base's feature normalisation, so costs compare.
  - A character set to a style (`NeuralHuman.setStyle`) searches only that style's frames for standing and moving, and
    the base's for jumps and crouching. It falls back to the base if the style has nothing usable.
  - It moves at the style's own recorded paces: the medians of its forward, sideways and backward walks and runs.
    Old shuffles at 0.22 m/s; Angry strides at 1.7.
  - The base walk's finishing touches are off for a style (arm swing, trunk lean, hip tone, run form, straightened
    wrists), so the style plays as recorded.
  - Planted feet slide no more than in the base motion (0.11-0.21 m/s against 0.12-0.33).
- **Turning round on the feet**: pulled back without strafing, the matcher first chose a backward walk (recorded for
  strafing), then a turning recording, and the controller spun the body round the rest of the way over sliding feet.
  Backward walks and runs (100STYLE's BW / BR) are now used only while strafing, so the body turns round. While it
  turns fast (over 1.5 rad/s), a planted foot that falls 8 cm behind the recording's takes a quick step (lifted 3 cm,
  0.22 s), never both at once. Grounded-foot slide in a walking turn-round: 0.26 -> 0.15 m/s; crouched 0.51 -> 0.31.
- **Arms when crouching**: the recorded bent-knee walk carries its hands nearly still (7 cm of swing). Crouch-walking, each
  arm now swings with the opposite leg, up to 12 degrees about the shoulder (about 35 cm of hand travel, like a walk's).
  A movement style's arms are kept when crouching in it, the crouch itself being the base's recording: folded, raised,
  on the hips or behind the back. They are remembered in the chest's own frame while the style plays, and taken from
  its standing recording until then.
- **Running form, crouch and jumps against filmed references**: a real runner and sprinter (side view, the same pose
  tracker on both): the trunk now leans 4 degrees further into a jog and 11 into a sprint, and the running arms swing
  wider about their average and further back (the recorded runners' never went behind the body). A game's combat crouch
  is deeper than the recorded bent-knee walk: crouched, the hips sink 18 cm further and the torso tips 25 degrees
  forward about them (only what is drawn; the feet stay put, the knees bend to reach them and push out over the toes).
  Jumps: the best-fitting wind-up of each jump recording, then one picked at random among those within 35% of the best,
  so the same run-up gives different jumps (3-4 recordings each, standing, walking, jogging, sprinting, each mirrored).
- **Hands and body**: the body's volume as capsules (torso, thighs), their radii measured from the character's own mesh;
  the elbows, wrists and hands are kept out of them, then the character's own hand (its arm bones are not the
  recording's lengths) by turning the whole arm out about the shoulder. Hands inside the body: walking 22% -> 0% of
  frames, jogging / sprinting 20-25% -> 6-8% (brief brushes, at most 4 cm), crouch-walking 66% -> 11%; crouched, the
  arms hang from the shoulders instead of tipping with the torso. And a soft body: where a hand presses into the body,
  legs or clothes, the surface gives way around it (vertex shader, after skinning; the arms and hands never dent).
- **A living spine**: the shoulders counter-rotate against the hips 1.6x the recordings (chest twist walking 16.5 ->
  23.5 degrees), and on an underdamped spring (~2.2 Hz) the chest leans into speeding up and slowing down (forward /
  back lean in jogging starts and stops 20 -> 28 degrees) and into turns, more at speed.
- **Starting to walk**: each frame of the database knows the top speed its recording reaches in the next 1.5 s, and
  walking never matches frames about to run (the first steps of a run from standing fit a standstill well: the
  character surged to 2 m/s and slowed back to a walk); jogging never those about to sprint.
- **Arms without snaps**: the walking arm swing is widened from a smoothed copy of the arm's angle (widening the raw
  angle widened every wobble and blend with it), the elbow's bend direction eases over 0.05 s (a nearly straight
  elbow's own is noise), the arms', hands' and head's recorded directions are cleaned like the feet, and the arm bones
  have a speed limit of 14 degrees a frame (840 a second; a sprinter's peaks ~500). Arm snaps over 10 degrees in a
  minute of random play: 435-614 -> 6-15; over 15: 0. Crouched, the arms angle a little forward and out (hands inside
  the legs 33-50% -> 0%).
- **Feet without snaps**: the feet and toes get a speed limit too (18 degrees a frame); leg snaps over 10 degrees in a
  minute of random play 60-176 -> 4-7, over 15: 0-1. Relaxed hands curl their fingers more (24-36 degrees at the
  knuckles, more toward the little finger), as people's do.
- **Hands**: walking, the recorded forearms turned the palms forward and up on each forward swing (up to 60 degrees; a
  walker's stay toward the thigh within ~15), a beckoning, limp-handed look: three quarters of that turn is rolled out
  (hand, and forearm half as much; now 0-13 degrees). The hand stays in line with the forearm; the model's splayed
  fingers close together and the thumb rests along the index finger; the fingers barely flick with the swing. Crouched,
  the arms hang nearly straight.
- **Strafing**: 100STYLE's side-stepping run, backward walk and backward jog are in the database too: side-steps ~1.0
  m/s walking and ~1.6 jogging, backing up ~0.85 and ~1.25 (were 0.65 for all). Moving diagonally forward while facing a
  direction, the hips turn 70% toward the travel and the upper body twists back to face it, so a forward walk carries
  the diagonal (foot slide 0.36 -> 0.18 m/s). The hands' and body's collision shapes are 80% of the mesh's loose clothes
  (they had kept the walking hands ~5 cm out from the body: arms swinging wide).
- **Strafing sideways, as action games do it**: moving straight sideways while facing a direction played the recorded
  side-steps, which at a jog read as a skipping gallop (feet spreading wide and snapping together). Now, as in
  shooters and open-world games, the hips and legs turn toward the travel (85% of the way, at most 69 degrees) and run
  a normal forward stride, the legs passing one another, while the chest and head twist back to keep facing; the
  side-step pace limit applies only to what is left sideways (21 degrees going straight sideways), so a sideways jog
  goes at the jog's pace. Past ~100 degrees (backing away) the hips come back round and the recorded back-pedals take
  over. Web and C runtimes alike (`strafeHips`).
- **Hands that do not clip (soft body)**: where a hand or forearm presses into the body, the legs or the clothes, the
  surface gives way around it: after skinning, every body and clothes vertex inside a contact capsule is pushed out to
  its skin, with a soft 2 cm shoulder so the dent has no crease (the arms and hands themselves never dent). The
  capsules come from the bones as posed: wrist to past the middle fingertip (the whole hand: a 5.5 cm sphere at the
  palm had left the fingers poking into the jeans) and elbow to wrist (the forearm brushing the hip). The shadow uses
  the same shader (it knew neither the muscles nor the dents). The arms are still turned out of the body's capsules
  first, as before; the dents take the last few centimetres.
- **Day and night, shadows and light** (`runtime/web/environment.js`): a sky dome with the sun (a disc and its glow,
  redder low down), the moon opposite it and twinkling stars at night, running through a whole day in 20 seconds
  (button or N holds the time of day; `?daynight=off&phase=0.25` holds noon). One shadow-casting light is the sun by day
  and the moon by night, swapped at the horizon while both are faint, so shadows are real-time all round the clock: long
  and warm at dusk, faint and blue by moonlight. Sky, fog, fill light and exposure follow the sun's height.
  - Shadows: soft-edged (PCF soft) maps kept tight around the character, snapped to whole texels so they do not shimmer
    as it moves; up to 4096 texels over 8 m on Ultra.
  - "Phone-friendly ray tracing": real ray tracing is out of reach of a phone's GPU, so the screen-space stand-in games
    ship: ground-truth ambient occlusion (three.js's GTAO), the soft contact shadow where things meet (paws on the floor,
    an arm by the body, under a belly), denoised.
  - Quality (button or Q; `?quality=`): Low (hard 1024 shadows, no occlusion), Medium (phones: soft 2048 shadows,
    occlusion with 8 samples, up to 1.5x pixels), High (desktops), Ultra (4096 shadows, 16 samples). Auto starts phones on
    Low and desktops on High, steps up after 5 s at a full 60 fps (a phone to Medium at most) and down after 2 s under
    50 fps: a smooth frame rate first.
- **Sound** (`runtime/web/sound.js`, Web Audio): birds by day (a recorded ambience, and now and then a single call off
  to one side) and crickets by night, crossfading with the light at dusk and dawn; real recordings (`assets/sounds/`, CC0 from OpenGameArt, credited in
  NOTICE; AAC with an Ogg Vorbis fallback): on every foot's landing one of five hard-soled steps on stone, never the
  same twice in a row, varied in pitch and level (higher running, softer and duller crouched, low and padded for
  paws); two wind loops layered out of step with their levels wandering, and a recorded gust every 6-14 s. `M` or the
  Sound button mutes.
- **A brisker walk**: arm swing x1.7 about its average (was x2.4), elbows 5 degrees straighter than recorded (was 15),
  shoulder counter-twist x1.25 (was 1.6), walking pace 1.5 m/s: "too loose and relaxed" before.
- **Camera**: eases toward where it is dragged (~0.08 s; first person ~0.03 s), and its look height follows the body.
- **Clean feet**: the recordings' foot markers jitter (375 frames where a foot's direction jumped over 8 degrees for a
  frame and back, up to 27; CMU subject 104 throughout). Each foot's direction loses its one-frame spikes (median of 5
  frames), is lightly smoothed (Gaussian, 1.2 frames; subject 104: 4), and any burst still jumping over 10 degrees is
  rebuilt across its neighbours; ankles, steps and contacts untouched. In a minute of random phone-like play, leg bone
  snaps over 10 degrees in a frame: 60-176 -> 14-18; over 15: dozens -> 0-4.
- **Feet, toes and knees on the character**: feet take their side axis from the foot itself (level, square to where it
  points; the hips' axis flipped feet and toes in sharp turns); toes lie flat on the ground while the ball of the foot
  is down and line up with the foot in the air (the recordings' toe joints are noise); the knee's pointing direction
  eases over ~0.04 s. Worst single-frame snaps in zig-zag turns: toes 106 -> 15 degrees, thighs 30 -> 5.
- **Posture**: CMU's pelvises tilt side to side ~3x as much as 100STYLE's (a hip-swinging strut), so the database
  halves that tilt; CMU's collarbones rode ~25 degrees higher (a constant shrug), so its shoulders are lowered to
  100STYLE's relaxed level, the arm swing untouched. Their upper backs rounded ~6 degrees further forward and their necks jutted
  ~11 further than 100STYLE's (a crooked, head-forward walk): the database turns the upper body back to 100STYLE's
  upright walk (trunk 4.6 degrees from vertical walking, was 7.3; hips and lower back, the lean of a run, untouched).
- **Jumping**: `Space` searches only the jump recordings' wind-ups (0.47 to 0.17 s before take-off), so how the
  character is moving picks the jump: standing still a standing jump, walking a forward jump, running a running jump.
  The jump then plays as recorded, with no steering in the air, until 0.1 s after landing, when matching carries the
  landing into a run, a walk or a stop as the stick asks. Off the ground within ~0.25 s from standing; the hips rise
  27-30 cm, ~0.45 s in the air.
- **Steering**: the player's input drives a "simulation" point on a velocity spring; the character's root moves exactly
  as the recording moves, pulled toward the simulation (half-life 0.2 s, facing 0.15 s), which stays within 25 cm of
  it. Side and back steps go at the recorded side-steppers' pace (~0.6 m/s).
- **Measured** (`tools/bench_human.html` / `bench_human_rig.html` with `&moves=1`): walks at 1.39 m/s, runs at 3.30,
  sprints at 4.18 (asked 1.4 / 3.3 / 4.2), both feet off the ground 56-63% of a run, side and back steps within 3-4
  degrees of the asked direction, turns 90 degrees in 0.45 s, stops in 0.75 s; frame-to-frame joint jitter on the
  character 0.77 degrees walking and 1.03 running, the same as the recordings played straight through it (0.78, 1.29);
  0.1 ms a frame plus the search.

### What keeps the motion smooth

- **Dual-quaternion skinning (animals).** Linear blending of bone matrices loses volume where a joint bends or twists
  (shoulders and hips pinch, a twisted limb thins like a sweet wrapper); the animals' skin shader blends the bones as
  dual quaternions instead (rotation, dual part and scale per bone in a texture, refreshed before each draw), keeping
  joints round, as current games do. A model whose bones scale unevenly keeps linear blending. Fur is never metal: a
  material marked fully metallic without a metalness map (the cat's) rendered as a flat black silhouette.
- **Carved turns (animals).** The direction an animal is asked to go turns at a limited rate, faster the slower it
  moves (3.5 rad/s standing or walking, ~2.2 at a trot, 1.6 at a gallop; big animals a little slower still), so a new direction
  is a curve. Asked for an instant reversal, the network braked, spun on stiff legs and only stepped again once it
  faced the new way. And the animal slows for a tight turn as real ones do (speed x turn rate at most 2.2 body
  lengths/s^2): the dog data has no gallops round tight circles, and with the stick held round (as on a phone) the
  network's legs stalled while the body slid on for 59% of a galloping circle; now never.
- **C1 interpolation between network steps.** The network runs at 60 Hz (in the animal's own time: a horse's
  steps come ~34 times a second). Rendered frames in between use cubic Hermite curves with backward-difference
  tangents, so joint velocities are continuous across steps with no added latency (straight blending made each step
  a small jolt).
- **Filtered contacts.** The network's contact outputs can swing from swing to stance in one step; the rig sees
  them through a short asymmetric filter (lands in ~25 ms, lifts in ~45 ms), so paws roll flat continuously.
- **Follow-through.** Every tail bone chases its animated rotation on an underdamped spring, stiff at the root and
  loose at the tip, and the body's acceleration pushes it the other way: tails lag turns, whip and bob with the
  stride instead of moving like a rigid handle.
- **Soft IK.** The human legs never ask for a fully straight knee (the solution snaps there); the target is eased in.
- **Steady on screen.** The camera follows where the body is drawn (interpolated between the 60 Hz network steps)
  on a critically damped spring with the body's velocity fed forward; it used to follow the network's own position,
  which moves in 60 Hz steps, so on a 120 Hz phone the whole character shook 1-3 cm a frame. Measured relative to the
  camera at 120 Hz with uneven frame times: walking 11.4 → 0.08 mm, running 28.6 → 0.22 mm, a running dog 23.8 →
  0.13 mm; the camera trails by under 2 mm.
- **A game-steady human** (`humanmesh.js`, measured with `tools/bench_human_rig.html`): the feet take their side axis
  from the hips (up × toe direction flipped when a foot pointed down: 7-16 degrees of frame-to-frame foot shake, now
  0.3-0.7); the network gives the head no turn of its own, so neck and head hold the body's smoothed facing and the
  head stays level (its left-right swing: walking 1.8 → 0.1 degrees, running 7.5 → 2.0); the eyes look ahead (the
  recorded walkers watch the floor, the runners raise the chin); the shoulders take half the recorded shrug, the
  wrists stay mostly in line with the forearms (CMU's hand points are noisy), and running the arms pump in a tighter
  arc with the elbows bent at most ~95 degrees. Average joint jitter: walking 1.37 → 0.30 degrees, running 2.87 → 0.49.
- **A real walking posture.** The character's ankles sit lower over its shoe soles than the recorded actor's, so with
  its hips at the actor's height its legs had to reach ~4 cm further and locked straight (knee bend on screen: 2
  degrees typical, 45 at most, against the network's 23 and 62 and the recordings' 29-36 and 70-74): its hips now sit
  that much lower, and the knees bend as the network's do. The network's walk blends 100STYLE's upright, slow-walking
  actor with CMU's walkers and comes out stiff, so moving, the trunk leans 5 degrees into the walk (more in the lower
  back), the arms swing 1.5 times wider about their own average (31 degrees front to back, the recordings 20-39) and the
  elbows bend 10 degrees more (25, the recordings 19-29); running keeps its own lean and pump.
- **Straight lines.** Walking straight, the network crabbed a little (its travel 2-3 degrees off its facing: 35-53 cm
  sideways over 8 s, weaving 9-15 cm). While facing and travel agree with the asked direction, 85% of the sideways
  part of the body's motion is taken out: drift 1 cm, weave under half a centimetre. A planted foot re-steps only when
  it falls 15 cm behind, and never while pushing off (the foot is about to lift): 1.9 → 0.8 re-steps a second.
- **Feet that carry the body.** The human network predicts its body's motion and its pose separately, and walking the
  two disagree a little: the body glided on at 0.43 m/s over a planted foot. Part of that glide (40%, walking forward
  at pace or running) is taken off the body's motion and fed back to the network as its own; more slows the walk to
  the legs' pace and unsettles the network.
- **Human stops, turns and idle.** The human network brakes from a walk in a quarter of a second and then never quite
  stops (it creeps on at 0.13-0.18 m/s); with no input the body follows its own critically damped stop instead (about
  0.75 s from a walk, one or two steps) and then stays put. In sharp turns the network turns the body on planted
  feet; a planted foot that falls 10 cm behind takes a quick small step (0.18 s, 4.5 cm high) instead of sliding,
  which turns the slide into the shuffle steps people make when turning (foot sliding while running back the other
  way: 0.68 to under 0.15 m/s). Standing, the body breathes, sways a few millimetres over the ankles, shifts its
  weight from leg to leg and glances around now and then; moving, the head looks into turns before the body follows.
- **Standing still means still.** With no input, the network's root kept creeping at about 0.06 m/s at dog scale (a
  dog slid 26 cm in 5 s while "standing", dragging its planted paws); that slow creep is removed (eased in and out
  over 0.15 s, never touching real stops, leaps or rearing), so animals settle and stay put while still breathing and
  shifting their weight.

## Performance

Measured with `node tools/bench.mjs` (headless Chromium, cloud CPU, all 10 animals, a fixed 40 s script of walking,
running, turning, stopping, a leap, lying down, rearing and random stress input), original against this version,
same machine, run back to back:

| Per frame (mean of 10 animals) | Before | Now |
|---|---|---|
| Model file | 1.55 MB (float16) | **0.34 MB** (int8) |
| Network | 0.15–0.18 ms | **0.085–0.09 ms** |
| Rig (skinned bones, IK, paws) | 0.15–0.17 ms | **0.10–0.11 ms** |
| Total `update()` | 0.37–0.42 ms | **0.26–0.30 ms** |
| Mean bone acceleration (m/s² per hip height) / jerk | 30.1 / 1976 | 27.8 / 1860 (smoother) |
| Planted paw sliding (m/s per hip height) | 0.553 | 0.546 |
| Turn 90° / stop from a gallop (s) | 0.69 / 0.87 | 0.65 / 0.92 |
| Worst jolts (99.9th percentile, a few frames: sudden stops, rearing up) | 81 k | 103 k (worse) |

The rig's speed-up does not change what it computes (bone positions match the version before it to 1e-12 m over the
whole script): it reads world matrices it has just computed instead of re-walking the hierarchy, and skins each paw's
sole points with one matrix per bone instead of one per vertex. The human network and controller cost 0.21 ms per
frame; posing the 53-bone character adds about 0.25 ms (the demo's readout: 0.45–0.5 ms for both, headless).

## Model cards

### Animals

| | |
|---|---|
| **Model** | `Movy-Animals` v1, architecture `mann-quadruped` |
| **Size** | 0.32 M parameters, int8 expert weights + float16, 0.34 MB (`models/Movy-Animals.gguf`) |
| **Training data** | 41 min of dog motion capture, 51 clips at 60 fps, mirrored left/right (Zhang, Starke, Komura, Saito 2018). About 3 min where the dog stands on a raised surface were dropped. Actions labelled automatically from posture: lying down, leaping (flight phases at speed), rearing (about 4 min in total) |
| **Training** | 4 experts of 128 units, 40 epochs over 253,336 samples plus 2 int8 quantisation-aware epochs, about 6 min on 2 CPU threads (PyTorch). 5 clips held out for validation |
| **Loss** | Validation 0.236 (normalised MSE; the previous 256-unit float16 model: 0.242). The full per-epoch history is in the file's metadata (`training.history`) |
| **Speed** | Network about 0.09 ms per step with WebAssembly SIMD. Network plus bone update for a skinned model: 0.3 ms per frame |
| **Parity** | The JS runtime matches PyTorch to 1e-6 on the test vector written by `training/parity.py` (`node tools/parity.mjs`) |
| **Intended use** | Real-time quadruped locomotion in games, prototypes and research, **non-commercial** |
| **Limitations** | Only the dog is real data: other species move with dog motion on their own proportions, so a horse gallops like a large dog and an elephant like a slow one (stiffer backs soften this). Flat ground only (no stairs, slopes or obstacles). Planted paws still slide a little while moving (as much as with the previous, 4× larger model), and a few frames at sudden stops or when rearing up jolt more than before |
| **Licence** | Weights: CC BY-NC 4.0 ([MODEL_LICENSE](MODEL_LICENSE)). Code: Apache-2.0 ([LICENSE](LICENSE)) |

Smaller is not automatically worse here: the 128-unit network has a lower validation loss than the previous 256-unit
one (0.236 against 0.242; the larger one over-fitted: training loss 0.08) and drives a little more smoothly. Two
things that looked good on numbers were not shipped. A bigger network (6 experts, 320 units) had a lower loss but
drove worse in closed loop, and a "foot contact" loss (penalising paw velocity where the data says a paw is
planted) halved the measured jerk only because the animal stopped moving its legs and glided. Look at the motion,
not just the loss: `node tools/capture.mjs` renders frames from the demo.

### Humans

| | |
|---|---|
| **Model** | `Movy-Humans` v3, architecture `mann-biped` |
| **Size** | 0.52 M parameters, int8 expert weights + float16, 0.55 MB (`models/Movy-Humans.gguf`) |
| **Training data** | 100STYLE motion capture (Mason, Starke, Komura 2022), style *Neutral*: forward, backward and sideways walking, standing and free transitions (its 1.3 m/s jogs left out: they shared the run label with real runs and gave the network a stuttering jog to fall into), plus 210 walks, jogs and runs from the CMU Graphics Lab Motion Capture Database (25 subjects, 0.5-4.5 m/s, retargeted; 19 steady runs also looped into 8 s runs), 60 fps, mirrored left/right, about 35 min before mirroring. A run label comes from the heels' duty factor |
| **Training** | 4 experts of 192 units, 70 epochs over 244,484 samples with input noise 0.05, 16 epochs feeding the network its own predictions (30-frame rollouts, back-propagated 10 frames at a time; the best kept), 2 int8 quantisation-aware epochs; about 15 min on 2 CPU threads. Every 9th recording held out |
| **Loss** | Validation 0.064 (normalised MSE); rollout loss 0.135 → 0.116 |
| **Behaviour** | Walks straight at 1.1-1.3 m/s; runs at 3.57 m/s (speed within ±0.13), sprints at 3.78 m/s, both feet off the ground 59-61% of the time as in a real run, arms pumping and hands closing as it speeds up; from standing it walks a few steps and breaks into a run about 1.5 s after setting off. Turns 90 degrees in 0.65 s walking and through a 90-degree turn at a run without losing it; stops in 0.6 s. Strafing at 0.8-1.0 m/s: facing held within 1-5 degrees, travel direction within 5-14 degrees |
| **Smoothness** | Joint jerk of the network's own 60 Hz steps about 290 m/s³ walking and 670 m/s³ running (the recordings: 80–650 from slow walk to run) |
| **Speed** | Network plus controller: 0.21 ms per frame; with the 53-bone character about 0.5 ms |
| **Intended use** | Real-time human locomotion in games, prototypes and research; commercial use allowed with attribution |
| **Limitations** | Flat ground; walking and running only (no jumps or actions); walks slower than ~1.2 m/s stutter or glide, so the controller never asks for less; runs below ~3.3 m/s fall between the recorded jogs and runs and stutter, so runs never ask for less (no slow jog); strafing is walking only. A planted foot still re-steps about once every 1-2 seconds walking (the network's body glides a little over its feet; the controller takes 40% of that glide back along the travel) |
| **Licence** | Weights: CC BY 4.0 ([MODEL_LICENSE](MODEL_LICENSE)). Code: Apache-2.0 ([LICENSE](LICENSE)) |

## Train your own

```bash
pip install -r training/requirements.txt

# animals: the dog motion capture (CC BY-NC 4.0) from the AI4Animation project
#   https://starke-consult.de/AI4Animation/SIGGRAPH_2018/MotionCapture.zip  → unzip into data/dog/
python3 training/train_mann.py --data data/dog --out out/ --hidden 128 --epochs 40 --quant int8 --qat-epochs 2
python3 training/parity.py out/ out/parity.json          # test vector: PyTorch outputs from the exported weights
python3 training/to_gguf.py out/ models/Movy-Animals.gguf     # pack into one GGUF file
node tools/parity.mjs models/Movy-Animals.gguf out/parity.json

# humans: 100STYLE (CC BY 4.0), https://zenodo.org/records/8127870 → 100STYLE.zip, unzip into data/
#   and the CMU motion capture (BVH conversion): git clone --filter=blob:none https://github.com/una-dinosauria/cmu-mocap data/cmu
#   (training/cmu_locomotion.tsv lists the 236 clips used; a sparse checkout of those is enough)
python3 training/train_human.py --data data/100STYLE --styles Neutral --kinds FW,BW,SW,ID,TR1,TR2,TR3 \
    --cmu data/cmu --loops 8 --run-repeat 2 --hidden 192 --noise 0.05 --epochs 70 \
    --rollout 30 --rollout-detach 10 --rollout-epochs 16 --out out_h/
python3 training/parity.py out_h/ out_h/parity.json humannet
python3 training/to_gguf.py out_h/ models/Movy-Humans.gguf humannet
python3 training/build_motion_db.py --data data/100STYLE --cmu data/cmu --out models/Movy-Moves.gguf   # the motion database
python3 training/build_styles.py --data data/100STYLE --out models/styles                               # the 100 styles (~4 min)
```

Both scripts take `--experts`, `--hidden`, `--batch`, `--threads`, `--noise` (noise on the input pose), `--quant`
(`int8` or `none` for float16) and `--qat-epochs`; `train_mann.py` also `--keep-best` and `--foot-loss`, and
`train_human.py` `--styles` (any 100STYLE styles, comma-separated), `--kinds`, `--cmu`, `--loops`, `--rollout` and
`--init` (fine-tune an exported network). They run on the CPU; at this size a GPU is not needed.
`training/pack_models.py` re-packs Sketchfab glTF exports for the web (animations stripped, textures at most 1024 px);
`tools/make_human_model.py` builds the human character from MakeHuman's CC0 base mesh, skeleton and system assets
(its docstring names the downloads).

## Measure it

```bash
node tools/bench.mjs                                   # all animals: cost split, smoothness, paw sliding, turn / stop times
node tools/bench.mjs --model other.gguf --rt path/to/runtime/web --animals dog,horse   # compare a model or runtime
node tools/bench.mjs --page tools/bench_human.html --animals human --model models/Movy-Humans.gguf
node tools/bench.mjs --page tools/bench_human_rig.html --animals human --model models/Movy-Humans.gguf  # character jitter vs motion capture
node tools/capture.mjs --animal horse --keys KeyD,ShiftLeft --seconds 1 --every 4 --out /tmp/frames   # frames (or --mp4)
node tools/profile.mjs --animal horse                  # CPU profile, top functions
```

## Licences

- **Code** (`runtime/`, `training/`, `tools/`, `index.html`): Apache-2.0, see [LICENSE](LICENSE).
- **Animal model weights** (`models/Movy-Animals.gguf`): **CC BY-NC 4.0**, because they are trained on the MANN dog
  motion capture, which is CC BY-NC 4.0. Non-commercial use only, with attribution; see [MODEL_LICENSE](MODEL_LICENSE).
  For a commercial game, retrain on motion data you are allowed to use commercially.
- **Human model weights** (`models/Movy-Humans.gguf`): **CC BY 4.0**, because they are trained on 100STYLE, which is
  CC BY 4.0 (and on the CMU motion capture database, free for research and commercial use). Commercial use allowed,
  with attribution; see [MODEL_LICENSE](MODEL_LICENSE).
- **Human character** (`assets/models/human.glb`): **CC0** (public domain), built from MakeHuman's CC0 assets; see
  [NOTICE](NOTICE).
- **Animal models** (`assets/models/`): Creative Commons models from Sketchfab, each with its own author and licence
  (CC BY; the cat CC BY-NC). See [NOTICE](NOTICE).
- **three.js** (`runtime/web/vendor/three/`): MIT.

Movy started as the animal mode of the MotionBricks SOMA playground.
