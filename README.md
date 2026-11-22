# Movy

**Tiny neural locomotion for games.** Two small motion networks, one for animals and one for humans, that turn a
joystick direction and a gait into natural walking, trotting, galloping, running, strafing, leaping, lying down and
rearing up, one frame at a time, on the CPU. Each model is a single 0.34 MB file (8-bit weights). No GPU, no
animation clips, no engine plug-in: a few hundred lines of JavaScript per body type.

![Six animals driven by the same Movy network: horse, tiger, dog, elephant, fox, wolf](docs/images/animals.png)

*Every pose above comes from the same animal network, running live in the demo: horse, tiger, dog, elephant, fox and
wolf. Each is a realistic skinned model whose bones follow the network's joints.*

![The human network: walking (left) and running (right)](docs/images/human.jpg)

*The human network standing, walking and running, on the built-in body (no character asset needed).*

## Try it

```bash
git clone https://github.com/project-debugger/Movy && cd Movy
python3 -m http.server 8000
# open http://localhost:8000
```

Pick a character in the menu: **Human**, or one of 10 animals (dog, wolf, fox, cat, horse, bear, elephant, tiger,
jaguar, rabbit). Add `?animal=horse` or `?animal=human` to the address to start with one. On a phone, a joystick
and buttons appear instead of the keys (animals: Gallop, Leap, Lie down, Rear up; human: Run, Strafe).

- **Animals**: `WASD` move, `Shift` gallop, `Z` walk, `Space` leap, `E` lie down, `L` rear up.
- **Human**: `WASD` walk, `Shift` run, hold `C` to strafe (keep facing where the camera looks, so
  `A`/`D` side-step and `S` walks backwards).
- Drag to turn the camera, wheel to zoom.

![The demo: a wolf trotting, with the animal picker, speed and per-frame cost](docs/images/demo.jpg)

## What's in the box

| Path | What it is |
|---|---|
| `models/Movy-Animals.gguf` | The animal model: 0.32 M weights (int8 experts, float16 rest) + metadata in one 0.34 MB [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file |
| `models/Movy-Humans.gguf` | The human model: 0.42 M weights, same format, 0.45 MB |
| `runtime/web/animalnet.js` | `DogNet` (the network, shared by both models: WebAssembly SIMD with a plain-JS fallback) and `NeuralAnimal` (controller: input → path → network → pose, paw planting, actions) |
| `runtime/web/humannet.js` | `NeuralHuman`: the biped controller (walk / run, facing separate from travel for strafing, smooth stops, heel-and-ball foot planting with soft two-bone IK and quick re-steps in sharp turns, idle breathing / sway / weight shifts / glances, the head leading turns) and a clothed body built from shapes (skinned torso, lathe-turned limbs) |
| `runtime/web/animalmesh.js` | Drives a skinned glTF animal from the network's joints: bone map per model, two-bone leg IK, flat planted paws, head and neck limits, twist limits, soles kept on the ground, tail follow-through springs, per-species back stiffness, muscles that tense in their bellies (not whole limbs) with load, joint bend and effort, breathing, a belly that sways under its own weight |
| `runtime/web/rabbitgait.js` | The rabbit's own gait (hop-walk and half-bound) for legs and back, steered by the network |
| `runtime/web/animals.js` | Per-species proportions, speeds and styles (also draws a simple primitive body when no model is loaded) |
| `runtime/web/gguf.js` | GGUF reader (float16 and int8 tensors, about 50 lines) |
| `runtime/web/wasm/` | Source of the SIMD kernel (`mix_simd.wat`) and the script that rebuilds the embedded module |
| `assets/models/` | 10 rigged animal models (glTF, 0.2–1.9 MB each), Creative Commons, credited in [NOTICE](NOTICE) |
| `training/` | Everything to retrain both models from the raw motion capture and pack them |
| `tools/` | Headless benchmarks and checks (cost, smoothness, foot sliding, responsiveness, JS/PyTorch parity), a frame capturer and a CPU profiler |
| `index.html` | The playable demo |

## Use it in your own page

```js
import * as THREE from 'three';
import { readMovyNet } from './runtime/web/gguf.js';
import { DogNet, NeuralAnimal } from './runtime/web/animalnet.js';
import { NeuralHuman } from './runtime/web/humannet.js';
import { loadAnimalModel } from './runtime/web/animalmesh.js';

const load = async (url) => { const { meta, buffer } = readMovyNet(await (await fetch(url)).arrayBuffer()); return new DogNet(meta, buffer); };
const animalNet = await load('models/Movy-Animals.gguf');             // one network, shared by every animal
const humanNet = await load('models/Movy-Humans.gguf');               // one network, shared by every human

const fetchBuffer = async (p) => (await fetch(p)).arrayBuffer();
const model = await loadAnimalModel(THREE, 'wolf', fetchBuffer);  // or null for a simple primitive body
const wolf = new NeuralAnimal(THREE, scene, 'wolf', animalNet, model);
const person = new NeuralHuman(THREE, scene, humanNet);

// every frame: world-space direction (x, z), a gait, an optional one-shot action (animals) or facing (humans)
wolf.update({ move: [0, 1], gait: 'run', action: null }, dt);    // gaits 'walk' | 'run' | 'sprint'; actions 'jump', 'sit', 'block' (rear up)
person.update({ move: [1, 0], gait: 'walk', face: [0, 1] }, dt);  // gaits 'walk' | 'run'; face: null = face the travel direction
wolf.speed; person.speed;          // current ground speed, m/s
wolf.worldXZ(); person.worldXZ();  // position, for your camera
```

Both controllers step their network at a fixed 60 Hz and interpolate between steps, so they behave the same at
any frame rate. To use your own rigged animal, add an entry to `ANIMAL_MODELS` in `animalmesh.js`: the file name,
hip height, and the names of its pelvis, spine, neck, head, four leg chains and tail bones.

## How it works

Both networks are **mode-adaptive neural networks** (after Zhang, Starke, Komura and Saito, *Mode-Adaptive Neural
Networks for Quadruped Motion Control*, SIGGRAPH 2018), trained from scratch in this project: the animal one on the
authors' dog motion capture, the human one on the 100STYLE human motion capture (Mason, Starke and Komura, I3D 2022).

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

### What keeps the motion smooth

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
sole points with one matrix per bone instead of one per vertex. The human, with its body, costs 0.11–0.14 ms
per frame.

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
| **Model** | `Movy-Humans` v2, architecture `mann-biped` |
| **Size** | 0.42 M parameters, int8 expert weights + float16, 0.45 MB (`models/Movy-Humans.gguf`) |
| **Training data** | 100STYLE motion capture (Mason, Starke, Komura 2022), styles *Neutral* ("normal walking") and *Rushed* ("rushing about swinging arms for extra momentum", how people walk and run faster): forward, backward and sideways walking and running, standing and free transitions, 60 fps, mirrored left/right, about 17 min before mirroring. A walk/run label comes from the recording (transitions: from the heels' duty factor), and a style label tells the network which manner it is moving in, so it never averages a relaxed jog's bent arms with a run's stride (which looked stiff): walking is the neutral recording, running the rushed one |
| **Training** | 4 experts of 160 units, 70 epochs over 106,824 samples with input noise 0.05 (it holds its motion in its own loop), plus 2 int8 quantisation-aware epochs, about 6 min on 2 CPU threads. Every 9th recording held out |
| **Loss** | Validation 0.055 (normalised MSE) |
| **Behaviour** | Walks at 1.0-1.4 m/s (as asked) with no flight phase, knees straightening at heel strike as recorded; runs at 2.0-2.1 m/s with both feet off the ground 22-24% of the time (the recording: 26%), hips bobbing 8 cm (recording: 8 cm), knees working through 18-77 degrees (recording: 21-85). Turns 90 degrees in 0.6-0.7 s, turns round from a run in under 1 s, stops in about 0.8 s. Strafing: facing held within 1-7 degrees, travel direction within 5-10 degrees |
| **Smoothness** | Joint jerk of the network's own 60 Hz steps 240–480 m/s³ in steady walking and running, within the range of the recordings themselves (80–650 m/s³ from slow walk to rushed run) |
| **Speed** | Network plus controller plus body: 0.15 ms per frame |
| **Intended use** | Real-time human locomotion in games, prototypes and research; commercial use allowed with attribution |
| **Limitations** | Flat ground; walking and running only (no jumps, crouching, or actions); top speed about 2.2 m/s (a jog: 100STYLE was captured in a small room); asked to walk slower than ~0.9 m/s the network stops stepping and glides, so the controller never asks for less. Arm swing is still smaller than recorded (running: 24 cm against 63 cm), the usual damping of a network trained on average error; more running data would close it. The body is built from shapes (a skinned torso, lathe-turned limbs, clothes): a real skinned human model would look better and can be added the way the animals use theirs |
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
python3 training/train_human.py --data data/100STYLE --out out_h/ --hidden 128 --epochs 60
python3 training/parity.py out_h/ out_h/parity.json humannet
python3 training/to_gguf.py out_h/ models/Movy-Humans.gguf humannet
```

Both scripts take `--experts`, `--hidden`, `--batch`, `--threads`, `--noise` (noise on the input pose), `--quant`
(`int8` or `none` for float16) and `--qat-epochs`; `train_mann.py` also `--keep-best` and `--foot-loss`, and
`train_human.py` `--styles` (any 100STYLE styles, comma-separated). They run on the CPU; at this size a GPU is not
needed. `training/pack_models.py` re-packs Sketchfab glTF exports for the web (animations stripped, textures at
most 1024 px).

## Measure it

```bash
node tools/bench.mjs                                   # all animals: cost split, smoothness, paw sliding, turn / stop times
node tools/bench.mjs --model other.gguf --rt path/to/runtime/web --animals dog,horse   # compare a model or runtime
node tools/bench.mjs --page tools/bench_human.html --animals human --model models/Movy-Humans.gguf
node tools/capture.mjs --animal horse --keys KeyD,ShiftLeft --seconds 1 --every 4 --out /tmp/frames   # frames (or --mp4)
node tools/profile.mjs --animal horse                  # CPU profile, top functions
```

## Licences

- **Code** (`runtime/`, `training/`, `tools/`, `index.html`): Apache-2.0, see [LICENSE](LICENSE).
- **Animal model weights** (`models/Movy-Animals.gguf`): **CC BY-NC 4.0**, because they are trained on the MANN dog
  motion capture, which is CC BY-NC 4.0. Non-commercial use only, with attribution; see [MODEL_LICENSE](MODEL_LICENSE).
  For a commercial game, retrain on motion data you are allowed to use commercially.
- **Human model weights** (`models/Movy-Humans.gguf`): **CC BY 4.0**, because they are trained on 100STYLE, which is
  CC BY 4.0. Commercial use allowed, with attribution; see [MODEL_LICENSE](MODEL_LICENSE).
- **Animal models** (`assets/models/`): Creative Commons models from Sketchfab, each with its own author and licence
  (CC BY; the horse CC BY-SA; the cat CC BY-NC). See [NOTICE](NOTICE).
- **three.js** (`runtime/web/vendor/three/`): MIT.

Movy started as the animal mode of the MotionBricks SOMA playground.
