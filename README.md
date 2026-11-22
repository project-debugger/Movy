# Movy

**Tiny neural locomotion for games.** A 1.5 MB motion network that turns a joystick direction and a gait into
natural walking, trotting, galloping, leaping, lying down and rearing up, one frame at a time, on the CPU.
No GPU, no animation clips, no engine plug-in: a few hundred lines of JavaScript and one model file.

![Six animals driven by the same Movy network: horse, tiger, dog, elephant, fox, wolf](docs/images/animals.png)

*Every pose above comes from the same network, running live in the demo: horse, tiger, dog, elephant, fox and
wolf. Each is a realistic skinned model whose bones follow the network's joints.*

## Try it

```bash
git clone https://github.com/project-debugger/Movy && cd Movy
python3 -m http.server 8000
# open http://localhost:8000
```

`WASD` move, `Shift` gallop, `Z` walk, `Space` leap, `E` lie down, `L` rear up, drag to turn the camera, wheel to
zoom. On a phone, a joystick appears instead. Pick from 10 animals in the menu: dog, wolf, fox, cat, horse, bear,
elephant, tiger, jaguar, rabbit. Add `?animal=horse` to the address to start with one.

![The demo: a wolf trotting, with the animal picker, speed and per-frame cost](docs/images/demo.jpg)

## What's in the box

| Path | What it is |
|---|---|
| `models/aianimal.gguf` | The model: 0.77 M float16 weights + metadata in one 1.5 MB [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file |
| `runtime/web/animalnet.js` | `DogNet` (the network, WebAssembly SIMD with a plain-JS fallback) and `NeuralAnimal` (controller: input → path → network → pose, paw planting, actions) |
| `runtime/web/animalmesh.js` | Drives a skinned glTF animal from the network's joints: bone map per model, two-bone leg IK, flat planted paws, head and neck limits, twist limits, soles kept on the ground, a muscle and breathing shader |
| `runtime/web/animals.js` | Per-species proportions, speeds and styles (also draws a simple primitive body when no model is loaded) |
| `runtime/web/gguf.js` | GGUF reader (about 40 lines) |
| `runtime/web/wasm/` | Source of the SIMD kernel (`mix_simd.wat`) and the script that rebuilds the embedded module |
| `assets/models/` | 10 rigged animal models (glTF, 0.2–1.9 MB each), Creative Commons, credited in [NOTICE](NOTICE) |
| `training/` | Everything to retrain the model from the raw motion capture and pack it |
| `index.html` | The playable demo |

## Use it in your own page

```js
import * as THREE from 'three';
import { readAnimalNet } from './runtime/web/gguf.js';
import { DogNet, NeuralAnimal } from './runtime/web/animalnet.js';
import { loadAnimalModel } from './runtime/web/animalmesh.js';

const buf = await (await fetch('models/aianimal.gguf')).arrayBuffer();
const { meta, buffer } = readAnimalNet(buf);
const net = new DogNet(meta, buffer);                             // one network, shared by every animal

const fetchBuffer = async (p) => (await fetch(p)).arrayBuffer();
const model = await loadAnimalModel(THREE, 'wolf', fetchBuffer);  // or null for a simple primitive body
const wolf = new NeuralAnimal(THREE, scene, 'wolf', net, model);

// every frame: world-space direction (x, z), gait 'walk' | 'run' | 'sprint', optional one-shot action
wolf.update({ move: [0, 1], gait: 'run', action: null }, dt);    // actions: 'jump', 'sit' (lie down / get up), 'block' (rear up)
wolf.speed;        // current ground speed, m/s
wolf.worldXZ();    // position, for your camera
```

`NeuralAnimal` steps the network at a fixed 60 Hz and interpolates between steps, so it behaves the same at any
frame rate. To use your own rigged animal, add an entry to `ANIMAL_MODELS` in `animalmesh.js`: the file name, hip
height, and the names of its pelvis, spine, neck, head, four leg chains and tail bones.

## How it works

Movy is a **mode-adaptive neural network** (after Zhang, Starke, Komura and Saito, *Mode-Adaptive Neural Networks
for Quadruped Motion Control*, SIGGRAPH 2018), trained from scratch in this project on the authors' dog motion capture.

```
joystick ─► desired path (spring, 1 s ahead) ─┐
past 1 s of root motion ──────────────────────┼─► gating net ─► blend of 4 experts ─► next pose,
current pose + joint velocities ──────────────┘   (24→64→64→4)   (279→256→256→205)    root motion, future path,
                                                                                       paw contacts
                                       ▲                                                   │
                                       └────────────── autoregressive: fed back ───────────┘
```

- **Input (279 values)**: 13 path samples from 1 s in the past to 1 s in the future (position, direction,
  velocity, and three action labels: lie, jump, rear), then the 27 joint positions and velocities in the body's frame.
- **Gating network (24 inputs)**: paw velocities, root velocity, path velocity at +0.5 s and +1 s, and the
  labels. It decides how much of each of the 4 experts to use, so walking, trotting, galloping and the actions
  get their own weights without anyone labelling gaits.
- **Output (205 values)**: the next pose and joint velocities, root velocity and turn rate, the network's own
  prediction of the next 1 s of path (blended with the player's input on the next step), and 4 paw contacts.
- **Runtime extras** (not learned): inputs clamped to 8 standard deviations so harsh input can't make the network
  diverge; bone lengths restored every frame; planted paws pinned until they would slide more than 10 cm; the
  player path's spring half-life is 0.08 s, so the dog turns 90° in 0.5–0.6 s.
- **Other species**: the dog's motion is re-proportioned to each body (leg lengths measured on the model)
  and time-scaled by size, so big animals step more slowly. Per-species styles sit on top: rabbits bound with
  each pair of legs together, elephants never gallop, horses run faster, cats and foxes step quicker.

## Model card

| | |
|---|---|
| **Model** | `aianimal` v0, architecture `mann-quadruped` |
| **Size** | 0.77 M parameters, float16, 1.5 MB (`models/aianimal.gguf`) |
| **Training data** | 41 min of dog motion capture, 51 clips at 60 fps, mirrored left/right (Zhang, Starke, Komura, Saito 2018). About 3 min where the dog stands on a raised surface were dropped. Actions labelled automatically from posture: lying down, leaping (flight phases at speed), rearing (about 4 min in total) |
| **Training** | 100 epochs over 253,336 samples, about 16 min on 4 CPU threads (PyTorch). 5 clips held out for validation |
| **Loss** | Training 0.082, validation 0.242 (normalised MSE). The full per-epoch history is in the file's metadata (`training.history`) |
| **Speed** | Network about 0.2 ms per step with WebAssembly SIMD (1.3 ms in plain JS). Network plus bone update for a skinned model: 1.5–2.4 ms per frame, measured in headless Chromium on a cloud CPU |
| **Smoothness** | Frame-to-frame joint acceleration at or below the real recording in every gait (walk 1.7 vs 2.5 mm/frame², trot 5.3 vs 5.5, gallop 6.7 vs 7.6) |
| **Parity** | The JS runtime matches PyTorch to 1e-6 on the test vector written by `training/parity.py` |
| **Intended use** | Real-time quadruped locomotion in games, prototypes and research, **non-commercial** |
| **Limitations** | Only the dog is real data: other species move with dog motion on their own proportions, so a horse gallops like a large dog and an elephant like a slow one. Flat ground only (no stairs, slopes or obstacles). Planted paws still slide about 0.15 m/s while moving (the recording: 0.10 m/s). This model does not do bipeds, humans or robots |
| **Licence** | Weights: CC BY-NC 4.0 ([MODEL_LICENSE](MODEL_LICENSE)). Code: Apache-2.0 ([LICENSE](LICENSE)) |

A bigger network (6 experts, 320 units, 150 epochs) reached a lower validation loss (0.221) but drove worse in
closed loop (stops 4× slower, more paw sliding, jerkier trot, twice the cost), so it was not shipped: a lower loss
on held-out frames does not mean better control.

## Train your own

```bash
pip install -r training/requirements.txt
# download the dog motion capture (CC BY-NC 4.0) from the AI4Animation project:
#   https://starke-consult.de/AI4Animation/SIGGRAPH_2018/MotionCapture.zip  → unzip into data/dog/
python3 training/train_mann.py --data data/dog --out out/ --epochs 100 --minutes 30
python3 training/parity.py out/ out/parity.json          # test vector: PyTorch outputs from the exported weights
python3 training/to_gguf.py out/ models/aianimal.gguf     # pack into one GGUF file
```

`train_mann.py` also takes `--experts`, `--hidden`, `--batch`, `--threads`, `--noise` (noise on the input pose)
and `--keep-best`. It runs on the CPU; at this size a GPU is not needed. `training/pack_models.py` re-packs
Sketchfab glTF exports for the web (animations stripped, textures at most 1024 px).

## Licences

- **Code** (`runtime/`, `training/`, `index.html`): Apache-2.0, see [LICENSE](LICENSE).
- **Model weights** (`models/aianimal.gguf`): **CC BY-NC 4.0**, because they are trained on the MANN dog motion
  capture, which is CC BY-NC 4.0. Non-commercial use only, with attribution; see [MODEL_LICENSE](MODEL_LICENSE).
  For a commercial game, retrain on motion data you are allowed to use commercially.
- **Animal models** (`assets/models/`): Creative Commons models from Sketchfab, each with its own author and licence
  (CC BY; the horse CC BY-SA; the cat CC BY-NC). See [NOTICE](NOTICE).
- **three.js** (`runtime/web/vendor/three/`): MIT.

Movy started as the animal mode of the MotionBricks SOMA playground.
