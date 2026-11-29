# Using Movy in your game, in any language

Movy's human runs on a small portable C library, `runtime/c/movy.c`. It is one file with no dependencies beyond the C standard library.

The library reads `models/Movy-Moves.gguf`, which holds 124 real motion-capture recordings: walking, jogging, running, sprinting, side-stepping, backing up, crouch-walking and jumping. It steers your character through those recordings by motion matching, the technique current AAA games use for locomotion. It also keeps the feet planted with leg IK.

Every frame, the library gives you the world position and rotation of each of the character's 28 joints, ready to drive your own skeleton. It runs exactly the same controller as the web demo: the C and JavaScript runtimes agree to 0.001 mm on every joint, every frame, at 45, 60 and 144 fps, with or without a movement style (`node tools/parity.cjs [fps] [Style]`).

Bindings for each language are in `runtime/bindings/<language>/`:

| Language / engine | Folder | How it binds | Tested here |
|---|---|---|---|
| C | `runtime/c` | the library itself | ✅ unit tests, sanitizers, fuzzing |
| C++ | `bindings/cpp` | header-only RAII wrapper | ✅ |
| Rust | `bindings/rust` | crate; `build.rs` compiles the C core with `cc` | ✅ `cargo test`, clippy-clean |
| Python | `bindings/python` | `ctypes` (no dependencies) | ✅ |
| Go | `bindings/go` | cgo; the C core is compiled into the package | ✅ `go test`, `go vet` |
| Java / Kotlin / Android | `bindings/java` (+ `kotlin`) | JNI | ✅ Java, with `-Xcheck:jni` (Kotlin uses the same classes) |
| C# / .NET | `bindings/csharp` | P/Invoke | ✅ .NET 8 |
| Unity | `bindings/unity` | `MovyCharacter` component for any Humanoid (uses `Movy.cs`) | ⚙️ compiles against Unity API stubs |
| Unreal Engine 5 | `bindings/unreal` | `UMovyComponent` driving a PoseableMesh | ✍️ written, not built here (no Unreal) |
| Godot 4 (.NET) | `bindings/godot` | `MovyCharacter3D` driving a Skeleton3D | ✍️ written, not built here |
| Ruby | `bindings/ruby` | Fiddle (standard library) | ✅ |
| PHP | `bindings/php` | FFI extension | ✅ |
| Lua (LuaJIT: LÖVE, Defold…) | `bindings/lua` | LuaJIT FFI | ✅ |
| Zig | `bindings/zig` | `extern` declarations | ✅ Zig 0.17 |
| Swift | `bindings/swift` | module map | ✍️ |
| Dart / Flutter | `bindings/dart` | `dart:ffi` | ✍️ |
| Nim | `bindings/nim` | `importc` (the C core is compiled in) | ✍️ |
| Julia | `bindings/julia` | `ccall` | ✍️ |
| JavaScript / TypeScript | `runtime/web` | the native web runtime (three.js) | ✅ (the demo) |

✅ means the example ran here and its checks passed (they print identical numbers in every language). ✍️ means the binding is written to the same tested C API but was not compiled here.

Any other language with a C foreign-function interface works the same way: Haskell, OCaml, Odin, D, Perl, R, Fortran, Ada, V, Crystal, Common Lisp. Declare the functions in `movy.h` (32 of them) and call them.

## The C API in one page

```c
movy_db *db = movy_db_load("models/Movy-Moves.gguf");     // once; ~45 ms (builds the search index)
movy_db_add_style(db, "models/styles/Zombie.gguf");        // optional: movement styles (see below)
movy_char *c = movy_char_new(db, x, z, yaw);              // one per character (many can share one db)
movy_char_set_option(c, MOVY_OPT_AXES, MOVY_AXES_UNITY);  // optional: Unity / Unreal conventions
movy_char_teleport(c, x, z, yaw);

movy_input in = {0};
in.move[0] = stick_x; in.move[1] = stick_z;               // wanted travel on the ground, length 0..1
in.gait = MOVY_JOG;                                       // WALK, JOG, RUN, SPRINT, CROUCH
in.face[0] = aim_x; in.face[1] = aim_z;                   // optional: keep facing this way (strafe)
in.jump = jump_pressed;                                   // one frame
movy_char_update(c, &in, dt);                             // any frame rate (60 Hz inside, interpolated)

float pos[MOVY_MAX_JOINTS * 3], rot[MOVY_MAX_JOINTS * 4], root[3], feet[4];
movy_char_positions(c, pos);     // world positions, 28 x (x, y, z)
movy_char_rotations(c, rot);     // world rotations, 28 x (x, y, z, w)
movy_char_root(c, root);         // x, z on the ground, facing yaw
movy_char_contacts(c, feet);     // left heel, left ball, right heel, right ball (0..1)
movy_char_speed(c); movy_char_state(c);   // m/s; MOVING / JUMPING / CROUCHED
movy_char_set_style(c, 1);                // a style added above (0: the base motion)
```

The 28 joints, in order, are:

```
Hips, Chest, Chest2, Chest3, Chest4, Neck, Head, HeadEnd,
RightCollar, RightShoulder, RightElbow, RightWrist, RightWristEnd,
LeftCollar, LeftShoulder, LeftElbow, LeftWrist, LeftWristEnd,
RightHip, RightKnee, RightAnkle, RightToe, RightToeEnd,
LeftHip, LeftKnee, LeftAnkle, LeftToe, LeftToeEnd
```

Each joint's parent is given by `movy_joint_parent`, and you can look a joint up by name with `movy_joint_find`.

**Units and axes.** Positions are in metres and angles in radians. The default axes are glTF's: Y up, right handed, with the character facing +Z. This is what three.js, Godot, Bevy, Fyrox and Blender's glTF export use. Two other conventions are converted for you, for everything going in and out:

- `MOVY_AXES_UNITY`: Y up, left handed.
- `MOVY_AXES_UNREAL`: Z up, X forward, centimetres. Inputs are given as (x, y), and the root comes back as (x, y, yaw).

**Options** (`movy_char_set_option`):

| Option | Default | Effect |
|---|---|---|
| `MOVY_OPT_SCALE` | 1 | Character size. Steps scale with it, so a 2 m giant doesn't slide. |
| `MOVY_OPT_SPEED_WALK` … `SPRINT`, `CROUCH` | 1.5, 2.7, 3.3, 4.4, 0.9 m/s | Speed for each gait. |
| `MOVY_OPT_ARM_SWING` | 1.7 | How far the arms swing. |
| `MOVY_OPT_HIP_YAW_KEEP` / `HIP_ROLL_KEEP` | 0.6 / 0.75 | How much of the recorded hip swivel and hip drop is kept. Raise them for a looser walk. |
| `MOVY_OPT_CROUCH_DROP` / `CROUCH_LEAN` | 0.18 m / 25° | How deep the crouch goes. |
| `MOVY_OPT_STYLE` | on | The demo's finish: trunk lean, wider arm swing, the spine leaning into speed changes and turns. 0 gives the raw recording. |
| `MOVY_OPT_FOOT_LOCK` | on | Planted feet hold still (two-bone leg IK). |

## Movement styles

`models/styles/` holds 100 movement styles from 100STYLE, from Aeroplane, Akimbo and Angry to Zombie. Each is one file of 140–260 kB, 19 MB for all of them, and `models/styles/index.json` lists them with a description of each.

Every style has its own recorded idle, forward / backward / sideways walk and run, and turns, starts and stops (about two minutes of motion). Add the ones you need to the database and set one on a character:

```c
int zombie = movy_db_add_style(db, "models/styles/Zombie.gguf");   // -> style index (>= 1); ~0.1 s
movy_char_set_style(hero, zombie);                                 // 0: back to the base motion
```

A character in a style stands, walks and runs only in that style's recorded frames, at the style's own paces. For example, Old walks at 0.22 m/s and Angry at 1.7 m/s. Jog, run and sprint all use the style's one recorded run. Jumps and crouching still come from the base motion.

The finishing touches tuned for the base walk are off for a style, so it plays as recorded: Aeroplane's arms stay out like wings. Those touches are the wider arm swing, the trunk lean, the hip tone and the straightened wrists.

Add styles before characters update on other threads, because adding one changes the database. Every binding has the same two calls (`add_style` / `AddStyle` / `addStyle`, `set_style` / `Style` / `setStyle`). The Unity, Unreal and Godot components take a style name.

Styles are stored at 30 frames a second and rebuilt to 60 on load, with an error of 0.1 mm on average. They are delta-coded and zlib-compressed, and the C library includes its own small decoder. To rebuild them from 100STYLE, run `python3 training/build_styles.py --data data/100STYLE --out models/styles`.

## Driving your skeleton

There are two ways to use the output:

- **Positions.** Use the 28 joint positions as targets for your engine's IK or retargeter.
- **Rotations.** Use the rotations directly, which needs no IK. `rot[j]` is the turn from Movy's *stand pose* (`movy_stand_pose`: standing relaxed, arms hanging, facing +Z) to now, including the character's facing.

To retarget with rotations, set up once at load:

```
bind[j]   = the bone's world rotation in your model's bind pose (any rest pose: T-pose, A-pose)
dir[j]    = the direction from that bone to the next mapped bone, in that bind pose
offset[j] = FromToRotation(dir[j], stand[child] - stand[j])      // lays your bone onto Movy's stand pose
```

Then every frame:

```
bone_world_rotation[j] = rot[j] * offset[j] * bind[j]
hips_world_position    = pos[Hips]
```

This was checked numerically on a T-pose rig with arbitrary bind rotations, over 10 s of walking, jogging, turning and a jump. Every bone points where Movy's does, within 0.03°.

The only exception is the pelvis. On purpose, it follows the hip line, as a real pelvis does, and the lower-back bend goes into the spine bones instead. The Unity, Unreal and Godot components do exactly this.

**Root motion.** Place your character's capsule or transform at `movy_char_root` each frame. Do the reverse to collide: move your capsule, and if it was blocked, `movy_char_teleport` the character to where the capsule ended up.

**Footsteps.** A contact rising past 0.5 is a footstep. The web demo plays a random recorded step there.

**Threads and determinism.** A `movy_db` is read-only and can be shared by any number of threads. Each `movy_char` must be used by one thread at a time. The same inputs always give the same motion, on every platform and at any frame rate. That suits lockstep multiplayer and replays.

**Cost.** About 85 µs per character per frame (one desktop core), so ten characters take under 1 ms. The search runs ten times a second per character.

## C

```sh
cd runtime/c && make && ./movy_walk ../../models/Movy-Moves.gguf   # or: cmake -B build && cmake --build build
```

To use the library, add `movy.c` and `movy.h` to your project, or link `libmovy.a` or `libmovy.so`. The example is `runtime/c/examples/walk.c`, and the tests are `make test`.

## C++

```cpp
#include "movy.hpp"                       // runtime/bindings/cpp; compile runtime/c/movy.c too
movy::Database db("models/Movy-Moves.gguf");
movy::Character hero(db);
movy::Input in; in.move = {0, 1}; in.gait = MOVY_JOG;
hero.update(in, dt);
for (int j = 0; j < db.jointCount(); j++) { movy::Vec3 p = hero.position(j); movy::Quat q = hero.rotation(j); }
```

## Rust

```toml
[dependencies]
movy = { path = "Movy/runtime/bindings/rust" }
```

```rust
let db = movy::Database::load("models/Movy-Moves.gguf")?;       // Send + Sync: share it
let mut hero = movy::Character::new(&db);                       // borrows db
hero.update(&movy::Input { movement: [0.0, 1.0], gait: movy::Gait::Jog, ..Default::default() }, dt);
for (j, p) in hero.positions().iter().enumerate() { /* db.joint_name(j), p: [f32; 3] */ }
```

In Bevy, keep the `Database` in a `Resource` (it is `Sync`). Characters borrow the database, so give each entity its character from a leaked `&'static Database` (`Box::leak`), stored in a component as `Mutex<Character<'static>>`. A character is `Send` but not `Sync`, and Bevy components must be both. Each frame, a system that runs after input calls `update` and writes `rotations()` onto the `Transform`s of the bones your glTF scene spawned, using the retargeting recipe above (Bevy is glTF axes).

## Python (also Blender)

```python
import movy                                   # runtime/bindings/python/movy.py; needs runtime/c built (make)
db = movy.Database("models/Movy-Moves.gguf")
hero = movy.Character(db)
hero.update(move=(0, 1), gait=movy.JOG, dt=1/60)
hero.positions()      # [(x, y, z)] * 28     hero.positions_np() -> (28, 3) numpy array
hero.rotations()      # [(x, y, z, w)] * 28
```

To bake Movy into a Blender action, step the character at the scene's fps. Each frame, set every pose bone's rotation with the retargeting recipe, then `keyframe_insert`. Blender is Z up, so convert (x, y, z) → (x, −z, y).

## Go

```go
import "movy/movy"                             // runtime/bindings/go (cgo; no shared library needed)
db, err := movy.Load("models/Movy-Moves.gguf")
hero := db.NewCharacter(0, 0, 0)
hero.Update(movy.Input{Move: [2]float32{0, 1}, Gait: movy.Jog}, dt)
joints := hero.Positions()                     // [][3]float32
```

## Java, Kotlin, Android

```sh
cc -O2 -shared -fPIC -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -Iruntime/c \
   runtime/bindings/java/native/movy_jni.c runtime/c/movy.c -lm -o libmovyjni.so
```

```java
try (Movy.Database db = new Movy.Database("models/Movy-Moves.gguf"); Movy.Character hero = new Movy.Character(db)) {
  Movy.Input in = new Movy.Input(); in.moveZ = 1; in.gait = Movy.JOG;
  hero.update(in, dt);
  float[] joints = hero.positions(), bones = hero.rotations();
}
```

Kotlin uses the same classes (`runtime/bindings/kotlin/Example.kt`). On Android:

- Add `movy_jni.c` and `movy.c` to `CMakeLists.txt` as `add_library(movyjni SHARED ...)`.
- Load the database from the asset's bytes with `new Movy.Database(bytes)`.

## C# (.NET, Unity, Godot)

```csharp
using var db = new Movy.Database("Movy-Moves.gguf");
using var hero = new Movy.Character(db, Movy.Axes.Unity);
hero.Update(new Movy.Input { MoveX = 0, MoveZ = 1, Gait = Movy.Gait.Jog }, Time.deltaTime);
float[] joints = hero.Positions, bones = hero.Rotations;
```

**Unity.** Set up:

1. Put the native library in `Assets/Plugins`, and `Movy.cs` and `MovyCharacter.cs` in `Assets/Scripts`.
2. Put `Movy-Moves.gguf` in `Assets/StreamingAssets`.
3. Add `MovyCharacter` to any Humanoid model: Mixamo, VRoid, UMA or your own.

Controls are WASD relative to the camera, Shift to jog, Ctrl to sprint, C to crouch and Space to jump. To drive it from code, turn off `readKeyboard` and set `input`.

For iOS and WebGL builds, compile `movy.c` into the player instead of shipping a library. Unity builds C sources placed in `Assets/Plugins/iOS` (iOS) and `Assets/Plugins` (WebGL), and `Movy.cs` then binds to `__Internal`.

**Godot 4 (.NET).** Add `MovyCharacter3D.cs` to a Node3D above your model's Skeleton3D. Its bone map defaults to Mixamo's names.

## Unreal Engine 5

1. Copy `runtime/c/movy.c`, `movy.h` and `bindings/unreal/MovyComponent.*` into `Source/<Game>/Movy/`.
2. Put `Movy-Moves.gguf` in `Content/Movy/`.
3. Add a PoseableMesh component and a Movy component to your character.
4. Set `MoveInput`, `Gait` and `Jump()` from your input or AI.

The bone map defaults to the UE5 Mannequin. The core handles Unreal's axes and centimetres.

## Ruby, PHP

```ruby
require_relative "movy"                       # runtime/bindings/ruby (Fiddle)
hero = Movy::Character.new(Movy::Database.new("models/Movy-Moves.gguf"))
hero.update(move: [0, 1], gait: Movy::JOG, dt: 1.0 / 60)
hero.positions
```

```php
require 'movy.php';                            // runtime/bindings/php (FFI; php -d ffi.enable=1)
$hero = new Movy\Character(new Movy\Database('models/Movy-Moves.gguf'));
$hero->update([0, 1], Movy\JOG, 1 / 60);
$hero->positions();
```

## Lua (LuaJIT: LÖVE, Defold, OpenResty)

```lua
local movy = require("movy")                  -- runtime/bindings/lua
local hero = movy.Character(movy.Database("models/Movy-Moves.gguf"))
hero:update({ move = {0, 1}, gait = movy.JOG }, dt)
local p = hero:positions()                    -- p[1..28] = {x, y, z}
```

## Zig

```zig
const movy = @import("movy.zig");             // runtime/bindings/zig; add runtime/c/movy.c, link libc
var db = try movy.Database.load("models/Movy-Moves.gguf");
var hero = try movy.Character.init(&db);
hero.update(.{ .move = .{ 0, 1 }, .gait = .jog }, dt);
const joints = hero.positions();               // []const [3]f32
```

## Swift, Dart / Flutter, Nim, Julia

```swift
let hero = MovyCharacter(try MovyDatabase(path: path))   // runtime/bindings/swift (module.modulemap + Movy.swift)
hero.update(move: SIMD2(0, 1), gait: .jog, dt: 1.0 / 60) // hero.positions: [SIMD3<Float>], hero.rotations: [simd_quatf]
```

```dart
final hero = MovyCharacter(MovyDatabase('models/Movy-Moves.gguf'));   // runtime/bindings/dart (dart:ffi)
hero.update(moveZ: 1, gait: MovyGait.jog, dt: 1 / 60);                // hero.positions: Float32List
```

```nim
import movy                                      # runtime/bindings/nim (compiles the C core in)
var hero = newCharacter(loadDatabase("models/Movy-Moves.gguf"))
hero.update(MovyInput(move: [0'f32, 1], gait: 1), 1/60)
```

```julia
include("Movy.jl"); using .Movy                  # runtime/bindings/julia (ccall)
hero = Movy.Character(Movy.Database("models/Movy-Moves.gguf"))
Movy.update!(hero, (0f0, 1f0), Movy.JOG, 1/60); Movy.positions(hero)
```

## JavaScript / TypeScript (web)

The browser runtime is the native one. It renders the full character with muscles, fingers, toes and sound. `index.html` is a complete example.

```js
import { MotionDB, readMovyMoves } from './runtime/web/motionmatch.js';
import { NeuralHuman } from './runtime/web/humannet.js';
const moves = new MotionDB(readMovyMoves(await (await fetch('models/Movy-Moves.gguf')).arrayBuffer()));
const hero = new NeuralHuman(THREE, scene, net, { moves, model });   // see index.html for net and model
hero.update({ move: [0, 1], gait: 'jog', action: jumpPressed ? 'jump' : undefined }, dt);
```

## Licence

- **The code** is Apache-2.0.
- **`Movy-Moves.gguf`** is CC BY 4.0 motion capture (100STYLE and the CMU database). You may ship it in commercial games with attribution (see `MODEL_LICENSE` and `NOTICE`). CMU asks that the data not be resold as a motion database in itself.
