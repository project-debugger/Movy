# movy (Rust)

Realistic human locomotion from real motion capture for Rust games (Bevy, Fyrox, macroquad, your own engine):
walk, jog, run, sprint, crouch, strafe and jump by motion matching, feet planted. A safe wrapper over Movy's
portable C core (compiled by `build.rs` with the `cc` crate: no system library needed).

```toml
[dependencies]
movy = { path = "path/to/Movy/runtime/bindings/rust" }
```

```rust
let db = movy::Database::load("models/Movy-Moves.gguf")?;
let mut hero = movy::Character::new(&db);
hero.update(&movy::Input { movement: [0.0, 1.0], gait: movy::Gait::Jog, ..Default::default() }, dt);
let joints = hero.positions();   // [[f32; 3]; 28], world space
let bones = hero.rotations();    // [[f32; 4]; 28], x y z w
```

See `examples/walk.rs` and `docs/INTEGRATION.md` (Bevy example) in the Movy repository.
