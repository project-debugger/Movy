//! cargo run --release --example walk -- ../../../models/Movy-Moves.gguf
use movy::{Character, Database, Gait, Input, State};

fn main() -> Result<(), movy::Error> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "models/Movy-Moves.gguf".into());
    let db = Database::load(&path)?;
    println!("movy {} - {} joints, {} clips, {} frames", movy::version(), db.joint_count(), db.clip_count(), db.frame_count());
    let mut hero = Character::new(&db);
    let head = db.joint("Head").unwrap();
    for frame in 0..6 * 60 {
        let t = frame as f32 / 60.0;
        let input = Input {
            movement: if t < 2.0 { [0.0, 1.0] } else { [1.0, 0.0] }, // forward, then turn to +X
            gait: if t < 3.0 { Gait::Walk } else { Gait::Jog },
            jump: frame == 4 * 60,
            ..Default::default()
        };
        hero.update(&input, 1.0 / 60.0);
        if frame % 30 == 0 {
            let r = hero.root();
            let h = hero.positions()[head];
            println!("t={t:.1}s root ({:5.2}, {:5.2}) yaw {:5.2}  {:.2} m/s  head y {:.2}{}", r.x, r.z, r.yaw, hero.speed(), h[1],
                if hero.state() == State::Jumping { "  (jumping)" } else { "" });
        }
    }
    Ok(())
}
