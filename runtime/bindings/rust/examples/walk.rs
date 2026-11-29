//! cargo run --release --example walk -- ../../../models/Movy-Moves.gguf
use movy::{Character, Database, Gait, Input, State};

fn main() -> Result<(), movy::Error> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "models/Movy-Moves.gguf".into());
    let mut db = Database::load(&path)?;
    // a movement style, if the style files are next to the database
    let dir = std::path::Path::new(&path).parent().unwrap_or(std::path::Path::new("."));
    let zombie = db.add_style(dir.join("styles/Zombie.gguf")).ok();
    println!("movy {} - {} joints, {} clips, {} frames", movy::version(), db.joint_count(), db.clip_count(), db.frame_count());
    let mut hero = Character::new(&db);
    if let Some(z) = zombie { println!("style {z}: {} ({})", db.style_name(z).unwrap(), db.style_description(z).unwrap()); }
    let head = db.joint("Head").unwrap();
    for frame in 0..6 * 60 {
        let t = frame as f32 / 60.0;
        let input = Input {
            movement: if t < 2.0 { [0.0, 1.0] } else { [1.0, 0.0] }, // forward, then turn to +X
            gait: if t < 3.0 { Gait::Walk } else { Gait::Jog },
            jump: frame == 4 * 60,
            ..Default::default()
        };
        if frame == 5 * 60 { if let Some(z) = zombie { hero.set_style(z); } } // the last second as a zombie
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
