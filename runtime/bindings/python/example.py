"""python3 example.py ../../../models/Movy-Moves.gguf  -- walks, turns, jogs and jumps; prints the root and head"""
import sys
import movy

db = movy.Database(sys.argv[1] if len(sys.argv) > 1 else "models/Movy-Moves.gguf")
hero = movy.Character(db)
head = db.joint("Head")
for frame in range(6 * 60):
    t = frame / 60
    hero.update(move=(0, 1) if t < 2 else (1, 0), gait=movy.WALK if t < 3 else movy.JOG, jump=frame == 240, dt=1 / 60)
    if frame % 60 == 0:
        x, z, yaw = hero.root()
        print(f"t={t:.0f}s root ({x:5.2f}, {z:5.2f}) yaw {yaw:5.2f}  {hero.speed:.2f} m/s  head y {hero.positions()[head][1]:.2f}"
              + ("  (jumping)" if hero.state == movy.JUMPING else ""))
