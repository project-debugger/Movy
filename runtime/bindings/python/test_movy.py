"""python3 -m pytest test_movy.py  (or python3 test_movy.py)"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import movy

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models", "Movy-Moves.gguf")


def test_walk():
    db = movy.Database(DB)
    assert db.joint_count == 28 and db.joint("Hips") == 0 and db.joint_parents[0] == -1
    c = movy.Character(db)
    for _ in range(240):
        c.update(move=(0, 1))
    x, z, yaw = c.root()
    assert z > 3.5 and abs(x) < 0.6
    assert 1.1 < c.speed < 1.9
    assert all(abs(sum(v * v for v in q) - 1) < 1e-3 for q in c.rotations())
    assert 0.85 < c.positions()[0][1] < 1.05


def test_errors_and_memory():
    try:
        movy.Database("/no/such.gguf"); assert False
    except movy.MovyError as e:
        assert "cannot open" in str(e)
    with open(DB, "rb") as f:
        db = movy.Database(data=f.read())
    c = movy.Character(db, axes=movy.AXES_UNITY)
    c.update(move=(-1, 0), gait=movy.JOG)
    assert len(c.positions()) == 28


def test_styles():
    db = movy.Database(DB)
    zombie = db.add_style(os.path.join(os.path.dirname(DB), "styles", "Zombie.gguf"))
    assert db.styles == ["Neutral", "Zombie"] and db.style("Zombie") == zombie and "zombie" in db.style_description(zombie)
    c = movy.Character(db); c.style = zombie; assert c.style == zombie
    for _ in range(300):
        c.update(move=(0, 1))
    assert c.speed < 0.7


if __name__ == "__main__":
    test_walk(); test_errors_and_memory(); test_styles(); print("python: all tests passed")
