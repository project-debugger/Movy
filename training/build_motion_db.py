#!/usr/bin/env python3
"""Build models/Movy-Moves.gguf: real recorded human motion for motion matching (runtime/web/motionmatch.js).

Motion matching is how current AAA games move their characters: instead of a network generating poses, the game keeps
a database of motion capture and, several times a second, jumps to the recorded frame whose pose and next second of
travel best match where the player wants to go, blending the jump away over ~0.1 s. What you see is real recorded
motion, never an average of it.

The database holds, on the 100STYLE skeleton (28 joints, the human network's), retargeted like the network's training
data (training/cmudata.py):
  - CMU subject 16: walks, veers, 90-degree turns, slow stops; runs and jogs with veers, turns and sudden stops
    (plus three of its runs looped into long steady runs, cmudata.loop_run)
  - CMU subject 69: walking and turning round, turning on the spot, walking backwards
  - CMU subjects 35, 127, 104: straight walks and runs, fast runs, starting and stopping
  - 100STYLE Neutral standing (ID) and walking sideways (SW): idling, side steps
  - jumps (CMU 16: standing, high and forward jumps; 127: running jumps), tagged 'jump', and 100STYLE Crouched
    (crouched standing, walking forwards, backwards, sideways and turning), tagged 'crouch': the runtime plays them on
    the player's jump / while crouch is held
Per frame: joint positions in the body's frame (root: the smoothed pelvis on the floor, facing: the smoothed hips and
shoulders, as in train_human.py) in millimetres (int16), the root's motion to the next frame (mm, 1e-4 rad), and
heel / ball contacts. The runtime mirrors everything left-right itself, so turns both ways come from one recording.

    python3 training/build_motion_db.py --data data/100STYLE --cmu data/cmu --out models/Movy-Moves.gguf
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_human as th  # noqa: E402
from cmudata import load_cmu  # noqa: E402
from humandata import load_styles  # noqa: E402
from train_mann import rot_inv, to_root  # noqa: E402

FPS = 60
r2 = lambda a, b: list(range(a, b + 1))
# (clip name as the loaders name it, first frame, last frame or None)
SELECTION = (
    [(f"CMU_16_{i:02d}_walk.bvh", 0, None) for i in r2(11, 34) + [47, 58]]
    + [(f"CMU_16_{i:02d}_run.bvh", 0, None) for i in [8] + r2(35, 46) + r2(48, 57)]
    + [(f"CMU_16_{i}loop_run.bvh", 0, None) for i in (35, 36, 45)]
    + [("CMU_69_06_walk.bvh", 0, 900), ("CMU_69_13_walk.bvh", 0, 900), ("CMU_69_16_walk.bvh", 0, None),
       ("CMU_69_34_walk.bvh", 0, 700)]
    + [(f"CMU_69_{i}_walk.bvh", 0, None) for i in (20, 22, 24, 26, 28, 30, 32)]
    + [("CMU_35_01_walk.bvh", 0, None), ("CMU_35_02_walk.bvh", 0, None)]
    + [(f"CMU_35_{i}_run.bvh", 0, None) for i in r2(17, 21)] + [(f"CMU_35_{i}loop_run.bvh", 0, None) for i in (17, 20, 21)]
    + [(f"CMU_127_{i:02d}_run.bvh", 0, None) for i in r2(3, 20)]
    + [(f"CMU_104_{i:02d}_run.bvh", 0, None) for i in (6, 8, 9, 10, 53, 54, 56, 57)]
    + [("Neutral_ID.bvh", 0, 1500), ("Neutral_SW.bvh", 0, 900)]
    + [("Crouched_ID.bvh", 0, None), ("Crouched_FW.bvh", 0, 1800), ("Crouched_TR1.bvh", 0, 2400), ("Crouched_BW.bvh", 0, 1200),
       ("Crouched_SW.bvh", 0, 1200)]
)


def gguf_bytes(kvs: list, tensors: list) -> bytes:
    """Minimal GGUF v3 writer: kvs [(key, 'str'|'u32', value)], tensors [(name, np.ndarray (int16 / int8))]."""
    s = lambda b: struct.pack("<Q", len(b.encode())) + b.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, t, v in kvs:
        head += s(k) + (struct.pack("<I", 8) + s(v) if t == "str" else struct.pack("<II", 4, v))
    gtype = {np.dtype("int16"): 25, np.dtype("int8"): 24}
    blobs, off = [], 0
    for name, a in tensors:
        pad = -off % 32; blobs.append(b"\0" * pad); off += pad
        head += s(name) + struct.pack("<I", a.ndim) + b"".join(struct.pack("<Q", d) for d in a.shape[::-1]) + struct.pack("<IQ", gtype[a.dtype], off)
        raw = np.ascontiguousarray(a).tobytes(); blobs.append(raw); off += len(raw)
    head += b"\0" * (-len(head) % 32)
    return head + b"".join(blobs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding 100STYLE")
    ap.add_argument("--cmu", required=True, help="folder of the CMU BVH conversion")
    ap.add_argument("--cmu-select", default=str(Path(__file__).resolve().parent / "cmu_locomotion.tsv"))
    ap.add_argument("--actions", default=str(Path(__file__).resolve().parent / "cmu_actions.tsv"), help="jumps and crouch-walks (tagged 'jump' / 'crouch')")
    ap.add_argument("--out", default="models/Movy-Moves.gguf")
    a = ap.parse_args()
    clips = load_styles(a.data, ["Neutral"], ["FW", "BW", "SW", "ID", "TR1", "TR2", "TR3"])
    names = clips[0][1].names; ix = {n: i for i, n in enumerate(names)}; P = len(names)
    cmu, rt = load_cmu(a.cmu, a.cmu_select, clips[0][1], np.concatenate([c[2] for c in clips]), loops=8.0)
    acts, _ = load_cmu(a.cmu, a.actions, clips[0][1], None, rt=rt)
    crouch = load_styles(a.data, ["Crouched"], ["FW", "BW", "SW", "ID", "TR1"])
    pool = {c[0]: c[2] for c in clips + crouch + cmu + acts}
    selection = list(SELECTION) + [(c[0], 0, None) for c in acts]
    sgn = th.facing_sign(clips + cmu, ix)  # (from the locomotion: jumps and crouches would only blur it)
    pose, root, cont, table, missing = [], [], [], [], []
    for name, f0, f1 in selection:
        if name not in pool:
            missing.append(name); continue
        pos = pool[name][f0:f1]
        F = len(pos)
        if F < 30:
            missing.append(name); continue
        r, yaw, con = th.clip_features(pos, ix, sgn)
        r3 = np.stack([r[:, 0], np.zeros(F), r[:, 1]], 1)[:, None, :]
        L = to_root(yaw[:, None], pos - r3)                                    # [F, P, 3] body frame
        d = np.diff(r, axis=0, append=r[-1:] + (r[-1:] - r[-2:-1]))
        dl = rot_inv(yaw[:, None], d[:, None, :])[:, 0]                         # root motion to the next frame, body frame
        dy = np.arctan2(np.sin(np.diff(yaw, append=2 * yaw[-1] - yaw[-2])), np.cos(np.diff(yaw, append=2 * yaw[-1] - yaw[-2])))
        tag = "jump" if name.endswith("_jump.bvh") else "crouch" if name.startswith("Crouched_") else "loco"
        table.append([sum(len(p) for p in pose), F, name, tag])
        if name.startswith("CMU_"):
            # CMU's actors, retargeted, step ~3 cm narrower than 100STYLE's on the same skeleton (ankles 12.5 vs 15.5 cm
            # apart walking, knees 16.5 vs 18.6): on the character the knees brushed and the feet landed on one line, the
            # legs looking crossed. Each lower leg moves out 1.5 cm (knee 1 cm), hips untouched.
            L = L.copy()
            for side, sg in (("Left", 1.0), ("Right", -1.0)):
                L[:, ix[f"{side}Knee"], 0] += sg * 0.010
                for j in ("Ankle", "Toe", "ToeEnd"):
                    L[:, ix[f"{side}{j}"], 0] += sg * 0.015
        pose.append(np.round(L.reshape(F, -1) * 1000).astype(np.int16))
        root.append(np.round(np.concatenate([dl * 1000, dy[:, None] * 1e4], 1)).astype(np.int16))
        cont.append(con.astype(np.int8))
    pose, root, cont = np.concatenate(pose), np.concatenate(root), np.concatenate(cont)
    meta = {"fps": FPS, "points": names, "parents": clips[0][1].parents, "rest_lengths": (np.linalg.norm(clips[0][1].offsets, axis=1) * 0.01).tolist(),
            "feet": th.FEET, "clips": table, "units": {"pose": "mm, body frame (x left, y up, z forward)", "root": "dx, dz mm and dyaw 1e-4 rad per frame, body frame"},
            "data": "CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, subjects 16, 35, 69, 104, 127; free for research and commercial use) and 100STYLE (Mason, Starke, Komura 2022, CC BY 4.0), retargeted to the 100STYLE skeleton",
            "license": "CC BY 4.0 (100STYLE); CMU's data is free for all uses, not for resale as a database"}
    blob = gguf_bytes([("general.architecture", "str", "movy-moves"), ("general.name", "str", "Movy-Moves"), ("general.alignment", "u32", 32),
                       ("general.license", "str", meta["license"]), ("movy-moves.meta_json", "str", json.dumps(meta))],
                      [("pose", pose), ("root", root), ("contact", cont)])
    Path(a.out).write_bytes(blob)
    print(json.dumps({"out": a.out, "MB": round(len(blob) / 1e6, 2), "frames": len(pose), "seconds": round(len(pose) / FPS, 1), "clips": len(table), "missing": missing}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
