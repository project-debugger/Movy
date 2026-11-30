"""Builds the dog's motion-matching database: models/Movy-Dog-Moves.gguf.

The animals' moving and turning can play back real recorded dog motion (runtime/web/dogmatch.js) instead of the
network's prediction, the way the human does (models/Movy-Moves.gguf). Source: the MANN dog motion capture (Zhang,
Starke, Komura, Saito, SIGGRAPH 2018; CC BY-NC 4.0), the same 51 clips (41 minutes at 60 fps) the network learned from.

Only the locomotion of each clip is kept: standing, walking, trotting, cantering, galloping and turning. Lying,
sitting, jumping, rearing and standing on raised surfaces are cut out (the network still plays those actions), and so
is any stretch shorter than 1.5 s.

Format: the style codec of training/build_styles.py (GGUF architecture "movy-style", one zlib "data" tensor): pose at
30 Hz as per-clip differences in byte planes (rebuilt to 60 Hz by cubic interpolation), root motion and paw contacts
at 60 Hz. Pose: the dog's 27 points in mm in its body frame (x left, y up from the ground, z forward), as the network's
output; root: dx, dz (mm) and dyaw (1e-4 rad) per frame in the body frame; contacts: front left, front right, hind
left, hind right.

    python3 training/build_dog_moves.py --data data/dog --out models/Movy-Dog-Moves.gguf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_motion_db import FPS, gguf_bytes  # noqa: E402
from build_styles import decode, encode  # noqa: E402
from dogdata import load_all  # noqa: E402
from train_mann import PAWS, clip_features, rot_inv, to_root  # noqa: E402

MIN_LEN = 91  # 1.5 s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dog")
    ap.add_argument("--out", default="models/Movy-Dog-Moves.gguf")
    a = ap.parse_args()
    clips = load_all(a.data)
    names = clips[0][1].names; ix = {n: i for i, n in enumerate(names)}; P = len(names)
    p0 = np.concatenate([p for _, _, p in clips])
    ac = p0[:, ix["LeftUpLeg"]] - p0[:, ix["RightUpLeg"]]; ac[:, 1] = 0
    sgn = 1.0 if np.mean(np.sum(np.cross([0.0, 1.0, 0.0], ac) * (p0[:, ix["Spine1"]] - p0[:, ix["Hips"]]), axis=1)) > 0 else -1.0
    table, data60, kept, total = [], [], 0, 0
    for cname, _, pos in clips:
        F = len(pos); total += F
        root, yaw, labels, contacts, elevated = clip_features(pos, ix, sgn)
        hip, chest = pos[:, ix["Hips"], 1] / 0.469, pos[:, ix["Spine1"], 1] / 0.437
        good = (labels.max(1) < 0.15) & ~elevated & (hip > 0.8) & (chest > 0.8)
        i = 0
        while i < F:
            if not good[i]:
                i += 1; continue
            j = i
            while j < F and good[j]:
                j += 1
            n = j - i; n -= 1 - n % 2
            if n >= MIN_LEN:
                s = slice(i, i + n); ps = pos[s]; r = root[s]; y = yaw[s]
                L = to_root(y[:, None], ps - np.stack([r[:, 0], np.zeros(n), r[:, 1]], 1)[:, None, :])
                nr = root[i + 1:i + n + 1] if i + n < F else np.concatenate([root[i + 1:i + n], root[i + n - 1:i + n] * 2 - root[i + n - 2:i + n - 1]])
                d = nr - r
                dl = rot_inv(y[:, None], d[:, None, :])[:, 0]
                ny = yaw[i + 1:i + n + 1] if i + n < F else np.concatenate([yaw[i + 1:i + n], yaw[i + n - 1:i + n] * 2 - yaw[i + n - 2:i + n - 1]])
                dy = np.arctan2(np.sin(ny - y), np.cos(ny - y))
                table.append([sum(len(p) for p, _, _ in data60), n, f"{cname[:-4]}@{i}", "loco"])
                data60.append((np.round(L.reshape(n, -1) * 1000).astype(np.int16), np.round(np.concatenate([dl * 1000, dy[:, None] * 1e4], 1)).astype(np.int16),
                               contacts[s].astype(np.int8)))
                kept += n
            i = j
    blob, ms = encode(data60)
    pose, rt, ct = decode(blob, ms, P * 3)
    ref = np.concatenate([p for p, _, _ in data60]).astype(np.int32)
    assert pose.shape == ref.shape and np.array_equal(rt, np.concatenate([r for _, r, _ in data60]))
    err = np.abs(pose.astype(np.int32) - ref)
    b0 = clips[0][1]
    meta = {"fps": FPS, "style": "Dog", "description": "real dog locomotion (MANN motion capture): standing, walking, trotting, cantering, galloping, turning",
            "points": names, "parents": b0.parents, "rest_lengths": (np.linalg.norm(b0.offsets, axis=1) * 0.01).tolist(), "paws": PAWS, "clips": table,
            "codec": {"name": "movy-style-1", "stored": ms, "channels": P * 3},
            "units": {"pose": "mm, body frame (x left, y up, z forward)", "root": "dx, dz mm and dyaw 1e-4 rad per frame, body frame"},
            "data": "MANN dog motion capture (Zhang, Starke, Komura, Saito 2018), locomotion only", "license": "CC BY-NC 4.0 (MANN dog data)"}
    g = gguf_bytes([("general.architecture", "str", "movy-style"), ("general.name", "str", "Movy-Dog-Moves"), ("general.alignment", "u32", 32),
                    ("general.license", "str", meta["license"]), ("movy-style.meta_json", "str", json.dumps(meta))],
                   [("data", np.frombuffer(blob, np.int8))])
    Path(a.out).write_bytes(g)
    print(f"{a.out}: {len(g) / 1e6:.2f} MB, {len(table)} clips, {kept / FPS / 60:.1f} of {total / FPS / 60:.1f} min kept; "
          f"30 Hz rebuild error mean {err.mean():.2f} mm, p99.9 {np.percentile(err, 99.9):.1f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
