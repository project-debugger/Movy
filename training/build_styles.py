"""Builds one compact motion-matching file per 100STYLE style: models/styles/<Style>.gguf.

100STYLE (Mason, Starke, Komura 2022; CC BY 4.0) is one performer moving in 100 styles, from Aeroplane to Zombie,
each recorded standing, walking and running forwards, backwards and sideways, and in free transitions. Each style
file holds that style's idle, forward / backward / sideways walk and run, and transitions (turns, starts, stops),
trimmed to about two minutes (2.1 at most), on the same 28-joint skeleton as models/Movy-Moves.gguf. The runtimes load a style on
top of the base database, and a character set to it moves in that style (jumps and crouching come from the base).

Format (GGUF, architecture "movy-style"; meta JSON as Movy-Moves' plus "codec"), one tensor "data" (uint8 bytes): a
zlib stream holding, in order,
  - the pose at 30 frames a second (every other 60 Hz frame; the 60 Hz frames between are rebuilt on load by cubic
    interpolation: (-a + 9b + 9c - d) / 16, rounded down after adding 8), int16 millimetres in the body frame,
    each clip's values as differences from the clip's previous stored frame (the first from 0), split into low
    bytes then high bytes, channel by channel (channel-major);
  - the root motion at 60 Hz (dx, dz mm; dyaw 1e-4 rad), int16, the same byte planes, no differences;
  - the foot contacts at 60 Hz, int8 (L heel, L ball, R heel, R ball).
Clips have an odd number of 60 Hz frames (2 m - 1 for m stored poses). About 0.15-0.25 MB per style.

    python3 training/build_styles.py --data data/100STYLE --out models/styles [--styles Angry,Zombie]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_human as th  # noqa: E402
from build_motion_db import FPS, clean_directions, gguf_bytes  # noqa: E402
from humandata import load_styles  # noqa: E402
from train_mann import rot_inv, to_root  # noqa: E402

# 60 Hz frames kept per recording kind (from the start of 100STYLE's own cut): ~2 minutes a style
BUDGET = {"ID": 481, "FW": 1201, "BW": 601, "SW": 721, "FR": 901, "BR": 601, "SR": 721, "TR1": 1501, "TR2": 601, "TR3": 601}


def planes(a: np.ndarray) -> bytes:
    """int16 array [F, C] -> low bytes then high bytes, channel-major."""
    u = np.ascontiguousarray(a.astype(np.int16).T).view(np.uint16)
    return (u & 255).astype(np.uint8).tobytes() + (u >> 8).astype(np.uint8).tobytes()


def upsample(s: np.ndarray) -> np.ndarray:
    """Stored 30 Hz int16 poses [m, C] -> 60 Hz [2m - 1, C], exactly as the runtimes rebuild them."""
    m = len(s); out = np.empty((2 * m - 1, s.shape[1]), np.int32); s = s.astype(np.int32)
    out[0::2] = s
    for k in range(m - 1):
        a, b, c, d = s[max(k - 1, 0)], s[k], s[k + 1], s[min(k + 2, m - 1)]
        out[2 * k + 1] = np.floor_divide(-a + 9 * b + 9 * c - d + 8, 16)
    return out


def encode(clips60: list) -> tuple[bytes, list]:
    """clips60: [(pose int16 [F, C], root int16 [F, 3], contact int8 [F, 4])] with F odd -> (zlib bytes, [m per clip])."""
    deltas, roots, conts, ms = [], [], [], []
    for pose, root, cont in clips60:
        s = pose[0::2].astype(np.int32); ms.append(len(s))
        deltas.append(np.diff(s, axis=0, prepend=np.zeros_like(s[:1])))
        roots.append(root); conts.append(cont)
    d = np.concatenate(deltas); assert np.abs(d).max() < 32768
    raw = planes(d) + planes(np.concatenate(roots)) + np.concatenate(conts).astype(np.int8).tobytes()
    return zlib.compress(raw, 9), ms


def decode(blob: bytes, ms: list, C: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The reference decoder (the runtimes do the same): -> pose int16 [F, C], root int16 [F, 3], contact int8 [F, 4]."""
    raw = zlib.decompress(blob); M = sum(ms); F = sum(2 * m - 1 for m in ms); o = 0
    def take_planes(n, c):
        nonlocal o
        lo = np.frombuffer(raw, np.uint8, n * c, o).astype(np.uint16); hi = np.frombuffer(raw, np.uint8, n * c, o + n * c).astype(np.uint16); o += 2 * n * c
        return (lo | (hi << 8)).view(np.int16).reshape(c, n).T
    d = take_planes(M, C).astype(np.int32); root = take_planes(F, 3).copy(); cont = np.frombuffer(raw, np.int8, F * 4, o).reshape(F, 4).copy()
    poses, k = [], 0
    for m in ms:
        s = np.cumsum(d[k:k + m], axis=0); k += m
        poses.append(upsample(s))
    return np.concatenate(poses).astype(np.int16), root, cont


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding 100STYLE")
    ap.add_argument("--out", default="models/styles")
    ap.add_argument("--styles", default="", help="comma-separated (default: all)")
    a = ap.parse_args()
    root_dir = Path(a.data) if (Path(a.data) / "Frame_Cuts.csv").exists() else Path(a.data) / "100STYLE"
    desc = {}
    with open(root_dir / "Dataset_List.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            desc[row["Style Name"].strip()] = row["Description"].strip()
    styles = [s for s in a.styles.split(",") if s] or sorted(desc)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # the skeleton's facing sign, from the neutral recordings (as the base database's)
    neutral = load_styles(root_dir, ["Neutral"], ["FW", "BW", "SW", "ID"])
    names = neutral[0][1].names; ix = {n: i for i, n in enumerate(names)}; P = len(names)
    sgn = th.facing_sign(neutral, ix)
    index, total = [], 0
    for st in styles:
        clips = load_styles(root_dir, [st], list(BUDGET))
        table, data60 = [], []
        for name, bvh, pos in clips:
            kind = name.rsplit("_", 1)[1].split(".")[0]
            n = min(len(pos), BUDGET[kind]); n -= 1 - n % 2  # odd
            if n < 61:
                continue
            pos = pos[:n]
            r, yaw, con = th.clip_features(pos, ix, sgn)
            L = to_root(yaw[:, None], pos - np.stack([r[:, 0], np.zeros(n), r[:, 1]], 1)[:, None, :])
            d = np.diff(r, axis=0, append=r[-1:] + (r[-1:] - r[-2:-1]))
            dl = rot_inv(yaw[:, None], d[:, None, :])[:, 0]
            dy = np.arctan2(np.sin(np.diff(yaw, append=2 * yaw[-1] - yaw[-2])), np.cos(np.diff(yaw, append=2 * yaw[-1] - yaw[-2])))
            L = clean_directions(L, ix, name)
            table.append([sum(len(p) for p, _, _ in data60), n, name, "loco"])
            data60.append((np.round(L.reshape(n, -1) * 1000).astype(np.int16), np.round(np.concatenate([dl * 1000, dy[:, None] * 1e4], 1)).astype(np.int16),
                           con.astype(np.int8)))
        if not data60:
            print(f"{st}: no clips", flush=True); continue
        blob, ms = encode(data60)
        # round trip, and the 30 Hz rebuild's error against the 60 Hz recording
        pose, rt, ct = decode(blob, ms, P * 3)
        ref = np.concatenate([p for p, _, _ in data60]).astype(np.int32)
        assert pose.shape == ref.shape and np.array_equal(rt, np.concatenate([r for _, r, _ in data60])) and np.array_equal(ct, np.concatenate([c for _, _, c in data60]))
        err = np.abs(pose.astype(np.int32) - ref)
        meta = {"fps": FPS, "style": st, "description": desc.get(st, ""), "points": names, "parents": neutral[0][1].parents,
                "rest_lengths": (np.linalg.norm(neutral[0][1].offsets, axis=1) * 0.01).tolist(), "feet": th.FEET, "clips": table,
                "codec": {"name": "movy-style-1", "stored": ms, "channels": P * 3},
                "units": {"pose": "mm, body frame (x left, y up, z forward)", "root": "dx, dz mm and dyaw 1e-4 rad per frame, body frame"},
                "data": "100STYLE (Mason, Starke, Komura 2022), style " + st, "license": "CC BY 4.0 (100STYLE)"}
        g = gguf_bytes([("general.architecture", "str", "movy-style"), ("general.name", "str", f"Movy-Style-{st}"), ("general.alignment", "u32", 32),
                        ("general.license", "str", meta["license"]), ("movy-style.meta_json", "str", json.dumps(meta))],
                       [("data", np.frombuffer(blob, np.int8))])
        (out / f"{st}.gguf").write_bytes(g); total += len(g)
        frames = sum(len(p) for p, _, _ in data60)
        index.append({"style": st, "description": desc.get(st, ""), "file": f"{st}.gguf", "bytes": len(g), "seconds": round(frames / FPS, 1)})
        print(f"{st:18s} {len(g) / 1e3:6.0f} kB  {frames / FPS:5.1f} s  {len(table)} clips  30 Hz rebuild error mean {err.mean():.2f} mm, p99.9 {np.percentile(err, 99.9):.1f} mm", flush=True)
    (out / "index.json").write_text(json.dumps({"styles": index, "total_bytes": total}, indent=1))
    print(json.dumps({"styles": len(index), "MB": round(total / 1e6, 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
