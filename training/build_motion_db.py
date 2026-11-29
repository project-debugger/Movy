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
  - jumps (CMU 16: standing, high and forward jumps; 127: running jumps), tagged 'jump', and 100STYLE BentKnees
    (standing and walking forwards, backwards, sideways and turning on bent knees, the torso upright: a game's crouch;
    its Crouched style hunched over with the hands at the knees), tagged 'crouch': the runtime plays them on the
    player's jump / while crouch is held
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
    + [(f"CMU_104_{i:02d}_run.bvh", 0, None) for i in (6, 8, 9, 10, 53, 54, 56, 57)]  # (noisy feet: filtered harder below)
    + [("Neutral_ID.bvh", 0, 1500), ("Neutral_SW.bvh", 0, 900)]
    # faster strafing and backing up: 100STYLE's side-stepping run (to ~1.7 m/s), backward walk and backward jog
    + [("Neutral_SR.bvh", 0, None), ("Neutral_BW.bvh", 0, 1800), ("Neutral_BR.bvh", 0, 2400)]
    + [("BentKnees_ID.bvh", 0, None), ("BentKnees_FW.bvh", 0, 1800), ("BentKnees_TR1.bvh", 0, 2400), ("BentKnees_BW.bvh", 0, 1200),
       ("BentKnees_SW.bvh", 0, 1200)]
)


def median5(x: np.ndarray) -> np.ndarray:
    """Running median of 5 frames along axis 0 (edges repeated)."""
    p = np.concatenate([x[:1], x[:1], x, x[-1:], x[-1:]])
    return np.median(np.stack([p[i:i + len(x)] for i in range(5)]), axis=0)


def gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 (edges repeated)."""
    r = int(np.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    p = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return sum(k[i] * p[i:i + len(x)] for i in range(2 * r + 1))


def clean_directions(L: np.ndarray, ix: dict, name: str) -> np.ndarray:
    """Marker noise out of body-frame positions [F, P, 3]: each segment's direction (feet, arms, hands, head) loses
    one-frame spikes and bursts, bone lengths and the ankles (so steps and contacts) untouched."""
    F = len(L)
    # feet: the recordings' foot markers jitter (375 frames where the ankle-to-toe direction jumps over 8 degrees for
    # a frame and back, up to 27): on the character the foot snapped. The direction of each foot (ankle -> toe, toe ->
    # toe tip) loses its one-frame spikes (median of 5 frames) and is lightly smoothed (Gaussian, 1.2 frames), each
    # bone keeping its length; ankles, and so steps and contacts, untouched
    L = L.copy()
    # (and the same for the arms, hands and head: their markers glitch too - a hand flipping 100 degrees for a frame
    # in a sprint - each segment's direction cleaned in turn from the body outward)
    segs = [("Neck", "Head", ["Head", "HeadEnd"]), ("Head", "HeadEnd", ["HeadEnd"])]
    for side in ("Left", "Right"):
        segs += [(f"{side}Ankle", f"{side}Toe", [f"{side}Toe", f"{side}ToeEnd"]), (f"{side}Toe", f"{side}ToeEnd", [f"{side}ToeEnd"]),
                 (f"{side}Shoulder", f"{side}Elbow", [f"{side}Elbow", f"{side}Wrist", f"{side}WristEnd"]),
                 (f"{side}Elbow", f"{side}Wrist", [f"{side}Wrist", f"{side}WristEnd"]), (f"{side}Wrist", f"{side}WristEnd", [f"{side}WristEnd"])]
    for a_, b_, rest in segs:
        if True:
            v = L[:, ix[b_]] - L[:, ix[a_]]; ln = np.linalg.norm(v, axis=1, keepdims=True)
            u = v / np.maximum(ln, 1e-6)
            # (CMU subject 104's foot markers jitter throughout, spikes of 9-28 degrees several frames long: twice)
            for _ in range(2 if "_104_" in name else 1): u = median5(u)
            u = gauss(u, 4.0 if "_104_" in name else 1.2)
            # what still jumps over 10 degrees from its neighbours' midpoint (bursts of bad marker data a few frames
            # long) is rebuilt by blending across from 4 frames before to 4 after
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
            for _ in range(3):
                mid = u[:-2] + u[2:]; mid /= np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1e-6)
                bad = np.where(np.degrees(np.arccos(np.clip(np.sum(u[1:-1] * mid, 1), -1, 1))) > 10)[0] + 1
                if not len(bad): break
                for f in bad:
                    a0, a1 = max(0, f - 4), min(F - 1, f + 4)
                    for g in range(a0 + 1, a1): w = (g - a0) / (a1 - a0); u[g] = u[a0] * (1 - w) + u[a1] * w
                    u[a0 + 1:a1] /= np.maximum(np.linalg.norm(u[a0 + 1:a1], axis=1, keepdims=True), 1e-6)
            shift = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6) * ln - v
            for j in rest: L[:, ix[j]] += shift
    return L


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
    clips = load_styles(a.data, ["Neutral"], ["FW", "BW", "SW", "ID", "TR1", "TR2", "TR3", "SR", "BR"])
    names = clips[0][1].names; ix = {n: i for i, n in enumerate(names)}; P = len(names)
    calib = [c for c in clips if not c[0].endswith(('_SR.bvh', '_BR.bvh'))]  # (the CMU retarget's calibration as before)
    cmu, rt = load_cmu(a.cmu, a.cmu_select, clips[0][1], np.concatenate([c[2] for c in calib]), loops=8.0)
    acts, _ = load_cmu(a.cmu, a.actions, clips[0][1], None, rt=rt)
    crouch = load_styles(a.data, ["BentKnees"], ["FW", "BW", "SW", "ID", "TR1"])
    pool = {c[0]: c[2] for c in clips + crouch + cmu + acts}
    selection = list(SELECTION) + [(c[0], 0, None) for c in acts]
    sgn = th.facing_sign(calib + cmu, ix)  # (from the locomotion: jumps and crouches would only blur it)
    # relaxed shoulders: 100STYLE's walking collarbone elevation (body frame), the reference CMU's are brought down to
    elev = lambda L, sd: np.degrees(np.arctan2(L[:, ix[f"{sd}Shoulder"], 1] - L[:, ix[f"{sd}Collar"], 1],
                                               np.abs(L[:, ix[f"{sd}Shoulder"], 0] - L[:, ix[f"{sd}Collar"], 0])))
    def body(pos):
        r, yaw, _ = th.clip_features(pos, ix, sgn)
        return to_root(yaw[:, None], pos - np.stack([r[:, 0], np.zeros(len(r)), r[:, 1]], 1)[:, None, :])
    fw = body([c for c in clips if c[0] == "Neutral_FW.bvh"][0][2])
    ref_elev = {sd: float(np.mean(elev(fw, sd))) for sd in ("Left", "Right")}
    print("100STYLE walking collarbone elevation", {k: round(v, 1) for k, v in ref_elev.items()}, flush=True)
    # upright upper body: forward lean (deg from vertical, body frame) of the upper back (Chest3 -> Neck) and the neck
    # (Neck -> Head) in 100STYLE's neutral walk, the reference CMU's are straightened to
    parents = clips[0][1].parents
    def below(j):  # j and every joint hanging from it
        out, grow = {j}, True
        while grow:
            grow = False
            for k, pk in enumerate(parents):
                if pk in out and k not in out: out.add(k); grow = True
        return sorted(out)
    pitch = lambda L, a, b: np.degrees(np.arctan2(L[:, ix[b], 2] - L[:, ix[a], 2], L[:, ix[b], 1] - L[:, ix[a], 1]))
    SPINE_SEGS = (("Hips", "Chest"), ("Chest", "Chest2"), ("Chest2", "Chest3"), ("Chest3", "Chest4"), ("Chest4", "Neck"), ("Neck", "Head"))
    idl = body([c for c in clips if c[0] == "Neutral_ID.bvh"][0][2])
    ref_stand = {seg: float(np.mean(pitch(idl, *seg))) for seg in SPINE_SEGS}
    print("100STYLE standing spine (deg forward per segment)", [round(v, 1) for v in ref_stand.values()], flush=True)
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
        tag = "jump" if name.endswith("_jump.bvh") else "crouch" if name.startswith("BentKnees_") else "loco"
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
                # CMU's collarbones ride ~25 degrees higher than 100STYLE's (where its shoulder markers sat): a
                # constant shrug, "like he's cold". The shoulder turns down about the collar to 100STYLE's mean
                # elevation, and the arm below it moves with it (its swing untouched)
                c, sh = ix[f"{side}Collar"], ix[f"{side}Shoulder"]
                d = np.radians(np.mean(elev(L, side)) - ref_elev[side])
                v = L[:, sh] - L[:, c]; out = np.abs(v[:, 0])
                nv = v.copy(); nv[:, 0] = np.sign(v[:, 0]) * (out * np.cos(d) + v[:, 1] * np.sin(d)); nv[:, 1] = -out * np.sin(d) + v[:, 1] * np.cos(d)
                shift = nv - v
                for j in ("Shoulder", "Elbow", "Wrist", "WristEnd"):
                    L[:, ix[f"{side}{j}"]] += shift
            # spine: CMU's walkers tip every spine segment ~4 degrees further forward than 100STYLE's (and even those
            # tip the pelvis ~5 degrees from standing): on the character a straight stand, a curved, forward-tipped
            # walk. Real people keep their standing spine walking, leaning ~2 degrees; running, ~7 from the ankles with
            # a straight back. Each segment (hips -> lower spine ... neck -> head) turns back by its mean excess over
            # the standing shape plus that lean, judged on the clip's walking (or else running) frames, everything above
            # it turning with it: a constant per clip, the recorded movement kept
            sp_ = np.linalg.norm(np.diff(r, axis=0, append=r[-1:]), axis=1) * FPS
            for lo_, hi_, lean_ in ((0.8, 1.9, 2.0), (2.2, 9.0, 7.0)):
                m_ = (sp_ > lo_) & (sp_ < hi_)
                if m_.sum() >= 60: break
            else:
                m_ = None
            if m_ is not None:
                for a_, b_ in SPINE_SEGS:
                    d = np.radians(np.mean(pitch(L, a_, b_)[m_]) - (ref_stand[(a_, b_)] + lean_))
                    idx = below(ix[b_]) if a_ != "Hips" else below(ix["Chest"])
                    o = L[:, ix[a_]][:, None, :]
                    v = L[:, idx] - o; y, z = v[..., 1].copy(), v[..., 2].copy()
                    v[..., 1] = y * np.cos(d) + z * np.sin(d); v[..., 2] = z * np.cos(d) - y * np.sin(d)
                    L[:, idx] = o + v
            # hip sway: CMU's pelvises tilt side to side ~3x as much as 100STYLE's neutral walker (roll s.d. 5-7 vs 1.6
            # degrees): a swaggering, hip-swinging strut. The tilt about the clip's mean is halved (the hip joints turn
            # about their midpoint in the body's frontal plane; the legs follow them)
            lh, rh = ix["LeftHip"], ix["RightHip"]
            mid = (L[:, lh] + L[:, rh]) / 2; v = L[:, lh] - mid
            th_ = np.arctan2(v[:, 1], v[:, 0]); d = -0.5 * (th_ - np.mean(th_))
            c_, s_ = np.cos(d), np.sin(d)
            for j, sg in ((lh, 1), (rh, -1)):
                w = sg * v; L[:, j, 0] = mid[:, 0] + c_ * w[:, 0] - s_ * w[:, 1]; L[:, j, 1] = mid[:, 1] + s_ * w[:, 0] + c_ * w[:, 1]
        L = clean_directions(L, ix, name)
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
