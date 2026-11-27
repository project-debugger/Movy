"""CMU Graphics Lab Motion Capture walks, jogs and runs, retargeted onto the 100STYLE skeleton (training/humandata.py).

Data: the CMU Graphics Lab Motion Capture Database, http://mocap.cs.cmu.edu ("free for all uses"; it may be used in
products, but not resold as a database). This loader reads the 2010 MotionBuilder-friendly BVH conversion by
B. Hahne (cgspeed), mirrored at https://github.com/una-dinosauria/cmu-mocap (data/<subject>/<trial>.bvh, 120 fps).
CMU's recording room is long enough for a few running strides, which 100STYLE (jogs up to 1.35 m/s, rushed runs
2 m/s) does not have: these clips run at 2.5-5 m/s.

Retargeting keeps the motion and the 100STYLE body: every 100STYLE bone points the way the matching CMU bone points
(the spine chain is resampled by length, the feet keep their own pitch), with 100STYLE bone lengths; the pelvis path
is scaled by leg length; then the body is shifted so a planted foot does not slide, and the floor is put where
100STYLE's is.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dogdata import BVH, forward_kinematics, load_bvh

UNIT = 0.056444  # cgspeed BVH units -> metres ((1 / 0.45) inch)

# 100STYLE joint <- CMU joint (positions); the spine chain Chest..Chest4 is resampled along CMU's spine by length
DIRECT = {
    "LeftHip": "LeftUpLeg", "LeftKnee": "LeftLeg", "LeftAnkle": "LeftFoot", "LeftToe": "LeftToeBase", "LeftToeEnd": "LeftToeBaseEnd",
    "RightHip": "RightUpLeg", "RightKnee": "RightLeg", "RightAnkle": "RightFoot", "RightToe": "RightToeBase", "RightToeEnd": "RightToeBaseEnd",
    "Neck": "Neck1", "Head": "Head", "HeadEnd": "HeadEnd",
    "LeftCollar": "LeftShoulder", "LeftShoulder": "LeftArm", "LeftElbow": "LeftForeArm", "LeftWrist": "LeftHand", "LeftWristEnd": "LeftHandIndex1",
    "RightCollar": "RightShoulder", "RightShoulder": "RightArm", "RightElbow": "RightForeArm", "RightWrist": "RightHand", "RightWristEnd": "RightHandIndex1",
}
SPINE_CMU = ["LowerBack", "Spine", "Spine1", "Neck"]       # after the mid-hip point
FOOT_BONES = {"LeftToe": "LeftAnkle", "LeftToeEnd": "LeftToe", "RightToe": "RightAnkle", "RightToeEnd": "RightToe"}


def _along(points: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """Points [F, n, 3] of a polyline per frame -> the points at the given length fractions [k] -> [F, k, 3]."""
    seg = np.linalg.norm(np.diff(points, axis=1), axis=2)            # [F, n-1]
    cum = np.concatenate([np.zeros((len(points), 1)), np.cumsum(seg, 1)], 1)
    cum /= cum[:, -1:] + 1e-9
    out = np.zeros((len(points), len(frac), 3))
    for k, f in enumerate(frac):
        i = np.clip((cum < f).sum(1) - 1, 0, points.shape[1] - 2)
        a = cum[np.arange(len(points)), i]; b = cum[np.arange(len(points)), i + 1]
        w = ((f - a) / np.maximum(b - a, 1e-9))[:, None]
        out[:, k] = points[np.arange(len(points)), i] * (1 - w) + points[np.arange(len(points)), i + 1] * w
    return out


def level_floor(pos: np.ndarray, c: dict, fps: float = 120) -> np.ndarray:
    """CMU's floor is tilted in some sessions (planted feet rise 2-3 cm across the room): fit a plane to the planted
    balls of the feet (robustly, slope regularised when they lie on a line) and take it out of the heights."""
    pts = []
    for n in ("LeftToeBase", "RightToeBase"):
        p = pos[:, c[n]]
        v = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=1) * fps
        pts.append(p[v < 0.3])
    p = np.concatenate(pts)
    if len(p) < 20:
        return pos
    keep = np.ones(len(p), bool)
    for _ in range(4):
        A = np.stack([p[keep, 0] - p[keep, 0].mean(), p[keep, 2] - p[keep, 2].mean(), np.ones(keep.sum())], 1)
        lam = np.diag([len(A) * 0.05, len(A) * 0.05, 0.0])      # pull the slope toward level where data is thin
        a, b, k = np.linalg.solve(A.T @ A + lam, A.T @ p[keep, 1])
        r = p[:, 1] - (a * (p[:, 0] - p[keep, 0].mean()) + b * (p[:, 2] - p[keep, 2].mean()) + k)
        keep = np.abs(r) < max(0.02, 2.5 * np.std(r[keep]))
    if abs(a) > 0.06 or abs(b) > 0.06:
        return pos
    out = pos.copy()
    out[..., 1] -= a * pos[..., 0] + b * pos[..., 2]
    return out


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _rodrigues(v, axis, ang):
    """Rotate vectors v [F, 3] about unit axes [F, 3] by angles [F] or scalar."""
    c, s = np.cos(ang), np.sin(ang)
    c = np.broadcast_to(c, v.shape[:1])[:, None]; s = np.broadcast_to(s, v.shape[:1])[:, None]
    return v * c + np.cross(axis, v) * s + axis * np.sum(axis * v, -1, keepdims=True) * (1 - c)


class Retarget:
    """Maps CMU global positions / rotations onto the 100STYLE skeleton `ref` (a loaded 100STYLE BVH)."""

    def __init__(self, ref: BVH, ref_pos: np.ndarray):
        self.names, self.parents = ref.names, ref.parents
        self.ix = {n: i for i, n in enumerate(ref.names)}
        self.length = np.linalg.norm(ref.offsets, axis=1) * 0.01      # metres
        # 100STYLE's resting foot pitch (ankle -> ball, ball -> tip) and floor, from its standing frames
        st = ref_pos[::5]
        self.pitch = {}
        for c, p in FOOT_BONES.items():
            d = st[:, self.ix[c]] - st[:, self.ix[p]]
            self.pitch[c] = float(np.median(np.arctan2(d[:, 1], np.linalg.norm(d[:, [0, 2]], axis=1))))
        ix = self.ix
        self.floor_toe = float(np.percentile(np.minimum(ref_pos[:, ix["LeftToe"], 1], ref_pos[:, ix["RightToe"], 1]), 3))
        self.leg = self.length[ix["LeftKnee"]] + self.length[ix["LeftAnkle"]]
        chest = ["Chest", "Chest2", "Chest3", "Chest4", "Neck"]
        L = np.cumsum([self.length[ix[n]] for n in chest]); self.chest_frac = L / L[-1]

    def __call__(self, b: BVH, stride: int = 2) -> np.ndarray:
        """Global positions [F, 28, 3] (metres, 60 fps for 120 fps input with stride 2) on the 100STYLE skeleton."""
        pos, rot = forward_kinematics(b, scale=UNIT)
        pos, rot = pos[1:], rot[1:]                     # frame 0 of every file is the T-pose the conversion starts with
        c = {n: i for i, n in enumerate(b.names)}
        pos = level_floor(pos, c)
        pos, rot = pos[::stride], rot[::stride]
        F, ix = len(pos), self.ix
        src = {}
        mid = 0.5 * (pos[:, c["LeftUpLeg"]] + pos[:, c["RightUpLeg"]])
        src["Hips"] = mid
        for a, s in DIRECT.items():
            src[a] = pos[:, c[s]]
        spine = np.concatenate([mid[:, None], pos[:, [c[n] for n in SPINE_CMU]], pos[:, [c["Neck1"]]]], 1)
        pts = _along(spine, self.chest_frac[:4])
        for k, n in enumerate(["Chest", "Chest2", "Chest3", "Chest4"]):
            src[n] = pts[:, k]
        # CMU's leg length (hip -> ankle) vs 100STYLE's: scales the pelvis path and height
        leg = np.median(np.linalg.norm(pos[:, c["LeftLeg"]] - pos[:, c["LeftUpLeg"]], axis=1) + np.linalg.norm(pos[:, c["LeftFoot"]] - pos[:, c["LeftLeg"]], axis=1))
        k = self.leg / leg
        out = np.zeros((F, len(self.names), 3))
        out[:, 0] = mid * np.array([k, k, k])
        for j in range(1, len(self.names)):
            n, p = self.names[j], self.parents[j]
            d = _unit(src[n] - src[self.names[p]])
            if n in FOOT_BONES:
                # keep 100STYLE's own foot pitch: rotate CMU's foot direction about the foot's side axis by the
                # difference of the two skeletons' resting pitch (CMU's ball joint sits higher on the foot)
                side = _unit(np.cross(d, np.array([0.0, 1.0, 0.0])))
                d = _rodrigues(d, side, self.pitch[n] - self.cmu_pitch[n])
            elif n in getattr(self, "spine_off", {}):
                # the two skeletons place spine and neck points differently (CMU's neck and head lean 10-25 degrees
                # off 100STYLE's for the same posture): turn each segment in the body's sagittal plane by the
                # difference of their median angles, so only the motion carries over
                d = _rodrigues(d, _unit(np.cross(np.array([0.0, 1.0, 0.0]), self._fwd(src))), self.spine_off[n])
            out[:, j] = out[:, p] + d * self.length[j]
        return out

    SPINE = ["Chest", "Chest2", "Chest3", "Chest4", "Neck", "Head", "HeadEnd"]

    def _fwd(self, src):
        across = src["LeftHip"] - src["RightHip"]; across = across * np.array([1.0, 0.0, 1.0])
        return _unit(np.cross(across, np.array([0.0, 1.0, 0.0])))

    def sagittal(self, pos, names_pos=None):
        """Median forward lean (radians) of each spine / neck segment of positions [F, 28, 3] on this skeleton."""
        ix = self.ix; G = {n: pos[:, ix[n]] for n in self.names}
        f = self._fwd(G); up = np.array([0.0, 1.0, 0.0]); out = {}
        for n in self.SPINE:
            d = G[n] - G[self.names[self.parents[ix[n]]]]
            out[n] = float(np.median(np.arctan2(np.sum(d * f, 1), d @ up)))
        return out

    def calibrate_spine(self, walks, ref_pos):
        """Spine / neck angle offsets from CMU walks (retargeted without them) to 100STYLE's walking, both taken from
        frames walking at 0.9-1.9 m/s."""
        def walking(pos):
            v = np.linalg.norm(np.diff(pos[:, 0, [0, 2]], axis=0, prepend=pos[:1, 0, [0, 2]]), axis=1) * 60
            v = np.convolve(v, np.ones(15) / 15, mode="same")
            return pos[(v > 0.9) & (v < 1.9)]
        self.spine_off = {}
        cmu = self.sagittal(np.concatenate([walking(self(b)) for b in walks]))
        ref = self.sagittal(walking(ref_pos))
        self.spine_off = {n: ref[n] - cmu[n] for n in self.SPINE}
        return self.spine_off

    def calibrate(self, clips):
        """CMU's resting foot pitch, from the flat-footed frames of the given BVHs (walks)."""
        acc = {n: [] for n in FOOT_BONES}
        for b in clips:
            pos, _ = forward_kinematics(b, scale=UNIT)
            pos = pos[1:]
            c = {n: i for i, n in enumerate(b.names)}
            pos = level_floor(pos, c)
            for side in ("Left", "Right"):
                a, t, e = pos[:, c[side + "Foot"]], pos[:, c[side + "ToeBase"]], pos[:, c[side + "ToeBaseEnd"]]
                v = np.linalg.norm(np.diff(t, axis=0, prepend=t[:1]), axis=1) * 120
                flat = (v < 0.1) & (t[:, 1] < np.percentile(t[:, 1], 10) + 0.02)
                for name, d in ((side + "Toe", t - a), (side + "ToeEnd", e - t)):
                    d = d[flat]
                    acc[name] += list(np.arctan2(d[:, 1], np.linalg.norm(d[:, [0, 2]], axis=1)))
        self.cmu_pitch = {n: float(np.median(v)) for n, v in acc.items()}
        return self.cmu_pitch


def contacts_of(pos: np.ndarray, ix: dict, names=("LeftAnkle", "LeftToe", "RightAnkle", "RightToe"), fps=60):
    out = []
    for n in names:
        h = pos[:, ix[n], 1]
        v = np.linalg.norm(np.diff(pos[:, ix[n]], axis=0, prepend=pos[:1, ix[n]]), axis=1) * fps
        out.append((h < np.percentile(h, 3) + 0.035) & (v < 0.55))
    return np.stack(out, 1)


def unslide(pos: np.ndarray, ix: dict, floor_toe: float, fps=60) -> np.ndarray:
    """Shift the whole body each frame so planted feet stay put (the leg-length scaling of the pelvis path is not
    exact for a different body), and put the floor where 100STYLE's is."""
    pos = pos.copy()
    feet = ["LeftAnkle", "LeftToe", "RightAnkle", "RightToe"]
    # floor: lowest toes
    toe = np.minimum(pos[:, ix["LeftToe"], 1], pos[:, ix["RightToe"], 1])
    pos[..., 1] += floor_toe - np.percentile(toe, 3)
    con = contacts_of(pos, ix)
    # planted-foot velocity, weighted by how firmly each point is planted
    vel = np.diff(pos[:, [ix[n] for n in feet]], axis=0) * fps                     # [F-1, 4, 3]
    w = (con[1:] & con[:-1]).astype(np.float64)
    corr = np.zeros((len(pos), 3))
    for t in range(1, len(pos)):
        s = w[t - 1].sum()
        dv = -(vel[t - 1, :, [0, 2]].T * w[t - 1][:, None]).sum(0) / s if s > 0 else np.zeros(2)
        corr[t, [0, 2]] = corr[t - 1, [0, 2]] + dv / fps
    pos[..., 0] += corr[:, None, 0]; pos[..., 2] += corr[:, None, 2]
    return pos


def _gauss(x, sigma):
    r = int(3 * sigma); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def loop_run(pos: np.ndarray, ix: dict, seconds: float = 8.0, fps: int = 60):
    """A long run from a short one. CMU's room holds two or three running strides, too few for a network to learn to
    keep running on its own (seeded with a recorded run it held speed for half a second, then fell back to a jog): find
    one gait cycle in the steady part of the clip whose last frame matches its first (pose and joint velocities in the
    body's frame) and repeat it in place, each copy shifted on by the cycle's stride, easing out the small mismatch
    over the first frames of each copy. The recording's own start and stop stay around it, so the network also sees
    a start lead into a long run. None if the clip has no clean steady cycle."""
    F = len(pos)
    hip = _gauss(pos[:, ix["Hips"], [0, 2]], 4)
    across = (pos[:, ix["LeftHip"]] - pos[:, ix["RightHip"]]) + (pos[:, ix["LeftShoulder"]] - pos[:, ix["RightShoulder"]])
    yaw = np.arctan2(_gauss(across[:, [2]], 10)[:, 0], _gauss(across[:, [0]], 10)[:, 0])
    v = np.linalg.norm(np.gradient(hip, axis=0), axis=1) * fps
    top = np.percentile(v, 75)
    steady = (np.abs(v - top) < 0.15 * top) & (v > 2.0)
    best = None                                   # longest steady stretch
    i = 0
    while i < F:
        if steady[i]:
            j = i
            while j < F and steady[j]:
                j += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    if best is None or best[1] - best[0] < 30:
        return None
    a, b = best
    c, s_ = np.cos(yaw), np.sin(yaw)
    rel = pos - np.concatenate([hip[:, None, :1], np.zeros((F, 1, 1)), hip[:, None, 1:]], 2)
    feat = np.stack([c[:, None] * rel[..., 0] + s_[:, None] * rel[..., 2], rel[..., 1], -s_[:, None] * rel[..., 0] + c[:, None] * rel[..., 2]], -1)  # body frame
    vel = np.gradient(feat, axis=0) * fps
    cand = None
    for i in range(a, b):
        for j in range(i + 28, min(b, i + 62)):
            d = np.mean(np.linalg.norm(feat[i] - feat[j], axis=-1)) + 0.03 * np.mean(np.linalg.norm(vel[i] - vel[j], axis=-1))
            if cand is None or d < cand[0]:
                cand = (d, i, j)
    if cand is None or cand[0] > 0.05 or abs(np.angle(np.exp(1j * (yaw[cand[2]] - yaw[cand[1]])))) > 0.12:
        return None
    _, i, j = cand
    # the recording up to the cycle (its start: from standing or walking), copies of the cycle, then the rest of the
    # recording (its stop), each part shifted on by the strides inserted before it
    L, n = j - i, max(1, int(np.ceil(seconds * fps / (j - i))))
    stride = np.array([(hip[j] - hip[i])[0], 0.0, (hip[j] - hip[i])[1]])
    out = [pos[:i]]
    for k in range(n):
        cyc = pos[i:j] + stride * k
        if k:
            d = (pos[j] + stride * (k - 1)) - cyc[0]            # where the last copy would have gone on, vs this copy
            cyc = cyc + d[None] * np.clip(1 - np.arange(L) / 10, 0, 1)[:, None, None]
        out.append(cyc)
    out.append(pos[j:] + stride * (n - 1))
    return np.concatenate(out)


def load_cmu(folder: str | Path, select: str | Path, ref: BVH, ref_pos: np.ndarray, min_frames: int = 45, loops: float = 0.0, rt=None):
    """[(clip name, BVH (for names), global positions [F, 28, 3])] retargeted to the 100STYLE skeleton.
    `select`: a TSV of <path relative to folder>\t<walk|run>\t<description>. loops: also add each run's steady gait
    cycle chained into a run of this many seconds (loop_run), named ...loop_run.bvh."""
    root = Path(folder)
    rows = [l.split("\t") for l in Path(select).read_text().splitlines() if l.strip()]
    calibrated = rt is not None   # an already calibrated Retarget (e.g. from the walks) for clips with no walks of their own
    rt = rt or Retarget(ref, ref_pos)
    bvhs = [(r[0], r[1], load_bvh(root / r[0])) for r in rows if (root / r[0]).exists()]
    if not calibrated:
        rt.calibrate([b for _, g, b in bvhs if g == "walk"][:40])
        rt.calibrate_spine([b for _, g, b in bvhs if g == "walk"], ref_pos)
    clips, dropped = [], []
    for path, gait, b in bvhs:
        if len(b.frames) // 2 < min_frames:
            dropped.append((path, "short")); continue
        pos = unslide(rt(b), rt.ix, rt.floor_toe)
        # a few conversions are broken (pelvis far off the floor, feet never down): skip them
        con = contacts_of(pos, rt.ix)
        hip, flight = np.median(pos[:, 0, 1]), float((~con.any(1)).mean())
        lo, hi, fl = {"walk": (0.8, 1.02, 0.15), "jump": (0.6, 1.1, 1.0), "crouch": (0.45, 1.02, 0.3)}.get(gait, (0.8, 1.02, 0.7))
        if not lo < hip < hi or flight > fl:
            dropped.append((path, f"hip {hip:.2f} m, flight {flight:.2f}")); continue
        clips.append((f"CMU_{Path(path).stem}_{gait}.bvh", ref, pos))
    rt.dropped = dropped
    if loops:
        for name, _, pos in list(clips):
            if name.endswith("_run.bvh"):
                lp = loop_run(pos, rt.ix, loops)
                # seams that still jerk (they repeat every cycle, so they show in the 99th percentile of the frames'
                # largest joint acceleration: over 600 m/s^2, where footfalls reach 300-400) are not used
                if lp is not None and np.percentile(np.linalg.norm(np.diff(lp, 2, axis=0), axis=2).max(1), 99) * 3600 < 600:
                    clips.append((name.replace("_run.bvh", "loop_run.bvh"), ref, lp))
    return clips, rt
