#!/usr/bin/env python3
"""Train Movy's human locomotion network on 100STYLE motion capture (CC BY 4.0).

The same mode-adaptive design as the animal network (train_mann.py: a gating network blends K expert MLPs per frame),
with a biped's features. It is autoregressive: from the current pose (28 joints: positions and velocities in the body's
frame) and a 2 s path (1 s of history, 1 s ahead from the player's input) it predicts the next frame, the root motion,
its own next 1 s of path and four foot contacts (heel and ball of each foot). Facing and travel direction are separate
in the path, so the character can walk forward, sideways (strafe) and backwards with the same network.

    python3 training/train_human.py --data <folder with 100STYLE> --out out/ --hidden 128 --quant int8
    python3 training/parity.py out/ out/parity.json humannet && python3 training/to_gguf.py out/ models/Movy-Humans.gguf humannet
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmudata import load_cmu  # noqa: E402
from humandata import NEUTRAL, load_styles  # noqa: E402
from train_mann import MANN, gaussian, qat, quantize, rot_inv, to_root, val_loss  # noqa: E402

FPS = 60
OFFS = list(range(-60, 61, 10))           # 13 path samples, +-1 s
FUT = [o for o in OFFS if o > 0]
# labels per path sample: "run" (0 walk / stand, 1 run: the recordings overlap in speed) and one "style:<name>" per
# style after the first (1 while that style was recorded), so the network never averages two manners of moving
# (a neutral jog's bent arms with a rushed run's stride looked stiff). Set in main() from --styles.
LABELS = ["run"]
TS = 6 + len(LABELS)                      # per path sample: position 2, facing 2, velocity 2, labels
FEET = ["LeftAnkle", "LeftToe", "RightAnkle", "RightToe"]   # contacts: heel and ball of each foot


def clip_features(pos: np.ndarray, ix: dict, fwd_sign: float):
    """Root (ground position, facing yaw) and foot contacts for one clip of global positions [F, P, 3]."""
    F = len(pos)
    across = (pos[:, ix["LeftHip"]] - pos[:, ix["RightHip"]]) + (pos[:, ix["LeftShoulder"]] - pos[:, ix["RightShoulder"]])
    across[:, 1] = 0
    fwd = fwd_sign * np.cross(np.array([0.0, 1.0, 0.0]), across)
    fwd = gaussian(fwd[:, [0, 2]], 10)    # the pelvis swings +-5 deg every step: facing is its slow part
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    yaw = np.arctan2(fwd[:, 0], fwd[:, 1])
    root = gaussian(pos[:, ix["Hips"]][:, [0, 2]], 4)
    contacts = []
    for n in FEET:
        h = pos[:, ix[n], 1]
        v = np.linalg.norm(np.diff(pos[:, ix[n]], axis=0, prepend=pos[:1, ix[n]]), axis=1) * FPS
        rest = np.percentile(h, 3)
        contacts.append((h < rest + 0.035) & (v < 0.55))
    contacts = np.stack(contacts, 1).astype(np.float64)
    return root, yaw, contacts


def run_label(name: str, contacts: np.ndarray) -> np.ndarray:
    """1 while running. Walk / run recordings are labelled by kind; transitions (TR*) by duty factor: running feet
    touch down heel-first less than ~30% of the time (walks 36-49%, runs 21-27% in 100STYLE Neutral and Rushed)."""
    kind = name.rsplit("_", 1)[1].split(".")[0]
    F = len(contacts)
    if kind in ("FR", "BR", "SR"):
        lab = np.ones(F)
    elif kind in ("FW", "BW", "SW", "ID", "walk"):          # (CMU "run" clips start / stop walking: by duty factor)
        lab = np.zeros(F)
    else:
        heel = gaussian(contacts[:, [0, 2]].mean(1), 20)
        lab = (heel < 0.3).astype(np.float64)
    return np.clip(gaussian(lab[:, None], 8)[:, 0], 0, 1)


def build(clips, ix, swap, mirror: bool, sgn: float):
    """Training rows, consecutive frames of each (recording, mirrored) block in order; keep: the block of each row."""
    X, Y, G, keep = [], [], [], []
    blk = 0
    names = clips[0][1].names
    foot_ix = [names.index(p) for p in FEET]
    for cname, _, pos in clips:
        for m in ([False, True] if mirror else [False]):
            P = pos.copy()
            if m:
                P = P[:, swap] * np.array([-1.0, 1.0, 1.0])
            root, yaw, contacts = clip_features(P, ix, sgn)
            style = cname.split("_")[0]
            labels = np.concatenate([run_label(cname, contacts)[:, None]] + [np.full((len(contacts), 1), 1.0 if style == l[6:] else 0.0) for l in LABELS[1:]], 1)
            F = len(P)
            if F < 60:
                continue
            t = np.arange(1, F - 1)
            rvel = np.gradient(root, axis=0) * FPS
            fwd = np.stack([np.sin(yaw), np.cos(yaw)], 1)
            y0 = yaw[t][:, None]
            # the path past either end of a recording carries on at the speed it had there (CMU's room is a few
            # strides long: its runners enter and leave running, clamping would read as starting and stopping)
            E = OFFS[-1]
            v0, v1 = rvel[:8].mean(0), rvel[-8:].mean(0)
            ramp = np.arange(1, E + 1)[:, None] / FPS
            rootE = np.concatenate([root[0] - v0 * ramp[::-1], root, root[-1] + v1 * ramp])
            rvelE = np.concatenate([np.repeat(v0[None], E, 0), rvel, np.repeat(v1[None], E, 0)])
            fwdE = np.concatenate([np.repeat(fwd[:1], E, 0), fwd, np.repeat(fwd[-1:], E, 0)])
            labE = np.concatenate([np.repeat(labels[:1], E, 0), labels, np.repeat(labels[-1:], E, 0)])

            def traj(tt, yy, offs, with_labels=True):
                cols = []
                for o in offs:
                    k = tt + o + E; k0 = tt + E
                    cols += [rot_inv(yy, (rootE[k] - rootE[k0])[:, None, :])[:, 0], rot_inv(yy, fwdE[k][:, None, :])[:, 0], rot_inv(yy, rvelE[k][:, None, :])[:, 0]]
                    if with_labels:
                        cols.append(labE[k])
                return np.concatenate(cols, 1)
            r3 = lambda tt: np.stack([root[tt][:, 0], np.zeros(len(tt)), root[tt][:, 1]], 1)[:, None, :]
            tr = traj(t, y0, OFFS)
            lp = to_root(y0, P[t] - r3(t)); lv = to_root(y0, (P[t] - P[t - 1]) * FPS)
            x = np.concatenate([tr, lp.reshape(len(t), -1), lv.reshape(len(t), -1)], 1)
            t1 = t + 1; y1 = yaw[t1][:, None]
            lp1 = to_root(y1, P[t1] - r3(t1)); lv1 = to_root(y1, (P[t1] - P[t]) * FPS)
            dr = rot_inv(y0, (root[t1] - root[t])[:, None, :])[:, 0] * FPS
            dyaw = np.arctan2(np.sin(yaw[t1] - yaw[t]), np.cos(yaw[t1] - yaw[t]))[:, None] * FPS
            fut = traj(t1, y1, FUT, with_labels=False)
            y = np.concatenate([lp1.reshape(len(t), -1), lv1.reshape(len(t), -1), dr, dyaw, fut, contacts[t1]], 1)
            i30, i60 = OFFS.index(30) * TS, OFFS.index(60) * TS
            g = np.concatenate([lv[:, foot_ix].reshape(len(t), -1), rot_inv(y0, rvel[t][:, None, :])[:, 0],
                                tr[:, i30 + 4:i30 + 6], tr[:, i60 + 4:i60 + 6], tr[:, i30 + 2:i30 + 4], tr[:, i60 + 2:i60 + 4],
                                labels[t], labE[t + 30 + E]], 1)
            X.append(x); Y.append(y); G.append(g); keep += [f"{cname}{'~m' if m else ''}#{blk}"] * len(t); blk += 1
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32), np.concatenate(G).astype(np.float32), np.array(keep)


def facing_sign(clips, ix) -> float:
    """+1 if cross(up, left - right) points the way the toes do, else -1."""
    p = np.concatenate([c[2][::10] for c in clips])
    a = (p[:, ix["LeftHip"]] - p[:, ix["RightHip"]]); a[:, 1] = 0
    toe = (p[:, ix["LeftToe"]] - p[:, ix["LeftAnkle"]]) + (p[:, ix["RightToe"]] - p[:, ix["RightAnkle"]]); toe[:, 1] = 0
    return 1.0 if np.mean(np.sum(np.cross([0.0, 1.0, 0.0], a) * toe, axis=1)) > 0 else -1.0


def standing_pose(X: np.ndarray, P: int, hips: int) -> list:
    """The most typical still, standing frame (root-frame joint positions) to start the character from."""
    off = len(OFFS) * TS
    pos = X[:, off:off + P * 3].reshape(-1, P, 3); vel = X[:, off + P * 3:].reshape(-1, P, 3)
    sp = np.linalg.norm(X[:, OFFS.index(0) * TS + 4:OFFS.index(0) * TS + 6], axis=1)
    cand = np.where((sp < 0.02) & (np.abs(vel).max(axis=(1, 2)) < 0.12))[0]
    if not len(cand):
        return pos.mean(0).ravel().tolist()
    med = np.median(pos[cand], axis=0)
    best = cand[np.argmin(np.linalg.norm((pos[cand] - med).reshape(len(cand), -1), axis=1))]
    return [round(float(v), 5) for v in pos[best].ravel()]


def gait_speeds(clips, ix) -> dict:
    """Median ground speed (m/s) of each kind of recording: the speeds the network knows (CMU walk / run: the median
    clip's top speed, as its clips start and stop)."""
    out = {}
    for name, _, pos in clips:
        kind = name.rsplit("_", 1)[1].split(".")[0]
        if kind not in ("FW", "FR", "BW", "BR", "SW", "SR", "walk", "run"):
            continue
        v = np.linalg.norm(np.diff(gaussian(pos[:, ix["Hips"]][:, [0, 2]], 8), axis=0), axis=1) * FPS
        if kind in ("walk", "run"):
            out.setdefault("CMU_" + kind, []).append(np.percentile(v, 90)); continue
        out.setdefault(kind, []).append(np.median(v[v > 0.2]) if np.any(v > 0.2) else 0)
    return {k: round(float(np.median(v)), 3) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding 100STYLE (with Frame_Cuts.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--styles", default=",".join(NEUTRAL))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--quant", choices=["none", "int8"], default="int8")
    ap.add_argument("--style-labels", type=int, default=1, help="1: a style:<name> label per style after the first (the runtime picks the manner of moving)")
    ap.add_argument("--qat-epochs", type=int, default=2)
    ap.add_argument("--cmu", default="", help="folder of the CMU BVH conversion (data/<subject>/<trial>.bvh); adds its walks and runs")
    ap.add_argument("--cmu-select", default=str(Path(__file__).resolve().parent / "cmu_locomotion.tsv"))
    ap.add_argument("--run-repeat", type=int, default=3, help="CMU running clips count this many times (there are few)")
    ap.add_argument("--rollout", type=int, default=0, help="steps of autoregressive fine-tuning: the network is fed its own predicted pose")
    ap.add_argument("--rollout-epochs", type=int, default=10)
    ap.add_argument("--rollout-detach", type=int, default=0, help="truncate back-propagation through the rollout every this many steps (0: never)")
    ap.add_argument("--kinds", default="", help="100STYLE recordings to use (default all: FW,FR,BW,BR,SW,SR,ID,TR1,TR2,TR3); with --cmu, "
                    "leaving out FR,BR,SR keeps 100STYLE's slow jogs (1.3 m/s) from sharing the run label with CMU's runs")
    ap.add_argument("--loops", type=float, default=0.0, help="seconds: add each CMU run's steady gait cycle chained into a run this long")
    ap.add_argument("--init", default="", help="start from an exported network (folder with humannet.bin / .json; same data and settings)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0); np.random.seed(0)
    global LABELS, TS
    styles = a.styles.split(",")
    LABELS = ["run"] + ([f"style:{st}" for st in styles[1:]] if a.style_labels else []); TS = 6 + len(LABELS)
    t0 = time.time()
    clips = load_styles(a.data, a.styles.split(","), *([a.kinds.split(",")] if a.kinds else []))
    names = clips[0][1].names; ix = {n: i for i, n in enumerate(names)}; P = len(names)
    val_names = {c[0] for c in clips[3::9]}                     # every 9th recording held out
    if a.cmu:
        cmu, rt = load_cmu(a.cmu, a.cmu_select, clips[0][1], np.concatenate([c[2] for c in clips]), loops=a.loops)
        print(f"CMU: {len(cmu)} clips, {sum(len(c[2]) for c in cmu) / 3600:.1f} min ({len(rt.dropped)} skipped: {rt.dropped})", flush=True)
        val_names |= {c[0] for c in [c for c in cmu if "loop" not in c[0]][4::9]}
        val_names |= {c[0].replace("_run.bvh", "loop_run.bvh") for c in cmu if c[0] in val_names}  # a held-out run's loop too
        clips = clips + cmu
    swap = [names.index(n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")) for n in names]
    sgn = facing_sign(clips, ix)
    train = [c for c in clips if c[0] not in val_names]; val = [c for c in clips if c[0] in val_names]
    train += [c for c in train if c[0].startswith("CMU_") and c[0].endswith("_run.bvh") and "loop" not in c[0]] * (a.run_repeat - 1)
    X, Y, G, keep = build(train, ix, swap, True, sgn)
    Xv, Yv, Gv, keepv = build(val, ix, swap, False, sgn)
    print(f"data: {len(clips)} recordings, {len(X)} train / {len(Xv)} val samples, x {X.shape[1]}, y {Y.shape[1]}, g {G.shape[1]} ({time.time() - t0:.0f} s)", flush=True)
    ci = Y[:, -4:]; print("contact ratio heel/ball L R:", ci.mean(0).round(3).tolist(), flush=True)
    stats = {}
    for k, A in (("x", X), ("y", Y), ("g", G)):
        mu, sd = A.mean(0), A.std(0)
        sd = np.maximum(sd, 1e-2 * max(1e-6, sd.max()) if k != "g" else 1e-3); sd = np.maximum(sd, 1e-4)
        stats[k] = (mu, sd)
    nz = lambda A, k: (A - stats[k][0]) / stats[k][1]
    Xn, Yn, Gn = map(torch.from_numpy, (nz(X, "x"), nz(Y, "y"), nz(G, "g")))
    Xvn, Yvn, Gvn = map(torch.from_numpy, (nz(Xv, "x"), nz(Yv, "y"), nz(Gv, "g")))
    model = MANN(G.shape[1], X.shape[1], Y.shape[1], K=a.experts, H=a.hidden)
    if a.init:
        T0 = load_exported(Path(a.init))
        model.load_state_dict({k: torch.from_numpy(T0[k]) for k in model.state_dict()})
        for k in ("x", "y", "g"):
            stats[k] = (T0[f"{k}_mean"], T0[f"{k}_std"])
        Xn, Yn, Gn = map(torch.from_numpy, (nz(X, "x"), nz(Y, "y"), nz(G, "g")))
        Xvn, Yvn, Gvn = map(torch.from_numpy, (nz(Xv, "x"), nz(Yv, "y"), nz(Gv, "g")))
        print(f"init from {a.init}: val {val_loss(model, Xvn, Yvn, Gvn):.4f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(Xn); spe = math.ceil(n / a.batch); pose0 = len(OFFS) * TS
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * spe, pct_start=0.08) if a.epochs > 0 else None
    hist = []
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n); tl = 0.0; te = time.time()
        for s in range(spe):
            b = perm[s * a.batch:(s + 1) * a.batch]; xb = Xn[b]
            if a.noise > 0:
                xb = xb.clone(); xb[:, pose0:] += a.noise * torch.randn_like(xb[:, pose0:])
            loss = nn.functional.mse_loss(model(Gn[b], xb), Yn[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
        vl = val_loss(model, Xvn, Yvn, Gvn)
        hist.append({"epoch": ep + 1, "train": tl / n, "val": vl, "seconds": time.time() - te})
        print(f"epoch {ep + 1}/{a.epochs} train {tl / n:.4f} val {vl:.4f} ({time.time() - te:.0f} s, total {(time.time() - t0) / 60:.1f} min)", flush=True)
        if time.time() - t0 > a.minutes * 60:
            print("time budget reached", flush=True); break
    Path(a.out).mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), Path(a.out) / "float.pt")
    if a.rollout > 1:
        foot_ix = [names.index(p) for p in FEET]
        rollout(model, a, (Xn, Yn, Gn, keep), (Xvn, Yvn, Gvn, keepv), stats, P, pose0, foot_ix, hist, t0)
    if a.quant == "int8":
        qat(model, a, Xn, Yn, Gn, Xvn, Yvn, Gvn, hist, t0, pose0)
    b0 = clips[0][1]
    # the start pose (and the posture a character rig takes as standing) from 100STYLE's standing only: CMU's standing
    # frames carry its own spine and neck placement (leaning back 18-28 degrees on this skeleton)
    own = np.array([not k.startswith("CMU_") for k in keep])
    export(model, stats, names, b0, a, hist, len(X), len(Xv), sorted(val_names), standing_pose(X[own] if own.any() else X, P, ix["Hips"]), gait_speeds(clips, ix))
    return 0


def load_exported(folder: Path) -> dict:
    """Float tensors of an exported network (int8 expert weights dequantised)."""
    meta = json.loads((folder / "humannet.json").read_text()); raw = (folder / "humannet.bin").read_bytes()
    T = {t["name"]: np.frombuffer(raw, np.int8 if t.get("dtype") == "i8" else np.float16, count=int(np.prod(t["shape"])), offset=t["offset"]).astype(np.float32).reshape(t["shape"]) for t in meta["tensors"]}
    for k in [k for k in T if k.endswith(".scale")]:
        T[k[:-6]] = T[k[:-6]] * T.pop(k)[:, None, :]
    return T


def rollout(model, a, train, val, stats, P, pose0, foot_ix, hist, t0):
    """Autoregressive fine-tuning. At run time the network is fed its own predicted pose, frame after frame; trained
    only on recorded poses it can drift into states it never saw (a run decays into jogging on the spot). Here each
    sample is a = a.rollout frames of one recording: the first step sees the recorded pose, every later step the
    pose the network itself predicted (path and labels stay recorded), and the loss covers all steps, back-propagated
    through the whole sequence."""
    K = a.rollout
    mx, sx = (torch.from_numpy(np.asarray(v[pose0:pose0 + P * 6], np.float32)) for v in stats["x"])
    my, sy = (torch.from_numpy(np.asarray(v[:P * 6], np.float32)) for v in stats["y"])
    mg, sg = (torch.from_numpy(np.asarray(v[:12], np.float32)) for v in stats["g"])
    fsel = torch.tensor([P * 3 + j * 3 + c for j in foot_ix for c in range(3)])

    def starts_of(keep):
        ok = np.ones(len(keep), bool)
        for k in range(1, K):
            ok[:-k] &= keep[k:] == keep[:-k]
        ok[len(keep) - K + 1:] = False
        return torch.from_numpy(np.where(ok)[0])

    def run(Xn, Yn, Gn, b, noise):
        loss, prev = 0.0, None
        for k in range(K):
            idx = b + k; xb = Xn[idx].clone(); gb = Gn[idx].clone()
            if prev is None:
                if noise > 0:
                    xb[:, pose0:] += noise * torch.randn_like(xb[:, pose0:])
            else:
                pose = prev[:, :P * 6] * sy + my
                xb[:, pose0:pose0 + P * 6] = ((pose - mx) / sx).clamp(-8, 8)      # a runaway prediction cannot blow up the next step
                gb[:, :12] = ((pose[:, fsel] - mg) / sg).clamp(-8, 8)
            pred = model(gb, xb); loss = loss + nn.functional.mse_loss(pred, Yn[idx]); prev = pred
            if a.rollout_detach and (k + 1) % a.rollout_detach == 0:
                prev = prev.detach()
        return loss / K

    Xn, Yn, Gn, keep = train; Xvn, Yvn, Gvn, keepv = val
    st, stv = starts_of(keep), starts_of(keepv)
    spe = max(1, len(Xn) // (a.batch * K))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr * 0.05, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.rollout_epochs * spe)
    def rval():
        model.eval()
        with torch.no_grad():
            b = stv[torch.randperm(len(stv), generator=torch.Generator().manual_seed(1))[:4096]]
            return float(run(Xvn, Yvn, Gvn, b, 0.0))
    best = (rval(), {k: v.clone() for k, v in model.state_dict().items()})
    print(f"rollout {K}: {len(st)} sequences; val rollout loss {best[0]:.4f}", flush=True)
    for ep in range(a.rollout_epochs):
        model.train(); te = time.time(); tl = 0.0; nb = 0; perm = torch.randperm(len(st))
        for s in range(spe):
            b = st[perm[s * a.batch:(s + 1) * a.batch]]
            loss = run(Xn, Yn, Gn, b, a.noise)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step(); sched.step(); tl += loss.item(); nb += 1
        tl = tl * spe / max(1, nb)
        vr = rval(); vl = val_loss(model, Xvn, Yvn, Gvn)
        if np.isfinite(vr) and vr < best[0]:
            best = (vr, {k: v.clone() for k, v in model.state_dict().items()})
        elif not np.isfinite(vr):
            model.load_state_dict(best[1])                 # diverged: go back to the best weights so far
        hist.append({"epoch": len(hist) + 1, "train": tl / spe, "val": vl, "val_rollout": vr, "seconds": time.time() - te, "rollout": K})
        print(f"rollout epoch {ep + 1}/{a.rollout_epochs} train {tl / spe:.4f} val {vl:.4f} val rollout {vr:.4f} ({time.time() - te:.0f} s, total {(time.time() - t0) / 60:.1f} min)", flush=True)
    model.load_state_dict(best[1]); print(f"rollout: kept the weights with val rollout loss {best[0]:.4f}", flush=True)


def export(model, stats, names, bvh, a, hist, ntrain, nval, val_names, start_pose, speeds):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    parts, meta_t, off = [], [], 0
    def add(name, arr, dtype="f16"):
        nonlocal off
        raw = np.ascontiguousarray(arr, dtype=np.int8).tobytes() if dtype == "i8" else np.ascontiguousarray(arr, dtype=np.float32).astype(np.float16).tobytes()
        pad = -off % 32; parts.append(b"\0" * pad); off += pad
        parts.append(raw); meta_t.append({"name": name, "shape": list(arr.shape), "offset": off, "dtype": dtype}); off += len(raw)
    q8 = a.quant == "int8"
    for k, v in model.state_dict().items():
        if q8 and k.startswith("W."):
            codes, scale = quantize(v.numpy()); add(k, codes, "i8"); add(k + ".scale", scale)
        else:
            add(k, v.numpy())
    for k in ("x", "y", "g"):
        add(f"{k}_mean", stats[k][0]); add(f"{k}_std", stats[k][1])
    (out / "humannet.bin").write_bytes(b"".join(parts))
    rest = (np.linalg.norm(bvh.offsets, axis=1) * 0.01).tolist()
    meta = {"arch": "mann-biped", "name": "Movy-Humans", "tensors": meta_t,
            "dtype": "int8+float16" if q8 else "float16", "experts": a.experts, "hidden": a.hidden, "fps": FPS, "offsets": OFFS, "future": FUT,
            "labels": LABELS, "points": names, "parents": bvh.parents, "rest_lengths": rest, "feet": FEET, "speeds": speeds,
            "layout": {"x": "13 path samples x (pos2, facing2, vel2, labels), then positions P x3, velocities P x3 (root frame)",
                       "y": "positions P x3, velocities P x3, root velocity x,z (m/s), yaw rate (rad/s), 6 future samples x (pos2, facing2, vel2), 4 contacts (L heel, L ball, R heel, R ball)",
                       "g": "foot velocities 4x3, root velocity 2, path velocity at +0.5 s and +1 s (2+2), facing at +0.5 s and +1 s (2+2), labels now and at +0.5 s"},
            "start_pose": start_pose,
            "training": {"styles": a.styles.split(",") + (["CMU walks and runs"] if a.cmu else []), "kinds": a.kinds or "all", "rollout": a.rollout, "samples": ntrain, "val_samples": nval, "val_clips": val_names, "history": hist, "mirrored": True},
            "data": "100STYLE motion capture (Mason, Starke, Komura, I3D 2022), CC BY 4.0" + ("; CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, free for all uses), BVH conversion by B. Hahne" if a.cmu else ""),
            "license": "Weights derived from CC BY 4.0 data (100STYLE) and the CMU motion capture database (free for all uses): CC BY 4.0, attribute the dataset authors"}
    fin = lambda v: (v if math.isfinite(v) else None) if isinstance(v, float) else {k: fin(x) for k, x in v.items()} if isinstance(v, dict) else [fin(x) for x in v] if isinstance(v, list) else v
    (out / "humannet.json").write_text(json.dumps(fin(meta), allow_nan=False))
    print(f"exported {off / 1e6:.2f} MB -> {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
