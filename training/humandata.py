"""Human locomotion data for Movy's human network: the 100STYLE motion capture (CC BY 4.0).

Data: https://zenodo.org/records/8127870 (100STYLE.zip, 1.5 GB of BVH at 60 fps). Ian Mason, Sebastian Starke, Taku
Komura: "Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations and Local Motion Phases",
ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games (I3D) 2022. Licence: Creative Commons Attribution 4.0.

Each style was recorded as forward / backward / sideways walking and running (FW, BW, SW, FR, BR, SR), standing (ID)
and free transitions (TR1-3). Frame_Cuts.csv gives the usable frame range of each recording (the rest is calibration).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from dogdata import forward_kinematics, load_bvh

# ordinary walking and running: Neutral ("normal walking": walks around 0.8 m/s, jogs around 1.35 m/s) plus Rushed
# ("rushing about swinging arms for extra momentum": 1.7 and 2.0 m/s), which is how people walk and run faster. The two
# overlap little in speed, so the network picks the manner from the requested speed and needs no style label.
# (StartStop is not neutral - it pauses after every step - and CrowdAvoidance adds random shoulder turns.)
NEUTRAL = ["Neutral", "Rushed"]
KINDS = ["FW", "FR", "BW", "BR", "SW", "SR", "ID", "TR1", "TR2", "TR3"]


def frame_cuts(root: Path) -> dict:
    cuts = {}
    with open(root / "Frame_Cuts.csv") as f:
        for row in csv.DictReader(f):
            for k in KINDS:
                a, b = row.get(f"{k}_START"), row.get(f"{k}_STOP")
                if a and b and a != "N/A" and b != "N/A":
                    cuts[(row["STYLE_NAME"], k)] = (int(a), int(b))
    return cuts


def load_styles(folder: str | Path, styles=NEUTRAL, kinds=KINDS):
    """[(clip name, BVH, global positions [F, P, 3] in metres)] for the given styles, trimmed to Frame_Cuts."""
    root = Path(folder)
    if not (root / "Frame_Cuts.csv").exists() and (root / "100STYLE").exists():
        root = root / "100STYLE"
    cuts = frame_cuts(root)
    clips = []
    for st in styles:
        for k in kinds:
            f = root / st / f"{st}_{k}.bvh"
            if not f.exists() or (st, k) not in cuts:
                continue
            b = load_bvh(f)
            a, e = cuts[(st, k)]
            b.frames = b.frames[a:e]
            pos, _ = forward_kinematics(b)
            clips.append((f.name, b, pos))
    return clips
