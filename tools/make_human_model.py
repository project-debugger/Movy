#!/usr/bin/env python3
"""Builds assets/models/human.glb: a realistic, clothed, rigged human for the human network, from MakeHuman's CC0 assets.

Everything used is CC0 (public domain), from the MakeHuman project (http://www.makehumancommunity.org):
  - the hm08 base mesh, the game_engine skeleton (53 bones) and its skin weights: MPFB2's data folder
    (https://github.com/makehumancommunity/mpfb2, src/mpfb/data: 3dobjs/base.obj, rigs/standard/rig.game_engine.json,
    rigs/standard/weights.game_engine.json, mesh_metadata/basemesh_vertex_groups.json)
  - the body shape targets: the compiled targets.npz in the `makehuman` package on PyPI (makehuman/data/targets.npz)
  - skin, clothes, shoes, hair, eyes, eyebrows, eyelashes: the "MakeHuman system assets" pack
    (https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html, makehuman_system_assets_cc0.zip)

    python3 tools/make_human_model.py --mpfb <mpfb2>/src/mpfb/data --targets <makehuman>/data/targets.npz \\
        --assets <unzipped system assets> --out assets/models/human.glb

How it is put together (what MakeHuman itself does on export): the shape targets are added to the base mesh; each
clothing / hair / eye mesh is fitted to it (every vertex is a barycentric point of three base-mesh vertices plus an
offset scaled with the body); skin under the clothes is deleted; bone heads and tails are the centres of the base
mesh's joint cubes; every fitted vertex takes the skin weights of the base-mesh vertices it hangs from. The bones'
rest rotations are identity (axes = world axes) so a runtime can set world rotations directly.
"""
from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

SCALE = 0.1                    # MakeHuman decimetres -> metres

# the look: a young man in a white t-shirt, jeans and white sneakers, short brown hair
SHAPE = {"caucasian-male-young": 1.0, "universal-male-young-maxmuscle-averageweight": 0.25}
PARTS = [  # (asset folder, texture sizes {map: px}, alpha mode)
    ("clothes/male_casualsuit06", {"diffuse": 1024, "normal": 1024, "ao": 512}, "OPAQUE"),
    ("clothes/shoes05", {"diffuse": 512}, "OPAQUE"),
    ("hair/short02", {"diffuse": 1024, "normal": 512}, "MASK"),
    ("eyebrows/eyebrow001", {"diffuse": 256}, "MASK"),
    ("eyelashes/eyelashes01", {"diffuse": 256}, "MASK"),
    ("eyes/low-poly", {"diffuse": 256}, "OPAQUE"),
]
SKIN = ("skins/young_caucasian_male", 1024)


def read_obj(path):
    V, T, F, FT, G = [], [], [], [], []
    g = None
    for line in open(path, encoding="utf8", errors="ignore"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            T.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            parts = line.split()[1:]
            F.append([int(p.split("/")[0]) - 1 for p in parts])
            FT.append([int(p.split("/")[1]) - 1 if p.count("/") and p.split("/")[1] else -1 for p in parts])
            G.append(g)
        elif line.startswith("g "):
            g = line.split(None, 1)[1].strip()
    return np.array(V, np.float64), np.array(T, np.float64).reshape(-1, 2), F, FT, G


def read_kv(path):
    out = {}
    for line in open(path, encoding="utf8", errors="ignore"):
        s = line.strip()
        if s and not s.startswith("#"):
            k, _, v = s.partition(" ")
            out.setdefault(k, v.strip())
    return out


def read_mhclo(path):
    d = {"refs": [], "delete": set(), "scales": {}}
    mode = None
    for line in open(path, encoding="utf8", errors="ignore"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tok = s.split()
        if tok[0] in ("x_scale", "y_scale", "z_scale"):
            d["scales"]["xyz".index(tok[0][0])] = (int(tok[1]), int(tok[2]), float(tok[3]))
        elif tok[0] == "verts":
            mode = "verts"
        elif tok[0] == "delete_verts":
            mode = "delete"
        elif tok[0][0].isalpha() or tok[0][0] == "_":
            d[tok[0]] = s.split(None, 1)[1] if len(tok) > 1 else ""
        elif mode == "verts":
            if len(tok) >= 9:
                d["refs"].append(([int(t) for t in tok[:3]], [float(t) for t in tok[3:6]], [float(t) for t in tok[6:9]]))
            else:
                d["refs"].append(([int(tok[0])] * 3, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
        elif mode == "delete":
            i = 0
            while i < len(tok):
                if i + 2 < len(tok) and tok[i + 1] == "-":
                    d["delete"].update(range(int(tok[i]), int(tok[i + 2]) + 1)); i += 3
                else:
                    d["delete"].add(int(tok[i])); i += 1
    return d


def tris(F, FT, keep=None):
    """Quads/polygons -> triangles of (vertex, uv) index pairs."""
    out = []
    for k, (f, ft) in enumerate(zip(F, FT)):
        if keep is not None and not keep[k]:
            continue
        for i in range(1, len(f) - 1):
            out.append([(f[0], ft[0]), (f[i], ft[i]), (f[i + 1], ft[i + 1])])
    return out


def vertex_normals(P, faces):
    N = np.zeros_like(P)
    for tri in faces:
        a, b, c = (P[v] for v, _ in tri)
        n = np.cross(b - a, c - a)
        for v, _ in tri:
            N[v] += n
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def top4(Wd):
    """Dense weights [n, J] -> joints [n, 4] (uint8), weights [n, 4] (float32, summing to 1)."""
    j = np.argsort(-Wd, axis=1)[:, :4]
    w = np.take_along_axis(Wd, j, 1)
    w[w < 1e-3] = 0
    s = w.sum(1, keepdims=True)
    w = np.where(s > 0, w / np.maximum(s, 1e-9), np.array([1.0, 0, 0, 0]))
    return j.astype(np.uint8), w.astype(np.float32)


def box_blur(x, r, passes=3):
    """~Gaussian blur of a float image (three box blurs along each axis, edge-clamped)."""
    for _ in range(passes):
        for ax in (0, 1):
            p = np.pad(x, [(r + 1, r), (0, 0)] if ax == 0 else [(0, 0), (r + 1, r)], mode="edge")
            c = np.cumsum(p, axis=ax, dtype=np.float64)
            x = ((c[2 * r + 1:] - c[:-2 * r - 1]) if ax == 0 else (c[:, 2 * r + 1:] - c[:, :-2 * r - 1])).astype(np.float32) / (2 * r + 1)
    return x


def remove_logo(im):
    """The t-shirt's texture carries the MakeHuman logo (a trademark: CC0 does not cover it). Paint it out: logo pixels
    (orange, or grey print darker than the fabric's folds) in the shirt's part of the texture are filled from the
    surrounding fabric (normalised convolution at two scales)."""
    from PIL import ImageFilter
    a = np.asarray(im.convert("RGB"), np.float32) / 255
    H = a.shape[0]
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32); sat = a.max(2) - a.min(2)
    m = ((sat > 0.18) | (lum < 0.66)) & (np.arange(H)[:, None] < int(0.42 * H))
    mask = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))
    m = np.asarray(mask) > 0
    out = a.copy()
    for r in (H / 80, H / 30):
        w = (~m).astype(np.float32)
        blur = lambda x: box_blur(x, int(r))
        num = np.stack([blur(out[..., c] * w) for c in range(3)], 2); den = blur(w)[..., None]
        fill = num / np.maximum(den, 1e-4)
        ok = m & (den[..., 0] > 0.05)
        out[ok] = fill[ok]; m = m & ~ok
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def image_bytes(path, size, kind):
    im = Image.open(path)
    if "casualsuit06_diffuse" in Path(path).name:
        im = remove_logo(im)
    rgba = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if rgba else "RGB")
    if max(im.size) > size:
        im = im.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    if rgba:
        im.save(buf, "PNG", optimize=True); return buf.getvalue(), "image/png"
    im.save(buf, "JPEG", quality=90 if kind == "normal" else 86, optimize=True); return buf.getvalue(), "image/jpeg"


class GLB:
    def __init__(self):
        self.bin = bytearray(); self.views = []; self.accessors = []; self.images = []; self.textures = []
        self.materials = []; self.meshes = []; self.nodes = []

    def view(self, data: bytes, target=None):
        while len(self.bin) % 4:
            self.bin += b"\0"
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.bin += data; self.views.append(v); return len(self.views) - 1

    def accessor(self, arr, kind, target=None, normalized=False, minmax=False):
        ct = {np.dtype("float32"): 5126, np.dtype("uint32"): 5125, np.dtype("uint16"): 5123, np.dtype("uint8"): 5121}[arr.dtype]
        a = {"bufferView": self.view(np.ascontiguousarray(arr).tobytes(), target), "componentType": ct, "count": len(arr), "type": kind}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
        self.accessors.append(a); return len(self.accessors) - 1

    def texture(self, data, mime):
        self.images.append({"bufferView": self.view(data), "mimeType": mime})
        self.textures.append({"source": len(self.images) - 1, "sampler": 0}); return len(self.textures) - 1

    def write(self, path, scene_nodes, skin):
        doc = {"asset": {"version": "2.0", "generator": "Movy tools/make_human_model.py",
                         "copyright": "CC0 1.0: MakeHuman base mesh, rig and system assets (makehumancommunity.org)"},
               "scene": 0, "scenes": [{"nodes": scene_nodes}], "nodes": self.nodes, "meshes": self.meshes,
               "materials": self.materials, "textures": self.textures, "images": self.images,
               "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
               "skins": [skin], "accessors": self.accessors, "bufferViews": self.views, "buffers": [{"byteLength": len(self.bin)}]}
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4); self.bin += b"\0" * (-len(self.bin) % 4)
        out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.bin))
        out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin)
        Path(path).write_bytes(out)
        return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mpfb", required=True, help="mpfb2/src/mpfb/data")
    ap.add_argument("--targets", required=True, help="makehuman/data/targets.npz from the makehuman PyPI package")
    ap.add_argument("--assets", required=True, help="unzipped makehuman_system_assets_cc0.zip")
    ap.add_argument("--out", default="assets/models/human.glb")
    a = ap.parse_args()
    mp, assets = Path(a.mpfb), Path(a.assets)

    V, T, F, FT, G = read_obj(mp / "3dobjs/base.obj")
    tz = np.load(a.targets)
    for name, w in SHAPE.items():
        idx, vec = tz[f"targets/macrodetails/{name}.index"], tz[f"targets/macrodetails/{name}.vector"]
        V[idx.astype(np.int64)] += w * vec.astype(np.float64) * 1e-3

    groups = json.load(open(mp / "mesh_metadata/basemesh_vertex_groups.json"))
    gverts = lambda g: np.concatenate([np.arange(s, e + 1) for s, e in groups[g]])
    rig = json.load(open(mp / "rigs/standard/rig.game_engine.json"))
    weights = json.load(open(mp / "rigs/standard/weights.game_engine.json"))["weights"]

    def joint(spec):
        if spec["strategy"] == "CUBE":
            return V[gverts(spec["cube_name"])].mean(0)
        if spec["strategy"] == "MEAN":
            return V[spec["vertex_indices"]].mean(0)
        x, y, z = spec["default_position"]; return np.array([x, z, -y]) / SCALE

    # bones: parents before children
    names, order = list(rig), []
    def visit(n):
        if n in order:
            return
        p = rig[n]["parent"]
        if p:
            visit(p)
        order.append(n)
    for n in names:
        visit(n)
    J = len(order); jix = {n: i for i, n in enumerate(order)}
    head = np.array([joint(rig[n]["head"]) for n in order]); tail = np.array([joint(rig[n]["tail"]) for n in order])

    # dense skin weights of every base-mesh vertex (body and helpers)
    Wd = np.zeros((len(V), J), np.float32)
    for b, lst in weights.items():
        for v, w in lst:
            Wd[v, jix[b]] += w

    # fitted parts
    deleted = set()
    fitted = []
    for folder, sizes, alpha in PARTS:
        d = Path(assets) / folder
        clo = read_mhclo(next(d.glob("*.mhclo")))
        Pv, Tv, Fp, FTp, _ = read_obj(d / clo["obj_file"])
        refs = np.array([r[0] for r in clo["refs"]]); bw = np.array([r[1] for r in clo["refs"]]); off = np.array([r[2] for r in clo["refs"]])
        sc = np.ones(3)
        for ax, (i, j, den) in clo["scales"].items():
            sc[ax] = abs(V[i, ax] - V[j, ax]) / den
        P = (V[refs] * bw[:, :, None]).sum(1) + off * sc
        W = (Wd[refs] * bw[:, :, None]).sum(1)
        deleted |= clo["delete"]
        mat = read_kv(d / clo["material"]) if (d / clo["material"]).exists() else {}
        fitted.append((folder, P, Tv, tris(Fp, FTp), W, mat, d / clo["material"], sizes, alpha))

    # the body (minus skin under clothes)
    body = set(gverts("body").tolist())
    keep = [G[k] == "body" and not any(v in deleted for v in f) for k, f in enumerate(F)]
    body_tris = tris(F, FT, keep)
    body_N = vertex_normals(V, body_tris)

    ground = min(V[list(body)][:, 1].min(), min(p[1][:, 1].min() for p in fitted))
    off3 = np.array([0.0, -ground, 0.0])
    to_m = lambda X: ((X + off3) * SCALE).astype(np.float32)

    glb = GLB()
    # skeleton nodes: identity rotations, translation = head relative to the parent's head
    for i, n in enumerate(order):
        p = rig[n]["parent"]
        t = (head[i] - head[jix[p]]) * SCALE if p else (head[i] + off3) * SCALE
        node = {"name": n, "translation": [float(x) for x in t], "extras": {"tail": [float(x) for x in to_m(tail[i:i + 1])[0]], "head": [float(x) for x in to_m(head[i:i + 1])[0]]}}
        kids = [jix[c] for c in order if rig[c]["parent"] == n]
        if kids:
            node["children"] = kids
        glb.nodes.append(node)
    ibm = np.zeros((J, 4, 4), np.float32)
    for i in range(J):
        m = np.eye(4, dtype=np.float32); m[:3, 3] = -to_m(head[i:i + 1])[0]; ibm[i] = m.T   # column-major
    skin = {"joints": list(range(J)), "inverseBindMatrices": glb.accessor(ibm.reshape(J, 16), "MAT4"), "skeleton": jix["Root"], "name": "game_engine"}

    def material(name, mat, mdir, sizes, alpha, rough=0.8, double=False):
        m = {"name": name, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": rough}}
        for key, slot in (("diffuseTexture", "diffuse"), ("normalmapTexture", "normal"), ("aomapTexture", "ao")):
            if key in mat and slot in sizes and (mdir / mat[key]).exists():
                data, mime = image_bytes(mdir / mat[key], sizes[slot], slot)
                t = glb.texture(data, mime)
                if slot == "diffuse":
                    m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": t}
                elif slot == "normal":
                    m["normalTexture"] = {"index": t, "scale": 1.0}
                else:
                    m["occlusionTexture"] = {"index": t, "strength": 1.0}
        if alpha == "MASK":
            m["alphaMode"] = "MASK"; m["alphaCutoff"] = 0.5
        if double or alpha == "MASK":
            m["doubleSided"] = True
        glb.materials.append(m); return len(glb.materials) - 1

    def add_mesh(name, P, N, UV, tri_list, Wv, mat_ix):
        # one glTF vertex per (position, uv) pair
        key = {}; vi = []; ti = []; idx = []
        for tri in tri_list:
            for v, t in tri:
                k = (v, t)
                if k not in key:
                    key[k] = len(vi); vi.append(v); ti.append(t)
                idx.append(key[k])
        vi = np.array(vi); ti = np.array(ti)
        uv = UV[np.maximum(ti, 0)].copy() if len(UV) else np.zeros((len(vi), 2)); uv[:, 1] = 1 - uv[:, 1]
        jj, ww = top4(Wv[vi])
        attrs = {"POSITION": glb.accessor(to_m(P[vi]), "VEC3", 34962, minmax=True),
                 "NORMAL": glb.accessor(N[vi].astype(np.float32), "VEC3", 34962),
                 "TEXCOORD_0": glb.accessor(uv.astype(np.float32), "VEC2", 34962),
                 "JOINTS_0": glb.accessor(jj, "VEC4", 34962), "WEIGHTS_0": glb.accessor(ww, "VEC4", 34962)}
        ind = np.array(idx, np.uint16 if len(vi) < 65536 else np.uint32)
        glb.meshes.append({"name": name, "primitives": [{"attributes": attrs, "indices": glb.accessor(ind, "SCALAR", 34963), "material": mat_ix}]})
        glb.nodes.append({"name": name, "mesh": len(glb.meshes) - 1, "skin": 0})
        return len(glb.nodes) - 1, len(vi), len(idx) // 3

    stats = []
    sdir = Path(assets) / SKIN[0]
    skin_mat = read_kv(next(sdir.glob("*.mhmat")))
    mi = material("skin", skin_mat, sdir, {"diffuse": SKIN[1]}, "OPAQUE", rough=0.62)
    mesh_nodes = []
    n, nv, nt = add_mesh("body", V, body_N, T, body_tris, Wd, mi); mesh_nodes.append(n); stats.append(("body", nv, nt))
    for folder, P, Tv, tl, W, mat, mpath, sizes, alpha in fitted:
        name = Path(folder).name
        rough = {"short02": 0.55, "low-poly": 0.15, "shoes05": 0.7}.get(name, 0.85)
        mi = material(name, mat, mpath.parent, sizes, alpha, rough=rough)
        n, nv, nt = add_mesh(name, P, vertex_normals(P, tl), Tv, tl, W, mi); mesh_nodes.append(n); stats.append((name, nv, nt))
    size = glb.write(a.out, [jix["Root"]] + mesh_nodes, skin)
    leg = np.linalg.norm(head[jix["calf_l"]] - head[jix["thigh_l"]]) + np.linalg.norm(head[jix["foot_l"]] - head[jix["calf_l"]])
    print(json.dumps({"out": a.out, "bytes": size, "bones": J, "meshes": stats, "height_m": round(float((V[list(body)][:, 1].max() - ground) * SCALE), 3),
                      "leg_m": round(float(leg * SCALE), 3), "hip_m": round(float((head[jix["thigh_l"]][1] - ground) * SCALE), 3)}, indent=1))


if __name__ == "__main__":
    main()
