"""Static light of a compiled level sampled at points of its surfaces, to compare two builds of one level
(the original against ours) where their geometry and lightmap layouts differ.

probe(level_dir) -> {"lm": {pos, nor, ch}, "vx": {pos, nor, ch}}
  lm: one sample per lightmapped triangle (its centre): ch = 8 channels, lmap _1 rgba + _2 rgba, 0..1
  vx: one sample per vertex of the vertex-lit visuals: ch = the vertex's light (rgb, hemi, sun), 0..1
  tree: the same for the trees (light from their c_scale / c_bias)
compare(ref, ours) -> per-channel statistics of the matched points (same place within tol, normals within 45°)"""
import os

import numpy as np

from . import dds, level


def _page(d, name, cache):
    if name not in cache:
        p = os.path.join(d, name + ".dds")
        if not os.path.exists(p):
            cache[name] = None
        else:
            w, h, px, _ = dds.decode(open(p, "rb").read())
            cache[name] = np.frombuffer(px, np.uint8).reshape(h, w, 4)
    return cache[name]


def probe(level_dir, level_file="level", geom_file="level.geom"):
    r = level.parse(open(os.path.join(level_dir, level_file), "rb").read(),
                    open(os.path.join(level_dir, geom_file), "rb").read())
    cache = {}
    lm = {"pos": [], "nor": [], "ch": []}
    vx = {"pos": [], "nor": [], "ch": []}
    tr = {"pos": [], "nor": [], "ch": []}
    for m in r["meshes"]:
        name = m.get("lmap") or ""
        pos = np.asarray(m["pos"], np.float32)
        nor = np.asarray(m["nor"], np.float32)
        if name.startswith("lmap") and m.get("uv2") is not None:
            p1, p2 = _page(level_dir, name, cache), _page(level_dir, name[:-1] + "2", cache)
            if p1 is None or p2 is None:
                continue
            idx = np.asarray(m["idx"]).reshape(-1, 3)
            c = pos[idx].mean(1)
            n = nor[idx].mean(1)
            uv = np.asarray(m["uv2"], np.float32)[idx].mean(1)
            h, w = p1.shape[:2]
            x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
            y = np.clip((uv[:, 1] * h).astype(int), 0, h - 1)
            ch = np.concatenate([p1[y, x], p2[y, x]], 1).astype(np.float32) / 255.0
            lm["pos"].append(c), lm["nor"].append(n), lm["ch"].append(ch)
        elif m.get("light") is not None and not name:
            L = np.asarray(m["light"], np.float32)
            S = np.asarray(m["sun"], np.float32).reshape(-1, 1)
            if L.ndim == 2 and len(L) == len(pos) and len(S) == len(pos):
                d = tr if (m.get("texture") or "").lower().startswith("trees") else vx
                d["pos"].append(pos), d["nor"].append(nor), d["ch"].append(np.concatenate([L, S], 1) / 255.0)
    out = {}
    for k, d in (("lm", lm), ("vx", vx), ("tree", tr)):
        out[k] = {kk: (np.concatenate(v) if v else np.zeros((0, 3))) for kk, v in d.items()}
    return out


def compare(ref, ours, tol=0.15):
    """-> {"n", "matched", "ref_mean", "our_mean", "bias", "mae", "corr"} per channel"""
    from scipy.spatial import cKDTree
    if not len(ref["pos"]) or not len(ours["pos"]):
        return {"n": len(ref["pos"]), "matched": 0}
    tree = cKDTree(ours["pos"])
    d, j = tree.query(ref["pos"], distance_upper_bound=tol)
    ok = np.isfinite(d)
    nr = ref["nor"] / np.maximum(np.linalg.norm(ref["nor"], axis=1, keepdims=True), 1e-6)
    no = ours["nor"][np.where(ok, j, 0)]
    no = no / np.maximum(np.linalg.norm(no, axis=1, keepdims=True), 1e-6)
    ok &= (nr * no).sum(1) > 0.7
    a, b = ref["ch"][ok], ours["ch"][j[ok]]
    corr = [float(np.corrcoef(a[:, c], b[:, c])[0, 1]) if a[:, c].std() > 1e-6 and b[:, c].std() > 1e-6 else 1.0
            for c in range(a.shape[1])]
    return {"n": int(len(ref["pos"])), "matched": int(ok.sum()), "idx": np.where(ok)[0], "j": j[ok],
            "ref_mean": a.mean(0), "our_mean": b.mean(0), "bias": (b - a).mean(0),
            "mae": np.abs(b - a).mean(0), "corr": np.array(corr)}
