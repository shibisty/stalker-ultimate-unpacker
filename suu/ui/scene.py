"""The CPU side of the 3D view, free of GL so it runs in worker threads:

* build(): all meshes in one vertex array and one index array (one VBO and one IBO: the attributes are set once per
  frame, not once per batch). Each batch's triangles are sorted by the cell of a grid laid over the level; a cell has
  a box, so whole cells outside the view are skipped and the visible pieces of a batch go in one glMultiDrawElements.
* visible_cells(): the cells inside the view frustum (and, for grass, within its draw distance).
* pick(): the triangle under a ray - through the cells it crosses, nearest first - and the instance it belongs to.

Coordinates are X-Ray's (left-handed; the view flips Z when drawing)."""
import re

import numpy as np

VERTEX = np.dtype([("p", "<f4", 3), ("n", "u1", 4), ("uv", "<f4", 2), ("uv2", "<f4", 2), ("l", "u1", 4)])   # 36 bytes
AREF_RE = re.compile(r"aref|leaf|flora|tree|fence|setka|grate|grid|wire|details|hair|lod", re.I)
BLEND_RE = re.compile(r"glass|window|water|glow|flare|selflight_t|trans(?!f)|puddle|decal|wallmark|\$collision|\$zone", re.I)
HIDE_RE = re.compile(r"(^|[\\/])(prop_fake|fake|sun_|nosun|black$|pfx_)|\$null|\$shadow", re.I)
GRID_FROM = 300.0      # a scene wider than this (metres) gets a grid of cells
CELL_MIN, CELLS_MAX = 32.0, 32
NO_INST, GRASS = -1, -2


def kind_of(m, tag):
    """0 opaque, 1 alpha-tested, 2 blended: a mesh's own "kind" (a plugin that knows the material's blend mode),
    else guessed from its shader and texture names"""
    k = m.get("kind")
    if k is not None:
        return int(k)
    return 2 if BLEND_RE.search(tag) else 1 if AREF_RE.search(tag) else 0


def _fix(t):
    return (t or "").replace("\\", "/").lower()


def records(m):
    """A mesh -> its VERTEX records."""
    n = len(m["pos"])
    v = np.zeros(n, VERTEX)
    v["p"], v["uv"] = m["pos"], m["uv"]
    v["n"][:, :3] = np.clip(np.asarray(m["nor"]) * 127.5 + 127.5, 0, 255)
    v["n"][:, 3] = m["sun"] if "sun" in m else 255
    v["uv2"] = m["uv2"] if m.get("uv2") is not None else m["uv"]
    if "light" in m:
        v["l"] = m["light"]
    else:
        v["l"][:, 3] = 255
    return v


def build(meshes, instances=None):
    """meshes: [{pos (N,3), nor (N,3), uv (N,2), idx (M,3), texture, shader, [inst (M,) instance of each triangle] ...}]
    instances: [{..., "parts": [(mesh index, first vertex, vertex count), ...]}] - their parts get "v0" (the first
    vertex in the common array) here."""
    items = []
    for k, m in enumerate(meshes):
        if not len(m["idx"]) or not len(m["pos"]):
            continue
        if HIDE_RE.search(m.get("texture", "")) or HIDE_RE.search(m.get("shader", "")):
            continue
        tag = m.get("shader", "") + " " + m.get("texture", "")
        kind = kind_of(m, tag)
        items.append((kind, _fix(m.get("texture")), k, m))
    items.sort(key=lambda x: (x[0], x[1]))   # opaque, alpha-tested, blended; same textures together
    if not items:
        return {"v": np.zeros(0, VERTEX), "i": np.zeros(0, np.uint32), "cpu": [], "batches": [], "boxes": np.zeros((1, 6), np.float32),
                "grid": (0.0, 0.0, 1.0, 1, 1), "lo": np.zeros(3), "hi": np.ones(3), "pick_order": np.zeros(0, np.int32),
                "cell_start": np.zeros(2, np.int32), "tri_inst": np.zeros(0, np.int32), "instances": instances or []}
    lo = np.min([m["pos"].min(0) for *_, m in items], 0).astype(np.float64)
    hi = np.max([m["pos"].max(0) for *_, m in items], 0).astype(np.float64)
    ext = max(hi[0] - lo[0], hi[2] - lo[2])
    if ext > GRID_FROM:
        cell = max(CELL_MIN, ext / CELLS_MAX)
        nx = max(1, int(np.ceil((hi[0] - lo[0]) / cell)))
        nz = max(1, int(np.ceil((hi[2] - lo[2]) / cell)))
    else:
        cell, nx, nz = max(ext, 1.0) + 1.0, 1, 1
    ncell = nx * nz
    nv = sum(len(m["pos"]) for *_, m in items)
    V = np.zeros(nv, VERTEX)
    box_lo = np.full((ncell, 3), np.inf, np.float32)
    box_hi = np.full((ncell, 3), -np.inf, np.float32)
    I, CELLS, INST, batches = [], [], [], []
    base_of, vbase, ebase = {}, 0, 0
    for kind, _tex, k, m in items:
        n = len(m["pos"])
        V[vbase:vbase + n] = records(m)
        base_of[k] = vbase
        pos = np.asarray(m["pos"], np.float32)
        idx = np.ascontiguousarray(m["idx"], np.int64).reshape(-1, 3)
        tri = pos[idx]                                         # (M, 3, 3)
        c = tri.mean(1)
        cx = np.clip(((c[:, 0] - lo[0]) / cell).astype(np.int64), 0, nx - 1)
        cz = np.clip(((c[:, 2] - lo[2]) / cell).astype(np.int64), 0, nz - 1)
        tcell = (cz * nx + cx).astype(np.int32)
        order = np.argsort(tcell, kind="stable")
        tcell, idx = tcell[order], idx[order]
        tmin, tmax = tri.min(1)[order], tri.max(1)[order]
        del tri
        u, st, cnt = np.unique(tcell, return_index=True, return_counts=True)
        np.minimum.at(box_lo, u, np.minimum.reduceat(tmin, st, 0))
        np.maximum.at(box_hi, u, np.maximum.reduceat(tmax, st, 0))
        if m.get("grass"):
            inst = np.full(len(idx), GRASS, np.int32)
        elif m.get("inst") is not None:
            inst = np.asarray(m["inst"], np.int32)[order]
        else:
            inst = np.full(len(idx), NO_INST, np.int32)
        I.append((idx + vbase).astype(np.uint32).reshape(-1))
        CELLS.append(tcell)
        INST.append(inst)
        layers = [_fix(t) for t in m.get("layers") or []]
        tex = [_fix(m.get("texture")), _fix(m.get("lmap")), _fix(m.get("detail")) or (layers[0] if layers else ""), _fix(m.get("mask"))] + \
              (layers[1:4] if len(layers) == 4 else ["", "", ""])
        if layers:
            tex[2] = layers[0]
        lm1 = tex[1] or ""
        tex.append(lm1[:-1] + "2" if lm1.lower().startswith("lmap") and lm1.endswith("_1") else "")   # [7]: _2, the sky
        tint = None
        if (m.get("shader") or "").startswith("$zone:"):          # anomalies, radiation...: colour and see-through
            from ..core import zones as _z
            tint = _z.color_of(m["shader"][6:])
        batches.append({"tint": tint, "zkind": (m.get("shader") or "")[6:] if tint is not None else None, "tex": tex, "kind": kind, "lit": "light" in m, "grass": bool(m.get("grass")),
                        "lm_sun": 1.0 if m.get("lm_sun", True) else 0.0, "dscale": float(m.get("dscale") or 1.0),
                        "dmode": 2 if (len(layers) == 4 and tex[3]) else 1 if tex[2] else 0,
                        "first": ebase, "count": len(idx) * 3, "vfirst": vbase, "vcount": n,
                        "cells": u.astype(np.int32), "starts": (ebase + st * 3).astype(np.int64), "counts": (cnt * 3).astype(np.int32)})
        vbase += n
        ebase += len(idx) * 3
    tri_cell = np.concatenate(CELLS)
    tri_inst = np.concatenate(INST)
    pickable = np.nonzero(tri_inst != GRASS)[0].astype(np.int32)
    pick_order = pickable[np.argsort(tri_cell[pickable], kind="stable")]
    cell_start = np.searchsorted(tri_cell[pick_order], np.arange(ncell + 1)).astype(np.int32)
    empty = ~np.isfinite(box_lo[:, 0])
    box_lo[empty], box_hi[empty] = 0, 0
    for inst in instances or []:
        inst["parts"] = [dict(p, v0=base_of[p["mesh"]] + p["first"]) for p in inst["parts"] if p["mesh"] in base_of]
    return {"v": V, "i": np.concatenate(I), "batches": batches, "cpu": batches, "boxes": np.hstack([box_lo, box_hi]),
            "empty": empty, "grid": (float(lo[0]), float(lo[2]), float(cell), nx, nz), "lo": lo, "hi": hi,
            "pick_order": pick_order, "cell_start": cell_start, "tri_inst": tri_inst, "tri_cell": tri_cell, "instances": instances or []}


def frustum_planes(mvp):
    """mvp: 4x4 row-major (clip = M @ [x, y, z, 1]) -> (6, 4) planes, normals pointing inside."""
    m = np.asarray(mvp, np.float64)
    pl = np.array([m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1], m[3] + m[2], m[3] - m[2]])
    return pl / np.linalg.norm(pl[:, :3], axis=1)[:, None]


def visible_cells(planes, boxes):
    """Boxes (n, 6) touching the frustum."""
    lo, hi = boxes[:, :3].astype(np.float64), boxes[:, 3:].astype(np.float64)
    vis = np.ones(len(boxes), bool)
    for p in planes:
        far = np.where(p[:3] >= 0, hi, lo)        # the box corner furthest along the plane normal
        vis &= far @ p[:3] + p[3] >= 0
    return vis


def near_cells(eye, boxes, dist):
    """Boxes within dist of the eye."""
    d = np.maximum(np.maximum(boxes[:, :3] - eye, eye - boxes[:, 3:]), 0)
    return (d * d).sum(1) <= dist * dist


def pick(scene, origin, direction, max_t=1e9, skip=None, only=None):
    """-> (t, triangle, instance) of the nearest triangle hit by the ray, or None. Grass is not hit.
    skip: instance ids not hit; only: hit nothing but these."""
    o, d = np.asarray(origin, np.float64), np.asarray(direction, np.float64)
    d = d / (np.linalg.norm(d) or 1)
    boxes = scene["boxes"]
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1, t2 = (boxes[:, :3] - o) * inv, (boxes[:, 3:] - o) * inv
    tn = np.minimum(t1, t2).max(1)
    tf = np.maximum(t1, t2).min(1)
    hit = (tf >= np.maximum(tn, 0)) & ~scene["empty"]
    cells = np.nonzero(hit)[0]
    cells = cells[np.argsort(tn[cells])]
    V = scene["v"]["p"]
    I = scene["i"]
    best = (max_t, -1)
    for c in cells:
        if tn[c] > best[0]:
            break
        tris = scene["pick_order"][scene["cell_start"][c]:scene["cell_start"][c + 1]]
        if not len(tris):
            continue
        for s in range(0, len(tris), 400_000):
            tt = tris[s:s + 400_000]
            ii = I[(tt[:, None] * 3 + np.arange(3)).reshape(-1)].reshape(-1, 3)
            a, b, cc = V[ii[:, 0]].astype(np.float64), V[ii[:, 1]].astype(np.float64), V[ii[:, 2]].astype(np.float64)
            e1, e2 = b - a, cc - a
            pv = np.cross(d, e2)
            det = (e1 * pv).sum(1)
            ok = np.abs(det) > 1e-12
            inv_det = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
            tv = o - a
            u = (tv * pv).sum(1) * inv_det
            qv = np.cross(tv, e1)
            v = (qv @ d) * inv_det
            t = (e2 * qv).sum(1) * inv_det
            good = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t < best[0])
            if skip is not None or only is not None:
                ti = scene["tri_inst"][tt]
                if skip is not None:
                    good &= ~np.isin(ti, skip)
                if only is not None:
                    good &= np.isin(ti, only)
            if good.any():
                j = np.nonzero(good)[0][np.argmin(t[good])]
                best = (float(t[j]), int(tt[j]))
    if best[1] < 0:
        return None
    return best[0], best[1], int(scene["tri_inst"][best[1]])
