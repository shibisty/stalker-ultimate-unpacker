"""Mesh simplification by vertex clustering: vertices in one cell of a grid become one (their mean), triangles that
lose a corner go. Cheap and robust, made for small, dense pieces (bark, debris) seen from afar. A vertex keeps its
own cell per UV island (the UV is part of the key, coarsely), so texture seams do not tear."""
import numpy as np


def cluster(parts, target, uv_cells=8, steps=24):
    """parts: [{"pos" (n, 3), "uv" (n, 2), "idx" (m, 3) or flat, ...}] (one model) -> new parts with at most about
    `target` triangles in all (the finest grid that gets there), or the parts unchanged when they already fit"""
    have = sum(len(np.asarray(p["idx"]).reshape(-1, 3)) for p in parts)
    if have <= target or not parts:
        return parts
    allp = np.concatenate([np.asarray(p["pos"], np.float64) for p in parts])
    lo, size = allp.min(0), float(np.ptp(allp, 0).max()) or 1.0
    best = None
    for k in range(steps):
        cell = size / (64 * 0.8 ** k)
        out, n = [], 0
        for p in parts:
            out.append(_one(p, lo, cell, uv_cells))
            n += len(out[-1]["idx"])
        best = out
        if n <= target:
            break
    return best


def _one(p, lo, cell, uv_cells):
    P = np.asarray(p["pos"], np.float64)
    I = np.asarray(p["idx"]).reshape(-1, 3)
    uv = np.asarray(p.get("uv") if p.get("uv") is not None else np.zeros((len(P), 2)), np.float64)
    q = np.floor((P - lo) / cell).astype(np.int64)
    u = np.floor(uv * uv_cells).astype(np.int64)
    key = np.concatenate([q, u], 1)
    _uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nk = int(inv.max()) + 1 if len(inv) else 0
    cnt = np.bincount(inv, minlength=nk).astype(np.float64)[:, None]
    newP = np.zeros((nk, 3))
    np.add.at(newP, inv, P)
    newP /= np.maximum(cnt, 1)
    newU = np.zeros((nk, 2))
    np.add.at(newU, inv, uv)
    newU /= np.maximum(cnt, 1)
    J = inv[I]
    ok = (J[:, 0] != J[:, 1]) & (J[:, 1] != J[:, 2]) & (J[:, 0] != J[:, 2])
    J = J[ok]
    if len(J):                                  # the same triangle twice (both windings kept: two-sided cards)
        _s, first = np.unique(J, axis=0, return_index=True)
        J = J[np.sort(first)]
    used = np.unique(J)
    remap = np.full(nk, -1, np.int64)
    remap[used] = np.arange(len(used))
    q_ = dict(p)
    q_["pos"] = newP[used].astype(np.asarray(p["pos"]).dtype)
    q_["uv"] = newU[used].astype(np.float32)
    q_["idx"] = remap[J].reshape(-1) if np.asarray(p["idx"]).ndim == 1 else remap[J]
    for k in ("nor", "tan", "color"):
        if k in q_ and q_[k] is not None and len(q_[k]) == len(P):
            a = np.zeros((nk,) + np.asarray(q_[k]).shape[1:])
            np.add.at(a, inv, np.asarray(q_[k], np.float64))
            q_[k] = (a / np.maximum(cnt, 1).reshape((-1,) + (1,) * (a.ndim - 1)))[used].astype(np.asarray(p[k]).dtype)
    return q_
