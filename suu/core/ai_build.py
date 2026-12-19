"""A whole AI grid (level.ai) from collision, for a level that never had one (a level brought from another engine).

The SDK's way (ESceneAIMapTools::BuildNodes): nodes are grown from seed points the designer placed, cell by cell,
each made by CreateNode (ai_rebuild.create_nodes: 81 rays down, slope, step, no holes) and reached only where a body
can pass (can_travel: free at knee, waist and chest height, stricter than the SDK's, whose grid a designer cleans)
and stand (headroom). A link joins two nodes when one was grown from the other. Covers are the openness
of the node's surroundings (ai_rebuild.cover_raw) in four directions; light is a constant (Metro's dark places would
want it from the lightmap - later)."""
import struct

import numpy as np

from . import ai_map as A
from .ai_rebuild import ANY, cover_raw, create_nodes, pack_cover

CELL = 0.7
SAME_FLOOR = 0.5          # two nodes of a cell closer than this in height are one
VERSIONS = {"soc": 8, "cs": 9, "cop": 10}


# a body passes between two nodes only when nothing is in the way at any of these heights over the floor (the
# SDK's grid is cleaned by hand; a grid built here alone must not go through props and low walls)
BODY_HEIGHTS = (0.4, 0.9, 1.5)
HEADROOM = 1.6            # no node where something hangs lower than this over the floor (tables, beams, pipes)


def can_travel(mesh, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.ones(len(a), bool)
    for h in BODY_HEIGHTS:
        o = a + [0, h, 0]
        t, _ = mesh.cast(o, b + [0, h, 0] - o, 1.0, ANY)
        ok &= t < 0
    return ok


def headroom(mesh, p, height=HEADROOM):
    """nodes at p (n, 3) with nothing above them lower than height"""
    p = np.asarray(p, np.float64)
    if not len(p):
        return np.zeros(0, bool)
    o = p + [0, 0.15, 0]
    d = np.zeros_like(o)
    d[:, 1] = height - 0.15
    t, _ = mesh.cast(o, d, 1.0, ANY)
    return t < 0


class AIBuildError(ValueError):
    pass


def _empty(version, cell, lo, hi, guid):
    hdr = A.HDR.pack(version, 0, cell, float(hi[1] - lo[1]), *lo, *hi, guid)
    return A.LevelAI(hdr)


def build(mesh, seeds, version=8, cell=CELL, guid=None, max_nodes=600_000, cover_rays=64, progress=None):
    """mesh: raycast.Mesh of the level's collision; seeds: (n, 3) points on the ground the grid grows from.
    -> (LevelAI, report)"""
    import os
    guid = guid or os.urandom(16)
    seeds = np.asarray(seeds, np.float64).reshape(-1, 3)
    if not len(seeds):
        raise AIBuildError("no seed points for the AI grid")
    lo = np.array([mesh.lo[0] - 2 * cell, mesh.lo[1], mesh.lo[2] - 2 * cell], np.float32)
    hi = np.array([mesh.hi[0] + 2 * cell, mesh.hi[1], mesh.hi[2] + 2 * cell], np.float32)
    ai = _empty(version, cell, lo, hi, guid)
    if ai.columns * ai.row >= 1 << 24:
        raise AIBuildError(f"the level is too big for one AI grid ({ai.columns} x {ai.row} cells)")

    def centre(key):
        return key // ai.row * cell + float(lo[0]), key % ai.row * cell + float(lo[2])
    pos, nrm, xz, links = [], [], [], []
    by_cell = {}

    def find(key, y):
        for j in by_cell.get(key, ()):
            if abs(pos[j][1] - y) < SAME_FLOOR:
                return j
        return -1

    def add(key, p, n):
        j = len(pos)
        pos.append(p)
        nrm.append(n)
        xz.append(key)
        links.append([-1, -1, -1, -1])
        by_cell.setdefault(key, []).append(j)
        return j
    # seeds: a node in the seed's cell, searched from just above the point
    keys = ai.pack_xz(seeds[:, 0], seeds[:, 2])
    C = np.array([centre(int(k)) for k in keys], np.float64).reshape(-1, 2)
    at = np.stack([C[:, 0], seeds[:, 1] + 0.3, C[:, 1]], 1)
    ok, p, n = create_nodes(mesh, at, seeds[:, 1], cell)
    ok &= headroom(mesh, p)
    front = []
    for i in np.nonzero(ok)[0]:
        k = int(keys[i])
        if find(k, p[i, 1]) < 0:
            front.append(add(k, p[i], n[i]))
    seeded = len(front)
    while front and len(pos) < max_nodes:
        src = np.array(front, np.int64)
        S = np.array([pos[j] for j in front], np.float64)
        jobs_s = np.repeat(src, 4)
        jobs_d = np.tile(np.arange(4), len(src))
        sx = np.array([xz[j] for j in jobs_s], np.int64)
        dx = np.array([A.DIRS[d][0] for d in jobs_d])
        dz = np.array([A.DIRS[d][1] for d in jobs_d])
        iz = sx % ai.row + dz
        ix = sx // ai.row + dx
        good = (ix >= 0) & (ix < ai.columns) & (iz >= 0) & (iz < ai.row)
        # a direction already linked needs no try
        good &= np.array([links[s][d] < 0 for s, d in zip(jobs_s, jobs_d)], bool)
        jobs_s, jobs_d, ix, iz = jobs_s[good], jobs_d[good], ix[good], iz[good]
        if not len(jobs_s):
            break
        P0 = np.repeat(S, 4, 0)[good]
        at = P0.copy()
        at[:, 0] = ix * cell + float(lo[0])
        at[:, 2] = iz * cell + float(lo[2])
        ok, p, n = create_nodes(mesh, at, P0[:, 1], cell)
        idx = np.nonzero(ok)[0]
        if len(idx):
            idx = idx[headroom(mesh, p[idx])]
        if len(idx):
            idx = idx[can_travel(mesh, P0[idx], p[idx])]
        nxt = []
        for i in idx:
            s, d = int(jobs_s[i]), int(jobs_d[i])
            key = int(ix[i] * ai.row + iz[i])
            j = find(key, p[i, 1])
            if j < 0:
                j = add(key, p[i], n[i])
                nxt.append(j)
            if j != s:
                links[s][d] = j
                links[j][(d + 2) % 4] = s
        front = nxt
        if progress:
            progress(len(pos))
    if not pos:
        raise AIBuildError("no node could be made at the seed points (no ground under them?)")
    P = np.array(pos, np.float64)
    N = np.array(nrm, np.float64)
    ymin, ymax = float(P[:, 1].min()), float(P[:, 1].max())
    ai.lo[1], ai.hi[1] = ymin, ymax
    ai.size_y = max(ymax - ymin, 0.0) + A.EPS_L
    ai.xz = np.array(xz, np.int64)
    ai.y16 = ai.pack_y(P[:, 1])
    ai.plane = A.pv_compress(N).astype(np.uint16)
    ai.light = np.full(len(P), 15, np.uint8)
    L = np.array(links, np.int64)
    ai.links = np.where(L < 0, A.NONE, L)
    ncov = 2 if version >= 10 else 1
    ai.covers = [np.full(len(P), 0xFFFF, np.uint16) for _ in range(ncov)]
    ai._changed()
    ai.sort()
    if cover_rays:
        raw = cover_raw(ai, mesh, ai.positions(), rays=cover_rays)
        ai.covers = [pack_cover(raw[:, c]) for c in range(ncov)]
    rep = {"nodes": ai.count, "seeds": len(seeds), "seeded": seeded, "cells": f"{ai.columns}x{ai.row}",
           "links": int((ai.links != A.NONE).sum())}
    return ai, rep


def guid_of(data):
    """level.ai bytes -> its xrGUID (16 bytes)"""
    return struct.unpack_from("<16s", data, A.HDR.size - 16)[0]
