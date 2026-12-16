"""Local rebuild of the AI grid where the level changed (props moved): the nodes of the changed cells are dropped and
grown again from the nodes around them, the way the SDK's level editor builds the AI map
(ESceneAIMapTools::BuildNodes / CreateNode), then linked, given covers and renumbered.

CreateNode, for a cell at height y: 9 x 9 rays down over the cell from y + 1 m to y - 1 m (only faces looking up
count); at least 70 % must hit; the plane is the mean of the hit faces' normals through the highest hit point; it may
not be steeper than 60 degrees, rise more than 1.5 m or fall more than 4 m from the node it was reached from; and at
least half of 81 rays dropped from just above the plane must meet the ground within 0.55 m (no holes).
Covers (xrAI compiler_cover): from a node's eye height, the share of rays that reach the nodes around it within 30 m,
in 8 sectors folded into 4 directions; 15 = open, 0 = covered."""
import math

import numpy as np

from . import ai_map as A
from .raycast import ANY, CULL

RC = 4
RC_TOTAL = (2 * RC + 1) ** 2
DEPTH = 1.0
VALID = 0.55
CAN_UP, CAN_DOWN = 1.5, 4.0
COVER_DIST = 30.0
COVER_RAYS = 256            # rays per node (the compiler casts one to every node within 30 m)
HEIGHTS = {8: (1.0,), 9: (1.0,), 10: (1.5, 0.6)}     # eye heights of the covers per level.ai version (high, low)


def _grid(cell):
    k = 0.5 * cell / RC
    g = np.arange(-RC, RC + 1) * k
    gx, gz = np.meshgrid(g, g, indexing="ij")
    return gx.ravel(), gz.ravel()


def create_nodes(mesh, at, from_y, cell):
    """Candidate nodes at cell centres `at` (n, 3: x, y to search around, z), reached from height from_y (n,).
    -> ok (n,), position (n, 3), normal (n, 3)"""
    at = np.asarray(at, np.float64)
    n = len(at)
    gx, gz = _grid(cell)
    o = np.empty((n, RC_TOTAL, 3))
    o[:, :, 0] = at[:, None, 0] + gx
    o[:, :, 1] = at[:, None, 1] + DEPTH
    o[:, :, 2] = at[:, None, 2] + gz
    d = np.zeros_like(o)
    d[:, :, 1] = -1
    t, tri = mesh.cast(o.reshape(-1, 3), d.reshape(-1, 3), 2 * DEPTH, CULL)
    t, tri = t.reshape(n, RC_TOTAL), tri.reshape(n, RC_TOTAL)
    hit = t > 0
    cnt = hit.sum(1)
    V, T = mesh.v, mesh.t
    tv = V[T[np.clip(tri, 0, None)]].astype(np.float64)              # (n, 81, 3, 3)
    nrm = np.cross(tv[..., 1, :] - tv[..., 0, :], tv[..., 2, :] - tv[..., 0, :])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
    nrm[~hit] = 0
    N = nrm.sum(1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    pts = o.copy()
    pts[:, :, 1] -= np.where(hit, t, 0)
    dist = np.einsum("nk,nrk->nr", N, pts)
    dist[~hit] = -np.inf
    top = pts[np.arange(n), dist.argmax(1)]
    dplane = -(N * top).sum(1)
    ny = np.where(np.abs(N[:, 1]) < 1e-6, 1e-6, N[:, 1])
    y = -(N[:, 0] * at[:, 0] + N[:, 2] * at[:, 2] + dplane) / ny
    ok = (cnt >= 3) & (cnt >= 0.7 * RC_TOTAL) & (N[:, 1] >= math.cos(math.radians(60)))
    ok &= (y - from_y <= CAN_UP) & (from_y - y <= CAN_DOWN)
    # no holes: half of the rays from just above the plane meet the ground within 0.55 m
    o2 = o.copy()
    o2[:, :, 1] = -(N[:, None, 0] * o[:, :, 0] + N[:, None, 2] * o[:, :, 2] + dplane[:, None]) / ny[:, None] + VALID * 0.01
    t2, _ = mesh.cast(o2.reshape(-1, 3), d.reshape(-1, 3), VALID, CULL)
    ok &= (t2.reshape(n, RC_TOTAL) > 0).sum(1) >= 0.5 * RC_TOTAL
    pos = np.stack([at[:, 0], y, at[:, 2]], 1)
    return ok, pos, N


def can_travel(mesh, a, b):
    """Nothing between two node centres at knee (0.7 m) or head (2 m) height (one of them is enough, as the
    editor's MotionSimulate is tried at both)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.zeros(len(a), bool)
    for h in (0.7, 2.0):
        o = a + [0, h, 0]
        e = b + [0, h, 0]
        d = e - o
        t, _ = mesh.cast(o, d, 1.0, ANY)
        ok |= t < 0
    return ok


def cell_centres(ai, xz):
    xz = np.asarray(xz, np.int64)
    return (xz // ai.row) * ai.cell + ai.lo[0], (xz % ai.row) * ai.cell + ai.lo[2]


def _cells(ai, rects):
    out = set()
    for x0, z0, x1, z1 in rects:
        a0 = int(np.floor((x0 - ai.lo[0]) / ai.cell)); a1 = int(np.ceil((x1 - ai.lo[0]) / ai.cell))
        b0 = int(np.floor((z0 - ai.lo[2]) / ai.cell)); b1 = int(np.ceil((z1 - ai.lo[2]) / ai.cell))
        for a in range(max(0, a0), min(ai.columns - 1, a1) + 1):
            for b in range(max(0, b0), min(ai.row - 1, b1) + 1):
                out.add(a * ai.row + b)
    return out


def rebuild(ai, mesh, rects, free=(), progress=None):
    """rects: [(xmin, zmin, xmax, zmax)] world areas to rebuild; free: areas freed by moved props (their old
    footprints). Nodes are made only in cells that had nodes or lie in a freed area: level designers cut the AI map
    by hand where the AI must not go, and that must stay cut. Changes ai in place and returns old id -> new id
    (dropped nodes go to the nearest node made in their cell, or -1)."""
    cell = ai.cell
    count0 = ai.count
    ix, iz = ai.ix(), ai.iz()
    region = _cells(ai, rects)
    reg = np.array(sorted(region), np.int64)
    in_region = np.isin(ai.xz, reg)
    allowed = set(ai.xz[in_region].tolist()) | (_cells(ai, free) & region)
    old_pos = ai.positions()
    dropped = np.nonzero(in_region)[0]
    dropped_pos = old_pos[dropped]
    dropped_xz = ai.xz[dropped]
    # boundary: kept nodes next to the region
    nb_xz = np.stack([(ix + dx) * ai.row + (iz + dz) for dx, dz in A.DIRS], 1)
    nb_in = np.isin(nb_xz, reg) & ~in_region[:, None]
    boundary = np.nonzero(nb_in.any(1))[0]
    # flood the region from the boundary
    new_xz, new_pos, new_n = [], [], []
    by_cell = {}

    def known(key, y):
        for j in by_cell.get(key, ()):
            if abs(new_pos[j][1] - y) < 0.05:
                return j
        return -1
    nb_ok = nb_in & np.isin(nb_xz, np.array(sorted(allowed), np.int64))
    front = [(old_pos[k], d) for k in boundary for d in range(4) if nb_ok[k, d]]
    it = 0
    while front:
        it += 1
        src = np.array([p for p, _ in front], np.float64)
        dd = np.array([A.DIRS[d] for _, d in front], np.float64)
        at = src.copy()
        at[:, 0] += dd[:, 0] * cell
        at[:, 2] += dd[:, 1] * cell
        ok, pos, nrm = create_nodes(mesh, at, src[:, 1], cell)
        idx = np.nonzero(ok)[0]
        if len(idx):
            trav = can_travel(mesh, src[idx], pos[idx])
            idx = idx[trav]
        nxt = []
        for i in idx:
            key = int(ai.pack_xz(pos[i, 0], pos[i, 2]))
            if key not in allowed or known(key, pos[i, 1]) >= 0:
                continue
            j = len(new_pos)
            new_pos.append(pos[i])
            new_n.append(nrm[i])
            new_xz.append(key)
            by_cell.setdefault(key, []).append(j)
            for d, (dx, dz) in enumerate(A.DIRS):
                if key + dx * ai.row + dz in allowed:
                    nxt.append((pos[i], d))
        front = nxt
        if progress:
            progress(len(new_pos))
        if it > 10000:
            break
    new_pos = np.array(new_pos, np.float64).reshape(-1, 3)
    new_n = np.array(new_n, np.float64).reshape(-1, 3)
    new_xz = np.array(new_xz, np.int64)
    # links: of the new nodes (all directions) and of the boundary nodes (into the region)
    keep = ~in_region
    covers0 = [c.copy() for c in ai.covers]
    old_to_kept = ai.subset(keep)
    kept_pos = old_pos[keep]
    base = ai.count
    all_xz = np.concatenate([ai.xz, new_xz])
    all_pos = np.concatenate([kept_pos, new_pos]) if len(new_pos) else kept_pos
    order = np.argsort(all_xz, kind="stable")
    sx = all_xz[order]

    def nodes_in(key):
        a = np.searchsorted(sx, key, "left")
        b = np.searchsorted(sx, key, "right")
        return order[a:b]
    src_ids = list(range(base, base + len(new_pos))) + [int(old_to_kept[k]) for k in boundary]
    jobs = []
    for s in src_ids:
        key = int(all_xz[s])
        for d, (dx, dz) in enumerate(A.DIRS):
            if s >= base or (key + dx * ai.row + dz) in region:
                jobs.append((s, d, key + dx * ai.row + dz))
    links_new = np.full((len(new_pos), 4), -1, np.int64)
    if jobs:
        js = np.array([j[0] for j in jobs])
        jd = np.array([j[1] for j in jobs])
        at = all_pos[js].copy()
        at[:, 0] += np.array([A.DIRS[d][0] for d in jd]) * cell
        at[:, 2] += np.array([A.DIRS[d][1] for d in jd]) * cell
        ok, pos, _n = create_nodes(mesh, at, all_pos[js, 1], cell)
        tr = np.zeros(len(js), bool)
        if ok.any():
            tr[ok] = can_travel(mesh, all_pos[js[ok]], pos[ok])
        for (s, d, key), good, p in zip(jobs, ok & tr, pos):
            target = -1
            if good:
                cand = nodes_in(key)
                if len(cand):
                    dy = np.abs(all_pos[cand, 1] - p[1])
                    if dy.min() < 0.15:
                        target = int(cand[dy.argmin()])
            if s >= base:
                links_new[s - base, d] = target
            else:
                ai.links[s, d] = A.NONE if target < 0 else target
    # new nodes: plane, packed position, light and covers from the nearest dropped node (covers recomputed later)
    n_new = len(new_pos)
    if n_new:
        # covers to start from: the dropped node nearest to each new one (else the nearest boundary node); the caller
        # corrects them by the change in openness
        if len(dropped_pos):
            near = ((new_pos[:, None, :] - dropped_pos[None]) ** 2).sum(2).argmin(1)
            covers = [c0[dropped][near] for c0 in covers0]
        else:
            bpos = old_pos[boundary]
            near = ((new_pos[:, None, :] - bpos[None]) ** 2).sum(2).argmin(1) if len(bpos) else np.zeros(n_new, np.int64)
            covers = [c0[boundary][near] if len(bpos) else np.full(n_new, 0x8888, np.uint16) for c0 in covers0]
        ai.append(new_xz, ai.pack_y(new_pos[:, 1]), A.pv_compress(new_n), np.zeros(n_new, np.uint8), covers, links_new)
    # renumber to the engine's order
    new_of = ai.sort()
    old_to_new = np.full(count0, -1, np.int64)
    k = np.nonzero(keep)[0]
    old_to_new[k] = new_of[old_to_kept[k]]
    if n_new and len(dropped):   # a dropped node -> the nearest new one (spawn objects and graph points stood there)
        d2 = ((dropped_pos[:, None, :] - new_pos[None]) ** 2).sum(2)
        j = d2.argmin(1)
        good = d2[np.arange(len(dropped)), j] < (3 * cell) ** 2
        old_to_new[dropped[good]] = new_of[base + j[good]]
    return old_to_new, {"dropped": len(dropped), "made": n_new, "cells": len(region),
                        "new_ids": new_of[base:base + n_new] if n_new else np.zeros(0, np.int64)}


def cover_raw(ai, mesh, P, rays=COVER_RAYS, seed=0):
    """Openness of points P (n, 3) on the grid of ai, the compiler's way: rays from eye heights to the nodes within
    30 m (a fixed random sample of them, the same for the same points and seed), 8 sectors folded into 4
    directions. -> (n, number of covers, 4) in 0..1.
    The CoP compiler's exact formula is not published, so callers use the difference of two such measures (before
    and after a change) on top of the stored covers."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    NP = ai.positions().astype(np.float64)
    heights = HEIGHTS.get(ai.version, (1.0,))[:len(ai.covers)]
    cell, r_cells = ai.cell, int(COVER_DIST / ai.cell)
    out = np.zeros((len(P), len(heights), 4))
    rng = np.random.default_rng(seed)
    xs = rng.integers(-r_cells, r_cells + 1, rays * 3)
    zs = rng.integers(-r_cells, r_cells + 1, rays * 3)
    for s in range(0, len(P), 64):
        O, D, NODE, SECT = [], [], [], []
        for k in range(s, min(len(P), s + 64)):
            a0 = int(np.floor((P[k, 0] - ai.lo[0]) / cell + 0.5))
            b0 = int(np.floor((P[k, 2] - ai.lo[2]) / cell + 0.5))
            keys = (a0 + xs) * ai.row + (b0 + zs)
            pos = np.clip(np.searchsorted(ai.xz, keys), 0, ai.count - 1)
            tg = np.unique(pos[ai.xz[pos] == keys])
            dvec = NP[tg] - P[k]
            dist = np.linalg.norm(dvec, axis=1)
            sel = (dist <= COVER_DIST) & (dist > 0.1)
            dvec = dvec[sel][:rays]
            if not len(dvec):
                continue
            ang = np.arctan2(dvec[:, 2], dvec[:, 0])
            O.append(np.repeat(P[k][None], len(dvec), 0))
            D.append(dvec)
            NODE.append(np.full(len(dvec), k))
            SECT.append(((ang + 2 * np.pi) % (2 * np.pi) / (np.pi / 4)).astype(np.int64) % 8)
        if not O:
            continue
        O, D, NODE, SECT = np.concatenate(O), np.concatenate(D), np.concatenate(NODE), np.concatenate(SECT)
        for ci, h in enumerate(heights):
            t, _ = mesh.cast(O + [0, h, 0], D, 1.0, ANY)
            passed = (t < 0).astype(np.float64)
            key = NODE * 8 + SECT
            tot = np.bincount(key, minlength=len(P) * 8).reshape(-1, 8)[s:s + 64]
            pas = np.bincount(key, weights=passed, minlength=len(P) * 8).reshape(-1, 8)[s:s + 64]
            v = np.where(tot > 0, pas / np.maximum(tot, 1), 0)
            out[s:s + 64, ci] = np.stack([v[:, [2, 3, 4, 5]].mean(1), v[:, [0, 1, 2, 3]].mean(1),
                                          v[:, [6, 7, 0, 1]].mean(1), v[:, [4, 5, 6, 7]].mean(1)], 1)
    return out


def unpack_cover(c):
    c = np.asarray(c, np.int64)
    return np.stack([(c >> (4 * j)) & 15 for j in range(4)], -1).astype(np.float64) / 15


def pack_cover(v):
    q = np.clip(np.floor(np.asarray(v) * 15 + 0.5), 0, 15).astype(np.int64)
    return (q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).astype(np.uint16)
