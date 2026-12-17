"""Moved static objects of a decompiled scene back into the compiled level, without xrLC.

The decompiler cut the level's static geometry into objects (decompile.split_objects); the same cut is made here
again from the compiled files, so each object of the scene finds its triangles - and through them its vertices in the
vertex buffers of level.geom (and of level.geomx, the position-only copy CS/CoP use for shadows and depth). A moved
object's vertices are moved there (positions; normals, tangents and binormals turned), the bounds of its visuals
and of every visual above them grow to hold it.

What stays as it was: the lightmaps and vertex light baked by xrLC (the object keeps the light of its old place),
sectors and portals (an object moved into another room still belongs to its old sector). Collision and AI are
moved by LevelEdit like a prop's (the caller adds the objects there)."""
import struct

import numpy as np

from . import level as lv
from .decompile import split_objects
from .level_export import _chunks, _grow, _sphere_of, _write_bounds, visual_table

O_FASTPATH = 15
QUANT = 1000.0          # positions matched at 1 mm


class StaticError(ValueError):
    pass


def _top_offsets(buf):
    return {c: (o, s) for c, o, s in _chunks(buf, 0, len(buf))}


def vb_layout(buf):
    """Vertex buffers of a level.geom / level.geomx -> [{data (absolute offset), stride, count, pos, nor, tan, bino,
    nor_t}] (offsets inside a vertex; -1 when missing)."""
    top = _top_offsets(buf)
    if lv.VB not in top:
        raise StaticError("no vertex buffers")
    o, _s = top[lv.VB]
    n = struct.unpack_from("<I", buf, o)[0]
    p, out = o + 4, []
    for _ in range(n):
        stride, pos, nor, nor_t, tan, bino = 0, -1, -1, 4, -1, -1
        while True:
            stream, off, typ, _m, usage, _ui = struct.unpack_from("<HHBBBB", buf, p)
            p += 8
            if stream == 0xFF:
                break
            stride = max(stride, off + lv.DECL_SIZE.get(typ, 4))
            if usage == 0 and pos < 0:
                pos = off
            elif usage == 3:
                nor, nor_t = off, typ
            elif usage == 6:
                tan = off
            elif usage == 7:
                bino = off
        count = struct.unpack_from("<I", buf, p)[0]
        p += 4
        out.append({"data": p, "stride": stride, "count": count, "pos": pos, "nor": nor, "nor_t": nor_t,
                    "tan": tan, "bino": bino})
        p += stride * count
    return out


def components(level_data, geom_data):
    """The static geometry cut into objects as the decompiler cuts it.
    -> (list of {tris, lo, hi (in its own space), origin, rows (vertex rows), faces (over rows)}, rows table:
    array (n, 3) of (visual, vertex buffer, index in it), positions (n, 3), the parse (its props: "instances"))"""
    r = lv.parse(level_data, geom_data, keep_visuals=True)
    P, F, ROWS = [], [], []
    base = 0
    for g in r["visuals_geo"]:
        pos = np.asarray(g["pos"], np.float32)
        P.append(pos)
        F.append(np.asarray(g["idx"], np.int64).reshape(-1, 3) + base)
        n = len(pos)
        ROWS.append(np.stack([np.full(n, g["visual"]), np.full(n, g["vb"]), g["vb_off"] + np.arange(n)], 1))
        base += n
    if not P:
        return [], np.zeros((0, 3), np.int64), np.zeros((0, 3), np.float32), r
    P, F, ROWS = np.concatenate(P), np.concatenate(F), np.concatenate(ROWS).astype(np.int64)
    obj_of = split_objects(P, F)
    order = np.argsort(obj_of, kind="stable")
    bounds = np.searchsorted(obj_of[order], np.arange(int(obj_of.max()) + 2))
    comps = []
    for oi in range(len(bounds) - 1):
        tsel = order[bounds[oi]:bounds[oi + 1]]
        if not len(tsel):
            continue
        vi, inv = np.unique(F[tsel].reshape(-1), return_inverse=True)
        pos = P[vi]
        lo, hi = pos.min(0), pos.max(0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], np.float32)
        comps.append({"tris": len(tsel), "lo": lo - origin, "hi": hi - origin, "origin": origin, "rows": vi,
                      "faces": inv.reshape(-1, 3)})
    return comps, ROWS, P, r


def match(comps, tris, lo, hi, near):
    """The component of a scene object: same triangle count and box (in its own space, 1 cm); of several equal
    ones the one nearest to `near` (where the object stood before it was moved - or stands now). -> index or None."""
    cand = [i for i, c in enumerate(comps) if c["tris"] == tris and np.allclose(c["lo"], lo, atol=0.01)
            and np.allclose(c["hi"], hi, atol=0.01)]
    if not cand:
        return None
    near = np.asarray(near, np.float64)
    return min(cand, key=lambda i: float(np.linalg.norm(comps[i]["origin"] - near)))


def _turn_packed(raw, off, R):
    """Packed unit vectors (D3DCOLOR, z y x in the first three bytes) turned by R; the fourth byte kept."""
    v = raw[:, off:off + 3][:, ::-1].astype(np.float32) * (2 / 255) - 1
    v = v @ R
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    raw[:, off:off + 3] = np.clip((v[:, ::-1] + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)


def _move_vertices(buf, vb, idx, A):
    """Vertices idx of vertex buffer vb (a layout entry) moved by A (4x4, row vectors), in place."""
    if not len(idx):
        return
    st = vb["stride"]
    idx = np.unique(np.asarray(idx, np.int64))
    view = np.frombuffer(buf, np.uint8, st * vb["count"], vb["data"]).reshape(vb["count"], st)
    raw = view[idx].copy()
    p = np.ascontiguousarray(raw[:, vb["pos"]:vb["pos"] + 12]).view("<f4").astype(np.float64)
    p = p @ A[:3, :3] + A[3, :3]
    raw[:, vb["pos"]:vb["pos"] + 12] = p.astype("<f4").view(np.uint8).reshape(-1, 12)
    R = A[:3, :3] / np.maximum(np.linalg.norm(A[:3, :3], axis=1, keepdims=True), 1e-12)
    if not np.allclose(R, np.eye(3), atol=1e-6):
        for key in ("nor", "tan", "bino"):
            off = vb[key]
            if off < 0:
                continue
            if key == "nor" and vb["nor_t"] == 2:
                n = np.ascontiguousarray(raw[:, off:off + 12]).view("<f4").astype(np.float64) @ R
                raw[:, off:off + 12] = n.astype("<f4").view(np.uint8).reshape(-1, 12)
            else:
                _turn_packed(raw, off, R)
    view[idx] = raw                            # buf is a bytearray: the view writes into it


def _vb_positions(buf, vb, a, n):
    view = np.frombuffer(buf, np.uint8, vb["stride"] * vb["count"], vb["data"]).reshape(vb["count"], vb["stride"])
    return np.ascontiguousarray(view[a:a + n, vb["pos"]:vb["pos"] + 12]).view("<f4").reshape(-1, 3)


def apply(level_data, geom_data, geomx_data, comps, rows, P, moves):
    """moves: [(component index, A 4x4 from the place in the files to the new one)].
    -> (level, level.geom, level.geomx or None) with the objects moved."""
    level = bytearray(level_data)
    geom = bytearray(geom_data)
    geomx = bytearray(geomx_data) if geomx_data else None
    vbs = vb_layout(geom)
    vbx = vb_layout(geomx) if geomx is not None else None
    vts = visual_table(level)
    touched = set()
    fast_moves = []
    for ci, A in moves:
        c = comps[ci]
        A = np.asarray(A, np.float64)
        R = rows[c["rows"]]
        for vb_id in np.unique(R[:, 1]):
            sel = R[:, 1] == vb_id
            _move_vertices(geom, vbs[int(vb_id)], R[sel, 2], A)
        touched |= set(int(v) for v in np.unique(R[:, 0]))
        old = P[c["rows"]].astype(np.float64)
        fast_moves.append((set(map(tuple, np.round(old * QUANT).astype(np.int64))), A, set(int(v) for v in np.unique(R[:, 0]))))
    # bounds of the touched visuals: from their whole vertex range
    for v in touched:
        vt = vts[v]
        sub = {c: (o, s) for c, (o, s) in vt.items()}
        if lv.O_GCONTAINER in sub:
            vb, off, cnt = struct.unpack_from("<3I", level, sub[lv.O_GCONTAINER][0])
        elif lv.O_VCONTAINER in sub:
            vb, off, cnt = struct.unpack_from("<3I", level, sub[lv.O_VCONTAINER][0])
        else:
            continue
        pts = _vb_positions(geom, vbs[vb], off, cnt).astype(np.float64)
        if len(pts):
            _write_bounds(level, vt, *_sphere_of(pts))
    # the fast path copy (CS / CoP level.geomx): the same positions moved there too
    if geomx is not None:
        for v in touched:
            vt = vts[v]
            if O_FASTPATH not in vt:
                continue
            o, s = vt[O_FASTPATH]
            inner = {c: (o2, s2) for c, o2, s2 in _chunks(level, o, o + s)}
            if lv.O_GCONTAINER not in inner:
                continue
            vb, off, cnt = struct.unpack_from("<3I", level, inner[lv.O_GCONTAINER][0])
            if vb >= len(vbx):
                continue
            pts = _vb_positions(geomx, vbx[vb], off, cnt)
            keys = np.round(pts.astype(np.float64) * QUANT).astype(np.int64)
            for oldset, A, vis in fast_moves:
                if v not in vis:
                    continue
                hit = [off + i for i, k in enumerate(map(tuple, keys)) if k in oldset]
                _move_vertices(geomx, vbx[vb], hit, A)
    # ancestors: grow to hold the moved children
    parent = {}
    for k, vt in enumerate(vts):
        if lv.O_HEADER in vt and 10 in vt:
            o, s = vt[10]
            n = struct.unpack_from("<I", level, o)[0]
            if 4 + n * 4 <= s:
                for ch in struct.unpack_from(f"<{n}I", level, o + 4):
                    parent.setdefault(ch, []).append(k)
    todo = list(touched)
    seen = set()
    while todo:
        c = todo.pop()
        for p in parent.get(c, ()):
            if lv.O_HEADER in vts[p] and (c, p) not in seen:
                seen.add((c, p))
                _grow(level, vts, c, p, todo)
    return bytes(level), bytes(geom), (bytes(geomx) if geomx is not None else None)
