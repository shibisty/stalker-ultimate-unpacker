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

O_FASTPATH = 22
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
        stride, pos, nor, nor_t, tan, bino, tc1, col = 0, -1, -1, 4, -1, -1, -1, -1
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
            elif usage == 5 and _ui == 1:
                tc1 = off
            elif usage == 10:
                col = off
        count = struct.unpack_from("<I", buf, p)[0]
        p += 4
        out.append({"data": p, "stride": stride, "count": count, "pos": pos, "nor": nor, "nor_t": nor_t,
                    "tan": tan, "bino": bino, "tc1": tc1, "col": col})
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


# ---- light at the new place
TEXELS_TRACED = 30000      # more texels than this: their light follows the vertices' (barycentric)
VERTS_TRACED = 20000


def _vb_view(buf, vb):
    return np.frombuffer(buf, np.uint8, vb["stride"] * vb["count"], vb["data"]).reshape(vb["count"], vb["stride"])


def _normals(view, vb, idx):
    if vb["nor"] < 0:
        return np.tile([0.0, 1.0, 0.0], (len(idx), 1))
    if vb["nor_t"] == 2:
        return np.ascontiguousarray(view[idx, vb["nor"]:vb["nor"] + 12]).view("<f4").astype(np.float64).reshape(-1, 3)
    return view[idx, vb["nor"]:vb["nor"] + 3][:, ::-1].astype(np.float64) * (2 / 255) - 1


def _lmap_files(shader):
    """"shader/texture,lmap#N_1,lmap#N_2" (CS/CoP) or "...,lmap#N" (SoC) -> (name of _1, name of _2)."""
    i = shader.find("/")
    t = shader[i + 1:].split(",") if i >= 0 else []
    if len(t) < 2 or not t[1].lower().startswith("lmap"):
        return None
    a = t[1]
    if a.endswith("_1"):
        return a, (t[2] if len(t) > 2 else a[:-2] + "_2")
    return a + "_1", a + "_2"


def relight(level_data, geom_old, geom_new, comps, rows, P, moves, mesh_old, mesh_new, sun_dir, read, level_dir,
            scale=None, progress=None):
    """The baked light of moved objects measured again: the share of the sky and the sun each vertex (and each
    lightmap texel) sees at the old place and at the new one, the difference added to what xrLC stored, at the level's
    own scale (light per unit of openness, from its props). Static lamps (rgb) are kept.
    -> (new level.geom, {path: lightmap bytes}, report)"""
    from . import lmap_edit, relight as rl
    geom = bytearray(geom_new)
    vbs, vbs_old = vb_layout(geom), vb_layout(geom_old)
    kh, ks = scale or (1.0, 1.0)
    top = {c: d for c, d in lv.chunks(level_data).items()}
    sh = top[lv.SHADERS]
    shaders = [x.decode("cp1251", "replace") for x in sh[4:].split(b"\0")][:struct.unpack_from("<I", sh, 0)[0]]
    vts = visual_table(level_data)
    lmaps = {}
    report = {"vertices": 0, "texels": 0, "lightmaps": 0}
    sun = sun_dir if sun_dir is not None else np.array([0.0, -1.0, 0.0])

    def openness(mesh, Pt, Nt):
        Nt = Nt / np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-9)
        return rl._openness(mesh, Pt, Nt, sun)
    for mi, (ci, A) in enumerate(moves):
        if progress:
            progress(mi, len(moves))
        c = comps[ci]
        A = np.asarray(A, np.float64)
        R3 = A[:3, :3] / np.maximum(np.linalg.norm(A[:3, :3], axis=1, keepdims=True), 1e-12)
        Rw = rows[c["rows"]]
        Po = P[c["rows"]].astype(np.float64)
        No = np.zeros_like(Po)
        for vb_id in np.unique(Rw[:, 1]):
            sel = Rw[:, 1] == vb_id
            No[sel] = _normals(_vb_view(geom_old, vbs_old[int(vb_id)]), vbs_old[int(vb_id)], Rw[sel, 2])
        Pn, Nn = Po @ A[:3, :3] + A[3, :3], No @ R3
        n = len(Po)
        pick = np.arange(n) if n <= VERTS_TRACED else np.random.default_rng(0).choice(n, VERTS_TRACED, replace=False)
        sky_o, sun_o = openness(mesh_old, Po[pick], No[pick])
        sky_n, sun_n = openness(mesh_new, Pn[pick], Nn[pick])
        d_sky, d_sun = np.full(n, float((sky_n - sky_o).mean())), np.full(n, float((sun_n - sun_o).mean()))
        d_sky[pick], d_sun[pick] = sky_n - sky_o, sun_n - sun_o
        # vertices: hemisphere in the normal's alpha, the sun in the colour's alpha (vertex-lit geometry)
        for vb_id in np.unique(Rw[:, 1]):
            vb = vbs[int(vb_id)]
            view = _vb_view(geom, vb)
            sel = np.nonzero(Rw[:, 1] == vb_id)[0]
            idx = Rw[sel, 2]
            if vb["nor"] >= 0 and vb["nor_t"] != 2:
                h = view[idx, vb["nor"] + 3].astype(np.float64) + 255 * kh * d_sky[sel]
                view[idx, vb["nor"] + 3] = np.clip(np.rint(h), 0, 255).astype(np.uint8)
            if vb["col"] >= 0:
                a = view[idx, vb["col"] + 3].astype(np.float64) + 255 * ks * d_sun[sel]
                view[idx, vb["col"] + 3] = np.clip(np.rint(a), 0, 255).astype(np.uint8)
            report["vertices"] += len(sel)
        # lightmapped surfaces: the texels under the object's triangles
        F = c["faces"]
        tri_vis = Rw[F[:, 0], 0]
        for v in np.unique(tri_vis):
            vt = vts[int(v)]
            if lv.O_HEADER not in vt:
                continue
            shader = struct.unpack_from("<H", level_data, vt[lv.O_HEADER][0] + 2)[0]
            names = _lmap_files(shaders[shader] if shader < len(shaders) else "")
            if not names:
                continue
            tf = F[tri_vis == v]
            uv2 = np.full((len(Rw), 2), -1.0)
            for vb_id in np.unique(Rw[tf.reshape(-1), 1]):
                vb = vbs[int(vb_id)]
                if vb["tc1"] < 0:
                    continue
                sel = np.nonzero(Rw[:, 1] == vb_id)[0]
                raw = np.ascontiguousarray(_vb_view(geom, vb)[Rw[sel, 2], vb["tc1"]:vb["tc1"] + 4])
                uv2[sel] = raw.view("<i2").astype(np.float64).reshape(-1, 2) / 32768
            if (uv2[tf.reshape(-1)] < 0).any():
                continue
            files = []
            for name in names:
                path = f"{level_dir}{name}.dds"
                if path not in lmaps:
                    data = read(path)
                    try:
                        lmaps[path] = lmap_edit.Lmap(data) if data else None
                    except lmap_edit.LmapError:
                        lmaps[path] = None
                files.append(lmaps[path])
            l1, l2 = files
            if l1 is None:
                continue
            ys, xs, t, bary = lmap_edit.raster(uv2, tf, l1.w, l1.h)
            if not len(ys):
                continue
            corners = tf[t]                                     # (k, 3) vertex rows
            if len(ys) <= TEXELS_TRACED:
                po = np.einsum("kc,kcd->kd", bary, Po[corners])
                pn = np.einsum("kc,kcd->kd", bary, Pn[corners])
                no = np.einsum("kc,kcd->kd", bary, No[corners])
                nn = np.einsum("kc,kcd->kd", bary, Nn[corners])
                so, uo = openness(mesh_old, po, no)
                sn, un = openness(mesh_new, pn, nn)
                dsky, dsun = sn - so, un - uo
            else:
                dsky = np.einsum("kc,kc->k", bary, d_sky[corners])
                dsun = np.einsum("kc,kc->k", bary, d_sun[corners])
            sun_a = l1.px[ys, xs, 3] + 255 * ks * dsun
            l1.set(ys, xs, alpha=sun_a)
            if l2 is not None:
                if not hasattr(l2, "legacy"):
                    # xrLC's legacy layout: _2 = (hemi, hemi, hemi, sun); the newer one: (sun, sun, sun, hemi)
                    l2.legacy = np.abs(l1.px[:, :, 3] - l2.px[:, :, 3]).mean() <= np.abs(l1.px[:, :, 3] - l2.px[:, :, 0]).mean()
                if l2.legacy:
                    hemi = l2.px[ys, xs, :3].astype(np.float64) + (255 * kh * dsky)[:, None]
                    l2.set(ys, xs, rgb=hemi, alpha=l2.px[ys, xs, 3] + 255 * ks * dsun)
                else:
                    sun3 = l2.px[ys, xs, :3].astype(np.float64) + (255 * ks * dsun)[:, None]
                    l2.set(ys, xs, rgb=sun3, alpha=l2.px[ys, xs, 3] + 255 * kh * dsky)
            report["texels"] += len(ys)
    out = {p: m.to_bytes() for p, m in lmaps.items() if m is not None and m.touched}
    report["lightmaps"] = len(out)
    return bytes(geom), out, report


# ---- sectors: an object moved into another room goes with that room
def ib_layout(buf):
    top = _top_offsets(buf)
    o, _s = top[lv.IB]
    n = struct.unpack_from("<I", buf, o)[0]
    p, out = o + 4, []
    for _ in range(n):
        cnt = struct.unpack_from("<I", buf, p)[0]
        out.append((p + 4, cnt))
        p += 4 + cnt * 2
    return out


def _sector_roots(level_data):
    """sector -> its root visual (chunk 8: sectors, sub-chunk 2 = root)."""
    top = {c: (o, s) for c, o, s in _chunks(level_data, 0, len(level_data))}
    out = {}
    if 8 not in top:
        return out
    o, s = top[8]
    for si, (_c, o2, s2) in enumerate(_chunks(level_data, o, o + s)):
        sub = {c: (o3, s3) for c, o3, s3 in _chunks(level_data, o2, o2 + s2)}
        if 2 in sub:
            out[si] = struct.unpack_from("<I", level_data, sub[2][0])[0]
    return out


def _container(level, vt):
    """-> ("g", offset, (vb, vb_off, vb_cnt, ib, ib_off, ib_cnt)) or ("vi", (vc offset, ic offset), ...)"""
    if lv.O_GCONTAINER in vt:
        o = vt[lv.O_GCONTAINER][0]
        return "g", o, struct.unpack_from("<6I", level, o)
    if lv.O_VCONTAINER in vt and lv.O_ICONTAINER in vt:
        a, b = vt[lv.O_VCONTAINER][0], vt[lv.O_ICONTAINER][0]
        return "vi", (a, b), struct.unpack_from("<3I", level, a) + struct.unpack_from("<3I", level, b)
    return None


def sector_moves(level_data, comps, rows, moves, mesh_new, cf_faces_new, sectors_of_faces):
    """For each move whose object now stands over a collision face of another sector: (move index, new sector).
    The sector under an object: the collision face right under the middle of its bottom (its own faces left out)."""
    from .decompile import _visual_tree
    sector_of = _visual_tree(level_data)
    out = []
    for mi, (ci, A) in enumerate(moves):
        c = comps[ci]
        old = [sector_of.get(int(v), -1) for v in np.unique(rows[c["rows"]][:, 0])]
        old = max(set(old), key=old.count) if old else -1
        M = np.asarray(A, np.float64)
        base = c["origin"] @ M[:3, :3] + M[3, :3]
        own = set(int(x) for x in cf_faces_new[mi]) if cf_faces_new and mi < len(cf_faces_new) else set()
        o = np.array([[base[0], base[1] + 0.3, base[2]]])
        new = None
        start = 0.0
        for _ in range(8):                         # step past the object's own faces
            t, tri = mesh_new.cast(o + [0, -start, 0], np.array([[0.0, -60.0, 0.0]]), 1.0)
            if tri[0] < 0:
                break
            if int(tri[0]) in own:
                start += float(t[0]) * 60.0 + 0.01
                continue
            new = int(sectors_of_faces[int(tri[0])])
            break
        if new is not None and new != old and old >= 0:
            out.append((mi, new, old))
    return out


def reassign(level_data, geom_data, comps, rows, moves, changes):
    """changes: [(move index, new sector, old sector)] -> (level, level.geom) with the object's triangles in a visual
    of their own under the new sector's root (the old visual keeps them as empty triangles, so nothing else moves).
    Visuals with progressive (SWI) index windows are left as they are. -> (level, geom, report)"""
    level = bytes(level_data)
    geom = bytearray(geom_data)
    roots = _sector_roots(level)
    vts = visual_table(level)
    ibs = ib_layout(geom)
    vis_chunks = lv.chunk_list(lv.chunks(level)[lv.VISUALS])
    new_vis = []                     # (payload, root)
    new_ibs = []                     # index arrays
    children_add = {}                # root visual -> [new visual ids]
    skipped = 0
    nvis = len(vis_chunks)
    for mi, new_sec, _old in changes:
        ci, A = moves[mi]
        c = comps[ci]
        root = roots.get(new_sec)
        if root is None or root >= len(vts) or 10 not in vts[root]:
            skipped += 1
            continue
        R = rows[c["rows"]]
        for v in np.unique(R[:, 0]):
            v = int(v)
            vt = vts[v]
            ct = _container(level, vt)
            if ct is None:
                continue
            kind, off, (vb, vb_off, vb_cnt, ib, ib_off, ib_cnt) = ct
            mine = np.zeros(vb_cnt, bool)
            mine[R[R[:, 0] == v, 2] - vb_off] = True
            p0, cnt = ibs[ib]
            idx = np.frombuffer(geom, "<u2", cnt, p0)[ib_off:ib_off + ib_cnt].reshape(-1, 3).copy()
            sel = mine[np.minimum(idx, vb_cnt - 1)].any(1)
            if not sel.any():
                continue
            # progressive meshes: every detail window lies in this range; the new visual takes the finest one
            slide = None
            if lv.O_SWIDATA in vt:
                slide = lv._first_slide(level, vt[lv.O_SWIDATA][0])
            elif lv.O_SWICONTAINER in vt:
                k = struct.unpack_from("<I", level, vt[lv.O_SWICONTAINER][0])[0]
                sw = lv._swis(lv.chunks(bytes(geom)).get(lv.SWIS, b"\0\0\0\0"))
                slide = sw[k] if k < len(sw) else None
            full = np.zeros(len(idx), bool)
            if slide:
                full[slide[0] // 3:slide[0] // 3 + slide[1]] = True
            else:
                full[:] = True
            mine_tris = idx[sel & full]
            # the old visual: those triangles become empty (all three corners on one vertex), in every window
            empty = idx.copy()
            empty[sel] = empty[sel][:, :1]
            view = np.frombuffer(geom, "<u2", cnt, p0)          # geom is a bytearray: writable
            view[ib_off:ib_off + ib_cnt] = empty.reshape(-1)
            # the new visual: the same chunks, its own index buffer, no fast path
            new_ib = len(ibs) + len(new_ibs)
            new_ibs.append(mine_tris.reshape(-1).astype("<u2"))
            payload = bytearray()
            for cid, o2, s2 in _chunks(level, *_vis_span(level, vt)):
                body = bytearray(level[o2:o2 + s2])
                if cid == lv.O_HEADER:
                    body[1] = 0                     # MT_NORMAL: no detail windows of its own
                elif cid in (lv.O_SWIDATA, lv.O_SWICONTAINER):
                    continue
                if cid == lv.O_GCONTAINER:
                    struct.pack_into("<6I", body, 0, vb, vb_off, vb_cnt, new_ib, 0, mine_tris.size)
                elif cid == lv.O_ICONTAINER:
                    struct.pack_into("<3I", body, 0, new_ib, 0, mine_tris.size)
                elif cid in (O_FASTPATH, 10):
                    continue
                payload += struct.pack("<II", cid, len(body)) + body
            new_vis.append(bytes(payload))
            children_add.setdefault(root, []).append(nvis + len(new_vis) - 1)
    if not new_vis:
        return level, bytes(geom), {"moved_to_sector": 0, "skipped": skipped}
    # level.geom: the new index buffers at the end of chunk 10
    top = _top_offsets(geom)
    o, s = top[lv.IB]
    body = bytearray(geom[o:o + s])
    struct.pack_into("<I", body, 0, len(ibs) + len(new_ibs))
    for a in new_ibs:
        body += struct.pack("<I", len(a)) + a.tobytes()
    geom = _replace_top(bytes(geom), lv.IB, bytes(body))
    # level: the new visuals before their parents (the engine resolves children by index as it loads)
    level, _ids = _insert_visuals(level, vis_chunks, new_vis,
                                  {r: [i - nvis for i in ids] for r, ids in children_add.items()})
    return level, geom, {"moved_to_sector": len(new_vis), "skipped": skipped}


def _insert_visuals(level, vis_chunks, new_vis, children_add):
    """New visuals put in just before the first parent that takes them: X-Ray resolves a hierarchy's children by index
    while it loads the visuals in order (FHierrarhyVisual::Load -> getVisual), so a child must come before its parent.
    Every index at or after that place moves up: children lists (hierarchies, LODs) and sector roots are renumbered.
    children_add: old parent id -> [index into new_vis]. -> (level, {"new": ids of new_vis, "old": old id -> new id})"""
    if not new_vis:
        return level, {"new": [], "old": lambda i: i}
    at = min(children_add) if children_add else len(vis_chunks)
    k = len(new_vis)

    def old(i):
        return i if i < at else i + k
    new_ids = [at + j for j in range(k)]
    out = []
    for vi, payload in enumerate(vis_chunks):
        body = bytearray()
        for cid, o, s in _chunks(payload, 0, len(payload)):
            b = bytes(payload[o:o + s])
            if cid == 10 and s >= 4:
                n = struct.unpack_from("<I", b, 0)[0]
                kids = [old(c) for c in struct.unpack_from(f"<{n}I", b, 4)] + [new_ids[j] for j in children_add.get(vi, [])]
                b = struct.pack("<I", len(kids)) + struct.pack(f"<{len(kids)}I", *kids) + b[4 + n * 4:]
            body += struct.pack("<II", cid, len(b)) + b
        out.append(bytes(body))
    out = out[:at] + list(new_vis) + out[at:]
    vis = b"".join(struct.pack("<II", i, len(p)) + p for i, p in enumerate(out))
    level = _replace_top(level, lv.VISUALS, vis)
    # sector roots
    top = {c: (o, s) for c, o, s in _chunks(level, 0, len(level))}
    if 8 in top:
        o, s = top[8]
        secs = bytearray()
        for c, o2, s2 in _chunks(level, o, o + s):
            body = bytearray()
            for c3, o3, s3 in _chunks(level, o2, o2 + s2):
                b = bytes(level[o3:o3 + s3])
                if c3 == 2 and s3 >= 4:
                    b = struct.pack("<I", old(struct.unpack_from("<I", b, 0)[0])) + b[4:]
                body += struct.pack("<II", c3, len(b)) + b
            secs += struct.pack("<II", c, len(body)) + body
        level = _replace_top(level, 8, bytes(secs))
    return level, {"new": new_ids, "old": old}


def _vis_span(level, vt):
    lo = min(o for o, _s in vt.values()) - 8
    hi = max(o + s for o, s in vt.values())
    return lo, hi


def _replace_top(buf, cid, payload):
    out = []
    for c, o, s in _chunks(buf, 0, len(buf)):
        body = payload if c == cid else buf[o:o + s]
        out.append(struct.pack("<II", c, len(body)) + body)
    return b"".join(out)


# ---- new copies of the level's props (placed from the library in the SDK scene)
def add_props(level_data, adds):
    """adds: [(template prop instance from level.parse (its "visuals" and "parts"), new matrix, sector, c_scale/c_bias
    per part or None)] -> (level with a copy of each template visual per add, TREEDEF2 set, hung under the sector's
    root; [new visual ids per add])"""
    level = bytes(level_data)
    vts = visual_table(level)
    roots = _sector_roots(level)
    vis_chunks = lv.chunk_list(lv.chunks(level)[lv.VISUALS])
    n0 = len(vis_chunks)
    new_vis, children_add, ids_of = [], {}, []
    for tpl, M, sector, light in adds:
        M = np.asarray(M, np.float64)
        ids = []
        for pi, (v, part) in enumerate(zip(tpl["visuals"], tpl["parts"])):
            vt = vts[v]
            payload = bytearray()
            pts = np.asarray(part["pos0"], np.float64) @ M[:3, :3] + M[3, :3]
            lo, hi = pts.min(0), pts.max(0)
            c = (lo + hi) / 2
            r = float(np.sqrt(((pts - c) ** 2).sum(1)).max())
            for cid, o2, s2 in _chunks(level, *_vis_span(level, vt)):
                body = bytearray(level[o2:o2 + s2])
                if cid == lv.O_TREEDEF2:
                    body[0:64] = M.astype("<f4").tobytes()
                    if light is not None and len(body) >= 104 and light[pi] is not None:
                        body[64:84] = np.asarray(light[pi][0], "<f4").tobytes()
                        body[84:104] = np.asarray(light[pi][1], "<f4").tobytes()
                elif cid == lv.O_HEADER:
                    struct.pack_into("<6f4f", body, 4, *lo, *hi, *c, r)
                payload += struct.pack("<II", cid, len(body)) + body
            ids.append(n0 + len(new_vis))
            new_vis.append(bytes(payload))
        root = roots.get(sector, roots.get(0))
        if root is not None:
            children_add.setdefault(root, []).extend(ids)
        ids_of.append(ids)
    if not new_vis:
        return level, ids_of
    level, final = _insert_visuals(level, vis_chunks, new_vis,
                                   {r: [i - n0 for i in ids] for r, ids in children_add.items()})
    ids_of = [[final["new"][i - n0] for i in ids] for ids in ids_of]
    # the roots' bounds hold the new copies
    vts = visual_table(level)
    lv2 = bytearray(level)
    for root, ids in children_add.items():
        for i in ids:
            _grow(lv2, vts, final["new"][i - n0], final["old"](root), [])
    return bytes(lv2), ids_of


def copy_collision(v, f, src_ids, m_from, m_to, sector):
    """The collision faces src_ids copied to a new placement (m_from -> m_to), with the given sector. -> (v, f, new ids)"""
    if not len(src_ids):
        return v, f, np.zeros(0, np.int64)
    vids, inv = np.unique(f[src_ids, :3], return_inverse=True)
    A = np.linalg.inv(np.asarray(m_from, np.float64)) @ np.asarray(m_to, np.float64)
    p = v[vids].astype(np.float64)
    nv = (np.c_[p, np.ones(len(p))] @ A)[:, :3].astype(v.dtype)
    nf = f[src_ids].copy()
    nf[:, :3] = (inv.reshape(-1, 3) + len(v)).astype(f.dtype)
    nf[:, 3] = (nf[:, 3] & 0xFFFF) | (np.uint32(sector) << np.uint32(16))
    new_ids = np.arange(len(f), len(f) + len(nf))
    return np.vstack([v, nv]), np.vstack([f, nf]), new_ids


def fix_order(level_data):
    """Visuals put in an order the engine can load: every child before its parent (hierarchies, LODs). A level that
    is already in order comes back unchanged. -> (level, number of visuals that moved)"""
    level = bytes(level_data)
    vis_chunks = lv.chunk_list(lv.chunks(level)[lv.VISUALS])
    n = len(vis_chunks)
    kids = []
    for payload in vis_chunks:
        k = []
        for cid, o, s in _chunks(payload, 0, len(payload)):
            if cid == 10 and s >= 4:
                c = struct.unpack_from("<I", payload, o)[0]
                k = [x for x in struct.unpack_from(f"<{c}I", payload, o + 4) if x < n]
        kids.append(k)
    order, state = [], [0] * n          # 0 new, 1 open, 2 done
    for root in range(n):
        if state[root]:
            continue
        stack = [(root, 0)]
        state[root] = 1
        while stack:
            v, i = stack[-1]
            if i < len(kids[v]):
                stack[-1] = (v, i + 1)
                c = kids[v][i]
                if state[c] == 0:
                    state[c] = 1
                    stack.append((c, 0))
            else:
                stack.pop()
                state[v] = 2
                order.append(v)
    new_of = [0] * n
    for i, v in enumerate(order):
        new_of[v] = i
    moved = sum(1 for i, v in enumerate(order) if i != v)
    if not moved:
        return level, 0
    out = []
    for v in order:
        payload = vis_chunks[v]
        body = bytearray()
        for cid, o, s in _chunks(payload, 0, len(payload)):
            b = bytes(payload[o:o + s])
            if cid == 10 and s >= 4:
                c = struct.unpack_from("<I", b, 0)[0]
                ids = [new_of[x] if x < n else x for x in struct.unpack_from(f"<{c}I", b, 4)]
                b = struct.pack("<I", c) + struct.pack(f"<{c}I", *ids) + b[4 + c * 4:]
            body += struct.pack("<II", cid, len(b)) + b
        out.append(bytes(body))
    level = _replace_top(level, lv.VISUALS, b"".join(struct.pack("<II", i, len(p)) + p for i, p in enumerate(out)))
    top = {c: (o, s) for c, o, s in _chunks(level, 0, len(level))}
    if 8 in top:
        o, s = top[8]
        secs = bytearray()
        for c, o2, s2 in _chunks(level, o, o + s):
            body = bytearray()
            for c3, o3, s3 in _chunks(level, o2, o2 + s2):
                b = bytes(level[o3:o3 + s3])
                if c3 == 2 and s3 >= 4:
                    r = struct.unpack_from("<I", b, 0)[0]
                    b = struct.pack("<I", new_of[r] if r < n else r) + b[4:]
                body += struct.pack("<II", c3, len(b)) + b
            secs += struct.pack("<II", c, len(body)) + body
        level = _replace_top(level, 8, bytes(secs))
    return level, moved


def unlink_visuals(level_data, ids):
    """Visuals taken out of the level's tree (no hierarchy or LOD lists them any more: the engine loads them, nothing
    draws them). Their parents' bounds stay as they were. -> level"""
    ids = set(int(i) for i in ids)
    level = bytes(level_data)
    vis_chunks = lv.chunk_list(lv.chunks(level)[lv.VISUALS])
    out = []
    for payload in vis_chunks:
        body = bytearray()
        for cid, o, s in _chunks(payload, 0, len(payload)):
            b = bytes(payload[o:o + s])
            if cid == 10 and s >= 4:
                c = struct.unpack_from("<I", b, 0)[0]
                kids = [x for x in struct.unpack_from(f"<{c}I", b, 4) if x not in ids]
                b = struct.pack("<I", len(kids)) + struct.pack(f"<{len(kids)}I", *kids) + b[4 + c * 4:]
            body += struct.pack("<II", cid, len(b)) + b
        out.append(bytes(body))
    return _replace_top(level, lv.VISUALS, b"".join(struct.pack("<II", i, len(p)) + p for i, p in enumerate(out)))
