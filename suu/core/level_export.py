"""Moved props back into a compiled level (levels/<name>/level, XRLC 13-14).

A placed MU model is one MT_TREE visual per material, each with the placement matrix in OGF_TREEDEF2, plus one
MT_LOD visual (8 billboard faces in world space) whose children are those visuals. Everything sits under MT_HIERRARHY
nodes whose bounds hold their children. For each moved instance:

* TREEDEF2: the new matrix (the vertices in level.geom stay in model space);
* ogf_header of its visuals: world bbox and sphere from the model's vertices;
* the LOD: its face vertices moved by (old matrix)^-1 * new matrix, its bounds;
* every ancestor: bounds grown to hold the moved child (never shrunk: the old place stays inside, which is harmless).

Not rebuilt: collision (level.cform), lightmaps and the vertex light baked into the prop (it keeps its old light),
AI nodes (level.ai), sectors and portals. The file keeps its size, every chunk keeps its offset."""
import struct

import numpy as np

VISUALS = 3
O_HEADER, O_CHILDREN_L, O_LODDEF2, O_TREEDEF2 = 1, 10, 11, 12
MT_HIERRARHY, MT_LOD = 1, 6
HEADER = struct.Struct("<BBH6f4f")      # version, type, shader, bbox min/max, sphere centre/radius
LOD_VERT = np.dtype([("v", "<f4", 3), ("t", "<f4", 2), ("c", "<u4"), ("s", "u1"), ("pad", "V3")])   # 28 bytes
EPS = 0.001


class ExportError(ValueError):
    pass


def _chunks(buf, lo, hi):
    out, p = [], lo
    while p + 8 <= hi:
        cid, size = struct.unpack_from("<II", buf, p)
        if size > hi - p - 8:
            break
        out.append((cid, p + 8, size))
        p += 8 + size
    return out


def visual_table(level):
    """-> [{sub-chunk id: (offset, size)}] for every visual, offsets into the level file."""
    top = {c: (o, s) for c, o, s in _chunks(level, 0, len(level))}
    if VISUALS not in top:
        raise ExportError("no visuals chunk")
    o, s = top[VISUALS]
    return [{c: (o3, s3) for c, o3, s3 in _chunks(level, o2, o2 + s2)} for _c, o2, s2 in _chunks(level, o, o + s)]


def _children(buf, ch):
    o, s = ch
    n = struct.unpack_from("<I", buf, o)[0]
    if 4 + n * 4 > s:
        return []
    return list(struct.unpack_from(f"<{n}I", buf, o + 4))


def _read_hdr(buf, vt):
    o, s = vt[O_HEADER]
    return list(HEADER.unpack_from(buf, o)) if s >= HEADER.size else None


def _write_bounds(buf, vt, lo, hi, centre, radius):
    o, _s = vt[O_HEADER]
    h = list(HEADER.unpack_from(buf, o))
    h[3:9] = [*lo, *hi]
    h[9:13] = [*centre, radius]
    HEADER.pack_into(buf, o, *h)


def _sphere_of(pts):
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    return lo - EPS, hi + EPS, c, float(np.sqrt(((pts - c) ** 2).sum(1)).max()) + EPS


def export(level, instances, edited):
    """level: bytes of the file; instances: from level.parse() with "matrix" (new), "matrix0" (as loaded) and
    "saved" (matrices of earlier exports: the file may be one of those); edited: their indices. -> new bytes."""
    buf = bytearray(level)
    vts = visual_table(buf)
    parent, lod_of = {}, {}
    for k, vt in enumerate(vts):
        if O_CHILDREN_L not in vt or O_HEADER not in vt:
            continue
        typ = buf[vt[O_HEADER][0] + 1]
        for c in _children(buf, vt[O_CHILDREN_L]):
            if typ == MT_LOD:
                lod_of[c] = k
            parent.setdefault(c, []).append(k)
    changed = []          # visuals whose bounds are new: their ancestors must hold them
    for k in sorted(edited):
        I = instances[k]
        M1 = np.asarray(I["matrix"], np.float64)
        known = [np.asarray(I["matrix0"], np.float64)] + [np.asarray(m, np.float64) for m in I.get("saved", [])]
        R1, t1 = M1[:3, :3], M1[3, :3]
        M0 = None
        allpts = []
        for part in I["parts"]:
            vi = part["visual"]
            vt = vts[vi] if vi < len(vts) else {}
            if O_TREEDEF2 not in vt:
                raise ExportError(f"visual {vi} has no placement: not the level this was read from")
            o, _s = vt[O_TREEDEF2]
            stored = np.frombuffer(bytes(buf[o:o + 64]), "<f4").reshape(4, 4).astype(np.float64)
            if not any(np.allclose(stored, m, atol=1e-4) for m in known):   # the original or an earlier export
                raise ExportError(f"visual {vi}: the placement differs from the loaded level")
            M0 = stored if M0 is None else M0
            buf[o:o + 64] = M1.astype("<f4").tobytes()
            if "c_scale_new" in I and vt[O_TREEDEF2][1] >= 104:      # light refitted at the new place
                buf[o + 64:o + 84] = np.asarray(I["c_scale_new"], "<f4").tobytes()
                buf[o + 84:o + 104] = np.asarray(I["c_bias_new"], "<f4").tobytes()
            pts = part["pos0"].astype(np.float64) @ R1 + t1
            allpts.append(pts)
            _write_bounds(buf, vt, *_sphere_of(pts))
            changed.append(vi)
        if M0 is None or np.allclose(M0, M1, atol=1e-6):
            continue
        lods = {lod_of[p["visual"]] for p in I["parts"] if p["visual"] in lod_of}
        A = np.linalg.inv(M0) @ M1          # placement in the file -> new one (row vectors)
        for li in lods:
            o, s = vts[li][O_LODDEF2]
            n = s // LOD_VERT.itemsize
            faces = np.frombuffer(bytes(buf[o:o + n * LOD_VERT.itemsize]), LOD_VERT).copy()
            v = faces["v"].astype(np.float64)
            faces["v"] = (np.c_[v, np.ones(len(v))] @ A)[:, :3]
            buf[o:o + n * LOD_VERT.itemsize] = faces.tobytes()
            pts = np.concatenate(allpts + [faces["v"].astype(np.float64)]) if allpts else faces["v"].astype(np.float64)
            _write_bounds(buf, vts[li], *_sphere_of(pts))
            changed.append(li)
    # ancestors: grow box and sphere to hold each changed child, then go up
    todo = list(changed)
    while todo:
        c = todo.pop()
        for p in parent.get(c, ()):
            if O_HEADER in vts[p]:
                _grow(buf, vts, c, p, todo)
    return bytes(buf)


def _grow(buf, vts, c, p, todo):
        hc, hp = _read_hdr(buf, vts[c]), _read_hdr(buf, vts[p])
        lo = np.minimum(hp[3:6], hc[3:6])
        hi = np.maximum(hp[6:9], hc[6:9])
        pc, pr = np.array(hp[9:12]), hp[12]
        cc, cr = np.array(hc[9:12]), hc[12]
        r = max(pr, float(np.linalg.norm(cc - pc)) + cr)
        if np.array_equal(lo, hp[3:6]) and np.array_equal(hi, hp[6:9]) and r == pr:
            return
        _write_bounds(buf, vts[p], lo, hi, pc, r)
        todo.append(p)
