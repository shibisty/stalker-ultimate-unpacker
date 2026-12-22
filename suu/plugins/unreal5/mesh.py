"""StaticMesh and SkeletalMesh of cooked UE5 packages (S.T.A.L.K.E.R. 2): the native part after the properties -
sections and vertex buffers of the first usable LOD (Nanite meshes: the fallback mesh), the reference skeleton and
skin weights. Positions are UE's (cm, X forward, Y right, Z up). A port of gmvjs staticmesh.ts / skeletalmesh.ts."""
import struct

import numpy as np

from .props import Reader
from .texture import load_bulk, read_bulk


class MeshError(ValueError):
    pass


def _fail(what):
    raise MeshError(f"меш UE5: {what}")


def bulk_array(r):
    size, count = r.i32(), r.i32()
    if size < 0 or count < 0 or size * count > r.end - r.p:
        _fail(f"массив {size}×{count}")
    return size, count, bytes(r.bytes(size * count))


def position_buffer(r):
    stride, nv = r.i32(), r.i32()
    if stride != 12:
        _fail(f"шаг позиций {stride}")
    _s, count, data = bulk_array(r)
    if count != nv:
        _fail("число вершин")
    return np.frombuffer(data, "<f4").reshape(-1, 3).astype(np.float32)


def tangent_uv_buffer(r, nv):
    r.u16()
    nuv, nv2, full_uv, hi_tan = r.i32(), r.i32(), r.bool32(), r.bool32()
    if nv2 != nv:
        _fail("число вершин в буфере UV")
    _s, _c, ta = bulk_array(r)
    if hi_tan:
        nor = np.frombuffer(ta, "<i2").reshape(nv, 8)[:, 4:7].astype(np.float32) / 32767
    else:
        nor = np.frombuffer(ta, np.int8).reshape(nv, 8)[:, 4:7].astype(np.float32) / 127
    _s, _c, ua = bulk_array(r)
    if full_uv:
        uvs = np.frombuffer(ua, "<f4").reshape(nv, max(nuv, 1), 2).astype(np.float32)
    else:
        uvs = np.frombuffer(ua, "<f2").reshape(nv, max(nuv, 1), 2).astype(np.float32)
    return nor, [uvs[:, c] for c in range(nuv)]


def _buffers(r):
    r.u16()
    pos = position_buffer(r)
    nv = len(pos)
    nor, uvs = tangent_uv_buffer(r, nv)
    r.u16()
    r.i32()
    nc = r.i32()
    colors = bulk_array(r)[2] if nc > 0 else None
    is32 = r.bool32()
    _s, _c, ib = bulk_array(r)
    r.bool32()
    idx = np.frombuffer(ib, "<u4" if is32 else "<u2").astype(np.int64)
    return {"pos": pos, "nor": nor, "uvs": uvs, "colors": colors, "idx": idx}


def _skip_index_buffer(r):
    r.bool32()
    bulk_array(r)
    r.bool32()


def _lod_header_at(r, p):
    """a LOD header plausible at p: strip flags, a few sections with sane numbers"""
    if p + 46 > r.end:
        return False
    ns = struct.unpack_from("<i", r.u, p + 2)[0]
    if not 1 <= ns <= 4096:
        return False
    s = struct.unpack_from("<5i", r.u, p + 6)
    return 0 <= s[0] < 4096 and s[1] == 0 and s[2] >= 0 and s[3] >= 0 and s[4] >= s[3]


def read_static_mesh(r, pk, read, want=0, nanite=None):
    """-> {"lods": [lod], "lod_count", "lod"}; lod: sections [(material, first index, triangles, min v, max v)] +
    buffers. want: the LOD to decode (the last readable one when there are fewer); inlined LODs before it are
    skipped: after the buffers come the reversed, depth-only and reversed depth-only index buffers, then
    24 + 12 per section bytes (section samplers, buffer sizes) - checked against the next header."""
    if r.bool32():
        r.bytes(16)
    r.u16()
    if not r.bool32():
        _fail("меш не cooked")
    r.i32()
    r.i32()
    r.bytes(16)
    r.bytes(r.i32() * 4)
    lod_count = r.i32()
    if lod_count < 0 or lod_count > 16:
        _fail(f"LOD {lod_count}")
    best, best_i = None, -1
    for li in range(lod_count):
        r.u16()
        ns = r.i32()
        if ns < 0 or ns > 4096:
            _fail(f"секций {ns}")
        sections = []
        for _s in range(ns):
            sections.append(struct.unpack_from("<5i", r.u, r.need(20)))
            r.bytes(20)
        r.f32()
        cooked_out, inlined = r.bool32(), r.bool32()
        if cooked_out:
            continue
        # S.T.A.L.K.E.R. 2 writes one more u32 here; the buffers start with strip flags and the position stride 12
        if inlined and r.p + 10 <= r.end and struct.unpack_from("<I", r.u, r.p + 2)[0] != 12 and \
                struct.unpack_from("<I", r.u, r.p + 6)[0] == 12:
            r.u32()
        if inlined:
            lod = _buffers(r)
        else:
            ref = read_bulk(r, pk.bulk)
            if not ref:
                continue
            if li < want and best is not None:
                break             # what follows a bulk LOD is not known: keep the finer one read already
            data = load_bulk(ref, read)
            lod = _buffers(Reader(data, 0, len(data), pk.names))
        lod["sections"] = sections
        best, best_i = lod, li
        if li >= want or li == lod_count - 1 or not inlined:
            break
        try:
            _skip_index_buffer(r)
            _skip_index_buffer(r)
            _skip_index_buffer(r)
        except ValueError:
            break
        nxt = r.p + 24 + 12 * ns
        if not _lod_header_at(r, nxt):
            break
        r.p = nxt
    if best is None:
        _fail("нет LOD с геометрией")
    if nanite and want == 0:
        # S.T.A.L.K.E.R. 2: the LOD above is the Nanite fallback (a small prop: ~256 triangles, slivers and holes);
        # the surface itself is in the Nanite data after the LODs
        from . import nanite as N
        try:
            fine = N.lod_of(r.u, r.p, r.end, pk, read, nanite, len(best["idx"]) // 3)
        except (ValueError, IndexError, KeyError, struct.error, TypeError):
            fine = None                        # not read: the fallback stays
        if fine is not None:
            return {"lods": [fine], "lod_count": lod_count, "lod": 0, "nanite": fine["nanite"]}
    return {"lods": [best], "lod_count": lod_count, "lod": best_i}


def read_ref_skeleton(r):
    """FReferenceSkeleton -> [(name, parent, rot xyzw, pos, scale)] (UE axes, cm)"""
    nb = r.i32()
    if nb < 1 or nb > 65535:
        _fail(f"костей {nb}")
    info = [(r.fname(), r.i32()) for _ in range(nb)]
    if r.i32() != nb:
        _fail("поз не по числу костей")
    raw = struct.unpack_from(f"<{nb * 10}d", r.u, r.need(nb * 80))
    bones = []
    for i, (name, parent) in enumerate(info):
        v = raw[i * 10:i * 10 + 10]
        bones.append((name, parent if 0 <= parent < nb else -1, v[0:4], v[4:7], v[7:10]))
    nmap = r.i32()
    if nmap < 0 or nmap * 12 > r.end - r.p:
        _fail(f"таблица имён костей {nmap}")
    r.bytes(nmap * 12)
    return bones


def _section(r):
    r.u16()
    material, first, tris = r.i16(), r.i32(), r.i32()
    r.bool32()
    r.u8()
    r.bool32()
    r.bool32()
    base = r.u32()
    cl = r.i32()
    if cl < 0 or cl > 16:
        _fail(f"слоёв ткани {cl}")
    for _ in range(cl):
        n = r.i32()
        if n < 0 or n * 64 > r.end - r.p:
            _fail("данные ткани")
        r.bytes(n * 64)
    nb = r.i32()
    if nb < 0 or nb > 65535:
        _fail(f"карта костей {nb}")
    bone_map = list(struct.unpack_from(f"<{nb}H", r.u, r.need(nb * 2)))
    nverts, maxinf = r.i32(), r.u32() & 0x7FFFFFFF
    r.i16()
    r.bytes(20)
    d1 = r.i32()
    r.bytes(d1 * 4)
    d2 = r.i32()
    r.bytes(d2 * 8)
    r.bool32()
    return {"material": material, "first": first, "tris": tris, "base": base, "count": nverts, "bone_map": bone_map,
            "max_inf": maxinf}


def _streamed(r, sections):
    r.u16()
    dsize = r.u8()
    s, _c, ib = bulk_array(r)
    if s != dsize or dsize not in (2, 4):
        _fail(f"индексы по {s} байта")
    idx = np.frombuffer(ib, "<u4" if dsize == 4 else "<u2").astype(np.int64)
    pos = position_buffer(r)
    nv = len(pos)
    nor, uvs = tangent_uv_buffer(r, nv)
    r.u16()
    variable, maxinf = r.bool32(), r.u32()
    r.u32()
    wv = r.u32()
    idx16, w16 = r.bool32(), r.bool32()
    if wv != nv:
        _fail(f"весов {wv} на {nv} вершин")
    if maxinf < 1 or maxinf > 12:
        _fail(f"влияний {maxinf}")
    data = bulk_array(r)[2]
    r.u16()
    r.i32()
    lookup = np.frombuffer(bulk_array(r)[2], "<u4")
    ib1, wb = (2 if idx16 else 1), (2 if w16 else 1)
    stride = maxinf * (ib1 + wb)
    K = min(maxinf, 8)
    bones = np.zeros((nv, K), np.int32)
    weights = np.zeros((nv, K), np.float32)
    sec_of = np.full(nv, -1, np.int64)
    for k, s_ in enumerate(sections):
        sec_of[s_["base"]:min(s_["base"] + s_["count"], nv)] = k
    if not variable:
        if len(data) != stride * nv:
            _fail("данные весов")
        a = np.frombuffer(data, np.uint8).reshape(nv, stride)
        bi = a[:, :maxinf * ib1].copy().view("<u2" if idx16 else np.uint8).reshape(nv, maxinf).astype(np.int64)
        w = a[:, maxinf * ib1:].copy().view("<u2" if w16 else np.uint8).reshape(nv, maxinf).astype(np.float32)
        w /= 65535.0 if w16 else 255.0
        maps = [np.asarray(s_["bone_map"] or [0], np.int64) for s_ in sections]
        for k, mp in enumerate(maps):
            sel = sec_of == k
            if sel.any():
                bi[sel] = mp[np.clip(bi[sel], 0, len(mp) - 1)]
        order = np.argsort(-w, axis=1)[:, :K]
        bones[:] = np.take_along_axis(bi, order, 1)
        weights[:] = np.take_along_axis(w, order, 1)
    else:
        if len(lookup) != nv:
            _fail("таблица весов")
        u = np.frombuffer(data, np.uint8)
        for v in range(nv):
            at, n = int(lookup[v] >> 8), int(lookup[v] & 255)
            mp = sections[sec_of[v]]["bone_map"] if sec_of[v] >= 0 else []
            tmp = []
            for k in range(n):
                b = int.from_bytes(u[at + k * ib1:at + k * ib1 + ib1], "little")
                wo = at + n * ib1 + k * wb
                ww = int.from_bytes(u[wo:wo + wb], "little") / (65535.0 if w16 else 255.0)
                if ww > 0:
                    tmp.append((mp[b] if b < len(mp) else 0, ww))
            tmp.sort(key=lambda x: -x[1])
            for k, (b, ww) in enumerate(tmp[:K]):
                bones[v, k], weights[v, k] = b, ww
    return {"sections": sections, "pos": pos, "nor": nor, "uvs": uvs, "idx": idx, "bones": bones, "weights": weights}


def read_skeletal_mesh(r, pk, read):
    """-> {"materials": [(ref, slot)], "bones", "lod", "lod_count", "lod_index"}"""
    if r.bool32():
        r.bytes(16)
    r.u16()
    r.bytes(56)
    nm = r.i32()
    if nm < 0 or nm > 1024:
        _fail(f"материалов {nm}")
    mats = []
    for _ in range(nm):
        ref, slot = r.i32(), r.fname()
        if r.bool32():
            r.fname()
        r.bytes(24)
        mats.append((ref, slot))
    bones = read_ref_skeleton(r)
    if not r.bool32():
        _fail("меш не cooked")
    lod_count = r.i32()
    if lod_count < 1 or lod_count > 16:
        _fail(f"LOD {lod_count}")
    for li in range(lod_count):
        r.u16()
        cooked_out, inlined = r.bool32(), r.bool32()
        r.bytes(r.i32() * 2)
        if cooked_out:
            continue
        ns = r.i32()
        if ns < 0 or ns > 1024:
            _fail(f"секций {ns}")
        sections = [_section(r) for _ in range(ns)]
        r.bytes(r.i32() * 2)
        r.u32()
        if inlined:
            return {"materials": mats, "bones": bones, "lod": _streamed(r, sections), "lod_count": lod_count,
                    "lod_index": li}
        ref = read_bulk(r, pk.bulk)
        if not ref:
            continue
        data = load_bulk(ref, read)
        return {"materials": mats, "bones": bones, "lod": _streamed(Reader(data, 0, len(data), pk.names), sections),
                "lod_count": lod_count, "lod_index": li}
    _fail("нет LOD с геометрией")
