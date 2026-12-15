"""Compiled X-Ray level (levels/<name>/level + level.geom, XRLC 13-14: builds from 2005, SoC, CS, CoP).
level: 1 header, 2 shaders ("shader/texture,lightmap"), 3 visuals. level.geom: 9 vertex buffers (D3DVERTEXELEMENT9
declaration + data), 10 index buffers, 11 shared SWIs. Result: geometry merged by shader."""
import struct

import numpy as np

from .ogf import chunks

HEADER, SHADERS, VISUALS, VB, IB, SWIS = 1, 2, 3, 9, 10, 11
O_HEADER, O_SWIDATA, O_VCONTAINER, O_ICONTAINER, O_TREEDEF2, O_SWICONTAINER, O_GCONTAINER = 1, 6, 7, 8, 12, 20, 21
GEOM_TYPES = {0, 2, 7, 11}  # normal, progressive, tree_st, tree_pm
DECL_SIZE = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 5: 4, 6: 4, 7: 8, 8: 4, 9: 8, 10: 4, 11: 8, 12: 4, 13: 8, 15: 4, 16: 8}


class LevelError(ValueError):
    pass


def chunk_list(buf):
    """Like ogf.chunks, but keeps the order and duplicates (visuals are numbered chunks)."""
    out, p, n = [], 0, len(buf)
    while p + 8 <= n:
        cid, size = struct.unpack_from("<II", buf, p)
        if p + 8 + size > n:
            break
        out.append(buf[p + 8:p + 8 + size])
        p += 8 + size
    return out


def vbuffers_dx9(u):
    n = struct.unpack_from("<I", u, 0)[0]
    p, out = 4, []
    for _ in range(n):
        stride, pos, pos_t, nor, nor_t, tc, tc_t, tan, bino, col, tc1 = 0, -1, 2, -1, 4, -1, 1, -1, -1, -1, -1
        while True:
            stream, off, typ, _m, usage, ui = struct.unpack_from("<HHBBBB", u, p)
            p += 8
            if stream == 0xFF:
                break
            stride = max(stride, off + DECL_SIZE.get(typ, 4))
            if usage == 0 and pos < 0:
                pos, pos_t = off, typ
            elif usage == 3:
                nor, nor_t = off, typ
            elif usage == 6:
                tan = off
            elif usage == 7:
                bino = off
            elif usage == 5 and ui == 0:
                tc, tc_t = off, typ
            elif usage == 5 and ui == 1:
                tc1 = off
            elif usage == 10:
                col = off
        count = struct.unpack_from("<I", u, p)[0]
        p += 4
        raw = np.frombuffer(u, np.uint8, stride * count, p).reshape(count, stride)
        p += stride * count
        vb = {"count": count, "ok": pos >= 0 and pos_t in (2, 3)}
        if vb["ok"]:
            vb["pos"] = np.ascontiguousarray(raw[:, pos:pos + 12]).view("<f4")
            if nor >= 0 and nor_t == 2:   # FLOAT3 (builds of 2003)
                nb = np.ascontiguousarray(raw[:, nor:nor + 12]).view("<f4").copy()
            elif nor >= 0:
                nb = raw[:, nor:nor + 3][:, ::-1].astype(np.float32) * (2 / 255) - 1
            else:
                nb = np.tile(np.array([0, 1, 0], np.float32), (count, 1))
            vb["nor"] = nb
            if tc < 0:
                uv = np.zeros((count, 2), np.float32)
            elif tc_t == 1:
                uv = np.ascontiguousarray(raw[:, tc:tc + 8]).view("<f4").copy()
            elif tc_t == 7:   # SHORT4: trees and MU models, UV x 2048
                uv = np.ascontiguousarray(raw[:, tc:tc + 4]).view("<i2").astype(np.float32) / 2048
            else:             # SHORT2: UV x 1024, the fraction is in the alpha of tangent and binormal
                uv = np.ascontiguousarray(raw[:, tc:tc + 4]).view("<i2").astype(np.float32)
                if tan >= 0:
                    uv[:, 0] += raw[:, tan + 3].astype(np.float32) / 255
                if bino >= 0:
                    uv[:, 1] += raw[:, bino + 3].astype(np.float32) / 255
                uv /= 1024
            vb["uv"] = uv
            # lighting baked by xrLC: hemisphere (sky) in the normal's alpha; vertex-lit geometry has a colour
            # (BGRA: static lights + sun in alpha); lightmapped geometry has a second UV set (x 1/32768)
            vb["hemi"] = raw[:, nor + 3].copy() if nor >= 0 and nor_t != 2 else np.full(count, 255, np.uint8)
            vb["col"] = raw[:, col:col + 4].copy() if col >= 0 else None
            vb["uv2"] = np.ascontiguousarray(raw[:, tc1:tc1 + 4]).view("<i2").astype(np.float32) / 32768 if tc1 >= 0 else None
        out.append(vb)
    return out


def ibuffers(u):
    n = struct.unpack_from("<I", u, 0)[0]
    p, out = 4, []
    for _ in range(n):
        cnt = struct.unpack_from("<I", u, p)[0]
        out.append(np.frombuffer(u, "<u2", cnt, p + 4))
        p += 4 + cnt * 2
    return out


def _first_slide(d, p):
    if p + 28 <= len(d) and struct.unpack_from("<I", d, p + 16)[0] > 0:
        return struct.unpack_from("<IH", d, p + 20)
    return None


def _swis(u):
    n = struct.unpack_from("<I", u, 0)[0]
    p, out = 4, []
    for _ in range(n):
        if p + 20 > len(u):
            break
        out.append(_first_slide(u, p))
        p += 20 + struct.unpack_from("<I", u, p + 16)[0] * 8
    return out


def split_shader(s):
    """"shader/texture,lightmap" -> (shader, texture, lightmap)"""
    i = s.find("/")
    if i < 0:
        return s, "", ""
    t = s[i + 1:].split(",")
    return s[:i], t[0], t[1] if len(t) > 1 else ""


def parse(level, geom):
    """-> {"version", "meshes": [{pos, nor, uv, idx, texture, shader}], "visuals", "shown", "skipped", "verts", "tris"}"""
    top = chunks(level)
    g = chunks(geom) if geom else top
    if SHADERS not in top or VISUALS not in top:
        raise LevelError("not a compiled X-Ray level (no shaders or visuals)")
    if VB not in g or IB not in g:
        raise LevelError("level.geom has no vertex or index buffers")
    version = struct.unpack_from("<H", top[HEADER], 0)[0] if HEADER in top and len(top[HEADER]) >= 2 else 0
    sh = top[SHADERS]
    shaders = [s.decode("cp1251", "replace") for s in sh[4:].split(b"\0")][:struct.unpack_from("<I", sh, 0)[0]]
    vbs, ibs = vbuffers_dx9(g[VB]), ibuffers(g[IB])
    swis = _swis(g[SWIS]) if SWIS in g else []
    groups = {}
    shown = skipped = total = 0
    for vdata in chunk_list(top[VISUALS]):
        total += 1
        sub = chunks(vdata)
        h = sub.get(O_HEADER)
        if not h or len(h) < 4:
            continue
        vtype, shader = h[1], struct.unpack_from("<H", h, 2)[0]
        if vtype not in GEOM_TYPES:
            continue
        if O_GCONTAINER in sub:
            vb, vb_off, vb_cnt, ib, ib_off, ib_cnt = struct.unpack_from("<6I", sub[O_GCONTAINER], 0)
        elif O_VCONTAINER in sub and O_ICONTAINER in sub:
            vb, vb_off, vb_cnt = struct.unpack_from("<3I", sub[O_VCONTAINER], 0)
            ib, ib_off, ib_cnt = struct.unpack_from("<3I", sub[O_ICONTAINER], 0)
        else:
            continue
        slide = None
        if O_SWIDATA in sub:
            slide = _first_slide(sub[O_SWIDATA], 0)
        elif O_SWICONTAINER in sub and len(sub[O_SWICONTAINER]) >= 4:
            k = struct.unpack_from("<I", sub[O_SWICONTAINER], 0)[0]
            slide = swis[k] if k < len(swis) else None
        if slide and slide[0] + slide[1] * 3 <= ib_cnt:   # progressive mesh: the most detailed window
            ib_off += slide[0]
            ib_cnt = slide[1] * 3
        if vb >= len(vbs) or ib >= len(ibs) or not vbs[vb]["ok"] or vb_off + vb_cnt > vbs[vb]["count"] or ib_off + ib_cnt > len(ibs[ib]):
            skipped += 1
            continue
        V = vbs[vb]
        sl = slice(vb_off, vb_off + vb_cnt)
        pos, nor, hemi = V["pos"][sl], V["nor"][sl], V["hemi"][sl]
        light = np.zeros((vb_cnt, 4), np.uint8)   # static r, g, b + hemi
        sun = np.zeros(vb_cnt, np.uint8)
        if O_TREEDEF2 in sub and len(sub[O_TREEDEF2]) >= 64:
            td = sub[O_TREEDEF2]
            m = np.frombuffer(td, "<f4", 16).reshape(4, 4)   # row vectors: v * M
            pos = pos @ m[:3, :3] + m[3, :3]
            nor = nor @ m[:3, :3]
            if len(td) >= 104:   # c_scale, c_bias: rgb, hemi, sun; the vertex factor is the normal's alpha
                cs, cb = np.frombuffer(td, "<f4", 5, 64), np.frombuffer(td, "<f4", 5, 84)
                lv = np.clip(hemi[:, None].astype(np.float32) / 255 * cs + cb, 0, 1) * 255
                light[:, :3], light[:, 3], sun = lv[:, :3], lv[:, 3], lv[:, 4].astype(np.uint8)
            else:
                light[:, 3], sun = hemi, hemi
        elif V["col"] is not None:
            c = V["col"][sl]
            light[:, 0], light[:, 1], light[:, 2], light[:, 3], sun = c[:, 2], c[:, 1], c[:, 0], hemi, c[:, 3]
        else:
            light[:, 3] = hemi
        uv = V["uv"][sl]
        gr = groups.setdefault(shader, {"pos": [], "nor": [], "uv": [], "uv2": [], "light": [], "sun": [], "idx": [], "n": 0})
        gr["pos"].append(pos)
        gr["nor"].append(nor)
        gr["uv"].append(uv)
        gr["uv2"].append(V["uv2"][sl] if V["uv2"] is not None else uv)
        gr["light"].append(light)
        gr["sun"].append(sun)
        gr["idx"].append(ibs[ib][ib_off:ib_off + ib_cnt].astype(np.uint32) + gr["n"])
        gr["n"] += vb_cnt
        shown += 1
    meshes = []
    for si, gr in groups.items():
        shader, texture, lmap = split_shader(shaders[si] if si < len(shaders) else "")
        idx = np.concatenate(gr["idx"])
        if len(idx):
            meshes.append({"pos": np.concatenate(gr["pos"]).astype(np.float32), "nor": np.concatenate(gr["nor"]).astype(np.float32),
                           "uv": np.concatenate(gr["uv"]).astype(np.float32), "uv2": np.concatenate(gr["uv2"]).astype(np.float32),
                           "light": np.concatenate(gr["light"]), "sun": np.concatenate(gr["sun"]), "lmap": lmap,
                           "idx": idx.reshape(-1, 3), "texture": texture, "shader": shader})
    return {"version": version, "meshes": meshes, "visuals": total, "shown": shown, "skipped": skipped, "shaders": len(shaders),
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}
