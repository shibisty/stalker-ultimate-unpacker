"""Compiled levels of the early X-Ray builds: a single `level` file, XRLC 4-12 (the 2001 demos - build 1865, 2004).
Ported from the @gmvjs/xray-v1 reader (level-old.ts), lighting added. Header (chunk 1) = u32 XRLC version.
  4-5  (2001 demos, builds 1097/1098): 2 TEXTURES, 3 SHADERS, 4 VISUALS, 5 VBUFFERS (FVF), 6 CFORM
  8    (builds 1096, 1114, 1154): 2 STRINGS (textures and shaders in one list), 3 VISUALS, 4 VBUFFERS, 5 CFORM
  9    (builds 1230 - 1472): as 8 + 11 IBUFFERS, visuals take indices by 19 ICONTAINER; 1472: 12 VBUFFERS_DX9
  10-11 (1475 - 1569): 2 STRINGS, 3 VISUALS, 9 IBUFFERS, 10 VBUFFERS_DX9; collision in level.cform
  12   (1580 - 1865): 2 SHADERS ("shader/texture,lightmap", named by shader_id in the visual header), 3, 9, 10
Visuals are OGF v2/v3 (v4 from 1893): 3 TEXTURE_L (u32 texture, u32 shader), 10 VCONTAINER (11 in OGF v2),
8 INDICES or 19 ICONTAINER, 7 VERTICES of their own; 22 TREEDEF2 places MU models and trees.
Lighting: lightmaps L#N / lmap#N next to the level (up to 2003: RGB is all the light; XRLC 12: RGB static lights,
alpha sun, as in the games) on the second UV set, otherwise the vertex colour."""
import re
import struct

import numpy as np

from . import lzhuf
from .level import LevelError, chunk_list, ibuffers, vbuffers_dx9
from .ogf_old import clean_texture, fvf_arrays

LAYOUT = {
    4: dict(textures=2, shaders=3, visuals=4, vb=5, cform=6), 5: dict(textures=2, shaders=3, visuals=4, vb=5, cform=6),
    8: dict(textures=2, shaders=2, visuals=3, vb=4, cform=5),
    9: dict(textures=2, shaders=2, visuals=3, vb=4, cform=5, ib=11, vbdx9=12),
    10: dict(textures=2, shaders=2, visuals=3, ib=9, vbdx9=10), 11: dict(textures=2, shaders=2, visuals=3, ib=9, vbdx9=10),
    12: dict(textures=0, shaders=2, visuals=3, ib=9, vbdx9=10, combined=True),
}
LMAP_RE = re.compile(r"^(l|lmap)#\d+$", re.I)


def _chunks(b, unpack=True):
    """{id: bytes}: the first chunk with an id; LZHUF-packed chunks are unpacked."""
    out, p = {}, 0
    while p + 8 <= len(b):
        cid, size = struct.unpack_from("<II", b, p)
        if p + 8 + size > len(b):
            break
        i = cid & 0x7FFFFFFF
        if i not in out:
            d = b[p + 8:p + 8 + size]
            out[i] = lzhuf.decompress(d) if (cid & 0x80000000 and unpack) else d
        p += 8 + size
    return out


def version_of(b):
    """XRLC version of an old single-file level, or None."""
    p = 0
    for _ in range(64):
        if p + 12 > len(b):
            return None
        cid, size = struct.unpack_from("<II", b, p)
        if cid & 0x7FFFFFFF == 1 and size >= 4:
            return struct.unpack_from("<H", b, p + 8)[0]   # u16 version, u16 quality
        if p + 8 + size > len(b) or size == 0 and cid == 0:
            return None
        p += 8 + size
    return None


def _strings(u):
    n = struct.unpack_from("<I", u, 0)[0]
    return [s.decode("cp1251", "replace") for s in u[4:].split(b"\0")][:n]


def _fvf_buffers(u):
    n = struct.unpack_from("<I", u, 0)[0]
    p, out = 4, []
    for i in range(n):
        if p + 8 > len(u):
            break
        fvf, count = struct.unpack_from("<II", u, p)
        a = fvf_arrays(u, p + 8, fvf, count)
        if a is None:
            raise LevelError(f"vertex buffer {i}: unknown FVF 0x{fvf:x}")
        a["count"] = count
        p += 8 + count * a["stride"]
        out.append(a)
    return out


def _from_dx9(vb):
    return {"count": vb["count"], "pos": vb.get("pos"), "nor": vb.get("nor"), "uv": vb.get("uv"), "uv2": vb.get("uv2"),
            "col": vb.get("col"), "hemi": vb.get("hemi"), "dx9": True, "ok": vb["ok"]}


def split_list(s):
    """"LMAP:L#1,STD:Tiles1", "prop\\\\box,lmap#1" -> (base texture, lightmap)"""
    parts = [clean_texture(x.strip())[0] for x in s.split(",") if x.strip()]
    base = next((x for x in parts if not LMAP_RE.match(x)), parts[0] if parts else "")
    lm = next((x for x in parts if LMAP_RE.match(x)), "")
    return base, lm


def parse(level):
    b = bytes(level)
    top = _chunks(b)
    if 1 not in top or len(top[1]) < 4:
        raise LevelError("not an X-Ray level (no header)")
    ver = struct.unpack_from("<I", top[1], 0)[0]
    L = LAYOUT.get(ver)
    if L is None:
        raise LevelError(f"X-Ray level version {ver} is not supported")
    tex_c = top.get(L["textures"]) if L["textures"] else top.get(L["shaders"])
    sh_c, vis_c = top.get(L["shaders"]), top.get(L["visuals"])
    vb_c, dx_c = top.get(L.get("vb", -1)), top.get(L.get("vbdx9", -1))
    if not tex_c or not sh_c or not vis_c or not (vb_c or dx_c):
        raise LevelError(f"X-Ray level version {ver}: no textures, shaders, visuals or vertex buffers")
    textures = _strings(tex_c)
    shaders = textures if (L["shaders"] == L["textures"] or not L["textures"]) else _strings(sh_c)
    vbs = [_from_dx9(v) for v in vbuffers_dx9(dx_c)] if dx_c else _fvf_buffers(vb_c)
    ibs = ibuffers(top[L["ib"]]) if L.get("ib") in top else []
    groups = {}
    used = skipped = visuals = 0
    for vdata in chunk_list(vis_c):
        visuals += 1
        sub = _chunks(vdata)
        h = sub.get(1)
        if not h or len(h) < 2:
            skipped += 1
            continue
        ogf_v, vtype = h[0], h[1]
        v4 = ogf_v >= 4
        C = dict(vert=3, idx=4, vcon=7, icon=8, kids=10, tree=12) if v4 else dict(vert=7, idx=8, vcon=11 if ogf_v == 2 else 10, icon=19, kids=12, tree=22)
        if vtype == 1 or (vtype == 11 and C["kids"] in sub) or (v4 and C["kids"] in sub):
            continue   # hierarchies and LOD groups: their children are visuals of their own
        if ver >= 10 and vtype in (9, 13, 14):
            continue   # particle systems have no level geometry
        idx = None
        if C["idx"] in sub:
            ic = sub[C["idx"]]
            n = min(struct.unpack_from("<I", ic, 0)[0], (len(ic) - 4) // 2)
            idx = np.frombuffer(ic, "<u2", n, 4).astype(np.int64)
        elif C["icon"] in sub and len(sub[C["icon"]]) >= 12:
            bi, o, c = struct.unpack_from("<3I", sub[C["icon"]], 0)
            if bi < len(ibs) and o + c <= len(ibs[bi]):
                idx = ibs[bi][o:o + c].astype(np.int64)
        if idx is None:
            skipped += 1
            continue
        V, first, count = None, 0, 0
        if C["vcon"] in sub:
            bi, first, count = struct.unpack_from("<3I", sub[C["vcon"]], 0)
            V = vbs[bi] if bi < len(vbs) else None
        elif C["vert"] in sub:
            own = sub[C["vert"]]
            fvf, count = struct.unpack_from("<II", own, 0)
            V = fvf_arrays(own, 8, fvf, count)
            if V is not None:
                V["count"] = count
        if V is None or V.get("pos") is None or first + count > V["count"] or (len(idx) and idx.max() >= count):
            skipped += 1
            continue
        texture = shader = lmap = ""
        if L.get("combined"):
            si = struct.unpack_from("<H", h, 2)[0] if len(h) >= 4 else 0
            sh = shaders[si] if si < len(shaders) else ""
            k = sh.find("/")
            shader, rest = (sh, "") if k < 0 else (sh[:k], sh[k + 1:])
            texture, lmap = split_list(rest)
        elif 3 in sub and len(sub[3]) >= 8:
            ti, si = struct.unpack_from("<II", sub[3], 0)
            texture, lmap = split_list(textures[ti] if ti < len(textures) else "")
            shader = shaders[si] if si < len(shaders) else ""
        elif 2 in sub:
            s = sub[2].split(b"\0")
            texture, lmap = split_list(s[0].decode("cp1251", "replace"))
            shader = s[1].decode("cp1251", "replace") if len(s) > 1 else ""
        sl = slice(first, first + count)
        pos = V["pos"][sl]
        nor = V["nor"][sl] if V.get("nor") is not None else np.tile(np.float32([0, 1, 0]), (count, 1))
        uv = V["uv"][sl] if V.get("uv") is not None else np.zeros((count, 2), np.float32)
        uv2 = V["uv2"][sl] if V.get("uv2") is not None else None
        light = np.zeros((count, 4), np.uint8)
        sun = np.zeros(count, np.uint8)
        if V.get("col") is not None:
            c = V["col"][sl]
            light[:, 0], light[:, 1], light[:, 2] = c[:, 2], c[:, 1], c[:, 0]
            if V.get("dx9"):   # as in the games: alpha = sun, hemisphere in the normal's alpha
                sun = c[:, 3].copy()
                light[:, 3] = V["hemi"][sl] if V.get("hemi") is not None else 0
            else:
                light[:, :3] = (light[:, :3].astype(np.uint16) // 2).astype(np.uint8)   # FVF diffuse is the full light
        elif V.get("dx9") and V.get("hemi") is not None:
            light[:, 3] = V["hemi"][sl]
        else:
            light[:, 3] = 255
        td = sub.get(C["tree"]) if ver >= 9 else None
        if td and len(td) >= 64:
            m = np.frombuffer(td, "<f4", 16).reshape(4, 4)
            pos, nor = pos @ m[:3, :3] + m[3, :3], nor @ m[:3, :3]
            light[:, 3], sun = 200, np.full(count, 170, np.uint8)
        key = (shader, texture, lmap if uv2 is not None else "")
        gr = groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "uv2": [], "light": [], "sun": [], "idx": [], "n": 0})
        gr["pos"].append(pos)
        gr["nor"].append(nor)
        gr["uv"].append(uv)
        gr["uv2"].append(uv2 if uv2 is not None else uv)
        gr["light"].append(light)
        gr["sun"].append(sun)
        gr["idx"].append(idx + gr["n"])
        gr["n"] += count
        used += 1
    meshes = []
    for (shader, texture, lmap), gr in groups.items():
        idx = np.concatenate(gr["idx"])
        idx = idx[: len(idx) // 3 * 3]
        if len(idx):
            meshes.append({"pos": np.concatenate(gr["pos"]).astype(np.float32), "nor": np.concatenate(gr["nor"]).astype(np.float32),
                           "uv": np.concatenate(gr["uv"]).astype(np.float32), "uv2": np.concatenate(gr["uv2"]).astype(np.float32),
                           "light": np.concatenate(gr["light"]), "sun": np.concatenate(gr["sun"]), "lmap": lmap,
                           "lm_sun": ver >= 12, "idx": idx.reshape(-1, 3), "texture": texture, "shader": shader})
    cform = None
    if L.get("cform") in top:
        cform = top[L["cform"]]
    return {"version": ver, "meshes": meshes, "visuals": visuals, "shown": used, "skipped": skipped, "shaders": len(shaders),
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes), "cform": cform}
