"""Early OGF (format versions 2 and 3): the 2001 demos and the builds of 2002 - summer 2004 (before build 1893),
as Fmesh.h / FVisual.cpp / FHierrarhyVisual.cpp / SkeletonX.cpp / BodyInstance.cpp of the X-Ray 1.0 sources describe it.
Ported from the @gmvjs/xray-v1 reader (ogf-old.ts).

  1 HEADER: u8 version, u8 type, u16 flags | 2 TEXTURE: name\\0, shader\\0 | 5 CHIELDS: u32 n, file names of children
  next to the model | 7 VERTICES: u32 FVF, u32 n, vertices (an FVF layout, or 0x12071980 = one bone: P, N, u, v,
  u32 bone; 2 * 0x12071980 = two bones: u16 bone x2, P1, N1, P2, N2, f32 w, u, v) | 8 INDICES: u32 n, u16 x n |
  13 BONE_NAMES: u32 n x (name\\0, parent\\0, Fobb) | 14 MOTIONS: sub-chunk 0 = u32 n, sub-chunk i = name\\0, u32 frames,
  per bone frames x (i16 quaternion x4 / 32767, f32 x3) | 17 CHILDREN: embedded children |
  2003-2004: 20 SMPARAMS2, 23/25 IKDATA, 26 MOTIONS2 (keys as in OGF v4).
Skinned vertices lie in their bone's space; the model is put together in the bind pose from IK data (2003-2004) or
in the first frame of an idle animation."""
import math
import re
import struct

import numpy as np

BONED1, BONED2 = 0x12071980, (2 * 0x12071980) & 0xFFFFFFFF
TYPES = {
    2: {0: "NORMAL", 1: "HIERRARHY", 2: "PROGRESSIVE", 4: "SKELETON", 7: "SKELETON_PART", 8: "CACHED", 9: "PARTICLE_SYSTEM"},
    3: {0: "NORMAL", 1: "HIERRARHY", 2: "PROGRESSIVE", 3: "SKELETON_PART", 4: "SKELETON", 5: "SPRITE", 6: "DETAIL_PATCH",
        7: "SKELETON_PART_STRIPPED", 8: "CACHED", 9: "PARTICLE_SYSTEM", 10: "PROGRESSIVE_STRIPS", 11: "LOD", 12: "TREE",
        13: "PARTICLE_EFFECT", 14: "PARTICLE_GROUP", 15: "SKELETON_RIGID"},
}


class OgfOldError(ValueError):
    pass


def chunk_list(b, start=0, end=None):
    end = len(b) if end is None else end
    out, p = [], start
    while p + 8 <= end:
        cid, size = struct.unpack_from("<II", b, p)
        if p + 8 + size > end:
            break
        out.append((cid & 0x7FFFFFFF, p + 8, size))
        p += 8 + size
    return out


def _find(ch, cid):
    for c in ch:
        if c[0] == cid:
            return c
    return None


def _strz(b, p, end):
    e = b.find(b"\0", p, end)
    e = end if e < 0 else e
    return b[p:e].decode("cp1251", "replace"), e + 1


def fvf_layout(fvf):
    """Direct3D FVF code -> {stride, nor, col, uv, uv2} byte offsets (-1 = absent); None for an unknown layout."""
    pos_size = {0x2: 12, 0x4: 16, 0x6: 16, 0x8: 20, 0xA: 24, 0xC: 28, 0xE: 32}
    pt = fvf & 0x0E
    if pt not in pos_size:
        return None
    o = pos_size[pt]
    nor = o if fvf & 0x10 else -1
    if nor >= 0:
        o += 12
    if fvf & 0x20:
        o += 4                     # point size
    col = o if fvf & 0x40 else -1  # diffuse
    if col >= 0:
        o += 4
    if fvf & 0x80:
        o += 4                     # specular
    tc = (fvf >> 8) & 0xF
    uvs = []
    for i in range(tc):
        uvs.append(o)
        o += (8, 12, 16, 4)[(fvf >> (16 + i * 2)) & 3]
    return {"stride": o, "nor": nor, "col": col, "uv": uvs[0] if uvs else -1, "uv2": uvs[1] if len(uvs) > 1 else -1}


def fvf_arrays(b, off, fvf, n):
    """Vertices of an FVF buffer -> dict of numpy arrays (pos, nor, uv, uv2, col) or None."""
    L = fvf_layout(fvf)
    if L is None or off + n * L["stride"] > len(b):
        return None
    raw = np.frombuffer(b, np.uint8, n * L["stride"], off).reshape(n, L["stride"])
    f = lambda o, k: np.ascontiguousarray(raw[:, o:o + 4 * k]).view("<f4").reshape(n, k)  # noqa: E731
    out = {"pos": f(0, 3).copy(), "stride": L["stride"]}
    out["nor"] = f(L["nor"], 3).copy() if L["nor"] >= 0 else None
    out["uv"] = f(L["uv"], 2).copy() if L["uv"] >= 0 else np.zeros((n, 2), np.float32)
    out["uv2"] = f(L["uv2"], 2).copy() if L["uv2"] >= 0 else None
    out["col"] = raw[:, L["col"]:L["col"] + 4].copy() if L["col"] >= 0 else None
    return out


def clean_texture(texture, shader=""):
    """2001 demos: "STD:goldeggs", "REFL:health.bmp" - a shader prefix and a file extension."""
    m = re.match(r"^([A-Z]+):(.*)$", texture)
    if m:
        if not shader or shader == "default":
            shader = m.group(1)
        texture = m.group(2)
    return re.sub(r"\.(bmp|tga|dds)$", "", texture, flags=re.I), shader


def _geometry(b, ch):
    vc, ic = _find(ch, 7), _find(ch, 8)
    if not vc or not ic:
        return None
    fvf, n = struct.unpack_from("<II", b, vc[1])
    base = vc[1] + 8
    m = {"skinned": False}
    if fvf in (BONED1, BONED2):
        stride = 36 if fvf == BONED1 else 64
        if n * stride > vc[2] - 8:
            return None
        raw = np.frombuffer(b, np.uint8, n * stride, base).reshape(n, stride)
        fl = lambda o, k: np.ascontiguousarray(raw[:, o:o + 4 * k]).view("<f4").reshape(n, k).copy()  # noqa: E731
        m["skinned"] = True
        if fvf == BONED1:
            m.update(pos=fl(0, 3), nor=fl(12, 3), uv=fl(24, 2), b0=np.ascontiguousarray(raw[:, 32:36]).view("<u4").reshape(n).astype(np.int64))
        else:
            bb = np.ascontiguousarray(raw[:, 0:4]).view("<u2").reshape(n, 2).astype(np.int64)
            m.update(pos=fl(4, 3), nor=fl(16, 3), pos2=fl(28, 3), nor2=fl(40, 3), w=fl(52, 1)[:, 0], uv=fl(56, 2), b0=bb[:, 0], b1=bb[:, 1])
    else:
        a = fvf_arrays(b, base, fvf, n)
        if a is None:
            return None
        m.update(pos=a["pos"], nor=a["nor"] if a["nor"] is not None else np.tile(np.float32([0, 1, 0]), (n, 1)), uv=a["uv"])
    cnt = struct.unpack_from("<I", b, ic[1])[0]
    cnt = min(cnt, (ic[2] - 4) // 2) // 3 * 3
    idx = np.frombuffer(b, "<u2", cnt, ic[1] + 4).astype(np.int64)
    if len(idx) and idx.max() >= n:
        return None
    m["idx"] = idx.reshape(-1, 3)
    tex = shader = ""
    tc = _find(ch, 2)
    if tc:
        tex, p = _strz(b, tc[1], tc[1] + tc[2])
        shader, _ = _strz(b, p, tc[1] + tc[2])
    m["texture"], m["shader"] = clean_texture(tex, shader)
    return m


def _exported(b, ch):
    """2001 demo meshes straight from the 3ds Max exporter (chunks 100-105): 101 vertices (P, uv, u32), 102 normals,
    104 materials ("Material #N:texture"), 105 faces (u16 vertex x3, u16 normal x3, u16 material)."""
    vc, nc, fc, mc = _find(ch, 101), _find(ch, 102), _find(ch, 105), _find(ch, 104)
    if not vc or not fc:
        return None
    nv = struct.unpack_from("<I", b, vc[1])[0]
    nf = struct.unpack_from("<I", b, fc[1])[0]
    nn = struct.unpack_from("<I", b, nc[1])[0] if nc else 0
    if 4 + nv * 24 > vc[2] or 4 + nf * 14 > fc[2] or (nc and 4 + nn * 16 > nc[2]):
        return None
    V = np.frombuffer(b, "<f4", nv * 6, vc[1] + 4).reshape(nv, 6)
    F = np.frombuffer(b, "<u2", nf * 7, fc[1] + 4).reshape(nf, 7).astype(np.int64)
    vi, ni = F[:, 0:3].reshape(-1), F[:, 3:6].reshape(-1)
    if len(vi) and vi.max() >= nv:
        return None
    pos, uv = V[vi, 0:3].copy(), V[vi, 3:5].copy()
    nor = np.tile(np.float32([0, 1, 0]), (len(vi), 1))
    if nc and nn:
        N = np.frombuffer(b, "<f4", nn * 4, nc[1] + 4).reshape(nn, 4)
        nor = N[np.minimum(ni, nn - 1), 0:3].copy()
    tex = ""
    if mc and struct.unpack_from("<I", b, mc[1])[0] > 0:
        name, _ = _strz(b, mc[1] + 20, mc[1] + mc[2])
        tex = name[name.rfind(":") + 1:]
    return {"pos": pos, "nor": nor, "uv": uv, "idx": np.arange(len(vi)).reshape(-1, 3), "texture": clean_texture(tex)[0], "shader": "", "skinned": False}


# ------------------------------------------------------------------ skeleton
def _bones(b, c):
    n = struct.unpack_from("<I", b, c[1])[0]
    p, end, lst = c[1] + 4, c[1] + c[2], []
    for _ in range(n):
        if p >= end:
            break
        a, p = _strz(b, p, end)
        par, p = _strz(b, p, end)
        p += 60
        lst.append([a, par])
    idx = {a.lower(): i for i, (a, _) in enumerate(lst)}
    return [{"name": a, "parent": idx.get(par.lower(), -1) if par else -1, "rot": None, "pos": None} for a, par in lst]


def _quat_mat(q, t):
    """Row-vector bone matrix from a quantized quaternion (i16 / 32767) and a translation (Fmatrix::mk_xform)."""
    x, y, z, w = (float(v) / 32767 for v in q)
    l = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / l, y / l, z / l, w / l
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y))
    m[1, :3] = (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x))
    m[2, :3] = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    m[3, :3] = t
    return m


def _euler_mat(rot, pos):
    """Fmatrix::setXYZi(x, y, z) + position, row vectors (as XraySkeleton.eulerLocal)."""
    cx, sx, cy, sy, cz, sz = math.cos(rot[0]), math.sin(rot[0]), math.cos(rot[1]), math.sin(rot[1]), math.cos(rot[2]), math.sin(rot[2])
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = (cz * cy + sz * sx * sy, sz * cx, -cz * sy + sz * sx * cy)
    m[1, :3] = (-sz * cy + cz * sx * sy, cz * cx, sz * sy + cz * sx * cy)
    m[2, :3] = (cx * sy, -sx, cx * cy)
    m[3, :3] = pos
    return m


def _motions_v2(b, c, nb):
    """MOTIONS (14) of 2001-2003: [(name, [(q, t) of frame 0 per bone])]."""
    sub = chunk_list(b, c[1], c[1] + c[2])
    head = _find(sub, 0)
    count = struct.unpack_from("<I", b, head[1])[0] if head and head[2] >= 4 else len(sub) - 1
    out = []
    for mi in range(1, count + 1):
        s = _find(sub, mi)
        if not s:
            continue
        name, p = _strz(b, s[1], s[1] + s[2])
        frames = struct.unpack_from("<I", b, p)[0]
        p += 4
        if not frames or p + nb * frames * 20 > s[1] + s[2]:
            continue
        keys = []
        for _ in range(nb):
            keys.append((struct.unpack_from("<4h", b, p), struct.unpack_from("<3f", b, p + 8)))
            p += frames * 20
        out.append((name, keys))
    return out


def _tracks_v4(b, p, end, frames, n):
    """Frame 0 of OGF v4 style tracks (MOTIONS2): flags, rotation keys, translation keys."""
    keys = []
    for _ in range(n):
        if p + 1 > end:
            return None, p
        flags = b[p]
        p += 1
        if flags & 2:
            if p + 8 > end:
                return None, p
            q = struct.unpack_from("<4h", b, p)
            p += 8
        else:
            if p + 4 + frames * 8 > end:
                return None, p
            q = struct.unpack_from("<4h", b, p + 4)
            p += 4 + frames * 8
        if flags & 1:
            wide = flags & 4
            nbytes = frames * 3 * (2 if wide else 1)
            if p + 4 + nbytes + 24 > end:
                return None, p
            k0 = struct.unpack_from("<3h" if wide else "<3b", b, p + 4)
            p += 4 + nbytes
            size, init = struct.unpack_from("<3f", b, p), struct.unpack_from("<3f", b, p + 12)
            p += 24
            t = tuple(k0[i] * size[i] + init[i] for i in range(3))
        else:
            if p + 12 > end:
                return None, p
            t = struct.unpack_from("<3f", b, p)
            p += 12
        keys.append((q, t))
    return keys, p


def _motions_v4(b, c, nb):
    out = []
    for cid, off, size in chunk_list(b, c[1], c[1] + c[2]):
        if cid == 0:
            continue
        end = off + size
        name, p = _strz(b, off, end)
        frames = struct.unpack_from("<I", b, p)[0]
        p += 4
        if not frames or frames > 100000:
            continue
        keys, q = _tracks_v4(b, p, end, frames, nb)
        if keys is None or q != end:
            for n in range(1, 513):   # the track count differs from the bone count: find the one that fits exactly
                k2, q2 = _tracks_v4(b, p, end, frames, n)
                if k2 is not None and q2 == end:
                    keys = (k2 + [None] * nb)[:nb]
                    break
        if keys:
            out.append((name, keys))
    return out


def _ik_bind(b, c, bones, hpb):
    """IKDATA of 2003-2004: per bone game_mtl\\0, SBoneShape (112 bytes), SJointIKData (size varies by build), bind
    angles and position, mass, centre of mass. The record size is the one that makes every bone fit exactly."""
    end = c[1] + c[2]
    for K in range(16, 164, 4):
        p, got, ok = c[1], [], True
        for _ in bones:
            _, q = _strz(b, p, end)
            p = q + 112 + K
            if p + 40 > end:
                ok = False
                break
            got.append((struct.unpack_from("<3f", b, p), struct.unpack_from("<3f", b, p + 12)))
            p += 40
        if not ok or p != end or any(not math.isfinite(x) or abs(x) > 1e4 for r, t in got for x in r + t):
            continue
        for bone, (r, t) in zip(bones, got):
            bone["rot"] = (-r[1], -r[0], -r[2]) if hpb else r
            bone["pos"] = t
        return True
    return False


def _world(bones, local):
    n = len(bones)
    world = [None] * n

    def visit(i, depth=0):
        if world[i] is None:
            p = bones[i]["parent"]
            world[i] = local[i] if p < 0 or depth > 256 else local[i] @ visit(p, depth + 1)
        return world[i]
    for i in range(n):
        visit(i)
    return world


def _to_model_space(meshes, world):
    W = np.stack(world)   # (n, 4, 4)
    nb = len(W)
    for m in meshes:
        if not m.get("skinned"):
            continue
        b0 = np.clip(m.pop("b0"), 0, nb - 1)
        p1 = np.einsum("ni,nij->nj", m["pos"].astype(np.float64), W[b0, :3, :3]) + W[b0, 3, :3]
        n1 = np.einsum("ni,nij->nj", m["nor"].astype(np.float64), W[b0, :3, :3])
        if "b1" in m:
            b1 = np.clip(m.pop("b1"), 0, nb - 1)
            w = m.pop("w")[:, None].astype(np.float64)
            p2 = np.einsum("ni,nij->nj", m.pop("pos2").astype(np.float64), W[b1, :3, :3]) + W[b1, 3, :3]
            n2 = np.einsum("ni,nij->nj", m.pop("nor2").astype(np.float64), W[b1, :3, :3])
            p1, n1 = p1 * (1 - w) + p2 * w, n1 * (1 - w) + n2 * w
        m["pos"], m["nor"] = p1.astype(np.float32), n1.astype(np.float32)


def parse(data, child=None, depth=0):
    """-> {version, type, meshes, bones, motions (names), children, missing, bind}. child(name) -> bytes | None reads
    a file next to the model (CHIELDS)."""
    b = bytes(data)
    top = chunk_list(b)
    hc = _find(top, 1)
    if not hc:
        raise OgfOldError("not an OGF file (no header)")
    version, tid = b[hc[1]], b[hc[1] + 1]
    res = {"version": version, "type": TYPES.get(version, {}).get(tid, str(tid)), "meshes": [], "bones": [], "motions": [],
           "children": [], "missing": [], "bind": ""}
    own = _geometry(b, top) or _exported(b, top)
    if own:
        res["meshes"].append(own)
    cc = _find(top, 5)
    if cc and depth < 4:
        n = struct.unpack_from("<I", b, cc[1])[0]
        p = cc[1] + 4
        for _ in range(n):
            nm, p = _strz(b, p, cc[1] + cc[2])
            res["children"].append(nm)
            sub = child(nm) if child else None
            if not sub:
                res["missing"].append(nm)
                continue
            try:
                res["meshes"] += parse(sub, child, depth + 1)["meshes"]
            except (OgfOldError, ValueError, struct.error):
                res["missing"].append(nm)
    emb = _find(top, 17)
    if emb and depth < 4:
        for _, off, size in chunk_list(b, emb[1], emb[1] + emb[2]):
            try:
                res["meshes"] += parse(b[off:off + size], child, depth + 1)["meshes"]
            except (OgfOldError, ValueError, struct.error):
                pass
    bn = _find(top, 13)
    if bn:
        bones = res["bones"] = _bones(b, bn)
        nb = len(bones)
        m2, m1 = _find(top, 26), _find(top, 14)
        motions = []
        try:
            motions = _motions_v4(b, m2, nb) if m2 else _motions_v2(b, m1, nb) if m1 else []
        except (struct.error, IndexError):
            motions = []
        res["motions"] = [n for n, _ in motions]
        ik25 = _find(top, 25)
        ik = ik25 or (None if motions else _find(top, 23))
        if ik and _ik_bind(b, ik, bones, not ik25):
            world = _world(bones, [_euler_mat(x["rot"], x["pos"]) for x in bones])
            res["bind"] = "ik"
        else:
            pick = None
            for rx in (r"^(norm|stand).*idle|^idle|stand", r"idle"):
                pick = next((k for nm, k in motions if re.search(rx, nm, re.I) and not nm.lower().startswith("cr")), None)
                if pick:
                    break
            pick = pick or (motions[0][1] if motions else None)
            local = [_quat_mat(*pick[i]) if pick and i < len(pick) and pick[i] else np.eye(4) for i in range(nb)]
            world = _world(bones, local)
            res["bind"] = "motion" if pick else ""
        if nb and depth == 0:
            _to_model_space(res["meshes"], world)
    if depth == 0:   # children keep their bone data until the top model has put them together
        for m in res["meshes"]:
            for k in ("b0", "b1", "w", "pos2", "nor2"):
                m.pop(k, None)
    res["verts"] = sum(len(m["pos"]) for m in res["meshes"])
    res["tris"] = sum(len(m["idx"]) for m in res["meshes"])
    return res
