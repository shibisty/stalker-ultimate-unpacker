"""X-Ray OGF v4 models (SoC, CS, CoP, builds from 2004): geometry of all child meshes, textures, bone names."""
import struct

import numpy as np

from . import lzhuf

HEADER, TEXTURE, VERTICES, INDICES, SWIDATA, CHILDREN, S_BONE_NAMES, S_MOTIONS, S_USERDATA, S_DESC, S_MOTION_REFS0, S_MOTION_REFS1 = 1, 2, 3, 4, 6, 9, 13, 14, 17, 18, 19, 24
TYPES = ["NORMAL", "HIERRARHY", "PROGRESSIVE", "SKELETON_ANIM", "SKELETON_GEOMDEF_PM", "SKELETON_GEOMDEF_ST", "LOD", "TREE_ST",
         "PARTICLE_EFFECT", "PARTICLE_GROUP", "SKELETON_RIGID", "TREE_PM"]
# stride -> (position offset, normal offset, uv offset)
LAYOUT = {32: (0, 12, 24), 60: (0, 12, 48), 64: (4, 16, 56), 70: (6, 18, 62), 72: (6, 18, 62), 76: (8, 20, 68),
          # level geometry is not in .ogf (level.geom); 36/40 = tree and lod vertices inside some builds
          }


class OgfError(ValueError):
    pass


def chunks(buf, start=0, end=None):
    end = len(buf) if end is None else end
    out, p = {}, start
    while p + 8 <= end:
        cid, size = struct.unpack_from("<II", buf, p)
        if p + 8 + size > end:
            break
        data = buf[p + 8:p + 8 + size]
        if cid & 0x80000000:
            try:
                data = lzhuf.decompress(data)
            except ValueError:
                data = b""
        out.setdefault(cid & 0x7FFFFFFF, data)
        p += 8 + size
    return out


def _cstr(b, q=0):
    e = b.find(b"\0", q)
    e = len(b) if e < 0 else e
    return b[q:e].decode("cp1251", "replace"), e + 1


def _mesh(ch):
    v, ib = ch[VERTICES], ch[INDICES]
    fmt, n = struct.unpack_from("<II", v, 0)
    stride = (len(v) - 8) // n if n else 0
    if stride not in LAYOUT:
        raise OgfError(f"unsupported vertex format 0x{fmt:x} (stride {stride})")
    po, no, uo = LAYOUT[stride]
    raw = np.frombuffer(v, np.uint8, n * stride, 8).reshape(n, stride)
    f = lambda o, k: np.ascontiguousarray(raw[:, o:o + 4 * k]).view("<f4").reshape(n, k)  # noqa: E731
    ic = struct.unpack_from("<I", ib, 0)[0]
    idx = np.frombuffer(ib, "<u2", ic, 4).astype(np.int32)
    sw = ch.get(SWIDATA)
    if sw is not None and len(sw) >= 28 and struct.unpack_from("<I", sw, 16)[0] > 0:
        # progressive mesh: the index buffer holds every LOD one after another; the first slide is the full detail
        off, ntri = struct.unpack_from("<IH", sw, 20)
        if off + ntri * 3 <= len(idx) and ntri:
            idx = idx[off:off + ntri * 3]
    idx = idx[:len(idx) // 3 * 3].reshape(-1, 3)
    tex = shader = ""
    if TEXTURE in ch:
        tex, q = _cstr(ch[TEXTURE])
        shader, _ = _cstr(ch[TEXTURE], q)
    return {"pos": f(po, 3), "nor": f(no, 3), "uv": f(uo, 2), "idx": idx, "texture": tex, "shader": shader, "skinned": stride != 32}


def _collect(ch, out):
    if VERTICES in ch and INDICES in ch:
        out.append(_mesh(ch))
    if CHILDREN in ch:
        for sub in chunks(ch[CHILDREN]).values():
            _collect(chunks(sub), out)


def parse(data):
    ch = chunks(data)
    if HEADER not in ch or len(ch[HEADER]) < 4:
        raise OgfError("not an OGF file")
    version, mtype = ch[HEADER][0], ch[HEADER][1]
    if version != 4:
        raise OgfError(f"OGF v{version}: only v4 is supported yet")
    meshes = []
    _collect(ch, meshes)
    bones = []
    if S_BONE_NAMES in ch:
        b = ch[S_BONE_NAMES]
        cnt = struct.unpack_from("<I", b, 0)[0]
        q = 4
        try:
            for _ in range(cnt):
                name, q = _cstr(b, q)
                parent, q = _cstr(b, q)
                q += 60
                bones.append((name, parent))
        except Exception:  # noqa: BLE001
            pass
    refs = []
    if S_MOTION_REFS0 in ch:
        refs = [r for r in _cstr(ch[S_MOTION_REFS0])[0].split(",") if r]
    elif S_MOTION_REFS1 in ch:
        b = ch[S_MOTION_REFS1]
        q = 4
        for _ in range(struct.unpack_from("<I", b, 0)[0]):
            s, q = _cstr(b, q)
            refs.append(s)
    userdata = _cstr(ch[S_USERDATA])[0] if S_USERDATA in ch else ""
    return {"version": version, "type": TYPES[mtype] if mtype < len(TYPES) else str(mtype), "meshes": meshes, "bones": bones,
            "motion_refs": refs, "userdata": userdata, "has_motions": S_MOTIONS in ch,
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}
