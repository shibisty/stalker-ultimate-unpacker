"""OGF (SoC / CS / CoP v4) -> SDK .object (ActorEditor's format), skeletons included: the way back of what the
SDK exports, for decompiling a game's meshes/ into rawdata/objects/.

What an .object of a skinned model holds (plugins/Shared: EditObjectIO.cpp, bone.cpp, EditMeshIO.cpp):
  0x0903 flags (eoDynamic), 0x0910 meshes, 0x0907 surfaces, 0x0921 bones (a chunk per bone: 1 version u16 2,
  2 name / parent / weight map name, 3 rest offset, rest rotation (XYZ, as OGF's setXYZi), rest length,
  then 2 name again, 4 game material, 5 shape (112 bytes), 8 IK flags, 6 joint (type, 3 x (limit min, max,
  spring, damping), spring, damping), 9 break force / torque, 0x10 friction, 7 mass + centre of mass),
  0x0924 motion references, 0x0920 actor transform (dynamic objects), 0x0912 class script = the OGF's user data.
A mesh's weights: one vmap per bone (type 1, dim 1, named as the bone's weight map), every vertex referring to its
uv and its weights (vmap refs: count, then (vmap, index) pairs).

From the OGF: bone names / parents (chunk 13), per bone the IK data (16: version, material, shape, joint - its
limits written swapped and negated for ODE, undone here -, bind rotation and position = the rest pose, mass,
centre), vertices with 1-4 bone links (strides 60 / 64 / 70 / 76), user data (17), motion refs (19 / 24)."""
import re
import struct

import numpy as np

from . import ogf, sdk
from .sdk import EMESH, FACE, chunk, sz

EOBJ_BONES2, EOBJ_SMOTIONS2, EOBJ_ACTORTRANSFORM = 0x0921, 0x0924, 0x0920
S_IKDATA = 16
VMT_UV, VMT_WEIGHT = 0, 1


def _links(raw, stride):
    """per vertex: positions, normals, uv, bones (n, 4) and weights (n, 4) of a skinned OGF vertex buffer"""
    n = len(raw)
    f = lambda o, k: np.ascontiguousarray(raw[:, o:o + 4 * k]).view("<f4").reshape(n, k)  # noqa: E731
    u16 = lambda o, k: np.ascontiguousarray(raw[:, o:o + 2 * k]).view("<u2").reshape(n, k).astype(np.int64)  # noqa: E731
    B = np.zeros((n, 4), np.int64)
    W = np.zeros((n, 4), np.float64)
    if stride == 60:                       # 1 link: P N T B uv, u32 bone
        P, N, UV = f(0, 3), f(12, 3), f(48, 2)
        B[:, 0] = np.ascontiguousarray(raw[:, 56:60]).view("<u4").reshape(n)
        W[:, 0] = 1
    elif stride == 64:                     # 2 links: u16 b0 b1, P N T B, w (of b1), uv
        B[:, :2] = u16(0, 2)
        P, N, UV = f(4, 3), f(16, 3), f(56, 2)
        w = f(52, 1)[:, 0]
        W[:, 0], W[:, 1] = 1 - w, w
    elif stride == 70:                     # 3 links: u16 b0..b2, P N T B, w0 w1, uv
        B[:, :3] = u16(0, 3)
        P, N, UV = f(6, 3), f(18, 3), f(62, 2)
        w = f(54, 2)
        W[:, 0], W[:, 1] = w[:, 0], w[:, 1]
        W[:, 2] = 1 - w.sum(1)
    elif stride == 76:                     # 4 links: u16 b0..b3, P N T B, w0 w1 w2, uv
        B[:, :4] = u16(0, 4)
        P, N, UV = f(8, 3), f(20, 3), f(68, 2)
        w = f(56, 3)
        W[:, :3] = w
        W[:, 3] = 1 - w.sum(1)
    else:
        raise ogf.OgfError(f"vertex stride {stride} is not a skinned one")
    return P, N, UV, B, W


def _meshes(ch, out):
    if ogf.VERTICES in ch and ogf.INDICES in ch:
        v, ib = ch[ogf.VERTICES], ch[ogf.INDICES]
        _fmt, n = struct.unpack_from("<II", v, 0)
        stride = (len(v) - 8) // n if n else 0
        raw = np.frombuffer(v, np.uint8, n * stride, 8).reshape(n, stride)
        if stride == 32:
            fl = lambda o, k: np.ascontiguousarray(raw[:, o:o + 4 * k]).view("<f4").reshape(n, k)  # noqa: E731
            P, N, UV = fl(0, 3), fl(12, 3), fl(24, 2)
            B, W = np.zeros((n, 4), np.int64), np.zeros((n, 4))
            W[:, 0] = 1
            skinned = False
        else:
            P, N, UV, B, W = _links(raw, stride)
            skinned = True
        ic = struct.unpack_from("<I", ib, 0)[0]
        idx = np.frombuffer(ib, "<u2", ic, 4).astype(np.int64)
        sw = ch.get(ogf.SWIDATA)
        if sw is not None and len(sw) >= 28 and struct.unpack_from("<I", sw, 16)[0] > 0:
            off, ntri = struct.unpack_from("<IH", sw, 20)
            if off + ntri * 3 <= len(idx) and ntri:
                idx = idx[off:off + ntri * 3]
        tex = shader = ""
        if ogf.TEXTURE in ch:
            tex, q = ogf._cstr(ch[ogf.TEXTURE])
            shader, _ = ogf._cstr(ch[ogf.TEXTURE], q)
        out.append({"pos": P, "nor": N, "uv": UV, "bones": B, "weights": W, "skinned": skinned,
                    "idx": idx[:len(idx) // 3 * 3].reshape(-1, 3), "texture": tex, "shader": shader})
    if ogf.CHILDREN in ch:
        for sub in ogf.chunks(ch[ogf.CHILDREN]).values():
            _meshes(ogf.chunks(sub), out)


def _bones(ch):
    """[{"name", "parent", "material", "shape" (112 bytes), "joint", "rot", "pos", "mass", "com"}]"""
    out = []
    b = ch.get(ogf.S_BONE_NAMES)
    if not b:
        return out
    cnt = struct.unpack_from("<I", b, 0)[0]
    q = 4
    for _ in range(cnt):
        name, q = ogf._cstr(b, q)
        parent, q = ogf._cstr(b, q)
        q += 60
        out.append({"name": name.lower(), "parent": parent.lower(), "material": "default_object",
                    "shape": bytes(112), "joint": None, "rot": (0.0, 0.0, 0.0), "pos": (0.0, 0.0, 0.0),
                    "mass": 10.0, "com": (0.0, 0.0, 0.0)})
    ik = ch.get(S_IKDATA)
    if ik:
        q = 0
        for bone in out:
            ver = struct.unpack_from("<I", ik, q)[0]
            q += 4
            bone["material"], q = ogf._cstr(ik, q)
            bone["shape"] = bytes(ik[q:q + 112])
            q += 112
            jt = struct.unpack_from("<I", ik, q)[0]
            lim = struct.unpack_from("<12f", ik, q + 4)
            spring, damp, flags, bf, bt = struct.unpack_from("<ffIff", ik, q + 52)
            q += 72
            fr = 0.0
            if ver > 0:
                fr = struct.unpack_from("<f", ik, q)[0]
                q += 4
            bone["joint"] = {"type": jt, "limits": [(-lim[k * 4 + 1], -lim[k * 4], lim[k * 4 + 2], lim[k * 4 + 3])
                                                    for k in range(3)],
                             "spring": spring, "damping": damp, "flags": flags, "break": (bf, bt), "friction": fr}
            bone["rot"] = struct.unpack_from("<3f", ik, q)
            bone["pos"] = struct.unpack_from("<3f", ik, q + 12)
            bone["mass"] = struct.unpack_from("<f", ik, q + 24)[0]
            bone["com"] = struct.unpack_from("<3f", ik, q + 28)
            q += 40
    return out


def _bone_chunk(b):
    j = b["joint"] or {"type": 0, "limits": [(0.0, 0.0, 1.0, 1.0)] * 3, "spring": 1.0, "damping": 1.0, "flags": 0,
                       "break": (0.0, 0.0), "friction": 0.0}
    out = [chunk(0x0001, struct.pack("<H", 2)),
           chunk(0x0002, sz(b["name"]) + sz(b["parent"]) + sz(b["name"])),
           chunk(0x0003, struct.pack("<3f3ff", *b["pos"], *b["rot"], 0.1)),
           chunk(0x0002, sz(b["name"])),
           chunk(0x0004, sz(b["material"] or "default_object")),
           chunk(0x0005, b["shape"][:112].ljust(112, b"\0")),
           chunk(0x0008, struct.pack("<I", j["flags"])),
           chunk(0x0006, struct.pack("<I", j["type"]) + b"".join(struct.pack("<4f", *lm) for lm in j["limits"])
                 + struct.pack("<ff", j["spring"], j["damping"])),
           chunk(0x0009, struct.pack("<ff", *j["break"])),
           chunk(0x0010, struct.pack("<f", j["friction"])),
           chunk(0x0007, struct.pack("<f3f", b["mass"], *b["com"]))]
    return b"".join(out)


def _mesh_chunk(name, m, surf_name, bone_names):
    """one OGF child as an .object mesh with its uv vmap and a weight vmap per bone it uses"""
    pos = np.ascontiguousarray(m["pos"], "<f4")
    faces = m["idx"]
    n, nf = len(pos), len(faces)
    f = np.zeros(nf, FACE)
    for k in range(3):
        f[f"p{k}"] = faces[:, k]
        f[f"r{k}"] = faces[:, k]
    # vmaps: 0 = uv; then one per bone used
    used = sorted({int(x) for x in np.unique(m["bones"][m["weights"] > 1e-4])}) if m["skinned"] else []
    vm_of = {bi: 1 + k for k, bi in enumerate(used)}
    per_vm = {bi: ([], []) for bi in used}            # bone -> (weights, vertex indices)
    refs = bytearray()
    for v in range(n):
        pairs = [(0, v)]
        if m["skinned"]:
            ws = {}
            for j in range(4):                 # a bone named twice (2 links to one bone): its weights add up
                w = m["weights"][v, j]
                if w > 1e-4:
                    bi = int(m["bones"][v, j])
                    ws[bi] = ws.get(bi, 0.0) + float(w)
            for bi, w in ws.items():
                lst = per_vm[bi]
                pairs.append((vm_of[bi], len(lst[0])))
                lst[0].append(w)
                lst[1].append(v)
        refs += struct.pack("<B", len(pairs)) + b"".join(struct.pack("<ii", a, c) for a, c in pairs)
    vms = [sz("Texture") + struct.pack("<BBBI", 2, 0, VMT_UV, n) + np.ascontiguousarray(m["uv"], "<f4").tobytes()
           + np.arange(n, dtype="<i4").tobytes()]
    for bi in used:
        w, vi = per_vm[bi]
        nm = bone_names[bi] if bi < len(bone_names) else f"bone_{bi}"
        vms.append(sz(nm) + struct.pack("<BBBI", 1, 0, VMT_WEIGHT, len(w)) + np.asarray(w, "<f4").tobytes()
                   + np.asarray(vi, "<i4").tobytes())
    nr = np.asarray(m["nor"], np.float32)[faces.reshape(-1)].copy()
    nr[:, 0] *= -1
    nr[:, 2] *= -1
    ids = np.arange(nf, dtype="<i4")
    out = [chunk(EMESH["version"], struct.pack("<H", 0x11)), chunk(EMESH["name"], sz(name)),
           chunk(EMESH["bbox"], struct.pack("<6f", *pos.min(0), *pos.max(0))), chunk(EMESH["flags"], b"\x01"),
           chunk(EMESH["bop"], struct.pack("<ii", 0, 0)),
           chunk(EMESH["verts"], struct.pack("<I", n) + pos.tobytes()),
           chunk(EMESH["faces"], struct.pack("<I", nf) + f.tobytes()),
           chunk(EMESH["sg"], np.zeros(nf, "<u4").tobytes()),
           chunk(EMESH["normals"], nr.astype("<f4").tobytes()),
           chunk(EMESH["vmrefs"], struct.pack("<I", n) + bytes(refs)),
           chunk(EMESH["sface"], struct.pack("<H", 1) + sz(surf_name) + struct.pack("<I", nf) + ids.tobytes()),
           chunk(EMESH["vmaps2"], struct.pack("<I", len(vms)) + b"".join(vms))]
    return b"".join(out)


def convert(data):
    """OGF bytes -> (.object bytes, kind) or (None, why)"""
    try:
        ch = ogf.chunks(data)
        if ogf.HEADER not in ch or ch[ogf.HEADER][0] != 4:
            return None, "not OGF v4"
        mtype = ch[ogf.HEADER][1]
        kind = ogf.TYPES[mtype].lower() if mtype < len(ogf.TYPES) else str(mtype)
        meshes = []
        _meshes(ch, meshes)
        bones = _bones(ch)
    except (ogf.OgfError, ValueError, IndexError, struct.error) as e:
        return None, f"not read: {e}"
    if not meshes:
        return None, "no geometry"
    if any(m["skinned"] for m in meshes) and not bones:
        return None, "skinned without bones"
    names = [b["name"] for b in bones]
    surfaces, sidx, ms = [], {}, []
    for k, m in enumerate(meshes):
        key = (m["texture"], m["shader"])
        if key not in sidx:
            sidx[key] = len(surfaces)
            stem = re.sub(r"[^0-9A-Za-z_]+", "_", (m["texture"] or "surface").rsplit("\\", 1)[-1])
            surfaces.append({"name": f"{stem}_{len(surfaces)}", "shader": m["shader"] or "models\\model",
                             "xrlc": "default", "gamemtl": "default_object", "texture": m["texture"]})
        ms.append(chunk(k, _mesh_chunk(f"mesh_{k}", m, surfaces[sidx[key]]["name"], names)))
    dynamic = bool(bones)
    body = [chunk(sdk.EOBJ_VERSION, struct.pack("<H", 0x10)),
            chunk(sdk.EOBJ_CLASSSCRIPT, sz(ogf._cstr(ch[ogf.S_USERDATA])[0] if ogf.S_USERDATA in ch else "")),
            chunk(sdk.EOBJ_LODS, b"\0"),
            chunk(sdk.EOBJ_FLAGS, struct.pack("<I", sdk.EO_DYNAMIC if dynamic else 0)),
            chunk(sdk.EOBJ_MESHES, b"".join(ms))]
    sf = [struct.pack("<I", len(surfaces))]
    for s in surfaces:
        sf.append(sz(s["name"]) + sz(s["shader"]) + sz(s["xrlc"]) + sz(s["gamemtl"]) + sz(s["texture"]) +
                  sz("Texture") + struct.pack("<III", 0, sdk.FVF_XYZ_NORMAL_TEX1, 1))
    body.append(chunk(sdk.EOBJ_SURFACES3, b"".join(sf)))
    if bones:
        body.append(chunk(EOBJ_BONES2, b"".join(chunk(k, _bone_chunk(b)) for k, b in enumerate(bones))))
        refs = []
        if ogf.S_MOTION_REFS0 in ch:
            refs = [r for r in ogf._cstr(ch[ogf.S_MOTION_REFS0])[0].split(",") if r]
        elif ogf.S_MOTION_REFS1 in ch:
            b = ch[ogf.S_MOTION_REFS1]
            q = 4
            for _ in range(struct.unpack_from("<I", b, 0)[0]):
                s_, q = ogf._cstr(b, q)
                refs.append(s_)
        if refs:
            body.append(chunk(EOBJ_SMOTIONS2, sz(",".join(refs))))
        body.append(chunk(EOBJ_ACTORTRANSFORM, struct.pack("<6f", 0, 0, 0, 0, 0, 0)))
    return chunk(sdk.EOBJ_BODY, b"".join(body)), kind
