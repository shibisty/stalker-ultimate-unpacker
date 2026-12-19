"""OGF writing: a rigid model (MT_SKELETON_RIGID, one bone) - what an item or a physics object of the game is.

Laid out as the games' own items (SoC meshes\\weapons\\bred\\bred.ogf, equipments\\item_fmradio.ogf):
  1 OGF_HEADER (u8 version 4, u8 type 10, u16 shader 0, bbox, bsphere)
  9 OGF_CHILDREN: per texture a child (header type 5 = MT_SKELETON_GEOMDEF_ST; 2 texture/shader; 3 vertices
    OGF_VERTEXFORMAT_FVF_1L = 0x12071980: P, N, T, B, uv, u32 bone = 60 bytes; 4 u16 indices)
  13 OGF_S_BONE_NAMES (u32 count; name, parent, Fobb)
  16 OGF_S_IKDATA (per bone: u32 version 1, game material, SBoneShape (u16 type 1 = box, u16 flags, Fobb, Fsphere,
     Fcylinder), SJointIKData (u32 type, 3 limits, spring, damping, flags, break force, break torque, friction),
     bind rotation, bind position, mass, centre of mass)
  17 OGF_S_USERDATA (optional)"""
import struct

import numpy as np

FVF_1L = 0x12071980
MT_SKELETON_GEOMDEF_ST, MT_SKELETON_RIGID = 5, 10


def _chunk(cid, payload):
    return struct.pack("<II", cid, len(payload)) + payload


def _sz(s):
    return s.encode("cp1251", "replace") + b"\0"


def _bounds(P):
    lo, hi = P.min(0), P.max(0)
    c = (lo + hi) / 2
    r = float(np.linalg.norm(P - c, axis=1).max()) if len(P) else 0.0
    return lo, hi, c, r


def _header(typ, P):
    lo, hi, c, r = _bounds(P)
    return struct.pack("<BBH", 4, typ, 0) + struct.pack("<6f", *lo, *hi) + struct.pack("<4f", *c, r)


def tangents(P, N, UV, F):
    """per-vertex tangent and binormal from the uv layout (Lengyel), orthogonal to the normal"""
    T = np.zeros_like(P)
    B = np.zeros_like(P)
    p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    t0, t1, t2 = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = t1 - t0, t2 - t0
    den = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    k = np.where(np.abs(den) > 1e-12, 1.0 / np.where(den == 0, 1, den), 0.0)[:, None]
    tt = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * k
    bb = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * k
    for j in range(3):
        np.add.at(T, F[:, j], tt)
        np.add.at(B, F[:, j], bb)
    T = T - N * (T * N).sum(1, keepdims=True)
    tl = np.linalg.norm(T, axis=1, keepdims=True)
    fallback = np.cross(N, np.where(np.abs(N[:, 1:2]) < 0.9, [[0, 1, 0]], [[1, 0, 0]]))
    T = np.where(tl > 1e-9, T / np.maximum(tl, 1e-9), fallback / np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-9))
    Bc = np.cross(N, T)
    sign = np.where((Bc * B).sum(1, keepdims=True) < 0, -1.0, 1.0)
    return T, Bc * sign


def _obb(P):
    lo, hi = P.min(0), P.max(0)
    return struct.pack("<9f", 1, 0, 0, 0, 1, 0, 0, 0, 1) + struct.pack("<3f", *((lo + hi) / 2)) + \
        struct.pack("<3f", *np.maximum((hi - lo) / 2, 0.005))


def write_rigid(parts, material="objects\\small_box", mass=5.0, bone="link", userdata=None):
    """parts: [{"pos" (n,3), "nor" (n,3), "uv" (n,2), "idx" (m,3), "texture", "shader"}] in the model's space
    (X-Ray axes) -> OGF bytes"""
    parts = [p for p in parts if len(p["idx"]) and len(p["pos"])]
    if not parts:
        raise ValueError("no geometry")
    allP = np.concatenate([np.asarray(p["pos"], np.float64) for p in parts])
    kids = []
    for k, p in enumerate(parts):
        P = np.asarray(p["pos"], np.float64)
        N = np.asarray(p["nor"], np.float64)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        UV = np.asarray(p["uv"], np.float64)
        F = np.asarray(p["idx"], np.int64).reshape(-1, 3)
        if len(P) > 65535:
            raise ValueError("a part has more than 65535 vertices")
        T, B = tangents(P, N, UV, F)
        v = np.zeros(len(P), np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("t", "<f4", 3), ("b", "<f4", 3),
                                       ("uv", "<f4", 2), ("bone", "<u4")]))
        v["p"], v["n"], v["t"], v["b"], v["uv"] = P, N, T, B, UV
        body = (_chunk(1, _header(MT_SKELETON_GEOMDEF_ST, P))
                + _chunk(2, _sz(p["texture"]) + _sz(p.get("shader") or "models\\model"))
                + _chunk(3, struct.pack("<II", FVF_1L, len(P)) + v.tobytes())
                + _chunk(4, struct.pack("<I", F.size) + F.astype("<u2").tobytes()))
        kids.append(_chunk(k, body))
    lo, hi, c, r = _bounds(allP)
    obb = _obb(allP)
    names = struct.pack("<I", 1) + _sz(bone) + _sz("") + obb
    shape = struct.pack("<HH", 1, 0) + obb + struct.pack("<4f", *c, r) + \
        struct.pack("<8f", *c, 0, 1, 0, float(hi[1] - lo[1]), float(max(hi[0] - lo[0], hi[2] - lo[2]) / 2))
    joint = struct.pack("<I", 0) + struct.pack("<12f", 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1) + \
        struct.pack("<ffIfff", 1, 1, 0, 0, 0, 0)
    ik = struct.pack("<I", 1) + _sz(material) + shape + joint + struct.pack("<3f", 0, 0, 0) + \
        struct.pack("<3f", 0, 0, 0) + struct.pack("<f", mass) + struct.pack("<3f", *c)
    out = (_chunk(1, _header(MT_SKELETON_RIGID, allP)) + _chunk(9, b"".join(kids)) + _chunk(13, names)
           + _chunk(16, ik))
    if userdata:
        out += _chunk(17, _sz(userdata))
    return out
