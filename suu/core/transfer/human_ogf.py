"""Another engine's person (a Biped skeleton: Metro, Cryostasis) as a S.T.A.L.K.E.R. NPC model: the Metro mesh skinned to the game's own stalker skeleton, so the
game's stalker animations (motion refs) drive it and its physics (IK data) are the stalker's.

The Metro human skeleton is a Biped with the same bip01_* names as the stalker's; turned round (Metro people face
-z) its bones' frames match the stalker's (checked on human.skeleton against SoC stalker_bar_security: within 2-3
degrees in the bind pose, 180 degrees about Y before the turn). So:
* the mesh and the bind pose are turned 180 degrees about Y and scaled so the pelvis stands as high as the
  stalker's (the motions carry the stalker's pelvis height);
* the stalker template's bone list, bone boxes, IK records (shapes, joints, masses), motion refs and user data are
  kept; only each bone's bind rotation and position (IK data) are the Metro bone's, local to its parent;
* stalker bones Metro has not (eye_left, eye_right, eyelid_1, jaw_1, bip01_tail) stand where Metro's eyeballs, jaw,
  head and pelvis are; Metro bones the stalker has not (fingers 3-4, twists, spine3, the face, cloak bones) give
  their vertices to the nearest ancestor the stalker has;
* two weights per vertex (SoC's FVF_2L: u16 m0, u16 m1, P, N, T, B, float w (of m1), u, v = 64 bytes)."""
import math
import struct

import numpy as np

from ..ogf_write import _chunk, _header, _sz, tangents

FVF_2L = 0x240E3300
MT_SKELETON_ANIM = 3
STAND_IN = {"eye_left": ("bn_eyeball_l", "bip01_head"), "eye_right": ("bn_eyeball_r", "bip01_head"),
            "eyelid_1": ("bip01_head",), "jaw_1": ("bn_jaw", "bip01_head"), "bip01_tail": ("bip01_pelvis",)}
TURN = np.diag([-1.0, 1.0, -1.0])
TEMPLATE_STALKERS = ("actors\\neytral\\stalker_neytral_balon_1", "actors\\neytral\\stalker_neytral_1",
                     "actors\\neytral\\stalker_neytral_2", "actors\\stalker_neutral\\stalker_neutral_1",
                     "actors\\stalker_neutral\\stalker_neutral_2", "actors\\stalker_neutral\\stalker_neutral_3")


def find_template(game_read):
    """the first stalker model of the target game that reads as a template, or None"""
    for cand in TEMPLATE_STALKERS:
        data = game_read("meshes/" + cand.replace("\\", "/") + ".ogf")
        if data:
            try:
                return read_template(data)
            except (ValueError, struct.error):
                continue
    return None


def _chunks(b, s=0, e=None):
    e = len(b) if e is None else e
    out = []
    while s + 8 <= e:
        c, z = struct.unpack_from("<II", b, s)
        out.append((c & 0x7FFFFFFF, s + 8, z))
        s += 8 + z
    return out


def read_template(data):
    """a stalker OGF -> {"names", "parents", "names_chunk", "ik": [record bytes], "ik_bind_at": [offset in record],
    "tail": [(chunk id, payload)] (user data, motion refs...)}"""
    top = {c: (o, z) for c, o, z in _chunks(data)}
    if 13 not in top or 16 not in top:
        raise ValueError("not a skeleton model")
    o, z = top[13]
    n = struct.unpack_from("<I", data, o)[0]
    p, names, parents = o + 4, [], []
    for _ in range(n):
        e = data.index(b"\0", p)
        names.append(data[p:e].decode("cp1251").lower())
        p = e + 1
        e = data.index(b"\0", p)
        parents.append(data[p:e].decode("cp1251").lower())
        p = e + 1 + 60
    o, z = top[16]
    p, recs, at = o, [], []
    for _ in range(n):
        s = p
        ver = struct.unpack_from("<I", data, p)[0]
        p = data.index(b"\0", p + 4) + 1 + 112 + 4 + 48 + 20 + (4 if ver > 0 else 0)
        at.append(p - s)
        p += 24 + 4 + 12
        recs.append(data[s:p])
    tail = [(c, data[o_:o_ + z_]) for c, o_, z_ in _chunks(data) if c in (17, 19, 24)]
    return {"names": names, "parents": parents, "names_chunk": data[top[13][0]:top[13][0] + top[13][1]],
            "ik": recs, "ik_bind_at": at, "tail": tail}


def euler_xyzi(R):
    """the angles of Fmatrix::setXYZi for a row-vector rotation (ogf_old._euler_mat's inverse)"""
    x = math.asin(max(-1.0, min(1.0, -R[2, 1])))
    if abs(math.cos(x)) > 1e-6:
        y = math.atan2(R[2, 0], R[2, 2])
        z = math.atan2(R[0, 1], R[1, 1])
    else:                                       # gimbal: z folded into y
        y = math.atan2(-R[0, 2], R[0, 0])
        z = 0.0
    return x, y, z


def build(model, tpl, tex_of, shader="models\\model"):
    """model: {"bones": [{"name" (bip01_* as the stalker's), "parent" (name)}], "parts": [{"pos", "nor", "uv", "idx",
    "bones" (n, k) indices into "bones", "weights" (n, k), "texture"}], "world": [4x4 row-vector bind per bone]
    (Metro: made from its bones by foura_model.bind_world when missing), "turn": 3x3 that turns the model to face as
    the stalker's bind does (Metro: 180 degrees about Y; default)}; tpl: read_template; tex_of(texture) -> game
    texture name. -> (OGF bytes, report)"""
    mb = model.get("bones") or []
    if not mb:
        raise ValueError("the model has no skeleton")
    mnames = [b["name"].lower() for b in mb]
    mindex = {n: i for i, n in enumerate(mnames)}
    mparent = [(b["parent"] or "").lower() for b in mb]
    if model.get("world") is not None:
        W = [np.asarray(w, np.float64) for w in model["world"]]
    else:
        from ...plugins.metro.foura_model import bind_world
        W = [np.asarray(w, np.float64) for w in bind_world(mb)]
    turn = np.asarray(model.get("turn", TURN), np.float64)
    # turned round, scaled so the pelvis is as high as the stalker's (0.98 m in SoC; from the template's bind)
    tW = {}
    for i, n in enumerate(mnames):
        m = np.eye(4)
        m[:3, :3] = W[i][:3, :3] @ turn
        m[3, :3] = W[i][3, :3] @ turn
        tW[n] = m
    names, parents = tpl["names"], tpl["parents"]
    sp = _stalker_pelvis_y(tpl)
    mp = tW["bip01_pelvis"][3, 1] if "bip01_pelvis" in tW else 1.0
    s = sp / mp if mp > 0.1 else 1.0
    for n in tW:
        tW[n][3, :3] *= s
    # the stalker bones' bind (model space)
    world = {}
    for n in names:
        src = n if n in tW else next((c for c in STAND_IN.get(n, ()) if c in tW), None)
        if src is None:
            src = parents[names.index(n)] if parents[names.index(n)] in world else None
            world[n] = world[src].copy() if src is not None else np.eye(4)
        else:
            world[n] = tW[src].copy()
            if n in STAND_IN:                   # a stand-in: its place, the head's (or pelvis') frame
                frame = STAND_IN[n][-1]
                if frame in tW:
                    world[n][:3, :3] = tW[frame][:3, :3]
    ik = []
    for k, n in enumerate(names):
        par = parents[k]
        L = world[n] @ np.linalg.inv(world[par]) if par in world else world[n]
        rot = euler_xyzi(L[:3, :3])
        rec = bytearray(tpl["ik"][k])
        struct.pack_into("<3f3f", rec, tpl["ik_bind_at"][k], *rot, *L[3, :3])
        ik.append(bytes(rec))
    # Metro bone -> stalker bone (itself or the nearest ancestor the stalker has)
    sindex = {n: i for i, n in enumerate(names)}
    to_s = np.zeros(len(mnames), np.int64)
    for i, n in enumerate(mnames):
        c, guard = n, 0
        while c not in sindex and guard < 64:
            c = mparent[mindex[c]] if c in mindex and mparent[mindex[c]] else "bip01_pelvis"
            guard += 1
        to_s[i] = sindex.get(c, sindex.get("bip01_pelvis", 0))
    kids, allP, nverts = [], [], 0
    for part in model["parts"]:
        if not len(part["idx"]) or "bones" not in part:
            continue
        P = np.asarray(part["pos"], np.float64) @ turn * s
        N = np.asarray(part["nor"], np.float64) @ turn
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        UV = np.asarray(part["uv"], np.float64)
        F = np.asarray(part["idx"], np.int64).reshape(-1, 3)
        bi = np.asarray(part["bones"], np.int64).reshape(len(P), -1)
        bw = np.asarray(part["weights"], np.float64).reshape(len(P), -1)
        sb = to_s[np.clip(bi, 0, len(to_s) - 1)]
        acc = np.zeros((len(P), len(names)))
        for j in range(sb.shape[1]):
            np.add.at(acc, (np.arange(len(P)), sb[:, j]), bw[:, j])
        order = np.argsort(-acc, axis=1)[:, :2]
        w0 = acc[np.arange(len(P)), order[:, 0]]
        w1 = acc[np.arange(len(P)), order[:, 1]]
        tot = np.maximum(w0 + w1, 1e-9)
        w = np.where(w1 > 1e-4, w1 / tot, 0.0)
        m1 = np.where(w1 > 1e-4, order[:, 1], order[:, 0])
        T, B = tangents(P, N, UV, F)
        v = np.zeros(len(P), np.dtype([("m0", "<u2"), ("m1", "<u2"), ("p", "<f4", 3), ("n", "<f4", 3), ("t", "<f4", 3),
                                       ("b", "<f4", 3), ("w", "<f4"), ("uv", "<f4", 2)]))
        v["m0"], v["m1"], v["p"], v["n"], v["t"], v["b"], v["w"], v["uv"] = order[:, 0], m1, P, N, T, B, w, UV
        body = (_chunk(1, _header(5, P)) + _chunk(2, _sz(tex_of(part["texture"])) + _sz(shader))
                + _chunk(3, struct.pack("<II", FVF_2L, len(P)) + v.tobytes())
                + _chunk(4, struct.pack("<I", F.size) + F.astype("<u2").tobytes()))
        kids.append(_chunk(len(kids), body))
        allP.append(P)
        nverts += len(P)
    if not kids:
        raise ValueError("no skinned geometry")
    allP = np.concatenate(allP)
    out = _chunk(1, _header(MT_SKELETON_ANIM, allP)) + _chunk(9, b"".join(kids)) + _chunk(13, tpl["names_chunk"]) + \
        _chunk(16, b"".join(ik))
    for c, payload in tpl["tail"]:
        out += _chunk(c, payload)
    return out, {"scale": round(float(s), 3), "parts": len(kids), "verts": nverts}


def stalker_world(tpl):
    """{bone: its 4x4 bind in model space} of the stalker template"""
    from ..ogf_old import _euler_mat
    world = {}
    for k, n in enumerate(tpl["names"]):
        rec, at = tpl["ik"][k], tpl["ik_bind_at"][k]
        L = _euler_mat(struct.unpack_from("<3f", rec, at), struct.unpack_from("<3f", rec, at + 12))
        par = tpl["parents"][k]
        world[n] = L @ world[par] if par in world else L
    return world


def _stalker_pelvis_y(tpl):
    """the pelvis' height in the template's bind (its IK chain from the root)"""
    from ..ogf_old import _euler_mat
    world = {}
    for k, n in enumerate(tpl["names"]):
        rec = tpl["ik"][k]
        at = tpl["ik_bind_at"][k]
        rot = struct.unpack_from("<3f", rec, at)
        pos = struct.unpack_from("<3f", rec, at + 12)
        L = _euler_mat(rot, pos)
        par = tpl["parents"][k]
        world[n] = L @ world[par] if par in world else L
        if n == "bip01_pelvis":
            return float(world[n][3, 1]) or 1.0
    return 1.0
