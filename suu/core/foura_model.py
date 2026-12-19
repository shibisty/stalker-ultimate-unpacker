"""4A Engine (Metro) models, ported from gmvjs `@gmvjs/4a` model.ts / config.ts.

meshes/<...>.model, .mesh, .skeleton - chunk streams (u32 id, u32 size):
  .model  0x01 header, 0x09 meshes (nested 0, 1, 2...: 0x02 "texture\\0shader\\0material\\0surface", 0x03 or 0x05 vertices,
          then u16 indices), 0x10 skinned: u32 LOD count + mesh names (comma-separated) -> meshes/<name>.mesh,
          0x14 skeleton name, 0x0f Last Light / Redux LODs (each a model in its chunk 0), 0x18 embedded skeleton
          (inline config), 0x20 presets.
  0x03    static: u32 type, u32 count, 32-byte vertices: position f32 x3, normal / tangent / binormal D3DCOLOR, uv f32 x2
  0x05    skinned: u8 n, n skeleton bone numbers, n x 60 bytes (bone OBBs), u32 count, 32-byte vertices: position s16 x3
          / 2720 (+ s16), normal, tangent, binormal, u8 x4 bones (table index x 3), u8 x4 weights, uv s16 x2 / 2048
  .skeleton  0x0d: u32 crc, u16 bone count; bone: name\\0, parent\\0, angles f32 x3, position f32 x3, u16;
             0x13 motion folders. Rotation = Ry(y) Rx(x) Rz(z); left-handed, Y up.
  .skeleton.bin (Last Light / Redux): u8 flags, chunk 1 data (u32 version, crc, facefx, motions, u32 bones, 38 bytes
             each: name, parent (string numbers), q xyzw, t xyz, u16), chunk 2 string table.
Vertices are in the bind pose already."""
import re
import struct

import numpy as np

COLLISION_RE = re.compile(r"^collision", re.I)
HIDDEN_TEX_RE = re.compile(r"^\$|^light\\", re.I)


def chunk_list(u):
    out, p = [], 0
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > len(u):
            break
        out.append((cid, u[p + 8:p + 8 + size]))
        p += 8 + size
    return out


def _find(chunks, cid):
    return next((d for c, d in chunks if c == cid), None)


def _cstrs(u):
    return bytes(u).decode("cp1251", "replace").split("\0")


def _nrm(raw):
    """(n, 4) D3DCOLOR bytes (b g r a) -> unit normals x y z"""
    n = raw[:, [2, 1, 0]].astype(np.float32) / 255 * 2 - 1
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


STATIC = np.dtype([("p", "<f4", 3), ("n", "u1", 4), ("t", "u1", 4), ("b", "u1", 4), ("uv", "<f4", 2)])
SKINNED = np.dtype([("p", "<i2", 4), ("n", "u1", 4), ("t", "u1", 4), ("b", "u1", 4), ("bi", "u1", 4), ("w", "u1", 4),
                    ("uv", "<i2", 2)])


def parse_meshes(c9):
    """chunk 0x09 -> [part]: {"texture", "shader", "material", "surface", "pos", "nor", "uv", "idx", "bones"?, "weights"?}"""
    out = []
    for _cid, m in chunk_list(c9):
        sub = chunk_list(m)
        ids = [c for c, _d in sub]
        vk = next((k for k, c in enumerate(ids) if c in (3, 5)), -1)
        if vk < 0 or vk + 1 >= len(sub):
            continue
        tx = _find(sub, 2)
        names = (_cstrs(tx) if tx is not None else []) + ["", "", "", ""]
        part = {"texture": names[0], "shader": names[1], "material": names[2],
                "surface": names[3] if re.match(r"^[\w.\\/-]+$", names[3] or "") else ""}
        vc, vd = sub[vk]
        if vc == 3:
            n = struct.unpack_from("<I", vd, 4)[0]
            n = min(n, (len(vd) - 8) // 32)
            v = np.frombuffer(vd, STATIC, n, 8)
            part.update(pos=v["p"].astype(np.float32), nor=_nrm(v["n"]), uv=v["uv"].astype(np.float32))
        else:
            nb = vd[0]
            remap = np.frombuffer(vd, np.uint8, nb, 1).astype(np.int32)
            base = 1 + nb * 61
            n = struct.unpack_from("<I", vd, base)[0]
            n = min(n, (len(vd) - base - 4) // 32)
            v = np.frombuffer(vd, SKINNED, n, base + 4)
            bi = np.minimum(v["bi"].astype(np.int32) // 3, max(nb - 1, 0))
            w = v["w"].astype(np.float32)
            ws = w.sum(1, keepdims=True)
            w = np.where(ws > 0, w / np.maximum(ws, 1), np.array([[1.0, 0, 0, 0]], np.float32))
            part.update(pos=v["p"][:, :3].astype(np.float32) / 2720, nor=_nrm(v["n"]),
                        uv=v["uv"].astype(np.float32) / 2048, bones=remap[bi] if nb else np.zeros_like(bi), weights=w)
        ib = sub[vk + 1][1]
        c1, c2 = struct.unpack_from("<HH", ib, 0)
        mx = (len(ib) - 4) // 2
        ni = min(c1 * 3 if c2 else mx, mx)
        idx = np.frombuffer(ib, "<u2", ni, 4).astype(np.int64)
        idx[idx >= len(part["pos"])] = 0
        part["idx"] = idx[:len(idx) // 3 * 3].reshape(-1, 3)
        out.append(part)
    return out


# ---------------------------------------------------------------- skeletons
def parse_skeleton(u):
    """.skeleton (Metro 2033) -> (bones [{"name", "parent", "rot", "pos"}], crc, motion folders)"""
    ch = chunk_list(u)
    c = _find(ch, 0x0D)
    if c is None:
        raise ValueError("4A .skeleton: no bones chunk")
    crc = struct.unpack_from("<I", c, 0)[0]
    n = struct.unpack_from("<H", c, 4)[0]
    bones, p = [], 6

    def sz():
        nonlocal p
        e = c.index(b"\0", p)
        s = bytes(c[p:e]).decode("cp1251", "replace")
        p = e + 1
        return s
    for _ in range(n):
        if p >= len(c):
            break
        name, parent = sz(), sz()
        rot = struct.unpack_from("<3f", c, p)
        pos = struct.unpack_from("<3f", c, p + 12)
        p += 26
        bones.append({"name": name, "parent": parent, "rot": rot, "pos": pos})
    m = _find(ch, 0x13)
    folders = [x.strip().lower().replace("\\", "/") for x in (_cstrs(m)[0] if m is not None else "").split(",") if x.strip()]
    return bones, crc, folders


def parse_skeleton_bin(u):
    """.skeleton.bin (Last Light / Redux) -> (bones [{"name", "parent", "q", "pos"}], crc, motion folders, locators)"""
    if len(u) < 30 or not (u[0] & 4) or struct.unpack_from("<I", u, 1)[0] != 1:
        raise ValueError("4A .skeleton.bin: unknown format")
    size = struct.unpack_from("<I", u, 5)[0]
    at = 9
    if at + size + 12 > len(u) or struct.unpack_from("<I", u, at + size)[0] != 2:
        raise ValueError("4A .skeleton.bin: no string table")
    st = at + size + 8
    count = struct.unpack_from("<I", u, st)[0]
    strs, p = [], st + 4
    while len(strs) < count and p < len(u):
        e = u.find(b"\0", p)
        e = len(u) if e < 0 else e
        strs.append(bytes(u[p:e]).decode("latin1"))
        p = e + 1

    def s_(o):
        i = struct.unpack_from("<I", u, o)[0]
        if i >= len(strs):
            raise ValueError("4A .skeleton.bin: bad string")
        return strs[i]
    crc = struct.unpack_from("<I", u, at + 4)[0]
    motions = s_(at + 12)
    n = struct.unpack_from("<I", u, at + 16)[0]
    bones = []
    for i in range(n):
        q = at + 20 + i * 38
        f = struct.unpack_from("<7f", u, q + 8)
        bones.append({"name": s_(q), "parent": s_(q + 4), "q": f[:4], "pos": f[4:]})
    locs, lp = [], at + 20 + n * 38
    nl = struct.unpack_from("<I", u, lp)[0] if lp + 4 <= at + size else 0
    lp += 4
    if nl < 4096 and lp + nl * 37 <= at + size:
        try:
            for i in range(nl):
                q = lp + i * 37
                f = struct.unpack_from("<7f", u, q + 8)
                locs.append({"name": s_(q), "parent": s_(q + 4), "q": f[:4], "pos": f[4:]})
        except ValueError:
            locs = []
    folders = [x.strip().lower().replace("\\", "/") for x in motions.split(",") if x.strip()]
    return bones, crc, folders, locs


_BASE = {"u8": 1, "s8": 1, "bool": 1, "bool8": 1, "u16": 2, "s16": 2, "u32": 4, "s32": 4, "fp32": 4, "u64": 8, "s64": 8,
         "vec2f": 8, "vec3f": 12, "vec4f": 16, "vec2i": 8, "vec3i": 12, "vec4i": 16, "vec4s16": 8, "matrix": 64,
         "matrix_43": 48, "stringz": 4}
_FMT = {"u8": "<B", "bool": "<B", "bool8": "<B", "s8": "<b", "u16": "<H", "s16": "<h", "u32": "<I", "s32": "<i",
        "fp32": "<f", "u64": "<Q", "s64": "<q"}


def parse_inline_config(u, start=0):
    """A 4A inline binary config (with field names and types) -> [(name, type, value)] trees: sections' values are
    lists of such nodes."""
    def cstr(p):
        e = u.find(b"\0", p)
        e = len(u) if e < 0 else e
        return bytes(u[p:e]).decode("cp1251", "replace"), e + 1

    def base(t, p):
        if t in _FMT:
            return struct.unpack_from(_FMT[t], u, p)[0]
        n = _BASE[t] // (2 if t.endswith("s16") else 4)
        f = "<%dh" % n if t.endswith("s16") else "<%di" % n if t.endswith("i") else "<%df" % n
        return list(struct.unpack_from(f, u, p))

    def section(p, depth):
        if depth > 64 or p + 9 > len(u):
            raise ValueError("4A config: broken section")
        size = struct.unpack_from("<I", u, p + 4)[0]
        end = p + 8 + size
        if end > len(u):
            raise ValueError("4A config: section past the end")
        name, q = cstr(p + 9)
        return (name, "section", fields(q, end, depth)), end

    def fields(p, end, depth):
        out, count = [], -1
        while p < end:
            if count == 0:
                break
            if count > 0:
                n_, p = section(p, depth + 1)
                out.append(n_)
                count -= 1
                continue
            name, q = cstr(p)
            typ, p = cstr(q)
            if typ == "stringz":
                s, p = cstr(p)
                out.append((name, typ, s))
                continue
            if typ == "array":
                n_, p = section(p, depth + 1)
                out.append((name, typ, n_[2]))
                continue
            if typ.endswith("_array"):
                t = typ[:-6]
                sz = _BASE.get(t)
                if not sz:
                    raise ValueError(f"4A config: unknown type {typ}")
                n = struct.unpack_from("<I", u, p)[0]
                vals = []
                for i in range(n):
                    v = base(t, p + 4 + i * sz)
                    vals.extend(v if isinstance(v, list) else [v])
                out.append((name, typ, vals))
                p += 4 + n * sz
                continue
            sz = _BASE.get(typ)
            if not sz:
                raise ValueError(f"4A config: unknown type {typ}")
            v = base(typ, p)
            out.append((name, typ, v))
            p += sz
            if name == "count" and typ == "u32":
                count = v
        return out
    out, p = [], start
    while p + 9 <= len(u):
        n_, p = section(p, 0)
        out.append(n_)
    return out


def _cfg(nodes, name):
    return next((n for n in nodes if n[0] == name), None)


def parse_embedded_skeleton(u):
    """chunk 0x18 of a Last Light / Redux .model -> (bones, crc, motion folders, locators)"""
    root = parse_inline_config(u, 1)
    if not root:
        raise ValueError("4A skeleton: empty config")
    top = root[0][2]
    crc = int((_cfg(top, "crc") or (0, 0, 0))[2] or 0)
    motions = str((_cfg(top, "motions") or (0, 0, ""))[2] or "")

    def recs(key):
        out = []
        sec = _cfg(top, key)
        for s in (sec[2] if sec else []):
            if s[1] != "section":
                continue
            r = s[2]
            out.append({"name": str((_cfg(r, "name") or (0, 0, ""))[2]), "parent": str((_cfg(r, "parent") or (0, 0, ""))[2]),
                        "q": tuple((_cfg(r, "q") or (0, 0, [0, 0, 0, 1]))[2]),
                        "pos": tuple((_cfg(r, "t") or (0, 0, [0, 0, 0]))[2])})
        return out
    folders = [x.strip().lower().replace("\\", "/") for x in motions.split(",") if x.strip()]
    return recs("bones"), crc, folders, recs("locators")


def bone_local(b):
    """a bone's local 4x4 (row-vector convention: translation in the last row)"""
    m = np.eye(4)
    if "q" in b:
        x, y, z, w = b["q"]
        x, y, z = -x, -y, -z                     # the stored quaternion is the conjugate (row-vector engine)
        ln = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
        x, y, z, w = x / ln, y / ln, z / ln, w / ln
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
                      [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
                      [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]])   # columns of gmvjs' col-major
    else:
        x, y, z = b["rot"]
        cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
        Rc = np.array([[cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx],
                       [cx * sz, cx * cz, -sx],
                       [-sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx]])      # Ry Rx Rz, column vectors
        R = Rc.T
    m[:3, :3] = R                               # row-vector: v' = v @ R
    m[3, :3] = b["pos"]
    return m


def bind_world(bones):
    """[bone] -> world 4x4 (row-vector) per bone, parents resolved by name"""
    index = {b["name"]: i for i, b in enumerate(bones)}
    world = [None] * len(bones)

    def visit(i, depth=0):
        if world[i] is not None:
            return world[i]
        loc = bone_local(bones[i])
        p = index.get(bones[i]["parent"])
        world[i] = loc @ visit(p, depth + 1) if p is not None and p != i and depth < 256 else loc
        return world[i]
    for i in range(len(bones)):
        visit(i)
    return world


# ---------------------------------------------------------------- presets
def parse_presets(u):
    """chunk 0x20 -> [{"name", "voice", "overrides": {surface: (texture, shader)}}]"""
    out, p = [], 0

    def s_():
        nonlocal p
        e = u.index(b"\0", p)
        v = bytes(u[p:e]).decode("cp1251", "replace")
        p = e + 1
        return v

    def u16():
        nonlocal p
        v = struct.unpack_from("<H", u, p)[0]
        p += 2
        return v
    try:
        for _ in range(u16()):
            name = s_()
            s_()
            voice = s_()
            ov = {}
            for _k in range(u16()):
                sf, tx, sh = s_(), s_(), s_()
                ov[sf.lower()] = (tx, sh)
            out.append({"name": name, "voice": voice, "overrides": ov})
    except (ValueError, struct.error):
        pass
    return out


# ---------------------------------------------------------------- models
def read_model(u, read, self_path=None):
    """.model bytes; read(rel path under meshes/ with extension) -> bytes or None.
    -> {"parts", "bones", "skeleton_crc", "motion_folders", "skeleton_name", "mesh_names", "missing", "presets",
        "locators"}"""
    top = chunk_list(u)
    res = {"parts": [], "bones": None, "skeleton_crc": 0, "motion_folders": [], "skeleton_name": "", "mesh_names": [],
           "missing": [], "presets": [], "locators": []}
    m9 = _find(top, 9)
    if m9 is not None:
        res["parts"] += parse_meshes(m9)
    lods = _find(top, 0x0F)
    if lods is not None and not res["parts"]:
        l0 = chunk_list(lods)
        inner = _find(chunk_list(l0[0][1]), 0) if l0 else None
        if inner is not None:
            sub = read_model(inner, read)
            res["parts"] += sub["parts"]
            res["missing"] += sub["missing"]
            res["mesh_names"] += sub["mesh_names"]
            if sub["bones"] and not res["bones"]:
                for k in ("bones", "skeleton_crc", "motion_folders", "locators", "skeleton_name"):
                    res[k] = sub[k]
    emb = _find(top, 0x18)
    if emb is not None and not res["bones"]:
        try:
            res["bones"], res["skeleton_crc"], res["motion_folders"], res["locators"] = parse_embedded_skeleton(emb)
            res["skeleton_name"] = "(embedded)"
        except (ValueError, struct.error, KeyError) as e:
            res["missing"].append(f"skeleton: {e}")
    c2 = _find(top, 2)
    if not res["parts"] and c2 is not None and not any(c in (0x0F, 0x10, 0x14) for c, _d in top) and self_path:
        res["missing"].append(self_path + ".sftmdl_pc")          # cloth: its shape is not read yet
    pre = _find(top, 0x20)
    if pre is not None:
        res["presets"] = parse_presets(pre)
    sk, names = _find(top, 0x14), _find(top, 0x10)
    if sk is not None:
        res["skeleton_name"] = _cstrs(sk)[0]
    if names is not None and len(names) > 4:
        lod0 = next((s for s in _cstrs(names[4:]) if s), "")
        res["mesh_names"] = [s.strip() for s in lod0.split(",") if s.strip()]
        for nm in res["mesh_names"]:
            rel = nm.lower().replace("\\", "/") + ".mesh"
            mu = read(rel)
            if not mu:
                res["missing"].append(rel)
                continue
            c9 = _find(chunk_list(mu), 9)
            if c9 is not None:
                res["parts"] += parse_meshes(c9)
    if res["skeleton_name"] and not res["bones"] and res["skeleton_name"] != "(embedded)":
        rel = res["skeleton_name"].lower().replace("\\", "/") + ".skeleton"
        su = read(rel)
        if su:
            res["bones"], res["skeleton_crc"], res["motion_folders"] = parse_skeleton(su)
        else:
            sb = read(rel + ".bin")
            if not sb:
                res["missing"].append(rel)
            else:
                try:
                    res["bones"], res["skeleton_crc"], res["motion_folders"], res["locators"] = parse_skeleton_bin(sb)
                except (ValueError, struct.error) as e:
                    res["missing"].append(f"{rel}.bin: {e}")
    return res


def apply_preset(parts, preset):
    if not preset:
        return parts
    out = []
    for p in parts:
        o = preset["overrides"].get((p.get("surface") or "").lower())
        out.append(dict(p, texture=o[0] or p["texture"], shader=o[1] or p["shader"]) if o else p)
    return out


def viewer_meshes(parts):
    """parts -> the viewer's meshes (as ogf.parse gives them): collision and helper parts left out"""
    out = []
    for p in parts:
        if not len(p["idx"]) or COLLISION_RE.search(p.get("surface") or "") or HIDDEN_TEX_RE.search(p["texture"]):
            continue
        out.append({"pos": p["pos"], "nor": p["nor"], "uv": p["uv"], "idx": p["idx"].astype(np.uint32),
                    "texture": p["texture"], "shader": p["shader"], "material": p["material"]})
    return out
