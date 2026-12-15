"""X-Ray Engine 2.0 (GSC Game World, the cancelled S.T.A.L.K.E.R. 2, prototype of December 2011).
Ported from the @gmvjs/xray-v2 reader. Layout of the leaked archive: xr2-dsgn/resources/{exported,sources}.

  exported/models/<...>.model, .skinned_model   vfs snapshots (parse_vfs): render/<surface>/vertices, indices,
                                                export_properties; skinned: skeleton + render/bind_pose
  sources/models/<same path>/settings           Lua table: material_settings.<surface>.material_name, lod_hierrarchy
  sources/material_instances/<name>.material    texture_diffuse, texture_normal, use_alpha_test (inherit from
                                                sources/materials/*.material through __super_tables, create_reference)
  sources/textures/<name>.tga                   textures
  sources/projects/<level>/project.xprj         editor project: objects (solid_visual, composite, terrain, ...)
  sources/projects/<level>/terrain/<x>_<z>.terr terrain cells 64 x 64 m (zlib)
Left-handed coordinates, Y up, metres - as in X-Ray 1, so the same view settings apply."""
import math
import re
import struct
import zlib

import numpy as np

SIG = b"little-endian"


class Xr2Error(ValueError):
    pass


def norm(p):
    return re.sub(r"/+", "/", p.replace("\\", "/")).strip("/").lower()


# ------------------------------------------------------------------ vfs snapshot
def is_vfs(head):
    return len(head) >= 24 and head[:13] == SIG and head[13] == 0


def parse_vfs(u):
    """The archive FAT written as an in-memory node tree (xray/vfs, 64-bit pointers). Header: "little-endian" padded to
    16 bytes, u32 node count, u32 FAT size; pointers are offsets from byte 24; file positions from the file start.
    Root folder pointer at FAT+0x3a8. A node pointer points at base_node: +24 next sibling, +48 u16 flags, +51 name\\0;
    folder: -16 first child; file: -24 u32 size, -16 u64 position; compressed: -32 size, -24 position; link: -8 target.
    Flags: 1 folder, 0x10 compressed, 0x40 inlined, 0x200 hard link, 0x800 erased. -> {path: (offset, size)}"""
    if not is_vfs(u):
        raise Xr2Error("not an X-Ray 2 resource (no \"little-endian\" header)")
    fat = struct.unpack_from("<I", u, 20)[0]
    F = 24
    if F + fat > len(u) or fat < 0x3A8 + 8:
        raise Xr2Error("X-Ray 2 resource index is damaged")

    def Q(o):
        if o < 0 or o + 8 > fat:
            raise Xr2Error("X-Ray 2 resource index is damaged")
        return struct.unpack_from("<Q", u, F + o)[0]

    def flags(p):
        return struct.unpack_from("<H", u, F + p + 48)[0]

    out, seen = {}, set()

    def walk(start, prefix, depth):
        p = start
        while p:
            if p in seen or depth > 64 or p + 52 > fat:
                raise Xr2Error("X-Ray 2 resource index is damaged")
            seen.add(p)
            fl = flags(p)
            e = u.find(b"\0", F + p + 51, F + fat)
            name = u[F + p + 51:e].decode("latin1").lower()
            path = prefix + name
            nxt = Q(p + 24)
            if not fl & 0x800:
                if fl & 1:
                    walk(Q(p - 16), path + "/", depth + 1)
                else:
                    t, k = p, 0
                    while flags(t) & 0x200:
                        k += 1
                        if k > 8:
                            raise Xr2Error("hard link loop in an X-Ray 2 resource")
                        t = Q(t - 8)
                    tf = flags(t)
                    if not tf & 1:   # a link to a folder (hq_collision -> collision) is an alias
                        if tf & 0x40:
                            raise Xr2Error("inline X-Ray 2 files are not supported")
                        if tf & 0x10:
                            raise Xr2Error(f"compressed X-Ray 2 files are not supported ({path})")
                        size, off = struct.unpack_from("<I", u, F + t - 24)[0], Q(t - 16)
                        if off + size > len(u):
                            raise Xr2Error(f"file {path} runs past the end of the resource")
                        out[path] = (off, size)
            p = nxt
    walk(Q(0x3A8), "", 0)
    return out


def vfs_bytes(u, files, path):
    f = files.get(path)
    return u[f[0]:f[0] + f[1]] if f else None


# ------------------------------------------------------------------ Lua-table configs
class Call:
    __slots__ = ("call", "args")

    def __init__(self, call, args):
        self.call, self.args = call, args

    def __repr__(self):
        return f"{self.call}({self.args})"


_NUM = re.compile(r"-?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|1\.#INF|1\.#QNAN)")
_ID = re.compile(r"[A-Za-z_][\w.]*")
_KEY = re.compile(r"[A-Za-z_]\w*\s*=(?!=)")


def parse_lua(text):
    """Lua tables written by the engine's lua_config: name = value pairs, nested { }, strings, numbers, booleans,
    float3( ... ) and other calls, modules['...'], -- comments. Calls become Call objects."""
    n = len(text)
    p = 0

    def ws():
        nonlocal p
        while True:
            while p < n and text[p] in " \t\r\n":
                p += 1
            if text.startswith("--", p):
                e = text.find("\n", p)
                p = n if e < 0 else e
                continue
            return

    def fail(what):
        raise Xr2Error(f"X-Ray 2 config: {what} (position {p})")

    def ident():
        nonlocal p
        m = _ID.match(text, p)
        if not m:
            fail("a name expected")
        p = m.end()
        return m.group(0)

    def string():
        nonlocal p
        q = text[p]
        p += 1
        out = []
        while p < n and text[p] != q:
            c = text[p]
            if c == "\\" and p + 1 < n:
                c = text[p + 1]
                out.append({"n": "\n", "t": "\t", "r": "\r"}.get(c, c))
                p += 2
                continue
            out.append(c)
            p += 1
        if p >= n:
            fail("unclosed string")
        p += 1
        return "".join(out)

    def value():
        nonlocal p
        ws()
        c = text[p] if p < n else ""
        if c == "{":
            return table()
        if c in "\"'":
            return string()
        m = _NUM.match(text, p)
        if m:
            p = m.end()
            s = m.group(0)
            return math.nan if "#" in s else float(s)
        i = ident()
        if i == "true":
            return True
        if i == "false":
            return False
        if i == "nil":
            return None
        ws()
        if p < n and text[p] == "[":
            p += 1
            k = value()
            ws()
            if text[p] != "]":
                fail("] expected")
            p += 1
            return Call(i + "[]", [k])
        if p >= n or text[p] != "(":
            return i
        p += 1
        args = []
        while True:
            ws()
            if text[p] == ")":
                p += 1
                break
            args.append(value())
            ws()
            if text[p] == ",":
                p += 1
            elif text[p] != ")":
                fail(") or , expected")
        return Call(i, args)

    def table():
        nonlocal p
        p += 1
        t, idx = {}, 1
        while True:
            ws()
            if p >= n:
                fail("unclosed table")
            if text[p] == "}":
                p += 1
                return t
            key = None
            if text[p] == "[":
                p += 1
                k = value()
                ws()
                if text[p] != "]":
                    fail("] expected")
                p += 1
                ws()
                if text[p] != "=":
                    fail("= expected")
                p += 1
                key = str(int(k)) if isinstance(k, float) and k.is_integer() else str(k)
            else:
                m = _KEY.match(text, p)
                if m:
                    key = m.group(0).rstrip("= \t\r\n")
                    p = m.end()
            v = value()
            if key is None:
                key = str(idx)
                idx += 1
            t[key] = v
            ws()
            if p < n and text[p] in ",;":
                p += 1

    root = {}
    try:
        while True:
            ws()
            if p >= n:
                return root
            k = ident()
            ws()
            if text[p] != "=":
                fail("= expected")
            p += 1
            root[k] = value()
    except IndexError:
        raise Xr2Error("X-Ray 2 config: unexpected end") from None


def _unused():
    root = {}
    while True:
        if root:
            return root


def tbl(v):
    return v if isinstance(v, dict) else None


def vec(v):
    return [float(x) for x in v.args] if isinstance(v, Call) and re.match(r"^float\d$", v.call) else None


def _unwrap(v):
    return v.args[0] if isinstance(v, Call) and v.call == "create_property_table" and v.args else v


_REF = re.compile(r"^modules\['([^']+)'\](.+)$")
_STEP = re.compile(r"\.([A-Za-z_]\w*)|\[\"((?:[^\"\\]|\\.)*)\"\]")


class Resolver:
    """Values of the editor's Lua tables with __super_tables inheritance and create_reference links;
    read(path) -> bytes | None reads sources/<path>."""

    def __init__(self, read):
        self.read = read
        self.modules = {}

    def module(self, path):
        key = norm(path)
        if key not in self.modules:
            u = self.read(key)
            try:
                self.modules[key] = parse_lua(u.decode("latin1")) if u else None
            except Xr2Error:
                self.modules[key] = None
        return self.modules[key]

    def ref(self, s, depth=0):
        m = _REF.match(s)
        if not m or depth > 16:
            return None
        cur = self.module(m.group(1))
        for a, b in _STEP.findall(m.group(2)):
            cur = self.get(cur, a or b, depth + 1)
            if cur is None:
                return None
        return cur

    def get(self, t, key, depth=0):
        tb = tbl(_unwrap(t))
        if tb is None or depth > 16:
            return None
        v = tb.get(key)
        if isinstance(v, Call) and v.call == "create_reference" and v.args and isinstance(v.args[0], str):
            return self.ref(v.args[0], depth + 1)
        if v is not None:
            return v
        for s in (tbl(tb.get("__super_tables")) or {}).values():
            if isinstance(s, str):
                v = self.get(self.ref(s, depth + 1), key, depth + 1)
                if v is not None:
                    return v
        return None

    def value(self, t, key):
        v = self.get(t, key)
        return self.get(v, "value") if isinstance(_unwrap(v), dict) else v


def read_material(res, name):
    root = res.module(f"material_instances/{norm(name)}.material")
    if root is None:
        return None
    effect = res.get(res.get(res.get(root, "material"), "g_stage"), "effect")

    def s(k):
        v = res.value(effect, k)
        return norm(v) if isinstance(v, str) and v else None
    out = {}
    d = s("texture_diffuse")
    if d and d != "." and res.value(effect, "use_tdiffuse") is not False:
        out["diffuse"] = d
    nm = s("texture_normal")
    if nm:
        out["normal"] = nm
    if res.value(effect, "use_alpha_test") is True:
        out["alpha_test"] = True
    return out


# ------------------------------------------------------------------ models
def parse_vertices(u):
    """Static 56 bytes (P, N, T, B f32x3, uv f32x2) or skinned 76 bytes (u16 bones x4, P, N, T, B, f32 weights x3, uv)."""
    count = struct.unpack_from("<I", u, 0)[0]
    stride = (len(u) - 4) // count if count else 0
    if stride not in (56, 76) or 4 + count * stride != len(u):
        raise Xr2Error(f"vertices: unknown vertex format ({len(u) - 4} bytes for {count} vertices)")
    raw = np.frombuffer(u, np.uint8, count * stride, 4).reshape(count, stride)
    at = 8 if stride == 76 else 0
    f = lambda o, k: np.ascontiguousarray(raw[:, o:o + 4 * k]).view("<f4").reshape(count, k).copy()  # noqa: E731
    return f(at, 3), f(at + 12, 3), f(stride - 8, 2), stride == 76


def parse_indices(u, nv):
    n = struct.unpack_from("<I", u, 0)[0]
    if 4 + n * 2 != len(u):
        raise Xr2Error(f"indices: {n} indices do not match the size {len(u)}")
    idx = np.frombuffer(u, "<u2", n, 4).astype(np.int64)
    if len(idx) and idx.max() >= nv:
        raise Xr2Error("indices: an index past the vertices")
    return idx[: n // 3 * 3].reshape(-1, 3)


def split_model_path(path):
    """".../exported/models/props/x.model" -> (".../", "props/x.model")"""
    p = norm(path)
    i = p.rfind("exported/models/")
    return (p[:i], p[i + len("exported/models/"):]) if i >= 0 else (None, None)


def build_model(u, path, read):
    """u: the .model bytes; read(path) -> bytes | None reads a file by its full path in the same tree.
    -> {meshes, surfaces, skinned, skeleton, missing, settings}"""
    files = parse_vfs(u)
    root, rel = split_model_path(path)
    src = (lambda q: read(f"{root}sources/{q}")) if root is not None else (lambda q: None)
    settings = None
    if root is not None:
        s = src(f"models/{rel}/settings")
        if s:
            try:
                settings = parse_lua(s.decode("latin1"))
            except Xr2Error:
                settings = None
    res = Resolver(src)
    mats = tbl((settings or {}).get("material_settings")) or {}
    surfaces = sorted({m.group(1) for p in files for m in [re.match(r"^render/([^/]+)/vertices$", p)] if m})
    lod0 = (tbl((tbl((tbl((settings or {}).get("lod_hierrarchy")) or {}).get("LOD0")) or {}).get("surfaces")))
    if lod0:
        listed = {k.lower() for k in lod0}
        pick = [s for s in surfaces if s in listed]
        surfaces = pick or surfaces
    meshes, missing, skinned = [], [], False
    for s in surfaces:
        vb, ib = vfs_bytes(u, files, f"render/{s}/vertices"), vfs_bytes(u, files, f"render/{s}/indices")
        if vb is None or ib is None:
            continue
        pos, nor, uv, sk = parse_vertices(vb)
        skinned |= sk
        mesh = {"pos": pos, "nor": nor, "uv": uv, "idx": parse_indices(ib, len(pos)), "texture": "", "shader": "", "name": s}
        mname = next((tbl(v).get("material_name") for k, v in mats.items() if k.lower() == s and tbl(v)), None)
        if isinstance(mname, str) and mname:
            mesh["shader"] = mname
            m = read_material(res, mname)
            if m is None:
                missing.append(mname)
            else:
                if m.get("diffuse"):
                    mesh["texture"] = "textures/" + m["diffuse"]
                if m.get("alpha_test"):
                    mesh["shader"] += " aref"
        if not mesh["texture"]:
            ep = vfs_bytes(u, files, f"render/{s}/export_properties")
            t = re.search(rb'texture_name\s*=\s*"([^"]*)"', ep or b"")
            if t and norm(t.group(1).decode("latin1")):
                mesh["texture"] = "textures/" + norm(t.group(1).decode("latin1"))
        meshes.append(mesh)
    if not meshes:
        raise Xr2Error("the model has no render/*/vertices parts")
    sk = re.search(rb'skeleton\s*=\s*"([^"]+)"', vfs_bytes(u, files, "skeleton") or b"")
    return {"meshes": meshes, "skinned": skinned, "skeleton": sk.group(1).decode("latin1") if sk else "",
            "missing": missing, "settings": settings is not None,
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}


def frame_matrix(pos, a, scale=(1, 1, 1)):
    """Row-vector bone/object matrix: scale * create_rotation(angles) * translation (animation/anim_track_common.h)."""
    sx, cx = math.sin(a[0]), math.cos(a[0])
    sy, cy = math.sin(a[1]), math.cos(a[1])
    sz, cz = math.sin(a[2]), math.cos(a[2])
    m = np.eye(4)
    m[0, :3] = np.array([cy * cz, -cy * sz, sy]) * scale[0]
    m[1, :3] = np.array([sy * sx * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy]) * scale[1]
    m[2, :3] = np.array([-cx * sy * cz + sx * sz, cx * sy * sz + sx * cz, cx * cy]) * scale[2]
    m[3, :3] = pos
    return m


# ------------------------------------------------------------------ terrain
def parse_terrain_cell(u):
    """.terr: chunk [u32 103 = zlib-compressed / 102 = plain, u32 size]: u32 side (65), f32 size (64 m), u32 texture count,
    names, 4 x f32x3 matrix, side^2 x 22 bytes: f32 height, f32x2 uv shift, u8 tex_id x3, u8 alpha x3, u32 colour."""
    p, body = 0, None
    while p + 8 <= len(u):
        t, s = struct.unpack_from("<II", u, p)
        if p + 8 + s > len(u):
            raise Xr2Error(".terr: a chunk runs past the end")
        if t == 103:
            body = zlib.decompress(u[p + 8:p + 8 + s])
        elif t == 102:
            body = u[p + 8:p + 8 + s]
        if body is not None:
            break
        p += 8 + s
    if body is None:
        raise Xr2Error(".terr: no terrain data (chunk 103/102)")
    side, size, nt = struct.unpack_from("<IfI", body, 0)
    if side < 2 or side > 1025 or nt > 255:
        raise Xr2Error(".terr: bad header")
    q, textures = 12, []
    for _ in range(nt):
        e = body.index(b"\0", q)
        textures.append(norm(body[q:e].decode("latin1")))
        q = e + 1
    q += 48
    n = side * side
    if q + n * 22 > len(body):
        raise Xr2Error(".terr: vertices are cut")
    raw = np.frombuffer(body, np.uint8, n * 22, q).reshape(n, 22)
    height = np.ascontiguousarray(raw[:, 0:4]).view("<f4").reshape(n)
    return {"side": side, "size": size, "textures": textures, "height": height.copy(), "tex": raw[:, 12:15].copy(),
            "alpha": raw[:, 15:18].astype(np.int32)}


def terrain_meshes(cells):
    """One mesh per texture over all cells; each triangle takes the texture with the largest summed alpha.
    A vertex of cell (kx, kz), column c, row r stands at (kx*64 + c, h, kz*64 - r); tiling: 8 per metre-cell."""
    acc = {}
    for kx, kz, cell in cells:
        side, size = cell["side"], cell["size"]
        step = size / (side - 1)
        names = cell["textures"] + [""]
        r, c = np.meshgrid(np.arange(side - 1), np.arange(side - 1), indexing="ij")
        a = (r * side + c).reshape(-1)
        tris = np.concatenate([np.stack([a, a + side, a + 1], 1), np.stack([a + 1, a + side, a + side + 1], 1)])
        # per triangle: summed alpha of every texture id over its 3 vertices
        tid = np.minimum(cell["tex"].astype(np.int64), len(names) - 1)
        w = np.zeros((len(tris), len(names)))
        for k in range(3):
            for j in range(3):
                np.add.at(w, (np.arange(len(tris)), tid[tris[:, k], j]), cell["alpha"][tris[:, k], j])
        w[:, -1] = -1
        best = w.argmax(1)
        vc, vr = np.arange(side * side) % side, np.arange(side * side) // side
        X, Z = kx * size + vc * step, kz * size - vr * step
        pos = np.stack([X, cell["height"], Z], 1).astype(np.float32)
        uv = np.stack([X / 8, -Z / 8], 1).astype(np.float32)
        for ti in np.unique(best):
            g = acc.setdefault(names[ti], [])
            g.append((pos, uv, tris[best == ti]))
    out = []
    for t, parts in sorted(acc.items()):
        P, U, I, base = [], [], [], 0
        for pos, uv, tr in parts:
            P.append(pos)
            U.append(uv)
            I.append(tr + base)
            base += len(pos)
        pos, idx = np.concatenate(P), np.concatenate(I)
        nor = np.zeros_like(pos)
        fn = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
        for k in range(3):
            np.add.at(nor, idx[:, k], fn)
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        nor *= -1 if nor[:, 1].mean() < 0 else 1
        out.append({"pos": pos, "nor": nor.astype(np.float32), "uv": np.concatenate(U), "idx": idx,
                    "texture": ("textures/" + t) if t else "", "shader": "terrain", "name": "terrain"})
    return out


# ------------------------------------------------------------------ levels
def _v3(v, d):
    a = vec(v)
    return a[:3] if a and len(a) >= 3 else [d, d, d]


def level_objects(root, res):
    objects, terrain = [], []

    def add(t, depth, key=""):
        g = lambda k: res.get(t, k)  # noqa: E731
        tool = g("tool_name") if isinstance(g("tool_name"), str) else ""
        if tool == "terrain":
            for nd in (tbl(g("nodes")) or {}).values():
                k = (tbl(nd) or {}).get("key")
                if isinstance(k, Call) and k.call == "int2":
                    terrain.append((int(k.args[0]), int(k.args[1])))
            return
        if tool == "composite" and depth < 8:
            for k, c in (tbl(g("objects")) or {}).items():
                add(c, depth + 1, k)
            return
        lib, name = g("lib_name"), g("name")
        objects.append({"tool": tool, "lib": norm(lib) if isinstance(lib, str) else "", "name": name if isinstance(name, str) and name else key,
                        "pos": _v3(g("position"), 0.0), "rot": _v3(g("rotation"), 0.0), "scale": _v3(g("scale"), 1.0)})
    for o in (tbl(root.get("objects")) or {}).values():
        add(o, 0)
    return objects, terrain


def model_index(paths):
    """{file name without extension: [paths relative to exported/models]} - for library paths that moved."""
    idx = {}
    for rel in paths:
        if rel.endswith((".model", ".skinned_model")):
            idx.setdefault(rel.rsplit("/", 1)[-1].rsplit(".", 1)[0], []).append(rel)
    return idx


def build_level(u, path, read, progress=None, cancelled=None, index=None):
    """project.xprj -> {meshes (merged by texture), objects, placed, models, missing, renamed, cells, counts, tris}.
    index (model_index): the projects name models by the library paths of their time, and part of the library was
    reorganised later (architecture/mine/ladder_a -> generic/stairs/ladder_a): a model not found by its path is taken
    by its file name when that name is unique."""
    p = norm(path)
    i = p.rfind("sources/projects/")
    root = p[:i] if i >= 0 else ""
    d = p.rsplit("/", 1)[0] if "/" in p else ""
    res = Resolver(lambda q: read(f"{root}sources/{q}"))
    objects, terrain = level_objects(parse_lua(u.decode("latin1")), res)
    counts = {}
    for o in objects:
        counts[o["tool"] or "?"] = counts.get(o["tool"] or "?", 0) + 1
    cache, missing, renamed = {}, set(), set()
    groups = {}
    placed = 0
    visuals = [o for o in objects if o["tool"] == "solid_visual" and o["lib"]]
    for n, o in enumerate(visuals):
        if cancelled and cancelled():
            raise Xr2Error("cancelled")
        if progress and n % 20 == 0:
            progress(n, len(visuals))
        m = cache.get(o["lib"], 0)
        if m == 0:
            m = None
            mp = f"{root}exported/models/{o['lib']}.model"
            mu = read(mp)
            if mu is None and index:
                cand = index.get(o["lib"].rsplit("/", 1)[-1], [])
                cand = [c for c in cand if c.endswith(".model")] or cand
                if len(cand) == 1:
                    mp = f"{root}exported/models/{cand[0]}"
                    mu = read(mp)
                    if mu is not None:
                        renamed.add(o["lib"])
            if mu:
                try:
                    m = build_model(mu, mp, read)["meshes"]
                except (Xr2Error, struct.error, ValueError):
                    m = None
            if m is None:
                missing.add(o["lib"])
            cache[o["lib"]] = m
        if not m:
            continue
        M = frame_matrix(o["pos"], o["rot"], o["scale"])
        R, T = M[:3, :3], M[3, :3]
        nR = np.linalg.inv(R).T if abs(np.linalg.det(R)) > 1e-12 else R
        for mesh in m:
            g = groups.setdefault((mesh["texture"], mesh["shader"]), {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0})
            g["pos"].append((mesh["pos"] @ R + T).astype(np.float32))
            nn = mesh["nor"] @ nR
            g["nor"].append((nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)).astype(np.float32))
            g["uv"].append(mesh["uv"])
            g["idx"].append(mesh["idx"] + g["n"])
            g["n"] += len(mesh["pos"])
        placed += 1
    meshes = []
    for (tex, shader), g in groups.items():
        meshes.append({"pos": np.concatenate(g["pos"]), "nor": np.concatenate(g["nor"]), "uv": np.concatenate(g["uv"]),
                       "idx": np.concatenate(g["idx"]), "texture": tex, "shader": shader})
    cells, notes = [], []
    for kx, kz in terrain:
        tu = read(f"{d}/terrain/{kx}_{kz}.terr")
        if tu is None:
            notes.append(f"{kx}_{kz}.terr")
            continue
        try:
            cells.append((kx, kz, parse_terrain_cell(tu)))
        except (Xr2Error, zlib.error, struct.error) as e:
            notes.append(f"{kx}_{kz}: {e}")
    if cells:
        meshes += terrain_meshes(cells)
    if not meshes:
        raise Xr2Error("the level has no models or terrain found")
    return {"meshes": meshes, "objects": len(objects), "placed": placed, "models": sum(1 for v in cache.values() if v),
            "missing": sorted(missing), "renamed": sorted(renamed), "cells": len(cells), "cell_notes": notes, "counts": counts,
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}
