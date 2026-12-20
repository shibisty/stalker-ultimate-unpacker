"""Vostok Engine (Survarium): resources.NN.db archives, binary configs, models, materials and levels.
Ported from gmvjs `@gmvjs/vostok` (db.ts, model.ts, level.ts).

* resources.NN.db: an in-memory tree snapshot - "little-endian", at 0x14 the index size, at 0x3c0 the first node.
  Node (pointers are file offsets): +0 size, +8 data offset (a folder: its first child), +0x10 link target, +0x30 next
  sibling, +0x48 u16 flags, +0x4b the name. Flags: 1 folder, 4 file, 0x200 a link to an identical file (its data from
  the target), 0x800 deleted by an update. A higher number is an update over the lower ones.
* Binary config: 16-byte nodes [u32 value, u8, u8 type, u16 size/count, u32 name offset, 4 bytes]; 0x30 table (value:
  the first of N children), 0x40 array, 0x50 string, 0x00/0x10 integer, 0x20 float, 0x70 three floats (at value).
* A model is a folder "x.model" / "x.skinned_model": render/<part>/converted_model (chunks [u32 type, u32 size]: 3
  vertices [u32 count, ...], 4 indices [u32 count, u16/u32]; 5 = skinned), settings (material_settings/<part>/
  material_name -> material_instances/<name>.material; lod_hierrarchy). A material: material/g_stage/effect/t_albedo
  ... value -> textures/<path>.dds; use_alpha_test/value 1 = alpha cutout.
* A level: projects/<level>/<mode>/client_project (config): render_visuals [model_name, position, rotation (radians,
  R = Rz(-z) Ry(-y) Rx(-x)), scale]; client_objects by game_object_type (light, particle, vegetation, wire_set...).
Coordinates are left-handed, Y up, metres - X-Ray's own."""
import os
import re
import struct

import numpy as np

DB_RE = re.compile(r"^resources\.(\d+)\.db$", re.I)


class VostokError(ValueError):
    pass


# ---------------------------------------------------------------- archives
def parse_db_index(u):
    """index bytes of one .db -> [(path, flags, size, offset)]"""
    if bytes(u[:13]) != b"little-endian":
        raise VostokError("not a Survarium archive (no 'little-endian')")
    Q = lambda o: struct.unpack_from("<Q", u, o)[0]  # noqa: E731
    out, seen = [], set()
    stack = [(Q(0x3C0), "", 0)]
    while stack:
        S, prefix, depth = stack.pop()
        while S:
            if S + 0x4C > len(u) or S in seen or depth > 64:
                raise VostokError("the .db index is damaged")
            seen.add(S)
            fl = struct.unpack_from("<H", u, S + 0x48)[0]
            e = u.index(b"\0", S + 0x4B)
            name = bytes(u[S + 0x4B:e]).decode("latin1").lower()
            if fl & 1:
                stack.append((Q(S + 8), prefix + name + "/", depth + 1))
            else:
                T = Q(S + 0x10) if fl & 0x200 else S
                out.append((prefix + name, fl, Q(T) if T else 0, Q(T + 8) if T else 0))
            S = Q(S + 0x30)
    return out


def read_db_index(path):
    with open(path, "rb") as f:
        head = f.read(0x400)
        isz = struct.unpack_from("<I", head, 0x14)[0]
        f.seek(0)
        return parse_db_index(f.read(isz + 0x400))


class VostokArchive:
    """All resources.NN.db of a game folder as one archive (updates over the base ones)."""

    def __init__(self, folder):
        dbs = sorted((f for f in os.listdir(folder) if DB_RE.match(f)), key=lambda f: int(DB_RE.match(f).group(1)))
        if not dbs:
            raise VostokError(f"{folder}: no resources.NN.db")
        self.folder, self.dbs = folder, [os.path.join(folder, f) for f in dbs]
        self.files = {}                         # path -> (db index, offset, size)
        for k, p in enumerate(self.dbs):
            for path, fl, size, off in read_db_index(p):
                if fl & 0x800:
                    self.files.pop(path, None)
                    continue
                self.files[path] = (k, off, size)
        self._fh = {}
        import threading
        self._lock = threading.Lock()
        self._sorted = sorted(self.files)

    def under(self, prefix):
        """paths starting with prefix (sorted)"""
        import bisect
        i = bisect.bisect_left(self._sorted, prefix)
        j = bisect.bisect_left(self._sorted, prefix + "\uffff")
        return self._sorted[i:j]

    def read(self, path):
        e = self.files.get(path.replace("\\", "/").lower())
        if e is None:
            return None
        k, off, size = e
        with self._lock:              # the viewer reads textures from threads: one seek + read at a time per file
            f = self._fh.get(k)
            if f is None:
                f = self._fh[k] = open(self.dbs[k], "rb")
            f.seek(off)
            return f.read(size)

    def exists(self, path):
        return path.replace("\\", "/").lower() in self.files

    def listdir(self, prefix):
        prefix = prefix.rstrip("/") + "/"
        return sorted(p for p in self.files if p.startswith(prefix))

    def levels(self):
        """-> ["projects/<level>/<mode>"] with a client_project"""
        return sorted(p[:-len("/client_project")] for p in self.files
                      if re.match(r"^projects/[^/]+/[^/]+/client_project$", p))

    def close(self):
        for f in self._fh.values():
            f.close()
        self._fh = {}


def vostok_folder(root):
    """the folder of a Survarium install holding resources.NN.db (the root or its game/), else None"""
    for d in (root, os.path.join(root, "game")):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        dbs = [f for f in names if DB_RE.match(f)]
        if dbs:
            try:
                with open(os.path.join(d, dbs[0]), "rb") as f:
                    if f.read(13) == b"little-endian":
                        return d
            except OSError:
                pass
    return None


def vfs_archive(folder):
    """all resources.NN.db of a folder as the file tree's archive (core.archive.Archive): entries by path,
    `.vostok` the VostokArchive (models, levels)"""
    from ...core.archive import Archive, Entry

    class _VA(Archive):
        kind = "vostok"
        game = "survarium"

        def __init__(self):
            super().__init__(os.path.join(folder, "resources.00.db"))
            self.name = "resources.*.db"
            self.vostok = VostokArchive(folder)
            for p in self.vostok._sorted:
                _k, _off, size = self.vostok.files[p]
                self.entries.append(Entry(p, 0, size, size, "store"))
            self.info = {"layout": "Vostok (Survarium)", "files": len(self.entries), "archives": len(self.vostok.dbs)}

        def read(self, e):
            return self.vostok.read(e.path) or b""

        def close(self):
            self.vostok.close()
    return _VA()


# ---------------------------------------------------------------- binary config
def parse_config(u):
    """-> the root table (dict); arrays are lists"""
    if len(u) < 16:
        raise VostokError("empty Vostok config")

    def cstr(o):
        e = u.find(b"\0", o)
        return bytes(u[o:e if e >= 0 else len(u)]).decode("cp1251", "replace")

    def node(o, depth):
        if o + 16 > len(u) or depth > 48:
            raise VostokError("damaged Vostok config")
        val = struct.unpack_from("<I", u, o)[0]
        typ, size = u[o + 5], struct.unpack_from("<H", u, o + 6)[0]
        name = cstr(struct.unpack_from("<I", u, o + 8)[0]) if o else ""
        if typ == 0x30:
            t = {}
            for i in range(size):
                k, v = node(val + 16 * i, depth + 1)
                t[k] = v
            return name, t
        if typ == 0x40:
            return name, [node(val + 16 * i, depth + 1)[1] for i in range(size)]
        if typ == 0x50:
            return name, cstr(val)
        if typ in (0x00, 0x10):
            return name, struct.unpack_from("<i", u, o)[0]
        if typ == 0x20:
            return name, struct.unpack_from("<f", u, o)[0]
        if typ == 0x70:
            return name, list(struct.unpack_from("<3f", u, val))
        return name, None
    return node(0, 0)[1]


def tbl(v):
    return v if isinstance(v, dict) else None


def items(v):
    return v if isinstance(v, list) else list(v.values()) if isinstance(v, dict) else []


# ---------------------------------------------------------------- models
def _half(h):
    return np.frombuffer(np.asarray(h, np.uint16).tobytes(), np.float16).astype(np.float32)


def parse_converted_model(u):
    """-> {"pos" (n,3), "uv" (n,2), "idx" (m,3), "skinned"}"""
    p, vat, vcount, vsize, iat, icount, isize, skinned = 0, -1, 0, 0, -1, 0, 0, False
    while p + 8 <= len(u):
        t, s = struct.unpack_from("<II", u, p)
        b = p + 8
        if b + s > len(u):
            raise VostokError("converted_model: a chunk past the end")
        if t == 3:
            vcount, vat, vsize = struct.unpack_from("<I", u, b)[0], b + 4, s - 4
        elif t == 4:
            icount, iat, isize = struct.unpack_from("<I", u, b)[0], b + 4, s - 4
        elif t == 5:
            skinned = True
        p = b + s
    if vat < 0 or iat < 0 or not vcount or not icount:
        raise VostokError("converted_model: no vertices or indices")
    stride, ib = vsize // vcount, isize // icount
    if stride * vcount != vsize or stride < 16 or ib not in (2, 4):
        raise VostokError(f"converted_model: unknown vertex format ({vsize} bytes for {vcount} vertices)")
    uv_at = 24 if stride == 32 and not skinned else stride - 4
    raw = np.frombuffer(u, np.uint8, vcount * stride, vat).reshape(vcount, stride)
    pos = raw[:, 0:12].copy().view("<f4").reshape(vcount, 3).astype(np.float64)
    uv = raw[:, uv_at:uv_at + 4].copy().view("<u2").reshape(vcount, 2)
    uv = _half(uv.reshape(-1)).reshape(vcount, 2).astype(np.float64)
    idx = np.frombuffer(u, "<u2" if ib == 2 else "<u4", icount, iat).astype(np.int64)
    if idx.max(initial=0) >= vcount:
        raise VostokError("converted_model: an index past the vertices")
    return {"pos": pos, "uv": uv, "idx": idx[:icount // 3 * 3].reshape(-1, 3), "skinned": skinned}


def parse_material(u):
    root = parse_config(u)
    eff = {}
    m = tbl(root.get("material"))
    g = tbl(m.get("g_stage")) if m else None
    eff = tbl(g.get("effect")) if g else None
    eff = eff or {}

    def tex(k):
        v = tbl(eff.get(k))
        v = v.get("value") if v else None
        return v if isinstance(v, str) and v else None
    at = tbl(eff.get("use_alpha_test"))
    return {"albedo": tex("t_albedo"), "normal": tex("t_normal"), "alpha_test": bool(at and at.get("value") == 1),
            "effect": eff}


def model_parts(paths, d, settings=None, lod=0):
    """[part name] of render/<part>/converted_model for a LOD (settings.lod_hierrarchy, else by names)"""
    pre = d + "/render/"
    allp = sorted(p[len(pre):-len("/converted_model")] for p in paths
                  if p.startswith(pre) and p.endswith("/converted_model") and "/" not in p[len(pre):-len("/converted_model")])
    h = tbl((settings or {}).get("lod_hierrarchy"))
    if h:
        def surf(k):
            return [x for x in items(tbl(h.get(k) or {}) and h[k].get("surfaces")) if isinstance(x, str)]
        levels = sorted((k for k in h if re.match(r"^LOD\d+$", k)), key=lambda k: int(k[3:]))
        listed = {s for k in h for s in surf(k)}
        for lv in range(min(lod, len(levels) - 1), -1, -1):
            want = set(surf(levels[lv])) | set(surf("unassigned"))
            parts = [p for p in allp if p in want or (p not in listed and not re.search(r"(^|_)lod_?\d", p))]
            if parts:
                return parts
    near = [p for p in allp if not re.match(r"^lod\d+_", p)]
    if near:
        return near
    lods = [int(re.match(r"^lod(\d+)_", p).group(1)) for p in allp]
    return [p for p, k in zip(allp, lods) if k == min(lods)] if lods else []


def read_model(arc, d, lod=0):
    """a model folder (models/<name>.model) -> [{"name", "pos", "uv", "idx", "material", "texture", "normal",
    "alpha_test", "skinned"}] or None"""
    if not any(p.startswith(d + "/render/") for p in _prefixed(arc, d)):
        return None
    settings = None
    s = arc.read(d + "/settings")
    if s:
        try:
            settings = parse_config(s)
        except (VostokError, struct.error, IndexError):
            settings = None
    mats = tbl((settings or {}).get("material_settings")) or {}
    out = []
    for part in model_parts(_prefixed(arc, d), d, settings, lod):
        try:
            g = parse_converted_model(arc.read(f"{d}/render/{part}/converted_model"))
        except (VostokError, struct.error, ValueError):
            continue
        m = {"name": part, **g, "material": "", "texture": "", "normal": "", "alpha_test": False}
        mn = tbl(mats.get(part))
        mn = mn.get("material_name") if mn else None
        if isinstance(mn, str) and mn:
            m["material"] = mn
            mu = arc.read(f"material_instances/{mn.replace(chr(92), '/').lower()}.material")
            if mu:
                try:
                    mt = parse_material(mu)
                    m["texture"], m["normal"], m["alpha_test"] = mt["albedo"] or "", mt["normal"] or "", mt["alpha_test"]
                except (VostokError, struct.error, IndexError):
                    pass
        if not m["texture"]:
            ep = arc.read(f"{d}/render/{part}/export_properties")
            if ep:
                try:
                    t = tbl(parse_config(ep).get("source"))
                    if t and isinstance(t.get("texture_name"), str):
                        m["texture"] = t["texture_name"]
                except (VostokError, struct.error, IndexError):
                    pass
        out.append(m)
    return out


def _prefixed(arc, d):
    return arc.under(d + "/")


# ---------------------------------------------------------------- levels
def euler_matrix(r):
    """Vostok angles (radians) -> 3x3 row-vector rotation (v' = v @ R): R = Rz(-z) Ry(-y) Rx(-x)"""
    x, y, z = (-float(a) for a in r[:3])

    def rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    M = rz(z) @ ry(y) @ rx(x)               # column-vector form (q = qz*qy*qx)
    return M.T


def placement(pos, rot, scale):
    """-> 4x4 row-vector world matrix (rows: axes scaled, then position)"""
    W = np.eye(4)
    W[:3, :3] = np.diag([float(s) for s in scale[:3]]) @ euler_matrix(rot)
    W[3, :3] = [float(p) for p in pos[:3]]
    return W


def level(arc, project):
    """projects/<level>/<mode> -> {"name", "visuals": [{"model", "pos", "rot", "scale"}], "objects": [table]}"""
    u = arc.read(project + "/client_project")
    if u is None:
        raise VostokError(f"{project}: no client_project")
    root = parse_config(u)
    vis = []
    for v in items(root.get("render_visuals")):
        t = tbl(v)
        if not t or not isinstance(t.get("model_name"), str) or not t["model_name"]:
            continue
        vec = lambda k, d: [float(x) for x in t[k][:3]] if isinstance(t.get(k), list) and len(t[k]) >= 3 else [d] * 3  # noqa: E731
        vis.append({"model": t["model_name"].replace("\\", "/").lower(), "pos": vec("position", 0.0),
                    "rot": vec("rotation", 0.0), "scale": vec("scale", 1.0)})
    return {"name": root.get("project_name") if isinstance(root.get("project_name"), str) else "",
            "visuals": vis, "objects": [o for o in items(root.get("client_objects")) if tbl(o)], "root": root}
