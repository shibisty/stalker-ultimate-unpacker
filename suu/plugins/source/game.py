"""A Source 1 install (CS:GO; HL2-era games alike) as data: files from the map's pakfile, loose files and the
VPKs, materials (.vmt) resolved to textures (VTF as DDS), models, maps in X-Ray space.

X-Ray space: metres (the game's unit is the inch: a player is 72 units), Y up and left-handed. Source is Z up and
right-handed (x forward, y left), so a point (x, y, z) is (x, z, y) * 0.0254 - swapping two axes also mirrors, as
X-Ray's left hand needs. A rotation R (rows on row vectors) becomes C R C."""
import os
import re
import threading

import numpy as np

from . import bsp as B, mdl as M, vmt as V, vpk as K

SCALE = 0.0254
C = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], np.float64)          # (x, y, z) -> (x, z, y)
TEX_PREFIX = "csgo\\"
TOOL = re.compile(r"^(tools/|nature/blendtoolstexture|dev/dev_blend)")


def xr(P):
    return (np.asarray(P, np.float64) @ C) * SCALE


def xr_matrix(M4):
    """a Source 4x4 placement (rows, row vectors) -> X-Ray's (metres)"""
    W = np.eye(4)
    W[:3, :3] = C @ np.asarray(M4, np.float64)[:3, :3] @ C
    W[3, :3] = xr(np.asarray(M4, np.float64)[3, :3])
    return W


def orient(P, idx, N):
    """triangles turned to face along their vertex normals (X-Ray: (b - a) x (c - a) points out); degenerate ones
    (no area: collinear brush vertices, collapsed displacement cells) dropped"""
    if not len(idx):
        return idx
    fn = np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]])
    keep = np.linalg.norm(fn, axis=1) > 1e-10
    idx, fn = idx[keep], fn[keep]
    s = (fn * (N[idx[:, 0]] + N[idx[:, 1]] + N[idx[:, 2]])).sum(1)
    bad = s < 0
    out = idx.copy()
    out[bad] = out[bad][:, [0, 2, 1]]
    return out


def game_dir(root):
    """the folder of a Source 1 game with pak01_dir.vpk (CS:GO: <root>/csgo) or None"""
    if not root or not os.path.isdir(root):
        return None
    for d in (root, os.path.join(root, "csgo")):
        if os.path.isfile(os.path.join(d, "pak01_dir.vpk")) and os.path.isdir(os.path.join(d, "maps")):
            return d
    return None


_games, _glock = {}, threading.Lock()


def game(d):
    key = os.path.normcase(os.path.abspath(d))
    with _glock:
        if key not in _games:
            _games[key] = Game(d)
        return _games[key]


class Game:
    folder = "csgo"                         # gamedata/textures/<folder>
    DERIVED_MAX = None                      # made textures (blend steps) are halved down to this side

    def __init__(self, d):
        self.dir = d
        self.vpk = K.VPK(os.path.join(d, "pak01_dir.vpk"))
        self._lock = threading.Lock()
        self.pak = None                     # the open map's pakfile (zipfile)
        self.pak_names = {}
        self._mats, self._tex, self._models = {}, {}, {}
        self.blends = {}                    # blended texture stem -> (texture A, texture B, share of B)

    def tex_name(self, t):
        return tex_name(t)

    def level(self, name, progress=None):
        return level(self, name)

    # ---- files
    def read(self, rel):
        rel = rel.replace("\\", "/").lower().lstrip("/")
        if self.pak is not None and rel in self.pak_names:
            return self.pak.read(self.pak_names[rel])
        p = os.path.join(self.dir, *rel.split("/"))
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
        return self.vpk.read(rel)

    def set_pak(self, z):
        with self._lock:
            self.pak = z
            self.pak_names = {n.lower().replace("\\", "/"): n for n in z.namelist()} if z is not None else {}
            self._mats, self._tex = {}, {}

    def maps(self):
        md = os.path.join(self.dir, "maps")
        return sorted(f[:-4] for f in os.listdir(md) if f.lower().endswith(".bsp")) if os.path.isdir(md) else []

    # ---- materials
    def material(self, name):
        """a material name -> {"name", "texture" (stem under materials/), "normal", "alpha", "trans", "water",
        "tool", "found", "shader", "texture2"}"""
        key = V.stem(name)
        m = self._mats.get(key)
        if m is not None:
            return m
        st = key
        m = {"name": key, "texture": "", "normal": "", "normal2": "", "specular": "", "alpha": False, "trans": False,
             "water": False, "tool": bool(TOOL.match(key)), "found": False, "shader": "", "texture2": ""}
        for _ in range(4):
            data = self.read("materials/" + st + ".vmt")
            if data is None:
                break
            m["found"] = True
            sh, kv = V.parse(data.decode("latin1", "replace"))
            if sh == "patch" and kv.get("include"):
                st = V.stem(kv["include"])
                extra = {k: v for k, v in kv.items() if k != "include"}
                m.setdefault("_patch", {}).update(extra)
                continue
            kv.update(m.pop("_patch", {}))
            m["shader"] = sh
            m["texture"] = V.stem(kv.get("$basetexture", ""))
            m["texture2"] = V.stem(kv.get("$basetexture2", ""))
            bm = kv.get("$bumpmap") or kv.get("$normalmap") or ""
            m["normal"] = "" if re.search(r"_dudv$", bm, re.I) else V.stem(bm)
            m["normal2"] = V.stem(kv.get("$bumpmap2", ""))
            m["alpha"] = V.on(kv, "$alphatest")
            m["trans"] = V.on(kv, "$translucent") or V.on(kv, "$additive")
            m["water"] = sh == "water"
            if sh in ("nodraw", "toolsnodraw") or TOOL.match(st) or re.search(r"(^|/)tools", st):
                m["tool"] = True
            break
        m.pop("_patch", None)
        if not m["found"]:
            mm = re.match(r"^maps/[^/]+/(.*?)(_-?\d+){3}$", key)
            if mm:
                m = dict(self.material(mm.group(1)), name=key)
        self._mats[key] = m
        return m

    # ---- textures
    def blend_stem(self, a, b, k, levels):
        """the stem of texture A blended with B at k / (levels - 1) (made by texture_dds on demand)"""
        st = f"{a}_wvt{k}of{levels - 1}_{b.rsplit('/', 1)[-1]}"
        self.blends[st] = (a, b, k / float(levels - 1))
        return st

    def _blend(self, t):
        a, b, r = self.blends[t]
        A, Bi = self.image(a), self.image(b)
        if A is None or Bi is None:
            return self.texture_dds(a if r < 0.5 else b)
        if self.DERIVED_MAX:
            from ...core.transfer.textures import _fit
            A, Bi = _fit(A, self.DERIVED_MAX), _fit(Bi, self.DERIVED_MAX)
        h, w = A.shape[:2]
        if Bi.shape[:2] != (h, w):                    # the same UVs tile both: B resampled onto A's grid
            yi = np.arange(h) * Bi.shape[0] // h
            xi = np.arange(w) * Bi.shape[1] // w
            Bi = Bi[yi][:, xi]
        out = (A.astype(np.float32) * (1 - r) + Bi.astype(np.float32) * r).astype(np.uint8)
        out[..., 3] = 255
        from ...core import dxt
        return dxt.dds_dxt5(out)

    def texture_dds(self, t):
        """a texture stem ("de_dust/x") -> DDS bytes or None"""
        if t in self._tex:
            return self._tex[t]
        if t in self.blends:
            out = self._blend(t)
            self._tex[t] = out
            return out
        data = self.read("materials/" + t + ".vtf")
        out = None
        if data is not None:
            from . import vtf
            try:
                out = vtf.to_dds(data)
            except (vtf.VTFError, ValueError, IndexError):
                out = None
        if len(self._tex) > 400:
            self._tex.clear()
        self._tex[t] = out
        return out

    def image(self, t):
        """(h, w, 4) RGBA of a texture; "#n:<stem>" a normal map with a flat height (Source keeps a specular mask
        in a normal map's alpha, X-Ray a height)"""
        flat = t.startswith("#n:")
        if flat:
            t = t[3:]
        d = self.texture_dds(t)
        if d is None:
            return None
        from ...core import dds
        try:
            w, h, px, _i = dds.decode(d)
        except Exception:  # noqa: BLE001
            return None
        img = np.frombuffer(px, np.uint8).reshape(h, w, 4)
        if flat:
            img = img.copy()
            img[..., 3] = 128
        return img

    def alpha(self, t):
        """share of see-through texels (alpha < 128) of a texture"""
        img = self.image(t)
        return float((img[..., 3] < 128).mean()) if img is not None else 0.0

    # ---- models
    def model(self, path, skin=0, lod=0):
        """a .mdl -> parts in X-Ray space: [{"pos", "nor", "uv", "idx", "mat" (material())}] (cached); lod: the
        level of detail (0 the finest)"""
        key = (path.lower(), skin, lod)
        if key in self._models:
            return self._models[key]
        base = re.sub(r"\.mdl$", "", path.replace("\\", "/").lower())
        parts = []
        u = self.read(base + ".mdl")
        vvd = self.read(base + ".vvd")
        vtx = next((x for x in (self.read(base + s) for s in (".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".vtx")) if x), None)
        if u and vvd and vtx:
            try:
                r = M.read(u, vvd, vtx, skin, lod)
                for p in r["parts"]:
                    mat = next((self.material(c) for c in p["materials"] if self.material(c)["found"]),
                               self.material(p["materials"][0]))
                    if mat["tool"]:
                        continue
                    P, N = xr(p["pos"]), p["nor"] @ C
                    parts.append({"pos": P.astype(np.float32), "nor": N.astype(np.float32), "uv": p["uv"],
                                  "idx": orient(P, p["idx"], N).astype(np.uint32), "mat": mat})
            except (M.MDLError, ValueError, IndexError, KeyError):
                parts = []
        if len(self._models) > 600:
            self._models.clear()
        self._models[key] = parts
        return parts


# ------------------------------------------------------------------ a map
SPAWNS = re.compile(r"^info_player_(counterterrorist|terrorist|deathmatch|start)$|^info_deathmatch_spawn$")
PROP_ENTS = re.compile(r"^(prop_|func_breakable|func_physbox|cycler|item_)")


def _light(wl):
    """a world light -> a lamp (X-Ray space) or None. Source lights fall off as I / (c + l d + q d^2); vrad scales I
    so that the brightness is the given one at 100 units for the quadratic and linear ones."""
    I = np.array(wl["intensity"], np.float64)
    imax = float(I.max())
    if imax <= 0:
        return None
    c, l_, q = wl["att"]
    if c == 0 and l_ == 0 and q == 0:
        q = 1.0
    at100 = c + l_ * 100.0 + q * 10000.0
    b = imax / max(at100, 1e-6)
    thr = 0.03                                             # the level where the light no longer shows
    if wl["radius"] > 0:
        rng = wl["radius"]
    elif q > 0:
        rng = (-l_ + np.sqrt(max(l_ * l_ - 4 * q * (c - imax / thr), 0.0))) / (2 * q)
    elif l_ > 0:
        rng = (imax / thr - c) / l_
    else:
        rng = 1000.0
    lp = {"pos": [float(x) for x in xr(wl["origin"])], "color": tuple(float(x) for x in I / imax),
          "brightness": float(np.clip(b, 0.15, 3.0)), "range": float(np.clip(rng * SCALE, 2.0, 30.0)), "anim": ""}
    if wl["type"] == 2:
        d = np.asarray(wl["normal"], np.float64) @ C
        n = np.linalg.norm(d)
        if n > 1e-6:
            lp["dir"] = [float(x) for x in d / n]
            lp["cone"] = float(2 * np.arccos(np.clip(wl["stopdot2"] or wl["stopdot"] or 0.5, -1, 1)))
    return lp


WVT_LEVELS = 5               # WorldVertexTransition: steps between the two textures (0 and 4 are the textures)


def wvt_split(idx, alpha):
    """a displacement blend (WorldVertexTransition: vertex alpha 0 = $basetexture, 1 = $basetexture2) -> the
    triangles by their mean alpha in WVT_LEVELS steps: [(step, triangles)]. X-Ray has no per-vertex blend of two
    textures, so a step between them is a texture of its own: both mixed at that share (the UVs tile both alike)."""
    a = np.asarray(alpha, np.float64)[idx].mean(1)
    k = np.clip(np.rint(a * (WVT_LEVELS - 1)), 0, WVT_LEVELS - 1).astype(np.int64)
    return [(int(s), idx[k == s]) for s in np.unique(k)]


def sector_parts(g, mat, P, N, uv, idx, alpha):
    """one material's static triangles (X-Ray space) -> parts; a material blending two textures (texture2) is cut by
    the vertex alpha (the share of texture2) into WVT_LEVELS steps"""
    base = {"pos": np.asarray(P, np.float32), "nor": np.asarray(N, np.float32), "uv": np.asarray(uv, np.float32),
            "block": mat["name"]}
    if not (mat["texture2"] and mat["texture"]) or alpha is None:
        return [dict(base, idx=np.asarray(idx).astype(np.uint32), mat=mat)]
    out = []
    for k, sub in wvt_split(idx, alpha):
        if k == 0:
            m2 = mat
        elif k == WVT_LEVELS - 1:
            m2 = dict(mat, texture=mat["texture2"], normal=mat["normal2"] or mat["normal"])
        else:
            m2 = dict(mat, texture=g.blend_stem(mat["texture"], mat["texture2"], k, WVT_LEVELS),
                      normal=mat["normal"] if k < WVT_LEVELS / 2 else (mat["normal2"] or mat["normal"]))
        out.append(dict(base, idx=sub.astype(np.uint32), mat=m2))
    return out


def level(g, name):
    """a map -> {"sectors": parts (X-Ray space), "props": [{model, skin, W}], "lamps", "players", "sun",
    "missing", "bsp"}"""
    data = g.read(f"maps/{name}.bsp")
    if data is None:
        raise B.BSPError(f"maps/{name}.bsp not found")
    b = B.BSP(data).read()
    g.set_pak(b.pakfile())
    parts = []
    for td, gr in b.groups.items():
        mat = g.material(b.names[td])
        if mat["tool"]:
            continue
        P, N = xr(gr["pos"]), gr["nor"] @ C
        parts += sector_parts(g, mat, P, N, gr["uv"], orient(P, gr["idx"], N), gr["alpha"])
    props = []
    for sp in b.static_props:
        Wm = B.angle_matrix(sp["angles"], sp["origin"], sp["scale"])
        props.append({"model": sp["model"], "skin": sp["skin"], "W": xr_matrix(Wm), "kind": "prop_static",
                      "solid": sp["solid"]})
    players = []
    for e in b.entities:
        cls = e.get("classname", "")
        if SPAWNS.match(cls):
            players.append((0 if "counter" in cls else 1, [float(x) for x in xr(B.vec(e.get("origin")))]))
        mdl_ = e.get("model", "").lower().replace("\\", "/")
        if mdl_.endswith(".mdl") and PROP_ENTS.match(cls):
            sc = float(e.get("modelscale") or 1.0) or 1.0
            Wm = B.angle_matrix(B.vec(e.get("angles")), B.vec(e.get("origin")), sc)
            props.append({"model": mdl_, "skin": int(float(e.get("skin") or 0)), "W": xr_matrix(Wm), "kind": cls,
                          "solid": 6})
    players.sort(key=lambda x: x[0])
    lamps, sun = [], None
    for wl in b.lights:
        if wl["type"] == 3:                    # the sky light: the sun
            d = np.asarray(wl["normal"], np.float64) @ C
            if np.linalg.norm(d) > 1e-6:
                I = np.array(wl["intensity"], np.float64)
                sun = ([float(x) for x in d / np.linalg.norm(d)], tuple(float(x) for x in I / (I.max() or 1)))
            continue
        if wl["type"] == 5:
            continue
        lp = _light(wl)
        if lp:
            lamps.append(lp)
    return {"sectors": parts, "props": props, "lamps": lamps, "players": [p for _k, p in players], "sun": sun,
            "bsp": b, "skipped": b.skipped, "disp": b.disp_count, "format": f"Source BSP v{b.version}: {name}"}


def tex_name(t):
    t = (t or "").replace("/", "\\").lower()
    return TEX_PREFIX + t if t else ""
