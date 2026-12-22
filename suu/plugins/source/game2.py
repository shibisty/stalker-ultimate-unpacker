"""Counter-Strike 2 (Source 2) as data: files from the open map's VPK (game/csgo/maps/<map>.vpk), loose files and
the VPKs of game/csgo and game/core; materials (vmat_c) resolved to textures (vtex_c as DDS), models (vmdl_c,
meshopt) and maps (world nodes, aggregates, entities) in X-Ray space - the same as Source 1's (game.py: inches,
Z up -> metres, Y up), so the scene code is shared. After gmvjs packages/source2 (map.ts, texture.ts)."""
import os
import re
import threading

import numpy as np

from . import bsp as B, game as G, s2mesh, vpk as K, vtex as VT
from .resource import Resource, ResourceError, arr, num, nums, obj, string

TEX_PREFIX = "cs2\\"
COLOR_KEYS = ("g_tColor", "g_tColor1", "g_tLayer1Color", "g_tColorA", "g_tColorB", "g_tColor2")
COLOR2_KEYS = ("g_tLayer2Color", "g_tColor2", "g_tColorB")
NORMAL_KEYS = ("g_tNormalRoughness", "g_tLayer1NormalRoughness", "g_tNormal", "g_tNormal1", "g_tNormalA")
NORMAL2_KEYS = ("g_tLayer2NormalRoughness", "g_tNormal2", "g_tNormalB")
HIDDEN_SHADER = re.compile(r"^(tools_|sky|csgo_effects|spritecard|visualize|csgo_black_unlit|csgo_sky)")
TOOL_MAT = re.compile(r"^(materials/)?(tools|dev/dev_blend)", re.I)
HIDDEN_CLASS = re.compile(r"^(trigger_|func_buyzone|func_bomb_target|func_hostage_rescue|func_clip|func_nav|"
                          r"func_ladder|env_|info_|light_|point_|logic_|path_|cs_|post_processing|team_|"
                          r"skybox_reference|weapon_|item_)")
HASH = re.compile(r"_(psd|tga|png|jpg|jpeg|tif|tiff|exr|bmp)_[0-9a-f]{5,8}$")
TINT_STEPS = 8               # a tint is quantised to 1/8 per channel (fewer texture variants)
COMPILED = {"vmdl", "vmat", "vtex", "vwnod", "vwrld", "vents", "vmesh", "vmap", "vpcf", "vsnd", "vnmclip"}
LIGHTS = re.compile(r"^light_(omni2|spot|barn|rect|capsule|omni)$")


def strip(p):
    return (p or "").replace("\\", "/").lower().lstrip("/").removesuffix("_c")


def game_dir(root):
    """the CS2 folder game/csgo (with pak01_dir.vpk) of a root (the Steam folder, game/ or game/csgo) or None"""
    if not root or not os.path.isdir(root):
        return None
    for d in (os.path.join(root, "game", "csgo"), os.path.join(root, "csgo"), root):
        if os.path.isfile(os.path.join(d, "pak01_dir.vpk")) and os.path.isfile(os.path.join(d, "gameinfo.gi")):
            return d
    return None


_games, _glock = {}, threading.Lock()


def game(d):
    key = os.path.normcase(os.path.abspath(d))
    with _glock:
        if key not in _games:
            _games[key] = Game2(d)
        return _games[key]


def _from3x4(rows):
    """KV3 3x4 rows (translation last) -> a Source 4x4 row-vector placement"""
    r = np.asarray(rows, np.float64).reshape(3, 4)
    M = np.eye(4)
    M[:3, :3] = r[:, :3].T
    M[3, :3] = r[:, 3]
    return M


def _placement(v):
    """an entity's angles / origin / scales -> a Source 4x4"""
    ang = (nums(v.get("angles")) + [0, 0, 0])[:3]
    org = (nums(v.get("origin")) + [0, 0, 0])[:3]
    sc = nums(v.get("scales"))
    M = B.angle_matrix(ang, org)
    if len(sc) == 3:
        M[:3, :3] = np.diag(sc) @ M[:3, :3]
    return M


def _vals(v):
    """entity values with string vectors ("1 2 3") read as numbers"""
    out = {}
    for k, x in v.items():
        if isinstance(x, str) and k in ("origin", "angles", "scales", "color"):
            try:
                x = np.array([float(t) for t in x.split()])
            except ValueError:
                pass
        out[k] = x
    return out


class Game2(G.Game):
    folder = "cs2"
    DERIVED_MAX = 1024                      # CS2 maps make hundreds of blend steps and tints: kept small

    def __init__(self, d):
        self.dir = d
        self.vpks = [K.VPK(os.path.join(d, "pak01_dir.vpk"))]
        core = os.path.join(os.path.dirname(d), "core", "pak01_dir.vpk")
        if os.path.isfile(core):
            self.vpks.append(K.VPK(core))
        self._lock = threading.Lock()
        self.map_vpk = None
        self.map_name = ""
        self._mats, self._tex, self._raw, self._models = {}, {}, {}, {}
        self.blends = {}
        self.tex_path = {}                  # texture stem -> its vtex path
        self.hemi = set()                   # stems of hemi-octahedral normal maps (NormalRoughness)
        self.derived = {}                   # stem -> ("glass" | "tint", source stem, tint)
        self._tinted = {}
        self.addon = None                   # the open workshop map's addon VPK (csgo_community_addons/<map>)

    def tex_name(self, t):
        t = (t or "").replace("/", "\\").lower()
        return TEX_PREFIX + t if t else ""

    # ---- files
    def read(self, rel):
        rel = strip(rel)
        if rel.rsplit(".", 1)[-1] in COMPILED:
            rel += "_c"
        for v in (self.map_vpk, self.addon):
            if v is not None:
                d = v.read(rel)
                if d is not None:
                    return d
        p = os.path.join(self.dir, *rel.split("/"))
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
        for v in self.vpks:
            d = v.read(rel)
            if d is not None:
                return d
        return None

    def open_map(self, name):
        with self._lock:
            if self.map_name == name:
                return
            p = os.path.join(self.dir, "maps", name + ".vpk")
            if not os.path.isfile(p):
                raise ResourceError(f"maps/{name}.vpk not found")
            for v in (self.map_vpk, self.addon):
                if v is not None:
                    v.close()
            self.map_vpk = K.VPK(p)
            ad = os.path.join(os.path.dirname(self.dir), "csgo_community_addons", name, name + "_dir.vpk")
            self.addon = K.VPK(ad) if os.path.isfile(ad) else None
            self.map_name = name
            self._models, self._mats, self._tex, self._raw, self._tinted = {}, {}, {}, {}, {}
            self.derived, self.blends = {}, {}

    def maps(self):
        md = os.path.join(self.dir, "maps")
        if not os.path.isdir(md):
            return []
        return sorted(f[:-4] for f in os.listdir(md) if f.lower().endswith(".vpk") and not f.lower().endswith("_vanity.vpk"))

    # ---- materials
    def _stem(self, vtex_path):
        p = strip(vtex_path)
        st = HASH.sub("", re.sub(r"\.vtex$", "", re.sub(r"^materials/", "", p)))
        self.tex_path.setdefault(st, p)
        return st

    def material(self, name):
        key = strip(name)
        m = self._mats.get(key)
        if m is not None:
            return m
        m = {"name": re.sub(r"\.vmat$", "", re.sub(r"^materials/", "", key)), "texture": "", "texture2": "",
             "normal": "", "normal2": "", "specular": "", "alpha": False, "trans": False, "water": False,
             "tool": bool(TOOL_MAT.match(key)), "found": False, "shader": "", "overlay": False}
        data = self.read(key) if key else None
        if data is not None:
            try:
                d = obj(Resource(data).kv("DATA")) or {}
            except (ResourceError, ValueError, IndexError):
                d = {}
            if d:
                m["found"] = True
                sh = string(d.get("m_shaderName")).lower().removesuffix(".vfx")
                tex = {string(o.get("m_name")): string(o.get("m_pValue")) for o in map(obj, arr(d.get("m_textureParams"))) if o}
                ints = {string(o.get("m_name")): num(o.get("m_nValue")) for o in map(obj, arr(d.get("m_intParams"))) if o}

                def first(keys):
                    return next((tex[k] for k in keys if tex.get(k)), "")
                c1 = first(COLOR_KEYS)
                # layer 2: csgo_lightmappedgeneric with F_LAYERS (g_tLayer2Color), csgo_environment_blend and the
                # 2-way blends (g_tColor2); the vertex paint's red is its share (green: layer 3, blue: wetness)
                c2 = first(COLOR2_KEYS) if (ints.get("F_LAYERS") or "blend" in sh or tex.get("g_tColor2")) else ""
                n1, n2 = first(NORMAL_KEYS), first(NORMAL2_KEYS) if c2 else ""
                m["shader"] = sh
                m["texture"] = self._stem(c1) if c1 else ""
                m["texture2"] = self._stem(c2) if c2 and strip(c2) != strip(c1) else ""
                for k, p in (("normal", n1), ("normal2", n2)):
                    if p and not re.search(r"default_normal", p):
                        m[k] = self._stem(p)
                        if "NormalRoughness" in next(n for n in tex if tex[n] == p):
                            self.hemi.add(m[k])
                if "glass" in sh and not c1 and tex.get("g_tGlassTintColor"):
                    m["texture"] = self.glass_stem(self._stem(tex["g_tGlassTintColor"]))
                    m["trans"] = m["glass"] = True
                floats = {string(o.get("m_name")): num(o.get("m_flValue"), 1.0) for o in map(obj, arr(d.get("m_floatParams"))) if o}
                m["notint"] = bool(ints.get("F_NOTINT"))
                m["tintamount"] = float(floats.get("g_flModelTintAmount", 1.0))
                if ints.get("F_TINT_MASK") and tex.get("g_tTintMask"):
                    m["tintmask"] = self._stem(tex["g_tTintMask"])
                m["water"] = "water" in sh
                m["overlay"] = "overlay" in sh or bool(ints.get("F_OVERLAY") or ints.get("F_DECAL_TEXTURE"))
                m["alpha"] = bool(ints.get("F_ALPHA_TEST")) or m["overlay"]
                m["trans"] = (bool(ints.get("F_TRANSLUCENT")) or m.get("glass", False)) and not m["overlay"]
                if HIDDEN_SHADER.match(sh) or ints.get("F_ADDITIVE_BLEND"):
                    m["tool"] = True
        if not m["found"]:
            m["tool"] = True                    # not in the game's files (a workshop map without its addon): hidden
        self._mats[key] = m
        return m

    def material_with(self, name, override):
        """a material with its draw call's material replaced (a skin) -> material()"""
        return self.material(override.get(strip(name), name) if override else name)

    # ---- derived textures: glass, tints
    def glass_stem(self, t):
        st = t + "_glass"
        self.derived[st] = ("glass", t, None)
        return st

    def tint_stem(self, t, rgb, mask=""):
        """texture t times a tint (0..1 per channel, quantised to 1/TINT_STEPS) where the mask is (everywhere
        without one) -> the stem of that variant"""
        if not t:
            return t
        q = tuple(int(np.clip(round(c * TINT_STEPS), 0, TINT_STEPS)) for c in rgb)
        if min(q) >= TINT_STEPS - 1:
            return t
        st = f"{t}_tint{q[0]:02d}{q[1]:02d}{q[2]:02d}{'m' if mask else ''}"
        self.derived[st] = ("tint", t, tuple(c / float(TINT_STEPS) for c in q), mask)
        return st

    def tinted(self, mat, rgb):
        if rgb is None or not mat["texture"] or mat.get("notint") or mat["tool"]:
            return mat
        a = mat.get("tintamount", 1.0)
        rgb = [1.0 - a * (1.0 - c) for c in rgb]
        if min(rgb) >= 1 - 1.5 / TINT_STEPS:
            return mat
        t1 = self.tint_stem(mat["texture"], rgb, mat.get("tintmask", ""))
        if t1 == mat["texture"]:
            return mat
        key = (mat["name"], t1)
        m = self._tinted.get(key)
        if m is None:
            m = self._tinted[key] = dict(mat, name=f"{mat['name']}#{t1.rsplit('_tint', 1)[1]}", texture=t1,
                                         texture2=self.tint_stem(mat["texture2"], rgb, mat.get("tintmask", "")))
        return m

    # ---- textures
    def _raw_dds(self, t):
        """(DDS bytes, vtex format) of a stem, as the vtex has it"""
        if t in self._raw:
            return self._raw[t]
        data = self.read(self.tex_path.get(t) or ("materials/" + t + ".vtex"))
        out = None
        if data is not None:
            try:
                out = VT.to_dds(data)
            except (VT.VtexError, ResourceError, ValueError, IndexError, KeyError):
                out = None
        if len(self._raw) > 64:
            self._raw.clear()
        self._raw[t] = out
        return out

    def texture_dds(self, t):
        if t in self._tex:
            return self._tex[t]
        if t in self.blends:
            out = self._blend(t)
        elif t in self.derived:
            img = self.image(t)
            from ...core import dxt
            out = dxt.dds_dxt5(img) if img is not None else None
        else:
            r = self._raw_dds(t)
            out = None
            if r is not None:
                if r[1] in (VT.DXT1, VT.DXT5):
                    out = r[0]
                else:
                    img = self.image(t)
                    if img is not None:
                        from ...core import dxt
                        out = dxt.dds_dxt5(img)
        if len(self._tex) > 400:
            self._tex.clear()
        self._tex[t] = out
        return out

    def image(self, t):
        """(h, w, 4) RGBA; "#n:<stem>" a normal map as RGB = xyz with a flat height (CS2's NormalRoughness maps are
        hemi-octahedral: RG = the normal, B = roughness)"""
        flat = t.startswith("#n:")
        if flat:
            t = t[3:]
        if t in self.derived:
            kind, src, tint = self.derived[t][:3]
            mask = self.derived[t][3] if len(self.derived[t]) > 3 else ""
            img = self.image(src)
            if img is None:
                return None
            from ...core.transfer.textures import _fit
            img = _fit(img, self.DERIVED_MAX).copy()
            if kind == "tint":
                k = np.array(tint, np.float32)
                mk = self.image(mask) if mask else None
                if mk is not None:                  # the tint where the mask (red) is
                    h, w = img.shape[:2]
                    m = mk[(np.arange(h) * mk.shape[0] // h)][:, (np.arange(w) * mk.shape[1] // w), 0].astype(np.float32) / 255
                    k = 1.0 - m[..., None] * (1.0 - k)
                img[..., :3] = np.clip(img[..., :3].astype(np.float32) * k, 0, 255).astype(np.uint8)
            else:                               # glass: the tint colour map, about a third opaque
                img[..., 3] = 90
            return img
        if t in self.blends:
            d = self.texture_dds(t)
        else:
            r = self._raw_dds(t)
            d = r[0] if r else None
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
            if t in self.hemi:
                x = img[..., 0].astype(np.float32) / 255.0
                y = img[..., 1].astype(np.float32) / 255.0
                nx, ny = x + y - 1.0, x - y
                nz = 1.0 - np.abs(nx) - np.abs(ny)
                n = np.stack([nx, ny, nz], -1)
                n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
                img[..., :3] = np.clip((n + 1) * 127.5, 0, 255).astype(np.uint8)
            img[..., 3] = 128
        return img

    # ---- models
    def _parts(self, res, draws=None, skin=0):
        """render parts (Source space) with their materials (hidden ones dropped); skin: a material group's index or
        name (its materials replace the default group's, place by place)"""
        out = []
        over = self._skin(res, skin) if skin else None
        for p in draws if draws is not None else s2mesh.model_meshes(res, self.read):
            if not p:
                continue
            mat = self.material_with(p["material"], over)
            tint = p.get("tint")
            if tint is not None and len(tint) >= 3 and not mat["tool"]:
                mat = self.tinted(mat, [float(x) for x in tint[:3]])
            if mat["tool"]:
                continue
            out.append((p, mat))
        return out

    @staticmethod
    def _skin(res, skin):
        """{default material: the skin's} of a model's material groups"""
        groups = [obj(gr) or {} for gr in arr((obj(res.kv("DATA")) or {}).get("m_materialGroups"))]
        if len(groups) < 2:
            return None
        if isinstance(skin, str) and not skin.lstrip("-").isdigit():
            k = next((i for i, gr in enumerate(groups) if string(gr.get("m_name")).lower() == skin.lower()), 0)
        else:
            k = int(skin)
        if not 0 < k < len(groups):
            return None
        a = [strip(string(x)) for x in arr(groups[0].get("m_materials"))]
        b = [strip(string(x)) for x in arr(groups[k].get("m_materials"))]
        return {x: y for x, y in zip(a, b) if y}

    def model(self, path, skin=0, lod=0):
        key = (strip(path), skin)
        if key in self._models:
            return self._models[key]
        parts = []
        data = self.read(key[0])
        if data is not None:
            try:
                for p, mat in self._parts(Resource(data), skin=skin):
                    P, N = G.xr(p["pos"]), p["nor"] @ G.C
                    if mat["overlay"]:
                        P = P + N * 0.005
                    parts.append({"pos": P.astype(np.float32), "nor": N.astype(np.float32), "uv": p["uv"],
                                  "idx": G.orient(P, p["idx"], N).astype(np.uint32), "mat": mat})
            except (ResourceError, ValueError, IndexError, KeyError):
                parts = []
        if len(self._models) > 600:
            self._models.clear()
        self._models[key] = parts
        return parts

    # ---- a map
    def level(self, name, progress=None):
        """a map -> {"sectors", "props", "lamps", "players", "sun", "format"} as game.level does for Source 1:
        the world nodes' scene objects and aggregate fragments are static (one part per material, a two-layer
        material cut in blend steps by the vertex paint), entities with a model are props"""
        self.open_map(name)
        wu = self.read(f"maps/{name}/world.vwrld")
        wd = obj(Resource(wu).kv("DATA")) if wu is not None else None
        if wd is None:
            raise ResourceError(f"maps/{name}/world.vwrld_c not found")
        groups = {}                 # material key -> [pos, nor, uv, idx, paint, n]
        stats = {"objects": 0, "fragments": 0, "missing": set()}

        def tint_of(v, scale):
            t = nums(v)[:3]
            if len(t) < 3 or max(t) <= 0:
                return None
            t = [x / scale for x in t] if max(t) > 1.0 else t
            return t if min(t) < 1 - 1.5 / TINT_STEPS else None

        def put(p, mat, M, tint=None):
            if tint is not None:
                mat = self.tinted(mat, tint)
            R, t = M[:3, :3], M[3, :3]
            P = p["pos"] @ R + t
            N = p["nor"] @ R
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            if np.linalg.det(R) < 0:
                idx = p["idx"][:, [0, 2, 1]]
            else:
                idx = p["idx"]
            g = groups.setdefault(mat["name"], {"mat": mat, "pos": [], "nor": [], "uv": [], "idx": [], "paint": [], "n": 0})
            g["pos"].append(P)
            g["nor"].append(N)
            g["uv"].append(p["uv"])
            g["idx"].append(idx.astype(np.int64) + g["n"])
            pt = p.get("paint")
            g["paint"].append(pt[:, 0].astype(np.float32) / 255.0 if pt is not None else np.zeros(len(P), np.float32))
            g["n"] += len(P)

        ident = np.eye(4)
        nodes = arr(wd.get("m_worldNodes"))
        for ni, node in enumerate(nodes):
            prefix = strip(string((obj(node) or {}).get("m_worldNodePrefix")))
            u = self.read(prefix + ".vwnod")
            if u is None:
                stats["missing"].add(prefix)
                continue
            nd = obj(Resource(u).kv("DATA")) or {}
            sos = arr(nd.get("m_sceneObjects"))
            ags = arr(nd.get("m_aggregateSceneObjects"))
            for k, so in enumerate(sos):
                o = obj(so) or {}
                path = string(o.get("m_renderableModel"))
                d = self.read(path) if path else None
                if d is None:
                    if path:
                        stats["missing"].add(path)
                    continue
                rows = [x for r in arr(o.get("m_vTransform")) for x in nums(r)]
                M = _from3x4(rows) if len(rows) == 12 else ident
                tint = tint_of(o.get("m_vTintColor"), 255.0)
                for p, mat in self._parts(Resource(d)):
                    put(p, mat, M, tint)
                stats["objects"] += 1
            for k, ag in enumerate(ags):
                if progress and k % 20 == 0:
                    progress(ni + k / max(len(ags), 1), len(nodes))
                a = obj(ag) or {}
                path = string(a.get("m_renderableModel"))
                d = self.read(path) if path else None
                if d is None:
                    if path:
                        stats["missing"].add(path)
                    continue
                res = Resource(d)
                draws = s2mesh.embedded_draws(res, 0)
                if not draws:
                    continue
                frags = [obj(f) or {} for f in arr(a.get("m_aggregateMeshes"))]
                if frags and "m_nDrawCallIndex" not in frags[0]:
                    continue
                transforms = [nums(t) for t in arr(a.get("m_fragmentTransforms"))]
                comb = {}
                for f in frags:
                    s_ = int(num(f.get("m_nLODSetupIndex"), -1))
                    comb[s_] = comb.get(s_, 0) | int(num(f.get("m_nLODGroupMask")))
                ti = 0
                for f in frags:
                    M = ident
                    if f.get("m_bHasTransform"):
                        tr = transforms[ti] if ti < len(transforms) else []
                        ti += 1
                        if len(tr) == 12:
                            M = _from3x4(tr)
                    mask = int(num(f.get("m_nLODGroupMask")))
                    allm = comb.get(int(num(f.get("m_nLODSetupIndex"), -1)), 0)
                    if mask and allm and (mask & (allm & -allm)) == 0:
                        continue
                    di = int(num(f.get("m_nDrawCallIndex")))
                    dm = draws[di] if 0 <= di < len(draws) else None
                    if not dm:
                        continue
                    mat = self.material(dm["material"])
                    if mat["tool"]:
                        continue
                    put(dm, mat, M, tint_of(f.get("m_vTintColor"), 255.0))
                    stats["fragments"] += 1

        sectors = []
        for key, g in groups.items():
            mat = g["mat"]
            P = G.xr(np.concatenate(g["pos"]))
            N = np.concatenate(g["nor"]) @ G.C
            if mat["overlay"]:
                P = P + N * 0.005
            idx = G.orient(P, np.concatenate(g["idx"]), N)
            sectors += G.sector_parts(self, mat, P, N, np.concatenate(g["uv"]), idx,
                                      np.concatenate(g["paint"]) if mat["texture2"] else None)

        # entities: props, lights, the sun, spawns
        props, lamps, players, sun = [], [], [], None

        def lump(path, depth=0):
            u = self.read(path)
            if u is None or depth > 4:
                return
            ed = obj(Resource(u).kv("DATA")) or {}
            for c in arr(ed.get("m_childLumps")):
                lump(string(c), depth + 1)
            for ev in arr(ed.get("m_entityKeyValues")):
                v = obj((obj((obj(ev) or {}).get("keyValues3Data")) or {}).get("values"))
                if v:
                    yield_.append(_vals(v))
        yield_ = []
        for lp in arr(wd.get("m_entityLumps")):
            lump(string(lp))
        for v in yield_:
            cls = string(v.get("classname"))
            if v.get("enabled") is False or v.get("StartDisabled") is True:
                continue
            org = (nums(v.get("origin")) + [0, 0, 0])[:3]
            if G.SPAWNS.match(cls):
                players.append((0 if "counter" in cls else 1, [float(x) for x in G.xr(org)]))
                continue
            if cls == "light_environment" and sun is None:
                fwd = _placement(v)[0, :3]
                col = np.array(nums(v.get("color"))[:3] or [255, 255, 255], np.float64)
                d = fwd @ G.C
                sun = ([float(x) for x in d / max(np.linalg.norm(d), 1e-9)], tuple(float(x) for x in col / (col.max() or 1)))
                continue
            if LIGHTS.match(cls):
                lp = _light(v)
                if lp:
                    lamps.append(lp)
                continue
            model = string(v.get("model"))
            if not model or HIDDEN_CLASS.match(cls) or num(v.get("renderamt"), 255) == 0:
                continue
            skin = v.get("skin")
            skin = string(skin) if isinstance(skin, str) else int(num(skin))
            if isinstance(skin, str) and skin.lstrip("-").isdigit():
                skin = int(skin)
            if skin in ("", "default"):
                skin = 0
            if not self.model(model, skin):          # physics only (a conveyor's volume, a clip): nothing to see
                continue
            props.append({"model": strip(model), "skin": skin, "W": G.xr_matrix(_placement(v)), "kind": cls, "solid": 6})
        players.sort(key=lambda x: x[0])
        return {"sectors": sectors, "props": props, "lamps": lamps, "players": [p for _k, p in players], "sun": sun,
                "format": f"Source 2 (CS2): {name}", "objects": stats["objects"], "fragments": stats["fragments"],
                "missing": sorted(stats["missing"])[:20], "disp": 0}


def _light(v):
    """a Source 2 light entity -> a lamp (X-Ray space) or None. brightness_legacy is the old linear brightness
    (2 ** brightness, stops); range in inches"""
    col = np.array(nums(v.get("color"))[:3] or [255, 255, 255], np.float64)
    if col.max() <= 0:
        return None
    b = num(v.get("brightness_legacy"), None)
    if not isinstance(b, (int, float)) or b != b:
        b = 2.0 ** float(num(v.get("brightness"), 1.0))
    b *= float(num(v.get("brightnessscale"), 1.0))
    if b <= 0:
        return None
    rng = float(num(v.get("range"), 512.0))
    lp = {"pos": [float(x) for x in G.xr((nums(v.get("origin")) + [0, 0, 0])[:3])],
          "color": tuple(float(x) for x in col / col.max()), "brightness": float(np.clip(b / 8.0, 0.15, 2.0)),
          "range": float(np.clip(rng * G.SCALE, 2.0, 30.0)), "anim": ""}
    cls = string(v.get("classname"))
    outer = float(num(v.get("outer_angle"), num(v.get("outerconeangle"), 45.0)))
    if cls in ("light_spot", "light_barn", "light_rect") or (cls == "light_omni2" and outer < 179):
        fwd = _placement(v)[0, :3] @ G.C
        n = np.linalg.norm(fwd)
        if n > 1e-6:
            lp["dir"] = [float(x) for x in fwd / n]
            cone = 120.0 if cls in ("light_barn", "light_rect") else min(2 * outer, 170.0)
            lp["cone"] = float(np.radians(cone))
    return lp
