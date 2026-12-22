"""An Unreal Engine 5 game opened from its IoStore containers (S.T.A.L.K.E.R. 2): packages looked up by name across
all containers, native classes from global.utoc, the class schema, and what the viewer needs - a package's
Texture2D as DDS, a StaticMesh / SkeletalMesh with the base colour textures of its materials. A port of the parts
of gmvjs @gmvjs/unreal5 load.ts / model.ts that show single assets."""
import glob
import os
import re
import struct
import threading

import numpy as np

from . import iostore, mesh as M, schema as S, texture as T, zen
from .props import PropsReader, Reader, Ref

TEXTURE_SIZE = 2048
MAP_TEXTURE_SIZE = 512          # textures of levels: many at once
SCALE = 0.01                    # cm -> m
TERRAIN_COLOR = "/Game/_Stalker_2/Materials/Material_Terrain/Textures/HLOD/T_lv_ter_hlod_Diffuse"
TERRAIN_QUADS = 8128            # landscape quads the colour map covers (8192 px)
COLOR_TILE = 1024               # colour map pieces for the viewer: px at their mip
SHADER_OF = ("default", "def_shaders\\def_aref", "def_shaders\\def_trans")
HIDDEN_MATERIAL = re.compile(r"WorldGridMaterial$", re.I)


class UeError(ValueError):
    pass


def paks_dir(root):
    """the Paks folder of a game root (the Steam folder, <game>/Content or Paks itself) with global.utoc, or None"""
    if not root or not os.path.isdir(root):
        return None
    cands = [root, os.path.join(root, "Paks"), os.path.join(root, "Content", "Paks")]
    cands += glob.glob(os.path.join(root, "*", "Content", "Paks"))
    for d in cands:
        if os.path.isfile(os.path.join(d, "global.utoc")):
            return d
    return None


_games, _glock = {}, threading.Lock()


def game(paks):
    key = os.path.normcase(os.path.abspath(paks))
    with _glock:
        if key not in _games:
            _games[key] = UeGame(paks)
        return _games[key]


def xr(p):
    """UE (cm, X fwd, Y right, Z up, left-handed) -> X-Ray (m, Y up, left-handed): a cyclic swap keeps the hand"""
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 1], p[..., 2], p[..., 0]], -1) * SCALE


class UeGame:
    def __init__(self, paks):
        self.paks = paks
        self.readers = []
        self.nanite = None             # a spec of nanite.error_of: mesh_parts reads LOD 0 from the Nanite data
        self.nanite_stats = {}
        self._cuts = {}
        self.errors = []
        for u in sorted(glob.glob(os.path.join(paks, "*.utoc"))):
            try:
                self.readers.append(iostore.IoStoreReader(u))
            except (iostore.IoStoreError, OSError) as e:
                self.errors.append(f"{os.path.basename(u)}: {e}")
        self.by_name = {}              # package name (lower case) or name.ext -> (reader, chunk)
        self.so = None
        for rd in self.readers:
            for i, c in enumerate(rd.toc.chunks):
                if c.type == iostore.SCRIPT_OBJECTS and self.so is None:
                    self.so = zen.ScriptObjects(rd.read(i))
                if not c.path:
                    continue
                pn = iostore.package_name_of(c.path)
                if pn:
                    m = re.search(r"\.(ubulk|uptnl|m\.ubulk)$", c.path, re.I)
                    key = (f"{pn}.{m.group(1)}" if m else pn).lower()
                    self.by_name.setdefault(key, (rd, i))
        if self.so is None:
            raise UeError("нет global.utoc: откройте папку игры (или Content/Paks) целиком")
        self._schema = None
        self._props = None
        self._tex = {}
        self._mat = {}
        self._lock = threading.RLock()
        self._pk = {}                  # parsed packages of levels (LRU by insertion)
        self._meshes = {}
        self._archetypes = {}
        self._cutout = {}
        self._grids = {}
        self._color = None

    @property
    def props(self):
        if self._props is None:
            self._schema = S.stalker2()
            self._props = PropsReader(self._schema)
        return self._props

    def close(self):
        for r in self.readers:
            r.close()

    # ---- packages
    def find(self, name):
        n = name.lower()
        hit = self.by_name.get(n)
        if hit is None and "." in n.rsplit("/", 1)[-1]:
            hit = self.by_name.get(n.rsplit(".", 1)[0])
        return hit

    def open_chunk(self, rd, ci, name=None):
        pk = zen.parse(rd.read(ci))
        pname = iostore.package_name_of(rd.toc.chunks[ci].path) or name or pk.name

        def bulk(file, off, size):
            hit = self.find(f"{pname}.{file}")
            if hit is None:
                raise UeError(f"нет {pname}.{file}")
            return hit[0].read_range(hit[1], off, size)
        return pk, bulk

    def package(self, name):
        hit = self.find(name)
        return self.open_chunk(hit[0], hit[1], name) if hit else (None, None)

    def class_name(self, e):
        return self.so.name(e.class_index)

    def read_props(self, pk, e):
        cls = self.class_name(e)
        if cls is None:
            raise UeError(f"класс экспорта {e.name} не встроенный (Blueprint) — пока не поддерживается")
        r = Reader(pk.bytes, e.offset, e.offset + e.size, pk.names)
        return self.props.read(r, cls), r

    def ref_target(self, pk, ref):
        """-> (package, hash or None, export index or None) or None"""
        if not isinstance(ref, Ref) or not ref.ref:
            return None
        if ref.ref > 0:
            return (pk.name, None, ref.ref - 1)
        t = zen.resolve_import(pk, -ref.ref - 1, self.so)
        return (t[1], t[2], None) if t and t[0] == "package" else None

    @staticmethod
    def pick_export(pk, h=None, index=None):
        if index is not None:
            return pk.exports[index] if 0 <= index < len(pk.exports) else None
        short = pk.name.rsplit("/", 1)[-1]
        if h is not None:
            e = next((x for x in pk.exports if x.public_hash == h), None)
            if e:
                return e
        return next((x for x in pk.exports if x.name == short), pk.exports[0] if pk.exports else None)

    # ---- textures
    def texture_dds(self, name, h=None, size=TEXTURE_SIZE):
        key = (name.lower(), size)
        with self._lock:
            if key in self._tex:
                return self._tex[key]
        out = None
        if name.startswith("mat:"):
            from ...core import dxt
            img = self.material_image(name, min(size, 1024))
            out = dxt.dds_dxt5(img) if img is not None else None
            with self._lock:
                self._tex[key] = out
            return out
        try:
            pk, bulk = self.package(name)
            e = self.pick_export(pk, h) if pk else None
            if e is not None and self.class_name(e) == "Texture2D":
                _p, r = self.read_props(pk, e)
                t = T.read_texture2d(r, pk)
                out = T.to_dds(t, bulk, size)[0] if t else None
        except (ValueError, KeyError, IndexError):
            out = None
        with self._lock:
            if len(self._tex) > 300:
                self._tex.clear()
            self._tex[key] = out
        return out

    def material_params(self, name, h=None, depth=0):
        """texture, vector and scalar parameters of a material (instance) with its parents' (the child's win):
        {"tex": {name: (package, hash)}, "vec": {name: [r, g, b, a]}, "scal": {name: float}}"""
        key = ("params", name.lower(), h)
        if key in self._mat:
            return self._mat[key]
        out = {"tex": {}, "vec": {}, "scal": {}, "switch": {}}
        if depth <= 8 and name:
            try:
                pk = self.level_package(name)
                e = self.pick_export(pk, h) if pk else None
                props = self.read_props(pk, e)[0] if e is not None else None
            except (ValueError, KeyError, IndexError, struct.error):
                props, pk = None, None
            if props is not None:
                parent = self.ref_target(pk, props.get("Parent"))
                if parent:
                    up = self.material_params(parent[0], parent[1], depth + 1)
                    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in up.items()}
                for tp in props.get("TextureParameterValues") or []:
                    pn = str(((tp.get("ParameterInfo") or {}).get("Name")) or "").strip()
                    t = self.ref_target(pk, tp.get("ParameterValue"))
                    if t:
                        out["tex"][pn] = (t[0], t[1])
                    else:
                        out["tex"].pop(pn, None)
                for vp in props.get("VectorParameterValues") or []:
                    pn = str(((vp.get("ParameterInfo") or {}).get("Name")) or "").strip()
                    if isinstance(vp.get("ParameterValue"), list):
                        out["vec"][pn] = [float(x) for x in vp["ParameterValue"]]
                for sw in (props.get("StaticParametersRuntime") or props.get("StaticParameters") or {}).get(
                        "StaticSwitchParameters") or []:
                    pn = str(((sw.get("ParameterInfo") or {}).get("Name")) or "").strip()
                    if pn:
                        out["switch"][pn] = sw.get("Value") is True
                ov = props.get("BasePropertyOverrides") or {}
                for src in (props, ov):
                    if src.get("OpacityMaskClipValue") is not None:
                        out["clip"] = float(src["OpacityMaskClipValue"])
                for sp in props.get("ScalarParameterValues") or []:
                    pn = str(((sp.get("ParameterInfo") or {}).get("Name")) or "").strip()
                    try:
                        out["scal"][pn] = float(sp.get("ParameterValue") or 0.0)
                    except (TypeError, ValueError):
                        pass
        self._mat[key] = out
        return out

    def material_textures(self, name, h=None, depth=0):
        """(base colour, normal, names) of a material (instance), parents followed. A base is (parameter, package,
        hash); a material whose look is made of several textures (S.T.A.L.K.E.R. 2's layered tiles with an RGB
        mask, foliage with a separate opacity mask) gets ("recipe", "mat:<material>@<hash>", None): the texture
        is baked (material_image)."""
        key = ("tex", name.lower(), h)
        if key in self._mat:
            return self._mat[key]
        prm = self.material_params(name, h)
        tex = prm["tex"]
        names = [f"{k}: {v[0].rsplit('/', 1)[-1]}" for k, v in tex.items()]
        mk = "mat:" + name + ("@%x" % h if h is not None else "")
        vt = _use_vt(prm)
        if _recipe(prm):
            base = ("recipe", mk, None)
        else:
            base = _pick_base(tex, vt)
        normal = _pick_param(tex, NORMAL_NAMES, r"_(n|nm|nrm|normal)(_vt)?$", vt)
        out = (base, normal, names)
        self._mat[key] = out
        return out

    def texture_image(self, name, h=None, size=TEXTURE_SIZE):
        """RGBA (h, w, 4) of a Texture2D package (or None)"""
        pk = self.level_package(name)
        e = self.pick_export(pk, h) if pk is not None else None
        if e is None or self.class_name(e) != "Texture2D":
            return None
        t = T.read_texture2d(self.read_props(pk, e)[1], pk)
        return T.to_rgba(t, pk.read_bulk, size) if t is not None else None

    def material_detail(self, key):
        """a layered "mat:" material's base tile as a detail texture -> (texture name, repeats) or None. In the
        game the tile (4096 px) repeats 2 - 8 times over the mesh; baked into the material's one picture each
        repeat keeps 128 - 256 px. X-Ray has detail textures for exactly this"""
        if not key.startswith("mat:"):
            return None
        mpath, _s, hh = key[4:].partition("@")
        try:
            prm = self.material_params(mpath, int(hh, 16) if hh else None)
            if _recipe(prm) != "layered":
                return None
            ref = self._layer_ref(prm, "Base")
            tx, ty = float(prm["scal"].get("Tile_X_Base", 1.0)), float(prm["scal"].get("Tile_Y_Base", 1.0))
        except (ValueError, KeyError, IndexError, struct.error, TypeError):
            return None
        if ref is None or min(tx, ty) < 1.5 or abs(tx - ty) > 0.25 * max(tx, ty):
            return None                     # X-Ray repeats a detail the same along u and v
        return ref[0] + ("#%x" % ref[1] if ref[1] is not None else ""), (tx + ty) / 2

    def detail_image(self, name, size=1024):
        """a tile as an X-Ray detail texture: its colour over its mean, around grey (the engine draws base x detail
        x 2) -> RGBA or None"""
        nm, _s, h = name.partition("#")
        img = self._img((nm, int(h, 16) if h else None), size)
        if img is None:
            return None
        a = img[..., :3].astype(np.float32)
        mean = np.maximum(a.reshape(-1, 3).mean(0), 1.0)
        out = np.empty(img.shape[:2] + (4,), np.uint8)
        out[..., :3] = np.clip(a / mean * 127.5 + 0.5, 0, 255).astype(np.uint8)
        out[..., 3] = 255
        return out

    @staticmethod
    def _layer_ref(prm, c):
        tex, sw = prm["tex"], prm.get("switch", {})
        if sw.get(f"Use{c}") is False or sw.get(f"UseD_{c}") is False:
            return None
        for k in [f"Diffuse_{c}_VT" if v else f"Diffuse_{c}" for v in ((True, False) if _use_vt(prm) else (False, True))]:
            r = tex.get(k)
            if r and not _placeholder(r[0]):
                return r
        return None

    def material_image(self, key, size=1024, flat=False):
        """the baked look of a "mat:" recipe texture: RGBA (size, size, 4) or None. flat: a layered material's
        tiles as their mean colours (the base tile is drawn over it as a detail texture: material_detail)"""
        mpath, _s, hh = key[4:].partition("@")
        prm = self.material_params(mpath, int(hh, 16) if hh else None)
        kind = _recipe(prm)
        try:
            if kind in ("opacity", "rho"):
                h = int(hh, 16) if hh else None
                return self._bake_opacity(prm, size, self.material_kind(mpath, h) == 2)
            if kind == "layered":
                return self._bake_layered(prm, size, flat)
        except (ValueError, KeyError, IndexError, struct.error):
            return None
        return None

    def _img(self, ref, size):
        if not ref or _placeholder(ref[0]):
            return None
        try:
            return self.texture_image(ref[0], ref[1], size)
        except (ValueError, KeyError, IndexError, struct.error):
            return None

    def _bake_opacity(self, prm, size, blended=False):
        """the base colour with the opacity in its alpha: a separate opacity (mask) texture (foliage), or the B of
        an RHO texture (roughness, height, opacity: S.T.A.L.K.E.R. 2's mesh decals - paint chips, rust holes)"""
        tex = prm["tex"]
        base = _pick_base(tex, _use_vt(prm))
        d = self._img((base[1], base[2]) if base else None, size)
        if d is None:
            return None
        d = d.copy()
        ch = 0
        op = self._img(next((tex[k] for k in OPACITY_NAMES if tex.get(k) and not _placeholder(tex[k][0])), None), size)
        if op is None:
            vt = _use_vt(prm)
            ref = (tex.get("RHO_VT") or tex.get("RHO")) if vt else (tex.get("RHO") or tex.get("RHO_VT"))
            op, ch = self._img(ref, size), 2
        if op is not None:
            yi = (np.arange(d.shape[0]) * op.shape[0]) // d.shape[0]
            xi = (np.arange(d.shape[1]) * op.shape[1]) // d.shape[1]
            # the material's clip value (Simplygon's baked foliage: 0.03 - 0.1) becomes 128, X-Ray's alpha test
            c = float(prm.get("clip", 0.3333)) * 255
            o = op[yi][:, xi, ch].astype(np.float32)
            d[..., 3] = o.astype(np.uint8) if blended else np.clip((o - c) * 4 + 128, 0, 255).astype(np.uint8)
        return d

    def _bake_layered(self, prm, size, flat=False):
        """S.T.A.L.K.E.R. 2's layered materials (M_PBR_Vehicle, M_PBR_Metal_DB…): a tiled base and three tiled
        layers coloured by their HUE colours, blended by the R, G, B of the mesh's own "RGB Mask" (its alpha: AO)"""
        tex, vec, sc = prm["tex"], prm["vec"], prm["scal"]
        def layer_ref(c):
            return self._layer_ref(prm, c)
        u = (np.arange(size) + 0.5) / size

        def tiled(ref, tx, ty):
            img = self._img(ref, 256 if flat else 1024)
            if img is None:
                return None
            if flat:
                mean = img[..., :3].reshape(-1, 3).astype(np.float32).mean(0) / 255
                return np.broadcast_to(mean, (size, size, 3)).copy()
            h, w = img.shape[:2]
            xi = (np.floor(u * tx * w).astype(int)) % w
            yi = (np.floor(u * ty * h).astype(int)) % h
            return img[yi][:, xi, :3].astype(np.float32) / 255
        def fit(img):
            yi = (np.arange(size) * img.shape[0]) // size
            xi = (np.arange(size) * img.shape[1]) // size
            return img[yi][:, xi].astype(np.float32) / 255

        def shade(img):              # the tile's light and dark around 1, for a colour put on it
            lum = img.mean(-1, keepdims=True)
            return np.clip(lum / max(float(lum.mean()), 1e-3), 0, 2)
        base = tiled(layer_ref("Base"), sc.get("Tile_X_Base", 1.0), sc.get("Tile_Y_Base", 1.0))
        out = base if base is not None else np.full((size, size, 3), 0.5, np.float32)
        # the paint: HUE where the HUE mask's red says (a vehicle's body colour)
        hue, hm = vec.get("HUE"), self._img(tex.get("HUE Mask"), size)
        if hue is not None and hm is not None:
            k = fit(hm)[..., :1]
            out = out * (1 - k) + shade(out) * np.clip(np.asarray(hue[:3], np.float32), 0, 1) ** (1 / 2.2) * k
        mask = self._img(tex.get("RGB Mask"), size)
        if mask is not None:
            mask = fit(mask)
            for ch, c, word in ((0, "R", "Red"), (1, "G", "Green"), (2, "B", "Blue")):
                ref = layer_ref(c)
                lay = tiled(ref, sc.get(f"Tile_X_{word}", 1.0), sc.get(f"Tile_Y_{word}", 1.0)) if ref else None
                col = vec.get(f"HUE_{c}_Color")
                if lay is None and col is None:
                    continue
                if lay is None:
                    lay = np.ones((size, size, 3), np.float32) * 0.5
                if col is not None:        # the layer's colour over its tile (rust stays dark, dirt its own)
                    lay = np.clip(lay * np.clip(np.asarray(col[:3], np.float32), 0, 1) ** (1 / 2.2) * 2, 0, 1)
                # the masks are soft grunge: only their upper part shows (the material's height blend, roughly)
                m = np.clip((mask[..., ch:ch + 1] - 0.55) * 3.0, 0, 1)
                k = np.clip(m * sc.get(f"Intensity_{word}", 1.0), 0, 1)
                out = out * (1 - k) + lay * k
            ao = 1 - (1 - mask[..., 3:4]) * np.clip(sc.get("AO_Mask_Mult", 1.0), 0, 1)
            out = out * ao
        img = np.empty((size, size, 4), np.uint8)
        img[..., :3] = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
        img[..., 3] = 255
        return img

    # ---- levels (World Partition cells): what core of the map loader needs
    def level_package(self, name):
        """a parsed package with its bulk reader on it (pk.read_bulk), cached for a while; None when missing"""
        key = name.lower()
        with self._lock:
            hit = self._pk.pop(key, None)
            if hit is not None:
                self._pk[key] = hit
                return hit
        pk, bulk = self.package(name)
        if pk is None:
            return None
        pk.read_bulk = bulk
        with self._lock:
            self._pk[key] = pk
            while len(self._pk) > 160:
                self._pk.pop(next(iter(self._pk)))
        return pk

    def exists(self, name):
        return self.find(name) is not None

    def package_names(self, rx):
        """package names (as stored, lower case) matching a regex"""
        r = re.compile(rx, re.I) if isinstance(rx, str) else rx
        return sorted(k for k in self.by_name if "." not in k.rsplit("/", 1)[-1] and r.search(k))

    def release(self):
        """drop the big caches (parsed packages, meshes, textures): after a transfer they hold gigabytes"""
        with self._lock:
            self._pk.clear()
            self._meshes.clear()
            self._tex.clear()
            self._archetypes.clear()
            self._color = None

    def trim_caches(self):
        with self._lock:
            if len(self._meshes) > 2500:
                self._meshes.clear()
            if len(self._archetypes) > 6000:
                self._archetypes.clear()
            if len(self._tex) > 300:
                self._tex.clear()

    def export_props(self, pk, i):
        try:
            return self.read_props(pk, pk.exports[i])[0]
        except (ValueError, KeyError, IndexError, struct.error):
            return None

    def components(self, pk):
        """component exports with their properties merged over their archetypes:
        [{index, name, cls, props, r (after the properties), frm: {prop: package its references use}} | {.., error}]"""
        out = []
        for i, e in enumerate(pk.exports):
            cls = self.class_name(e)
            if not cls or not cls.endswith("Component"):
                continue
            try:
                props, r = self.read_props(pk, e)
                t = self._archetype(pk, e.template_index)
                merged = dict(t[0]) if t else {}
                frm = dict(t[1]) if t else {}
                for k, v in props.items():
                    merged[k] = _merge(merged.get(k), v)
                    frm.pop(k, None)
                out.append({"index": i, "name": e.name, "cls": cls, "props": merged, "r": r, "frm": frm})
            except (ValueError, KeyError, IndexError, struct.error) as ex:
                out.append({"index": i, "name": e.name, "cls": cls, "error": str(ex)})
        return out

    def _archetype(self, pk, index, depth=0):
        """properties of an archetype object (its own archetypes under them) and the package each one's references
        use -> (props, from) or None"""
        if depth > 6 or index == zen.NULL_INDEX:
            return None
        kind = zen.index_type(index)
        if kind == 0:
            return self._archetype_of(pk, pk.exports[index] if 0 <= index < len(pk.exports) else None, depth)
        t = zen.resolve_index(pk, index, self.so) if kind == 2 else None
        if not t or t[0] != "package":
            return None
        key = (t[1].lower(), t[2])
        if key in self._archetypes:
            return self._archetypes[key]
        res = None
        try:
            tp = self.level_package(t[1])
            if tp is not None:
                res = self._archetype_of(tp, next((x for x in tp.exports if x.public_hash == t[2]), None), depth)
        except (ValueError, KeyError, IndexError, struct.error):
            res = None
        self._archetypes[key] = res
        return res

    def _archetype_of(self, pk, e, depth):
        if e is None or not self.class_name(e):
            return None
        own = self.read_props(pk, e)[0]
        base = self._archetype(pk, e.template_index, depth + 1)
        props, frm = (dict(base[0]), dict(base[1])) if base else ({}, {})
        for k, v in own.items():
            props[k] = _merge(props.get(k), v)
            frm[k] = pk
        return props, frm

    def texture_of(self, pk, ref):
        """(UeTexture, bulk reader) of a reference: an export of pk or an imported package; or (None, None)"""
        t = self.ref_target(pk, ref)
        if not t:
            return None, None
        if t[2] is not None:
            src, read = pk, getattr(pk, "read_bulk", None)
            e = pk.exports[t[2]]
        else:
            src = self.level_package(t[0])
            if src is None:
                return None, None
            read = src.read_bulk
            e = self.pick_export(src, t[1])
        if e is None or self.class_name(e) != "Texture2D" or read is None:
            return None, None
        return T.read_texture2d(self.read_props(src, e)[1], src), read

    def texture_rgba(self, pk, ref, size=4096):
        tx, read = self.texture_of(pk, ref)
        return T.to_rgba(tx, read, size) if tx is not None else None

    def read_level_bulk(self, pk, off, size):
        return pk.read_bulk("ubulk", off, size)

    # streaming grids of World Partition
    def grids_of(self, world):
        """StreamingGrids of a persistent World Partition map: [{name, origin, cell}]"""
        e = next((x for x in world.exports if self.class_name(x) == "WorldPartitionRuntimeSpatialHash"), None)
        if e is None:
            return []
        out = []
        for g in self.read_props(world, e)[0].get("StreamingGrids") or []:
            name, size = str(g.get("GridName") or ""), float(g.get("CellSize") or 0)
            o = g.get("Origin")
            if name and size > 0:
                out.append({"name": name, "origin": [float(x) for x in o] if isinstance(o, list) else [0.0, 0.0, 0.0],
                            "cell": size})
        return out

    def streaming_grids(self, cell):
        """grids of the World Partition map a cell belongs to (read once per map)"""
        lv = next((e for e in cell.exports if self.class_name(e) == "Level"), None)
        ref = self.read_props(cell, lv)[0].get("WorldPartitionRuntimeCell") if lv is not None else None
        persistent = (ref.get("soft") or "").split(".")[0] if isinstance(ref, dict) else ""
        if not persistent:
            return []
        key = persistent.lower()
        if key not in self._grids:
            w = self.level_package(persistent)
            self._grids[key] = self.grids_of(w) if w is not None else []
        return self._grids[key]

    def grid_cells(self, folder, g, box, want=lambda n: True, max_n=16, min_level=0):
        """existing cells of a grid over a UE XY box (all levels: cells of 2^L × the size) -> [(package, grid)]"""
        out = []
        for level in range(min_level, 10):
            if len(out) >= max_n:
                break
            size = g["cell"] * 2 ** level

            def ix(v, k):
                return int(np.floor((v - g["origin"][k]) / size))
            for y in range(ix(box[1] + 1, 1), ix(box[3] - 1, 1) + 1):
                for x in range(ix(box[0] + 1, 0), ix(box[2] - 1, 0) + 1):
                    name = f"{folder}{g['name']}_L{level}_X{x}Y{y}"
                    if len(out) >= max_n or not want(name) or not self.exists(name):
                        continue
                    try:
                        p = self.level_package(name)
                    except (ValueError, KeyError, IndexError, struct.error):
                        p = None
                    if p is not None:
                        out.append((p, g["name"]))
        return out

    def area_cells(self, cell, max_n=16):
        """the area of a small cell (<= 127 m) in the other content grids -> ([(package, grid)], box) or None"""
        from .map import grid_of
        m = re.search(r"_L0_X(-?\d+)Y(-?\d+)(?:_DL\w+)?$", cell.name)
        grid = grid_of(cell.name)
        grids = self.streaming_grids(cell)
        own = next((g for g in grids if g["name"] == grid), None)
        if not m or own is None or own["cell"] > 12700 or re.match(r"HLOD", grid, re.I):
            return None
        x0, y0 = own["origin"][0] + int(m.group(1)) * own["cell"], own["origin"][1] + int(m.group(2)) * own["cell"]
        box = (x0, y0, x0 + own["cell"], y0 + own["cell"])
        folder = cell.name[:cell.name.rfind("/") + 1]
        cells = []
        for g in grids:
            if re.search(r"^HLOD|Navigation|RainShadow|Terrain|Landscape|^BakedFoliageGrid$", g["name"], re.I):
                continue
            cells += self.grid_cells(folder, g, box, lambda n: n != cell.name, max_n - len(cells))
        return cells, box

    def terrain_cells(self, cell, box, max_n=8):
        folder = cell.name[:cell.name.rfind("/") + 1]
        out = []
        for g in self.streaming_grids(cell):
            if re.search(r"terrain|landscape", g["name"], re.I) and not re.match(r"HLOD", g["name"], re.I):
                out += [p for p, _g in self.grid_cells(folder, g, box, max_n=max_n - len(out))]
        return out

    # the colour map of the whole landscape (terrain HLOD diffuse: a virtual texture, DXT1, 8192²)
    def terrain_color(self):
        """(UeTexture, bulk reader) or None"""
        if self._color is None:
            self._color = False
            try:
                pk = self.level_package(TERRAIN_COLOR)
                e = next((x for x in pk.exports if self.class_name(x) == "Texture2D"), None) if pk else None
                t = T.read_texture2d(self.read_props(pk, e)[1], pk) if e is not None else None
                if t is not None and t.vt:
                    self._color = (t, pk.read_bulk)
            except (ValueError, KeyError, IndexError, struct.error):
                self._color = False
        return self._color or None

    def color_tile_dds(self, level, tx, ty):
        """a COLOR_TILE piece of the colour map's mip `level` as DDS (resolver names terrain@L_X_Y)"""
        c = self.terrain_color()
        if c is None:
            return None
        t, read = c
        T_ = t.vt["tile_size"]
        n = COLOR_TILE // T_
        w = t.vt["width"] >> level
        k = max(1, min(n, w // T_))
        return T.region_dds(t, read, level, tx * k, ty * k, (tx + 1) * k, (ty + 1) * k)

    def nanite_cuts(self, name, export, specs):
        """triangles of a StaticMesh's Nanite surface under each spec (see nanite.error_of) -> [n], or None (no
        Nanite data); only its page headers are read. For picking the error a region's triangle budget allows"""
        from . import nanite as N
        key = (name.lower(), export, tuple(specs))
        if key in self._cuts:
            return self._cuts[key]
        out = None
        try:
            pk = self.level_package(name)
            e = None
            if pk is not None:
                e = pk.exports[export] if export is not None else \
                    next((x for x in pk.exports if self.class_name(x) == "StaticMesh"), None)
            if e is not None and self.class_name(e) == "StaticMesh":
                _props, r = self.read_props(pk, e)
                out = N.lod_of(r.u, r.p, r.end, pk, pk.read_bulk, specs, count=True)
        except (ValueError, KeyError, IndexError, struct.error, TypeError):
            out = None
        self._cuts[key] = out
        return out

    def mesh_parts(self, name, export=None, overrides=(), lod=0):
        """sections of a StaticMesh in UE axes (cm): [{pos, nor, uv, idx, texture, shader, material, hidden}] (cached)"""
        key = (name.lower(), export, tuple(overrides), lod, self.nanite)
        with self._lock:
            if key in self._meshes:
                return self._meshes[key]
        out = None
        try:
            pk = self.level_package(name)
            e = None
            if pk is not None:
                e = pk.exports[export] if export is not None else \
                    next((x for x in pk.exports if self.class_name(x) == "StaticMesh"), None)
            if e is not None and self.class_name(e) == "StaticMesh":
                props, r = self.read_props(pk, e)
                sm = M.read_static_mesh(r, pk, pk.read_bulk, lod, self.nanite)
                if sm.get("nanite"):
                    self.nanite_stats[name.lower()] = sm["nanite"]
                mats = []
                for i, m in enumerate(props.get("StaticMaterials") or []):
                    o = overrides[i] if i < len(overrides) else None
                    t = self.ref_target(pk, m.get("MaterialInterface"))
                    mats.append((o, None) if o else ((t[0], t[1]) if t else ("", None)))
                for i in range(len(mats), len(overrides)):
                    mats.append((overrides[i] or "", None))
                out = self._ue_parts(sm["lods"][0], mats)
        except (ValueError, KeyError, IndexError, struct.error):
            out = None
        with self._lock:
            self._meshes[key] = out
        return out

    def _ue_parts(self, lod, mats):
        pos = np.asarray(lod["pos"], np.float32)
        nor = np.asarray(lod["nor"], np.float32)
        uv = np.asarray(lod["uvs"][0] if lod["uvs"] else np.zeros((len(pos), 2)), np.float32)
        out = []
        for s in lod["sections"]:
            mi, first, tris = s[0], s[1], s[2]
            if tris <= 0:
                continue
            idx = lod["idx"][first:first + tris * 3].reshape(-1, 3)
            used = np.unique(idx)
            remap = np.full(int(used.max()) + 1, -1, np.int64)
            remap[used] = np.arange(len(used))
            mpath, mhash = mats[mi] if 0 <= mi < len(mats) else ("", None)
            base = self.material_textures(mpath, mhash)[0] if mpath else None
            tex = (base[1] + ("#%x" % base[2] if base[2] is not None else "")) if base else ""
            kind = self.material_kind(mpath, mhash) if mpath else 0
            out.append({"pos": pos[used], "nor": nor[used], "uv": uv[used], "idx": remap[idx].astype(np.int64),
                        "texture": tex, "shader": SHADER_OF[kind], "kind": kind,
                        "two_sided": self.material_two_sided(mpath, mhash) if mpath else False,
                        "material": mpath, "hidden": bool(HIDDEN_MATERIAL.search(mpath or ""))})
        return out

    def material_two_sided(self, name, h=None, depth=0):
        """TwoSided of a material (an instance's BasePropertyOverrides, the material's own, else up its parents;
        False, the default, is never written). S2's thin sheets (hull plates, roofs, awnings) are opaque two-sided
        planes: drawn one-sided, they are holes from behind"""
        key = ("2s", name.lower(), h)
        if key in self._mat:
            return self._mat[key]
        two = False
        if depth <= 8 and name:
            try:
                pk = self.level_package(name)
                e = self.pick_export(pk, h) if pk else None
                props = self.read_props(pk, e)[0] if e is not None else None
            except (ValueError, KeyError, IndexError, struct.error):
                props = None
            if props is not None:
                ov = props.get("BasePropertyOverrides") or {}
                v = ov.get("TwoSided") if ov.get("TwoSided") is not None else props.get("TwoSided")
                if v is not None:
                    two = bool(v)
                else:
                    parent = self.ref_target(pk, props.get("Parent"))
                    if parent:
                        two = self.material_two_sided(parent[0], parent[1], depth + 1)
        self._mat[key] = two
        return two

    def material_kind(self, name, h=None, depth=0):
        """how a material draws: 0 opaque, 1 masked (alpha test), 2 translucent / additive / modulated - from
        BlendMode (a material instance's BasePropertyOverrides, the material's own, else up its parents; Opaque when
        never set).
        The alpha of an opaque material's base colour texture is other data (roughness, height): not a cutout."""
        key = ("kind", name.lower(), h)
        if key in self._mat:
            return self._mat[key]
        kind = 0
        if depth <= 8 and name:
            try:
                pk = self.level_package(name)
                e = self.pick_export(pk, h) if pk else None
                props = self.read_props(pk, e)[0] if e is not None else None
            except (ValueError, KeyError, IndexError, struct.error):
                props = None
            if props is not None:
                # cooked instances keep the resolved overrides (the bOverride_ flags are not saved); Opaque, the
                # default, is never written: then the parents decide
                ov = props.get("BasePropertyOverrides") or {}
                bm = ov.get("BlendMode") if ov.get("BlendMode") is not None else props.get("BlendMode")
                if bm is not None:
                    kind = _blend_kind(bm)
                else:
                    parent = self.ref_target(pk, props.get("Parent"))
                    if parent:
                        kind = self.material_kind(parent[0], parent[1], depth + 1)
        self._mat[key] = kind
        return kind

    # ---- assets for the viewer
    def asset(self, rd, ci):
        """a package of the tree -> ("texture", dds, info) | ("model", model dict) | ("other", classes)"""
        pk, bulk = self.open_chunk(rd, ci)
        classes = [(e, self.class_name(e)) for e in pk.exports]
        for e, c in classes:
            if c == "StaticMesh":
                return ("model", self._static(pk, e, bulk))
        for e, c in classes:
            if c == "SkeletalMesh":
                return ("model", self._skeletal(pk, e, bulk))
        for e, c in classes:
            if c == "Texture2D":
                props, r = self.read_props(pk, e)
                t = T.read_texture2d(r, pk)
                if t is None:
                    raise UeError("текстура не cooked")
                dds, w, h, fmt = T.to_dds(t, bulk, TEXTURE_SIZE)
                return ("texture", dds, {"format": fmt, "size": f"{t.width}×{t.height}", "shown": f"{w}×{h}",
                                         "vt": bool(t.vt)})
        return ("other", sorted({c or "Blueprint" for _e, c in classes}))

    def _parts(self, pk, lod, mats, skinned=None):
        pos = xr(lod["pos"]).astype(np.float32)
        nor = xr(lod["nor"]).astype(np.float32)
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        uv = lod["uvs"][0] if lod["uvs"] else np.zeros((len(pos), 2), np.float32)
        out = []
        for s in lod["sections"]:
            if isinstance(s, dict):
                mi, first, tris = s["material"], s["first"], s["tris"]
            else:
                mi, first, tris = s[0], s[1], s[2]
            if tris <= 0:
                continue
            idx = lod["idx"][first:first + tris * 3].reshape(-1, 3)
            used = np.unique(idx)
            remap = np.full(int(used.max()) + 1, -1, np.int64)
            remap[used] = np.arange(len(used))
            mpath, mhash, slot = mats[mi] if 0 <= mi < len(mats) else ("", None, "")
            base = self.material_textures(mpath, mhash)[0] if mpath else None
            tex = (base[1] + ("#%x" % base[2] if base[2] is not None else "")) if base else ""
            kind = self.material_kind(mpath, mhash) if mpath else 0
            out.append({"pos": pos[used], "nor": nor[used], "uv": np.asarray(uv, np.float32)[used],
                        "idx": remap[idx].astype(np.uint32), "texture": tex, "shader": SHADER_OF[kind],
                        "material": slot or mpath.rsplit("/", 1)[-1], "kind": kind})
        return out

    def _static(self, pk, e, bulk):
        props, r = self.read_props(pk, e)
        sm = M.read_static_mesh(r, pk, bulk)
        mats = []
        for m in props.get("StaticMaterials") or []:
            t = self.ref_target(pk, m.get("MaterialInterface"))
            mats.append((t[0], t[1], str(m.get("MaterialSlotName") or "")) if t else ("", None, ""))
        lod = sm["lods"][0]
        meshes = self._parts(pk, lod, mats)
        return {"format": "UE5 StaticMesh", "type": "static", "meshes": meshes, "bones": [], "motion_refs": [],
                "verts": int(sum(len(m["pos"]) for m in meshes)), "tris": int(sum(len(m["idx"]) for m in meshes)),
                "package": pk.name, "lods": sm["lod_count"]}

    def _skeletal(self, pk, e, bulk):
        props, r = self.read_props(pk, e)
        sk = M.read_skeletal_mesh(r, pk, bulk)
        mats = []
        for ref, slot in sk["materials"]:
            t = self.ref_target(pk, Ref(ref))
            mats.append((t[0], t[1], slot) if t else ("", None, slot))
        meshes = self._parts(pk, sk["lod"], mats)
        skel = self.ref_target(pk, props.get("Skeleton"))
        return {"format": "UE5 SkeletalMesh", "type": "skeletal", "meshes": meshes,
                "bones": [b[0] for b in sk["bones"]], "motion_refs": [],
                "verts": int(sum(len(m["pos"]) for m in meshes)), "tris": int(sum(len(m["idx"]) for m in meshes)),
                "package": pk.name, "lods": sk["lod_count"], "skeleton": skel[0] if skel else ""}


PLACEHOLDER = re.compile(r"^(t_)?(black|white|gr[ae]y|mask|normal|flat_?normal|default\w*|placeholder\w*|"
                         r"defaulttexture|id_\d+_\w+)(_vt)?$", re.I)
BASE_NAMES = re.compile(r"^(d|diffuse|diffuse_?texture|diffuse_base|base_?colou?r|albedo|colou?r|basetexture|"
                        r"a diffuse texture|glassbasecolor_tex|road_dh|d \.|tex(ture)?)$", re.I)
OPACITY_NAMES = ("OpacityMaskTexture", "OpacityTexture", "Opacity", "Opacity_VT", "O .", "O")   # "O .": M_Arch_01
NORMAL_NAMES = r"^(n|normal|normaltexture|normal_base|nrm|a normal texture|road_na)$"


def _placeholder(path):
    return bool(PLACEHOLDER.match(path.rsplit("/", 1)[-1]))


def _stem(pname):
    return re.sub(r"_?vt$", "", pname.strip(), flags=re.I).strip()


def _use_vt(prm):
    """the material's static switch for virtual textures (UseVirtualTexture…): True / False, None when not set"""
    for k, v in (prm.get("switch") or {}).items():
        if "virtualtexture" in k.lower().replace(" ", ""):
            return v
    return None


def _pick_param(tex, names_rx, path_rx, vt=None):
    """(parameter, package, hash) for the first parameter whose name (without _VT) fits, not a placeholder texture
    (T_black, T_mask…); the _VT ones first when the material uses virtual textures (vt), else the plain ones;
    else one whose texture's name fits path_rx"""
    rn, rp = re.compile(names_rx, re.I), re.compile(path_rx, re.I)
    items = [(k, v) for k, v in tex.items() if v and not _placeholder(v[0])]
    for want_vt in ((True, False) if vt else (False, True)):
        for k, v in items:
            if rn.match(_stem(k)) and k.lower().endswith("vt") == want_vt:
                return (k, v[0], v[1])
    for k, v in items:
        if rp.search(v[0].rsplit("/", 1)[-1]) and not re.search(r"(^|_)(r|g|b|red|green|blue)(_|$)", k, re.I):
            return (k, v[0], v[1])
    return None


def _pick_base(tex, vt=None):
    return _pick_param(tex, BASE_NAMES.pattern, r"_(d|bc|diff|diffuse|albedo|basecolor|c)(_vt)?$", vt)


def _recipe(prm):
    """how a material's look is made: "layered" (tiles blended by an RGB mask), "opacity" (a separate opacity
    mask), "rho" (the opacity in an RHO texture's blue), or None (its base colour texture as it is)"""
    tex = prm["tex"]
    if "RGB Mask" in tex and any(k.startswith(("Diffuse_R", "Diffuse_G", "Diffuse_B")) for k in tex):
        return "layered"
    if any(tex.get(k) and not _placeholder(tex[k][0]) for k in OPACITY_NAMES):
        return "opacity"
    if any(tex.get(k) and not _placeholder(tex[k][0]) for k in ("RHO", "RHO_VT")):
        return "rho"
    return None


def _merge(base, v):
    """a saved value over its archetype's: structs merge member by member (unsaved members keep the archetype's)"""
    if not isinstance(base, dict) or not isinstance(v, dict) or "soft" in v or "soft" in base:
        return v
    out = dict(base)
    for k, x in v.items():
        out[k] = _merge(base.get(k), x)
    return out


def _blend_kind(v):
    s = str(v).rsplit("::", 1)[-1].upper()
    if isinstance(v, int):
        return {0: 0, 1: 1, 2: 2, 3: 2, 4: 2}.get(v, 0)
    if "MASKED" in s:
        return 1
    if any(k in s for k in ("TRANSLUCENT", "ADDITIVE", "MODULATE", "ALPHACOMPOSITE", "ALPHAHOLDOUT")):
        return 2
    return 0
