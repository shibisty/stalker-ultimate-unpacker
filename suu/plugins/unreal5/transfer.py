"""A region of S.T.A.L.K.E.R. 2's world -> an SDK scene of a S.T.A.L.K.E.R. game that our xrLC builds
(core.transfer.to_sdk). The world is 8 km wide and far beyond what X-Ray builds, so a square region is taken: around
the opened cell, or around the camera when the whole world is open.

* the content cells of the region (Architecture, MainGrid, Props, TreesEnv, the near baked foliage and the Terrain
  cells' own meshes, every level of the grids) are read the way the view reads them (map.load_map, placements only);
  an object belongs to the region when its pivot is inside it;
* static geometry (lightmaps): Architecture, spline meshes (roads, cables, pipes: bent here) and other meshes whose
  placed size is at least STATIC_DIAG; baked into world-space objects per TILE square (surfaces by texture);
* props (MU objects, def_shaders\\def_objects_lod): the smaller meshes, one object per mesh (and its material
  overrides), placed by their transforms; trees and bushes (baked foliage, TreesEnv) at a coarser LOD, their masked
  surfaces flora\\leaf_wave as SoC's trees; masked or translucent surfaces of other props stay in their object,
  two-sided, alpha-tested by def_objects_lod (their own `_a` texture copies);
* the landscape: per landscape component, a grid of TERRAIN_STEP quads clipped to the region; its ground as X-Ray's
  terrain (terrain.py): the colour map times the 4 main ground layers' detail textures by a mask, a terrain blender
  of ours in gamedata/shaders.xr, lit as xrLC's implicit lighting (core/xrlc.py bakes <texture>_lm);
* grass (baked GrassBakedFoliage): detail objects, level.details (core.details.write);
* the lamps of the cells (point, spot, rect lights) light the build;
* textures: the base colour of every material at most TEX_SIZE, DXT5 with mips (the alpha made opaque unless a masked
  or translucent surface uses it), normal maps as X-Ray bumps; gamedata/textures/s2/...;
* the AI grid grows from points on the landscape every SEED_STEP metres.
Axes: UE (cm, X forward, Y right, Z up) -> X-Ray (y, z, x) / 100: a cyclic swap keeps the hand; the winding of the
triangles turns over (UE's front faces are the other way round from X-Ray's)."""
import json
import math
import os
import re

import numpy as np

from ...core import sdk
from ...core.decompile import _pick_xrlc
from ...core.transfer import POINTS_FILE, material_of
from . import landscape as L, spline as SP, terrain as TE
from .game import TERRAIN_QUADS, xr
from .map import _land_rect, grid_of, light_components, load_map

FOLDER = "s2"
REGION_SIZES = (128, 256, 512, 1024)
DEFAULT_SIZE = 256
CONTENT_GRIDS = re.compile(r"^(Architecture|MainGrid|Props|TreesEnv|BakedFoliageGridNonDistantTrees|Terrain)$", re.I)
STATIC_GRIDS = ("Architecture",)
FOLIAGE_LAYERS = ("TreeBakedFoliage", "BushBakedFoliage", "TreesEnv")
FOLIAGE_LOD = 2
STATIC_DIAG = 6.0
TILE = 128.0
TEX_SIZE = 1024
TEX_BIG = 2048                         # ... for the textures stretched the most (S2's are 2048 - 4096 virtual ones)
TEX_BIG_SPAN = 2.5                     # metres a texture covers per repeat, from which it is one of those
TEX_BIG_MAX = 120                      # at most so many (an opaque one: 2.8 MB against 0.7)
TERRAIN_STEP = 2
SEED_STEP = 32.0
MU_DEFAULT = "def_shaders\\def_objects_lod"
DETAIL_FILE = "level.details"          # rawdata/levels/<name>/: core.transfer.sdk_to_game puts it into the game
GRASS_MESH = re.compile(r"/nature/grass/|/sm_gra_", re.I)
# water is not brought (the user's choice): its planes and what floats on them (duckweed lay on the water planes,
# the same faces: it flickered)
WATER_MESH = re.compile(r"/SM_water_plane|duckweed", re.I)
# doors stay objects of their own (deletable in the editor), never baked into the static geometry
DOOR_MESH = re.compile(r"door", re.I)
OPEN_EDGES = 0.05                      # a part with more open edges than this share is drawn two-sided (static)
SECTION_LIFT = 0.5                     # cm: a mesh's section lying on another section of it (z-fighting)
HEAVY_TRIS = 5_000_000                 # static + models (each once) over this: the report warns (CoP: 3.5 - 4.3 M)
HEAVY_PLACED = 6_000_000               # the models' triangles as placed (all drawn when in view)
MU_MESH_BUDGET = 150_000               # a model placed n times: a lighter LOD (or a simplified one) past n x tris
BLACK_BOX = re.compile(r"/SM_BlackCube", re.I)   # black boxes behind windows and openings (dark interiors)
BLACK_BOX_INSET = 3.0                  # cm: their faces lie on the walls' (z-fighting): moved in by this much
OVERLAY_SHIFT = 0.4                    # cm: a mesh lying on another mesh's faces, moved off them as a whole
OVERLAY_LIFT = 1.0                     # cm: decal parts off the faces they lie on (z-fighting)
NANITE_ERRORS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0)   # cm
NANITE_PLACED = 5_500_000              # the region's meshes as placed, at the finest of these errors that fits
NANITE_MESH = 20_000                   # one mesh at most (piles of rubble have 150 - 550 thousand)
NANITE_DIAG = 0.02                     # ... and the error at most this share of the mesh's diagonal,
NANITE_THIN = 0.3                      # and of its thinnest side (pipes, railings, sheets)
MU_MIN_TRIS = 150                      # ... down to this many triangles
GRASS_TRIS = 300                       # a detail model: the first LOD of a grass mesh with at most this many
LEAF = "flora\\leaf_wave"
Q = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float64)      # UE row vector @ Q -> X-Ray axes


class S2TransferError(ValueError):
    pass


# The level is moved to X-Ray's origin: S2's world runs to 8 km from its corner, and X-Ray at 6 km from the origin
# loses precision (1 mm floats): textures flickered, the torch blinked. UE cm subtracted from world positions.
_ORIGIN = np.zeros(3)


def set_origin(box):
    """the region's middle, rounded to 100 m (on the ground plane) -> X-Ray's (0, 0, 0)"""
    _ORIGIN[:] = [round((box[0] + box[2]) / 2 / 10000) * 10000, round((box[1] + box[3]) / 2 / 10000) * 10000, 0.0]
    return _ORIGIN.copy()


def xw(p):
    """a UE world position (cm, ... x 3) -> X-Ray's, moved by the region's origin"""
    return xr(np.asarray(p, np.float64) - _ORIGIN)


def to_xray_matrix(M):
    """a UE world matrix (row vectors, cm) -> X-Ray's (m)"""
    out = np.eye(4)
    out[:3, :3] = Q.T @ np.asarray(M)[:3, :3] @ Q
    out[3, :3] = xw(np.asarray(M)[3, :3])
    return out


def flip(faces):
    return np.asarray(faces, np.int64).reshape(-1, 3)[:, [0, 2, 1]]


def tex_key(tex):
    """a texture of the viewer ("/Game/…/T_x_D#hash") -> the path under textures/s2 ("environment/…/t_x_d")"""
    p = tex.split("#", 1)[0].lower()
    if p.startswith("mat:"):           # a material's baked look (game.material_image): mat/<material path>
        p = "mat/" + re.sub(r"^/game/(_stalker_2/)?", "", p[4:].split("@", 1)[0]).strip("/")
    p = re.sub(r"^/game/(_stalker_2/)?", "", p).strip("/")
    return re.sub(r"[^0-9a-z_/]+", "_", p)


def detail_key(tex):
    """a short key for a detail model's texture: its name (at most 24 letters) and a hash of the whole path"""
    import zlib
    full = tex_key(tex)
    stem = full.rsplit("/", 1)[-1]
    return f"{stem[:24].rstrip('_')}_{zlib.crc32(full.encode()) & 0xFFFFFF:06x}"


# ------------------------------------------------------------------ the region
def region(g, pk, options):
    """-> (folder of the cells, grids, box UE (x0, y0, x1, y1) cm, centre X-Ray)"""
    classes = {g.class_name(e) for e in pk.exports}
    size = float(options.get("size") or DEFAULT_SIZE) * 100
    if "WorldPartitionRuntimeSpatialHash" in classes:
        grids = g.grids_of(pk)
        folder = pk.name + "/_Generated_/"
        c = options.get("center")
        if c is None:
            cx = cy = TERRAIN_QUADS * 100 / 2
        else:
            cx, cy = float(c[2]) * 100, float(c[0]) * 100          # X-Ray (x, y, z) = UE (y, z, x) / 100
    else:
        grids = g.streaming_grids(pk)
        folder = pk.name[:pk.name.rfind("/") + 1]
        m = re.search(r"_L(\d+)_X(-?\d+)Y(-?\d+)(?:_DL\w+)?$", pk.name)
        gr = next((x for x in grids if x["name"] == grid_of(pk.name)), None)
        if not m or gr is None:
            raise S2TransferError("ячейка не из сеток World Partition: не понять, где она")
        s = gr["cell"] * 2 ** int(m.group(1))
        cx = gr["origin"][0] + (int(m.group(2)) + 0.5) * s
        cy = gr["origin"][1] + (int(m.group(3)) + 0.5) * s
    if not grids:
        raise S2TransferError("нет сеток World Partition")
    h = size / 2
    return folder, grids, (cx - h, cy - h, cx + h, cy + h)


def gather(g, folder, grids, box, progress=None):
    """placements, lamps and landscape components of the region"""
    cells = []
    for gr in grids:
        if CONTENT_GRIDS.match(gr["name"]):
            cells += g.grid_cells(folder, gr, box, max_n=100_000)
    if not cells:
        raise S2TransferError("в этом месте нет ячеек")
    lights = []
    r = load_map(g, cells[0][0], {"area": (cells[1:], box), "clip": box, "build": False, "landscape": False,
                                  "foliage": ["TreeBakedFoliage", "BushBakedFoliage", "GrassBakedFoliage"], "margin": 0.0,
                                  "lights": lights},
                 progress)
    # area mode names the layer after the grid; the first cell's own placements too
    first = grid_of(cells[0][0].name)
    for p in r["placements"]:
        if p["layer"] in ("StaticMeshComponent", "InstancedStaticMeshComponent", "HierarchicalInstancedStaticMeshComponent",
                          "SplineMeshComponent", ""):
            p["layer"] = first
    lands = []
    for pk, gname in cells:
        if gname.lower() != "terrain":
            continue
        for i, _n, p, M in light_components(g, pk, r"^LandscapeComponent$"):
            lands.append((pk, p, M))
    return {"placements": r["placements"], "lights": lights, "lands": lands, "cells": len(cells),
            "ladders": ladders_of(g, [pk for pk, _g in cells], box)}


LADDER_PLANE = 5.0       # cm: the rungs in a ClimbZone's frame (its +Y is where the climber stands, facing -Y)
LADDER_HALF = 20.0       # cm: half the thickness of X-Ray's climable box (the engine's least)


def ladders_of(g, packages, box):
    """S2's ladders (actors with a LadderComponent: a BoxComponent "ClimbZone", its Z along the ladder, the climber
    at +Y facing -Y; the rungs at y = LADDER_PLANE) as X-Ray climable boxes -> [{"pos" (UE cm, the box centre),
    "x", "y", "z" (the zone's axes, UE, unit), "half" (cm: side, along, thickness)}]"""
    from .map import component_world
    out = []
    for pk in packages:
        if not any(g.class_name(e) == "LadderComponent" for e in pk.exports):
            continue
        comps, world = component_world(g, pk)
        for c in comps:
            if pk.exports[c["index"]].name != "ClimbZone" or "error" in c:
                continue
            ext = c["props"].get("BoxExtent")
            if not isinstance(ext, list) or len(ext) != 3:
                continue
            W = np.asarray(world(c["index"]), np.float64)
            sc = np.linalg.norm(W[:3, :3], axis=1)
            if (sc < 1e-6).any():
                continue
            ax = W[:3, :3] / sc[:, None]
            centre = W[3, :3] + ax[1] * (LADDER_PLANE - LADDER_HALF)
            if not (box[0] <= centre[0] <= box[2] and box[1] <= centre[1] <= box[3]):
                continue
            out.append({"pos": centre, "x": ax[0], "y": ax[1], "z": ax[2],
                        "half": [float(ext[0]) * sc[0], float(ext[2]) * sc[2], LADDER_HALF]})
    return out


def ladder_points(ladders):
    """ladders_of -> X-Ray: [{"pos", "i", "j", "k" (the box's axes: side, along the ladder, towards the climber),
    "half" (m)}]"""
    out = []
    for ld in ladders:
        d = lambda v: [float(c) for c in xr(np.asarray(v) * 100.0)]  # noqa: E731 - a direction: axes only
        out.append({"pos": [float(c) for c in xw(ld["pos"])], "i": d(-np.asarray(ld["x"])), "j": d(ld["z"]),
                    "k": d(ld["y"]), "half": [float(h) / 100 for h in ld["half"]]})
    return out


# ------------------------------------------------------------------ textures
class Textures:
    """the base colours (and their normal maps) the scene uses -> core.transfer.textures.TextureSink"""

    def __init__(self, g, out_gamedata):
        from ...core.transfer.textures import TextureSink
        self.g = g
        self.src = {}            # key -> the viewer's texture name, or ("terrain", rgba)
        self.alpha = set()
        self.masked = set()      # alpha-tested keys: an alpha that is no mask (roughness, height) is made opaque
        self.detail = {}         # key of a layered material's picture -> (key of its detail texture, repeats)
        self.span = {}           # key -> metres per repeat of the texture on the meshes that use it (the most)
        self.details = True
        self._big = None
        self.sink = TextureSink(out_gamedata, FOLDER, self._dds, self._image, lambda t: FOLDER + "\\" + t.replace("/", "\\"))

    def use(self, tex, alpha, normal=None, masked=False, span=0.0):
        """a texture for a surface; one with its alpha (masked / translucent) is a copy of its own (`_a`): a
        texture shared by an opaque surface keeps an opaque alpha - props draw with def_objects_lod, which
        alpha-tests (S2's opaque alpha is roughness or height: the props had holes where a masked surface of
        another mesh used the same texture)"""
        k = tex_key(tex)
        if not k:
            return ""
        if alpha:
            k += "_a"
        self.src.setdefault(k, tex)
        self.span[k] = max(self.span.get(k, 0.0), float(span))
        if alpha:
            self.alpha.add(k)
            if masked:
                self.masked.add(k)
        elif self.details and k not in self.detail and str(tex).startswith("mat:"):
            d = self.g.material_detail(tex)
            if d:
                dk = "detail/" + detail_key(d[0])          # a short name, as for detail objects
                self.src.setdefault(dk, "tile:" + d[0])
                self.sink.use(dk)
                self.detail[k] = (dk, d[1])
        nk = ""
        if normal:
            nk = "nrm/" + tex_key(normal)
            self.src.setdefault(nk, normal)
        self.sink.use(k, {"normal": "#n:" + nk} if nk else None)
        return FOLDER + "\\" + k.replace("/", "\\")

    def use_detail(self, tex):
        """a grass texture for detail objects: a copy of its own, never with a bump - SoC's R2 has no shader for
        bumped detail objects (deffer_detail_w_bump.vs: the game stops while loading the level). A short name:
        SoC cut a long one of a detail model (s2\\details\\mat\\simplygon\\…, 112 letters -> "…\\m_sm_g_0", no such
        texture: the game stops)"""
        k = "details/" + detail_key(tex)
        self.src.setdefault(k, tex)
        self.alpha.add(k)
        self.sink.use(k)
        return FOLDER + "\\" + k.replace("/", "\\")

    def use_image(self, key, rgba, alpha=False):
        self.src[key] = ("image", rgba)
        if alpha:
            self.alpha.add(key)
        self.sink.use(key)
        return FOLDER + "\\" + key.replace("/", "\\")

    def use_package(self, key, package, height_bump=False):
        """a Texture2D package as it is (a terrain layer: its bump made from the height in the alpha)"""
        self.src[key] = package
        self.sink.use(key, {"normal": "#h:" + key} if height_bump else None)
        return FOLDER + "\\" + key.replace("/", "\\")

    def _rgba(self, key):
        s = self.src.get(key)
        if s is None:
            return None
        if isinstance(s, tuple):
            return s[1]
        from . import texture as T
        size = self.size_of(key)
        if s.startswith("tile:"):
            return self.g.detail_image(s[5:], TEX_BIG)           # few, and what the eye sees up close
        if s.startswith("mat:"):
            return self.g.material_image(s, size, flat=key in self.detail)
        nm, _s, h = s.partition("#")
        pk = self.g.level_package(nm)
        if pk is None:
            return None
        e = self.g.pick_export(pk, int(h, 16) if h else None)
        if e is None or self.g.class_name(e) != "Texture2D":
            return None
        t = T.read_texture2d(self.g.read_props(pk, e)[1], pk)
        return T.to_rgba(t, pk.read_bulk, size) if t is not None else None

    def size_of(self, key):
        """TEX_BIG for the TEX_BIG_MAX textures stretched the most over their meshes (a big thing unwrapped once:
        a vehicle, a building's walls), TEX_SIZE for the rest (tiling textures are dense as they are)"""
        if self._big is None:
            wide = sorted((k for k, v in self.span.items() if v >= TEX_BIG_SPAN), key=lambda k: -self.span[k])
            self._big = set(wide[:TEX_BIG_MAX])
        return TEX_BIG if key in self._big else TEX_SIZE

    def _dds(self, key):
        from ...core import dxt
        try:
            img = self._rgba(key)
        except (ValueError, KeyError, IndexError):
            img = None
        if img is None:
            return None
        img = np.ascontiguousarray(img[..., :4], np.uint8)
        if key not in self.alpha or (key in self.masked and not is_mask(img[..., 3])):
            return dxt.dds_dxt1(img)           # opaque: no alpha block, half the memory
        return dxt.dds_dxt5(img)

    def _image(self, t):
        flat = t.startswith("#n:")
        key = t[3:] if flat or t.startswith("#h:") else t
        try:
            img = self._rgba(key)
        except (ValueError, KeyError, IndexError):
            img = None
        if img is not None and t.startswith("#h:"):
            from .terrain import height_normal
            return height_normal(img)
        if img is None or not flat:
            return img
        # UE normal maps: BC5 (R, G = x, y); z rebuilt, a flat height
        n = img.astype(np.float32) / 127.5 - 1
        z = np.sqrt(np.clip(1 - n[..., 0] ** 2 - n[..., 1] ** 2, 0, 1))
        out = img.copy()
        out[..., 2] = np.clip((z + 1) * 127.5, 0, 255).astype(np.uint8)
        out[..., 3] = 128
        return out


# ------------------------------------------------------------------ the scene
def convert(g, pk, options, name, out_raw, out_gamedata, game_read, progress=None, target="soc"):
    def step(i, n, what):
        if progress:
            progress(i, n, what)
    options = dict(options or {})
    step(0, 6, "region")
    folder, grids, box = region(g, pk, options)
    origin = set_origin(box)
    data = gather(g, folder, grids, box, lambda i, n, t: step(min(0.99, i / max(n, 1)), 6, t))
    lib = sdk.read_xrlc_shaders(game_read("shaders_xrlc.xr") or b"")
    if not lib:
        raise S2TransferError("в игре нет shaders_xrlc.xr")
    _gm = game_read("gamemtl.xr") or b""
    _gmf = sdk.read_gamemtl_flags(_gm)
    mtl_names = [n for i, n in sdk.read_gamemtl(_gm).items() if not _gmf.get(i, 0) & sdk.GM_DYNAMIC]
    tex = Textures(g, out_gamedata)
    obj_dir = os.path.join(out_raw, "objects", "levels", name)
    os.makedirs(os.path.join(obj_dir, "mu"), exist_ok=True)
    ref_prefix = f"levels\\{name}\\"
    report = {"cells": data["cells"], "static_objects": 0, "static_tris": 0, "mu_models": 0, "mu_placed": 0,
              "mu_tris": 0, "mu_unique_tris": 0, "models_missing": [], "terrain_tris": 0, "foliage": 0, "region_m": (box[2] - box[0]) / 100,
              "origin_ue_m": [float(v) / 100 for v in origin[:2]]}
    gm_cache = {}

    def gamemtl(part):
        key = (part.get("material") or "") + " " + (part.get("texture") or "")
        if key not in gm_cache:
            gm_cache[key] = material_of(re.sub(r"[/_]", " ", key.lower()), mtl_names)
        return gm_cache[key]

    def surface(part, mu, foliage):
        """-> X-Ray surface dict, or None (no texture: skipped)"""
        if not part.get("texture"):
            return None
        kind = int(part.get("kind") or 0)
        normal = None
        if part.get("material"):
            mt = g.material_textures(part["material"])
            normal = (mt[1][1] + ("#%x" % mt[1][2] if mt[1][2] is not None else "")) if mt and mt[1] else None
        # a baked material ("mat:": its opacity is known) and foliage keep their alpha; a plain texture of a masked
        # material may hold roughness there
        t = tex.use(part["texture"], kind != 0, normal,
                    masked=kind == 1 and not foliage and not str(part["texture"]).startswith("mat:"),
                    span=0.0 if foliage else uv_span(part))
        gm = gamemtl(part)
        if mu:
            if foliage:
                eng = LEAF if kind else MU_DEFAULT
                return {"shader": eng, "texture": t, "xrlc": _pick_xrlc(lib, not kind, True, True,
                                                                       "flora\\leaf" if kind else "flora\\trunk"),
                        "gamemtl": gm, "two_sided": bool(kind)}
            return {"shader": MU_DEFAULT, "texture": t, "xrlc": _pick_xrlc(lib, True, True, True, MU_DEFAULT),
                    "gamemtl": gm, "two_sided": bool(part.get("two_sided")) or kind != 0}
        if kind == 2:
            return {"shader": "def_shaders\\def_trans", "texture": t, "xrlc": _pick_xrlc(lib, False, True, True),
                    "gamemtl": gm, "two_sided": True}
        if kind == 1:
            return {"shader": "def_shaders\\def_aref", "texture": t, "xrlc": _pick_xrlc(lib, True, False, True),
                    "gamemtl": gm, "two_sided": True}
        return {"shader": "default", "texture": t, "xrlc": _pick_xrlc(lib, True, False, True), "gamemtl": gm,
                "two_sided": bool(part.get("two_sided"))}

    # ---- static geometry, gathered per tile in world space (X-Ray axes)
    tiles = {}

    def bake(parts, Ms, pivot):
        """parts (UE, local) placed by Ms (k, 4, 4) into the tile of the pivot"""
        key = (int(math.floor(pivot[0] / (TILE * 100))), int(math.floor(pivot[1] / (TILE * 100))))
        tl = tiles.setdefault(key, {"surfs": [], "sidx": {}, "P": [], "UV": [], "F": [], "S": [], "n": 0})
        Ms = np.asarray(Ms, np.float64).reshape(-1, 4, 4)
        for p in parts:
            if p.get("hidden"):
                continue
            s = surface(p, False, False)
            if s is None:
                continue
            sk = (s["shader"], s["texture"], s["gamemtl"], s["xrlc"], s["two_sided"])
            if sk not in tl["sidx"]:
                tl["sidx"][sk] = len(tl["surfs"])
                tl["surfs"].append(dict(s, name=f"{s['texture'].rsplit(chr(92), 1)[-1]}_{len(tl['surfs'])}"))
            P0 = np.asarray(p["pos"], np.float64)
            F0 = np.asarray(p["idx"], np.int64).reshape(-1, 3)
            for M in Ms:
                P = xw(P0 @ M[:3, :3] + M[3, :3])
                F = F0 if np.linalg.det(M[:3, :3]) >= 0 else F0[:, [0, 2, 1]]
                tl["P"].append(P)
                tl["UV"].append(np.asarray(p["uv"], np.float32))
                tl["F"].append(flip(F) + tl["n"])
                tl["S"].append(np.full(len(F), tl["sidx"][sk]))
                tl["n"] += len(P)

    def bake_raw(P, UV, F, s, tile_key):
        tl = tiles.setdefault(tile_key, {"surfs": [], "sidx": {}, "P": [], "UV": [], "F": [], "S": [], "n": 0})
        sk = (s["shader"], s["texture"], s["gamemtl"], s["xrlc"], s["two_sided"])
        if sk not in tl["sidx"]:
            tl["sidx"][sk] = len(tl["surfs"])
            tl["surfs"].append(dict(s, name=f"{s['texture'].rsplit(chr(92), 1)[-1]}_{len(tl['surfs'])}"))
        tl["P"].append(P)
        tl["UV"].append(np.asarray(UV, np.float32))
        tl["F"].append(np.asarray(F, np.int64) + tl["n"])
        tl["S"].append(np.full(len(F), tl["sidx"][sk]))
        tl["n"] += len(P)

    # ---- props
    mu_written = {}
    scene = []
    names_used = set()

    def unique(stem):
        stem = re.sub(r"[^0-9A-Za-z_]+", "_", stem).strip("_")[:48] or "mesh"
        n, k = stem, 1
        while n.lower() in names_used:
            k += 1
            n = f"{stem}_{k}"
        names_used.add(n.lower())
        return n

    def mu_object(place, parts, mirrored, foliage):
        key = (place["mesh"], place["export"], place["ovr"], mirrored, foliage, place.get("lift", 0))
        if key in mu_written:
            return mu_written[key]
        surfs, sidx, meshes = [], {}, []
        for k, p in enumerate(parts):
            if p.get("hidden"):
                continue
            s = surface(p, True, foliage)
            if s is None:
                continue
            sk = (s["shader"], s["texture"], s["gamemtl"], s["xrlc"], s["two_sided"])
            if sk not in sidx:
                sidx[sk] = len(surfs)
                surfs.append(dict(s, name=f"{s['texture'].rsplit(chr(92), 1)[-1]}_{len(surfs)}"))
            P = xr(p["pos"])
            F = flip(p["idx"])
            if mirrored:
                P = P * np.array([-1.0, 1.0, 1.0])
                F = F[:, [0, 2, 1]]
            meshes.append({"name": f"mesh_{k}", "pos": P, "nor": None, "uv": p["uv"], "faces": F,
                           "surface": np.full(len(F), sidx[sk])})
        if not meshes:
            mu_written[key] = None
            return None
        on = unique(f"{name}_mu_{place['mesh'].rsplit('/', 1)[-1]}{'_m' if mirrored else ''}"
                    f"{'_o%d' % place['lift'] if place.get('lift') else ''}")
        with open(os.path.join(obj_dir, "mu", on + ".object"), "wb") as f:
            f.write(sdk.write_object(meshes, surfs, flags=sdk.EO_MULTIPLE_USAGE))
        mu_written[key] = (on, sum(len(m["faces"]) for m in meshes))
        report["mu_models"] += 1
        report["mu_unique_tris"] += mu_written[key][1]
        return mu_written[key]

    step(1, 6, "models")
    places = data["placements"]
    missing = set()
    # grass: the baked grass, and grass meshes placed as props (instanced components of MainGrid / Props) -
    # as static geometry those are millions of alpha-tested triangles; X-Ray plants grass as detail objects
    is_grass = [pl["layer"] == "GrassBakedFoliage" or (pl.get("spline") is None and bool(GRASS_MESH.search(pl["mesh"])))
                for pl in places]
    grass = [pl for pl, gr_ in zip(places, is_grass) if gr_]
    places = [pl for pl, gr_ in zip(places, is_grass) if not gr_ and not WATER_MESH.search(pl["mesh"])]
    uses = {}
    for pl in places:
        if pl.get("spline") is None:
            uses[pl["mesh"]] = uses.get(pl["mesh"], 0) + len(pl["M"])
    # S.T.A.L.K.E.R. 2's meshes are Nanite: their LOD 0 is a fallback of ~256 triangles (shards up close), the surface
    # itself has tens of millions in a region. Taken at one error, the finest the budget allows
    step(1, 6, "nanite")
    err, placed = nanite_error(g, places, int(options.get("nanite_budget") or NANITE_PLACED),
                               lambda i, n: step(1 + 0.3 * i / max(n, 1), 6, "nanite"))
    if options.get("nanite_error"):
        err = float(options["nanite_error"])
    g.nanite = nanite_spec(err) if err is not None and not options.get("no_nanite") else None
    report["nanite"] = {"error_cm": err, "estimate_tris": placed}
    lighter_of = {}

    def lighter(pl, parts, lod):
        """a model placed many times: its LOD (or its simplified mesh) with at most MU_MESH_BUDGET / n triangles,
        not under MU_MIN_TRIS. Small dense pieces (S2's bark snags: 1 200 triangles, 700 of them in 256 m)"""
        key = (pl["mesh"], pl["export"], pl["ovr"], lod, pl.get("lift", 0))
        if key in lighter_of:
            return lighter_of[key]
        n = uses.get(pl["mesh"], 1)
        target = max(MU_MIN_TRIS, MU_MESH_BUDGET // max(n, 1))
        cur, tris = parts, _tris(parts)
        lo = lod
        if tris > target and g.nanite and lod == 0:           # a coarser cut of its Nanite surface
            was, g.nanite = g.nanite, (g.nanite[0], target) + g.nanite[2:]
            try:
                nxt = g.mesh_parts(pl["mesh"], pl["export"], pl["ovr"], 0)
            finally:
                g.nanite = was
            if nxt and MU_MIN_TRIS <= _tris(nxt) < tris:
                cur, tris = lifted(pl, nxt, target), _tris(nxt)
        while tris > target:
            lo += 1
            nxt = g.mesh_parts(pl["mesh"], pl["export"], pl["ovr"], lo) if lo < lod + 6 else None
            t2 = _tris(nxt)
            if not nxt or t2 >= tris or t2 < MU_MIN_TRIS:
                break
            cur, tris = nxt, t2
        if tris > target and not any(int(p.get("kind") or 0) for p in cur if not p.get("hidden")):
            from ...core.meshsimp import cluster      # no lighter LOD: opaque pieces get simplified
            vis = [p for p in cur if not p.get("hidden")]
            cur = cluster(vis, target)
            report["simplified"] = report.get("simplified", 0) + 1
        lighter_of[key] = cur
        return cur

    lifted_of = {}

    def lifted(pl, parts, cut=0):
        """masked / translucent parts of a prop or a building (decals: paint, labels, rust, dirt) lie on its
        opaque faces, in UE drawn as mesh decals; in X-Ray (and the editor) such coplanar faces flicker
        (z-fighting). They are lifted along their normals by OVERLAY_LIFT; a whole mesh that overlays another one
        placed the same (moss on a roof, stucco on a wall, welds on a girder: `overlays`) by rank x OVERLAY_LIFT"""
        key = (pl["mesh"], pl["export"], pl["ovr"], cut)
        if key not in lifted_of:
            out = []
            onto = section_overlaps(parts or [])
            for k_, p in enumerate(parts or []):
                d = (OVERLAY_LIFT if int(p.get("kind") or 0) else 0) + (SECTION_LIFT if k_ in onto else 0)
                if d and p.get("nor") is not None and len(p["nor"]) == len(p["pos"]):
                    n = np.asarray(p["nor"], np.float64)
                    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
                    p = dict(p, pos=(np.asarray(p["pos"], np.float64) + n * d).astype(np.float32))
                out.append(p)
            lifted_of[key] = out
        return lifted_of[key]

    dups, shifts = overlays(g, places)
    open_of = {}

    def two_sided_open(pl, parts):
        """static parts: the open shells two-sided (holes filled with their backs)"""
        key = (pl["mesh"], pl["export"], pl["ovr"], id(parts))
        if key not in open_of:
            op = open_parts(parts)
            open_of[key] = [dict(p, two_sided=True) if k in op else p for k, p in enumerate(parts)]
            report["two_sided_parts"] = report.get("two_sided_parts", 0) + len(op)
        return open_of[key]

    for pi, pl in enumerate(places):
        if pi % 50 == 0:
            step(1 + pi / max(len(places), 1), 6, "models")
        foliage = pl["layer"] in FOLIAGE_LAYERS
        parts = g.mesh_parts(pl["mesh"], pl["export"], pl["ovr"], FOLIAGE_LOD if foliage else 0)
        if not foliage:
            parts = lifted(pl, parts)
        if not parts:
            missing.add(pl["mesh"])
            continue
        Ms = pl["M"]
        if pl.get("spline") is not None:
            bent = SP.bend([p for p in parts if not p.get("hidden")], pl["spline"])
            bake(bent, Ms, Ms[0][3, :3])
            continue
        P = np.concatenate([p["pos"] for p in parts]) if parts else np.zeros((1, 3))
        diag = float(np.linalg.norm(P.max(0) - P.min(0))) / 100
        if foliage:
            report["foliage"] += len(Ms)
        for mi, M in enumerate(Ms):
            if (pi, mi) in dups:                              # the same mesh placed twice the same: once
                continue
            if (pi, mi) in shifts:                            # on another mesh's faces: moved off them
                M = np.array(M, np.float64)
                M[3, :3] += shifts[(pi, mi)]
            if BLACK_BOX.search(pl["mesh"]):
                M = inset(M, P, BLACK_BOX_INSET)
            pl_ = pl
            scale = float(np.linalg.norm(M[:3, :3], axis=1).max())
            static = not foliage and not DOOR_MESH.search(pl["mesh"]) and (pl["layer"] in STATIC_GRIDS or
                                                                           diag * scale >= STATIC_DIAG)
            if static:
                bake(two_sided_open(pl, parts), M[None], M[3, :3])
                continue
            # masked / translucent surfaces of a prop stay in its MU object (def_objects_lod alpha-tests them): baked
            # into the static geometry they outlived the prop - a door deleted in the editor stayed as an invisible
            # wall (its glass)
            X = to_xray_matrix(M)
            mirrored = np.linalg.det(X[:3, :3]) < 0
            if mirrored:
                X[:3, :3] = np.diag([-1.0, 1.0, 1.0]) @ X[:3, :3]
            obj = mu_object(pl_, lighter(pl_, parts, FOLIAGE_LOD if foliage else 0), mirrored, foliage)
            if obj is None:
                continue
            scene.append((f"{obj[0]}_{len(scene)}", ref_prefix + "mu\\" + obj[0], X))
            report["mu_placed"] += 1
            report["mu_tris"] += obj[1]
    report["models_missing"] = sorted(missing)[:20]

    # ---- the landscape: colour map x detail layers by a mask (a terrain blender of ours)
    step(2, 6, "terrain")
    step_q = int(options.get("terrain_step") or TERRAIN_STEP)
    seeds = []
    land_gm = material_of("materials\\earth", mtl_names)
    comps = []
    total = {}
    for pk_, p, M in data["lands"]:
        gr = L.landscape_grid(p)
        if gr.size <= 0:
            continue
        a, b = (box[0] - M[3, 0]) / M[0, 0], (box[2] - M[3, 0]) / M[0, 0]
        c, d = (box[1] - M[3, 1]) / M[1, 1], (box[3] - M[3, 1]) / M[1, 1]
        q = [max(0, int(np.floor(min(a, b)))), max(0, int(np.floor(min(c, d)))),
             min(gr.size, int(np.ceil(max(a, b)))), min(gr.size, int(np.ceil(max(c, d))))]
        if q[2] - q[0] < 1 or q[3] - q[1] < 1:
            continue
        hm = g.texture_rgba(pk_, p.get("HeightmapTexture"))
        if hm is None:
            continue
        ws = TE.weights(g, pk_, p, gr)
        sub = (slice(q[1], q[3] + 1), slice(q[0], q[2] + 1))
        for k_, w in ws.items():
            total[k_] = total.get(k_, 0.0) + float(w[sub].sum())
        comps.append((pk_, p, M, gr, q, L.heights(gr, hm), ws))
    layers = []
    for lay in sorted(total, key=lambda k_: -total[k_]):
        pkg = TE.layer_texture(g, lay)
        if pkg and total[lay] > 0:
            layers.append((lay, pkg))
        if len(layers) == 4:
            break
    blender = None
    if layers:
        lay_tex = [tex.use_package(f"terrain/layers/{re.sub(r'[^0-9a-z_]+', '_', lay.lower())}", pkg, True)
                   for lay, pkg in layers]
        sx = game_read("shaders.xr")
        new = TE.terrain_blender(sx, f"levels\\{name}_terrain", lay_tex[0], lay_tex) if sx else None
        if new is not None:
            p_ = os.path.join(out_gamedata, "shaders.xr")
            os.makedirs(out_gamedata, exist_ok=True)
            with open(p_, "wb") as f:
                f.write(new)
            blender = f"levels\\{name}_terrain"
        report["terrain_layers"] = [lay for lay, _p in layers]
    assoc = {}
    implicit = []
    for pk_, p, M, gr, q, h, ws in comps:
        ax = L.axis(gr.size, step_q)
        xs = np.unique(np.clip(np.concatenate([[q[0]], ax[(ax > q[0]) & (ax < q[2])], [q[2]]]), 0, gr.size))
        ys = np.unique(np.clip(np.concatenate([[q[1]], ax[(ax > q[1]) & (ax < q[3])], [q[3]]]), 0, gr.size))
        bx, by = int(p.get("SectionBaseX") or 0), int(p.get("SectionBaseY") or 0)

        def uvf(x, y, n=gr.size):
            return x / n, y / n
        Pu, _N, UV, F = _land_rect(h, xs, ys, M, uvf)
        key = f"terrain/{name}_{bx}_{by}"
        t = tex.use_image(key, TE.base_image(g, bx, by, gr.size))
        if blender:
            implicit.append(t)
        if layers:
            tex.use_image(key + "_mask", TE.mask_image(ws, [lay for lay, _p in layers]), alpha=True)
            assoc[t] = f"{lay_tex[0]}, {TE.detail_scale(gr.size):.6f}, usage[diffuse]"
        s = {"shader": blender or "default", "texture": t, "xrlc": _pick_xrlc(lib, True, False, True),
             "gamemtl": land_gm, "two_sided": False}
        bake_raw(xw(Pu), UV, flip(F), s, ("terrain", bx, by))
        report["terrain_tris"] += len(F)
        # seeds of the AI grid: every SEED_STEP metres over the part
        for sx_ in np.arange(xs[0], xs[-1] + 1e-6, SEED_STEP):
            for sy_ in np.arange(ys[0], ys[-1] + 1e-6, SEED_STEP):
                ix, iy = int(min(gr.size, round(sx_))), int(min(gr.size, round(sy_)))
                pt = np.array([ix, iy, h[iy, ix], 1.0]) @ M
                seeds.append([float(v) for v in xw(pt[:3] + np.array([0, 0, 50.0]))])
    report["terrain_blender"] = blender or ""

    # ---- grass: baked grass foliage -> level.details
    step(2.5, 6, "grass")
    gdata, ginfo = grass_details(g, grass, tex)
    dpath = os.path.join(out_raw, "levels", name, DETAIL_FILE)
    os.makedirs(os.path.dirname(dpath), exist_ok=True)
    if gdata:
        with open(dpath, "wb") as f:
            f.write(gdata)
    elif os.path.isfile(dpath):
        os.remove(dpath)
    report["grass"] = ginfo

    # ---- write the static tiles
    step(3, 6, "static")
    sector_items = []
    for key, tl in sorted(tiles.items(), key=lambda kv: str(kv[0])):
        if not tl["P"]:
            continue
        on = unique(f"{name}_" + ("terrain_%d_%d" % key[1:] if key[0] == "terrain" else "st_%d_%d" % key))
        mesh = {"name": "sector_0", "pos": np.concatenate(tl["P"]).astype(np.float32), "nor": None,
                "uv": np.concatenate(tl["UV"]), "faces": np.concatenate(tl["F"]), "surface": np.concatenate(tl["S"])}
        with open(os.path.join(obj_dir, on + ".object"), "wb") as f:
            f.write(sdk.write_object([mesh], tl["surfs"]))
        scene.append((on, ref_prefix + on, np.eye(4)))
        sector_items.append((on, "sector_0"))
        report["static_objects"] += 1
        report["static_tris"] += len(mesh["faces"])

    # ---- lamps
    lamps = []
    for lt in data["lights"]:
        p = lt["props"]
        if p.get("bAffectsWorld") is False:
            continue
        col = p.get("LightColor")
        color = [c / 255 for c in col[:3]] if isinstance(col, list) and len(col) >= 3 else [1.0, 1.0, 1.0]
        inten = float(p.get("Intensity") or 5000.0)
        lp = {"pos": [float(v) for v in xw(lt["M"][3, :3])], "color": color,
              "brightness": float(np.clip(math.sqrt(inten / 5000.0), 0.2, 2.0)),
              "range": float(np.clip(float(p.get("AttenuationRadius") or 1000.0) / 100, 1.0, 60.0)), "anim": ""}
        if lt["cls"] == "SpotLightComponent":
            d = xr(lt["M"][0, :3]) * 100
            lp["dir"] = [float(v) for v in d / (np.linalg.norm(d) or 1)]
            lp["cone"] = float(np.radians(2 * float(p.get("OuterConeAngle") or 44.0)))
        lamps.append(lp)

    # ---- the scene parts
    step(4, 6, "scene")
    from ...core import decompile_parts as dp
    from ...core.transfer.lamps import angles_of
    from ...core.xform import decompose
    gid = sdk.guid()
    lvl_dir = os.path.join(out_raw, "levels", name)
    os.makedirs(lvl_dir, exist_ok=True)
    lvl = sdk.level_ltx(name, gid)
    lvl.w("build_params", "xrlc", "soc" if target == "soc" else "cs")
    if implicit:              # the terrain: lit as xrLC's implicit lighting (the terrain blender wants a _lm)
        lvl.w("build_params", "implicit", ",".join(implicit))
        lvl.w("build_params", "implicit_size", 512)
    with open(os.path.join(out_raw, "levels", name + ".level"), "wb") as f:
        f.write(lvl.bytes())
    part = sdk.part_ltx(gid)
    for k, (oname, ref, M) in enumerate(scene):
        pos, hpb, scale = decompose(M)
        s_ = f"object_{k}"
        part.w(s_, "clsid", 2)
        part.w(s_, "co_flags", 0)
        part.w(s_, "name", oname)
        part.w(s_, "position", sdk.fvec(pos))
        part.w(s_, "rotation", sdk.fvec((hpb[1], hpb[0], hpb[2])))
        part.w(s_, "scale", sdk.fvec(scale))
        part.w(s_, "version", 0x12)
        part.w(s_, "reference_name", ref)
        part.w(s_, "flags", 0)
    part.w("main", "objects_count", len(scene))
    part.w("main", "version", 0)
    part.w("main", "flags", 0)
    S = sdk.part_ltx(gid)
    dp._custom(S, "object_0", dp.CLS_SECTOR, "sector_0")
    S.w("object_0", "version", 0x12)
    S.w("object_0", "sector_color", "120,160,200,255")
    S.w("object_0", "default", "off")
    S.w("object_0", "items_count", len(sector_items))
    for k, (obj, mesh) in enumerate(sector_items):
        S.w("object_0", f"item_object_name_{k:04d}", obj)
        S.w("object_0", f"item_mesh_name_{k:04d}", mesh)
    S.w("object_0", "change_map_to_idx", 255)
    S.w("main", "objects_count", 1)
    S.w("main", "version", 0)
    S.w("main", "flags", 0)
    Lt = sdk.part_ltx(gid)
    for k, lp in enumerate(lamps):
        spot = "dir" in lp
        dp.light_object(Lt, f"object_{k}", f"light_{k}", lp["pos"], angles_of(lp["dir"]) if spot else (0.0, 0.0, 0.0),
                        dp.D3D_SPOT if spot else dp.D3D_POINT, lp["color"], lp["brightness"], lp["range"],
                        (1.0, 0.0, 0.0), lp.get("cone", 0.0), 0, dp.FL_AFFECT_STATIC | dp.FL_AFFECT_DYNAMIC)
    Lt.w("main", "objects_count", len(lamps))
    Lt.w("main", "version", 0)
    Lt.w("main", "flags", 0)
    for fn, Lx in (("scene_object.part", part), ("sector.part", S), ("light.part", Lt)):
        with open(os.path.join(lvl_dir, fn), "wb") as f:
            f.write(Lx.bytes())
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if seeds:
        c2 = xw([cx, cy, 0])
        seeds.sort(key=lambda s_: (s_[0] - c2[0]) ** 2 + (s_[2] - c2[2]) ** 2)
    report.update(lamps=len(lamps), seeds=seeds, start=seeds[0] if seeds else None,
                  lamp_points=[{k_: lp[k_] for k_ in ("pos", "color", "brightness", "range", "anim", "dir", "cone") if k_ in lp}
                               for lp in lamps])
    with open(os.path.join(lvl_dir, POINTS_FILE), "w") as f:
        json.dump({"start": report["start"], "seeds": seeds, "lamps": report["lamp_points"], "indoor": False,
                   "ladders": ladder_points(data.get("ladders") or [])}, f)
    report["ladders"] = len(data.get("ladders") or [])
    step(5, 6, "textures")
    for k_, (dk, rep_) in tex.detail.items():        # layered materials: their base tile as a detail texture
        if k_ in tex.sink.uses:
            assoc[FOLDER + "\\" + k_.replace("/", "\\")] = \
                f"{FOLDER}\\{dk.replace('/', chr(92))}, {rep_:.6f}, usage[diffuse]"
    tex.sink.write(game_read)
    report["detail_textures"] = len({d for d, _r in tex.detail.values()})
    report["textures_2048"] = len(tex._big or ())
    if assoc:
        from ...core.transfer.textures import section_lines
        p_ = os.path.join(out_gamedata, "textures", "textures.ltx")
        if os.path.isfile(p_):
            with open(p_, "rb") as f:
                text = f.read().decode("cp1251", "replace")
        else:
            text = (game_read("textures/textures.ltx") or b"").decode("cp1251", "replace")
        os.makedirs(os.path.dirname(p_), exist_ok=True)
        with open(p_, "wb") as f:
            f.write(section_lines(text, "association", assoc).encode("cp1251", "replace"))
    report.update(scene_objects=len(scene), textures=sum(tex.sink.done.values()), bumps=tex.sink.bumps,
                  textures_missing=sorted(tex.sink.missing)[:20])
    total = report["static_tris"] + report["mu_unique_tris"]          # the terrain is in the static tiles
    if total > HEAVY_TRIS or report["mu_tris"] > HEAVY_PLACED:
        report["warning"] = (f"Тяжёлый район: {total / 1e6:.1f} млн треугольников геометрии и моделей "
                             f"(модели расставлены {report['mu_tris'] / 1e6:.1f} млн); в уровнях ЗП — 3,5-4,3 млн. "
                             f"Сборка будет долгой, редактор и игра могут не потянуть: возьмите район меньше")
    step(6, 6, "done")
    return report


def uv_span(part):
    """metres of surface per repeat of the texture on a mesh part: sqrt(area / UV area). A tiling wall has
    0.5 - 2; a thing unwrapped once into the picture has its own size"""
    if "_span" in part:
        return part["_span"]
    v = 0.0
    uv = part.get("uv")
    if uv is not None and len(uv) == len(part["pos"]):
        P = np.asarray(part["pos"], np.float64) / 100
        U = np.asarray(uv, np.float64)
        F = np.asarray(part["idx"], np.int64).reshape(-1, 3)
        if len(F):
            a = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1).sum()
            e1, e2 = U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]
            b = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
            v = float(np.sqrt(a / b)) if b > 1e-9 else 0.0
    part["_span"] = v
    return v


def nanite_spec(error):
    return (float(error), NANITE_MESH, NANITE_DIAG, NANITE_THIN)


def nanite_error(g, places, budget, progress=None):
    """the error (cm) to take the region's Nanite meshes at: the finest of NANITE_ERRORS at which they, as placed,
    fit the budget -> (error, triangles then); (None, 0): no Nanite meshes here"""
    specs = tuple(nanite_spec(e) for e in NANITE_ERRORS)
    total = np.zeros(len(NANITE_ERRORS))
    any_ = False
    for i, pl in enumerate(places):
        if progress and i % 50 == 0:
            progress(i, len(places))
        if pl["layer"] in FOLIAGE_LAYERS:
            continue
        cuts = g.nanite_cuts(pl["mesh"], pl["export"], specs)
        if cuts:
            any_ = True
            total += np.asarray(cuts) * len(pl["M"])
    if not any_:
        return None, 0
    fit = np.nonzero(total <= budget)[0]
    k = int(fit[0]) if len(fit) else len(NANITE_ERRORS) - 1
    return NANITE_ERRORS[k], int(total[k])


def is_mask(a):
    """an alpha channel that cuts out (mostly 0 / 255, soft edges) - not roughness or height in a masked material
    S2 masks only to fade LODs (cloth, character props): alpha-tested, those had holes all over"""
    a = np.asarray(a)
    if a.size == 0:
        return False
    mid = float(((a >= 96) & (a < 208)).mean())
    return mid < 0.4 and float((a < 96).mean()) > 0.005


def open_parts(parts):
    """the parts of a mesh that are open shells (edges used by one triangle only, after welding by position): S2
    models a building's walls one-sided where its camera never looks; in X-Ray the player walks there - holes.
    -> {part index}"""
    out = set()
    for k, p in enumerate(parts or []):
        if p.get("hidden") or int(p.get("kind") or 0):
            continue
        I = np.asarray(p["idx"]).reshape(-1, 3)
        if len(I) < 2:
            continue
        _u, w = np.unique(np.round(np.asarray(p["pos"], np.float64), 1), axis=0, return_inverse=True)
        J = w.reshape(-1)[I]
        E = np.sort(np.concatenate([J[:, [0, 1]], J[:, [1, 2]], J[:, [2, 0]]]), axis=1)
        _e, cnt = np.unique(E, axis=0, return_counts=True)
        if (cnt == 1).mean() > OPEN_EDGES:
            out.add(k)
    return out


def inset(M, P, d):
    """a placement (row-vector 4x4, UE cm) shrunk about its mesh's middle so each face comes in by d (world cm)"""
    lo, hi = P.min(0), P.max(0)
    c = (lo + hi) / 2
    sc = np.linalg.norm(M[:3, :3], axis=1)                       # the instance scale per local axis
    ext = np.maximum((hi - lo) * sc, 1e-6)
    k = np.clip(1 - 2 * d / ext, 0.5, 1.0)
    out = np.array(M, np.float64)
    out[:3, :3] = k[:, None] * M[:3, :3]
    out[3, :3] = M[3, :3] + (c * (1 - k)) @ M[:3, :3]
    return out


def overlays(g, places):
    """placements that would flicker (z-fighting) -> (dups, shifts):
    dups {(place, instance)}: the same mesh placed again with the same transform - left out;
    shifts {(place, instance): UE cm vector}: big faces of two placements on one plane, the same side, overlapping
    (stucco on a wall, moss on a roof, two variants of a box) - the smaller mesh is moved OVERLAY_SHIFT off the
    shared faces, as a whole. Nothing is inflated along normals: a building's parts share one pivot (30 meshes of
    the science bunker), and ranking those blew the building apart"""
    seen, dups = {}, set()
    for pi, pl in enumerate(places):
        if pl.get("spline") is not None or pl["layer"] in FOLIAGE_LAYERS:
            continue
        for mi, M in enumerate(pl["M"]):
            k = (pl["mesh"], tuple(np.round(M[3, :3] * 2).astype(np.int64)),
                 tuple(np.round(M[:3, :3].ravel() * 1000).astype(np.int64)))
            if k in seen:
                dups.add((pi, mi))
            seen[k] = True
    size = {}

    def diag(mesh):
        if mesh not in size:
            ps = g.mesh_parts(mesh, None, (), 0) or []
            P = np.concatenate([p["pos"] for p in ps]) if ps else np.zeros((1, 3))
            size[mesh] = float(np.linalg.norm(P.max(0) - P.min(0)))
        return size[mesh]
    shifts = {}
    for a, b, n in coplanar_pairs(g, places, skip=dups):
        small = a if (diag(places[a[0]]["mesh"]), a) <= (diag(places[b[0]]["mesh"]), b) else b
        shifts[small] = shifts.get(small, np.zeros(3)) - n          # UE faces: the outside is against cross
    for k, v in shifts.items():
        ln = float(np.linalg.norm(v))
        shifts[k] = v / ln * OVERLAY_SHIFT if ln > 1e-6 else np.zeros(3)
    return dups, shifts


def coplanar_pairs(g, places, min_area=400.0, eps=0.3, skip=()):
    """pairs of placements (place index, instance index) with big faces (min_area cm2 x2) on the same plane, the same
    side, overlapping: [((pi, mi), (pj, mj), the faces' normal (their cross product, unit))]"""
    tri, own, keys = [], [], []
    for pi, pl in enumerate(places):
        if pl.get("spline") is not None or pl["layer"] in FOLIAGE_LAYERS:
            continue
        ps = [p for p in g.mesh_parts(pl["mesh"], pl["export"], pl["ovr"], 0) or [] if not p.get("hidden")]
        loc = []
        for p in ps:
            I = np.asarray(p["idx"]).reshape(-1, 3)
            if len(I):
                loc.append(np.asarray(p["pos"], np.float64)[I])
        if not loc:
            continue
        L = np.concatenate(loc)
        L = L[np.linalg.norm(np.cross(L[:, 1] - L[:, 0], L[:, 2] - L[:, 0]), axis=1) > min_area]
        if not len(L):
            continue
        for mi, M in enumerate(pl["M"]):
            if (pi, mi) in skip:
                continue
            tri.append(L @ M[:3, :3] + M[3, :3])
            own.append(np.full(len(L), len(keys)))
            keys.append((pi, mi))
    if len(keys) < 2:
        return []
    T, O = np.concatenate(tri), np.concatenate(own)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    d = (n * T[:, 0]).sum(1)
    C = T.mean(1)
    key = np.concatenate([np.round(n * 40).astype(np.int64), np.round(d / (2 * eps)).astype(np.int64)[:, None]], 1)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    found = {}
    for grp in np.split(order, np.nonzero(np.diff(inv[order]))[0] + 1):
        owners = np.unique(O[grp])
        if len(owners) < 2 or len(owners) > 64:
            continue
        for x in range(len(owners)):
            for y in range(x + 1, len(owners)):
                pair = (int(owners[x]), int(owners[y]))
                if pair in found:
                    continue
                A, B = grp[O[grp] == owners[x]], grp[O[grp] == owners[y]]
                if _inside_any(C[B], T[A], n[A]) or _inside_any(C[A], T[B], n[B]):
                    found[pair] = n[A[0]]
    return [(keys[a], keys[b], found[(a, b)]) for a, b in sorted(found)]


def section_overlaps(parts, eps=0.3):
    """the sections of a mesh with faces lying on another section's faces (the same plane, the same side, within
    eps cm; S2 paints a second material onto a wall as a section of its own) -> {index of the later section}"""
    tri, own = [], []
    for k, p in enumerate(parts):
        if p.get("hidden"):
            continue
        I = np.asarray(p["idx"]).reshape(-1, 3)
        if len(I):
            tri.append(np.asarray(p["pos"], np.float64)[I])
            own.append(np.full(len(I), k))
    if len(tri) < 2:
        return set()
    T, O = np.concatenate(tri), np.concatenate(own)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1)
    ok = a > 1e-6
    T, O, n, a = T[ok], O[ok], n[ok] / a[ok, None], a[ok]
    d = (n * T[:, 0]).sum(1)
    key = np.concatenate([np.round(n * 40).astype(np.int64), np.round(d / (2 * eps)).astype(np.int64)[:, None]], 1)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = set()
    C = T.mean(1)
    order = np.argsort(inv, kind="stable")
    for grp in np.split(order, np.nonzero(np.diff(inv[order]))[0] + 1):
        owners = np.unique(O[grp])
        if len(owners) < 2:
            continue
        for k in owners[1:]:
            if int(k) in out:
                continue
            lo, hi = grp[O[grp] < k], grp[O[grp] == k]
            lo = lo[np.abs(d[lo][:, None] - d[hi][None]).min(1) <= eps]
            if len(lo) and (_inside_any(C[hi], T[lo], n[lo]) or _inside_any(C[lo], T[hi], n[hi])):
                out.add(int(k))
    return out


def _inside_any(P, T, n):
    """any of the points P (m, 3) inside any of the triangles T (k, 3, 3) (normals n), by the edge sides"""
    for s in range(0, len(P), 256):
        p = P[s:s + 256, None, :]
        ok = np.ones((len(p), len(T)), bool)
        for e in range(3):
            a, b = T[None, :, e], T[None, :, (e + 1) % 3]
            ok &= (np.cross(b - a, p - a) * n[None]).sum(2) >= -1e-6
        if ok.any():
            return True
    return False


def _tris(parts):
    return sum(len(np.asarray(p["idx"]).reshape(-1, 3)) for p in parts or [] if not p.get("hidden"))


def _main_texture(g, mesh):
    """the texture of a grass mesh's biggest part (its lowest LOD: only the texture is wanted)"""
    try:
        ps = [p for p in g.mesh_parts(mesh, None, (), 0) or [] if not p.get("hidden") and p.get("texture")]
    except (ValueError, KeyError, IndexError):
        return None
    return max(ps, key=lambda p: len(p["idx"]))["texture"] if ps else None


def grass_details(g, grass, tex):
    """baked grass instances -> level.details (core.details.write): each grass mesh a detail model (its first LOD of
    at most GRASS_TRIS triangles, the texture of its biggest part), planted where the game has its instances"""
    from ...core.details import DETAIL_SHADER, dm_bytes, write
    per, rep_merged = {}, [0]
    for pl in grass:
        e = per.setdefault(pl["mesh"], {"pos": [], "scale": []})
        e["pos"].append(xw(pl["M"][:, 3, :3]))
        e["scale"].append(np.linalg.norm(pl["M"][:, :3, :3], axis=2).mean(1))
    models, by_tex = [], {}
    for mesh, e in sorted(per.items(), key=lambda kv: -sum(len(x) for x in kv[1]["pos"])):
        if len(models) >= 63:          # over the engine's 63 models: planted as a kept model of the same texture
            k = by_tex.get(_main_texture(g, mesh))
            if k is not None:
                models[k]["pos"] = np.concatenate([models[k]["pos"]] + e["pos"])
                rep_merged[0] += 1
            continue
        parts = None
        for lod in range(8):
            ps = g.mesh_parts(mesh, None, (), lod)
            if not ps:
                break
            parts = ps
            if sum(len(p["idx"]) for p in ps if not p.get("hidden")) <= GRASS_TRIS:
                break
        parts = [p for p in parts or [] if not p.get("hidden") and p.get("texture")]
        if not parts:
            continue
        main = max(parts, key=lambda p: len(p["idx"]))
        P = xr(main["pos"]).astype(np.float32)
        if len(P) > 65535:
            continue
        F = flip(main["idx"])
        foot = float(np.linalg.norm((P.max(0) - P.min(0))[[0, 2]]))
        shrink = 0.6 if foot > 1.5 else 1.0
        sc = np.concatenate(e["scale"])
        smin, smax = (float(np.percentile(sc, 10)), float(np.percentile(sc, 90))) if len(sc) else (1.0, 1.0)
        t = tex.use_detail(main["texture"])
        by_tex.setdefault(_main_texture(g, mesh), len(models))
        models.append({"pos": np.concatenate(e["pos"]), "shrink": shrink,
                       "dm": dm_bytes(DETAIL_SHADER, t, smin * shrink, max(smin, smax) * shrink, P,
                                      np.asarray(main["uv"], np.float32), F)})
    data, rep = write(models)
    rep["meshes"] = len(per)
    rep["merged"] = rep_merged[0]
    rep["instances_all"] = int(sum(len(pl["M"]) for pl in grass))
    return data, rep


def to_sdk(g, pk, options, name, game_folder, target=None, progress=None, source=None):
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(g, pk, options, name, out_raw, out_gamedata, game_read, prog, tgt)
    try:
        return transfer.to_sdk(name, game_folder, conv, target, progress, indoor=False, source=source)
    finally:
        g.nanite = None
        g.release()
