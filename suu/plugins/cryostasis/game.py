"""A Cryostasis install as data: Data/ loose files (no archives), the material and entity scripts, levels
(Areas/<level>/Sectors/*.csf) in X-Ray space, textures as DDS (TGA / BMP made into DDS).

X-Ray space: metres (the game's unit is 1/128 m), Y up, and X mirrored: the game's space is right-handed (its
people, Biped skeletons, have their left hand at -x facing -z; the stalker's at +x), X-Ray's left-handed. So a
position (x, y, z) is (-x, y, z) / 128, triangles turn their winding, a rotation R (rows on row vectors) is S R S."""
import glob
import os
import re
import threading

import numpy as np

from . import atmos as A

SCALE = 1.0 / 128.0          # game units -> metres (a door 280 units high, a man 240)
MIRROR = np.array([-1.0, 1.0, 1.0])                 # the game's right-handed space -> X-Ray's left-handed
XYZ = (MIRROR * SCALE).astype(np.float32)


def xr_part(p):
    """an atmos.meshes part -> X-Ray space (positions, winding)"""
    return dict(p, pos=(p["pos"] * XYZ).astype(np.float32), idx=np.ascontiguousarray(p["idx"][:, [0, 2, 1]]))


def xr_pos(v):
    return [float(a) for a in np.asarray(v, np.float64) * MIRROR * SCALE]


def xr_matrix(R, t):
    """the game's rotation (rows) and position -> X-Ray 4x4 row-vector placement"""
    S = np.diag(MIRROR)
    W = np.eye(4)
    W[:3, :3] = S @ np.asarray(R, np.float64) @ S
    W[3, :3] = xr_pos(t)
    return W
TEX_PREFIX = "cryostasis\\"  # X-Ray texture names: cryostasis\<path under Data/Textures>
HELPER = re.compile(r"^(player|camera|dummy|trigger|light|sound|point|target|path|waypoint|marker|spawn)", re.I)
PEOPLE = ("characters/actors/", "characters/monsters/", "characters/animals/")
TEX_EXT = (".dds", ".tga", ".bmp")

_games, _lock = {}, threading.Lock()


def data_dir(root):
    """the game's Data folder from the game's folder or Data itself, or None"""
    if not root or not os.path.isdir(root):
        return None
    for d in (root, os.path.join(root, "Data"), os.path.join(root, "data")):
        if os.path.isfile(os.path.join(d, "Scripts", "description", "characters.cfg")) or \
                os.path.isfile(os.path.join(d, "scripts", "description", "characters.cfg")):
            return d
    return None


def game(data):
    with _lock:
        g = _games.get(os.path.normcase(os.path.abspath(data)))
        if g is None:
            g = _games[os.path.normcase(os.path.abspath(data))] = Game(data)
        return g


class Game:
    def __init__(self, data):
        self.data = data
        self._files = None
        self._shaders = None
        self._models = None
        self._lock = threading.Lock()

    # ---- files
    @property
    def files(self):
        """{relative path lower "/": disk path} of Data"""
        with self._lock:
            if self._files is None:
                out = {}
                for d, _dirs, fs in os.walk(self.data):
                    rel = os.path.relpath(d, self.data).replace("\\", "/")
                    rel = "" if rel == "." else rel.lower() + "/"
                    for f in fs:
                        out[rel + f.lower()] = os.path.join(d, f)
                self._files = out
            return self._files

    def path(self, rel):
        return self.files.get(rel.replace("\\", "/").lower())

    def read(self, rel):
        p = self.path(rel)
        if p is None:
            return None
        with open(p, "rb") as f:
            return f.read()

    def _text(self, p):
        with open(p, "rb") as f:
            return f.read().decode("cp1251", "replace")

    @property
    def shaders(self):
        if self._shaders is None:
            sh = {}
            for rel, p in self.files.items():
                if rel.startswith("scripts/description/materials/default/") and rel.endswith(".cfg"):
                    A.parse_shaders(self._text(p), sh)
            self._shaders = sh
        return self._shaders

    @property
    def models(self):
        if self._models is None:
            m = {}
            for n in ("entities.cfg", "characters.cfg"):
                p = self.path("scripts/description/" + n)
                if p:
                    A.parse_models(self._text(p), m)
            self._models = m
        return self._models

    def levels(self):
        """[level folder name as on disk]"""
        out = set()
        for rel in self.files:
            m = re.match(r"^areas/([^/]+)/sectors/[^/]+\.csf$", rel)
            if m:
                out.add(m.group(1))
        return sorted(out)

    def sectors(self, level):
        """[(file name, bytes)] of Areas/<level>/Sectors/*.csf"""
        pre = f"areas/{level.lower()}/sectors/"
        return [(rel[len(pre):], self.read(rel)) for rel in sorted(self.files)
                if rel.startswith(pre) and rel.endswith(".csf") and "/" not in rel[len(pre):]]

    # ---- textures
    def texture_file(self, tex):
        """texture path under Data/Textures (no extension) -> (relative path, ext) or None"""
        t = (tex or "").replace("\\", "/").lower()
        if t.startswith("textures/"):                 # older models name them from Data
            t = t[len("textures/"):]
        for e in TEX_EXT:
            if "textures/" + t + e in self.files:
                return "textures/" + t + e, e
        return None

    def texture_dds(self, tex):
        """-> DDS bytes or None (TGA / BMP made into DDS)"""
        f = self.texture_file(tex)
        if f is None:
            return None
        data = self.read(f[0])
        if f[1] == ".dds":
            return data
        from . import images
        from ...core import dxt
        try:
            return dxt.dds_dxt5(images.decode(data, f[1]))
        except (ValueError, IndexError, Exception):  # noqa: BLE001 - an unreadable image: no texture
            return None

    def alpha(self, tex):
        """the share of a texture's texels that are see-through (alpha < 128); 0 for none or unreadable. The game
        alpha-tests any diffuse map that has an alpha (its decals, garbage, grates, pages: "_d" textures as often as
        "_da" ones), so this decides the X-Ray shader. Cached."""
        cache = self.__dict__.setdefault("_alpha", {})
        if tex in cache:
            return cache[tex]
        val = 0.0
        d = self.texture_dds(tex)
        if d is not None:
            from ...core import dds
            try:
                w, h, px, _i = dds.decode(d)
                a = np.frombuffer(px, np.uint8).reshape(-1, 4)[:, 3]
                val = float((a < 128).mean())
            except Exception:  # noqa: BLE001 - unreadable: opaque
                val = 0.0
        cache[tex] = val
        return val

    def image(self, tex):
        """a texture as (h, w, 4) RGBA or None"""
        d = self.texture_dds(tex)
        if d is None:
            return None
        from ...core import dds
        try:
            w, h, px, _i = dds.decode(d)
        except Exception:  # noqa: BLE001
            return None
        return np.frombuffer(px, np.uint8).reshape(h, w, 4)

    # ---- models
    def model(self, path):
        """a .cmf under Data/Models -> parts (atmos.meshes) in metres, helpers and hidden parts left out; cached"""
        with self._lock:
            cache = self.__dict__.setdefault("_model_cache", {})
            if path in cache:
                return cache[path]
        u = self.read("models/" + path)
        parts = []
        if u:
            try:
                f = A.read(u)
                parts = [xr_part(p) for p in A.meshes(f, self.shaders) if not p["mat"]["hidden"]]
            except (ValueError, IndexError, KeyError):
                parts = []
        with self._lock:
            cache[path] = parts
        return parts


def emitters(u):
    """a sector file's emitters (0x14xx, 16 slots a sector): [{"name", "cls" (0x140e: the light, emlight_*),
    "gfx" (0x140d: its particles, gfx_snowstorm...), "pos" (game units), "rot" (3, 3),
    "stack": [floats]}] - lights are the classes emlight_*; their stack: 0 radius, 1-3 rgb, 6 intensity,
    8 the radius where it starts to fade"""
    import struct
    u = bytes(u)
    out, cur = [], {}

    def flush(cur):
        if cur.get("cls") is None or cur.get("pos") is None:
            return
        names, cls, pos = cur.get("name", []), cur["cls"], cur["pos"]
        rot, gfx = cur.get("rot"), cur.get("gfx", [])
        st, n = cur.get("stack", (np.zeros(0, np.float32), 0))
        for i in range(max(len(cls), len(gfx))):
            c = cls[i] if i < len(cls) else ""
            gx = gfx[i] if i < len(gfx) else ""
            if not (c or gx) or len(pos) < i * 3 + 3:
                continue
            procs = cur.get("proc", [])
            out.append({"name": names[i] if i < len(names) else "", "cls": c, "gfx": gx,
                        "proc": procs[i] if i < len(procs) else "",
                        "pos": pos[i * 3:i * 3 + 3].astype(np.float64),
                        "rot": rot[i * 9:i * 9 + 9].reshape(3, 3) if rot is not None and len(rot) >= i * 9 + 9 else np.eye(3),
                        "stack": [float(x) for x in st[i * n:i * n + n]] if n and len(st) >= i * n + n else []})
    for cid, o, s in A.chunks(u):
        if cid == 0x1003:
            flush(cur)
            cur = {}
        elif cid == 0x1401:
            cur["name"] = A._fixed(u, o, s, 32)
        elif cid == 0x1405:
            cur["pos"] = A._arr(u, o, s, "<f4")
        elif cid == 0x1406:
            cur["rot"] = A._arr(u, o, s, "<f4")
        elif cid == 0x140e:
            cur["cls"] = A._fixed(u, o, s, 64)
        elif cid == 0x140d:
            cur["gfx"] = A._fixed(u, o, s, 64)
        elif cid == 0x1418:
            cur["proc"] = A._fixed(u, o, s, 64)
        elif cid == 0x1423 and s >= 4:
            n = struct.unpack_from("<I", u, o)[0]
            cur["stack"] = (A._arr(u, o + 4, s - 4, "<f4"), n)
    flush(cur)
    return out


LIGHT_SKIP = re.compile(r"cold|directional|weather|caustic", re.I)
# the emitter's procedure (0x1418) -> the X-Ray colour animator that blinks the same way (SoC's lanims.xr)
BLINK = [(re.compile(r"sinus", re.I), "light\\light_omni_white_idle"),
         (re.compile(r"blinkinterrupted|hitblink", re.I), "light\\light_galogen_br_01"),
         (re.compile(r"blink", re.I), "light\\omni_01_br")]


def _dir(e):
    """an emitter's direction in X-Ray space: its rotation's second row (projectors point along it: two thirds of
    the game's 815 point down)"""
    d = np.asarray(e["rot"], np.float64)[1] * MIRROR
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])


def lamps(u):
    """a sector file's lights -> [{"name", "pos" (m), "color", "brightness", "range" (m), "anim", "dir"?, "cone"?}]:
    emlight_point* as points, emlight_projector* as spots (the direction, Fov stack 7 as the cone); a lamp whose
    procedure blinks (Emitter_SinusLightBlink, _LightBlinkFreq, _LightBlinkInterrupted) gets the X-Ray animator that
    blinks alike (BLINK; the game keeps it only if its lanims.xr has it). Left out:
    emlight_cold* (the game's cold zones, no light), directional and weather emitters (the sky: sun_of)."""
    out = []
    for e in emitters(u):
        cls = e["cls"].lower()
        if not cls.startswith("emlight") or len(e["stack"]) < 7 or LIGHT_SKIP.search(cls):
            continue
        st = e["stack"]
        rng = st[0] * SCALE
        if rng <= 0.1 or max(st[1:4]) <= 0:
            continue
        col = tuple(max(0.0, min(1.0, c / 255.0)) for c in st[1:4])
        anim = next((a for rx, a in BLINK if rx.search(e.get("proc") or "")), "")
        lp = {"name": e["name"] or e["cls"], "pos": xr_pos(e["pos"]), "color": col,
              "brightness": max(0.1, min(3.0, st[6] or 1.0)), "range": min(rng, 30.0), "anim": anim, "cls": e["cls"]}
        if "projector" in cls:
            fov = st[7] if len(st) > 7 and 1.0 <= st[7] <= 170.0 else 90.0
            lp.update(dir=[float(x) for x in _dir(e)], cone=float(np.radians(fov)))
        out.append(lp)
    return out


# the game's particles -> the target game's (the first one its particles.xr has); a fire is a campfire (fires)
# (looping systems only: a level's static particles play for good)
GFX = [(re.compile(r"snowstorm|snowflakes|snowfromhole|snow_|blizzard", re.I), ("ghoul\\snow_effect", "ghoul\\snow_effect_old00")),
       (re.compile(r"snowyhaze|haze|fog", re.I), ("nature\\fog_foggy_00",)),
       (re.compile(r"sparks_blue|emsparks|electro", re.I), ("anomaly2\\group_items\\anomaly_electra_idle_sparks",
                                                          "anomaly2\\group_items\\generator_sparks")),
       (re.compile(r"spark", re.I), ("anomaly2\\group_items\\generator_sparks", "anomaly2\\group_items\\heat_sparks")),
       (re.compile(r"steam|smoke", re.I), ("anomaly2\\group_items\\heat_steam", "anomaly2\\group_items\\heat_smoke")),
       (re.compile(r"blood", re.I), ("anomaly2\\group_items\\body_tear_blood_02", "ghoul\\anomal-01-blood")),
       (re.compile(r"fluid|shower|drip|water", re.I), ("light_fx\\group_items\\light_rainy_01_drops",
                                                       "light_fx\\group_items\\light_rainy_01_drops2")),
       (re.compile(r"(^|_)fire", re.I), ("fire",))]
GFX_MERGE = 6.0              # particles of one kind closer than this (metres) are one
GFX_MAX = 120                # at most this many particle systems a level


def effects(u_list):
    """the level's particle emitters -> [{"gfx", "kinds" (candidate names), "pos"}], merged and capped"""
    out = []
    for u in u_list:
        for e in emitters(u):
            g = e.get("gfx") or ""
            kinds = next((k for rx, k in GFX if g and rx.search(g)), None)
            if not kinds:
                continue
            p = np.array(xr_pos(e["pos"]))
            if any(o["kinds"] == kinds and np.linalg.norm(o["pos"] - p) < GFX_MERGE for o in out):
                continue
            out.append({"gfx": g, "kinds": kinds, "pos": p})
    return out[:GFX_MAX] if len(out) <= GFX_MAX else [o for o in out if o["kinds"][0] == "fire"] + \
        [o for o in out if o["kinds"][0] != "fire"][:GFX_MAX]


def sun_of(u_list):
    """the level's strongest directional emitter (the light of its open decks) -> (direction in X-Ray space, rgb)
    or None"""
    best, key = None, 0.0
    for u in u_list:
        for e in emitters(u):
            cls = e["cls"].lower()
            if "directional" not in cls or len(e["stack"]) < 7:
                continue
            st = e["stack"]
            k = st[0] * max(st[6], 0.05) * max(st[1:4]) / 255.0
            if k > key:
                key, best = k, ([float(x) for x in _dir(e)], tuple(c / 255.0 for c in st[1:4]))
    return best


def level(g, name):
    """a level -> {"sectors": parts (metres, hidden left out), "entities": [{type, model, W 4x4}], "lamps", "players",
    "missing"}"""
    parts, ents, lmp, players, missing = [], [], [], [], set()
    files = g.sectors(name)
    for fn, u in files:
        f = A.read(u)
        for p in A.meshes(f, g.shaders):
            if p["mat"]["hidden"]:
                continue
            parts.append(dict(xr_part(p), file=fn))
        for e in A.entities(u):
            W = xr_matrix(e["rot"], e["pos"])
            if e["type"].lower() == "player":
                players.append(W[3, :3].tolist())
            if HELPER.match(e["type"]):
                continue
            model = g.models.get(e["type"].lower())
            if not model:
                missing.add(e["type"])
                continue
            ents.append({"type": e["type"], "model": model, "W": W, "person": model.startswith(PEOPLE)})
        lmp += lamps(u)
    return {"sectors": parts, "entities": ents, "lamps": lmp, "players": players, "missing": sorted(missing),
            "sun": sun_of([u for _f, u in files]), "effects": effects([u for _f, u in files])}


def tex_name(t):
    t = (t or "").replace("/", "\\").lower()
    return TEX_PREFIX + t if t else ""
