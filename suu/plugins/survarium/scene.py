"""Survarium (Vostok) level -> X-Ray SDK scene, the way metro_scene writes one, so that our xrLC builds it into a
level of SoC / CS / CoP. Survarium bakes no light: the build lights it all (the sun from the map's environment, the
sky, its lamps).

* every model of render_visuals is placed by its position, angles and scale (vostok.placement);
* the terrain and big models placed once or twice are static geometry (lightmaps), the rest props (MU objects,
  def_shaders\\def_objects_lod; foliage that is alpha-tested: flora\\leaf_wave, as SoC's trees);
* alpha-tested surfaces of other props go to a static object placed with the prop (def_aref): a MU tree visual
  is drawn by def_objects_lod, which does not alpha-test;
* textures (plain DDS) into gamedata/textures/survarium/...; the alpha of a texture no alpha-tested surface uses is
  made opaque (xrLC and the game's shadows read alpha as see-through);
* the map's lamps (client_objects "light") light the build and are the game's hanging lamps at run time;
* the AI grid grows from the map's logic points on the ground (winner points, resupply zones, artefact spots)."""
import json
import struct
import os
import re

import numpy as np

from ...core import sdk
from . import vostok as V
from ...core.decompile import _pick_xrlc
from ...core.transfer import POINTS_FILE, material_of, placeholder_dds

TEX_PREFIX = "survarium\\"
MU_DEFAULT = "def_shaders\\def_objects_lod"
LEAF = "flora\\leaf_wave"
STATIC_BIG = 12.0            # a model this big (box diagonal, metres) placed at most STATIC_MAX times is static
STATIC_MAX = 2
BLACK = "_black"             # a surface with no texture (Survarium's underground_black_mat): a black one
SKIP_MODELS = ("fx/",)       # effects (distortion cylinders of anomalies): no geometry of the level
SEED_TYPES = ("winner_point", "resupply_zone", "artefact_container", "timeout_anomaly_core")
NO_COLLISION_DIRS = ("flora/grass", "flora2/grass")


class VostokSceneError(ValueError):
    pass


def tex_name(t):
    t = (t or "").replace("/", "\\").lower()
    return TEX_PREFIX + t if t else ""


class _Textures:
    def __init__(self, arc, out_gamedata):
        self.arc, self.out, self.uses, self.done, self.missing = arc, out_gamedata, {}, {}, set()

    def use(self, t, alpha):
        t = (t or "").replace("\\", "/").lower()
        if t:
            self.uses[t] = self.uses.get(t, False) or bool(alpha)

    def write(self):
        from ...core import dds as dds_mod
        for t, alpha in sorted(self.uses.items()):
            data = placeholder_dds(0) if t == BLACK else self.arc.read(f"textures/{t}.dds")
            self.done[t] = data is not None
            if data is None:
                self.missing.add(t)
                data, alpha = placeholder_dds(), True
            if not alpha:
                inf = dds_mod.info(data)
                if "DXT5" in str(inf.get("format", "")).upper():
                    b = bytearray(data)
                    blk = np.frombuffer(b, np.uint8, offset=inf["offset"])
                    n = len(blk) // 16
                    blk = blk[:n * 16].reshape(n, 16)
                    blk[:, 0:2] = 255
                    blk[:, 2:8] = 0
                    data = bytes(b)
            p = os.path.join(self.out, "textures", "survarium", *t.split("/")) + ".dds"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)


WATER = [(r"boloto|swamp|marsh", ("effects\\waterstuden", "water\\water_studen")),
         (r"", ("effects\\water", "water\\water_water"))]


def water_of(material):
    """a Survarium water material -> (X-Ray water shader, the game's water texture): a swamp's still water as SoC's
    waterstuden, the rest as its water"""
    m = (material or "").lower()
    return next(v for rx, v in WATER if re.search(rx, m))


def level_parts(parts):
    """the parts of a model that go to the level: water planes (no texture, a water material) get the game's own
    water (p["water"]); any other part with no texture a black one (the game stops on an empty texture name:
    "_Name && _Name[0]", CResourceManager::_CreateTexture)"""
    out = []
    for p in parts or []:
        if not p["texture"]:
            if (p["material"] or "").lower().startswith("water"):
                p = dict(p, water=water_of(p["material"]), alpha_test=False)
            else:
                p = dict(p, texture=BLACK, alpha_test=False)
        out.append(p)
    return out


def model_dir(arc, model):
    for ext in ("model", "skinned_model"):
        d = f"models/{model}.{ext}"
        if arc.under(d + "/render/"):
            return d
    return None


def is_flora(model):
    return model.startswith(("flora/", "flora2/", "vegetation/"))


def sun_direction(env):
    """environment (sun_elevation, sun_azimuth in degrees) -> the direction the light goes (unit, y < 0)"""
    el = np.radians(float((env or {}).get("sun_elevation", 45.0) or 45.0))
    az = np.radians(float((env or {}).get("sun_azimuth", 225.0) or 225.0))
    to_sun = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    return -to_sun / np.linalg.norm(to_sun)


def lamps_of(objects):
    """client_objects "light" -> [{"name", "pos", "color", "brightness", "range", "spot", "rot"}]"""
    out = []
    for o in objects:
        if o.get("game_object_type") != "light" or o.get("is_enabled") == 0:
            continue
        pos = o.get("position")
        if not isinstance(pos, list) or len(pos) < 3:
            continue
        col = o.get("color") if isinstance(o.get("color"), list) else [1.0, 1.0, 1.0]
        out.append({"name": str(o.get("name") or "light"), "pos": [float(x) for x in pos[:3]],
                    "color": tuple(float(c) for c in col[:3]),
                    "brightness": float(o.get("intensity", 1.0) or 1.0),
                    "range": float(o.get("range", 8.0) or 8.0), "anim": "",
                    "spot": int(o.get("light_type", 0) or 0) == 1,
                    "cone": float(o.get("spot_penumbra_angle", 1.0) or 1.0),
                    "rot": [float(x) for x in (o.get("rotation") or [0, 0, 0])[:3]]})
    return out


def seeds_of(objects):
    out = []
    for o in objects:
        if o.get("game_object_type") in SEED_TYPES and isinstance(o.get("position"), list):
            out.append([float(x) for x in o["position"][:3]])
    return out


def convert(arc, project, name, out_raw, out_gamedata, game_read, progress=None, target="soc"):
    """arc: vostok.VostokArchive; project "projects/<level>/<mode>"; name: the X-Ray level's name; out_raw /
    out_gamedata: rawdata and gamedata to write into; game_read(path in the target's gamedata) -> bytes.
    -> report"""
    def step(i, n, what):
        if progress:
            progress(i, n, what)
    step(0, 5, "level")
    lv = V.level(arc, project)
    lib = sdk.read_xrlc_shaders(game_read("shaders_xrlc.xr") or b"")
    if not lib:
        raise VostokSceneError("the target game has no shaders_xrlc.xr")
    _gm = game_read("gamemtl.xr") or b""
    _gmf = sdk.read_gamemtl_flags(_gm)
    mtl_names = [n for i, n in sdk.read_gamemtl(_gm).items() if not _gmf.get(i, 0) & sdk.GM_DYNAMIC]
    tex = _Textures(arc, out_gamedata)
    obj_dir = os.path.join(out_raw, "objects", "levels", name)
    os.makedirs(os.path.join(obj_dir, "mu"), exist_ok=True)
    ref_prefix = f"levels\\{name}\\"
    report = {"visuals": len(lv["visuals"]), "static_objects": 0, "static_tris": 0, "mu_models": 0, "mu_placed": 0,
              "models_missing": []}
    count = {}
    for v in lv["visuals"]:
        count[v["model"]] = count.get(v["model"], 0) + 1

    # ---- the models, each written once: [(object name, kind)] kind = "mu" | "static"
    step(1, 5, "models")
    written, scene, sector_items = {}, [], []

    def surface(m, kind, flora):
        if m.get("water"):                 # vertex lit, no collision (one wades), the game's water material
            eng, wtex = m["water"]
            return {"shader": eng, "texture": wtex, "xrlc": _pick_xrlc(lib, False, True, True),
                    "gamemtl": material_of("water", mtl_names), "two_sided": False}
        alpha = bool(m["alpha_test"])
        coll = not (flora and alpha)
        if kind == "mu":
            eng = LEAF if flora and alpha else MU_DEFAULT
            xr = _pick_xrlc(lib, coll, True, True, eng)
        elif alpha:
            eng, xr = "def_shaders\\def_aref", _pick_xrlc(lib, coll, False, True)
        else:
            eng, xr = "default", _pick_xrlc(lib, True, False, True)
        tex.use(m["texture"], alpha)
        return {"shader": eng, "texture": tex_name(m["texture"]), "xrlc": xr,
                "gamemtl": material_of(m["material"] + " " + m["texture"], mtl_names), "two_sided": alpha}

    def write(model, parts, static):
        """-> [(object name, is MU)]"""
        flora = is_flora(model)
        stem = re.sub(r"[^0-9A-Za-z_]+", "_", model).strip("_")
        groups = {}                       # kind -> (surfaces, meshes, index)
        for k, m in enumerate(parts):
            if static or m.get("water"):
                kind = "static"
            elif m["alpha_test"] and not flora:
                kind = "static"           # a grate, a fence of a prop: def_aref beside the MU part
            else:
                kind = "mu"
            surfs, meshes, sidx = groups.setdefault(kind, ([], [], {}))
            s = surface(m, kind, flora)
            key = (s["shader"], s["texture"], s["gamemtl"], s["xrlc"])
            if key not in sidx:
                sidx[key] = len(surfs)
                surfs.append(dict(s, name=f"{(s['texture'].rsplit(chr(92), 1)[-1]) or 'surface'}_{len(surfs)}"))
            meshes.append({"name": "sector_0" if kind == "static" else f"mesh_{k}", "pos": m["pos"], "nor": None,
                           "uv": m["uv"], "faces": m["idx"], "surface": np.full(len(m["idx"]), sidx[key])})
        out = []
        for kind, (surfs, meshes, _s) in groups.items():
            if kind == "mu":
                on = f"{name}_mu_{stem}"
                path = os.path.join(obj_dir, "mu", on + ".object")
                data = sdk.write_object(meshes, surfs, flags=sdk.EO_MULTIPLE_USAGE)
            else:
                on = f"{name}_st_{stem}"
                path = os.path.join(obj_dir, on + ".object")
                # one mesh per object: sector.part names it (static meshes go to the sector by name)
                P, UV, F, S, base = [], [], [], [], 0
                for me in meshes:
                    P.append(me["pos"])
                    UV.append(me["uv"])
                    F.append(np.asarray(me["faces"]) + base)
                    S.append(me["surface"])
                    base += len(me["pos"])
                data = sdk.write_object([{"name": "sector_0", "pos": np.concatenate(P), "nor": None,
                                          "uv": np.concatenate(UV), "faces": np.concatenate(F),
                                          "surface": np.concatenate(S)}], surfs)
                report["static_tris"] += int(sum(len(f) for f in F)) * count.get(model, 1)
            with open(path, "wb") as f:
                f.write(data)
            out.append((on, kind == "mu"))
        return out

    n = len(lv["visuals"])
    for i, v in enumerate(lv["visuals"]):
        if i % 50 == 0:
            step(1 + i / max(n, 1), 5, "models")
        model = v["model"]
        if model not in written:
            d = model_dir(arc, model) if not model.startswith(SKIP_MODELS) else None
            parts = level_parts(V.read_model(arc, d)) if d else None
            if not parts:
                written[model] = None
                if not model.startswith(SKIP_MODELS):
                    report["models_missing"].append(model)
                continue
            P = np.concatenate([p["pos"] for p in parts])
            diag = float(np.linalg.norm(P.max(0) - P.min(0))) if len(P) else 0.0
            static = "/terrain/" in model or (diag >= STATIC_BIG and count[model] <= STATIC_MAX and not is_flora(model))
            written[model] = write(model, parts, static)
            report["mu_models"] += any(mu for _o, mu in written[model])
        if not written[model]:
            continue
        W = V.placement(v["pos"], v["rot"], v["scale"])
        for on, mu in written[model]:
            oname = f"{on}_{i}"
            scene.append((oname, ref_prefix + ("mu\\" if mu else "") + on, W))
            if mu:
                report["mu_placed"] += 1
            else:
                sector_items.append((oname, "sector_0"))
                report["static_objects"] += 1

    # ---- the scene parts
    step(3, 5, "scene")
    from ...core import decompile_parts as dp
    from ...core.xform import decompose
    g = sdk.guid()
    lvl_dir = os.path.join(out_raw, "levels", name)
    os.makedirs(lvl_dir, exist_ok=True)
    env = next((o for o in lv["objects"] if o.get("game_object_type") == "environment"), {})
    sd = sun_direction(env)
    lvl = sdk.level_ltx(name, g)
    lvl.w("build_params", "xrlc", "soc" if target == "soc" else "cs")
    lvl.w("build_params", "sun_dir", ",".join(f"{x:.4f}" for x in sd))
    with open(os.path.join(out_raw, "levels", name + ".level"), "wb") as f:
        f.write(lvl.bytes())
    part = sdk.part_ltx(g)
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
    S = sdk.part_ltx(g)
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
    lamps = lamps_of(lv["objects"])
    Lt = sdk.part_ltx(g)
    for k, lp in enumerate(lamps):
        # the build bakes them (static) and the game's R1 lights objects with them (dynamic)
        dp.light_object(Lt, f"object_{k}", lp["name"], lp["pos"], (0.0, 0.0, 0.0), dp.D3D_POINT, lp["color"],
                        lp["brightness"], lp["range"], (1.0, 0.0, 0.0), 0.0, 0,
                        dp.FL_AFFECT_STATIC | dp.FL_AFFECT_DYNAMIC)
    Lt.w("main", "objects_count", len(lamps))
    Lt.w("main", "version", 0)
    Lt.w("main", "flags", 0)
    for fn, L in (("scene_object.part", part), ("sector.part", S), ("light.part", Lt)):
        with open(os.path.join(lvl_dir, fn), "wb") as f:
            f.write(L.bytes())
    seeds = seeds_of(lv["objects"])
    report.update(lamps=len(lamps), seeds=seeds, start=seeds[0] if seeds else None, sun_dir=[float(x) for x in sd],
                  lamp_points=[{k_: lp[k_] for k_ in ("pos", "color", "brightness", "range", "anim")} for lp in lamps])
    with open(os.path.join(lvl_dir, POINTS_FILE), "w") as f:
        json.dump({"start": report["start"], "seeds": seeds, "lamps": report["lamp_points"]}, f)
    gdata, ginfo = grass_details(arc, project, lv["objects"], tex)
    dpath = os.path.join(lvl_dir, DETAIL_FILE)
    if gdata:
        with open(dpath, "wb") as f:
            f.write(gdata)
    elif os.path.isfile(dpath):
        os.remove(dpath)
    report["grass"] = ginfo
    step(4, 5, "textures")
    tex.write()
    report.update(scene_objects=len(scene), textures=sum(tex.done.values()), textures_missing=sorted(tex.missing)[:20],
                  models_missing=report["models_missing"][:20])
    step(5, 5, "done")
    return report


def to_game(arc, project, name, game_folder, target=None, release=False, progress=None):
    """A Survarium map all the way into the game (scripts, tests): the default outdoor weather -> report"""
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(arc, project, name, out_raw, out_gamedata, game_read, prog, tgt)
    return transfer.to_game(name, game_folder, conv, target, release, progress, indoor=False)


def to_sdk(arc, project, name, game_folder, target=None, progress=None, source=None):
    """A Survarium map -> an SDK scene of a S.T.A.L.K.E.R. game (core.transfer.to_sdk) -> report"""
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(arc, project, name, out_raw, out_gamedata, game_read, prog, tgt)
    return transfer.to_sdk(name, game_folder, conv, target, progress, indoor=False, source=source)


def _normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def view_level(arc, project, progress=None):
    """A Survarium map for the viewer: every placed model in world space, merged by texture (meshes as
    core.level.parse gives them, no baked light: half the sky). -> (r, the camera's start or None)"""
    lv = V.level(arc, project)
    cache, groups, missing = {}, {}, set()
    n = len(lv["visuals"])
    for i, v in enumerate(lv["visuals"]):
        if progress and i % 50 == 0:
            progress(i, n)
        m = v["model"]
        if m not in cache:
            d = model_dir(arc, m) if not m.startswith(SKIP_MODELS) else None
            parts = level_parts(V.read_model(arc, d)) if d else None
            parts = [p for p in parts or [] if not p.get("water")]
            cache[m] = [dict(p, nor=_normals(p["pos"], p["idx"])) for p in parts] if parts else None
            if not parts:
                missing.add(m)
        if not cache[m]:
            continue
        W = V.placement(v["pos"], v["rot"], v["scale"])
        R, t = W[:3, :3], W[3, :3]
        Rn = np.linalg.inv(R).T
        for p in cache[m]:
            key = (tex_name(p["texture"]), "def_shaders\\def_aref" if p["alpha_test"] else "default")
            g = groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0})
            g["pos"].append((p["pos"] @ R + t).astype(np.float32))
            nn = p["nor"] @ Rn
            g["nor"].append((nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)).astype(np.float32))
            g["uv"].append(p["uv"].astype(np.float32))
            g["idx"].append(p["idx"].astype(np.uint32) + g["n"])
            g["n"] += len(p["pos"])
    meshes = []
    for (texture, shader), g in groups.items():
        k = g["n"]
        idx = np.concatenate(g["idx"])
        light = np.zeros((k, 4), np.uint8)
        light[:, 3] = 160
        meshes.append({"pos": np.concatenate(g["pos"]), "nor": np.concatenate(g["nor"]), "uv": np.concatenate(g["uv"]),
                       "uv2": np.zeros((k, 2), np.float32), "light": light, "sun": np.zeros(k, np.uint8), "lmap": "",
                       "idx": idx, "texture": texture, "shader": shader, "material": "",
                       "inst": np.full(len(idx), -1, np.int32)})
    seeds = seeds_of(lv["objects"])
    start = (seeds[0], [0.0, 0.0, 1.0]) if seeds else None
    r = {"version": 0, "meshes": meshes, "instances": [], "sun": None, "visuals": n, "shown": n - sum(
        1 for v in lv["visuals"] if not cache.get(v["model"])), "skipped": len(missing), "vostok": project,
         "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes),
         "models": sum(1 for x in cache.values() if x), "missing": sorted(missing)}
    return r, start


# ---------------------------------------------------------------- grass: the map's vegetation layers -> level.details
DETAIL_FILE = "level.details"          # rawdata/levels/<name>/: made here, sdk_to_game puts it into the game
GRASS_LOD = 1                          # Survarium's LOD1 of a grass clump (the game uses LOD0 up close: ~1.5x the tris)
CANDIDATES = (2.0 / 0.3) ** 2          # the engine's points in a 2 x 2 m slot (DENSITY 0.3)
DETAIL_SHADER = "details\\blend"


def parse_veg(u):
    """.veg: chunks [u32 type, u32 size]: 88 = positions f32 x3 (on the ground, level space) -> (n, 3)"""
    p = 0
    while p + 8 <= len(u):
        t, s = struct.unpack_from("<II", u, p)
        if t == 88:
            return np.frombuffer(u, "<f4", s // 12 * 3, p + 8).reshape(-1, 3).astype(np.float64)
        p += 8 + s
    return np.zeros((0, 3))


def veg_layers(objects):
    """[{"name", "file", "models": [(model, probability, scale)], "rscale"}] of the enabled vegetation objects"""
    out = []
    for o in objects:
        if o.get("game_object_type") != "vegetation" or o.get("is_enabled") == 0:
            continue
        for L in V.items(o.get("layers")):
            if not isinstance(L, dict) or not L.get("filename") or L.get("visible", 1) == 0:
                continue
            ms = [(str(d.get("name")).replace("\\", "/").lower(), max(0.0, float(d.get("probability", 1) or 0)),
                   float(d.get("scale", 1) or 1)) for d in V.items(L.get("model_def")) if isinstance(d, dict) and d.get("name")]
            if ms:
                out.append({"name": L.get("name") or L["filename"], "file": L["filename"].replace("\\", "/").lower(),
                            "models": ms, "rscale": float(L.get("random_scale", 0) or 0)})
    return out


def _dm(shader, texture, smin, smax, P, UV, F):
    b = shader.encode("cp1251") + b"\0" + texture.encode("cp1251") + b"\0"
    b += struct.pack("<IffII", 0, float(smin), float(smax), len(P), F.size)
    v = np.zeros((len(P), 5), np.float32)
    v[:, :3], v[:, 3:] = P, UV
    return b + v.tobytes() + F.reshape(-1).astype("<u2").tobytes()


def _chunk(cid, data):
    return struct.pack("<II", cid, len(data)) + data


def grass_details(arc, project, objects, tex):
    """The map's grass layers as level.details (version 3): each grass model a detail model (Survarium's LOD1,
    one texture), each 2 x 2 m slot the 4 models with the most instances there. A Survarium clump is a patch up to
    2 m wide where the engine plants a model at many points of a slot: big clumps are scaled down (0.6) and the
    density is the clumps' cover. -> (bytes or None, report)"""
    level_dir = "/".join(project.split("/")[:2])
    rng = np.random.default_rng(0x5EED)
    per_model, info = {}, {"layers": 0, "instances": 0}
    for L in veg_layers(objects):
        u = arc.read(f"{level_dir}/{L['file']}")
        if not u:
            continue
        P = parse_veg(u)
        if not len(P):
            continue
        info["layers"] += 1
        info["instances"] += len(P)
        pr = np.array([m[1] for m in L["models"]], np.float64)
        pick = rng.choice(len(pr), len(P), p=pr / pr.sum()) if len(pr) > 1 and pr.sum() > 0 else \
            rng.integers(0, len(pr), len(P))
        for k, (model, _p, sc) in enumerate(L["models"]):
            sel = P[pick == k]
            if len(sel):
                e = per_model.setdefault(model, {"pos": [], "scale": [], "rscale": 0.0})
                e["pos"].append(sel)
                e["scale"].append(sc)
                e["rscale"] = max(e["rscale"], L["rscale"])
    if not per_model:
        return None, info
    models = []
    for model, e in sorted(per_model.items(), key=lambda kv: -sum(len(x) for x in kv[1]["pos"]))[:63]:
        d = model_dir(arc, model)
        parts = [p for p in (V.read_model(arc, d, GRASS_LOD) or []) if p["texture"]] if d else []
        if not parts:
            continue
        t0 = parts[0]["texture"]
        parts = [p for p in parts if p["texture"] == t0]
        Ps, UVs, Fs, base = [], [], [], 0
        for p in parts:
            Ps.append(p["pos"])
            UVs.append(p["uv"])
            Fs.append(p["idx"] + base)
            base += len(p["pos"])
        Pm = np.concatenate(Ps)
        if len(Pm) > 65535:
            continue
        foot = float(np.linalg.norm((Pm.max(0) - Pm.min(0))[[0, 2]]))
        shrink = 0.6 if foot > 1.5 else 1.0
        sc = float(np.mean(e["scale"])) * shrink
        tex.use(t0, True)
        models.append({"model": model, "pos": np.concatenate(e["pos"]), "shrink": shrink,
                       "dm": _dm(DETAIL_SHADER, tex_name(t0), sc * (1 - e["rscale"]), sc * (1 + e["rscale"]),
                                 Pm.astype(np.float32), np.concatenate(UVs).astype(np.float32),
                                 np.concatenate(Fs))})
    if not models:
        return None, info
    allP = np.concatenate([m["pos"] for m in models])
    lo = np.floor(allP[:, [0, 2]].min(0) / 2.0).astype(int) - 1
    hi = np.floor(allP[:, [0, 2]].max(0) / 2.0).astype(int) + 2
    sx, sz = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    ox, oz = int(-lo[0]), int(-lo[1])
    n = sx * sz
    count = np.zeros((len(models), n), np.int32)
    ylo = np.full(n, np.inf)
    yhi = np.full(n, -np.inf)
    for k, m in enumerate(models):
        ix = np.floor(m["pos"][:, 0] / 2.0).astype(int) + ox
        iz = np.floor(m["pos"][:, 2] / 2.0).astype(int) + oz
        s = iz * sx + ix
        np.add.at(count[k], s, 1)
        np.minimum.at(ylo, s, m["pos"][:, 1])
        np.maximum.at(yhi, s, m["pos"][:, 1])
    shrink = np.array([m["shrink"] for m in models])
    slots = np.zeros((n, 4), np.uint32)
    pal = np.zeros((n, 4), np.uint32)
    has = np.isfinite(ylo)
    base = np.clip(np.floor((np.where(has, ylo, 0) - 0.5 + 200) / 0.2), 0, 4095).astype(np.uint32)
    hgt = np.clip(np.ceil((np.where(has, yhi, 0) + 0.5 - (base * 0.2 - 200)) / 0.1), 0, 255).astype(np.uint32)
    order = np.argsort(-count, axis=0)[:4]                 # (4, n): the most planted models of each slot
    ids = np.full((n, 4), 63, np.uint32)
    for j in range(4):
        k = order[j]
        c = count[k, np.arange(n)]
        ok = c > 0
        ids[ok, j] = k[ok]
        nib = np.clip(np.ceil(c / (CANDIDATES / 16.0 * shrink[k] ** 2) * 1.0), 0, 15).astype(np.uint32)
        nib[~ok] = 0
        pal[:, j] = nib * 0x1111                           # the same density at the 4 corners
    slots[:, 0] = base | (hgt << 12) | (ids[:, 0] << 20) | (ids[:, 1] << 26)
    slots[:, 1] = ids[:, 2] | (ids[:, 3] << 6) | (7 << 12) | (8 << 16)      # c_dir 7, c_hemi 8 (SoC's usual)
    slots[:, 2] = pal[:, 0] | (pal[:, 1] << 16)
    slots[:, 3] = pal[:, 2] | (pal[:, 3] << 16)
    slots[~has, 0] = (slots[~has, 0] & 0xFFFFF) | (63 << 20) | (63 << 26)
    slots[~has, 1] = (63 | (63 << 6) | (7 << 12) | (8 << 16))
    slots[~has, 2:] = 0
    head = struct.pack("<2I2i2I", 3, len(models), ox, oz, sx, sz)
    dms = b"".join(_chunk(k, m["dm"]) for k, m in enumerate(models))
    data = _chunk(0, head) + _chunk(1, dms) + _chunk(2, slots.astype("<u4").tobytes())
    info.update(models=len(models), slots=int(has.sum()), grid=f"{sx}x{sz}")
    return data, info
