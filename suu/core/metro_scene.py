"""Metro (4A) level -> X-Ray SDK scene, the way our decompiler writes one (core/decompile.py), so that our xrLC builds
it into a level of SoC / CS / CoP:

* rawdata/levels/<name>.level, <name>/scene_object.part, sector.part (one sector), light.part (empty)
* rawdata/objects/levels/<name>/<name>_<texture>_NNN.object - the level's static geometry, split into objects
* rawdata/objects/levels/<name>/mu/<model>.object - every static prop of level.bin once (multiple usage), placed
  as many times as the level has it
* gamedata/textures/metro/<path>.dds - the textures used, assembled from their 4A pieces

Shaders and game materials are taken from the target game's libraries: Metro's "geometry\\default" is X-Ray's
"default", "_aref" the alpha-tested one, wallmarks the blended decal; the material by its name ("materials\\concrete"
is there in every game) or by a word in it, else concrete. Metro's baked light (level.lmap_pc, brightness) comes
along as points (metro_light_points) for our xrLC to carry over (static_carry), like an original level's static light.
"""
import os
import re
import struct

import numpy as np

from . import foura_level, foura_model, foura_objects, foura_tex, sdk
from .decompile import _pick_xrlc, split_objects
from .xform import decompose

TEX_PREFIX = "metro\\"
MAX_TEXTURE = 2048        # the biggest texture side written for the game (Redux has 4096)
# Metro engine shader -> X-Ray engine shader (static geometry, lightmapped / props, vertex-lit)
# Metro's decals: geometry\\wallmark multiplies (x2: grey 128 changes nothing, no alpha - many are DXT1) - X-Ray's
# effects\\wallmarkmult is that blend (MUL_2X); geometry\\wallmark_blend is an alpha blend - effects\\wallmarkblend
STATIC_SHADERS = [(r"wallmark_blend", "effects\\wallmarkblend"), (r"aref|alpha|grate|fence", "def_shaders\\def_aref"),
                  (r"wallmark|decal", "effects\\wallmarkmult"),
                  (r"glass|water|trans", "def_shaders\\def_trans")]
# a prop placed many times (MU) becomes a tree visual (MT_TREE): only shaders whose blender has the tree element draw
# it in R2 - the games' own MU props use def_shaders\\def_objects_lod (SoC's shaders.xr has no other tree shader
# but the waving flora\\leaf_wave / trunk_wave). def_vertex / def_aref_v on a tree visual are not drawn at all: the
# props were invisible, their collision there. Alpha-tested props keep the alpha of their textures.
MU_SHADERS = [(r"aref|alpha|grate|fence|hair|leaf", "def_shaders\\def_objects_lod")]
MU_DEFAULT = "def_shaders\\def_objects_lod"
MATERIAL_WORDS = [("concrete", "concrete"), ("stone", "concrete"), ("stucco", "concrete"), ("brick", "bricks"),
                  ("tile", "tile"), ("metal", "metal"), ("iron", "metal"), ("tin", "tin"), ("wood", "wood"),
                  ("earth", "earth"), ("dirt", "earth"), ("ground", "earth"), ("snow", "earth"), ("sand", "sand"),
                  ("grass", "grass"), ("water", "water"), ("glass", "glass"), ("cloth", "cloth"), ("flesh", "flesh"),
                  ("plastic", "plastic"), ("rubber", "rubber"), ("asphalt", "asphalt"), ("gravel", "gravel"),
                  ("furniture", "wood"), ("board", "wooden_board"), ("barrel", "metal"), ("trash", "metal"),
                  ("box", "wood"), ("car", "metal"), ("bottle", "glass"), ("wheel", "metal"), ("pipe", "metal_pipe"),
                  ("can", "tin")]
# the game's stalker models whose skeleton, physics and animations the Metro people take (the first one found)
TEMPLATE_STALKERS = ("actors\\neytral\\stalker_neytral_balon_1", "actors\\neytral\\stalker_neytral_1",
                     "actors\\neytral\\stalker_neytral_2", "actors\\stalker_neutral\\stalker_neutral_1",
                     "actors\\stalker_neutral\\stalker_neutral_2", "actors\\stalker_neutral\\stalker_neutral_3")
# entities that stand on the ground where people walk: the AI grid grows from them
SEED_CLASSES = {"PLAYER", "PATROL_POINT", "O_AIPOINT", "AMMO", "MEDKIT", "FILTER", "WOMAN", "KID", "RAT", "GASMASK",
                "CHARGER", "NPC", "MONSTER", "HUMAN"}
STATIC_CLASSES = {"STATICPROP", "STATICPROP_BREAKABLE", "O_ENTITY", "O_BRKBL", "BREAKABLE_ADVANCED", "O_PHYSICS",
                  "SIMPLE", "o_hlamp", "LADDER", "TORCH"}


POINTS_FILE = "metro_points.json"     # rawdata/levels/<name>/: the start and the AI seeds


class MetroSceneError(ValueError):
    pass


def _engine(shader, table):
    for rx, name in table:
        if re.search(rx, shader or "", re.I):
            return name
    return None


def material_of(metro_mtl, names):
    """Metro "materials\\concrete" -> a game material name of the target game"""
    low = {n.lower(): n for n in names}
    m = (metro_mtl or "").lower().replace("/", "\\")
    if m in low:
        return low[m]
    for word, x in MATERIAL_WORDS:
        if word in m and "materials\\" + x in low:
            return low["materials\\" + x]
    return low.get("materials\\concrete") or low.get("default") or (names[0] if names else "default")


def tex_name(metro_tex):
    t = (metro_tex or "").replace("/", "\\").lower()
    return TEX_PREFIX + t if t else ""


class _Textures:
    """the textures the scene uses, assembled into DDS files under gamedata/textures/metro/. Metro keeps gloss in
    the alpha of opaque textures; xrLC (and the game's shadows) take alpha as see-through, so a texture no alpha-tested
    or blended surface uses gets its alpha made opaque."""

    def __init__(self, read, out_gamedata):
        self.read, self.out, self.uses, self.done, self.missing = read, out_gamedata, {}, {}, set()

    def use(self, metro_tex, alpha=False):
        t = (metro_tex or "").replace("\\", "/").lower()
        if t:
            self.uses[t] = self.uses.get(t, False) or bool(alpha)

    def write(self):
        from . import dds as dds_mod
        aliases = foura_tex.texture_aliases(self.read("scripts/texture_aliases.bin"))
        for t, alpha in sorted(self.uses.items()):
            data = None
            for name in (t, aliases.get(t)):          # Redux: an old name of a texture merged into another
                if not name:
                    continue
                try:
                    data = foura_tex.texture_dds(self.read, "textures/" + name, MAX_TEXTURE)
                except ValueError:
                    data = None
                if data is not None:
                    break
            self.done[t] = data is not None
            if data is None:                           # the game stops on a texture it cannot find: a grey one
                self.missing.add(t)
                data, alpha = foura_tex.placeholder_dds(), True
            if not alpha:
                inf = dds_mod.info(data)
                if "DXT5" in str(inf.get("format", "")).upper():
                    b = bytearray(data)
                    blk = np.frombuffer(b, np.uint8, offset=inf["offset"])
                    n = len(blk) // 16
                    blk = blk[:n * 16].reshape(n, 16)
                    blk[:, 0:2] = 255                     # alpha endpoints 255, every index 0: opaque
                    blk[:, 2:8] = 0
                    data = bytes(b)
            p = os.path.join(self.out, "textures", "metro", *t.split("/")) + ".dds"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)


def convert(read, level_dir, name, out_raw, out_gamedata, game_read, progress=None, target="soc", read_original=None):
    """read(path under content/) -> bytes or None; level_dir "maps/<level>" (Redux: "maps/2033/<level>");
    name: the X-Ray level's name; out_raw / out_gamedata: rawdata and gamedata folders to write into;
    game_read(path in the target game's gamedata) -> bytes (shaders_xrlc.xr, gamemtl.xr); target: "soc", "cs" or
    "cop" (which xrLC's light the build makes); read_original(path) -> the release file a patch replaced (Metro
    2033's level.bin with field names: the lamps' colour and range). -> report dict"""
    def step(i, n, what):
        if progress:
            progress(i, n, what)
    lv, geom = read(level_dir + "/level"), read(level_dir + "/level.geom_pc")
    if lv is None or geom is None:
        raise MetroSceneError(f"{level_dir}: level / level.geom_pc not found")
    step(0, 5, "geometry")
    r = foura_level.parse(lv, geom)
    lib = sdk.read_xrlc_shaders(game_read("shaders_xrlc.xr") or b"")
    _gm = game_read("gamemtl.xr") or b""
    _gmf = sdk.read_gamemtl_flags(_gm)
    # static materials only: a dynamic one (objects\*, creatures\*) is not allowed in level.cform
    mtl_names = [n for i, n in sdk.read_gamemtl(_gm).items() if not _gmf.get(i, 0) & sdk.GM_DYNAMIC]
    if not lib:
        raise MetroSceneError("the target game has no shaders_xrlc.xr")
    tex = _Textures(read, out_gamedata)
    obj_dir = os.path.join(out_raw, "objects", "levels", name)
    os.makedirs(os.path.join(obj_dir, "mu"), exist_ok=True)
    ref_prefix = f"levels\\{name}\\"
    report = {"static_objects": 0, "static_tris": 0, "mu_models": 0, "mu_placed": 0, "skipped_classes": {}}
    scene, sector_items = [], []

    # ---- static geometry: welded pieces as the scene's objects (decompile.split_objects)
    surf_of, gsurf = {}, []
    P, N, UV, F, TS = [], [], [], [], []
    base = 0
    for m in r["meshes"]:
        eng = _engine(m["shader"], STATIC_SHADERS) or "default"
        key = (eng, m["texture"].lower(), m.get("material", ""))
        if key not in surf_of:
            surf_of[key] = len(gsurf)
            gsurf.append({"shader": eng, "texture": tex_name(m["texture"]),
                          "xrlc": _pick_xrlc(lib, "wallmark" not in eng, eng != "default" and "aref" not in eng),
                          "gamemtl": material_of(m.get("material", ""), mtl_names), "two_sided": False})
            tex.use(m["texture"], eng != "default")
        P.append(m["pos"])
        N.append(m["nor"])
        UV.append(m["uv"])
        F.append(np.asarray(m["idx"], np.int64) + base)
        TS.append(np.full(len(m["idx"]), surf_of[key], np.int32))
        base += len(m["pos"])
    step(1, 5, "objects")
    if P:
        P, N, UV, F, TS = np.concatenate(P), np.concatenate(N), np.concatenate(UV), np.concatenate(F), np.concatenate(TS)
        obj_of = split_objects(P, F)
        order = np.argsort(obj_of, kind="stable")
        bounds = np.searchsorted(obj_of[order], np.arange(int(obj_of.max()) + 2))
        used = {}
        for oi in range(len(bounds) - 1):
            tsel = order[bounds[oi]:bounds[oi + 1]]
            if not len(tsel):
                continue
            vi, inv = np.unique(F[tsel].reshape(-1), return_inverse=True)
            pos = P[vi]
            lo, hi = pos.min(0), pos.max(0)
            origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], np.float32)
            us, sinv = np.unique(TS[tsel], return_inverse=True)
            t0 = gsurf[int(us[np.bincount(sinv).argmax()])]["texture"]
            stem = re.sub(r"[^0-9A-Za-z_]+", "_", t0.rsplit("\\", 1)[-1] or "object").strip("_") or "object"
            used[stem] = used.get(stem, 0) + 1
            oname = f"{name}_{stem}_{used[stem]:03d}"
            surfaces = [dict(gsurf[int(k)], name=f"{gsurf[int(k)]['texture'].rsplit(chr(92), 1)[-1] or 'surface'}_{n}")
                        for n, k in enumerate(us)]
            mesh = {"name": "sector_0", "pos": pos - origin, "nor": N[vi], "uv": UV[vi], "faces": inv.reshape(-1, 3),
                    "surface": sinv}
            with open(os.path.join(obj_dir, oname + ".object"), "wb") as f:
                f.write(sdk.write_object([mesh], surfaces))
            M = np.eye(4)
            M[3, :3] = origin
            scene.append((oname, ref_prefix + oname, M))
            sector_items.append((oname, "sector_0"))
            report["static_objects"] += 1
            report["static_tris"] += len(tsel)

    # ---- props of level.bin: every static model once (multiple usage), placed by the level's poses
    step(2, 5, "props")
    lb = read(level_dir + "/level.bin")
    lamps, ents = [], []
    if lb is not None:
        cache = {}

        def mread(rel):
            return read("meshes/" + rel)

        def model_of(f):
            if f not in cache:
                u = mread(f + ".model")
                try:
                    cache[f] = foura_model.read_model(u, mread, f) if u else None
                except Exception:  # noqa: BLE001 - an unreadable model is left out
                    cache[f] = None
            return cache[f]
        _note, ents = foura_objects.entities(lb)
        report["start"], report["seeds"] = ground_points(ents)
        placed = foura_objects.place(ents, model_of, foura_objects.attach_matrix)
        named = ents if _note == "debug names" else None
        if named is None and read_original is not None:
            ob = read_original(level_dir + "/level.bin")
            if ob is not None:
                try:
                    n2, e2 = foura_objects.entities(ob)
                    named = e2 if n2 == "debug names" else None
                except (ValueError, struct.error):
                    named = None
        lamps = lamps_of(placed, model_of, named, ents)
        # pickups (ammo, medkits, filters, weapons): their models as rigid OGF for the game's items
        from . import metro_spawn, ogf_write
        report["pickups"] = metro_spawn.pickups(placed)
        report["pickup_visuals"] = {}
        for _cls, _eid, _pos, f, preset in report["pickups"]:
            key = f + ("@" + preset if preset else "")
            if key in report["pickup_visuals"] or _cls.startswith("WEAPON") or _cls in metro_spawn.MONSTERS:
                continue
            d = model_of(f)
            if not d or not d["parts"]:
                continue
            pre = next((p for p in d.get("presets") or [] if p["name"].lower() == preset), None) if preset else None
            ms = foura_model.viewer_meshes(foura_model.apply_preset(d["parts"], pre))
            parts = []
            for m in ms:
                tex.use(m["texture"], bool(_engine(m["shader"], MU_SHADERS)))
                parts.append({"pos": m["pos"], "nor": m["nor"], "uv": m["uv"], "idx": m["idx"],
                              "texture": tex_name(m["texture"]), "shader": "models\\model"})
            try:
                data = ogf_write.write_rigid(parts, "objects\\small_box", 1.0, "wpn_body")
            except ValueError:
                continue
            rel = "metro/" + key.replace("@", "_")
            pth = os.path.join(out_gamedata, "meshes", *rel.split("/")) + ".ogf"
            os.makedirs(os.path.dirname(pth), exist_ok=True)
            with open(pth, "wb") as fo_:
                fo_.write(data)
            report["pickup_visuals"][f] = rel.replace("/", "\\")
        # the people: Metro models on the game's stalker skeleton
        from . import human_ogf, metro_npc
        report["people"] = metro_npc.people(placed, model_of)
        report["people_visuals"] = {}
        tpl = None
        for cand in TEMPLATE_STALKERS:
            data = game_read("meshes/" + cand.replace("\\", "/") + ".ogf")
            if data:
                try:
                    tpl = human_ogf.read_template(data)
                    break
                except (ValueError, struct.error):
                    tpl = None
        if tpl is not None and report["people"]:
            report["people_visuals"] = metro_npc.write_models(report["people"], model_of, tpl, tex, tex_name,
                                                              out_gamedata)
        report["people_note"] = f"{len(report['people'])} people" + ("" if tpl else ", no stalker model to copy")
        written = {}
        by_id = {e["id"]: e for e in ents}
        for e, W, f, preset in placed:
            if not (e["cls"] in STATIC_CLASSES or (e["cls"] in PROP_EFFECT_CLASSES and is_prop_visual(f))):
                report["skipped_classes"][e["cls"]] = report["skipped_classes"].get(e["cls"], 0) + 1
                continue
            d = model_of(f)
            if not d or not d["parts"]:
                continue
            if _on_creature(e, by_id, model_of):
                continue                      # a hat, a backpack of a person: it goes with them or not at all
            skinned = bool(d.get("bones")) and any("bones" in p for p in d["parts"])
            if skinned and (is_creature_visual(f) or _is_person(d)):
                continue                      # people and monsters are not props; doors, lockers, draisines are
            key = f + ("@" + preset if preset else "")
            if key not in written:
                pre = next((p for p in d.get("presets") or [] if p["name"].lower() == preset), None) if preset else None
                ms = foura_model.viewer_meshes(foura_model.apply_preset(d["parts"], pre))
                written[key] = _write_prop(ms, key, name, obj_dir, tex, lib, mtl_names) if ms else None
                if written[key]:
                    report["mu_models"] += 1
            if not written[key]:
                continue
            for oname, mu in written[key]:
                scene.append((f"{oname}_{e['id']}", ref_prefix + ("mu\\" if mu else "") + oname,
                              np.asarray(W, np.float64)))
            report["mu_placed"] += 1

    # ---- the scene
    step(3, 5, "scene")
    g = sdk.guid()
    lvl_dir = os.path.join(out_raw, "levels", name)
    os.makedirs(lvl_dir, exist_ok=True)
    lvl = sdk.level_ltx(name, g)
    lvl.w("build_params", "xrlc", "soc" if target == "soc" else "cs")
    with open(os.path.join(out_raw, "levels", name + ".level"), "wb") as f:
        f.write(lvl.bytes())
    # Metro's baked light, carried into ours by the build (xrlc.CARRY_FILE)
    step(4, 5, "light")
    pts = metro_light_points(r, read(level_dir + "/level.lmap_pc"))
    report["light_points"] = 0 if pts is None else len(pts[0])
    if pts is not None:
        import io
        from .xrlc import CARRY_FILE
        bio = io.BytesIO()
        np.savez(bio, pos=pts[0].astype(np.float32), nor=pts[1].astype(np.float32), rgb=pts[2].astype(np.float32),
                 hemi=pts[3].astype(np.float32))
        with open(os.path.join(lvl_dir, CARRY_FILE), "wb") as f:
            f.write(bio.getvalue())
    part = sdk.part_ltx(g)
    for k, (oname, ref, M) in enumerate(scene):
        pos, hpb, scale = decompose(M)
        sect = f"object_{k}"
        part.w(sect, "clsid", 2)
        part.w(sect, "co_flags", 0)
        part.w(sect, "name", oname)
        part.w(sect, "position", sdk.fvec(pos))
        part.w(sect, "rotation", sdk.fvec((hpb[1], hpb[0], hpb[2])))
        part.w(sect, "scale", sdk.fvec(scale))
        part.w(sect, "version", 0x12)
        part.w(sect, "reference_name", ref)
        part.w(sect, "flags", 0)
    part.w("main", "objects_count", len(scene))
    part.w("main", "version", 0)
    part.w("main", "flags", 0)
    from . import decompile_parts as dp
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
    Lt = sdk.part_ltx(g)
    for k, lp in enumerate(lamps):
        # run-time lamps only: their static light is in Metro's lightmap, which the build carries
        dp.light_object(Lt, f"object_{k}", lp["name"], lp["pos"], (0.0, 0.0, 0.0), dp.D3D_POINT, lp["color"],
                        lp["brightness"], lp["range"], (1.0, 0.0, 0.0), 0.0, 0, dp.FL_AFFECT_DYNAMIC)
        Lt.w(f"object_{k}", "suu_static", "off")
    report["lamps"] = len(lamps)
    report["lamp_points"] = [{"pos": [float(x) for x in lp["pos"]], "color": list(lp["color"]),
                              "brightness": lp["brightness"], "range": lp["range"], "anim": lp.get("anim", "")}
                             for lp in lamps]
    report["fires"] = fires_of(ents) if ents else []
    report["lamps_named"] = sum(1 for lp in lamps if lp["named"])
    Lt.w("main", "objects_count", len(lamps))
    Lt.w("main", "version", 0)
    Lt.w("main", "flags", 0)
    import json
    with open(os.path.join(lvl_dir, POINTS_FILE), "w") as f:
        json.dump({"start": report.get("start"), "seeds": report.get("seeds", []),
                   "pickups": report.get("pickups", []), "pickup_visuals": report.get("pickup_visuals", {}),
                   "people": report.get("people", []), "people_visuals": report.get("people_visuals", {}),
                   "lamps": report.get("lamp_points", []), "fires": report.get("fires", [])}, f)
    for fn, L in (("scene_object.part", part), ("sector.part", S), ("light.part", Lt)):
        with open(os.path.join(lvl_dir, fn), "wb") as f:
            f.write(L.bytes())
    tex.write()
    report.update(scene_objects=len(scene), textures=sum(tex.done.values()), textures_missing=sorted(tex.missing)[:20])
    step(5, 5, "done")
    return report


# Metro's baked light, scaled per level: its lightmap's ranges differ (2033 tops out near 64, Redux near 115), so the
# brightest 1 % of the level's points is put at CARRY_RGB (stored lamp light, R1 draws it) and at CARRY_HEMI (the
# hemi, LightPoint units). R2 does not draw a lightmap's lamp light at all - only hemi (x the weather's ambient), sun
# and run-time lamps - so underground, with no sky, a level had no light in R2 until Metro's light went into hemi.
# Now the lamps are the game's hanging lamps (metro_lamps) and the weather is the underground one, so hemi keeps
# only a dim trace of Metro's light between them (CARRY_HEMI), as SoC's underground levels have next to none.
CARRY_SCALE = 2.0     # kept for callers: the scale when the level gives no percentile
CARRY_RGB, CARRY_HEMI = 0.6, 0.35


DEFAULT_LAMP = {"color": (1.0, 0.85, 0.6), "brightness": 1.0, "range": 8.0}


def _field(f, name):
    return next((v for n, _t, v in f if n == name and v is not None), None)


# EFFECT / NPC_FX entities with a thing for a model (a draisine, a chair, a curtain) are props too
PROP_EFFECT_CLASSES = {"EFFECT", "NPC_FX"}
CREATURE_DIRS = ("\\human\\", "\\monsters\\", "\\act\\", "\\hud\\", "\\wpn\\")


def is_creature_visual(f):
    return any(d in "\\" + (f or "").lower().replace("/", "\\") + "\\" for d in CREATURE_DIRS)


def is_prop_visual(f):
    f = (f or "").lower().replace("/", "\\")
    return bool(f) and not is_creature_visual(f)


def _is_person(d):
    names = {b["name"].lower() for b in (d or {}).get("bones") or []}
    return "bip01_pelvis" in names or "bip01" in names


def _on_creature(e, by_id, model_of):
    """an entity hung on a person or a monster (through any number of parents)"""
    seen = set()
    p = e.get("parent", 0xFFFF)
    while p != 0xFFFF and p in by_id and p not in seen:
        seen.add(p)
        pe = by_id[p]
        v = pe.get("visual") or ""
        if is_creature_visual(v) or _is_person(model_of(v) if v else None):
            return True
        p = pe.get("parent", 0xFFFF)
    return False


# Metro shader -> how the surface goes to X-Ray when it is not plain opaque: (engine shader, collision, vertex lit,
# rendered). Such surfaces of a prop are not MU (a tree visual: def_objects_lod does not alpha-test or blend) but
# static geometry placed with the prop, as SoC levels keep their decals and grates.
SPECIAL_SURFACES = [(r"invisible", ("default", True, False, False)),
                    (r"wallmark_blend", ("effects\\wallmarkblend", False, True, True)),
                    (r"wallmark|decal", ("effects\\wallmarkmult", False, True, True)),
                    (r"blended|glass", ("def_shaders\\def_trans", True, True, True)),
                    (r"aref", ("def_shaders\\def_aref", True, False, True))]


def special_surface(shader):
    s = (shader or "").lower()
    for rx, spec in SPECIAL_SURFACES:
        if re.search(rx, s):
            return spec
    return None


def _write_prop(ms, key, name, obj_dir, tex, lib, mtl_names):
    """a Metro model -> [(object name, is MU)]: the plain surfaces as one MU object (mu/), the see-through, decal and
    invisible ones as one static object placed alongside"""
    stem = re.sub(r"[^0-9A-Za-z_]+", "_", key.replace("/", "_").replace("@", "_")).strip("_")
    groups = {True: ([], [], {}), False: ([], [], {})}
    for k, m in enumerate(ms):
        spec = special_surface(m["shader"])
        mu = spec is None
        surfaces, meshes, sidx = groups[mu]
        if mu:
            eng, xr = MU_DEFAULT, _pick_xrlc(lib, True, True)
        else:
            eng, coll, vert, rend = spec
            xr = _pick_xrlc(lib, coll, vert, rend)
        sk = (eng, m["texture"].lower(), m.get("material", ""))
        if sk not in sidx:
            sidx[sk] = len(surfaces)
            surfaces.append({"name": f"{(m['texture'].rsplit(chr(92), 1)[-1]) or 'surface'}_{len(surfaces)}",
                             "shader": eng, "texture": tex_name(m["texture"]), "xrlc": xr,
                             "gamemtl": material_of(m.get("material", ""), mtl_names), "two_sided": False})
            tex.use(m["texture"], not mu)
        meshes.append({"name": f"mesh_{k}", "pos": m["pos"], "nor": m["nor"], "uv": m["uv"],
                       "faces": m["idx"], "surface": np.full(len(m["idx"]), sidx[sk])})
    out = []
    for mu, (surfaces, meshes, _sidx) in groups.items():
        if not meshes:
            continue
        oname = f"{name}_mu_{stem}" if mu else f"{name}_ms_{stem}"
        path = os.path.join(obj_dir, "mu", oname + ".object") if mu else os.path.join(obj_dir, oname + ".object")
        with open(path, "wb") as fo:
            fo.write(sdk.write_object(meshes, surfaces, flags=sdk.EO_MULTIPLE_USAGE if mu else 0))
        out.append((oname, mu))
    return out


def lamps_of(placed, model_of, named=None, ents=()):
    """o_hlamp entities -> [{"name", "pos", "color", "brightness", "range", "anim", "named"}]. Colour, brightness,
    range and colour animation come from the entity's fields (2033 release level.bin; `named`: its entities, matched
    by place), or from the record of a level.bin without names (Redux: foura_objects.hlamp_raw), else a warm
    default. The light sits at the model's light bone (light_main_bone, else "lightbone"), else at the entity."""
    by_pos = {}
    for e in named or []:
        if e["cls"] == "o_hlamp" and e.get("pose"):
            by_pos[tuple(np.round(e["pose"][12:15], 2))] = e

    def light(e):
        ne = e if e.get("fields") else by_pos.get(tuple(np.round(e["pose"][12:15], 2))) if e.get("pose") else None
        fl = ne["fields"] if ne else []
        if fl:
            if _field(fl, "initial_state") == 0:
                return None, ne                            # switched off at the start
            col = _field(fl, "color")
            return {"color": tuple(float(c) for c in (col or DEFAULT_LAMP["color"])[:3]),
                    "brightness": float(_field(fl, "brightness") or DEFAULT_LAMP["brightness"]),
                    "range": float(_field(fl, "range") or DEFAULT_LAMP["range"]),
                    "anim": str(_field(fl, "color_animator") or ""),
                    "bone": _field(fl, "light_main_bone") or "", "named": True}, ne
        hr = foura_objects.hlamp_raw(e)
        if hr:
            return dict(hr, named=True), ne
        return dict(DEFAULT_LAMP, anim="", bone="", named=False), ne
    out = []
    for e, W, f, _preset in placed:
        if e["cls"] != "o_hlamp":
            continue
        lt, ne = light(e)
        if lt is None:
            continue
        bone = lt.pop("bone") or "lightbone"
        W = np.asarray(W, np.float64)
        pos = W[3, :3]
        d = model_of(f)
        B = foura_objects.attach_matrix(d, bone) if d else None
        if B is None and bone != "lightbone" and d:
            B = foura_objects.attach_matrix(d, "lightbone")
        if B is not None:
            pos = (np.asarray(B, np.float64) @ W)[3, :3]
        out.append(dict(lt, name=(ne or e).get("name") or f"lamp_{e['id']}", pos=pos))
    done = {id(e) for e, *_r in placed}
    for e in ents:                    # lamps with no model of their own (a light in a fixture of the level)
        if e["cls"] != "o_hlamp" or id(e) in done or not e.get("pose") or e.get("parent", 0xFFFF) != 0xFFFF:
            continue
        lt, ne = light(e)
        if lt is None:
            continue
        lt.pop("bone")
        out.append(dict(lt, name=(ne or e).get("name") or f"lamp_{e['id']}",
                        pos=np.asarray(e["pose"][12:15], np.float64)))
    return out


# Metro's campfires: effects whose particles are a fire on the ground (not a lamp's glow, a candle, a cigarette)
FIRE_PARTICLES = r"campfire\\(zazgig|campfire|small_koster|koster)|fireplace\\(fire|barrelfire)"


def fires_of(ents):
    """-> [[x, y, z]] of the level's campfires (root EFFECT / NPC_FX entities with a fire's particles)"""
    out = []
    for e in ents:
        if e["cls"] not in ("EFFECT", "NPC_FX", "PARTICLES") or not e.get("pose") or e.get("parent", 0xFFFF) != 0xFFFF:
            continue
        if any(re.search(FIRE_PARTICLES, t, re.I) for t in foura_objects.raw_strings(e)):
            out.append([float(v) for v in e["pose"][12:15]])
    return out


def ground_points(ents):
    """-> (the player's start or None, [points] the AI grid grows from) of level.bin entities"""
    start, seeds = None, []
    for e in ents:
        if not e.get("pose") or e.get("parent", 0xFFFF) != 0xFFFF:
            continue
        p = [float(v) for v in e["pose"][12:15]]
        if e["cls"] == "PLAYER" and start is None:
            start = p
        if e["cls"] in SEED_CLASSES or e["cls"].startswith("WEAPON_"):
            seeds.append(p)
    if start is not None:
        seeds.insert(0, start)
    return start, seeds


def game_files(name, read_game, cform, start, seeds, game="soc", progress=None, cfg=None, pickups=(), visuals=None,
               people=(), people_visuals=None, lamps=(), fires=(), lanims=None):
    """After the build: the AI grid grown from the seeds over the level's collision (level.cform bytes), the level
    added to the game graph, level.ltx. read_game(path in gamedata) -> the game's current file.
    -> ({path in gamedata: bytes}, report)"""
    from . import ai_build, cform as cf_mod, level_register, raycast
    _v, cv, cfaces, _st = cf_mod.parse(cform)
    mesh = raycast.Mesh(cv, cfaces[:, :3])
    if not seeds:
        raise MetroSceneError("level.bin has no points on the ground to grow the AI grid from")
    if start is None:
        start = seeds[0]
    ai, arep = ai_build.build(mesh, seeds, ai_build.VERSIONS[game], progress=progress)
    files, rrep = level_register.register(read_game, name, ai, start, game)
    files[f"levels/{name}/level.ai"] = ai.to_bytes()
    ct = rrep.pop("_ct", None)
    graph_pos = rrep.pop("_graph_pos", None)
    # the level's pickups as the game's items
    if pickups and ct is not None:
        from . import metro_spawn
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        if a is not None:
            try:
                a2, srep = metro_spawn.add(a, name, pickups, ai, ct, visuals, graph_pos)
                files["spawns/all.spawn"] = a2
                rrep["items"] = srep
            except Exception as e:  # noqa: BLE001 - the level goes without them
                rrep["items"] = {"error": str(e)}
    # the way in: a ticket in the actor's inventory (drop it - the level changes; there - back)
    from . import metro_ticket
    try:
        files.update(metro_ticket.files(lambda p: files.get(p) or read_game(p), name, rrep["first_vertex"],
                                        rrep["start_node"], rrep["start_pos"], cfg))
        rrep["ticket"] = metro_ticket.TICKET.format(name)
    except metro_ticket.TicketError as e:
        rrep["ticket_error"] = str(e)
    files[f"levels/{name}/level.ltx"] = level_register.level_ltx(cv.min(0), cv.max(0))
    # the people: stalkers with the Metro look
    if people and ct is not None and people_visuals:
        from . import metro_npc
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        rd = lambda p: files.get(p) or read_game(p)  # noqa: E731
        root = "configs/" if rd("configs/system.ltx") is not None else "config/"
        try:
            a2, chars, nrep = metro_npc.add(a, name, people, people_visuals, ai, ct, graph_pos)
            if chars:
                stem = f"character_desc_metro_{name}"
                files[f"{root}gameplay/{stem}.xml"] = metro_npc.characters_xml(name, chars)
                sysl = metro_npc.patch_profiles(rd(root + "system.ltx"), stem)
                if sysl is not None:
                    files[root + "system.ltx"] = sysl
                files["spawns/all.spawn"] = a2
            rrep["npc"] = nrep
        except Exception as e:  # noqa: BLE001 - the level goes without them
            rrep["npc"] = {"error": str(e)}
    # the lamps: the game's hanging lamps (R2 draws no light of the level itself)
    if lamps and ct is not None:
        from . import metro_lamps
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        if a is not None:
            try:
                lamps = metro_lamps.with_animators(lamps, read_game("lanims.xr") if lanims is None else lanims)
                a2, lrep = metro_lamps.add(a, name, lamps, ai, ct, graph_pos)
                files["spawns/all.spawn"] = a2
                rrep["lamps"] = lrep
            except Exception as e:  # noqa: BLE001 - the level goes without them
                rrep["lamps"] = {"error": str(e)}
    # the campfires: copies of the game's own (SoC zone_flame_small camp_fire_*, CS/CoP campfire)
    if fires and ct is not None:
        from . import metro_lamps
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        if a is not None:
            try:
                a2, frep = metro_lamps.add_fires(a, name, fires, ai, ct, graph_pos)
                files["spawns/all.spawn"] = a2
                rrep["fires"] = frep
            except Exception as e:  # noqa: BLE001 - the level goes without them
                rrep["fires"] = {"error": str(e)}
    # underground weather: SoC's "indoor" (no sun, no sky light, dark fog), as its underground levels have
    rd = lambda p: files.get(p) or read_game(p)  # noqa: E731
    wf = underground_weather(rd, name)
    if wf:
        files.update(wf)
        rrep["weather"] = INDOOR_WEATHER
    return files, {"ai": arep, "graph": rrep}


INDOOR_WEATHER = "indoor"


def underground_weather(rd, name):
    """game_maps_single.ltx with [<name>] weathers = indoor, when the game has that weather -> {path: bytes} or {}"""
    root = "configs/" if rd("configs/system.ltx") is not None else "config/"
    env = rd(root + "weathers/environment.ltx") or b""
    has = (re.search(rb"^\s*" + INDOOR_WEATHER.encode() + rb"\s*=", env, re.M) is not None
           or rd(f"{root}environment/weathers/{INDOOR_WEATHER}.ltx") is not None)
    maps = rd(root + "game_maps_single.ltx")
    if not has or maps is None:
        return {}
    text = maps.decode("cp1251", "replace").replace("\r\n", "\n")
    out, skip = [], False
    for ln in text.split("\n"):
        st = ln.strip()
        if st.startswith("["):
            skip = st.split("]")[0][1:].strip().lower() == name.lower()
            if skip:
                continue
        elif skip:
            continue
        out.append(ln)
    while out and not out[-1].strip():
        out.pop()
    out += ["", f"[{name}]", f"weathers\t\t= {INDOOR_WEATHER}", ""]
    return {root + "game_maps_single.ltx": "\r\n".join(out).encode("cp1251")}


def metro_light_points(r, lmap, spacing=0.22, scale=CARRY_SCALE, cap=4_000_000):
    """Metro's baked light (level.lmap_pc) at points spread over the level's triangles, about one per spacing^2
    (the carry hands a texel the light of a point within static_carry.CELL) -> (pos, nor, rgb, hemi):
    grey rgb and hemi, scaled by the level's 99th percentile (CARRY_RGB, CARRY_HEMI)."""
    side = foura_level.LMAP_SIDE
    if lmap is None or len(lmap) != side * side:
        return None
    img = np.frombuffer(lmap, np.uint8).reshape(side, side)
    rng = np.random.default_rng(7)
    tris = [(m["pos"][m["idx"]], m["nor"][m["idx"]], m["uv2"][m["idx"]]) for m in r["meshes"]
            if m.get("lmap") == foura_level.LMAP_NAME and len(m["idx"])]
    if not tris:
        return None
    TP = np.concatenate([t[0] for t in tris]).astype(np.float64)
    TN = np.concatenate([t[1] for t in tris]).astype(np.float64)
    TU = np.concatenate([t[2] for t in tris]).astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(TP[:, 1] - TP[:, 0], TP[:, 2] - TP[:, 0]), axis=1)
    n = np.clip(np.ceil(area / spacing ** 2), 1, 2000).astype(np.int64)
    if n.sum() > cap:
        n = np.maximum(1, (n * cap / n.sum()).astype(np.int64))
    t = np.repeat(np.arange(len(TP)), n)
    a, b = rng.random(len(t)), rng.random(len(t))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    w = np.stack([1 - a - b, a, b], 1)[:, :, None]
    pos = (TP[t] * w).sum(1)
    nor = (TN[t] * w).sum(1)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    uv = (TU[t] * w).sum(1)
    x = np.clip((uv[:, 0] * side).astype(np.int64), 0, side - 1)
    y = np.clip((uv[:, 1] * side).astype(np.int64), 0, side - 1)
    raw = img[y, x].astype(np.float64)
    lit = raw[raw > 0]
    top = float(np.percentile(lit, 99)) if len(lit) > 100 else 0.0
    if top > 0:
        rgb = np.clip(raw / top * CARRY_RGB, 0, 1)
        hemi = np.clip(raw / top * CARRY_HEMI, 0, 1)
    else:
        rgb = np.clip(raw / 255 * scale, 0, 1)
        hemi = np.zeros(len(raw))
    return pos, nor, np.repeat(rgb[:, None], 3, 1), hemi


def to_game(read, level_dir, name, game_folder, target=None, release=False, progress=None, read_original=None):
    """The whole way of a Metro level into a S.T.A.L.K.E.R. game folder: the SDK scene into <game>/rawdata, the
    textures, the level built by our xrLC, its AI grid and the game graph with the level added into its gamedata
    (loose files that are not ours are kept as .suu_base first, export_base.Manifest). Then the game opens it with
    `jump_to_level <name>`. read: Metro's files (path under content/); target: "soc" / "cs" / "cop" (None: the
    game folder's own); release: the build at release quality, else draft. progress(stage, n, what, frac).
    -> report"""
    from . import export_base, xrlc
    from .detect import detect_game
    from .vfs import VFS

    def step(i, what, f=0.0):
        if progress:
            progress(i + f, 5, what)
    v = VFS.mount(game_folder)
    gid = detect_game(v)[0]
    target = target or (gid if gid in ("soc", "cs", "cop") else "soc")
    root = "gamedata/" if v.find("gamedata") is not None or not v.find("levels") else ""
    gd = export_base.disk_gamedata(v, root) or os.path.join(game_folder, "gamedata")
    raw = os.path.join(game_folder, "rawdata")

    def current(rel):
        p = os.path.join(gd, *rel.replace("\\", "/").split("/"))
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
        n = v.find(root + rel.replace("\\", "/"))
        return n.read() if n is not None and not n.is_dir else None
    step(0, "scene")
    rep = convert(read, level_dir, name, raw, gd, current, lambda i, n, w: step(0, "scene", i / max(n, 1)), target,
                  read_original)
    import os as _os
    old_env = _os.environ.get("SUU_BUILD_PARAMS")
    if not release:
        _os.environ["SUU_BUILD_PARAMS"] = "lm_jitter=1,hemi_quality=1,sun_quality=1"
    try:
        step(1, "build")

        def raw_read(rel):
            p = os.path.join(raw, *rel.split("/"))
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    return f.read()
            return None
        files, brep = xrlc.build(raw_read, current, f"levels/{name}.level", f"levels/{name}/",
                                 lambda i, n, w: step(1, "build", 2 * i / max(n, 1)))
    finally:
        if old_env is None:
            _os.environ.pop("SUU_BUILD_PARAMS", None)
        else:
            _os.environ["SUU_BUILD_PARAMS"] = old_env
    step(3, "ai")
    from . import game_config

    def listdir(d):
        n = v.find(root + d)
        return [c.name for c in n.sorted_children()] if n is not None and n.is_dir else []
    try:
        cfg = game_config.load(current, listdir)
    except Exception:  # noqa: BLE001 - the ticket takes the first item of its list
        cfg = None
    gfiles, grep_ = game_files(name, current, files[f"levels/{name}/level.cform"], rep.get("start"),
                               rep.get("seeds", []), target, cfg=cfg, pickups=rep.get("pickups", ()),
                               visuals=rep.get("pickup_visuals"), people=rep.get("people", ()),
                               people_visuals=rep.get("people_visuals"), lamps=rep.get("lamp_points", ()),
                               fires=rep.get("fires", ()))
    files.update(gfiles)
    step(4, "write")
    man = export_base.Manifest(gd)
    man.before_write(files)
    for rel, data in files.items():
        p = os.path.join(gd, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    man.after_write(files)
    step(5, "done")
    rep = {k: val for k, val in rep.items() if k not in ("seeds", "pickups", "pickup_visuals", "people", "people_visuals",
                                                 "lamp_points", "fires")}
    return {"target": target, "gamedata": gd, "rawdata": raw, "scene": rep, "build": brep, "ai": grep_["ai"],
            "graph": grep_["graph"], "files": sorted(files)}
