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

from . import foura_level, foura_model, foura_objects, foura_tex
from ...core import sdk
from ...core.decompile import _pick_xrlc, split_objects
from ...core.transfer import POINTS_FILE, material_of, placeholder_dds
from ...core.xform import decompose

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
# the game's stalker models whose skeleton, physics and animations the Metro people take (the first one found)
TEMPLATE_STALKERS = ("actors\\neytral\\stalker_neytral_balon_1", "actors\\neytral\\stalker_neytral_1",
                     "actors\\neytral\\stalker_neytral_2", "actors\\stalker_neutral\\stalker_neutral_1",
                     "actors\\stalker_neutral\\stalker_neutral_2", "actors\\stalker_neutral\\stalker_neutral_3")
# entities that stand on the ground where people walk: the AI grid grows from them
SEED_CLASSES = {"PLAYER", "PATROL_POINT", "O_AIPOINT", "AMMO", "MEDKIT", "FILTER", "WOMAN", "KID", "RAT", "GASMASK",
                "CHARGER", "NPC", "MONSTER", "HUMAN"}
STATIC_CLASSES = {"STATICPROP", "STATICPROP_BREAKABLE", "O_ENTITY", "O_BRKBL", "BREAKABLE_ADVANCED", "O_PHYSICS",
                  "SIMPLE", "o_hlamp", "LADDER", "TORCH"}




class MetroSceneError(ValueError):
    pass


def _engine(shader, table):
    for rx, name in table:
        if re.search(rx, shader or "", re.I):
            return name
    return None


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
        from ...core import dds as dds_mod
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
                data, alpha = placeholder_dds(), True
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
    report["unlit_tris"] = 0
    # Metro's own lightmap density per surface (its texels per square metre): xrLC gets the lightmap shader nearest
    # to it (default 1, default_lm05, _lm03, _lm01 of 10 px/m) - the ground of a surface level was lit at about
    # 2.5 px/m, and the same 10 px/m everywhere did not fit the pages (l00_intro: the whole level at 0.8 px/m)
    acc = {}
    for m in r["meshes"]:
        if m.get("lmap") != foura_level.LMAP_NAME:
            continue
        eng = _engine(m["shader"], STATIC_SHADERS) or "default"
        k = (eng, m["texture"].lower(), m.get("material", ""))
        tx, ar = lightmap_texels(m)
        a0 = acc.setdefault(k, [0.0, 0.0])
        a0[0] += tx
        a0[1] += ar
    lm_density = {k: float(np.sqrt(t / a) / LM_PPM) for k, (t, a) in acc.items() if a > 1.0 and t > 0}
    for m in r["meshes"]:
        eng = _engine(m["shader"], STATIC_SHADERS) or "default"
        # Metro leaves some triangles out of its lightmap (their UV2 is one point: outer shells of a level, rails,
        # bolts, the huge ground planes around the surface levels): they are lit per vertex, taking no lightmap space
        unlit = unlit_triangles(m)
        sids = []
        for vl in (False, True):
            key = (eng, m["texture"].lower(), m.get("material", ""), vl)
            if key not in surf_of:
                surf_of[key] = len(gsurf)
                xr = _pick_xrlc(lib, "wallmark" not in eng, vl or (eng != "default" and "aref" not in eng))
                if not vl and eng == "default" and xr == "default":
                    xr = lm_shader(lib, lm_density.get(key[:3], 1.0))
                gsurf.append({"shader": eng, "texture": tex_name(m["texture"]), "xrlc": xr,
                              "gamemtl": material_of(m.get("material", ""), mtl_names), "two_sided": False})
                tex.use(m["texture"], eng != "default")
            sids.append(surf_of[key])
        P.append(m["pos"])
        N.append(m["nor"])
        UV.append(m["uv"])
        F.append(np.asarray(m["idx"], np.int64) + base)
        TS.append(np.where(unlit, sids[1], sids[0]).astype(np.int32))
        report["unlit_tris"] += int(unlit.sum())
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
    model_of_ = None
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
        model_of_ = model_of
        # pickups (ammo, medkits, filters, weapons): their models as rigid OGF for the game's items
        from ...core.transfer import items as metro_spawn
        from ...core import ogf_write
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
        from ...core.transfer import human_ogf
        from . import people as metro_npc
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
    report["outdoor"] = outdoor = is_outdoor(r)
    if not outdoor:
        lvl.w("build_params", "sky_scale", 0)          # underground: no sky light, hemi is Metro's carried light
    else:
        lvl.w("build_params", "lm_max_pages", OUTDOOR_PAGES)
    with open(os.path.join(out_raw, "levels", name + ".level"), "wb") as f:
        f.write(lvl.bytes())
    # Metro's baked light, carried into ours by the build (xrlc.CARRY_FILE)
    step(4, 5, "light")
    pts = metro_light_points(r, read(level_dir + "/level.lmap_pc"))
    report["light_points"] = 0 if pts is None else len(pts[0])
    if pts is not None:
        import io
        from ...core.xrlc import CARRY_FILE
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
    from ...core import decompile_parts as dp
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
    small = small_fires_of(ents, model_of_) if ents else []
    plib = game_read("particles.xr") or b""
    Ps = sdk.part_ltx(g)
    nps = 0
    for sf in small:
        for ref in SMALL_FIRE_KINDS[sf["kind"]]["particles"]:
            if ref.encode("cp1251") + b"\0" not in plib:
                continue
            dp.particle_object(Ps, f"object_{nps}", f"metro_{sf['kind']}_{nps}", ref, sf["pos"])
            nps += 1
        lt = SMALL_FIRE_KINDS[sf["kind"]].get("lamp")
        if lt:
            lamps.append(dict(lt, name=f"{sf['kind']}_{len(lamps)}", pos=np.asarray(sf["pos"], np.float64) +
                              np.array([0.0, 0.05, 0.0]), named=False))
    Ps.w("main", "objects_count", nps)
    Ps.w("main", "version", 0)
    Ps.w("main", "flags", 0)
    psp = os.path.join(lvl_dir, "ps.part")
    if nps:
        with open(psp, "wb") as f:
            f.write(Ps.bytes())
    elif os.path.isfile(psp):
        os.remove(psp)
    report["small_fires"] = len(small)
    report["particles"] = nps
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
                   "lamps": report.get("lamp_points", []), "fires": report.get("fires", []),
                   "indoor": not report.get("outdoor", False)}, f)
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
FIRE_PARTICLES = r"campfire\\(zazgig|campfire|small_koster|koster|campfire_frost)|fireplace\\(fire|fireplace|firebig|barrelfire)\b"


# small flames: candles, kerosene and carbide lamps, lanterns, cigarettes -> the target game's small flame (SoC's gas
# lamp flame: an animated fire sprite that does not run out) and a small flickering lamp (the campfire's koster)
SMALL_FIRES = [("cigarette", r"sigaret"),
               ("candle", r"campfire\\svecha$|light\\svecha|candle"),
               ("lamp", r"svecha_kerosinka|kerosin|carbid|fonar_glow|campfire\\glow$|campfire\\fonar")]
_FLAME = "explosions\\group_items\\gas_light_flame_00"
_GLOW = "explosions\\group_items\\gas_light_glow_00"
SMALL_FIRE_KINDS = {
    "candle": {"particles": (_FLAME,), "lamp": {"color": (1.0, 0.62, 0.3), "brightness": 0.55, "range": 2.5,
                                                 "anim": "koster"}},
    "lamp": {"particles": (_FLAME, _GLOW), "lamp": {"color": (1.0, 0.7, 0.38), "brightness": 0.8, "range": 4.0,
                                                     "anim": "koster"}},
    "cigarette": {"particles": (_GLOW,)}}
SMALL_FIRE_MERGE = 0.3       # flames closer than this (metres) are one


def small_fires_of(ents, model_of=None):
    """-> [{"kind", "pos"}] of the level's small flames: EFFECT / NPC_FX entities with a candle's, a lamp's or a
    cigarette's particles, placed through their parents (a candle on a table); those on people or monsters (a
    cigarette in a hand) are left out - the game's characters are its own"""
    by_id = {e["id"]: e for e in ents}
    W = foura_objects.worlds(ents, model_of, foura_objects.attach_matrix if model_of else None)
    out = []
    for e in ents:
        if e["cls"] not in ("EFFECT", "NPC_FX", "PARTICLES"):
            continue
        strs = foura_objects.raw_strings(e)
        if any(re.search(FIRE_PARTICLES, t, re.I) for t in strs):
            continue                                   # a campfire (fires_of)
        kind = next((k for k, rx in SMALL_FIRES if any(re.search(rx, t, re.I) for t in strs)), None)
        if kind is None:
            continue
        if model_of is not None and _on_creature(e, by_id, model_of):
            continue
        w = W.get(e["id"])
        if w is None:
            continue
        p = [float(v) for v in np.asarray(w)[3, :3]]
        if any(o["kind"] == kind and np.linalg.norm(np.subtract(o["pos"], p)) < SMALL_FIRE_MERGE for o in out):
            continue
        out.append({"kind": kind, "pos": p})
    return out


def unlit_triangles(m):
    """triangles Metro left out of its lightmap: their lightmap UV has no area (all three on one texel) -> bool"""
    side = foura_level.LMAP_SIDE
    U = np.asarray(m["uv2"], np.float64)[np.asarray(m["idx"]).reshape(-1, 3)] * side
    a = 0.5 * np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) -
                     (U[:, 2, 0] - U[:, 0, 0]) * (U[:, 1, 1] - U[:, 0, 1]))
    return a < 1e-3


LM_PPM = 10.0                # the build's light_pixel_per_meter (the .level's default)
LM_SHADERS = (("default", 1.0), ("def_shaders\\default_lm05", 0.5), ("def_shaders\\default_lm03", 0.3),
              ("def_shaders\\default_lm01", 0.1))


def lightmap_texels(m):
    """(Metro's lightmap texels, square metres) of a mesh's lit triangles"""
    side = foura_level.LMAP_SIDE
    idx = np.asarray(m["idx"]).reshape(-1, 3)
    ok = ~unlit_triangles(m)
    if not ok.any():
        return 0.0, 0.0
    P = np.asarray(m["pos"], np.float64)[idx[ok]]
    U = np.asarray(m["uv2"], np.float64)[idx[ok]] * side
    ar = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum()
    tx = 0.5 * np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) -
                      (U[:, 2, 0] - U[:, 0, 0]) * (U[:, 1, 1] - U[:, 0, 1])).sum()
    return float(tx), float(ar)


def lm_shader(lib, density):
    """the xrLC shader of plain lightmapped geometry whose lightmap density is nearest to `density` (log scale)"""
    names = {s["name"].lower() for s in lib}
    have = [(n, d) for n, d in LM_SHADERS if n in names]
    if not have:
        return "default"
    return min(have, key=lambda nd: abs(np.log(max(density, 0.01)) - np.log(nd[1])))[0]


OUTDOOR_OPEN = 0.1           # a level is on the surface when this share of its lit floors sees the sky
OUTDOOR_PAGES = 12           # lightmap pages a surface level may take (lm_max_pages; xrLC's default is 6)


def is_outdoor(r, samples=3000):
    """does the sky reach the level: rays straight up from points of its lightmapped upward faces (area-weighted)
    leave it without a hit; an underground level's floors all have a ceiling (its outer shells and the ground
    planes around a surface level are not lightmapped, so they do not count)"""
    from ...core import raycast
    Ps, Fs, cand = [], [], []
    base = 0
    for m in r["meshes"]:
        idx = np.asarray(m["idx"]).reshape(-1, 3)
        Ps.append(np.asarray(m["pos"], np.float32))
        Fs.append(idx + base)
        if m.get("lmap") == foura_level.LMAP_NAME:
            ok = ~unlit_triangles(m)
            cand.append(idx[ok] + base)
        base += len(m["pos"])
    if not Ps or not cand:
        return False
    V, F = np.concatenate(Ps), np.concatenate(Fs).astype(np.uint32)
    C = np.concatenate(cand)
    T = V[C].astype(np.float64)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1)
    up = (n[:, 1] / np.maximum(a, 1e-12)) > 0.7
    if not up.any():
        return False
    T, a = T[up], a[up]
    rng = np.random.default_rng(3)
    k = rng.choice(len(T), size=min(samples, len(T) * 4), p=a / a.sum())
    b1, b2 = rng.random(len(k)), rng.random(len(k))
    fl = b1 + b2 > 1
    b1[fl], b2[fl] = 1 - b1[fl], 1 - b2[fl]
    o = T[k, 0] * (1 - b1 - b2)[:, None] + T[k, 1] * b1[:, None] + T[k, 2] * b2[:, None] + [0, 0.05, 0]
    mesh = raycast.Mesh(V, F)
    t, _id = mesh.cast(o, np.tile([0.0, 1.0, 0.0], (len(o), 1)), 2000.0, raycast.ANY)
    return float((t < 0).mean()) >= OUTDOOR_OPEN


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


def metro_light_points(r, lmap, scale=CARRY_SCALE, cap=4_000_000, chunk=200_000):
    """Metro's baked light (level.lmap_pc) at its own texels: every lightmap texel a lit triangle covers becomes a
    point at that place of the triangle (every f-th texel each way when the level would give more than cap points),
    so a texel of our build takes the light of the nearest of Metro's texels (static_carry) - exactly as Metro has it
    there, not the light of a random point near it. Triangles too small for a texel give one at their centre;
    triangles Metro left unlit (unlit_triangles) give none. -> (pos, nor, rgb, hemi): grey rgb and hemi, scaled by
    the level's 99th percentile (CARRY_RGB, CARRY_HEMI)."""
    side = foura_level.LMAP_SIDE
    if lmap is None or len(lmap) != side * side:
        return None
    img = np.frombuffer(lmap, np.uint8).reshape(side, side)
    tris = []
    for m in r["meshes"]:
        if m.get("lmap") != foura_level.LMAP_NAME or not len(m["idx"]):
            continue
        idx = np.asarray(m["idx"]).reshape(-1, 3)
        ok = ~unlit_triangles(m)
        if ok.any():
            i = idx[ok]
            tris.append((m["pos"][i], m["nor"][i], m["uv2"][i]))
    if not tris:
        return None
    TP = np.concatenate([t[0] for t in tris]).astype(np.float64)
    TN = np.concatenate([t[1] for t in tris]).astype(np.float64)
    TU = np.concatenate([t[2] for t in tris]).astype(np.float64) * side - 0.5      # texel centres at integers
    e1, e2 = TU[:, 1] - TU[:, 0], TU[:, 2] - TU[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    f = max(1, int(np.ceil(np.sqrt(0.5 * np.abs(det).sum() / cap))))           # texel stride
    G = TU / f
    lo = np.ceil(G.min(1) - 1e-6).astype(np.int64)
    hi = np.floor(G.max(1) + 1e-6).astype(np.int64)
    nx, ny = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0), np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    cnt = nx * ny
    P_, N_, X_, Y_ = [], [], [], []
    covered = np.zeros(len(TP), bool)
    starts = np.r_[0, np.cumsum(cnt)]
    t0 = 0
    while t0 < len(TP):                                  # triangles in chunks of about `chunk` candidate texels
        t1 = int(np.searchsorted(starts, starts[t0] + chunk, "right"))
        t1 = min(max(t1 - 1, t0 + 1), len(TP))
        sel = np.arange(t0, t1)
        c = cnt[sel]
        tri = np.repeat(sel, c)
        if len(tri):
            k = np.arange(len(tri)) - np.repeat(starts[sel] - starts[t0], c)
            gx = lo[tri, 0] + k % np.maximum(nx[tri], 1)
            gy = lo[tri, 1] + k // np.maximum(nx[tri], 1)
            px, py = gx * f - TU[tri, 0, 0], gy * f - TU[tri, 0, 1]
            d = det[tri]
            dd = np.where(np.abs(d) > 1e-12, d, 1.0)
            b1 = (px * e2[tri, 1] - py * e2[tri, 0]) / dd
            b2 = (e1[tri, 0] * py - e1[tri, 1] * px) / dd
            inside = (np.abs(d) > 1e-12) & (b1 >= -1e-4) & (b2 >= -1e-4) & (b1 + b2 <= 1 + 1e-4)
            tri, b1, b2, gx, gy = tri[inside], b1[inside], b2[inside], gx[inside], gy[inside]
            w0 = 1 - b1 - b2
            P_.append(TP[tri, 0] * w0[:, None] + TP[tri, 1] * b1[:, None] + TP[tri, 2] * b2[:, None])
            N_.append(TN[tri, 0] * w0[:, None] + TN[tri, 1] * b1[:, None] + TN[tri, 2] * b2[:, None])
            X_.append(np.clip(gx * f, 0, side - 1))
            Y_.append(np.clip(gy * f, 0, side - 1))
            covered[tri] = True
        t0 = t1
    miss = np.nonzero(~covered)[0]                        # too small for a texel: one point at the centre
    if len(miss):
        P_.append(TP[miss].mean(1))
        N_.append(TN[miss].mean(1))
        cu = TU[miss].mean(1) + 0.5
        X_.append(np.clip(cu[:, 0].astype(np.int64), 0, side - 1))
        Y_.append(np.clip(cu[:, 1].astype(np.int64), 0, side - 1))
    pos, nor = np.concatenate(P_), np.concatenate(N_)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    raw = img[np.concatenate(Y_), np.concatenate(X_)].astype(np.float64)
    lit = raw[raw > 0]
    top = float(np.percentile(lit, 99)) if len(lit) > 100 else 0.0
    if top > 0:
        rgb = np.clip(raw / top * CARRY_RGB, 0, 1)
        hemi = np.clip(raw / top * CARRY_HEMI, 0, 1)
    else:
        rgb = np.clip(raw / 255 * scale, 0, 1)
        hemi = np.zeros(len(raw))
    return pos, nor, np.repeat(rgb[:, None], 3, 1), hemi


def to_sdk(read, level_dir, name, game_folder, target=None, progress=None, read_original=None, source=None):
    """A Metro level -> an SDK scene of a S.T.A.L.K.E.R. game (core.transfer.to_sdk) -> report"""
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(read, level_dir, name, out_raw, out_gamedata, game_read, prog, tgt, read_original)
    return transfer.to_sdk(name, game_folder, conv, target, progress, True, source)


def to_game(read, level_dir, name, game_folder, target=None, release=False, progress=None, read_original=None):
    """A Metro level all the way into the game (scripts, tests) -> report"""
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(read, level_dir, name, out_raw, out_gamedata, game_read, prog, tgt, read_original)
    return transfer.to_game(name, game_folder, conv, target, release, progress, True)
