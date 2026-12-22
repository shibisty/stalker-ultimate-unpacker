"""Levels of other engines into S.T.A.L.K.E.R. - the part every game plugin shares (core/plugin_api.py).

A plugin turns its level into an SDK scene (its converter: rawdata/levels/<name>.level, the parts, the objects,
the textures into gamedata, and POINTS_FILE with what the game side needs: the start, the AI seeds, lamps,
items, people, fires). Then:
  to_sdk       - the converter run into a S.T.A.L.K.E.R. game folder; the editor opens the scene
  sdk_to_game  - the scene (edited or not) built by our xrLC, the AI grid, the game graph, items, people, lamps,
                 fires, the weather and the ticket, all written into the game's gamedata
  game_files   - the game side alone (after a build)
Helpers for converters: material_of (a game material by words), placeholder_dds, POINTS_FILE.

Toolkit: items (pickups and monsters as the game's sections), npc (people as stalkers), lamps (hanging lamps,
campfires), ticket (the way in: an item in the actor's inventory)."""
import os
import re
import struct

POINTS_FILE = "metro_points.json"     # rawdata/levels/<name>/: what the game side needs (name kept for old scenes)
MATERIAL_WORDS = [("concrete", "concrete"), ("stone", "concrete"), ("stucco", "concrete"), ("brick", "bricks"),
                  ("tile", "tile"), ("metal", "metal"), ("iron", "metal"), ("tin", "tin"), ("wood", "wood"),
                  ("earth", "earth"), ("dirt", "earth"), ("ground", "earth"), ("snow", "earth"), ("sand", "sand"),
                  ("grass", "grass"), ("water", "water"), ("glass", "glass"), ("cloth", "cloth"), ("flesh", "flesh"),
                  ("plastic", "plastic"), ("rubber", "rubber"), ("asphalt", "asphalt"), ("gravel", "gravel"),
                  ("furniture", "wood"), ("board", "wooden_board"), ("barrel", "metal"), ("trash", "metal"),
                  ("box", "wood"), ("car", "metal"), ("bottle", "glass"), ("wheel", "metal"), ("pipe", "metal_pipe"),
                  ("can", "tin")]


class TransferError(ValueError):
    pass


def material_of(name, names):
    """a material name of another game ("materials\\concrete", "metal_box") -> a game material of the target game:
    the same name when it has one, else the first word of MATERIAL_WORDS found, else concrete. names: the target's
    static game materials"""
    low = {n.lower(): n for n in names}
    m = (name or "").lower().replace("/", "\\")
    if m in low:
        return low[m]
    for word, x in MATERIAL_WORDS:
        if word in m and "materials\\" + x in low:
            return low["materials\\" + x]
    return low.get("materials\\concrete") or low.get("default") or (names[0] if names else "default")


def placeholder_dds(grey=128):
    """a 4x4 grey A8R8G8B8 DDS (a texture the game does not have: the level loads, the surface is plain)"""
    hdr = bytearray(128)
    struct.pack_into("<4sIIIIII", hdr, 0, b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8, 4, 4, 16, 0)
    struct.pack_into("<IIIIIIII", hdr, 76, 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    struct.pack_into("<I", hdr, 108, 0x1000)
    return bytes(hdr) + bytes([grey, grey, grey, 255]) * 16


def game_files(name, read_game, cform, start, seeds, game="soc", progress=None, cfg=None, pickups=(), visuals=None,
               people=(), people_visuals=None, lamps=(), fires=(), lanims=None, indoor=True, catalog=None,
               ladders=()):
    """After the build: the AI grid grown from the seeds over the level's collision (level.cform bytes), the level
    added to the game graph, level.ltx. read_game(path in gamedata) -> the game's current file.
    -> ({path in gamedata: bytes}, report)"""
    from .. import ai_build, cform as cf_mod, level_register, raycast
    _v, cv, cfaces, _st = cf_mod.parse(cform)
    mesh = raycast.Mesh(cv, cfaces[:, :3])
    if not seeds:
        raise TransferError("level.bin has no points on the ground to grow the AI grid from")
    if start is None:
        start = seeds[0]
    ai, arep = ai_build.build(mesh, seeds, ai_build.VERSIONS[game], progress=progress)
    files, rrep = level_register.register(read_game, name, ai, start, game)
    files[f"levels/{name}/level.ai"] = ai.to_bytes()
    ct = rrep.pop("_ct", None)
    graph_pos = rrep.pop("_graph_pos", None)
    # the level's pickups as the game's items
    if pickups and ct is not None:
        from . import items as metro_spawn
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        if a is not None:
            try:
                a2, srep = metro_spawn.add(a, name, pickups, ai, ct, visuals, graph_pos, catalog)
                files["spawns/all.spawn"] = a2
                rrep["items"] = srep
            except Exception as e:  # noqa: BLE001 - the level goes without them
                rrep["items"] = {"error": str(e)}
    # the way in: a ticket in the actor's inventory (drop it - the level changes; there - back)
    from . import ticket as metro_ticket
    try:
        files.update(metro_ticket.files(lambda p: files.get(p) or read_game(p), name, rrep["first_vertex"],
                                        rrep["start_node"], rrep["start_pos"], cfg))
        rrep["ticket"] = metro_ticket.TICKET.format(name)
    except metro_ticket.TicketError as e:
        rrep["ticket_error"] = str(e)
    files[f"levels/{name}/level.ltx"] = level_register.level_ltx(cv.min(0), cv.max(0))
    # the people: stalkers with the Metro look
    if people and ct is not None and people_visuals:
        from . import npc as metro_npc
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
        from . import lamps as metro_lamps
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        if a is not None:
            try:
                lamps = metro_lamps.with_animators(lamps, read_game("lanims.xr") if lanims is None else lanims)
                a2, lrep = metro_lamps.add(a, name, lamps, ai, ct, graph_pos)
                files["spawns/all.spawn"] = a2
                rrep["lamps"] = lrep
            except Exception as e:  # noqa: BLE001 - the level goes without them
                rrep["lamps"] = {"error": str(e)}
    # the ladders: the game's climable objects
    if ladders and ct is not None:
        from . import lamps as metro_lamps
        a = files.get("spawns/all.spawn") or read_game("spawns/all.spawn")
        if a is not None:
            try:
                a2, drep = metro_lamps.add_ladders(a, name, ladders, ai, ct, graph_pos)
                files["spawns/all.spawn"] = a2
                rrep["ladders"] = drep
            except Exception as e:  # noqa: BLE001 - the level goes without them
                rrep["ladders"] = {"error": str(e)}
    # the campfires: copies of the game's own (SoC zone_flame_small camp_fire_*, CS/CoP campfire)
    if fires and ct is not None:
        from . import lamps as metro_lamps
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
    wf = underground_weather(rd, name) if indoor else {}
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


SCENE_KEYS = ("static_objects", "static_tris", "mu_models", "mu_placed", "lamps", "textures", "visuals")


def _game_io(game_folder, target):
    """the S.T.A.L.K.E.R. game folder: (vfs, target, root, gamedata on disk, rawdata on disk, current(rel))"""
    from .. import export_base
    from ..detect import detect_game
    from ..vfs import VFS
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
    return v, target, root, gd, raw, current


def points_of(raw, name):
    """rawdata/levels/<name>/metro_points.json of a scene brought from another engine (Metro, Survarium), or None"""
    import json
    p = os.path.join(raw, "levels", name, POINTS_FILE)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def to_sdk(name, game_folder, converter, target=None, progress=None, indoor=True, source=None):
    """Another engine's level -> an SDK scene of a S.T.A.L.K.E.R. game: <game>/rawdata/levels/<name>.level with its
    parts and objects, its textures in the game's gamedata; nothing built yet (the editor opens it; "To the game"
    builds it: sdk_to_game). converter(out_raw, out_gamedata, game_read, progress, target) -> report: the plugin's
    scene (it writes POINTS_FILE too); indoor: the underground weather when it goes to the game; source:
    {"folder", "path"} of the level in its own game (the editor's Game switch goes back there).
    -> {"target", "gamedata", "rawdata", "scene", "level": the .level's path under the game folder}"""
    import json
    v, target, _root, gd, raw, current = _game_io(game_folder, target)
    v.close()
    sprog = (lambda i, n, w: progress(i, n, w)) if progress else None
    rep = converter(raw, gd, current, sprog, target)
    pts = points_of(raw, name) or {}
    # the converter may know better (a Metro level on the surface): its "indoor" stays
    pts.update(indoor=bool(pts.get("indoor", indoor)), target=target, source=source,
               summary={k: rep.get(k, 0) for k in SCENE_KEYS})
    with open(os.path.join(raw, "levels", name, POINTS_FILE), "w", encoding="utf-8") as f:
        json.dump(pts, f)
    return {"target": target, "gamedata": gd, "rawdata": raw, "scene": rep, "level": f"rawdata/levels/{name}.level"}


def sdk_to_game(name, game_folder, target=None, release=False, progress=None):
    """An SDK scene made by to_sdk (and maybe edited since) -> the game: built by our xrLC, the AI grid, the game
    graph with the level added, its items, people, lamps and fires, the ticket; written into gamedata (loose files
    that are not ours are kept as .suu_base first, export_base.Manifest). progress(stage, n, what). -> report"""
    from .. import export_base, xrlc

    def step(i, what, f=0.0):
        if progress:
            progress(i + f, 4, what)
    v, tgt, root, gd, raw, current = _game_io(game_folder, target)
    pts = points_of(raw, name)
    if pts is None:
        raise TransferError(f"rawdata/levels/{name}: not a scene brought from another engine ({POINTS_FILE})")
    target = target or pts.get("target") or tgt
    import os as _os
    old_env = _os.environ.get("SUU_BUILD_PARAMS")
    if not release:
        _os.environ["SUU_BUILD_PARAMS"] = "lm_jitter=1,hemi_quality=1,sun_quality=1"
    try:
        step(0, "build")

        def raw_read(rel):
            p = os.path.join(raw, *rel.split("/"))
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    return f.read()
            return None
        own = f"levels/{name}/".lower()

        def fresh(rel):
            # the level is built anew each time: a build of ours already in the game is not its "old level"
            # (xrLC keeps an old level's shader list, its lamps and glows - an earlier, broken build stayed in)
            return None if rel.replace("\\", "/").lower().startswith(own) else current(rel)
        files, brep = xrlc.build(raw_read, fresh, f"levels/{name}.level", f"levels/{name}/",
                                 lambda i, n, w: step(0, "build", 2 * i / max(n, 1)))
    finally:
        if old_env is None:
            _os.environ.pop("SUU_BUILD_PARAMS", None)
        else:
            _os.environ["SUU_BUILD_PARAMS"] = old_env
    psp = os.path.join(raw, "levels", name, "ps.part")         # the scene's particle systems (snow, fog...)
    if os.path.isfile(psp) and f"levels/{name}/level.ps_static" not in files:
        from ..particles import ps_part_items, write_ps_static
        with open(psp, "rb") as f:
            items = ps_part_items(f.read().decode("cp1251", "replace"))
        if items:
            files[f"levels/{name}/level.ps_static"] = write_ps_static(items)
    det = os.path.join(raw, "levels", name, "level.details")   # grass made with the scene (Survarium's vegetation)
    if os.path.isfile(det) and f"levels/{name}/level.details" not in files:
        with open(det, "rb") as f:
            files[f"levels/{name}/level.details"] = f.read()
    if f"levels/{name}/level.details" in files:
        from ..details import short_textures
        new_d, ren = short_textures(files[f"levels/{name}/level.details"])
        for new_t, old_t in ren.items():          # the texture under its short name too
            dds = current(f"textures/{old_t.replace(chr(92), '/')}.dds")
            if dds:
                files[f"textures/{new_t.replace(chr(92), '/')}.dds"] = dds
            else:
                new_d = files[f"levels/{name}/level.details"]   # no texture to copy: leave the names
                break
        files[f"levels/{name}/level.details"] = new_d
    if f"levels/{name}/level.details" in files and target == "soc":
        from ..details import textures_of, unbump_lines
        tl = current("textures/textures.ltx")
        new = unbump_lines(tl.decode("cp1251", "replace"), textures_of(files[f"levels/{name}/level.details"])) \
            if tl else None
        if new is not None:
            files["textures/textures.ltx"] = new.encode("cp1251", "replace")
    def has(rel):
        return os.path.isfile(os.path.join(gd, *rel.split("/"))) or v.find(root + rel) is not None
    miss = missing_textures(files, name, has)
    if miss:
        raise TransferError(f"{len(miss)} textures of the level are not in the game (it would stop loading "
                            f"them): " + ", ".join(miss[:8]) + (" ..." if len(miss) > 8 else "") +
                            " - make the scene again (the textures are written with it)")
    step(2, "ai")
    from .. import game_config

    def listdir(d):
        n = v.find(root + d)
        return [c.name for c in n.sorted_children()] if n is not None and n.is_dir else []
    try:
        cfg = game_config.load(current, listdir)
    except Exception:  # noqa: BLE001 - the ticket takes the first item of its list
        cfg = None
    placed = scene_spawns(os.path.join(raw, "levels", name, "spawn.part"))
    catalog = None
    if placed:
        from ..spawner import Catalog
        try:
            catalog = Catalog(current, listdir)
        except Exception:  # noqa: BLE001 - then only sections the game's all.spawn has
            catalog = None
    gfiles, grep_ = game_files(name, current, files[f"levels/{name}/level.cform"], pts.get("start"),
                               pts.get("seeds", []), target, cfg=cfg, pickups=list(pts.get("pickups", ())) + placed,
                               visuals=pts.get("pickup_visuals"), people=pts.get("people", ()),
                               people_visuals=pts.get("people_visuals"), lamps=pts.get("lamps", ()),
                               fires=pts.get("fires", ()), indoor=pts.get("indoor", True), catalog=catalog,
                               ladders=pts.get("ladders", ()))
    files.update(gfiles)
    step(3, "write")
    man = export_base.Manifest(gd)
    man.before_write(files)
    for rel, data in files.items():
        p = os.path.join(gd, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    man.after_write(files)
    v.close()
    step(4, "done")
    return {"target": target, "gamedata": gd, "rawdata": raw, "scene": dict(pts.get("summary") or {}), "build": brep,
            "ai": grep_["ai"], "graph": grep_["graph"], "items": grep_.get("items"), "ladders": grep_.get("ladders"),
            "files": sorted(files)}


def scene_spawns(path):
    """what was put on the scene in the editor (spawn.part: monsters, items...) as pickups for items.add:
    [("item:<section>", id, position, "", "")] - made in the game from an object of that section of its all.spawn"""
    from .. import sdk
    if not os.path.isfile(path):
        return []
    with open(path, "rb") as f:
        ltx = sdk.parse_ltx(f.read().decode("cp1251", "replace"))
    out = []
    for sect, o in ltx.items():
        if not sect.startswith("object_") or sect.count("_") != 1 or "position" not in o:
            continue
        section = (ltx.get(sect + "_spawndata") or {}).get("name", "").strip()
        try:
            pos = [float(x) for x in o["position"].split(",")][:3]
        except ValueError:
            continue
        if section and len(pos) == 3:
            out.append(("item:" + section, 100000 + int(sect[7:]), pos, "", ""))
    return out


def missing_textures(files, name, has):
    """the textures the built level (its shaders: "engine/tex1,tex2") and its level.details name that neither the
    game's files nor the build's own have -> sorted list. The game stops on the first one (CRender::texture_load)"""
    import struct
    from ..details import _chunks, textures_of
    want = set()
    lv = files.get(f"levels/{name}/level")
    sh = _chunks(lv).get(2) if lv else None
    if sh and len(sh) >= 4:
        for x in sh[4:].split(b"\0")[:struct.unpack_from("<I", sh, 0)[0]]:
            t = x.decode("cp1251", "replace").partition("/")[2]
            want.update(n.strip() for n in t.split(",") if n.strip())
    if f"levels/{name}/level.details" in files:
        want.update(textures_of(files[f"levels/{name}/level.details"]))
    own = {k.lower() for k in files}
    out = []
    for t in sorted(want):
        rel = t.replace("\\", "/").lower()
        if rel.startswith("lmap#") or rel.startswith(f"levels/{name.lower()}/"):
            continue                       # the level's own lightmaps and implicit maps: written with it
        lvl = f"levels/{name.lower()}/{rel}.dds"     # the engine looks in the level's folder first ($level$)
        if f"textures/{rel}.dds" in own or lvl in own or has(f"textures/{rel}.dds") or has(lvl):
            continue
        out.append(t)
    return out


def to_game(name, game_folder, converter, target=None, release=False, progress=None, indoor=True):
    """The whole way of a level from another engine into a S.T.A.L.K.E.R. game folder: to_sdk, then sdk_to_game
    (scripts and tests; the program goes through the editor in between). progress(stage, n, what). -> report"""
    def p1(i, n, w):
        if progress:
            progress(i / max(n, 1), 5, "scene")

    def p2(i, n, w):
        if progress:
            progress(1 + i, 5, w)
    s = to_sdk(name, game_folder, converter, target, p1, indoor)
    r = sdk_to_game(name, game_folder, s["target"], release, p2)
    r["scene"] = {k: v for k, v in s["scene"].items() if k not in ("seeds", "pickups", "pickup_visuals", "people",
                                                                    "people_visuals", "lamp_points", "fires")}
    return r
