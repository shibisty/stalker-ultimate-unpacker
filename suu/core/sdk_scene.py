"""An X-Ray SDK scene (rawdata/levels/<name>.level + scene_object.part + rawdata/objects/*.object) as meshes and
placed instances for the 3D view: every scene object is an instance that can be selected and moved."""
import re

import numpy as np

from . import sdk, zones
from .xform import compose


COLLISION = "$collision"        # collision-only surfaces: drawn see-through (ui/scene.py BLEND_RE)
_COLL_RE = re.compile(r"kolizion|collision", re.I)


def is_collision(s):
    """A surface the game never draws: only collision (no texture, or an xrLC shader of the collision kind)."""
    return not s.get("texture") or bool(_COLL_RE.search(s.get("xrlc", "") or "")) and "lm" not in (s.get("xrlc") or "")


def object_meshes(ob):
    """An .object (sdk.read_object) -> meshes in its own space, one per surface:
    [{"pos", "nor", "uv", "idx", "texture", "shader"}]."""
    out = []
    for mesh in ob["meshes"]:
        faces, uvc, surf = mesh["faces"], mesh["uv"], mesh["surface"]
        for si in np.unique(surf):
            s = ob["surfaces"][int(si)] if int(si) < len(ob["surfaces"]) else {"shader": "default", "texture": ""}
            sel = surf == si
            # corners sharing a point and a uv reference share a vertex; normals smoothed over shared vertices
            ck = faces[sel].astype(np.int64) * (1 << 31) + mesh["refs"][sel].astype(np.int64)
            _uk, first, inv = np.unique(ck.reshape(-1), return_index=True, return_inverse=True)
            pts = faces[sel].reshape(-1)[first]
            pos0 = np.asarray(mesh["pos"], np.float32)[pts]
            uv = uvc[sel].reshape(-1, 2)[first]
            idx = inv.reshape(-1, 3).astype(np.int32)
            tri = pos0[idx]
            nf = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nor0 = np.zeros_like(pos0)
            for c in range(3):
                np.add.at(nor0, idx[:, c], nf)
            nor0 /= np.maximum(np.linalg.norm(nor0, axis=1, keepdims=True), 1e-12)
            coll = is_collision(s)
            out.append({"pos": pos0, "nor": nor0, "uv": np.asarray(uv, np.float32), "idx": idx,
                        "texture": "" if coll else s.get("texture", ""),
                        "shader": COLLISION if coll else s.get("shader", "default")})
    return out


def _add_parts(groups, I, k, meshes, M):
    """The meshes (own space) of instance k placed with M into the shared groups; I["parts"] gets them."""
    R, t = M[:3, :3].astype(np.float32), M[3, :3].astype(np.float32)
    for m in meshes:
        pos0 = np.asarray(m["pos"], np.float32)
        nor0 = np.asarray(m["nor"], np.float32)
        idx = np.asarray(m["idx"]).reshape(-1, 3)
        key = (m.get("texture", "") or "", m.get("shader", "") or "default")
        gr = groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "idx": [], "inst": [], "n": 0})
        n0 = gr["n"]
        I["parts"].append({"shader": key, "first": n0, "count": len(pos0), "pos0": pos0, "nor0": nor0, "idx": idx,
                           "uv0": np.asarray(m["uv"], np.float32)})
        gr["pos"].append(pos0 @ R + t)
        gr["nor"].append(nor0 @ R)
        gr["uv"].append(np.asarray(m["uv"], np.float32))
        gr["idx"].append(idx + n0)
        gr["inst"].append(np.full(len(idx), k, np.int32))
        gr["n"] += len(pos0)
        if key[0] and key[0] not in I.setdefault("textures", []):
            I["textures"].append(key[0])


def spawn_strings(ltx, sect):
    """The text values of a spawn object's packet ([sect_spawndata]): where its model name is."""
    d = ltx.get(sect + "_spawndata", {})
    return [v.strip('"') for k, v in d.items() if k.isdigit() and v.startswith('"')]


def load(read_raw, level_rel, progress=None, spawn_model=None):
    """read_raw(path from rawdata) -> bytes or None; level_rel: 'levels/<name>.level'; spawn_model(strings of a spawn
    object's packet) -> (model path, meshes in own space) or None: spawn objects drawn with their models.
    -> {"meshes", "instances", "objects", "missing", "verts", "tris"}"""
    main = read_raw(level_rel)
    if main is None:
        raise ValueError(level_rel + ": not found")
    part_dir = level_rel[:-len(".level")] + "/"
    part = read_raw(part_dir + "scene_object.part")
    if part is None:
        raise ValueError(part_dir + "scene_object.part: not found")
    ltx = sdk.parse_ltx(part.decode("cp1251", "replace"))
    objs = [(k, v) for k, v in ltx.items() if k.startswith("object_") and v.get("clsid", "2") == "2"]
    cache, missing = {}, set()
    groups = {}            # texture/shader -> lists
    instances = []
    for n, (sect, o) in enumerate(objs):
        if progress and n % 50 == 0:
            progress(n, len(objs))
        ref = o.get("reference_name", "").replace("\\", "/")
        if ref not in cache:
            data = read_raw("objects/" + ref + ".object")
            try:
                cache[ref] = object_meshes(sdk.read_object(data)) if data else None
            except Exception:  # noqa: BLE001 - shown as missing
                cache[ref] = None
        ob = cache[ref]
        if ob is None:
            missing.add(ref)
            continue
        f = lambda key, d: [float(x) for x in o.get(key, d).split(",")]  # noqa: E731
        pos, rot, scale = f("position", "0,0,0"), f("rotation", "0,0,0"), f("scale", "1,1,1")
        M = compose(np.array(pos), (rot[1], rot[0], rot[2]), np.array(scale))
        k = len(instances)
        I = {"kind": "sdk", "matrix": M, "matrix0": M.copy(), "parts": [], "id": k, "name": o.get("name", sect),
             "section": sect, "visual": ref, "textures": []}
        _add_parts(groups, I, k, ob, M)
        instances.append(I)
    # lights, glows and way points: small boxes the view can pick and move (saved back into their parts)
    box_v = np.array([[x, y, z] for x in (-.2, .2) for y in (-.2, .2) for z in (-.2, .2)], np.float32)
    box_f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)

    def marker(kind_name, sect, name, pos, part_name, key, extra=None):
        k = len(instances)
        M = compose(np.asarray(pos, np.float64), (0.0, 0.0, 0.0), np.ones(3))
        I = {"kind": "sdk", "marker": kind_name, "matrix": M, "matrix0": M.copy(), "parts": [], "id": k, "name": name,
             "section": sect, "visual": "", "textures": [], "part": part_name, "pos_key": key, **(extra or {})}
        key_ = ("", "marker")
        gr = groups.setdefault(key_, {"pos": [], "nor": [], "uv": [], "idx": [], "inst": [], "n": 0})
        n0 = gr["n"]
        nor0 = box_v / np.linalg.norm(box_v, axis=1, keepdims=True)
        I["parts"].append({"shader": key_, "first": n0, "count": 8, "pos0": box_v, "nor0": nor0, "idx": box_f,
                           "uv0": np.zeros((8, 2), np.float32)})
        gr["pos"].append(box_v + M[3, :3].astype(np.float32))
        gr["nor"].append(nor0)
        gr["uv"].append(np.zeros((8, 2), np.float32))
        gr["idx"].append(box_f + n0)
        gr["inst"].append(np.full(len(box_f), k, np.int32))
        gr["n"] += 8
        instances.append(I)
    markers = {"light": 0, "glow": 0, "way": 0, "spawn": 0, "particles": 0}
    for part_name, kind_name in (("light.part", "light"), ("glow.part", "glow"), ("ps.part", "particles")):
        data = read_raw(part_dir + part_name)
        if not data:
            continue
        for sect, o in sdk.parse_ltx(data.decode("cp1251", "replace")).items():
            if sect.startswith("object_") and "position" in o:
                marker(kind_name, sect, o.get("ref_name", o.get("name", sect)), [float(x) for x in o["position"].split(",")],
                       part_name, "position",
                       {"group": o.get("ref_name", ""), "ps_ref": o.get("ref_name", "")} if kind_name == "particles" else
                       {"light": {k: o.get(k) for k in ("type", "color", "brightness", "range", "light_flags",
                                                        "suu_static")}} if kind_name == "light" else None)
                markers[kind_name] += 1
                if kind_name == "light" and o.get("type", "1") != "3":     # its range: a faint sphere
                    try:
                        rng = float(o.get("range", 0) or 0)
                    except ValueError:
                        rng = 0.0
                    if rng > 0:
                        lk = len(instances) - 1
                        M = compose(np.asarray([float(x) for x in o["position"].split(",")], np.float64),
                                    (0.0, 0.0, 0.0), np.full(3, rng))
                        pv, nv, fv = zones.shape_mesh([("sphere", [0.0, 0.0, 0.0], 1.0)])
                        k = len(instances)
                        J = {"kind": "lamp_range", "matrix": M, "matrix0": M.copy(), "parts": [], "id": k,
                             "name": o.get("name", sect), "visual": "", "textures": [], "zone": "lamp",
                             "owner_id": lk, "zone_r": rng}
                        _add_parts(groups, J, k, [{"pos": pv, "nor": nv, "uv": np.zeros((len(pv), 2), np.float32),
                                                   "idx": fv, "texture": "", "shader": "$zone:lamp"}], M)
                        instances.append(J)
                        instances[lk]["range_id"] = k
    data = read_raw(part_dir + "spawn.part")
    if data:
        ltx = sdk.parse_ltx(data.decode("cp1251", "replace"))
        for sect, o in ltx.items():
            if not sect.startswith("object_") or sect.count("_") != 1 or "position" not in o:
                continue
            section = ltx.get(sect + "_spawndata", {}).get("name", "")
            pos = [float(x) for x in o["position"].split(",")]
            rot = [float(x) for x in o.get("rotation", "0,0,0").split(",")]
            model = spawn_model(spawn_strings(ltx, sect)) if spawn_model else None
            if model is not None:            # the object's model where it will stand in the game
                M = compose(np.asarray(pos, np.float64), (rot[1], rot[0], rot[2]), np.ones(3))
                k = len(instances)
                I = {"kind": "sdk", "marker": "spawn", "matrix": M, "matrix0": M.copy(), "parts": [], "id": k,
                     "name": o.get("name", sect), "section": sect, "visual": model[0], "textures": [],
                     "part": "spawn.part", "pos_key": "position", "group": section, "rot_key": "rotation",
                     "spawndata": dict(ltx.get(sect + "_spawndata", {}))}
                _add_parts(groups, I, k, model[1], M)
                instances.append(I)
                markers["spawn_models"] = markers.get("spawn_models", 0) + 1
            elif zones.shapes_of(ltx.get(sect + "_attached_0", {})):
                # an anomaly, radiation, restrictor ...: its shape as a see-through volume, coloured by kind
                shp = zones.shapes_of(ltx[sect + "_attached_0"])
                kind = zones.kind_of(section, o.get("name", ""))
                M = compose(np.asarray(pos, np.float64), (rot[1], rot[0], rot[2]), np.ones(3))
                pv, nv, fv = zones.shape_mesh(shp)
                k = len(instances)
                I = {"kind": "sdk", "marker": "spawn", "matrix": M, "matrix0": M.copy(), "parts": [], "id": k,
                     "name": o.get("name", sect), "section": sect, "visual": "", "textures": [], "part": "spawn.part",
                     "pos_key": "position", "group": section, "rot_key": "rotation", "zone": kind, "shapes": shp,
                     "zone_r": zones.radius_of(shp), "spawndata": dict(ltx.get(sect + "_spawndata", {}))}
                if kind == "anomal_zone":        # CS / CoP: its layers, anomalies and artefact ways (custom data)
                    from .anomal_zone import custom_data
                    I["custom"] = custom_data(ltx.get(sect + "_spawndata", {}))
                _add_parts(groups, I, k, [{"pos": pv, "nor": nv, "uv": np.zeros((len(pv), 2), np.float32), "idx": fv,
                                           "texture": "", "shader": "$zone:" + kind}], M)
                instances.append(I)
                markers["zones"] = markers.get("zones", 0) + 1
            else:
                marker("spawn", sect, o.get("name", sect), pos, "spawn.part", "position",
                       {"group": section, "spawndata": dict(ltx.get(sect + "_spawndata", {}))})
            markers["spawn"] += 1
    data = read_raw(part_dir + "way.part")
    if data:
        for sect, o in sdk.parse_ltx(data.decode("cp1251", "replace")).items():
            if not sect.startswith("object_"):
                continue
            # the way: shared by its points (links between them by point index)
            wi = {"name": o.get("name", sect), "section": sect, "links": way_links(o), "dirty": False}
            for i in range(int(o.get("wp_count", 0))):
                pos = o.get(f"wp_{i}_pos")
                if pos:
                    marker("way", sect, f"{o.get('name', sect)} · {o.get(f'wp_{i}_name', i)}",
                           [float(x) for x in pos.split(",")], "way.part", f"wp_{i}_pos",
                           {"group": o.get("name", sect), "way_info": wi, "wp": i,
                            "wp_name": o.get(f"wp_{i}_name", f"wp{i:02d}"), "wp_flags": int(o.get(f"wp_{i}_flags", 0) or 0)})
                    markers["way"] += 1
    # sectors: which sectors each static object's meshes belong to (sector.part items: object, mesh)
    sectors = []
    sp = read_raw(part_dir + "sector.part")
    by_obj = {}
    if sp:
        for sect, o in sdk.parse_ltx(sp.decode("cp1251", "replace")).items():
            if not sect.startswith("object_") or sect.count("_") != 1:
                continue
            nm = o.get("name", sect)
            sectors.append({"name": nm, "color": o.get("sector_color", "128,128,128,255")})
            for k in range(int(o.get("items_count", 0) or 0)):
                by_obj.setdefault(o.get(f"item_object_name_{k:04d}", ""), []).append(
                    (o.get(f"item_mesh_name_{k:04d}", ""), nm))
    for I in instances:
        if I.get("kind") == "sdk" and not I.get("marker") and I.get("name") in by_obj:
            I["sector_items"] = by_obj[I["name"]]
            I["sectors"] = sorted({nm for _m, nm in by_obj[I["name"]]})
    # portals: see-through polygons between two sectors (their corners kept around their middle)
    pp = read_raw(part_dir + "portal.part")
    if pp:
        for sect, o in sdk.parse_ltx(pp.decode("cp1251", "replace")).items():
            if not sect.startswith("object_") or sect.count("_") != 1:
                continue
            try:
                V = np.array([[float(x) for x in o[f"vertex_{i:04d}"].split(",")] for i in range(int(o.get("vert_count", 0)))])
            except (KeyError, ValueError):
                continue
            if len(V) < 3:
                continue
            add_portal(instances, groups, V, o.get("sector_front", ""), o.get("sector_back", ""), o.get("name", sect), sect)
            markers["portal"] = markers.get("portal", 0) + 1
    meshes, mesh_of = [], {}
    for key in list(groups):
        gr = groups.pop(key)          # the pieces go as soon as they are joined: big scenes need the memory
        mesh_of[key] = len(meshes)
        m = {"texture": key[0], "shader": key[1]}
        for k_, dt in (("pos", np.float32), ("nor", np.float32), ("uv", np.float32), ("inst", np.int32)):
            m[k_] = np.concatenate(gr.pop(k_)).astype(dt, copy=False)
        big = gr["n"] >= 2 ** 31
        m["idx"] = np.concatenate([np.asarray(x, np.int64 if big else np.int32) for x in gr.pop("idx")])
        meshes.append(m)
    for I in instances:
        I["parts"] = [dict(p, mesh=mesh_of[p["shader"]]) for p in I["parts"]]
    return {"meshes": meshes, "instances": instances, "objects": len(objs), "missing": sorted(missing),
            "models": len([c for c in cache.values() if c]), "markers": markers, "sectors": sectors,
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}


def save_part(part_text, instances, edited, part_name="scene_object.part", deleted=(), remap=None, points=None,
              wp_remap=None):
    """A part file with the moved objects written back: scene objects get position, rotation and scale; lights,
    glows and way points their position (the rest of the file as it was). deleted: sections of objects removed in the
    scene - they go with their sub-sections, the rest are numbered again (object_0 ...) and [main] counts them;
    remap (a dict) gets old section -> new one. points: {way section: point indices removed} (way.part) - a way left
    with none goes as a whole; wp_remap gets (old section, old index) -> new index of the points that stay."""
    from .xform import decompose
    ltx = sdk.parse_ltx(part_text)
    changes = {}
    for k in edited:
        I = instances[k]
        if I.get("kind") != "sdk" or I.get("part", "scene_object.part") != part_name:
            continue
        pos, hpb, scale = decompose(I["matrix"])
        ch = changes.setdefault(I["section"], {})
        if I.get("marker"):
            ch[I["pos_key"]] = sdk.fvec(pos)
            if I.get("marker") != "way":
                ch["position"] = sdk.fvec(pos)
                changes.setdefault(I["section"] + "_attached_0", {})["position"] = sdk.fvec(pos)
            if I.get("rot_key"):                       # spawn objects with a model turn too
                ch[I["rot_key"]] = sdk.fvec((hpb[1], hpb[0], hpb[2]))
                changes.setdefault(I["section"] + "_attached_0", {})["rotation"] = sdk.fvec((hpb[1], hpb[0], hpb[2]))
            ze = I.get("zone_edit")
            if ze and I.get("shapes"):                 # a zone's size, power, artefacts
                att = changes.setdefault(I["section"] + "_attached_0", {})
                spd = changes.setdefault(I["section"] + "_spawndata", {})
                zones.sdk_keys(att, spd, I.get("zone_props"), zones.scaled(I["shapes"], ze.get("scale", 1.0)),
                               ze.get("power"), ze.get("count"))
            se = I.get("spawn_edit")
            sp_ = I.get("spawn_props")
            if se and sp_:                             # custom data, story id, a lamp's light: their typed values
                from .spawn_schema import ini_value
                spd = changes.setdefault(I["section"] + "_spawndata", {})
                if "custom" in se:
                    spd[f"{sp_['ini_i'] + 1:06d}"] = ini_value("s", se["custom"].replace("\r\n", "\n"))
                if "lamp" in se and "lamp_i" in sp_:
                    from .spawner import LAMP_KEYS
                    for key, off, t in LAMP_KEYS:
                        if key in se["lamp"]:
                            spd[f"{sp_['lamp_i'] + off + 1:06d}"] = ini_value(t, se["lamp"][key])
                if "story" in se and "story_i" in sp_:
                    st = se["story"]
                    spd[f"{sp_['story_i'] + 1:06d}"] = ini_value("u32", 0xFFFFFFFF if st is None or st < 0 else int(st))
                I.setdefault("spawndata", {}).update(spd)
            le = I.get("light_edit")
            if le:                                     # a lamp: colour, brightness, range, static
                for key in ("color", "brightness", "range"):
                    if key in le:
                        ch[key] = le[key]
                if "static" in le:
                    fl = int(ltx.get(I["section"], {}).get("light_flags", 2) or 0)
                    fl = (fl | 1) if le["static"] else (fl & ~1)
                    ch["light_flags"] = str(fl)
                    ch["suu_static"] = "on" if le["static"] else "off"
            if ze and ze.get("section"):               # the type: the section in the packet's header
                spd = changes.setdefault(I["section"] + "_spawndata", {})
                cur = ltx.get(I["section"] + "_spawndata", {})
                spd["name"] = ze["section"]
                for key in ("000002", "000001", "000003"):
                    if cur.get(key, "").strip('"') == cur.get("name"):
                        spd[key] = '"' + ze["section"] + '"'
                        break
        else:
            ch.update({"position": sdk.fvec(pos), "rotation": sdk.fvec((hpb[1], hpb[0], hpb[2])), "scale": sdk.fvec(scale)})
    merged = {}
    for sect, items in ltx.items():
        items = dict(items)
        if sect in changes:
            items.update({k: v for k, v in changes[sect].items() if k in items or k == "suu_static"})
        merged[sect] = items
    deleted = set(deleted)
    for sect, idxs in (points or {}).items():
        if sect not in merged or not idxs:
            continue
        r = _drop_way_points(merged[sect], set(idxs))
        if r is None:
            deleted.add(sect)
            continue
        merged[sect], mp = r
        if wp_remap is not None:
            wp_remap.update({(sect, a): b for a, b in mp.items()})
    if deleted:
        merged = _drop_sections(merged, deleted, remap)
    out = sdk.Ltx()
    for sect, items in merged.items():
        for k, v in items.items():
            out.w(sect, k, v)
    return out.bytes()


def portal_mesh(V):
    """A portal's polygon (corners around its middle), both faces. -> mesh"""
    V = np.asarray(V, np.float32)
    n = len(V)
    f = [[0, i, i + 1] for i in range(1, n - 1)]
    f += [[0, i + 1, i] for i in range(1, n - 1)]
    N = np.cross(V[1] - V[0], V[2] - V[0])
    N = N / max(float(np.linalg.norm(N)), 1e-9)
    return {"pos": V, "nor": np.tile(N, (n, 1)).astype(np.float32), "uv": np.zeros((n, 2), np.float32),
            "idx": np.array(f, np.int64), "texture": "", "shader": "$zone:portal"}


def add_portal(instances, groups, V, front, back, name, sect):
    """A portal of the scene: instance (marker "portal") placed at its middle; its corners in its own space."""
    V = np.asarray(V, np.float64)
    c = V.mean(0)
    M = np.eye(4)
    M[3, :3] = c
    k = len(instances)
    I = {"kind": "sdk", "marker": "portal", "matrix": M, "matrix0": M.copy(), "parts": [], "id": k, "name": name,
         "section": sect, "visual": "", "textures": [], "part": "portal.part", "pos_key": "position", "zone": "portal",
         "portal": {"front": front, "back": back, "local": V - c}}
    _add_parts(groups, I, k, [portal_mesh(V - c)], M)
    instances.append(I)
    return I


def portal_world(I):
    """A portal's corners where the scene has it now."""
    loc = np.asarray(I["portal"]["local"], np.float64)
    M = np.asarray(I["matrix"], np.float64)
    return np.c_[loc, np.ones(len(loc))] @ M[:, :3]


def save_portals(part_text, instances):
    """portal.part again from the scene's portals (moved, turned, deleted, made, their sectors changed)."""
    from . import decompile_parts as dp
    head = sdk.parse_ltx(part_text) if part_text else {}
    L = sdk.Ltx()
    for sect, items in head.items():
        if not sect.startswith("object_"):
            for k, v in items.items():
                if not (sect == "main" and k == "objects_count"):
                    L.w(sect, k, v)
    n = 0
    placed = []
    for I in instances:
        if I.get("marker") != "portal" or I.get("deleted"):
            continue
        p = I["portal"]
        sect = f"object_{n}"
        V = portal_world(I)
        dp._custom(L, sect, dp.CLS_PORTAL, f"portal_{n}")
        L.w(sect, "version", 0x10)
        L.w(sect, "sector_front", p["front"])
        L.w(sect, "sector_back", p["back"])
        L.w(sect, "vert_count", len(V))
        for i, v in enumerate(V):
            L.w(sect, f"vertex_{i:04d}", sdk.fvec(v))
        placed.append((I, sect, f"portal_{n}"))
        n += 1
    if "main" not in head:
        L.w("main", "version", 0)
    L.w("main", "objects_count", n)
    return L.text(), placed


def save_sectors(part_text, instances, new_sectors=()):
    """sector.part with the objects whose sector changed in the scene moved to it (all their meshes), and the
    sectors made in the scene added."""
    import random
    ltx = sdk.parse_ltx(part_text) if part_text else {}
    moved = {I["name"]: I["sector_edit"] for I in instances if I.get("sector_edit") and I.get("sector_items")}
    items = {}
    order = []
    for sect, o in ltx.items():
        if sect.startswith("object_") and sect.count("_") == 1:
            nm = o.get("name", sect)
            order.append((sect, nm))
            items[nm] = [(o.get(f"item_object_name_{k:04d}", ""), o.get(f"item_mesh_name_{k:04d}", ""))
                         for k in range(int(o.get("items_count", 0) or 0))]
    for nm in new_sectors:
        if nm not in items:
            items[nm] = []
            order.append((None, nm))
    for obj, target in moved.items():
        meshes = [m for lst in items.values() for o_, m in lst if o_ == obj]
        for nm in items:
            items[nm] = [(o_, m) for o_, m in items[nm] if o_ != obj]
        items.setdefault(target, [])
        if not any(nm == target for _s, nm in order):
            order.append((None, target))
        items[target] += [(obj, m) for m in meshes]
    L = sdk.Ltx()
    for sect, it in ltx.items():
        if not sect.startswith("object_"):
            for k, v in it.items():
                if not (sect == "main" and k == "objects_count"):
                    L.w(sect, k, v)
    rng = random.Random(len(order))
    for n, (sect, nm) in enumerate(order):
        new = f"object_{n}"
        src = ltx.get(sect, {}) if sect else {}
        for k, v in (src or {"clsid": "8", "co_flags": "0", "name": nm, "position": "0.000000,0.000000,0.000000",
                             "rotation": "0.000000,0.000000,0.000000", "scale": "1.000000,1.000000,1.000000",
                             "version": "18", "sector_color": f"{rng.randint(60, 230)},{rng.randint(60, 230)},"
                                                             f"{rng.randint(60, 230)},255", "default": "off"}).items():
            if k.startswith("item_") or k in ("items_count", "change_map_to_idx"):
                continue
            L.w(new, k, v)
        L.w(new, "items_count", len(items[nm]))
        for k, (o_, m) in enumerate(items[nm]):
            L.w(new, f"item_object_name_{k:04d}", o_)
            L.w(new, f"item_mesh_name_{k:04d}", m)
        L.w(new, "change_map_to_idx", (src or {}).get("change_map_to_idx", "255"))
    if "main" not in ltx:
        L.w("main", "version", 0)
    L.w("main", "objects_count", len(order))
    return L.text()


def way_links(o):
    """A way.part object's links -> {from point: [(to point, weight)]}."""
    out = {}
    for k, v in o.items():
        m = re.match(r"^link_wp_\s*(\d+)_\s*(\d+)$", k)
        if m:
            try:
                b, w = v.split(",")
                out.setdefault(int(m.group(1)), []).append((int(float(b)), float(w)))
            except ValueError:
                continue
    return out


def scene_ways(instances):
    """The ways of the scene from their points (way markers with way_info): [{"info", "points": [instance ids, by
    point order], "path": {"name", "points": [(name, pos, flags)], "edges": [(a, b, w)]}}] - deleted points out (the
    links around them joined), the rest numbered from 0."""
    by = {}
    for k, I in enumerate(instances):
        wi = I.get("way_info")
        if wi is not None and I.get("marker") == "way":
            by.setdefault(id(wi), (wi, []))[1].append(k)
    out = []
    for wi, ks in by.values():
        ks.sort(key=lambda k: instances[k]["wp"])
        alive = [k for k in ks if not instances[k].get("deleted")]
        raw = {a: list(lst) for a, lst in wi["links"].items()}
        for k in ks:                                   # a -> gone -> c becomes a -> c
            if not instances[k].get("deleted"):
                continue
            g = instances[k]["wp"]
            outs = [(b, w) for b, w in raw.get(g, []) if b != g]
            for a in list(raw):
                if a != g and any(b == g for b, _w in raw[a]):
                    raw[a] = [(b, w) for b, w in raw[a] if b != g] + [(c, w) for c, w in outs
                                                                      if c != a and all(c != b for b, _w in raw[a])]
            raw.pop(g, None)
        new_of = {instances[k]["wp"]: j for j, k in enumerate(alive)}
        edges = [(new_of[a], new_of[b], w) for a, lst in sorted(raw.items()) for b, w in lst
                 if a in new_of and b in new_of]
        pts = [(instances[k].get("wp_name", f"wp{j:02d}"), tuple(float(x) for x in np.asarray(instances[k]["matrix"])[3, :3]),
                int(instances[k].get("wp_flags", 0))) for j, k in enumerate(alive)]
        out.append({"info": wi, "points": alive, "all": ks, "path": {"name": wi["name"], "points": pts, "edges": edges}})
    return out


def save_ways(part_text, instances, edited):
    """way.part again: the ways whose points were moved, added, deleted or linked (or that are new) written from
    the scene, the others as they were; sections numbered again. -> (text, [(way, new section)])"""
    from . import decompile_parts as dp
    ltx = sdk.parse_ltx(part_text) if part_text else {}
    ways = scene_ways(instances)
    dirty = {id(w["info"]) for w in ways if w["info"].get("dirty") or w["info"].get("section") is None
             or any(k in edited or instances[k].get("deleted") for k in w["all"])}
    by_sect = {w["info"]["section"]: w for w in ways if w["info"].get("section")}
    L = sdk.Ltx()
    for sect, items in ltx.items():                # [main] and the rest of the head as they were
        if not sect.startswith("object_"):
            for k, v in items.items():
                if not (sect == "main" and k == "objects_count"):
                    L.w(sect, k, v)
    n, placed = 0, []
    order = [s_ for s_ in ltx if s_.startswith("object_") and s_.count("_") == 1]
    for sect in order:
        w = by_sect.get(sect)
        if w is not None and id(w["info"]) in dirty:
            if not w["points"]:
                continue                               # no point left: the way goes
            new = f"object_{n}"
            dp.way_object(L, new, {"name": w["path"]["name"], "ids": list(range(len(w["points"]))),
                                   "points": [(nm, pos, fl, 0, 0) for nm, pos, fl in w["path"]["points"]],
                                   "edges": w["path"]["edges"]})
        else:
            new = f"object_{n}"
            for k, v in ltx[sect].items():
                L.w(new, k, v)
        if w is not None:
            placed.append((w, new))
        n += 1
    for w in ways:                                 # new ways
        if w["info"].get("section") is None and w["points"]:
            new = f"object_{n}"
            dp.way_object(L, new, {"name": w["path"]["name"], "ids": list(range(len(w["points"]))),
                                   "points": [(nm, pos, fl, 0, 0) for nm, pos, fl in w["path"]["points"]],
                                   "edges": w["path"]["edges"]})
            placed.append((w, new))
            n += 1
    if "main" not in ltx:
        L.w("main", "version", 0)
    L.w("main", "objects_count", n)
    t = L.text()
    return (t.decode("cp1251", "replace") if isinstance(t, bytes) else t), placed


def after_ways_saved(instances, placed):
    """The scene's way points numbered as written: section, point index, pos_key; links kept with them."""
    for w, sect in placed:
        wi = w["info"]
        new_of = {instances[k]["wp"]: j for j, k in enumerate(w["points"])}
        wi["links"] = {}
        for a, b, wt in w["path"]["edges"]:
            wi["links"].setdefault(a, []).append((b, wt))
        wi["section"], wi["dirty"] = sect, False
        for k in w["points"]:
            I = instances[k]
            I["wp"] = new_of[I["wp"]]
            I["section"], I["pos_key"] = sect, f"wp_{I['wp']}_pos"
        for k in w["all"]:
            if instances[k].get("deleted"):
                instances[k]["gone"] = True


def _drop_way_points(items, gone):
    """A way.part object without the points gone: wp_N keys and links numbered again. -> (items, old -> new index)
    or None when no point is left."""
    import re as _re
    n = int(items.get("wp_count", 0) or 0)
    keep = [i for i in range(n) if i not in gone]
    if not keep:
        return None
    new_of = {o: j for j, o in enumerate(keep)}
    rx_wp = _re.compile(r"^wp_(\d+)_(\w+)$")
    rx_ln = _re.compile(r"^link_wp_\s*(\d+)_\s*(\d+)$")
    raw = {}
    for k, v in items.items():
        m = rx_ln.match(k)
        if m:
            try:
                b, w = v.split(",")
                raw.setdefault(int(m.group(1)), []).append((int(float(b)), w.strip()))
            except ValueError:
                continue
    for g in sorted(gone):                       # a -> gone -> c becomes a -> c: the way stays connected
        outs = [(b, w) for b, w in raw.get(g, []) if b != g]
        for a in list(raw):
            if a == g:
                continue
            if any(b == g for b, _w in raw[a]):
                raw[a] = [(b, w) for b, w in raw[a] if b != g] + [(c, w) for c, w in outs
                                                                  if c != a and all(c != b for b, _w in raw[a])]
        raw.pop(g, None)
    links = {}
    for a, lst in raw.items():
        for b, w in lst:
            if a in new_of and b in new_of:
                links.setdefault(new_of[a], []).append((new_of[b], w))
    out, wp_done, ln_done = {}, False, False
    for k, v in items.items():
        if rx_wp.match(k):
            if not wp_done:
                wp_done = True
                for j, o in enumerate(keep):
                    for kk, vv in items.items():
                        m = rx_wp.match(kk)
                        if m and int(m.group(1)) == o:
                            out[f"wp_{j}_{m.group(2)}"] = vv
            continue
        if rx_ln.match(k):
            if not ln_done:
                ln_done = True
                for a in sorted(links):
                    for c, (b, w) in enumerate(links[a]):
                        out[f"link_wp_{a:4d}_{c:4d}"] = f"{float(b):f},{w}"
            continue
        out[k] = v
    if not ln_done and links:
        for a in sorted(links):
            for c, (b, w) in enumerate(links[a]):
                out[f"link_wp_{a:4d}_{c:4d}"] = f"{float(b):f},{w}"
    out["wp_count"] = str(len(keep))
    if "position" in out:
        out["position"] = out.get("wp_0_pos", out["position"])
    return out, new_of


def _drop_sections(ltx, gone, remap=None):
    """object_N sections (and object_N_*) out; the rest renumbered in order."""
    import re as _re
    rx = _re.compile(r"^object_(\d+)(_.*)?$")
    order = sorted({int(m.group(1)) for m in (rx.match(k) for k in ltx) if m})
    gone_n = {int(rx.match(g).group(1)) for g in gone if rx.match(g)}
    new_of = {}
    for n in order:
        if n not in gone_n:
            new_of[n] = len(new_of)
    if remap is not None:
        remap.update({f"object_{a}": f"object_{b}" for a, b in new_of.items()})
    out = {}
    for sect, items in ltx.items():
        m = rx.match(sect)
        if m is None:
            out[sect] = dict(items)
            continue
        n = int(m.group(1))
        if n in gone_n:
            continue
        out[f"object_{new_of[n]}{m.group(2) or ''}"] = dict(items)
    if "main" in out and "objects_count" in out["main"]:
        out["main"]["objects_count"] = str(len(new_of))
    return out


def read_ai_part(data):
    """ai_map.part (binary) -> node positions (n, 3), in the old and the IX-Ray layout."""
    import struct
    top = sdk.chunks(data)
    if 0x800D not in top:
        raise ValueError("not an ai_map.part")
    o, s = top[0x800D]
    body = sdk.chunks(data, o, o + s)
    box = struct.unpack_from("<6f", data, body[3][0])
    cell = struct.unpack_from("<f", data, body[4][0])[0]
    if 6 in body:
        rec_t, p = np.dtype([("l", "u1", 12), ("plane", "<u2"), ("x", "<i2"), ("y", "<u2"), ("z", "<i2"), ("fl", "u1")]), body[6][0]
    else:
        rec_t, p = np.dtype([("l", "<u4", 4), ("plane", "<u2"), ("x", "<i2"), ("y", "<u2"), ("z", "<i2"), ("fl", "u1")]), body[0x11][0]
    n = struct.unpack_from("<I", data, p)[0]
    rec = np.frombuffer(data, rec_t, n, p + 4)
    return np.stack([rec["x"] * cell, rec["y"] / 65535.0 * (box[4] - box[1]) + box[1], rec["z"] * cell], 1).astype(np.float32)
