"""An X-Ray SDK scene (rawdata/levels/<name>.level + scene_object.part + rawdata/objects/*.object) as meshes and
placed instances for the 3D view: every scene object is an instance that can be selected and moved."""
import numpy as np

from . import sdk
from .xform import compose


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
            idx = inv.reshape(-1, 3).astype(np.int64)
            tri = pos0[idx]
            nf = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nor0 = np.zeros_like(pos0)
            for c in range(3):
                np.add.at(nor0, idx[:, c], nf)
            nor0 /= np.maximum(np.linalg.norm(nor0, axis=1, keepdims=True), 1e-12)
            out.append({"pos": pos0, "nor": nor0, "uv": np.asarray(uv, np.float32), "idx": idx,
                        "texture": s.get("texture", ""), "shader": s.get("shader", "default")})
    return out


def _add_parts(groups, I, k, meshes, M):
    """The meshes (own space) of instance k placed with M into the shared groups; I["parts"] gets them."""
    R, t = M[:3, :3].astype(np.float32), M[3, :3].astype(np.float32)
    for m in meshes:
        pos0 = np.asarray(m["pos"], np.float32)
        nor0 = np.asarray(m["nor"], np.float32)
        idx = np.asarray(m["idx"], np.int64).reshape(-1, 3)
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
                       {"group": o.get("ref_name", ""), "ps_ref": o.get("ref_name", "")} if kind_name == "particles" else None)
                markers[kind_name] += 1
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
                     "part": "spawn.part", "pos_key": "position", "group": section, "rot_key": "rotation"}
                _add_parts(groups, I, k, model[1], M)
                instances.append(I)
                markers["spawn_models"] = markers.get("spawn_models", 0) + 1
            else:
                marker("spawn", sect, o.get("name", sect), pos, "spawn.part", "position", {"group": section})
            markers["spawn"] += 1
    data = read_raw(part_dir + "way.part")
    if data:
        for sect, o in sdk.parse_ltx(data.decode("cp1251", "replace")).items():
            if not sect.startswith("object_"):
                continue
            for i in range(int(o.get("wp_count", 0))):
                pos = o.get(f"wp_{i}_pos")
                if pos:
                    marker("way", sect, f"{o.get('name', sect)} · {o.get(f'wp_{i}_name', i)}",
                           [float(x) for x in pos.split(",")], "way.part", f"wp_{i}_pos", {"group": o.get("name", sect)})
                    markers["way"] += 1
    meshes, mesh_of = [], {}
    for key, gr in groups.items():
        mesh_of[key] = len(meshes)
        meshes.append({"pos": np.concatenate(gr["pos"]).astype(np.float32), "nor": np.concatenate(gr["nor"]).astype(np.float32),
                       "uv": np.concatenate(gr["uv"]).astype(np.float32), "idx": np.concatenate(gr["idx"]),
                       "inst": np.concatenate(gr["inst"]), "texture": key[0], "shader": key[1]})
    for I in instances:
        I["parts"] = [dict(p, mesh=mesh_of[p["shader"]]) for p in I["parts"]]
    return {"meshes": meshes, "instances": instances, "objects": len(objs), "missing": sorted(missing),
            "models": len([c for c in cache.values() if c]), "markers": markers,
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}


def save_part(part_text, instances, edited, part_name="scene_object.part"):
    """A part file with the moved objects written back: scene objects get position, rotation and scale; lights,
    glows and way points their position (the rest of the file as it was)."""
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
        else:
            ch.update({"position": sdk.fvec(pos), "rotation": sdk.fvec((hpb[1], hpb[0], hpb[2])), "scale": sdk.fvec(scale)})
    out = sdk.Ltx()
    for sect, items in ltx.items():
        items = dict(items)
        if sect in changes:
            items.update({k: v for k, v in changes[sect].items() if k in items})
        for k, v in items.items():
            out.w(sect, k, v)
    return out.bytes()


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
