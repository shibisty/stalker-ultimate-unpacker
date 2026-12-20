"""The rest of a decompiled scene, part by part (the formats of the SDK 0.7 / IX-Ray level editor):

* light.part   - the level's lights (level chunk 6: only what the compiled level keeps, the lights also used at run
                 time; lights that only lit the lightmaps are gone with the build)
* glow.part    - glows (chunk 7)
* sector.part  - sectors (chunk 8), each made of its decompiled sector object
* portal.part  - portals between sectors (chunk 4)
* way.part     - patrol paths of the level (all.spawn: the ones whose points lie on its graph points)
* ai_map.part  - the AI map (binary, from level.ai; the old format with 24-bit links that both SDKs read)"""
import struct

import numpy as np

from . import sdk
from .ogf import chunks as ogf_chunks

CLS_GLOW, CLS_LIGHT, CLS_WAY, CLS_SECTOR, CLS_PORTAL, CLS_AIMAP = 1, 3, 7, 8, 9, 13
D3D_POINT, D3D_SPOT, D3D_DIRECTIONAL = 1, 2, 3
FL_AFFECT_STATIC, FL_AFFECT_DYNAMIC = 1, 2


def _custom(L, sect, clsid, name, pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    L.w(sect, "clsid", clsid)
    L.w(sect, "co_flags", 0)
    L.w(sect, "name", name)
    L.w(sect, "position", sdk.fvec(pos))
    L.w(sect, "rotation", sdk.fvec(rot))
    L.w(sect, "scale", sdk.fvec(scale))


def _cstr(b, p):
    e = b.index(b"\0", p)
    return b[p:e].decode("cp1251", "replace"), e + 1


def light_object(L, sect, name, pos, rot=(0.0, 0.0, 0.0), typ=D3D_POINT, color=(1.0, 1.0, 1.0), brightness=1.0,
                 rng=8.0, att=(1.0, 0.0, 0.0), cone=0.0, control=0, flags=None):
    """One lamp as a light.part object."""
    _custom(L, sect, CLS_LIGHT, name, pos, rot)
    L.w(sect, "version", 0x11)
    L.w(sect, "type", typ)
    L.w(sect, "color", ",".join(f"{c:f}" for c in (*color[:3], 1.0)))
    L.w(sect, "brightness", f"{brightness:f}")
    L.w(sect, "range", f"{rng:f}")
    L.w(sect, "attenuation0", f"{att[0]:f}")
    L.w(sect, "attenuation1", f"{att[1]:f}")
    L.w(sect, "attenuation2", f"{att[2]:f}")
    L.w(sect, "cone", f"{cone:f}")
    L.w(sect, "virtual_size", "0.000000")
    L.w(sect, "use_in_d3d", "on")
    L.w(sect, "light_flags", FL_AFFECT_DYNAMIC | FL_AFFECT_STATIC if flags is None else flags)
    L.w(sect, "light_control", control)
    L.w(sect, "anim_ref_name", "")
    L.w(sect, "fallof_texture", "")


def glow_object(L, sect, name, pos, radius=1.0, shader="effects\\glow", texture=""):
    _custom(L, sect, CLS_GLOW, name, pos)
    L.w(sect, "version", 0x12)
    L.w(sect, "radius", f"{radius:f}")
    L.w(sect, "shader_name", shader)
    L.w(sect, "texture_name", texture)
    L.w(sect, "flags", 0)


def lamp_key(r, nd=4):
    """What makes a chunk-6 record the lamp it is: controller, type, colour, place, direction, range, attenuation,
    cone. The rest (diffuse alpha, specular, ambient, falloff) is whatever xrLC's memory held. -> tuple"""
    ci = struct.unpack_from("<II", r, 0)
    fl = struct.unpack_from("<3f", r, 8) + struct.unpack_from("<7f", r, 56) + struct.unpack_from("<5f", r, 88)
    return ci + tuple(round(v, nd) for v in fl)


def lights(level_data, g):
    """chunk 6: u32 controller + D3DLIGHT9 (type, diffuse, specular, ambient, position, direction, range, falloff,
    attenuation 0-2, theta, phi) -> light.part"""
    top = ogf_chunks(level_data)
    L = sdk.part_ltx(g)
    n = 0
    controls = {"$static": 0, "$hemi": 1, "$sun": 2}
    b = top.get(6, b"")
    rest = [b[q:q + 108] for q in range(0, len(b) - 107, 108)
            if struct.unpack_from("<I", b, q + 4)[0] != D3D_DIRECTIONAL]
    first = {}                                # xrLC wrote each lamp twice (SoC escape: 40 records, 20 lamps)
    twins = {}
    for i, r in enumerate(rest):
        k = lamp_key(r)
        if k in first:
            twins.setdefault(first[k], []).append(i)
        else:
            first[k] = i
    ri = -1
    for q in range(0, len(b) - 107, 108):
        ctl, typ = struct.unpack_from("<II", b, q)
        diffuse = struct.unpack_from("<4f", b, q + 8)
        pos = struct.unpack_from("<3f", b, q + 56)
        d = np.array(struct.unpack_from("<3f", b, q + 68), np.float64)
        rng, _falloff, a0, a1, a2, _theta, phi = struct.unpack_from("<7f", b, q + 80)
        if typ == D3D_DIRECTIONAL:
            continue                       # the sun: the level's weather has it
        ri += 1
        if first.get(lamp_key(rest[ri]), ri) != ri:
            continue                       # the same lamp again: one object, its records in suu_twins
        sect = f"object_{n}"
        # direction -> heading / pitch (a spot points along its matrix's k axis)
        h = float(np.arctan2(-d[0], d[2])) if np.linalg.norm(d[[0, 2]]) > 1e-6 else 0.0
        p = float(np.arcsin(np.clip(d[1], -1, 1))) if np.linalg.norm(d) > 1e-6 else 0.0
        light_object(L, sect, f"light_{ri}", pos, (p, h, 0.0), typ, diffuse[:3], 1.0, rng, (a0, a1, a2), phi, ctl)
        if ri in twins:
            L.w(sect, "suu_twins", ",".join(str(t) for t in twins[ri]))
        if ctl not in controls.values():
            controls[f"control_{ctl}"] = ctl
        n += 1
    L.w("main", "objects_count", n)
    L.w("main", "version", 0)
    L.w("main", "flags", 0)
    L.w("main", "sun_shadow_dir", "0.000000,0.000000")
    L.w("main", "lcontrol_last_idx", max(controls.values()) + 1)
    for name, i in controls.items():
        L.w("lcontrols", name, i)
    return L, n


def lights_chunk(old6, part_text):
    """Level chunk 6 again from light.part: the sun as it was, then each light of the part - the record it was
    decompiled from (light_N: the N-th one that is not the sun) with the part's place, direction, colour, range and
    attenuation. Lights deleted in the scene are not in the part any more.

    The original levels hold each lamp twice (identical records). A light decompiled now is one object with the
    other record's number in suu_twins and is written once per record. A part decompiled before that has two
    objects for such a lamp: a change made to either goes to both, and deleting either deletes the lamp. -> bytes"""
    recs = [old6[q:q + 108] for q in range(0, len(old6) - 107, 108)] if old6 else []
    suns = [r for r in recs if struct.unpack_from("<I", r, 4)[0] == D3D_DIRECTIONAL]
    rest = [r for r in recs if struct.unpack_from("<I", r, 4)[0] != D3D_DIRECTIONAL]
    if not part_text:
        return old6 or b""
    vec = lambda v: [float(x) for x in v.split(",")]  # noqa: E731
    built = []                                    # [(record index or -1, bytes, twins)]
    for sect, o in sdk.parse_ltx(part_text).items():
        if not sect.startswith("object_") or sect.count("_") != 1 or "position" not in o:
            continue
        nm = o.get("name", "")
        i = int(nm.split("_")[1]) if nm.startswith("light_") and nm.split("_")[1].isdigit() else -1
        if 0 <= i < len(rest):
            r = bytearray(rest[i])
        else:                                     # a light the compiled level did not have: from the part alone
            i = -1
            r = bytearray(108)
            struct.pack_into("<II", r, 0, int(o.get("light_control", 0) or 0), int(o.get("type", D3D_POINT) or D3D_POINT))
            struct.pack_into("<f", r, 20, 1.0)
        try:
            struct.pack_into("<3f", r, 56, *vec(o["position"]))
            p_, h_, _b = vec(o.get("rotation", "0,0,0"))
            struct.pack_into("<3f", r, 68, -np.sin(h_) * np.cos(p_), np.sin(p_), np.cos(h_) * np.cos(p_))
            if "color" in o:
                c = vec(o["color"])
                br = float(o.get("brightness", 1) or 1)
                struct.pack_into("<3f", r, 8, c[0] * br, c[1] * br, c[2] * br)     # its alpha as it was
            for key, at in (("range", 80), ("attenuation0", 88), ("attenuation1", 92), ("attenuation2", 96), ("cone", 104)):
                if key in o:
                    struct.pack_into("<f", r, at, float(o[key]))
        except (ValueError, KeyError, IndexError):
            pass
        tw = [int(t) for t in str(o.get("suu_twins", "")).split(",") if t.strip().isdigit()] if i >= 0 else []
        built.append([i, bytes(r), tw])
    # an older part: identical records as separate objects -> keep them the same lamp
    groups = {}
    for k, r in enumerate(rest):
        groups.setdefault(lamp_key(r), []).append(k)
    by_rec = {b[0]: b for b in built if b[0] >= 0}
    drop = set()
    for members in groups.values():
        if len(members) < 2 or any(m in b[2] for b in built for m in members):
            continue
        here = [by_rec[m] for m in members if m in by_rec]
        if len(here) < len(members):              # one of them deleted: the lamp is deleted
            drop.update(m for m in members)
            continue
        changed = [b for b in here if lamp_key(b[1], 3) != lamp_key(rest[b[0]], 3)]
        if changed:
            for b in here:
                b[1] = changed[0][1]
    out = list(suns)
    for i, r, tw in built:
        if i in drop:
            continue
        out.extend([r] * (1 + len([t for t in tw if 0 <= t < len(rest)])))
    return b"".join(out)


def glows_chunk(old7, part_text):
    """Level chunk 7 again from glow.part: glow_N is the N-th record (its shader kept), with the part's place and
    radius; glows deleted in the scene are not in the part. -> bytes"""
    recs = [old7[q:q + 18] for q in range(0, len(old7) - 17, 18)] if old7 else []
    if not part_text:
        return old7 or b""
    out = []
    for sect, o in sdk.parse_ltx(part_text).items():
        if not sect.startswith("object_") or sect.count("_") != 1 or "position" not in o:
            continue
        nm = o.get("name", "")
        i = int(nm.split("_")[1]) if nm.startswith("glow_") and nm.split("_")[1].isdigit() else -1
        if 0 <= i < len(recs):
            r = bytearray(recs[i])
        elif recs:                                # a new glow: the shader of the level's first one
            r = bytearray(recs[0])
        else:
            continue
        try:
            struct.pack_into("<3f", r, 0, *[float(x) for x in o["position"].split(",")])
            struct.pack_into("<f", r, 12, float(o.get("radius", struct.unpack_from("<f", r, 12)[0])))
        except ValueError:
            pass
        out.append(bytes(r))
    return b"".join(out)


def glows(level_data, shaders, g):
    """chunk 7: vec3 position, float radius, u16 shader (index into the level's shaders) -> glow.part"""
    from .level import split_shader
    top = ogf_chunks(level_data)
    L = sdk.part_ltx(g)
    b = top.get(7, b"")
    n = 0
    for q in range(0, len(b) - 17, 18):
        pos = struct.unpack_from("<3f", b, q)
        rad = struct.unpack_from("<f", b, q + 12)[0]
        si = struct.unpack_from("<H", b, q + 16)[0]
        sh, tex, _lm = split_shader(shaders[si] if si < len(shaders) else "")
        sect = f"object_{n}"
        _custom(L, sect, CLS_GLOW, f"glow_{n}", pos)
        L.w(sect, "version", 0x12)
        L.w(sect, "radius", f"{rad:f}")
        L.w(sect, "shader_name", sh or "effects\\glow")
        L.w(sect, "texture_name", tex)
        L.w(sect, "flags", 0)
        n += 1
    L.w("main", "objects_count", n)
    L.w("main", "glow_tool_version", 0)
    L.w("main", "flags", 0)
    return L, n


def sectors_portals(level_data, sector_objects, g):
    """chunk 8: sectors {1: u16 portals, 2: u32 root visual}; chunk 4: portals {u16 front, u16 back, Fvector[6],
    u32 count}. sector_objects: sector index -> [(scene object, mesh)] that make it (or one object name)."""
    from .level import chunk_list
    top = ogf_chunks(level_data)
    S = sdk.part_ltx(g)
    rng = np.random.default_rng(1)
    secs = chunk_list(top[8]) if 8 in top else []
    names = {}
    n = 0
    for si in range(len(secs)):
        if si not in sector_objects:
            continue
        sect = f"object_{n}"
        name = f"sector_{si}"
        names[si] = name
        _custom(S, sect, CLS_SECTOR, name)
        S.w(sect, "version", 0x12)
        r, gg, bb = (int(x) for x in rng.integers(60, 230, 3))
        S.w(sect, "sector_color", f"{r},{gg},{bb},255")
        S.w(sect, "default", "off")
        items = sector_objects[si]
        if isinstance(items, str):             # one object per sector (its mesh "sector")
            items = [(items, "sector")]
        S.w(sect, "items_count", len(items))
        for k, (obj, mesh) in enumerate(items):
            S.w(sect, f"item_object_name_{k:04d}", obj)
            S.w(sect, f"item_mesh_name_{k:04d}", mesh)
        S.w(sect, "change_map_to_idx", 255)
        n += 1
    S.w("main", "objects_count", n)
    S.w("main", "version", 0)
    S.w("main", "flags", 0)
    P = sdk.part_ltx(g)
    b = top.get(4, b"")
    m = 0
    for q in range(0, len(b) - 79, 80):
        front, back = struct.unpack_from("<HH", b, q)
        verts = np.frombuffer(b, "<f4", 18, q + 4).reshape(6, 3)
        cnt = struct.unpack_from("<I", b, q + 76)[0]
        if cnt < 3 or front not in names or back not in names:
            continue
        sect = f"object_{m}"
        _custom(P, sect, CLS_PORTAL, f"portal_{m}")
        P.w(sect, "version", 0x10)
        P.w(sect, "sector_front", names[front])
        P.w(sect, "sector_back", names[back])
        P.w(sect, "vert_count", cnt)
        for i in range(cnt):
            P.w(sect, f"vertex_{i:04d}", sdk.fvec(verts[i]))
        m += 1
    P.w("main", "objects_count", m)
    P.w("main", "version", 0)
    P.w("main", "flags", 0)
    return S, n, P, m


def patrol_paths(allspawn):
    """all.spawn chunk 3 -> [{"name", "points": [(name, pos, flags, node, gv)], "edges": [(a, b, weight)]}]"""
    out = []
    top = {c: (o, s) for c, o, s in sdk.chunk_list(allspawn)}
    if 3 not in top:
        return out
    o, s = top[3]
    lvl = {c: (o2, s2) for c, o2, s2 in sdk.chunk_list(allspawn, o, o + s)}
    if 1 not in lvl:
        return out
    o, s = lvl[1]
    for _c, po, ps in sdk.chunk_list(allspawn, o, o + s):
        ch = {c: (o2, s2) for c, o2, s2 in sdk.chunk_list(allspawn, po, po + ps)}
        if 0 not in ch or 1 not in ch:
            continue
        name = _cstr(allspawn, ch[0][0])[0]
        gch = {c: (o2, s2) for c, o2, s2 in sdk.chunk_list(allspawn, ch[1][0], ch[1][0] + ch[1][1])}
        pts, edges = {}, []
        if 1 in gch:
            for _c3, vo, vs in sdk.chunk_list(allspawn, gch[1][0], gch[1][0] + gch[1][1]):
                vch = {c: (o2, s2) for c, o2, s2 in sdk.chunk_list(allspawn, vo, vo + vs)}
                if 0 not in vch or 1 not in vch:
                    continue
                vid = struct.unpack_from("<I", allspawn, vch[0][0])[0]
                q = vch[1][0]
                pn, q = _cstr(allspawn, q)
                pos = struct.unpack_from("<3f", allspawn, q)
                flags, node = struct.unpack_from("<II", allspawn, q + 12)
                gv = struct.unpack_from("<H", allspawn, q + 20)[0]
                pts[vid] = (pn, pos, flags, node, gv)
        if 2 in gch:
            q, end = gch[2][0], gch[2][0] + gch[2][1]
            while q + 8 <= end:
                vid, ne = struct.unpack_from("<II", allspawn, q)
                q += 8
                for _ in range(ne):
                    to, w = struct.unpack_from("<If", allspawn, q)
                    q += 8
                    edges.append((vid, to, w))
        order = sorted(pts)
        out.append({"name": name, "points": [pts[v] for v in order], "ids": order, "edges": edges})
    return out


def way_object(L, sect, p):
    """One patrol path {"name", "points": [(name, pos, flags, node, gv)], "ids", "edges"} as a way.part object."""
    _custom(L, sect, CLS_WAY, p["name"], p["points"][0][1])
    L.w(sect, "version", 0x13)
    L.w(sect, "wp_count", len(p["points"]))
    index = {v: i for i, v in enumerate(p["ids"])}
    for i, (pn, pos, flags, _node, _gv) in enumerate(p["points"]):
        L.w(sect, f"wp_{i}_pos", sdk.fvec(pos))
        L.w(sect, f"wp_{i}_flags", flags)
        L.w(sect, f"wp_{i}_selected", "off")
        L.w(sect, f"wp_{i}_name", pn)
    links = {}
    for a, b, w in p["edges"]:
        if a in index and b in index:
            links.setdefault(index[a], []).append((index[b], w))
    for a in sorted(links):
        for k, (b, w) in enumerate(links[a]):
            L.w(sect, f"link_wp_{a:4d}_{k:4d}", f"{float(b):f},{w:f}")
    L.w(sect, "type", 0)


def ways(paths, on_level, g):
    """Patrol paths -> way.part. on_level(path) tells which belong to this level."""
    L = sdk.part_ltx(g)
    n = 0
    for p in paths:
        if not p["points"] or not on_level(p):
            continue
        way_object(L, f"object_{n}", p)
        n += 1
    L.w("main", "objects_count", n)
    L.w("main", "version", 0)
    return L, n


def ai_map(ai, g):
    """level.ai -> ai_map.part (binary): GUID chunk 0x7000, tool data 0x8000 + 13: version 2, flags, box, params
    {patch size, test height, can up, can down}, nodes (old format: 3-byte links, u16 plane, s16 x / u16 y / s16 z
    in cells and the box's height, u8 flags)."""
    from .ai_map import NONE
    n = ai.count
    lo = ai.lo.astype(np.float64)
    hi_y = float(lo[1] + ai.size_y)
    P = ai.positions().astype(np.float64)
    rec = np.zeros(n, np.dtype([("l", "u1", 12), ("plane", "<u2"), ("x", "<i2"), ("y", "<u2"), ("z", "<i2"), ("fl", "u1")]))
    L = np.where(ai.links == NONE, 0xFFFFFF, ai.links).astype(np.uint32)
    for k in range(4):
        for j in range(3):
            rec["l"][:, k * 3 + j] = (L[:, k] >> (8 * j)) & 0xFF
    rec["plane"] = ai.plane

    rec["y"] = ai.y16

    # the editor's x / z are cells from the world origin, so they round the same way as the compiled grid
    rec["x"] = np.clip(np.floor(P[:, 0] / ai.cell + 0.5), -32767, 32767)
    rec["z"] = np.clip(np.floor(P[:, 2] / ai.cell + 0.5), -32767, 32767)
    body = b"".join([
        sdk.chunk(0x0001, struct.pack("<H", 2)),
        sdk.chunk(0x0002, struct.pack("<I", 0)),
        sdk.chunk(0x0003, struct.pack("<6f", *lo, float(ai.hi[0]), hi_y, float(ai.hi[2]))),
        sdk.chunk(0x0004, struct.pack("<4f", ai.cell, 1.0, 1.5, 4.0)),
        sdk.chunk(0x0006, struct.pack("<I", n) + rec.tobytes()),
        sdk.chunk(0x0008, struct.pack("<fI", 30.0, 1)),
        sdk.chunk(0x0009, struct.pack("<f", 0.0)),
        sdk.chunk(0x0007, struct.pack("<I", 0)),
    ])
    return sdk.chunk(0x7000, struct.pack("<QQ", *g)) + sdk.chunk(0x8000 + CLS_AIMAP, body)


CLS_SHAPE, CLS_SPAWN = 4, 6
SPAWNPOINT_VERSION = 0x18


def _spawn_object(L, sect, values, shapes):
    """One spawn object: [sect] (custom object + spawn point keys) and [sect_spawndata] (the packet as typed keys);
    a shaped one (restrictor, zone, smart cover, ladder) also gets its shape as an attached object."""
    from .spawn_schema import ini_value
    section, name = values[1][1], values[2][1]
    pos, ang = values[5][1], values[6][1]
    _custom(L, sect, CLS_SPAWN, name, pos, ang)
    L.w(sect, "version", SPAWNPOINT_VERSION)
    L.w(sect, "type", 0)
    if shapes:
        a = f"{sect}_attached_0"
        _custom(L, a, CLS_SHAPE, f"{name}_shape", pos, ang)
        L.w(a, "version", 2)
        L.w(a, "shapes_count", len(shapes))
        L.w(a, "shape_type", 0)
        for i, sh in enumerate(shapes):
            L.w(a, f"shape_type_{i}", sh[0])
            if sh[0] == 0:
                L.w(a, f"shape_center_{i}", sdk.fvec(sh[1]))
                L.w(a, f"shape_radius_{i}", f"{sh[2]:f}")
            else:
                for k, axis in zip("ijkc", sh[1]):
                    L.w(a, f"shape_matrix_{k}_{i}", sdk.fvec(axis))
        L.w(sect, "attached_count", 1)
    d = f"{sect}_spawndata"
    L.w(d, "name", section)
    L.w(d, "fl", 0)
    for i, (t, x) in enumerate(values):
        L.w(d, f"{i + 1:06d}", ini_value(t, x))


def spawns(data, objs, on_level, g, graph=None, level_id=None):
    """Spawn objects of the level -> spawn.part (LTX, typed packet streams). objs: spawn.all_spawn()/level_spawn() of
    data; on_level(obj) picks this level's. The level's graph points come from the game graph (their names are made
    up: <level>_graph_point_NNNN, as the level changers of the original game name them; points linked to another
    level name that level's point). -> (Ltx, counts, unknown sections {name: count})."""
    from . import spawn_schema as ss
    from collections import Counter
    L = sdk.part_ltx(g)
    n = 0
    counts, unknown = Counter(), Counter()
    template = None
    lc_names = {}
    for o in objs:
        if not on_level(o):
            if "level_changer" in o["section"]:
                try:
                    _c, _v, _s, ex = ss.classify(data, o["start"], o["end"], o["section"])
                    if "next_graph" in ex:
                        lc_names[ex["next_graph"]] = ex["point"]
                except (ss.Fail, struct.error):
                    pass
            continue
        try:
            cls, values, shapes, ex = ss.classify(data, o["start"], o["end"], o["section"])
            if "next_graph" in ex:
                lc_names[ex["next_graph"]] = ex["point"]
        except (ss.Fail, struct.error):
            unknown[o["section"]] += 1
            continue
        if template is None:
            template = ss.header(data, o["start"], o["end"])[0][:-1]
        _spawn_object(L, f"object_{n}", values, shapes)
        counts[cls] += 1
        n += 1
    if graph is not None and level_id is not None and template is not None:
        lvl_of = graph.level_of()
        names = {}
        local = {}
        for lv in graph.levels:
            for i, v in enumerate(graph.level_vertices(lv["id"])):
                names[int(v)] = f"{lv['name']}_graph_point_{i:04d}"
                local[int(v)] = lv["name"]
        names.update({k: v for k, v in lc_names.items() if v})
        head = list(template)                      # the header of the level's first object, up to the state size
        for v in graph.level_vertices(level_id):
            v = int(v)
            pos = tuple(float(c) for c in graph.vertices["lp"][v])
            cp = cl = ""
            for e in graph.vertex_edges(v):
                to = int(graph.edges["v"][e])
                if lvl_of[to] != level_id:
                    cp, cl = names[to], local[to]
                    break
            vals = list(head)
            vals[1], vals[2] = ("s", "graph_point"), ("s", names[v])
            vals[5], vals[6] = ("v3", pos), ("v3", (0.0, 0.0, 0.0))
            vals[8] = vals[9] = vals[10] = ("u16", 0xFFFF)
            vals += [("u16", 0), ("s", cp), ("s", cl)] + [("u8", int(t)) for t in graph.vertices["types"][v]]
            _spawn_object(L, f"object_{n}", vals, [])
            counts["CSE_ALifeGraphPoint"] += 1
            n += 1
    L.w("main", "objects_count", n)
    L.w("main", "version", 0)
    L.w("main", "flags", 0)
    return L, counts, unknown


def details(data, obj_dir, ref_prefix, g):
    """level.details -> detail_object.part (binary, the detail manager's stream: version 3, flags, header, objects
    {reference .object, scale limits, density factor, flags}, color indices (none), slots as compiled, bbox, density,
    snap objects (none)) and one .object per detail model in <obj_dir>/details. -> (bytes, model count)"""
    import os
    from .details import _chunks, parse_dm  # noqa: F401
    top = _chunks(data)
    head = top.get(0)
    if head is None or 1 not in top or 2 not in top:
        raise ValueError("level.details without header, models or slots")
    version, count, ox, oz, sx, szz = struct.unpack_from("<IIiiII", head)
    os.makedirs(os.path.join(obj_dir, "details"), exist_ok=True)
    objs = []
    models = _chunks(top[1])
    for i in range(count):
        dm = parse_dm(models[i])
        u = models[i]
        flags = struct.unpack_from("<I", u, u.index(b"\0", u.index(b"\0") + 1) + 1)[0]
        oname = f"dm_{i:02d}"
        n = len(dm["pos"])
        mesh = {"name": "mesh", "pos": dm["pos"], "nor": np.tile(np.float32([0, 1, 0]), (n, 1)), "uv": dm["uv"],
                "faces": dm["idx"].reshape(-1, 3), "surface": np.zeros(len(dm["idx"]) // 3, np.int64)}
        surf = [{"name": "default", "shader": dm["shader"], "texture": dm["texture"], "xrlc": "default",
                 "gamemtl": "default", "two_sided": False}]
        with open(os.path.join(obj_dir, "details", oname + ".object"), "wb") as f:
            f.write(sdk.write_object([mesh], surf))
        body = b"".join([sdk.chunk(0x1000, struct.pack("<I", 1)),
                         sdk.chunk(0x0101, (ref_prefix + "details\\" + oname).encode("cp1251") + b"\0"),
                         sdk.chunk(0x0102, struct.pack("<ff", dm["smin"], dm["smax"])),
                         sdk.chunk(0x0103, struct.pack("<f", 1.0)),
                         sdk.chunk(0x0104, struct.pack("<I", flags))])
        objs.append(sdk.chunk(i, body))
    if version == 3:
        slots = top[2][:sx * szz * 16]
    else:
        from .details import _slots_v2
        slots = _slots_v2(top[2], sx * szz)
    s = np.frombuffer(slots, "<u4", sx * szz * 4).reshape(-1, 4)
    ylo = (s[:, 0] & 0xFFF).astype(np.float64) * 0.2 - 200.0
    yhi = ylo + ((s[:, 0] >> 12) & 0xFF).astype(np.float64) * 0.1
    lo = (ox * -2.0, float(ylo.min()) if len(ylo) else 0.0, oz * -2.0)
    hi = (lo[0] + sx * 2.0, float(yhi.max()) if len(yhi) else 0.0, lo[2] + szz * 2.0)
    body = b"".join([
        sdk.chunk(0x1000, struct.pack("<I", 3)),
        sdk.chunk(0x1006, struct.pack("<I", 0)),
        sdk.chunk(0x0000, struct.pack("<IIiiII", 3, count, ox, oz, sx, szz)),
        sdk.chunk(0x0001, b"".join(objs)),
        sdk.chunk(0x1003, b"\0"),
        sdk.chunk(0x0002, struct.pack("<I", sx * szz) + slots),
        sdk.chunk(0x1001, struct.pack("<6f", *lo, *hi)),
        sdk.chunk(0x1005, struct.pack("<f", 0.3)),
        sdk.chunk(0x1004, struct.pack("<I", 0)),
    ])
    return sdk.chunk(0x7000, struct.pack("<QQ", *g)) + sdk.chunk(0x8000 + 12, body), count


CLS_PS = 11


def particle_object(L, sect, name, ref, pos, rot=(0.0, 0.0, 0.0), game_type=1):
    """one particle system as a ps.part object"""
    _custom(L, sect, CLS_PS, name, pos, rot)
    L.w(sect, "version", 0x13)
    L.w(sect, "ref_name", ref)
    L.w(sect, "game_type", game_type)


def particles(data, g):
    """level.ps_static -> ps.part (LTX: particle objects with their library name, place and game types)."""
    from .particles import parse_ps_static
    from .xform import decompose
    L = sdk.part_ltx(g)
    n = 0
    for p in parse_ps_static(data):
        pos, hpb, scale = decompose(p["matrix"])
        sect = f"object_{n}"
        _custom(L, sect, CLS_PS, f"{p['name'].replace(chr(92), '_')}_{n}", pos, (hpb[1], hpb[0], hpb[2]), scale)
        L.w(sect, "version", 0x13)
        L.w(sect, "ref_name", p["name"])
        L.w(sect, "game_type", p["game_types"] or 1)
        n += 1
    L.w("main", "objects_count", n)
    L.w("main", "version", 0)
    L.w("main", "flags", 0)
    return L, n
