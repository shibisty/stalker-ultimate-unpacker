"""The spawner: what can be put on a level, and the spawn packets of the objects put there.

The X-Ray SDK spawns a section with its server class's defaults; those defaults live in C++ (CSE_*), not in the
game's files. Here an object is made the way a level designer copies one: from an existing object of the same
section in the game's all.spawn (or level.spawn) - its packet is the template. A section the game never placed is
made from an object of the same server class (the config's `class`), with the model of the section's config. The
copy gets its own name, place, spawn id, no story id and no custom data (the logic belongs to the original).

Where the objects go:
* a compiled level: appended to spawns/all.spawn (with the AI node under them, its graph point and the distance
  from it - read from level.ai and the cross table) and to levels/<name>/level.spawn;
* an SDK scene: appended to spawn.part as typed keys, the way the level editor stores spawn objects."""
import struct
import time

from . import game_config, spawn
from . import spawn_schema as ss

# server classes that are not put on a level by hand: the actor, level changers (need a destination), smart terrains
# and squads (script-bound), graph points (made by the graph builder)
SKIP_CLASSES = {"O_ACTOR", "S_ACTOR", "LVL_CHNG", "SMRTTRRN", "ON_OFF_S", "ONLINE_OFFLINE_GROUP_S", "O_GRAPH_POINT",
                "AI_GRAPH", "SMRT_C_S", "SPC_RS_S"}
SKIP_SECTIONS = ("mp_", "actor", "graph_point", "level_changer", "smart_terrain", "squad", "spawn_group")
# classes whose objects differ by model, not by section: one entry per model found in the game
BY_MODEL = {"O_PHYS_S", "O_BRKBL", "O_HLAMP", "O_INVBOX", "P_DSTRBL", "O_DSTR_S", "O_SEARCH", "O_PHYS_S2"}

GROUPS = (
    ("weapons", ("WP_", "W_")),
    ("ammo", ("AMMO", "A_")),
    ("artefacts", ("ARTEFACT", "SCRPTART", "AF_")),
    ("outfits", ("E_HLMET", "EQU_", "E_STLK", "E_")),
    ("food", ("S_FOOD", "II_MEDKI", "II_BANDG", "II_ANTIR", "II_BOTTL", "II_FOOD", "II_")),
    ("explosives", ("S_EXPLO", "G_FAKE", "G_F1_S", "G_RGD5", "G_")),
    ("devices", ("D_PDA", "S_PDA", "DET_", "II_ATTCH", "II_DOCUM", "WP_SCOPE", "D_", "S_")),
    ("stalkers", ("AI_STL", "SPC_RS", "AI_TRD")),
    ("monsters", ("SM_", "AI_", "C_")),
    ("anomalies", ("ZS_", "Z_")),
    ("restrictors", ("SPC_RS", "SCRPTZN")),
    ("objects", ("O_", "P_", "C_HLCP", "C_NIVA")),
)


def group_of(clsid):
    up = (clsid or "").upper()
    for title, prefixes in GROUPS:
        if any(up.startswith(p) for p in prefixes):
            return title
    return "other"


def _cstr(b, q):
    e = b.index(b"\0", q)
    return b[q:e], e + 1


def header_offsets(b, start):
    """Offsets inside a spawn packet's header (Spawn_Write): names, place, ids, version, client data, spawn id, the
    state size. -> dict."""
    q = start + 2
    _sec, q = _cstr(b, q)
    _name, q = _cstr(b, q)
    h = {"after_names": q, "pos": q + 2, "ang": q + 14, "id": q + 28, "parent": q + 30, "phantom": q + 32,
         "flags": q + 34}
    q += 36
    flags = struct.unpack_from("<H", b, h["flags"])[0]
    v = 0
    if flags & 0x20:
        v = struct.unpack_from("<H", b, q)[0]
        q += 2
    h["version"] = v
    if v > 120:
        q += 2
    if v > 69:
        q += 2
    if v > 70:
        if v > 93:
            n = struct.unpack_from("<H", b, q)[0]
            h["client"] = (q, 2 + n, 2)
            q += 2 + n
        else:
            n = b[q]
            h["client"] = (q, 1 + n, 1)
            q += 1 + n
    if v > 79:
        h["spawn_id"] = q
        q += 2
    if v < 112:
        if v > 82:
            q += 4
        if v > 83:
            q += 4
            _s, q = _cstr(b, q)
            q += 16
        if v > 84:
            q += 16
    h["size"] = q
    h["state"] = q + 2
    h["state_end"] = q + struct.unpack_from("<H", b, q)[0]
    return h


def make_packet(buf, obj, section, name, pos, ang, spawn_id=None, visual=None, refs=None, custom=None):
    """A new spawn packet from the template obj (spawn.level_spawn/all_spawn of buf): section, name, place; parent
    none, client data none, story ids none, custom data none; visual: another model (path without .ogf) or None;
    refs: (graph point, distance, node) or None; custom: custom data text of its own (an anomal zone's) or None.
    -> (packet, update packet or None)."""
    h = header_offsets(buf, obj["start"])
    st, se = h["state"], h["state_end"]
    state = bytearray(buf[st:se])
    try:
        _c, _vals, _sh, ex = ss.classify(buf, obj["start"], obj["end"], obj["section"])
    except (ss.Fail, struct.error):
        try:
            ex = ss.partial_extra(buf, obj["start"], obj["end"], obj["section"])
        except (ss.Fail, struct.error, ValueError):
            ex = {}
    edits = []                                   # (offset in state, old length, new bytes)
    if visual is not None and "visual_at" in ex:
        o = ex["visual_at"] - st
        old = state.index(b"\0", o) - o
        edits.append((o, old, visual.replace("/", "\\").encode("cp1251", "replace")))
    if "ini_at" in ex:
        o = ex["ini_at"] - st
        edits.append((o, state.index(b"\0", o) - o, (custom or "").replace("\r\n", "\n")
                      .encode("cp1251", "replace")))
    for k in ("story_at", "spawn_story_at"):
        if k in ex:
            edits.append((ex[k] - st, 4, b"\xff\xff\xff\xff"))
    if refs is not None and len(state) >= 14 and spawn.state_refs(buf, obj) is not None:
        g, d, n = refs
        # where the class put them (a stalker's trader part comes first), else the start of the state
        go = ex["graph_at"] - st if "graph_at" in ex else 0
        no = ex["node_at"] - st if "node_at" in ex else 10
        edits += [(go, 2, struct.pack("<H", g)), (go + 2, 4, struct.pack("<f", d)), (no, 4, struct.pack("<I", n))]
    for o, n, new in sorted(edits, key=lambda e: -e[0]):
        state[o:o + n] = new
    head = bytearray(buf[h["after_names"]:h["size"]])
    base = h["after_names"]
    struct.pack_into("<3f", head, h["pos"] - base, *pos)
    struct.pack_into("<3f", head, h["ang"] - base, *ang)
    struct.pack_into("<H", head, h["parent"] - base, 0xFFFF)
    if spawn_id is not None and "spawn_id" in h:
        struct.pack_into("<H", head, h["spawn_id"] - base, spawn_id)
    if "client" in h:                            # saved client state of the original: none
        o, n, w = h["client"]
        head[o - base:o - base + n] = b"\0" * w
    pk = (struct.pack("<H", 1) + section.encode("cp1251", "replace") + b"\0" + name.encode("cp1251", "replace") + b"\0"
          + bytes(head) + struct.pack("<H", len(state) + 2) + bytes(state))
    upd = None
    if obj.get("update"):
        a, b = obj["update"]
        upd = bytearray(buf[a:b])
        old = struct.pack("<3f", *obj["pos"])
        i = upd.find(old)
        while i >= 0:
            upd[i:i + 12] = struct.pack("<3f", *pos)
            i = upd.find(old, i + 12)
        upd = bytes(upd)
    return pk, upd


def _chunk(cid, payload):
    return struct.pack("<II", cid, len(payload)) + payload


def append_all_spawn(data, items):
    """all.spawn with new objects [(packet, update or None)] at the end; their spawn ids continue the count (the
    packets must already carry them). -> bytes"""
    top = spawn._chunks(data, 0, len(data))
    if not top:
        raise ValueError("all.spawn: not a chunk file")
    out = []
    count = None
    for cid, o, s in top:
        body = data[o:o + s]
        if cid == 0 and s >= 44:
            count = struct.unpack_from("<I", body, 36)[0]
            body = body[:36] + struct.pack("<I", count + len(items)) + body[40:]
        elif cid == 1:
            inner = spawn._chunks(data, o, o + s) or []
            parts = []
            n0 = None
            for c2, o2, s2 in inner:
                b2 = data[o2:o2 + s2]
                if c2 == 0:
                    n0 = struct.unpack_from("<I", b2)[0]
                    b2 = struct.pack("<I", n0 + len(items))
                elif c2 == 1:
                    base = all_spawn_next_id(data)       # ids may have gaps where objects were removed
                    for i, (pk, up) in enumerate(items):
                        wrap = _chunk(0, struct.pack("<H", len(pk)) + pk)
                        wrap += _chunk(1, struct.pack("<H", len(up or b"")) + (up or b""))
                        b2 += _chunk(base + i, _chunk(0, struct.pack("<H", base + i)) + _chunk(1, wrap))
                parts.append(_chunk(c2, b2))
            body = b"".join(parts)
        out.append(_chunk(cid, body))
    return b"".join(out)


def all_spawn_count(data):
    """The spawn id the next new object gets (the name is older than the gaps removal leaves)."""
    return all_spawn_next_id(data)


def _vertex_chunk(data):
    top = {c: (o, s) for c, o, s in spawn._chunks(data, 0, len(data)) or []}
    if 1 not in top:
        return None
    o, s = top[1]
    inner = {c: (o2, s2) for c, o2, s2 in spawn._chunks(data, o, o + s) or []}
    return inner.get(1)


def all_spawn_next_id(data):
    """One past the highest spawn id (the engine keys the spawn graph by id: gaps are fine, repeats are not)."""
    v = _vertex_chunk(data)
    if v is None:
        return 0
    ids = [c for c, _o, _s in spawn._chunks(data, v[0], v[0] + v[1]) or []]
    return (max(ids) + 1) if ids else 0


def remove_all_spawn(data, names):
    """all.spawn without the objects of these names (their spawn-graph vertices out, the counts down; the other
    objects keep their ids). -> (bytes, how many went)"""
    names = set(names)
    top = spawn._chunks(data, 0, len(data))
    if not top or not names:
        return data, 0
    gone = 0
    out = []
    for cid, o, s in top:
        body = data[o:o + s]
        if cid == 1:
            parts = []
            for c2, o2, s2 in spawn._chunks(data, o, o + s) or []:
                b2 = data[o2:o2 + s2]
                if c2 == 1:
                    keep = []
                    for c3, o3, s3 in spawn._chunks(data, o2, o2 + s2) or []:
                        v = {c: (oo, ss) for c, oo, ss in spawn._chunks(data, o3, o3 + s3) or []}
                        name = None
                        if 1 in v:
                            w = {c: (oo, ss) for c, oo, ss in spawn._chunks(data, v[1][0], v[1][0] + v[1][1]) or []}
                            if 0 in w:
                                obj = spawn.packet(data, w[0][0] + 2, w[0][0] + w[0][1])
                                name = obj["name"] if obj else None
                        if name in names:
                            gone += 1
                            continue
                        keep.append(data[o3 - 8:o3 + s3])
                    b2 = b"".join(keep)
                parts.append((c2, b2))
            parts = [(c2, struct.pack("<I", struct.unpack_from("<I", b2)[0] - gone) if c2 == 0 and len(b2) >= 4 else b2)
                     for c2, b2 in parts]
            body = b"".join(_chunk(c2, b2) for c2, b2 in parts)
        out.append((cid, body))
    res = []
    for cid, body in out:
        if cid == 0 and len(body) >= 44:
            body = body[:36] + struct.pack("<I", struct.unpack_from("<I", body, 36)[0] - gone) + body[40:]
        res.append(_chunk(cid, body))
    return b"".join(res), gone


def map_all_spawn(data, fn):
    """all.spawn with its spawn packets passed through fn(obj, packet bytes) -> new packet or None (kept); the chunks
    around them sized again. -> (bytes, how many changed)"""
    top = spawn._chunks(data, 0, len(data))
    if not top:
        return data, 0
    nonlocal_count = [0]

    def rebuild(lo, hi, depth):
        parts = []
        for cid, o, s in spawn._chunks(data, lo, hi) or []:
            go = (depth == 0 and cid == 1) or (depth == 1 and cid == 1) or depth == 2 or (depth == 3 and cid == 1)
            if go:
                body = rebuild(o, o + s, depth + 1)
            elif depth == 4 and cid == 0 and s >= 2:
                body = data[o:o + s]
                obj = spawn.packet(data, o + 2, o + s)
                new = fn(obj, bytes(data[o + 2:o + s])) if obj else None
                if new is not None and new != body[2:]:
                    nonlocal_count[0] += 1
                    body = struct.pack("<H", len(new)) + new
            else:
                body = data[o:o + s]
            parts.append(_chunk(cid, body))
        return b"".join(parts)
    out = rebuild(0, len(data), 0)
    return (out if nonlocal_count[0] else data), nonlocal_count[0]


def map_level_spawn(data, fn):
    """level.spawn with its packets passed through fn(obj, packet bytes) -> new packet or None. -> (bytes, changed)"""
    if not data:
        return data, 0
    parts, n = [], 0
    for cid, o, s in spawn._chunks(data, 0, len(data)) or []:
        body = bytes(data[o:o + s])
        obj = spawn.packet(data, o, o + s)
        new = fn(obj, body) if obj else None
        if new is not None and new != body:
            body, n = new, n + 1
        parts.append(_chunk(cid, body))
    return (b"".join(parts) if n else data), n


def zone_packet(pk, ze, shapes=None):
    """A zone's spawn packet with an inspector edit applied: shapes (already scaled), power, artefact count, and a new
    section (the type: an anomaly of the same server class). -> new packet bytes"""
    from . import zones
    buf = bytearray(pk)
    obj = spawn.packet(buf, 0, len(buf))
    if obj is None:
        return bytes(pk)
    try:
        _c, _v, _sh, ex = ss.classify(bytes(buf), 0, len(buf), obj["section"])
    except (ss.Fail, struct.error):
        ex = None
    if ex is not None:
        zones.patch_packet(buf, ex, shapes or [], ze.get("power"), ze.get("count"))
    sec = ze.get("section")
    if sec and sec != obj["section"]:
        old = obj["section"].encode("cp1251", "replace")
        buf[2:2 + len(old)] = sec.encode("cp1251", "replace")
    return bytes(buf)


def _path_bytes(path):
    """{"name", "points": [(name, pos, flags, node, gv)], "edges": [(a, b, weight)]} -> a path chunk's payload."""
    verts = b"".join(_chunk(i, _chunk(0, struct.pack("<I", i)) +
                            _chunk(1, pn.encode("cp1251", "replace") + b"\0" + struct.pack("<3fIIH", *map(float, pos),
                                                                                           int(fl), int(node), int(gv))))
                     for i, (pn, pos, fl, node, gv) in enumerate(path["points"]))
    by = {}
    for a, b, w in path.get("edges", ()):
        by.setdefault(a, []).append((b, w))
    edges = b"".join(struct.pack("<II", a, len(by[a])) + b"".join(struct.pack("<If", b, w) for b, w in by[a])
                     for a in sorted(by))
    graph = _chunk(0, struct.pack("<I", len(path["points"]))) + _chunk(1, verts) + _chunk(2, edges)
    return _chunk(0, path["name"].encode("cp1251", "replace") + b"\0") + _chunk(1, graph)


def set_patrol_paths(data, paths, drop=()):
    """all.spawn with these patrol paths (chunk 3): one of the same name replaced, new ones appended; the paths
    named in drop removed. -> bytes"""
    drop = set(drop)
    if not paths and not drop:
        return data
    top = spawn._chunks(data, 0, len(data)) or []
    if not any(c == 3 for c, _o, _s in top):
        return data
    want = {p["name"]: p for p in paths}
    out = []
    for cid, o, s in top:
        body = data[o:o + s]
        if cid == 3:
            inner = {c: (o2, s2) for c, o2, s2 in spawn._chunks(data, o, o + s) or []}
            items = []
            if 1 in inner:
                for _c, po, ps in spawn._chunks(data, inner[1][0], inner[1][0] + inner[1][1]) or []:
                    ch = {c: (o2, s2) for c, o2, s2 in spawn._chunks(data, po, po + ps) or []}
                    name = data[ch[0][0]:data.index(b"\0", ch[0][0])].decode("cp1251", "replace") if 0 in ch else ""
                    if name in drop:
                        continue
                    items.append((name, _path_bytes(want.pop(name)) if name in want else data[po:po + ps]))
            for p in paths:
                if p["name"] in want:
                    items.append((p["name"], _path_bytes(p)))
            body = _chunk(0, struct.pack("<I", len(items))) + _chunk(1, b"".join(_chunk(i, b) for i, (_n, b) in enumerate(items)))
        out.append(_chunk(cid, body))
    return b"".join(out)


def edit_path(path, keep, moved, ai=None, ct=None):
    """A patrol path with only the points keep (old indices, in order) left, the ones in moved ({old index:
    position}) put there (AI node and graph point under them again), and the links around removed points joined.
    -> new path, or None when no point is left."""
    import numpy as np
    keep = list(keep)
    if not keep:
        return None
    new_of = {o: j for j, o in enumerate(keep)}
    gone = [i for i in range(len(path["points"])) if i not in new_of]
    ids = path.get("ids") or list(range(len(path["points"])))
    idx = {v: i for i, v in enumerate(ids)}
    raw = {}
    for a, b, w in path.get("edges", ()):
        if a in idx and b in idx:
            raw.setdefault(idx[a], []).append((idx[b], w))
    for g in gone:
        outs = [(b, w) for b, w in raw.get(g, []) if b != g]
        for a in list(raw):
            if a != g and any(b == g for b, _w in raw[a]):
                raw[a] = [(b, w) for b, w in raw[a] if b != g] + [(c, w) for c, w in outs
                                                                  if c != a and all(c != b for b, _w in raw[a])]
        raw.pop(g, None)
    pts = []
    for o in keep:
        pn, pos, fl, node, gv = path["points"][o]
        if o in moved:
            pos = tuple(float(x) for x in moved[o])
            if ai is not None:
                p = np.asarray(pos, np.float32)
                n = ai.vertex_id(p)
                n = n if n >= 0 else ai.nearest_vertex(p)
                if n >= 0:
                    node = n
                    if ct is not None and n < len(ct.cells):
                        gv = int(ct.cells["g"][n])
        pts.append((pn, pos, fl, node, gv))
    edges = [(new_of[a], new_of[b], w) for a, lst in sorted(raw.items()) for b, w in lst if a in new_of and b in new_of]
    return {"name": path["name"], "points": pts, "ids": list(range(len(pts))), "edges": edges}


def ways_to_paths(read, level_dir, ways):
    """[{"name", "points": [position]}] (loops of way points) -> patrol paths with the AI node and graph point under
    each point, for set_patrol_paths."""
    import numpy as np
    from .anomal_zone import way_path
    if not ways:
        return []
    try:
        ai, ct = _ai_and_cross(read, level_dir)
    except Exception:  # noqa: BLE001
        ai, ct = None, None
    out = []
    for w in ways:
        pts = []
        for p in w["points"]:
            p = np.asarray(p, np.float32)
            n = -1
            if ai is not None:
                n = ai.vertex_id(p)
                n = n if n >= 0 else ai.nearest_vertex(p)
            pts.append((p, n if n >= 0 else 0xFFFFFFFF))
        out.append(way_path(w["name"], pts, ct))
    return out


def spawn_props(data, obj):
    """A spawn object's custom data and story id, and where they are (packet offsets, typed value indices).
    -> {"custom", "story", "ini_i", "story_i", "head_n"} or None"""
    try:
        _c, vals, _sh, ex = ss.classify(data, obj["start"], obj["end"], obj["section"])
    except (ss.Fail, struct.error):
        return None
    if "ini_at" not in ex:
        return None
    h = ex.get("head_n", 0)
    out = {"head_n": h, "ini_i": h + ex["ini_i"], "custom": vals[h + ex["ini_i"]][1]}
    if "story_at" in ex:
        out["story_i"] = h + ex["story_i"]
        v = vals[out["story_i"]][1]
        out["story"] = None if v == 0xFFFFFFFF else int(v)
    if "lamp_at" in ex:                         # a hanging lamp: the light the game draws (R2+ and R1 dynamic)
        i = h + ex["lamp_i"]
        out["lamp_i"] = i
        out["lamp"] = {"color": int(vals[i][1]) & 0xFFFFFFFF, "brightness": float(vals[i + 1][1]),
                       "range": float(vals[i + 3][1])}
    return out


LAMP_KEYS = (("color", 0, "u32"), ("brightness", 1, "f"), ("range", 3, "f"))   # offsets from lamp_i


def lamp_from_light(lamp0, light0, light_new):
    """A hanging lamp's colour, brightness and range after its level light was changed in the scene, the lamp's
    own proportions kept: lamp0 its packet values, light0 / light_new the light's {color "r,g,b[,a]", brightness,
    range} before and after. -> {"color" (ARGB u32), "brightness", "range"}"""
    def rgbb(L):
        c = [max(0.0, float(x)) for x in str(L.get("color", "1,1,1")).split(",")][:3]
        return c, float(L.get("brightness", 1) or 1), float(L.get("range", 0) or 0)
    c0, b0, r0 = rgbb(light0)
    c1, b1, r1 = rgbb({**light0, **light_new})
    m0, m1 = max(c0 + [1e-6]), max(c1 + [1e-6])
    rgb = [int(round(255 * min(1.0, x / m1))) for x in c1]
    a = (lamp0["color"] >> 24) & 0xFF
    return {"color": (a << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2],
            "brightness": lamp0["brightness"] * (m1 * b1) / max(m0 * b0, 1e-6),
            "range": lamp0["range"] * (r1 / r0) if r0 > 0 and r1 > 0 else lamp0["range"]}


def scene_spawn_edit(I, data, obj):
    """What an SDK scene's spawn object (I["spawndata"]: its typed values) has for custom data and story id that its
    packet obj in data (the game's own) has not -> {"custom", "story"} to put there, or None."""
    spd = I.get("spawndata")
    if not spd:
        return I.get("spawn_edit") or None
    pr = spawn_props(data, obj)
    if pr is None:
        return I.get("spawn_edit") or None
    se = dict(I.get("spawn_edit") or {})
    v = spd.get(f"{pr['ini_i'] + 1:06d}")
    if v is not None and "custom" not in se:
        txt = v[1:-1] if len(v) >= 2 and v[0] == '"' and v[-1] == '"' else v
        txt = txt.replace("\r\n", "\n")
        if txt.strip() != (pr["custom"] or "").replace("\r\n", "\n").strip():
            se["custom"] = txt
    if "story_i" in pr and "story" not in se:
        v = spd.get(f"{pr['story_i'] + 1:06d}")
        try:
            st = int(v) if v is not None else None
        except ValueError:
            st = None
        if v is not None:
            st = None if st is None or st < 0 else st
            if st != pr.get("story"):
                se["story"] = st
    if "lamp_i" in pr and "lamp" not in se:
        cur = dict(pr["lamp"])
        for key, off, _t in LAMP_KEYS:
            v = spd.get(f"{pr['lamp_i'] + off + 1:06d}")
            if v is None:
                continue
            try:
                cur[key] = (int(v) & 0xFFFFFFFF) if key == "color" else float(v)
            except ValueError:
                pass
        if cur["color"] != pr["lamp"]["color"] or abs(cur["brightness"] - pr["lamp"]["brightness"]) > 1e-5 \
                or abs(cur["range"] - pr["lamp"]["range"]) > 1e-5:
            se["lamp"] = cur
    return se or None


def edit_packet(pk, se):
    """A spawn packet with its custom data ("custom": text) and story id ("story": int or None) changed; the state's
    size in the header follows. -> new packet bytes"""
    if not se:
        return bytes(pk)
    pk = bytes(pk)
    obj = spawn.packet(pk, 0, len(pk))
    if obj is None:
        return pk
    try:
        _c, _v, _sh, ex = ss.classify(pk, 0, len(pk), obj["section"])
    except (ss.Fail, struct.error):
        return pk
    buf = bytearray(pk)
    if "lamp" in se and "lamp_at" in ex:          # fixed size: in place
        a, L = ex["lamp_at"], se["lamp"]
        struct.pack_into("<If", buf, a, int(L["color"]) & 0xFFFFFFFF, float(L["brightness"]))
        e = buf.index(b"\0", a + 8)               # after the colour animator's name
        struct.pack_into("<f", buf, e + 1, float(L["range"]))
    if "story" in se and "story_at" in ex:
        st = se["story"]
        struct.pack_into("<I", buf, ex["story_at"], 0xFFFFFFFF if st is None or st < 0 else int(st))
    if "custom" in se and "ini_at" in ex:
        a = ex["ini_at"]
        e = buf.index(b"\0", a)
        new = (se["custom"] or "").replace("\r\n", "\n").encode("cp1251", "replace")
        buf[a:e] = new
        h = header_offsets(pk, 0)
        old = struct.unpack_from("<H", pk, h["size"])[0]
        struct.pack_into("<H", buf, h["size"], old + len(new) - (e - a))
    return bytes(buf)


def remove_level_spawn(data, names):
    """level.spawn without the objects of these names (its chunks numbered again). -> (bytes, how many went)"""
    names = set(names)
    if not data or not names:
        return data, 0
    keep, gone = [], 0
    for _c, o, s in spawn._chunks(data, 0, len(data)) or []:
        obj = spawn.packet(data, o, o + s)
        if obj and obj["name"] in names:
            gone += 1
            continue
        keep.append(data[o:o + s])
    return b"".join(_chunk(i, pk) for i, pk in enumerate(keep)), gone


def append_level_spawn(data, packets):
    n = len(spawn._chunks(data, 0, len(data)) or [])
    return (data or b"") + b"".join(_chunk(n + i, pk) for i, pk in enumerate(packets))


def level_refs(read, level_dir, positions):
    """(graph point, distance, node) under each position: the AI node from level.ai, the graph point and distance
    from the level's cross table (all.spawn chunk 4 in CoP, level.gct before). None where it cannot be found."""
    import numpy as np
    from . import game_graph
    from .level_edit import LevelEdit
    ed = LevelEdit(read, level_dir, [])
    try:
        ai = ed._load_ai()
        _kind, g, _a = ed._graph_source()
        lv = g.level(ed.name)
        ct = g.cross.get(lv["id"]) if lv is not None else None
        if ct is None:
            gct = read(ed.dir + "level.gct")
            ct = game_graph.CrossTable.parse_gct(gct) if gct else None
    except Exception:  # noqa: BLE001 - no AI or graph: the objects keep the template's
        return [None] * len(positions)
    out = []
    for p in positions:
        p = np.asarray(p, np.float32)
        n = ai.vertex_id(p)
        n = n if n >= 0 else ai.nearest_vertex(p)
        if n < 0 or ct is None or n >= len(ct.cells):
            out.append(None)
            continue
        out.append((int(ct.cells["g"][n]), float(ct.cells["d"][n]), int(n)))
    return out


def sdk_sections(packet, sect, section):
    """A new object as spawn.part sections (text, LTX) under the name sect (object_N)."""
    from . import sdk
    from .decompile_parts import _spawn_object
    _c, values, shapes, _ex = ss.classify(packet, 0, len(packet), section)
    L = sdk.Ltx()
    _spawn_object(L, sect, values, shapes)
    return L.text()


def append_spawn_part(text, new_texts):
    """spawn.part text + new object sections ([(text)]) with objects_count in [main] raised. -> text"""
    from . import sdk
    ltx = sdk.parse_ltx(text) if text else {}
    n = len([k for k in ltx if k.startswith("object_") and k.count("_") == 1])
    if not text:
        L = sdk.part_ltx(("0", "0"))
        L.w("main", "flags", 0)
        L.w("main", "objects_count", 0)
        L.w("main", "version", 0)
        text = L.text()
    out = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.strip().replace(" ", "").startswith("objects_count="):
            line = line.split("=")[0] + "= " + str(n + len(new_texts))
        out.append(line)
    return "\r\n".join(out).rstrip() + "\r\n" + "".join(t.replace("\r\n", "\n").replace("\n", "\r\n") for t in new_texts)


def new_name(section):
    return f"{section}_su{int(time.time() * 1000) % 100000000:08d}"


class Catalog:
    """What can be placed: entries with their template. read/listdir: paths from the game's gamedata root."""

    def __init__(self, read, listdir, lang="rus", extra_spawns=()):
        self.cfg = game_config.load(read, listdir)
        try:
            self.labels = game_config.string_table(read, listdir, lang)
        except Exception:  # noqa: BLE001
            self.labels = {}
        self.sources = []                 # (bytes, objects)
        data = read("spawns/all.spawn")
        if data:
            self.sources.append((data, spawn.all_spawn(data)))
        for d in extra_spawns:
            if d:
                self.sources.append((d, spawn.level_spawn(d)))
        self.entries = []
        self._build(read)

    def _class(self, section):
        return (self.cfg.get(section, "class") or "").strip()

    def _build(self, read):
        by_section = {}
        by_class = {}
        by_model = {}
        import re
        model = re.compile(r"^[a-z0-9_\-.]+([\\/][a-z0-9_\-.]+)+$", re.I)
        exists = lambda v: bool(model.match(v))  # noqa: E731 - a path-like name in the packet is enough here
        for si, (buf, objs) in enumerate(self.sources):
            for o in objs:
                sec = o["section"]
                ref = (si, o)
                first = by_section.get(sec)
                if first is None or (struct.unpack_from("<H", buf, o["pos_ofs"] + 30)[0] == 0xFFFF and
                                     struct.unpack_from("<H", self.sources[first[0]][0], first[1]["pos_ofs"] + 30)[0] != 0xFFFF):
                    by_section[sec] = ref
                cls = self._class(sec)
                if cls:
                    by_class.setdefault(cls, ref)
                    if cls in BY_MODEL:
                        v = spawn.visual_of(o, exists)
                        if v:
                            by_model.setdefault((sec, v[:-4] if v.endswith(".ogf") else v), ref)
        seen = set()
        for sec in self.cfg.sections():
            cls = self._class(sec)
            if not cls or cls in SKIP_CLASSES or sec.lower().startswith(SKIP_SECTIONS) or "_squad" in sec:
                continue
            flat = self.cfg.flat(sec)
            tpl = by_section.get(sec)
            visual = None
            if tpl is None:
                tpl = by_class.get(cls)
                if tpl is None:
                    continue
                visual = (flat.get("visual") or "").replace("/", "\\")
                visual = visual[:-4] if visual.lower().endswith(".ogf") else visual
                if not visual and cls in BY_MODEL:
                    continue
            path = flat.get("$spawn", "").replace("\\", "/").strip("/")
            group = path.split("/")[0].lower() if path else group_of(cls)
            label = self.labels.get(flat.get("inv_name", ""), "") or sec
            self.entries.append({"key": sec, "section": sec, "label": label, "group": group, "class": cls,
                                 "template": tpl, "visual": visual or None})
            seen.add(sec)
        for (sec, v), tpl in sorted(by_model.items(), key=lambda kv: kv[0][1]):
            self.entries.append({"key": f"{sec}|{v}", "section": sec, "label": v.replace("\\", "/").split("/")[-1],
                                 "group": "models", "class": self._class(sec), "template": tpl, "visual": v,
                                 "path": v.replace("\\", "/")})
        for sec, tpl in by_section.items():          # sections the config does not have (mods): by their template
            if sec in seen or self._class(sec) or sec.lower().startswith(SKIP_SECTIONS):
                continue

    def entry(self, key):
        for e in self.entries:
            if e["key"] == key:
                return e
        return None

    def resolve(self, section, visual=None):
        """An entry for a section (and model) that may not be in the list as such: a spawn object of an SDK scene.
        -> entry or None."""
        if visual:
            e = self.entry(f"{section}|{visual}")
            if e is not None:
                return e
        e = self.entry(section)
        if e is not None:
            return dict(e, visual=visual or e.get("visual"))
        for si, (_buf, objs) in enumerate(self.sources):          # a section only the spawn has (a mod's)
            for o in objs:
                if o["section"] == section:
                    return {"key": section, "section": section, "label": section, "group": "other", "class": "",
                            "template": (si, o), "visual": visual}
        cls = self._class(section)
        for e in self.entries:
            if e["class"] == cls and cls:
                return dict(e, key=section, section=section, label=section, visual=visual or e.get("visual"))
        return None

    def build(self, e, name, pos, ang, spawn_id=None, refs=None, custom=None):
        si, o = e["template"]
        buf = self.sources[si][0]
        return make_packet(buf, o, e["section"], name, pos, ang, spawn_id, e.get("visual"), refs, custom)


def _ai_and_cross(read, level_dir):
    from . import game_graph
    from .level_edit import LevelEdit
    ed = LevelEdit(read, level_dir, [])
    ai = ed._load_ai()
    _kind, g, _a = ed._graph_source()
    lv = g.level(ed.name)
    ct = g.cross.get(lv["id"]) if lv is not None else None
    if ct is None:
        gct = read(ed.dir + "level.gct")
        ct = game_graph.CrossTable.parse_gct(gct) if gct else None
    return ai, ct


def artefact_points(ai, ct, pos, radius, count, seed=0):
    """Where an anomaly's artefacts may appear, as xrAI picks them (CLevelSpawnConstructor::
    generate_artefact_spawn_positions): AI nodes reached from the zone's node within its radius, shuffled, the first
    `count`. -> [(position, node, distance to its graph point)]"""
    import numpy as np
    from .ai_map import NONE
    p = np.asarray(pos, np.float32)
    start = ai.vertex_id(p)
    if start is None or start < 0:
        start = ai.nearest_vertex(p, radius=max(5.0, radius))
    if start is None or start < 0:
        return []
    P = ai.positions()
    r2 = float(radius) ** 2
    seen, stack, inside = {int(start)}, [int(start)], []
    while stack:
        n = stack.pop()
        if float(((P[n][[0, 2]] - p[[0, 2]]) ** 2).sum()) <= r2 and abs(float(P[n][1] - p[1])) <= max(2.0, radius):
            inside.append(n)
        else:
            continue
        for m in ai.links[n]:
            m = int(m)
            if m != NONE and m not in seen:
                seen.add(m)
                stack.append(m)
    rng = np.random.default_rng(seed)
    rng.shuffle(inside)
    out = []
    for n in inside[:int(count)]:
        d = float(ct.cells["d"][n]) if ct is not None and n < len(ct.cells) else 0.0
        out.append((P[n].astype(float), int(n), d))
    return out


def regen_artefacts(data, names, read, level_dir):
    """all.spawn with fresh artefact spawn points for the named anomalies (moved, or placed as a copy of another:
    their old points stay where they were, unused). -> (bytes, {name: points made})"""
    import zlib

    from . import spawn_schema
    names = set(names)
    if not names:
        return data, {}
    try:
        ai, ct = _ai_and_cross(read, level_dir)
    except Exception:  # noqa: BLE001 - no AI: the points stay as they are
        return data, {}
    buf = bytearray(data)
    top = {c: (o, s) for c, o, s in spawn._chunks(data, 0, len(data)) or []}
    if 2 not in top:
        return data, {}
    o2, s2 = top[2]
    n_pts = struct.unpack_from("<I", data, o2)[0]
    new_pts = []
    made = {}
    for obj in spawn.all_spawn(data):
        if obj["name"] not in names:
            continue
        try:
            _c, _v, _sh, ex = spawn_schema.classify(data, obj["start"], obj["end"], obj["section"])
        except spawn_schema.Fail:
            continue
        if "art_count_at" not in ex:
            continue
        want = struct.unpack_from("<H", data, ex["art_count_at"])[0]
        if want == 0:
            continue
        pts = artefact_points(ai, ct, obj["pos"], ex.get("offline_radius") or 5.0, want,
                              seed=zlib.crc32(obj["name"].encode("utf-8", "replace")))
        struct.pack_into("<H", buf, ex["art_count_at"], len(pts))
        struct.pack_into("<I", buf, ex["art_offset_at"], n_pts + len(new_pts))
        new_pts += pts
        made[obj["name"]] = len(pts)
    if not made:
        return data, {}
    body = bytes(buf[o2:o2 + s2])
    body = struct.pack("<I", n_pts + len(new_pts)) + body[4:] + b"".join(
        struct.pack("<3fIf", float(p[0]), float(p[1]), float(p[2]), n, d) for p, n, d in new_pts)
    out = []
    for c, o, s_ in spawn._chunks(bytes(buf), 0, len(buf)):
        out.append(_chunk(c, body if c == 2 else bytes(buf[o:o + s_])))
    return b"".join(out), made
