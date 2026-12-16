"""Spawn objects: levels/<name>/level.spawn and spawns/all.spawn.

A spawn packet (CSE_Abstract::Spawn_Write): u16 M_SPAWN (1), stringZ section, stringZ name, u8 game type, u8 RP,
vec3 o_Position, vec3 o_Angle, u16 respawn time, u16 ID, ID_Parent, ID_Phantom, u16 flags, [u16 version], ...

* level.spawn: one chunk per object, the chunk is the packet.
* all.spawn: chunk 1 -> chunk 1 -> one chunk per object -> chunk 1 = wrapper: chunk 0 = u16 size + spawn packet,
  chunk 1 = u16 size + update packet (which repeats the position for many classes).

Only offsets and values are read here; export() writes the moved positions and angles back into copies of the files
without changing any size. The graph point, level vertex and distance in the packet's state stay as they were."""
import re
import struct

import numpy as np

M_SPAWN = 1
_PRINTABLE = re.compile(rb"([\x21-\x7e][\x20-\x7e]{2,})\x00")


def _cstr(b, q):
    e = b.find(b"\0", q)
    if e < 0:
        raise ValueError("no string end")
    return b[q:e].decode("cp1251", "replace"), e + 1


def _chunks(buf, lo, hi):
    """[(id, payload start, size)] if [lo, hi) is exactly a chain of chunks, else None."""
    out, p = [], lo
    while p + 8 <= hi:
        cid, size = struct.unpack_from("<II", buf, p)
        if size > hi - p - 8:
            return None
        out.append((cid, p + 8, size))
        p += 8 + size
    return out if p == hi else None


def packet(buf, off, end):
    """The spawn packet at buf[off:end] -> dict with absolute offsets, or None."""
    if end - off < 40 or struct.unpack_from("<H", buf, off)[0] != M_SPAWN:
        return None
    try:
        section, q = _cstr(buf, off + 2)
        name, q = _cstr(buf, q)
    except ValueError:
        return None
    if not section or q + 26 > end:
        return None
    q += 2
    pos = struct.unpack_from("<3f", buf, q)
    ang = struct.unpack_from("<3f", buf, q + 12)
    if not all(np.isfinite(pos + ang)):
        return None
    return {"section": section, "name": name, "pos": pos, "angle": ang, "pos_ofs": q, "start": off, "end": end,
            "strings": [m.group(1).decode("cp1251", "replace") for m in _PRINTABLE.finditer(buf, q + 24, end)]}


def level_spawn(data):
    objs = []
    for _cid, off, size in _chunks(data, 0, len(data)) or []:
        p = packet(data, off, off + size)
        if p:
            objs.append(p)
    return objs


def all_spawn(data):
    """-> objects; each also has "update": (start, end) of its update packet."""
    top = _chunks(data, 0, len(data)) or []
    spawns = next(((o, s) for c, o, s in top if c == 1), None)
    if spawns is None:
        return []
    lvl = _chunks(data, spawns[0], spawns[0] + spawns[1]) or []
    verts = next(((o, s) for c, o, s in lvl if c == 1), None)
    objs = []
    for _cid, o, s in (_chunks(data, verts[0], verts[0] + verts[1]) or []) if verts else []:
        v = _chunks(data, o, o + s) or []
        w = next(((o2, s2) for c, o2, s2 in v if c == 1), None)
        if w is None:
            continue
        parts = dict((c, (o3, s3)) for c, o3, s3 in _chunks(data, w[0], w[0] + w[1]) or [])
        if 0 not in parts:
            continue
        o3, s3 = parts[0]
        p = packet(data, o3 + 2, o3 + s3)
        if p:
            if 1 in parts:
                p["update"] = (parts[1][0] + 2, parts[1][0] + parts[1][1])
            objs.append(p)
    return objs


def visual_of(obj, exists):
    """The model of an object: the first string after the header that names an existing meshes/<x>.ogf."""
    for s in obj["strings"]:
        v = s.strip().replace("\\", "/").lower()
        if v.startswith("meshes/"):
            v = v[7:]
        if not v or " " in v or "=" in v:
            continue
        if not v.endswith(".ogf"):
            v += ".ogf"
        if exists(v):
            return v
    return None


def export(data, moves, extra=None):
    """data: the original file; moves: [(obj, new pos, new angle)] - obj from level_spawn()/all_spawn() of this data.
    The update packet (all.spawn) gets the same position wherever it repeats the old one."""
    out = bytearray(data)
    for obj, pos, ang in moves:
        old = struct.pack("<3f", *obj["pos"])
        new = struct.pack("<3f", *pos)
        struct.pack_into("<3f", out, obj["pos_ofs"], *pos)
        struct.pack_into("<3f", out, obj["pos_ofs"] + 12, *ang)
        if obj.get("update"):
            a, b = obj["update"]
            i = out.find(old, a, b)
            while i >= 0:
                out[i:i + 12] = new
                i = out.find(old, i + 12, b)
    return bytes(out)


M_SPAWN_VERSION = 0x20


def state_refs(buf, obj):
    """Offsets of the AI fields at the start of an ALife object's STATE (CSE_ALifeObject::STATE_Write: u16 graph
    point, float distance, u32 direct control, u32 node) -> dict or None (not an ALife object, or cut)."""
    q = obj["pos_ofs"] + 24
    end = obj["end"]
    try:
        _resp, _id, _par, _ph, flags = struct.unpack_from("<5H", buf, q)
        q += 10
        ver = 0
        if flags & M_SPAWN_VERSION:
            ver = struct.unpack_from("<H", buf, q)[0]
            q += 2
        if ver > 120:
            q += 2                                   # game type
        if ver > 69:
            q += 2                                   # script version
        if ver > 70:
            n = struct.unpack_from("<H", buf, q)[0]
            q += 2 + n                               # client data
        if ver > 79:
            q += 2                                   # spawn id
        size = struct.unpack_from("<H", buf, q)[0]
        q += 2
    except struct.error:
        return None
    if size < 14 or q + 14 > end:
        return None
    return {"version": ver, "graph": q, "distance": q + 2, "node": q + 10}


def patrol_points(data):
    """all.spawn chunk 3 -> [(offset of u32 level node, offset of u16 graph point, position)]"""
    top = _chunks(data, 0, len(data)) or []
    pat = next(((o, s) for c, o, s in top if c == 3), None)
    out = []
    if pat is None:
        return out
    lvl = _chunks(data, pat[0], pat[0] + pat[1]) or []
    paths = next(((o, s) for c, o, s in lvl if c == 1), None)
    for _c, o, s in (_chunks(data, paths[0], paths[0] + paths[1]) or []) if paths else []:
        ch = dict((c, (o2, s2)) for c, o2, s2 in _chunks(data, o, o + s) or [])
        if 1 not in ch:
            continue
        g = dict((c, (o2, s2)) for c, o2, s2 in _chunks(data, ch[1][0], ch[1][0] + ch[1][1]) or [])
        if 1 not in g:
            continue
        for _c3, o3, s3 in _chunks(data, g[1][0], g[1][0] + g[1][1]) or []:
            v = dict((c, (o4, s4)) for c, o4, s4 in _chunks(data, o3, o3 + s3) or [])
            if 1 not in v:
                continue
            o4, s4 = v[1]
            e = data.find(b"\0", o4, o4 + s4)
            if e < 0 or e + 1 + 22 > o4 + s4:
                continue
            q = e + 1
            pos = struct.unpack_from("<3f", data, q)
            out.append((q + 16, q + 20, pos))
    return out
