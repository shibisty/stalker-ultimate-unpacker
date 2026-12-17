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


def make_packet(buf, obj, section, name, pos, ang, spawn_id=None, visual=None, refs=None):
    """A new spawn packet from the template obj (spawn.level_spawn/all_spawn of buf): section, name, place; parent
    none, client data none, story ids none, custom data none; visual: another model (path without .ogf) or None;
    refs: (graph point, distance, node) or None. -> (packet, update packet or None)."""
    h = header_offsets(buf, obj["start"])
    st, se = h["state"], h["state_end"]
    state = bytearray(buf[st:se])
    try:
        _c, _vals, _sh, ex = ss.classify(buf, obj["start"], obj["end"], obj["section"])
    except (ss.Fail, struct.error):
        ex = {}
    edits = []                                   # (offset in state, old length, new bytes)
    if visual is not None and "visual_at" in ex:
        o = ex["visual_at"] - st
        old = state.index(b"\0", o) - o
        edits.append((o, old, visual.replace("/", "\\").encode("cp1251", "replace")))
    if "ini_at" in ex:
        o = ex["ini_at"] - st
        edits.append((o, state.index(b"\0", o) - o, b""))
    for k in ("story_at", "spawn_story_at"):
        if k in ex:
            edits.append((ex[k] - st, 4, b"\xff\xff\xff\xff"))
    if refs is not None and len(state) >= 14 and spawn.state_refs(buf, obj) is not None:
        g, d, n = refs
        edits += [(0, 2, struct.pack("<H", g)), (2, 4, struct.pack("<f", d)), (10, 4, struct.pack("<I", n))]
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
                    base = n0 if n0 is not None else len(spawn._chunks(data, o2, o2 + s2) or [])
                    for i, (pk, up) in enumerate(items):
                        wrap = _chunk(0, struct.pack("<H", len(pk)) + pk)
                        wrap += _chunk(1, struct.pack("<H", len(up or b"")) + (up or b""))
                        b2 += _chunk(base + i, _chunk(0, struct.pack("<H", base + i)) + _chunk(1, wrap))
                parts.append(_chunk(c2, b2))
            body = b"".join(parts)
        out.append(_chunk(cid, body))
    return b"".join(out)


def all_spawn_count(data):
    top = {c: (o, s) for c, o, s in spawn._chunks(data, 0, len(data)) or []}
    if 0 in top and top[0][1] >= 44:
        return struct.unpack_from("<I", data, top[0][0] + 36)[0]
    return len(spawn.all_spawn(data))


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

    def build(self, e, name, pos, ang, spawn_id=None, refs=None):
        si, o = e["template"]
        buf = self.sources[si][0]
        return make_packet(buf, o, e["section"], name, pos, ang, spawn_id, e.get("visual"), refs)
