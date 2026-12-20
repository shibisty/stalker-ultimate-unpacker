"""People of another engine's level as the game's stalkers: a specific character each
(config/gameplay/character_desc_metro_<level>.xml, listed in system.ltx [profiles] specific_characters_files) whose
<visual> is the plugin's model of that person, and a stalker in all.spawn copied from one of the game's
(spawner.make_packet: logic and story ids cleared) with that specific character. The plugin finds the people and
makes their models (Metro: plugins/metro/people.py, Cryostasis: plugins/cryostasis/people.py); they stand, look
around, react - no logic. A person may carry a community (6th field): "zombied" makes them the game's hostile
zombied stalkers (Cryostasis' crew)."""
import os
import re
import struct

import numpy as np

TEMPLATE_SECTIONS = ("stalker", "sim_stalker", "stalker_fresh_zombied")
ICON = "ui_npc_u_stalker_neytral_balon_1"
VOICE = "characters_voice\\human_01_ukr\\stalker\\"


def characters_xml(level, chars):
    """chars: [(id, visual, name[, community])] -> character_desc_metro_<level>.xml bytes"""
    out = ['<?xml version="1.0" encoding="windows-1251" ?>', "<xml>"]
    for ch in chars:
        cid, visual, name = ch[:3]
        comm = ch[3] if len(ch) > 3 and ch[3] else "stalker"
        out += [f'\t<specific_character id="{cid}" no_random="1">', f"\t\t<name>{name}</name>", f"\t\t<icon>{ICON}</icon>",
                "\t\t<bio>metro</bio>", "\t\t<class>stalker</class>",
                f"\t\t<community>{comm}</community> <terrain_sect>stalker_terrain</terrain_sect>",
                "\t\t<rank>100</rank>", "\t\t<reputation>0</reputation>",
                '\t\t<money min="50" max="300" infinitive="0"/>', f"\t\t<snd_config>{VOICE}</snd_config>",
                "\t\t<crouch_type>-1</crouch_type>", f"\t\t<visual>{visual}</visual>",
                "\t\t<supplies>\n\t\t\t[spawn] \\n\n\t\t\twpn_pm \\n\n\t\t\tammo_9x18_fmj = 1 \\n\n\t\t</supplies>",
                "\t</specific_character>"]
    out.append("</xml>")
    return "\r\n".join(out).encode("cp1251", "replace")


def patch_profiles(system_ltx, file_stem):
    """system.ltx with file_stem added to [profiles] specific_characters_files -> bytes or None (already there)"""
    text = system_ltx.decode("cp1251", "replace")
    m = re.search(r"(\[profiles\][^\[]*?specific_characters_files\s*=\s*)([^\r\n;]*)", text, re.S)
    if m is None:
        raise ValueError("system.ltx: [profiles] specific_characters_files not found")
    files = [x.strip() for x in m.group(2).split(",") if x.strip()]
    if file_stem in files:
        return None
    new = m.group(2).rstrip() + ", " + file_stem
    return (text[:m.start(2)] + new + text[m.end(2):]).encode("cp1251", "replace")


def _set_sz(pk, at, value, state_at):
    """packet bytes with the string at `at` replaced, the state size (u16 before the state) fixed"""
    e = pk.index(b"\0", at)
    new = pk[:at] + value.encode("cp1251", "replace") + pk[e:]
    size = struct.unpack_from("<H", pk, state_at - 2)[0] + len(new) - len(pk)
    new = bytearray(new)
    struct.pack_into("<H", new, state_at - 2, size)
    return bytes(new)


def add(allspawn, level, items, vis, ai, ct, graph_pos=None):
    """the people into all.spawn (earlier ones of this level, named suu_<level>_npc_*, removed first).
    -> (bytes, [(character id, visual, name)], report)"""
    from .. import spawn, spawn_schema as ss
    from ..spawner import all_spawn_next_id, append_all_spawn, make_packet, remove_all_spawn
    prefix = f"suu_{level}_npc_"
    objs = spawn.all_spawn(allspawn)
    old = [o["name"] for o in objs if o["name"].startswith(prefix)]
    if old:
        allspawn, _n = remove_all_spawn(allspawn, old)
        objs = spawn.all_spawn(allspawn)
    tpl = next((o for sec in TEMPLATE_SECTIONS for o in objs if o["section"] == sec), None)
    if tpl is None:
        return allspawn, [], {"error": "no stalker in all.spawn to copy"}
    sid = all_spawn_next_id(allspawn)
    new, chars, skipped = [], [], 0
    for it in items:
        eid, pos, yaw, f, preset = it[:5]
        comm = it[5] if len(it) > 5 else ""
        v = vis.get(f + ("@" + preset if preset else ""))
        if not v:
            skipped += 1
            continue
        node = ai.vertex_id(np.asarray(pos, np.float32))
        if node < 0:
            node = ai.nearest_vertex(np.asarray(pos, np.float32), 20.0)
        if node < 0:
            skipped += 1
            continue
        gv, dist = int(ct.cells["g"][node]), float(ct.cells["d"][node])
        if dist > 1e6 and graph_pos and gv in graph_pos:
            dist = float(np.linalg.norm(np.asarray(graph_pos[gv]) - np.asarray(pos)))
        p_node = ai.positions()[node].astype(np.float64)
        cid = f"metro_{level}_{eid}"
        name = re.sub(r"[^0-9a-z_]+", "_", f"{prefix}{eid}")
        pk, upd = make_packet(allspawn, tpl, tpl["section"], name, tuple(p_node), (0.0, yaw, 0.0), sid + len(new),
                              None, (gv, min(dist, 1000.0), int(node)))
        obj = spawn.packet(pk, 0, len(pk))
        ex = ss.partial_extra(pk, 0, len(pk), obj["section"])
        from ..spawner import header_offsets
        st = header_offsets(pk, 0)["state"]
        for key, val in (("char_name_at", ""), ("spec_char_at", cid)):     # the later one first: offsets hold
            if key in ex:
                pk = _set_sz(pk, ex[key], val, st)
        new.append((pk, upd))
        chars.append((cid, v, os.path.basename(f.replace("\\", "/")), comm))
    if new:
        allspawn = append_all_spawn(allspawn, new)
    return allspawn, chars, {"npc": len(new), "removed": len(old), "skipped": skipped, "template": tpl["name"]}
