"""The people of a Metro level as the game's stalkers: their Metro look (human_ogf on the game's stalker skeleton and
animations), a specific character each (config/gameplay/character_desc_metro_<level>.xml, listed in system.ltx
[profiles] specific_characters_files) whose <visual> is that model, and a stalker in all.spawn copied from one of the
game's (spawner.make_packet: logic and story ids cleared) with that specific character.

Who counts as a person: a root entity of level.bin (not the player) whose model has the Biped skeleton (bip01_pelvis,
bip01_head) - Metro's station people are NPC_FX / EFFECT / O_ENTITY / WOMAN / KID with scripted animation; here
they are stalkers of the "stalker" community without logic (they stand, look around, react)."""
import math
import os
import re
import struct

import numpy as np

SKIP = {"PLAYER", "PLAYERS_HANDS", "PLAYERS_KNIFE", "PLAYER_MAP"}
TEMPLATE_SECTIONS = ("stalker", "sim_stalker", "stalker_fresh_zombied")
ICON = "ui_npc_u_stalker_neytral_balon_1"
VOICE = "characters_voice\\human_01_ukr\\stalker\\"


def is_person(model):
    names = {b["name"].lower() for b in (model or {}).get("bones") or []}
    return "bip01_pelvis" in names and "bip01_head" in names and any("bones" in p for p in model.get("parts") or [])


def people(placed, model_of):
    """-> [(id, position, yaw, model file, preset)]"""
    out = []
    for e, W, f, preset in placed:
        if e["cls"] in SKIP or e.get("parent", 0xFFFF) != 0xFFFF:
            continue
        d = model_of(f)
        if not is_person(d):
            continue
        W = np.asarray(W, np.float64)
        fwd = W[2, :3]
        out.append((int(e["id"]), [float(v) for v in W[3, :3]], float(math.atan2(fwd[0], fwd[2])), f, preset or ""))
    return out


def write_models(items, model_of, tpl, tex, tex_name, out_gamedata):
    """the people's models as stalker OGFs (meshes/metro/<file>.ogf) -> {model key: visual name}"""
    from . import foura_model, human_ogf
    vis = {}
    for _id, _pos, _yaw, f, preset in items:
        key = f + ("@" + preset if preset else "")
        if key in vis:
            continue
        d = model_of(f)
        pre = next((p for p in d.get("presets") or [] if p["name"].lower() == preset), None) if preset else None
        parts = [p for p in foura_model.apply_preset(d["parts"], pre)
                 if not foura_model.COLLISION_RE.search(p.get("surface") or "")
                 and not foura_model.HIDDEN_TEX_RE.search(p["texture"])]
        for p in parts:
            tex.use(p["texture"], True)
        try:
            data, _rep = human_ogf.build(dict(d, parts=parts), tpl, tex_name)
        except ValueError:
            vis[key] = None
            continue
        rel = "metro/" + key.replace("@", "_")
        pth = os.path.join(out_gamedata, "meshes", *rel.split("/")) + ".ogf"
        os.makedirs(os.path.dirname(pth), exist_ok=True)
        with open(pth, "wb") as fo:
            fo.write(data)
        vis[key] = rel.replace("/", "\\")
    return vis


def characters_xml(level, chars):
    """chars: [(id, visual, name)] -> character_desc_metro_<level>.xml bytes"""
    out = ['<?xml version="1.0" encoding="windows-1251" ?>', "<xml>"]
    for cid, visual, name in chars:
        out += [f'\t<specific_character id="{cid}" no_random="1">', f"\t\t<name>{name}</name>", f"\t\t<icon>{ICON}</icon>",
                "\t\t<bio>metro</bio>", "\t\t<class>stalker</class>",
                "\t\t<community>stalker</community> <terrain_sect>stalker_terrain</terrain_sect>",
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
    from . import spawn, spawn_schema as ss
    from .spawner import all_spawn_next_id, append_all_spawn, make_packet, remove_all_spawn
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
    for eid, pos, yaw, f, preset in items:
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
        from .spawner import header_offsets
        st = header_offsets(pk, 0)["state"]
        for key, val in (("char_name_at", ""), ("spec_char_at", cid)):     # the later one first: offsets hold
            if key in ex:
                pk = _set_sz(pk, ex[key], val, st)
        new.append((pk, upd))
        chars.append((cid, v, os.path.basename(f.replace("\\", "/"))))
    if new:
        allspawn = append_all_spawn(allspawn, new)
    return allspawn, chars, {"npc": len(new), "removed": len(old), "skipped": skipped, "template": tpl["name"]}
