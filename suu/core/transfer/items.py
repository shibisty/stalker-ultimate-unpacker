"""The things lying on a Metro level (ammo, medkits, filters, weapons) as the game's own items in all.spawn.

Each Metro class goes to an item section of the game (ITEMS); a template object of that section from all.spawn is
copied (spawner.make_packet: its custom data and story ids cleared) to the Metro position, with the graph point,
distance and node of the new level. A pickup's own model, written as a rigid OGF (meshes/metro/...), replaces the
item's visual in the packet; weapons keep the game's model (their bones carry the fire point and the addons).
Objects of an earlier export of the level (named suu_<level>_*) are removed first."""
import re

import numpy as np

# Metro class -> item section (SoC, CS and CoP have them all)
ITEMS = {"AMMO": "ammo_9x18_fmj", "MEDKIT": "medkit", "FILTER": "antirad", "GASMASK": "bandage",
         "WEAPON_REVOLVER": "wpn_pm", "WEAPON_DUPLET": "wpn_bm16", "WEAPON_UBLUDOK": "wpn_ak74u",
         "WEAPON_AK_74": "wpn_ak74", "WEAPON_UBOYNICHEG": "wpn_toz34", "WEAPON_DAGGER": "wpn_knife",
         "WEAPON_DYNAMITE": "grenade_f1", "WEAPON_PREVED": "wpn_svd", "WEAPON_VSV": "wpn_vintorez",
         "WEAPON_TIHAR": "wpn_mp5", "WEAPON_ITEM": None}
# Metro monster class -> the game's monsters to copy (the first section of all.spawn that starts with one of them);
# they keep the game's look and behaviour (Metro's models need their skeletons retargeted - later)
MONSTERS = {"NOSALIS": ("snork", "pseudodog", "dog"), "SIMPLE_NPC": ("snork", "pseudodog", "dog"),
            "NOSALIS_FEMALE": ("bloodsucker", "pseudodog", "dog"), "RAT": ("rat", "tushkano", "dog"),
            "WATCHMAN": ("dog", "pseudodog"), "LURKER": ("tushkano", "dog"), "HARPY": ("bloodsucker", "pseudodog"),
            "LIBRARIAN": ("gigant", "bloodsucker"), "DARK": ("controller", "bloodsucker"),
            "ARAHIND": ("snork", "dog"), "BIOMASS_LARGE": ("flesh", "boar")}
KEEP_VISUAL = ("wpn_", "grenade_")             # weapons: the game's model (fire bones, addons)
WEAPON_WORDS = [("ak", "wpn_ak74"), ("revolver", "wpn_pm"), ("duplet", "wpn_bm16"), ("ubludok", "wpn_ak74u"),
                ("uboy", "wpn_toz34"), ("shotgun", "wpn_toz34"), ("vsv", "wpn_vintorez"), ("tihar", "wpn_mp5"),
                ("preved", "wpn_svd")]


def is_monster(cls):
    return cls in MONSTERS or str(cls).startswith("monster:")


def section_of(cls, visual=""):
    """a class -> the game's section, or a tuple of monster kinds (the first one all.spawn has); a plugin may name
    them itself: "monster:dog|pseudodog" (kinds), "item:medkit" (a section)"""
    if str(cls).startswith("monster:"):
        return tuple(x for x in cls[8:].split("|") if x)
    if str(cls).startswith("item:"):
        return cls[5:]
    if cls in MONSTERS:
        return MONSTERS[cls]
    if cls not in ITEMS:
        return None
    s = ITEMS[cls]
    if s is None:                                    # Redux WEAPON_ITEM: the weapon by its model's name
        v = (visual or "").lower()
        s = next((x for w, x in WEAPON_WORDS if w in v), "wpn_pm")
    return s


def pickups(placed):
    """placed (foura_objects.place) -> [(cls, id, position, model file, preset)] of root items"""
    out = []
    for e, W, f, preset in placed:
        if (e["cls"] in ITEMS or e["cls"] in MONSTERS) and e.get("parent", 0xFFFF) == 0xFFFF:
            out.append((e["cls"], int(e["id"]), [float(v) for v in np.asarray(W)[3, :3]], f, preset or ""))
    return out


def add(allspawn, name, items, ai, ct, visuals=None, graph_pos=None, catalog=None):
    """allspawn bytes; items: [(cls, id, pos, model file, preset)] (pickups); ai: the level's LevelAI; ct: its cross
    table; visuals: {model file: "metro\\\\..."} of models written as OGF; graph_pos: {graph vertex: its position}.
    catalog: a spawner.Catalog - a section the game's all.spawn never placed (a quest item) is made as the spawner
    makes it: from an object of the same class, with the section's model.
    -> (bytes, report)"""
    from .. import spawn
    from ..spawner import all_spawn_next_id, append_all_spawn, make_packet, remove_all_spawn
    visuals = visuals or {}
    prefix = f"suu_{name}_"
    objs = spawn.all_spawn(allspawn)
    old = [o["name"] for o in objs if o["name"].startswith(prefix) 
           and not o["name"].startswith((prefix + "npc_", prefix + "lamp_", prefix + "fire_", prefix + "ladder_"))]
    if old:
        allspawn, _n = remove_all_spawn(allspawn, old)
        objs = spawn.all_spawn(allspawn)
    tpl = {}
    for o in objs:
        tpl.setdefault(o["section"], o)
    sid = all_spawn_next_id(allspawn)
    new, missing, nmon = [], {}, 0
    for cls, eid, pos, f, _preset in items:
        sec = section_of(cls, f)
        if isinstance(sec, tuple):             # a monster: the first kind the game's all.spawn has
            rank = lambda s_: (0 if s_.endswith(("_weak", "_normal")) else 1, s_)  # noqa: E731 - plain kinds first
            sec = next((s_ for pre in sec for s_ in sorted((x for x in tpl if x.startswith(pre)), key=rank)), sec[0])
        t = tpl.get(sec)
        entry = catalog.resolve(sec) if t is None and catalog is not None else None
        if t is None and entry is None:
            missing[sec] = missing.get(sec, 0) + 1
            continue
        node = ai.vertex_id(np.asarray(pos, np.float32))
        if node < 0:
            node = ai.nearest_vertex(np.asarray(pos, np.float32), 20.0)
        if node < 0:
            missing["(no node)"] = missing.get("(no node)", 0) + 1
            continue
        gv, dist = int(ct.cells["g"][node]), float(ct.cells["d"][node])
        if dist > 1e6 and graph_pos is not None and gv in graph_pos:     # an island the graph points do not reach
            dist = float(np.linalg.norm(np.asarray(graph_pos[gv]) - np.asarray(pos)))
        refs = (gv, min(dist, 1000.0), int(node))
        vis = None if sec.startswith(KEEP_VISUAL) or is_monster(cls) else visuals.get(f)
        nm = re.sub(r"[^0-9a-z_]+", "_", f"{prefix}{cls.split(':')[-1].split('|')[0].lower()}_{eid}")
        try:
            if t is None:
                pk, upd = catalog.build(entry, nm, tuple(pos), (0.0, 0.0, 0.0), sid + len(new), refs)
            else:
                pk, upd = make_packet(allspawn, t, sec, nm, tuple(pos), (0.0, 0.0, 0.0), sid + len(new), vis, refs)
        except Exception:  # noqa: BLE001 - a template the copier cannot read: that one is left out
            missing[sec] = missing.get(sec, 0) + 1
            continue
        new.append((pk, upd))
        nmon += is_monster(cls)
    if new:
        allspawn = append_all_spawn(allspawn, new)
    return allspawn, {"items": len(new) - nmon, "monsters": nmon, "removed": len(old), "missing": missing}
