"""Field layouts of spawn packets, per server-entity class, so a packet can be written the way the level editor keeps
spawn objects in spawn.part: a typed LTX stream (SIniFileStream: keys 000001, 000002, ... one per typed read, in the
order Spawn_Read reads them).

The readers below follow CSE_*::STATE_Read of the X-Ray sources (IX-Ray xrServerEntities), version branches
included, so packets of every game read with the version they were written with; the editor reads them back with
the same branches. Typed reads (r_u8, r_float, r_stringZ...) become keys; raw reads (NET_Packet::r) do not: the
editor cannot read raw data from an LTX, so vectors of plain numbers are written with a count of 0 (they hold only
run-time state: dynamic restrictions, group members).

A spawn entry does not say its class. classify() tries every class and keeps the ones that read the packet's state
exactly to its end; when several fit, a hint from the section name or a fixed order picks one (classes that read
the same fields give the same keys, so the choice only matters when the fields differ)."""
import math
import re
import struct


class Fail(Exception):
    pass


class R:
    """Reads a packet and records the typed values: [(type, value)]."""

    def __init__(self, b, p, end, v):
        self.b, self.p, self.end, self.v = b, p, end, v
        self.out = []
        self.shapes = []
        self.extra = {}

    def _get(self, fmt, n):
        if self.p + n > self.end:
            raise Fail("past the end")
        x = struct.unpack_from(fmt, self.b, self.p)
        self.p += n
        return x

    def u8(self):
        x = self._get("<B", 1)[0]
        self.out.append(("u8", x))
        return x

    def u16(self):
        x = self._get("<H", 2)[0]
        self.out.append(("u16", x))
        return x

    def u32(self):
        x = self._get("<I", 4)[0]
        self.out.append(("u32", x))
        return x

    def s32(self):
        x = self._get("<i", 4)[0]
        self.out.append(("s32", x))
        return x

    def u64(self):
        x = self._get("<Q", 8)[0]
        self.out.append(("u64", x))
        return x

    def f(self):
        x = self._get("<f", 4)[0]
        if not math.isfinite(x) or abs(x) > 1e9:
            raise Fail("bad float")
        self.out.append(("f", x))
        return x

    def v3(self):
        x = self._get("<3f", 12)
        if not all(math.isfinite(c) and abs(c) < 1e7 for c in x):
            raise Fail("bad vector")
        self.out.append(("v3", x))
        return x

    def sz(self):
        e = self.b.find(b"\0", self.p, self.end)
        if e < 0:
            raise Fail("no string end")
        raw = self.b[self.p:e]
        if any(c < 9 or c in (11, 12) or 13 < c < 32 for c in raw):
            raise Fail("not text")
        self.p = e + 1
        s = raw.decode("cp1251", "replace")
        self.out.append(("s", s))
        return s

    def raw(self, n):
        if self.p + n > self.end:
            raise Fail("past the end")
        self.p += n

    def vec_raw(self, size):
        """load_data of a vector of plain numbers: a typed u32 count, then raw items (written with count 0)."""
        n = self._get("<I", 4)[0]
        if n > 4096:
            raise Fail("bad count")
        self.out.append(("u32", 0))
        self.raw(n * size)

    def fixed_raw(self):
        """A FixedVector of chars read only from binary packets (the human brain's preferences)."""
        n = self._get("<I", 4)[0]
        if n > 16:
            raise Fail("bad count")
        self.raw(n)


# ---- base parts
def visual(r):
    r.extra.setdefault("visual_at", r.p)        # where the model name is (the spawner puts another one there)
    r.sz()
    if r.v > 103:
        r.u8()


def motion(r):
    r.sz()


def cform(r):
    n = r.u8()
    r.extra.setdefault("shapes_at", [])
    for _ in range(n):
        t = r.u8()
        rec = {"type": t, "at": r.p, "i": len(r.out)}   # where its numbers are: in the packet, among the values
        if t == 0:
            r.shapes.append((0, r.v3(), r.f()))
        elif t == 1:
            r.shapes.append((1, [r.v3() for _ in range(4)]))
        else:
            raise Fail("bad shape")
        r.extra["shapes_at"].append(rec)


def ph_skeleton(r):
    r.sz()
    fl = r.u8()
    r.u16()
    if fl & 4:                    # saved bones: run-time physics state, not kept
        raise Fail("saved physics data")


def alife_object(r):
    v = r.v
    if v >= 1:
        if v > 24:
            if v < 83:
                r.f()
        else:
            r.u8()
        if v < 83:
            r.u32()
        if v < 4:
            r.u16()
        r.extra.setdefault("graph_at", r.p)     # game vertex, distance (a stalker's come after its trader part)
        r.u16()
        r.f()
    if v >= 4:
        r.u32()
    if v >= 8:
        r.extra.setdefault("node_at", r.p)
        r.u32()
    if 22 < v <= 79:
        r.u16()
    if 23 < v < 84:
        r.sz()
    if v > 49:
        r.u32()
    if v > 57:
        r.extra["ini_at"], r.extra["ini_i"] = r.p, len(r.out)   # custom data (logic): a copy gets none
        r.sz()
    if v > 61:
        r.extra["story_at"], r.extra["story_i"] = r.p, len(r.out)   # story id: unique in the game, a copy none
        r.u32()
    if v > 111:
        r.extra["spawn_story_at"] = r.p
        r.u32()


dynamic_object = alife_object


def dov(r):
    dynamic_object(r)
    if r.v > 31:
        visual(r)


def ph_skeleton_object(r):
    dov(r)
    if r.v >= 64:
        ph_skeleton(r)


def space_restrictor(r):
    dynamic_object(r)
    cform(r)
    if r.v > 74:
        r.u8()


def wallmark(r):
    space_restrictor(r)
    r.sz(), r.sz(), r.f(), r.f(), r.f()


def level_changer(r):
    space_restrictor(r)
    if r.v < 34:
        r.u32(), r.u32()
    else:
        r.extra["next_graph_at"] = r.p           # graph point of the destination (a global number)
        r.extra["next_graph"] = r.u16()
        r.extra["next_node_at"] = r.p           # node of the destination on the other level
        r.u32(), r.f(), r.f(), r.f()
        if r.v <= 53:
            r.f()
        else:
            r.v3()
    r.extra["level"], r.extra["point"] = r.sz(), r.sz()
    if r.v > 116:
        r.u8()


def object_physic(r):
    v = r.v
    if v >= 14:
        if v >= 16:
            dynamic_object(r)
            if v > 31:
                visual(r)
            if v < 32:
                visual(r)
        else:
            alife_object(r)
            visual(r)
    if v >= 64:
        ph_skeleton(r)
    r.u32(), r.f()
    if v > 9:
        r.sz()
    if 28 < v < 65:
        r.sz()
    if v < 64:
        fl = r.u8() if v > 39 else 0
        if v > 56:
            r.u16()
        if v > 60 and fl & 4:
            raise Fail("saved physics data")


def hanging_lamp(r):
    v = r.v
    if v > 20:
        dov(r)
    if v >= 69:
        ph_skeleton(r)
    if v < 32:
        visual(r)
    if v < 49:
        r.u32(), r.sz(), r.sz(), r.sz(), r.f()
        r.raw(1)                                   # r_angle8
        if v > 10:
            r.f()
        if v > 11:
            r.u16()
        if v > 12:
            r.f()
        if v > 17:
            r.sz()
        if v > 42:
            r.sz(), r.f()
        if v > 43:
            r.sz()
        if v > 44:
            r.f()
    else:
        r.extra["lamp_at"], r.extra["lamp_i"] = r.p, len(r.out)   # main colour, brightness, animator, range
        r.u32(), r.f(), r.sz(), r.f(), r.u16(), r.sz(), r.sz(), r.f()
    if v > 55:
        r.f(), r.f(), r.f(), r.sz(), r.sz(), r.sz(), r.f(), r.sz(), r.f()
    if v > 96:
        r.sz()
    if v > 118:
        r.f(), r.f(), r.f()


def helicopter(r):
    dov(r)
    motion(r)
    if r.v >= 69:
        ph_skeleton(r)
    r.sz(), r.sz()


def car(r):
    dov(r)
    if r.v > 65:
        ph_skeleton(r)
    if 52 < r.v < 55:
        r.f()
    if r.v > 92:
        r.f()


def breakable(r):
    dov(r)
    r.f()


def climable(r):
    if r.v == 99:
        alife_object(r)
    if r.v > 99:
        dynamic_object(r)
    cform(r)
    if r.v > 126:
        r.sz()


def team_base_zone(r):
    space_restrictor(r)
    r.u8()


def team_capture_zone(r):
    space_restrictor(r)
    r.u8(), r.sz()


def interactive(r):
    dov(r)
    if r.v > 124:
        r.u8(), r.u8()


def inventory_box(r):
    dov(r)
    if r.v > 124:
        r.u8(), r.u8(), r.sz()


def inventory_item(r):
    if r.v > 52:
        r.f()
    if r.v > 123:
        n = r.u32()
        if n > 64:
            raise Fail("bad count")
        for _ in range(n):
            r.sz()


def item(r):
    dov(r)
    inventory_item(r)


def item_v20(r):
    if r.v > 20:
        item(r)


def weapon(r):
    item(r)
    v = r.v
    r.u16()
    if v > 134:
        r.u16(), r.u16()
    else:
        r.u16()
    r.u8()
    if v > 40:
        r.u8()
    if v > 46:
        r.u8()
    if v > 122:
        r.u8()
    if v > 128:
        r.u8()
    if v > 129:
        r.f()
    if v > 130:
        r.u8()
    if v > 131:
        r.u8()
    if v > 132:
        r.u16()


def weapon_wgl(r):
    weapon(r)
    if r.v > 133:
        r.u8()


def ammo(r):
    item(r)
    r.u16()


def pda(r):
    item(r)
    if r.v > 58:
        r.u16()
    if r.v > 89:
        if r.v < 98:
            r.raw(8)
        else:
            r.sz(), r.sz()


def document(r):
    item(r)
    if r.v < 98:
        r.u16()
    else:
        r.sz()


def trader_abstract(r):
    v = r.v
    if v > 19:
        if v < 108:
            r.u32()
        if v < 36:
            r.vec_raw(2)
        if v > 62:
            r.u32()
        if 75 < v < 98:
            r.s32()
        elif v >= 98:
            r.extra["spec_char_at"] = r.p           # the specific character (its visual, name, community)
            r.sz()
        if v > 77:
            r.u32()
        if 81 < v < 96:
            r.s32()
        elif v > 95:
            r.extra["profile_at"] = r.p
            r.sz()
        if v > 85:
            r.s32()
        if v > 86:
            r.s32(), r.s32()
        if v > 104:
            r.extra["char_name_at"] = r.p
            r.sz()
    if v > 124:
        r.u8(), r.u8()


def trader(r):
    dov(r)
    trader_abstract(r)
    v = r.v
    if 35 < v < 118:
        r.u32()
    if 29 < v < 118:
        for _ in range(r.u32()):
            r.sz(), r.u32()
            for _ in range(r.u32()):
                r.sz(), r.u32(), r.u32()
    if 30 < v < 118:
        for _ in range(r.u32()):
            r.sz(), r.u32(), r.f(), r.f()


def anomaly_zone(r):
    space_restrictor(r)
    v = r.v
    r.extra["max_power_at"], r.extra["max_power_i"] = r.p, len(r.out)
    r.extra["max_power"] = r.f()
    if v < 113:
        r.f(), r.u32()
    if 66 < v < 118:
        r.u32()
    if v > 102:
        r.u32()
    if v > 105:
        r.u32(), r.u32()
    if v > 106:
        r.u32()


def anomalous_zone(r):
    anomaly_zone(r)
    v = r.v
    if v > 21:
        r.extra["offline_radius"] = r.f()      # m_offline_interactive_radius: the area of its artefacts
        if v < 113:
            r.f()
            for _ in range(r.u16()):
                r.sz()
                r.f() if v > 26 else r.u32()
    if v > 25:
        r.extra["art_count_at"] = r.p          # m_artefact_spawn_count (u16), m_artefact_position_offset (u32)
        r.extra["art_count_i"] = len(r.out)
        r.extra["art_count"] = r.u16()
        r.extra["art_offset_at"] = r.p
        r.u32()
    if 27 < v < 67:
        r.u32()
    if 38 < v < 113:
        r.f()
    if 78 < v < 113:
        r.f(), r.f(), r.f()
    if v == 102:
        r.u32()


def torrid_zone(r):
    anomaly_zone(r)
    motion(r)


def zone_visual(r):
    anomalous_zone(r)
    visual(r)
    r.sz(), r.sz()


def creature(r):
    dov(r)
    v = r.v
    r.u8(), r.u8(), r.u8()
    if v > 18:
        r.f()
    if v < 32:
        visual(r)
    if v > 87:
        r.vec_raw(2), r.vec_raw(2)
    if v > 94:
        r.u16()
    if v > 115:
        r.u64()


def monster_abstract(r):
    creature(r)
    v = r.v
    if v > 72:
        r.sz()
        if v > 73:
            r.sz()
    if v > 111:
        r.u16()
    if v > 113:
        x = r._get("<B", 1)[0]               # a raw bool in packets, a typed u16 in the LTX
        if x > 1:
            raise Fail("bad bool")
        r.out.append(("u16", x))


def actor(r):
    if r.v < 21:
        raise Fail("old actor")
    creature(r)
    trader_abstract(r)
    if r.v < 32:
        visual(r)
    if r.v > 91:
        ph_skeleton(r)
    if r.v > 88:
        r.u16()


def crow(r):
    if r.v > 20:
        creature(r)
        if r.v < 32:
            visual(r)


def rat(r):
    monster_abstract(r)
    r.f(), r.f()
    if r.v <= 5:
        r.f()
    for _ in range(9):
        r.f()
    r.u16()
    r.f(), r.f(), r.f(), r.f()
    r.u16()
    r.f(), r.f(), r.f()
    inventory_item(r)


def zombie(r):
    monster_abstract(r)
    r.f(), r.f()
    if r.v <= 5:
        r.f()
    for _ in range(6):
        r.f()
    r.u16()
    r.f(), r.f()


def monster_base(r):
    monster_abstract(r)
    if r.v >= 68:
        ph_skeleton(r)
    if r.v >= 109:
        r.u16()


def human_brain(r):
    v = r.v
    if v <= 19:
        return
    if v < 110:
        r.vec_raw(4)
        r.u32()                                        # vector<bool>: count, then mask words
        raise Fail("old brain")
    if v <= 35:
        return
    if v < 110:
        r.sz()
    if v < 118:
        r.vec_raw(2)
    r.fixed_raw()
    r.fixed_raw()


def human_abstract(r):
    trader_abstract(r)
    monster_abstract(r)
    human_brain(r)
    if 110 <= r.v < 112:
        r.raw(2)


def stalker(r):
    human_abstract(r)
    if r.v > 67:
        ph_skeleton(r)
    if 90 < r.v < 111:
        r.u8()


def online_offline_group(r):
    dynamic_object(r)
    r.vec_raw(2)


def smart_cover(r):
    dynamic_object(r)
    cform(r)
    r.sz(), r.f()
    if r.v >= 120:
        r.f(), r.f()
    if r.v >= 122:
        r.u8()
    if r.v >= 128:
        r.u8()


def graph_point(r):
    r.sz()
    if r.v < 33:
        r.u32()
    else:
        r.sz()
    r.u8(), r.u8(), r.u8(), r.u8()


# ---- what the game's scripts add after the engine's fields (CoP: se_zones, smart_terrain, se_smart_cover,
# se_level_changer, se_stalker, se_monster, se_actor, sim_squad_scripted); fresh spawns hold the empty forms.
def ctime(r):
    if r.u8() not in (0, 255):
        r.u8(), r.u8(), r.u8(), r.u8(), r.u8(), r.u16()


def t_zone(r):
    if r.u8():
        ctime(r)


def t_level_changer(r):
    r.u8(), r.sz(), r.u16()


def t_smart_cover(r):
    r.sz()
    for _ in range(r.u8()):
        r.sz(), r.u8()


def t_smart_terrain(r):
    for _ in range(r.u8()):
        r.u16()
    for _ in range(r.u8()):
        r.u16(), r.u8(), r.u8(), r.u8(), r.sz()
    for _ in range(r.u8()):
        r.u8()
        ctime(r)
    if r.u8():
        r.u8()
        ctime(r)
        r.u16()
    if r.u8():
        for _ in range(r.u8()):
            r.sz(), r.u8()
        if r.u8():
            ctime(r)
    r.u8()
    r.u16()


def t_stalker(r):
    r.sz(), r.sz(), r.u8()


def t_monster(r):
    r.sz(), r.sz()


def t_actor(r):
    r.u8(), r.u16()


def t_squad(r):
    r.sz(), r.sz(), r.sz(), r.sz(), r.u16()


# SoC and CS (se_stalker, se_monster, smart_terrain, se_respawn, sim_faction of their scripts)
def _job_online(r):
    if r.u8() == 3:
        r.sz()


def t_stalker_soc(r):
    _job_online(r)
    r.u8()


def t_stalker_cs(r):
    _job_online(r)
    r.u8(), r.sz(), r.u8()


def t_monster_cs(r):
    _job_online(r)
    r.sz(), r.u8()


def t_smart_terrain_soc(r):
    ctime(r)
    ctime(r)
    if r.u8():
        raise Fail("a working gulag")


def t_respawn(r):
    for _ in range(r.u8()):
        r.u16()


def t_smart_terrain_cs(r):
    r.u8(), r.sz(), r.u16(), r.sz()                       # combat manager
    if r.u8():
        ctime(r)
    for _ in range(r.u8()):
        r.sz(), r.sz(), r.u8(), r.u8(), r.u8()
        for _ in range(3):
            if r.u8():
                ctime(r)
        r.f()
    r.u8()
    for _ in range(r.u8()):
        r.sz()
    r.u8()                                                # cover manager
    for _ in range(r.u8()):
        r.u16(), r.u32(), r.f(), r.f(), r.f(), r.f(), r.f(), r.f(), r.u8()
    r.u16(), r.u16()
    for _ in range(r.u8()):
        r.u16(), r.u8(), r.u8(), r.u8(), r.sz()
    for _ in range(r.u8()):
        r.u8()
        ctime(r)
    r.u16()


def t_sim_faction(r):
    r.u8(), r.u8(), r.u8()
    ctime(r)
    for _ in range(r.u8()):
        r.sz(), r.u16()
    for _ in range(r.u8()):
        r.u16(), r.u16()
    for _ in range(r.u8()):
        r.u16(), r.u8()
    if r.u16():
        raise Fail("faction squads")
    r.u16()


SCRIPT_TAILS = {
    "CSE_ALifeAnomalousZone": [t_zone], "CSE_ALifeZoneVisual": [t_zone], "CSE_ALifeTorridZone": [t_zone],
    "CSE_ALifeLevelChanger": [t_level_changer], "CSE_SmartCover": [t_smart_cover],
    "CSE_ALifeSpaceRestrictor": [t_smart_terrain, t_smart_terrain_cs, t_smart_terrain_soc, t_respawn, t_sim_faction],
    "CSE_ALifeHumanStalker": [t_stalker, t_stalker_cs, t_stalker_soc],
    "CSE_ALifeMonsterBase": [t_monster, t_monster_cs, t_stalker_soc],
    "CSE_ALifeCreatureActor": [t_actor], "CSE_ALifeOnlineOfflineGroup": [t_squad],
}


# class -> reader; the order breaks ties (the more fields a class reads, the earlier it is tried)
CLASSES = [
    ("CSE_ALifeHumanStalker", stalker),
    ("CSE_ALifeMonsterBase", monster_base),
    ("CSE_ALifeMonsterRat", rat),
    ("CSE_ALifeMonsterZombie", zombie),
    ("CSE_ALifeCreatureActor", actor),
    ("CSE_ALifeCreatureCrow", crow),
    ("CSE_ALifeCreaturePhantom", creature),
    ("CSE_ALifeTrader", trader),
    ("CSE_ALifeItemWeaponMagazinedWGL", weapon_wgl),
    ("CSE_ALifeItemWeapon", weapon),
    ("CSE_ALifeItemPDA", pda),
    ("CSE_ALifeItemDocument", document),
    ("CSE_ALifeItemAmmo", ammo),
    ("CSE_ALifeItem", item),
    ("CSE_ALifeObjectHangingLamp", hanging_lamp),
    ("CSE_ALifeHelicopter", helicopter),
    ("CSE_ALifeCar", car),
    ("CSE_ALifeObjectPhysic", object_physic),
    ("CSE_ALifePHSkeletonObject", ph_skeleton_object),
    ("CSE_ALifeInventoryBox", inventory_box),
    ("CSE_ALifeInteractiveObject", interactive),
    ("CSE_ALifeObjectBreakable", breakable),
    ("CSE_ALifeZoneVisual", zone_visual),
    ("CSE_ALifeAnomalousZone", anomalous_zone),
    ("CSE_ALifeTorridZone", torrid_zone),
    ("CSE_ALifeAnomalyZone", anomaly_zone),
    ("CSE_ALifeLevelChanger", level_changer),
    ("CSE_ALifeDynamicWallmark", wallmark),
    ("CSE_ALifeSpaceRestrictor", space_restrictor),
    ("CSE_SmartCover", smart_cover),
    ("CSE_ALifeObjectClimable", climable),
    ("CSE_ALifeOnlineOfflineGroup", online_offline_group),
    ("CSE_ALifeDynamicObjectVisual", dov),
    ("CSE_ALifeGraphPoint", graph_point),
    ("CSE_ALifeDynamicObject", dynamic_object),
    ("CSE_ALifeTeamCaptureZone", team_capture_zone),   # multiplayer only
    ("CSE_ALifeTeamBaseZone", team_base_zone),
]
SHAPED = {"CSE_ALifeSpaceRestrictor", "CSE_ALifeLevelChanger", "CSE_ALifeDynamicWallmark", "CSE_ALifeTeamBaseZone",
          "CSE_ALifeTeamCaptureZone", "CSE_ALifeAnomalyZone", "CSE_ALifeAnomalousZone", "CSE_ALifeTorridZone",
          "CSE_ALifeZoneVisual", "CSE_SmartCover", "CSE_ALifeObjectClimable"}
HINTS = [(re.compile(r"^graph_point$"), ("CSE_ALifeGraphPoint",)),
         (re.compile(r"breakable"), ("CSE_ALifeObjectBreakable",)),
         (re.compile(r"climable"), ("CSE_ALifeObjectClimable",)),
         (re.compile(r"^(wpn_|grenade_)"), ("CSE_ALifeItemWeaponMagazinedWGL", "CSE_ALifeItemWeapon")),
         (re.compile(r"^ammo_"), ("CSE_ALifeItemAmmo",)),
         (re.compile(r"(zone_|_zone$|^fireball|^torrid)"), ("CSE_ALifeZoneVisual", "CSE_ALifeAnomalousZone",
                                                           "CSE_ALifeTorridZone", "CSE_ALifeAnomalyZone")),
         (re.compile(r"^(space_restrictor|smart_terrain|level_changer)"), ("CSE_ALifeSpaceRestrictor",
                                                                          "CSE_ALifeLevelChanger"))]


def header(b, p, end):
    """Spawn_Read's header -> (typed values as the editor writes them, version, offset of STATE, its end)."""
    r = R(b, p, end, 0)
    if r.u16() != 1:
        raise Fail("not a spawn packet")
    r.sz(), r.sz(), r.u8(), r.u8(), r.v3(), r.v3(), r.u16(), r.u16(), r.u16(), r.u16()
    flags = r.u16()
    v = r.u16() if flags & 0x20 else 0
    if v == 0:
        raise Fail("no version")
    if v > 120:
        r.u16()
    if v > 69:
        r.u16()
    if v > 70:
        n = r._get("<H", 2)[0] if v > 93 else r._get("<B", 1)[0]
        r.raw(n)
        r.out.append(("u16", 0))           # client data: raw, so none in the LTX
    if v > 79:
        r.u16()
    if v < 112:
        if v > 82:
            r.f()
        if v > 83:
            r.u32(), r.sz(), r.u32(), r.u32(), r.u64()
        if v > 84:
            r.u64(), r.u64()
    size = r._get("<H", 2)[0]
    r.out.append(("u16", 0))               # the state size: the editor writes 0 here and fixes it in the packet
    return r.out, v, r.p, r.p + size - 2


def classify(b, p, end, section=""):
    """-> (class name, typed values of the whole packet, shapes, extra fields) or raises Fail."""
    head, v, q, qe = header(b, p, end)
    if qe > end:
        raise Fail("state past the packet")
    fits = []
    for name, fn in CLASSES:
        r = R(b, q, qe, v)
        try:
            fn(r)
        except (Fail, struct.error):
            continue
        if r.p == qe:
            fits.append((name, r.out, r.shapes, r.extra))
            continue
        p0, n0 = r.p, len(r.out)
        for tail in SCRIPT_TAILS.get(name, ()):
            r.p = p0
            del r.out[n0:]
            try:
                tail(r)
            except (Fail, struct.error):
                continue
            if r.p == qe:
                fits.append((name, r.out, r.shapes, r.extra))
                break
    if not fits:
        raise Fail("no class reads this packet")
    for _n, _o, _s, ex in fits:
        ex["head_n"] = len(head)                 # values of the header before the state's (indices in "*_i")
    for rx, names in HINTS:
        if rx.search(section.lower()):
            for name, out, sh, ex in fits:
                if name in names:
                    return name, head + out, sh, ex
    return fits[0][0], head + fits[0][1], fits[0][2], fits[0][3]


def ini_value(t, x):
    """A typed value as CInifile writes it (u32 with %d: as a signed number)."""
    if t == "f":
        return f"{x:f}"
    if t == "v3":
        return ",".join(f"{c:f}" for c in x)
    if t == "s":
        return '"' + x + '"'
    if t == "u32":
        return str(x - (1 << 32) if x >= 1 << 31 else x)
    return str(x)



def partial_extra(b, p, end, section=""):
    """the extra fields (offsets) of a packet no class reads to the end: those of the class that reads furthest
    (a stalker of SoC's all.spawn stops 3 bytes short in its script tail) -> dict"""
    head, v, q, qe = header(b, p, end)
    best, ex = -1, {}
    for _name, fn in CLASSES:
        r = R(b, q, qe, v)
        try:
            fn(r)
        except (Fail, struct.error, ValueError, IndexError):
            pass
        if r.p > best:
            best, ex = r.p, r.extra
    return ex
