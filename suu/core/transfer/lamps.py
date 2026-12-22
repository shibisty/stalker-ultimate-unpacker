"""Metro's lamps as the game's hanging lamps (CHangingLamp) in all.spawn.

R2 does not draw the lights of level chunk 6 (only with r2_allow_r1_lights): the lamps an X-Ray level shows at
run time are spawn objects - SoC's underground levels hold hundreds of lights_hanging_lamp. A template of that
section is copied (spawner.make_packet) to each Metro lamp, without a model (CHangingLamp lights at its own place
then), with the Metro lamp's colour, brightness and range, for R2 (R1 has the level's lamps). Bulbs close together are merged into one lamp and shadows are kept sparse: R2
tests every light on its own each frame, and a crowd of overlapping ones flickers as the camera moves.
Lamps of an earlier export of the level (suu_<level>_lamp_*) are removed first.
A lamp with "dir" (a unit vector) and "cone" (the full angle, radians) is a spot: flTypeSpot, the cone, the object
turned so that its k axis (XFORM().k, CHangingLamp's light direction without a bone) goes along dir; spots are not
merged."""
import re
import struct

import numpy as np

TEMPLATE_SECTIONS = ("lights_hanging_lamp", "hanging_lamp")
FL_CAST_SHADOW, FL_R1, FL_R2, FL_SPOT = 1 << 1, 1 << 2, 1 << 3, 1 << 4
SHADOW_RANGE = 4.0           # a lamp reaching this far may cast shadows (small ones do not: they cost)
SHADOW_SPACING = 6.0         # ... and only when no other shadowed lamp is this close (R2 lights flicker in crowds)
MERGE_RADIUS = 4.0           # Metro's lamps within this of each other (a fixture of several bulbs) become one
MAX_GAIN = 1.3               # a merged lamp is at most this much brighter than its brightest bulb
MIN_RANGE, MAX_RANGE = 2.0, 30.0


def merge(lamps, radius=MERGE_RADIUS):
    """lamps close together -> one lamp each group: the light-weighted centre, the colour of the brightest one,
    the brightness summed (capped at MAX_GAIN x the brightest) and the range grown by the group's size.
    R2 tests and draws each light on its own: a crowd of overlapping ones pops in and out as the camera moves."""
    spots = [dict(lp, bulbs=1) for lp in lamps if lp.get("dir") is not None]
    lamps = [lp for lp in lamps if lp.get("dir") is None]
    if not lamps:
        return spots
    P = np.array([lp["pos"] for lp in lamps], np.float64)
    B = np.array([float(lp.get("brightness", 1.0)) for lp in lamps])
    A = np.array([str(lp.get("anim") or "") for lp in lamps], object)
    order = np.argsort(-B, kind="stable")
    used = np.zeros(len(P), bool)
    out = []
    for i in order:
        if used[i]:
            continue
        grp = np.nonzero(~used & (np.linalg.norm(P - P[i], axis=1) < radius) & (A == A[i]))[0]   # a blinking one apart
        used[grp] = True
        w = B[grp] / max(B[grp].sum(), 1e-6)
        c = (P[grp] * w[:, None]).sum(0)
        spread = float(np.linalg.norm(P[grp] - c, axis=1).max()) if len(grp) > 1 else 0.0
        out.append({"pos": c, "color": lamps[i].get("color", (1, 1, 1)), "anim": lamps[i].get("anim", ""),
                    "brightness": float(min(B[grp].sum(), MAX_GAIN * B[i])),
                    "range": float(max(float(lamps[j].get("range", 8.0)) for j in grp) + spread),
                    "bulbs": int(len(grp))})
    return out + spots


def angles_of(d):
    """a direction -> the spawn angles (x, y, z) whose Fmatrix::setXYZ (setHPB(y, x, z)) has k along it"""
    d = np.asarray(d, np.float64)
    d = d / (np.linalg.norm(d) or 1.0)
    return (float(np.arcsin(np.clip(d[1], -1.0, 1.0))), float(np.arctan2(-d[0], d[2])), 0.0)


def pick_shadows(lamps, spacing=SHADOW_SPACING):
    """-> [bool]: the brightest lamps first, each keeps its shadow only with no shadowed lamp within spacing"""
    P = np.array([lp["pos"] for lp in lamps], np.float64).reshape(-1, 3)
    out = [False] * len(lamps)
    chosen = []
    for i in sorted(range(len(lamps)), key=lambda k: -float(lamps[k]["brightness"]) * float(lamps[k]["range"])):
        if float(lamps[i]["range"]) < SHADOW_RANGE:
            continue
        if all(np.linalg.norm(P[i] - P[j]) >= spacing for j in chosen):
            chosen.append(i)
            out[i] = True
    return out


def _sz(b, p):
    e = b.index(b"\0", p)
    return e + 1


def _tail_end(b, p, v):
    """the end of CSE_ALifeObjectHangingLamp's own fields (v >= 49) that start at p"""
    p += 8                                   # colour, brightness
    p = _sz(b, p)                            # colour animator
    p += 6                                   # range, flags
    p = _sz(b, p)                            # startup animation
    p = _sz(b, p)                            # fixed bones
    p += 4                                   # health
    if v > 55:
        p += 12                              # virtual size, ambient radius, ambient power
        p = _sz(b, _sz(b, _sz(b, p)))        # ambient texture, light texture, ambient bone
        p += 4                               # spot cone angle
        p = _sz(b, p)                        # glow texture
        p += 4                               # glow radius
    if v > 96:
        p = _sz(b, p)                        # main bone
    return p


def with_animators(lamps, lanims):
    """the lamps with a colour animation the game has (lanims.xr): Metro's own name when the game has it (Metro took
    X-Ray's: koster, koster_00, koster_01, light\\light_omni_blue_idle...), a fire's (koster_*) else "koster",
    else none"""
    data = lanims or b""

    def has(n):
        # a whole name: "slow_blinking" is not "ui_slow_blinking"
        return bool(n) and re.search(rb"(?<![A-Za-z0-9_\\ ])" + re.escape(n.encode("cp1251", "replace")) + rb"\0",
                                     data) is not None
    out = []
    for lp in lamps:
        a = (lp.get("anim") or "").strip()
        if not has(a):
            a = "koster" if a.lower().startswith("koster") and has("koster") else ""
        out.append(dict(lp, anim=a))
    return out


def lamp_fields(color, brightness, rng, v, shadow, anim="", cone=None):
    """the bytes of the lamp's own fields (as _tail_end reads them)"""
    c = np.clip(np.asarray(color[:3], np.float64), 0, None)
    top = float(c.max()) if c.max() > 0 else 1.0
    if top > 1.0:                            # a colour over 1: the rest goes to the brightness
        c, brightness = c / top, brightness * top
    r, g, b_ = (int(round(x * 255)) for x in c)
    argb = (255 << 24) | (r << 16) | (g << 8) | b_
    flags = FL_R2 | (FL_CAST_SHADOW if shadow else 0) | (FL_SPOT if cone else 0)   # R1 has the level's own lamps
    out = (struct.pack("<If", argb, float(brightness)) + anim.encode("cp1251", "replace") + b"\0"
           + struct.pack("<fH", float(rng), flags) + b"\0\0")
    out += struct.pack("<f", 100.0)                              # health (as the game's own lamps have)
    if v > 55:
        out += (struct.pack("<3f", 0.0, 0.0, 0.0) + b"\0\0\0" + struct.pack("<f", float(cone or 0.0)) + b"\0"
                + struct.pack("<f", 0.0))
    if v > 96:
        out += b"\0"
    return out


def add(allspawn, level, lamps, ai, ct, graph_pos=None):
    """allspawn bytes; lamps: [{"pos", "color", "brightness", "range"}] (metro_scene.lamps_of). -> (bytes, report)"""
    from .. import spawn, spawn_schema as ss
    from ..spawner import all_spawn_next_id, append_all_spawn, header_offsets, make_packet, remove_all_spawn
    prefix = f"suu_{level}_lamp_"
    objs = spawn.all_spawn(allspawn)
    old = [o["name"] for o in objs if o["name"].startswith(prefix)]
    if old:
        allspawn, _n = remove_all_spawn(allspawn, old)
        objs = spawn.all_spawn(allspawn)
    tpl = next((o for sec in TEMPLATE_SECTIONS for o in objs if o["section"] == sec), None)
    if tpl is None:
        return allspawn, {"lamps": 0, "error": "no hanging lamp in all.spawn to copy"}
    sid = all_spawn_next_id(allspawn)
    bulbs = len(lamps)
    lamps = merge(lamps)
    for lp in lamps:
        lp["range"] = float(np.clip(lp["range"], MIN_RANGE, MAX_RANGE))
    shadow_of = pick_shadows(lamps)
    new, skipped, shadows = [], 0, 0
    P = ai.positions()
    for k, lp in enumerate(lamps):
        pos = np.asarray(lp["pos"], np.float32)
        node = ai.vertex_id(pos)
        if node < 0:
            node = ai.nearest_vertex(pos, 30.0)
        if node < 0:                         # far from any node: the nearest one, whatever the distance
            node = int(np.argmin(((P - pos) ** 2).sum(1))) if len(P) else -1
        if node < 0:
            skipped += 1
            continue
        gv, dist = int(ct.cells["g"][node]), float(ct.cells["d"][node])
        if dist > 1e6 and graph_pos and gv in graph_pos:
            dist = float(np.linalg.norm(np.asarray(graph_pos[gv]) - pos))
        name = re.sub(r"[^0-9a-z_]+", "_", f"{prefix}{k}")
        ang = angles_of(lp["dir"]) if lp.get("dir") is not None else (0.0, 0.0, 0.0)
        pk, upd = make_packet(allspawn, tpl, tpl["section"], name, tuple(float(x) for x in pos), ang,
                              sid + len(new), "", (gv, min(dist, 1000.0), int(node)))
        h = header_offsets(pk, 0)
        st, v = h["state"], h["version"]
        ex = ss.partial_extra(pk, 0, len(pk), tpl["section"])
        if "lamp_at" not in ex:
            skipped += 1
            continue
        a = ex["lamp_at"]
        e = _tail_end(pk, a, v)
        rng = lp["range"]
        shadow = shadow_of[k]
        body = lamp_fields(lp.get("color", (1, 1, 1)), float(lp.get("brightness", 1.0)), rng, v, shadow,
                           lp.get("anim", ""), lp.get("cone") if lp.get("dir") is not None else None)
        pk = bytearray(pk[:a] + body + pk[e:])
        size = struct.unpack_from("<H", pk, st - 2)[0] + len(body) - (e - a)
        struct.pack_into("<H", pk, st - 2, size)
        new.append((bytes(pk), upd))
        shadows += shadow
    if new:
        allspawn = append_all_spawn(allspawn, new)
    return allspawn, {"lamps": len(new), "bulbs": bulbs, "shadows": shadows, "removed": len(old), "skipped": skipped,
                      "template": tpl["name"]}


FIRE_TEMPLATES = ("campfire", "zone_flame_small")      # CS/CoP's campfire class, SoC's camp_fire_* zones


def add_fires(allspawn, level, fires, ai, ct, graph_pos=None):
    """Metro's campfires as copies of the game's own (the first camp_fire_* of SoC, else any of those sections), at
    the fire's place. Their light comes with Metro's lamps (koster). Earlier ones (suu_<level>_fire_*) go first.
    -> (bytes, report)"""
    from .. import spawn
    from ..spawner import all_spawn_next_id, append_all_spawn, make_packet, remove_all_spawn
    prefix = f"suu_{level}_fire_"
    objs = spawn.all_spawn(allspawn)
    old = [o["name"] for o in objs if o["name"].startswith(prefix)]
    if old:
        allspawn, _n = remove_all_spawn(allspawn, old)
        objs = spawn.all_spawn(allspawn)
    tpl = next((o for o in objs if o["section"] == "zone_flame_small" and o["name"].startswith("camp_fire")), None)
    tpl = tpl or next((o for sec in FIRE_TEMPLATES for o in objs if o["section"] == sec), None)
    if tpl is None:
        return allspawn, {"fires": 0, "error": "no campfire in all.spawn to copy"}
    sid = all_spawn_next_id(allspawn)
    new, skipped = [], 0
    for k, pos in enumerate(fires):
        pos = np.asarray(pos, np.float32)
        node = ai.vertex_id(pos)
        if node < 0:
            node = ai.nearest_vertex(pos, 20.0)
        if node < 0:
            skipped += 1
            continue
        gv, dist = int(ct.cells["g"][node]), float(ct.cells["d"][node])
        if dist > 1e6 and graph_pos and gv in graph_pos:
            dist = float(np.linalg.norm(np.asarray(graph_pos[gv]) - pos))
        try:
            pk, upd = make_packet(allspawn, tpl, tpl["section"], f"{prefix}{k}", tuple(float(x) for x in pos),
                                  (0.0, 0.0, 0.0), sid + len(new), None, (gv, min(dist, 1000.0), int(node)))
        except Exception:  # noqa: BLE001 - that one is left out
            skipped += 1
            continue
        new.append((pk, upd))
    if new:
        allspawn = append_all_spawn(allspawn, new)
    return allspawn, {"fires": len(new), "removed": len(old), "skipped": skipped, "template": tpl["name"]}


def add_ladders(allspawn, level, ladders, ai, ct, graph_pos=None):
    """Ladders as the game's climable objects (CSE_ALifeObjectClimable: a box; the engine takes its longest side as
    the ladder's axis, the thinnest as the normal, towards the climber): copies of one of the game's own, with
    the box and the turn of ours. ladders: [{"pos", "i", "j", "k", "half"}] (the box's axes in the world, half sizes
    along them, m). Earlier ones (suu_<level>_ladder_*) go first. -> (bytes, report)"""
    import struct
    from .. import spawn, spawn_schema as ss
    from ..spawner import all_spawn_next_id, append_all_spawn, make_packet, remove_all_spawn
    from ..xform import matrix_hpb
    prefix = f"suu_{level}_ladder_"
    objs = spawn.all_spawn(allspawn)
    old = [o["name"] for o in objs if o["name"].startswith(prefix)]
    if old:
        allspawn, _n = remove_all_spawn(allspawn, old)
        objs = spawn.all_spawn(allspawn)
    tpl = next((o for o in objs if "climable" in o["section"]), None)
    if tpl is None:
        return allspawn, {"ladders": 0, "error": "no climable object in all.spawn to copy"}
    sid = all_spawn_next_id(allspawn)
    new, skipped = [], 0
    for k, ld in enumerate(ladders):
        pos = np.asarray(ld["pos"], np.float32)
        R = np.array([ld["i"], ld["j"], ld["k"]], np.float64)
        R /= np.maximum(np.linalg.norm(R, axis=1), 1e-9)[:, None]
        half = [float(h) for h in ld["half"]]
        foot = pos - (R[1] * half[1]).astype(np.float32)
        node = ai.vertex_id(foot)
        if node < 0:
            node = ai.nearest_vertex(foot, 20.0)
        if node < 0:
            skipped += 1
            continue
        gv, dist = int(ct.cells["g"][node]), float(ct.cells["d"][node])
        if dist > 1e6 and graph_pos and gv in graph_pos:
            dist = float(np.linalg.norm(np.asarray(graph_pos[gv]) - pos))
        h, p_, b = matrix_hpb(R)
        try:
            pk, upd = make_packet(allspawn, tpl, tpl["section"], f"{prefix}{k}", tuple(float(x) for x in pos),
                                  (float(p_), float(h), float(b)), sid + len(new), None,
                                  (gv, min(dist, 1000.0), int(node)))
            _c, _v, _sh, ex = ss.classify(pk, 0, len(pk), tpl["section"])
            rec = next(r_ for r_ in ex.get("shapes_at", []) if r_["type"] == 1)
            buf = bytearray(pk)
            struct.pack_into("<12f", buf, rec["at"], half[0], 0, 0, 0, half[1], 0, 0, 0, half[2], 0, 0, 0)
            pk = bytes(buf)
        except Exception:  # noqa: BLE001 - that one is left out
            skipped += 1
            continue
        new.append((pk, upd))
    if new:
        allspawn = append_all_spawn(allspawn, new)
    return allspawn, {"ladders": len(new), "removed": len(old), "skipped": skipped, "template": tpl["name"]}
