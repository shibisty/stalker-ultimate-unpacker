"""Anomalies, radiation and other shaped spawn objects (zones, restrictors) as the 3D view draws them: their shapes
(spheres and boxes of the SDK's attached shape object) as see-through volumes, coloured by kind.

The kind comes from the spawn section's name (zone_mosquito_bald_*, zone_witches_galantine_*, zone_radioactive_*,
zone_field_acidic_* ...), which every game keeps."""
import re

import numpy as np

# kind -> (rgb, alpha): strong colours for what hurts, faint for what only marks space
KINDS = {
    "gravi": ((0.62, 0.35, 0.95), 0.30),       # mosquito bald, gravitational, vortex (voronka), springboard
    "electra": ((0.35, 0.75, 1.0), 0.30),      # witches galantine, electra, tesla
    "fire": ((1.0, 0.45, 0.10), 0.30),         # burning fuzz / zharka, thermal
    "acid": ((0.45, 0.95, 0.25), 0.30),        # buzz / kisel, chemical, acidic
    "psy": ((1.0, 0.35, 0.75), 0.22),          # psy fields
    "teleport": ((0.25, 1.0, 0.95), 0.30),
    "mine": ((0.75, 0.15, 0.10), 0.18),        # mine fields
    "radio_weak": ((1.0, 0.92, 0.25), 0.14),
    "radio_average": ((1.0, 0.62, 0.15), 0.16),
    "radio_strong": ((1.0, 0.22, 0.12), 0.18),
    "anomal_zone": ((0.95, 0.95, 1.0), 0.10),  # CS / CoP: the area of an anomaly field (artefact layers)
    "zone": ((0.85, 0.85, 0.85), 0.22),        # some other anomaly
    "restrictor": ((0.45, 0.6, 0.85), 0.07),   # space restrictors, smart terrains, level changers ...
    "lamp": ((1.0, 0.82, 0.4), 0.06),
    "portal": ((0.35, 0.7, 1.0), 0.22),        # portals between sectors (View: portals)
    "ai_fill": ((0.3, 0.95, 0.45), 0.14),      # AI brushes: the grid grown here / taken out here
    "ai_erase": ((1.0, 0.3, 0.3), 0.14),
    "ai_refresh": ((1.0, 0.85, 0.3), 0.12),    # the ground changed: the grid grown again where it was          # a lamp's range (View: lamps' range; the selected one always)
}

_RULES = [
    (r"radio", None),
    (r"mine_field|minefield|^mine", "mine"),
    (r"mosquito|gravi|vortex|voronka|springboard|trampl|bald|mincer|myasorub|funnel", "gravi"),
    (r"witches|electr|tesla|galant", "electra"),
    (r"burn|fire|thermal|zhar|fuzz|torrid|flame", "fire"),
    (r"buzz|acid|kisel|chem|gas", "acid"),
    (r"psy", "psy"),
    (r"teleport", "teleport"),
    (r"anomal_zone", "anomal_zone"),
    (r"^zone_|_zone$|^zone|anomal", "zone"),
]


def kind_of(section, name=""):
    """The kind of a shaped spawn object from its section (and name, for CS/CoP anomal zones)."""
    s = (section or "").lower()
    n = (name or "").lower()
    if "anomal_zone" in n or "anomal_zone" in s:
        return "anomal_zone"
    for rx, kind in _RULES:
        if re.search(rx, s):
            if kind is None:                      # radiation: by strength
                return ("radio_strong" if "strong" in s else "radio_average" if "average" in s or "medium" in s
                        else "radio_weak")
            return kind
    return "restrictor"


def color_of(kind):
    return KINDS.get(kind, KINDS["restrictor"])


def _sphere(center, radius, rings=10, segs=16):
    v = []
    for i in range(rings + 1):
        th = np.pi * i / rings
        for j in range(segs):
            ph = 2 * np.pi * j / segs
            v.append([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
    v = np.asarray(v, np.float64)
    f = []
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            c, d = a + segs, b + segs
            f += [[a, c, b], [b, c, d]]
    return np.asarray(center, np.float64) + v * radius, v, np.asarray(f, np.int64)


_BOX_V = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], np.float64)
_BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                   [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)


def shapes_of(attached):
    """An SDK attached shape section ({shapes_count, shape_type_i, shape_center_i, shape_radius_i,
    shape_matrix_{i,j,k,c}_i}) -> [("sphere", center, radius) | ("box", 4x3 rows i, j, k, c)]."""
    out = []
    vec = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
    for i in range(int(attached.get("shapes_count", 0) or 0)):
        t = int(attached.get(f"shape_type_{i}", 0) or 0)
        try:
            if t == 0:
                out.append(("sphere", vec(attached[f"shape_center_{i}"]), float(attached[f"shape_radius_{i}"])))
            else:
                out.append(("box", np.array([vec(attached[f"shape_matrix_{k}_{i}"]) for k in "ijkc"], np.float64)))
        except (KeyError, ValueError):
            continue
    return out


def shape_mesh(shapes):
    """Shapes (in the object's own space) -> (pos, nor, idx) of one mesh."""
    P, N, F = [], [], []
    base = 0
    for sh in shapes:
        if sh[0] == "sphere":
            p, n, f = _sphere(sh[1], max(float(sh[2]), 0.05))
        else:
            m = sh[1]
            p = _BOX_V @ m[:3] + m[3]
            n = _BOX_V / np.linalg.norm(_BOX_V, axis=1, keepdims=True)
            f = _BOX_F
        P.append(p)
        N.append(n)
        F.append(f + base)
        base += len(p)
    if not P:
        return None
    return (np.concatenate(P).astype(np.float32), np.concatenate(N).astype(np.float32), np.concatenate(F))


def radius_of(shapes):
    """How far the shapes reach from the object's centre (the artefact area of an anomaly)."""
    r = 0.0
    for sh in shapes:
        if sh[0] == "sphere":
            r = max(r, float(np.linalg.norm(sh[1])) + float(sh[2]))
        else:
            m = sh[1]
            r = max(r, float(np.linalg.norm(m[3])) + 0.5 * float(np.linalg.norm(m[:3].sum(0))))
    return r


# ---- editing: size (a uniform scale of the shapes around the object), power, artefact count

def info(ex):
    """What classify() found in a zone's packet (its extra fields) -> {power, count, power_i, count_i, shapes_at}."""
    h = ex.get("head_n", 0)
    out = {"shapes_at": ex.get("shapes_at", []), "head_n": h}
    if "max_power" in ex:
        out["power"], out["power_i"], out["power_at"] = float(ex["max_power"]), h + ex["max_power_i"], ex["max_power_at"]
    if "art_count_at" in ex:
        out["count"], out["count_i"], out["count_at"] = int(ex.get("art_count", 0)), h + ex["art_count_i"], ex["art_count_at"]
    return out


def scaled(shapes, s):
    """shapes_of() shapes scaled by s around the object's origin."""
    out = []
    for sh in shapes:
        if sh[0] == "sphere":
            out.append(("sphere", [c * s for c in sh[1]], float(sh[2]) * s))
        else:
            out.append(("box", np.asarray(sh[1], np.float64) * s))
    return out


def patch_packet(buf, ex, shapes, power=None, count=None):
    """A zone's packet in buf (a bytearray) with new shapes (same kinds and number as it has), power and artefact
    count - in place, nothing changes size."""
    import struct
    for rec, sh in zip(ex.get("shapes_at", []), shapes):
        if rec["type"] == 0 and sh[0] == "sphere":
            struct.pack_into("<4f", buf, rec["at"], *[float(c) for c in sh[1]], float(sh[2]))
        elif rec["type"] == 1 and sh[0] == "box":
            struct.pack_into("<12f", buf, rec["at"], *[float(c) for c in np.asarray(sh[1]).reshape(-1)])
    if power is not None and "max_power_at" in ex:
        struct.pack_into("<f", buf, ex["max_power_at"], float(power))
    if count is not None and "art_count_at" in ex:
        struct.pack_into("<H", buf, ex["art_count_at"], int(max(0, min(65535, count))))


def sdk_keys(attached, spawndata, zinfo, shapes, power=None, count=None):
    """The same edit in a spawn.part: the attached shape's keys and the packet's typed values ([*_spawndata])."""
    from .sdk import fvec
    for i, sh in enumerate(shapes):
        if sh[0] == "sphere":
            attached[f"shape_center_{i}"] = fvec(sh[1])
            attached[f"shape_radius_{i}"] = f"{float(sh[2]):f}"
        else:
            for k, row in zip("ijkc", np.asarray(sh[1])):
                attached[f"shape_matrix_{k}_{i}"] = fvec(row)
    if zinfo:
        for rec, sh in zip(zinfo.get("shapes_at", []), shapes):
            j = zinfo["head_n"] + rec["i"]
            if rec["type"] == 0 and sh[0] == "sphere":
                spawndata[f"{j + 1:06d}"] = fvec(sh[1])
                spawndata[f"{j + 2:06d}"] = f"{float(sh[2]):f}"
            elif rec["type"] == 1 and sh[0] == "box":
                for r, row in enumerate(np.asarray(sh[1])):
                    spawndata[f"{j + 1 + r:06d}"] = fvec(row)
        if power is not None and "power_i" in zinfo:
            spawndata[f"{zinfo['power_i'] + 1:06d}"] = f"{float(power):f}"
        if count is not None and "count_i" in zinfo:
            spawndata[f"{zinfo['count_i'] + 1:06d}"] = str(int(count))


def scene_edit(I, data, obj):
    """What a zone of the SDK scene (instance I: group = its section, shapes, spawndata, zone_edit) has that its packet
    obj in data (the game's own level.spawn) has not: {section, power, count, scale} to put there, or None."""
    from . import spawn_schema
    try:
        _c, _v, sh, ex = spawn_schema.classify(data, obj["start"], obj["end"], obj["section"])
    except Exception:  # noqa: BLE001
        return I.get("zone_edit") or None
    ze = dict(I.get("zone_edit") or {})
    if I.get("group") and I["group"] != obj["section"]:
        ze.setdefault("section", I["group"])
    zi = info(ex)
    spd = I.get("spawndata") or {}
    for key, ix, cast in (("power", "power_i", float), ("count", "count_i", int)):
        v = spd.get(f"{zi[ix] + 1:06d}") if ix in zi else None
        try:
            v = cast(float(v)) if v is not None else None
        except ValueError:
            v = None
        if v is not None and abs(v - zi[key]) > 1e-5:
            ze.setdefault(key, v)
    mine = I.get("shapes") or []
    pk = [("sphere", [float(c) for c in s_[1]], float(s_[2])) if s_[0] == 0 else
          ("box", np.asarray(s_[1], np.float64).reshape(4, 3)) for s_ in sh or []]
    if len(pk) == len(mine) and "power" in zi:
        for a, b in zip(pk, mine):
            if a[0] != b[0] or not np.allclose(np.asarray(a[1], np.float64), np.asarray(b[1], np.float64), atol=1e-4) \
                    or (a[0] == "sphere" and abs(a[2] - b[2]) > 1e-4):
                ze.setdefault("scale", 1.0)
                break
    return ze or None
