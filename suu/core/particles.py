"""Particle library (particles.xr) and the level's static particles (level.ps_static).

particles.xr (CPSLibrary): chunk 1 = u16 version (1 original, 2 IX-Ray extended); original: chunk 2 = first
generation systems (2003-2004 builds, only counted here), chunk 3 = effects, chunk 4 = groups; extended: chunk 2 =
effects, chunk 3 = groups. Each holds numbered chunks, one per definition.

An effect (CPEDef): 1 u16 version, 2 name, 3 u32 max particles, 4 compiled action list, 5 u32 flags, 7 shader +
texture (sprite), 6 frame {tex size, reserved, dim x, count, speed}, 8 time limit, 0x21 collision, 0x22 velocity
scale, 0x25 align-to-path rotation; 0x24 the editor's own action list (not needed, the compiled one is read).
The compiled action list: u32 count, then per action u32 id + ParticleAction (u32 flags, u32 type, [u32 version if
flags has EXTENSIONS], the action's fields). SoC writes PATargetColor without its time range: when the list does not
read to its end with the current layout it is read again with that one (as the engine does).

A group (CPGDef): 1 version, 2 name, 3 flags, 4 effects {name, on play / birth / death child, time0, time1, flags},
5 time limit.

level.ps_static: chunk 0 = u32 version (when 4 bytes long), then one chunk per particle object: [u16 game types if
version > 0], stringZ name, 4x4 matrix."""
import struct

import numpy as np

DOMAIN = struct.Struct("<I3f3f3f3f4f")          # pDomain: type, p1, p2, u, v, radius1, radius2, radius1Sqr, radius2Sqr
DOMAIN_NAMES = ["point", "line", "triangle", "plane", "box", "sphere", "cylinder", "cone", "blob", "disc", "rectangle"]

# fields of each action: (name, kind) with kind d = domain, v = vector, f = float, u = u32, i = s32
ACTIONS = {
    0: ("Avoid", [("position", "d"), ("look_ahead", "f"), ("magnitude", "f"), ("epsilon", "f")]),
    1: ("Bounce", [("position", "d"), ("one_minus_friction", "f"), ("resilience", "f"), ("cutoff_sqr", "f")]),
    3: ("CopyVertexB", [("copy_pos", "u")]),
    4: ("Damping", [("damping", "v"), ("vlow_sqr", "f"), ("vhigh_sqr", "f")]),
    5: ("Explosion", [("center", "v"), ("velocity", "f"), ("magnitude", "f"), ("stdev", "f"), ("age", "f"),
                      ("epsilon", "f")]),
    6: ("Follow", [("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    7: ("Gravitate", [("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    8: ("Gravity", [("direction", "v")]),
    9: ("Jet", [("center", "v"), ("acc", "d"), ("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    10: ("KillOld", [("age_limit", "f"), ("kill_less_than", "u")]),
    11: ("MatchVelocity", [("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    12: ("Move", []),
    13: ("OrbitLine", [("p", "v"), ("axis", "v"), ("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    14: ("OrbitPoint", [("center", "v"), ("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    15: ("RandomAccel", [("gen_acc", "d")]),
    16: ("RandomDisplace", [("gen_disp", "d")]),
    17: ("RandomVelocity", [("gen_vel", "d")]),
    18: ("Restore", [("time_left", "f")]),
    19: ("Sink", [("kill_inside", "u"), ("position", "d")]),
    20: ("SinkVelocity", [("kill_inside", "u"), ("velocity", "d")]),
    21: ("Source", None),                         # read by _source (version dependent)
    22: ("SpeedLimit", [("min_speed", "f"), ("max_speed", "f")]),
    23: ("TargetColor", None),                    # read by _target_color (SoC has no time range)
    24: ("TargetSize", [("size", "v"), ("scale", "v")]),
    25: ("TargetRotate", [("rot", "v"), ("scale", "f")]),
    26: ("TargetRotateD", [("rot", "v"), ("scale", "f")]),
    27: ("TargetVelocity", [("velocity", "v"), ("scale", "f")]),
    28: ("TargetVelocityD", [("velocity", "v"), ("scale", "f")]),
    29: ("Vortex", [("center", "v"), ("axis", "v"), ("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
    30: ("Turbulence", [("frequency", "f"), ("octaves", "i"), ("magnitude", "f"), ("epsilon", "f"), ("offset", "v")]),
    31: ("Scatter", [("center", "v"), ("magnitude", "f"), ("epsilon", "f"), ("max_radius", "f")]),
}
EXTENSIONS = 1 << 2
SOURCE_SILENT, SOURCE_SINGLE_SIZE, SOURCE_VERTEXB = 1 << 30, 1 << 29, 1 << 31

PE_FLAGS = [(1 << 0, "sprite"), (1 << 10, "framed"), (1 << 11, "animated"), (1 << 12, "random_frame"),
            (1 << 13, "random_playback"), (1 << 14, "time_limit"), (1 << 15, "align_to_path"), (1 << 16, "collision"),
            (1 << 17, "collision_del"), (1 << 18, "velocity_scale"), (1 << 19, "collision_dyn"), (1 << 20, "world_align"),
            (1 << 21, "face_align"), (1 << 22, "culling"), (1 << 23, "cull_ccw")]
PG_EFFECT_FLAGS = [(1 << 0, "deferred_stop"), (1 << 1, "on_play_child"), (1 << 2, "enabled"),
                   (1 << 4, "on_play_child_rewind"), (1 << 5, "on_birth_child"), (1 << 6, "on_dead_child")]
PG_ENABLED = 1 << 2


class ParticleError(ValueError):
    pass


def chunks(buf, lo=0, hi=None):
    hi = len(buf) if hi is None else hi
    out, p = {}, lo
    while p + 8 <= hi:
        cid, size = struct.unpack_from("<II", buf, p)
        if size > hi - p - 8:
            break
        out.setdefault(cid & 0x7FFFFFFF, (p + 8, size))
        p += 8 + size
    return out


def _cstr(b, p):
    e = b.index(b"\0", p)
    return b[p:e].decode("cp1251", "replace"), e + 1


def flag_names(flags, table):
    return [n for bit, n in table if flags & bit]


# ---- action list
class _R:
    def __init__(self, b, p, end):
        self.b, self.p, self.end = b, p, end

    def get(self, fmt):
        n = struct.calcsize(fmt)
        if self.p + n > self.end:
            raise ParticleError("action list cut")
        v = struct.unpack_from(fmt, self.b, self.p)
        self.p += n
        return v

    def domain(self):
        t, *v = self.get(DOMAIN.format)
        if t > 10:
            raise ParticleError("bad domain")
        return {"type": t, "p1": tuple(v[0:3]), "p2": tuple(v[3:6]), "u": tuple(v[6:9]), "v": tuple(v[9:12]),
                "r1": v[12], "r2": v[13]}


def _read_action(r, legacy):
    aid = r.get("<I")[0]
    if aid not in ACTIONS:
        raise ParticleError(f"unknown action {aid}")
    name, fields = ACTIONS[aid]
    flags, _type = r.get("<II")
    version = r.get("<I")[0] if flags & EXTENSIONS else 0
    a = {"id": aid, "name": name, "flags": flags}
    if aid == 21:
        a["position"], a["velocity"], a["rot"] = r.domain(), r.domain(), r.domain()
        a["align_rot_vel"] = True
        if version >= 1:
            a["align_rot_vel"] = bool(r.get("<B")[0])
            a["rot_vel"] = r.domain()
        a["size"], a["color"] = r.domain(), r.domain()
        a["random_alpha"] = bool(r.get("<B")[0]) if version >= 2 else False
        a["alpha"] = r.get("<f")[0]
        a["alpha2"] = r.get("<f")[0] if version >= 2 else a["alpha"]
        a["rate"], a["age"], a["age_sigma"] = r.get("<3f")
        a["parent_vel"] = r.get("<3f")
        a["parent_motion"] = r.get("<f")[0]
        return a
    if aid == 23:
        a["color"] = r.get("<3f")
        a["alpha"], a["scale"] = r.get("<2f")
        a["time_from"], a["time_to"] = (0.0, 1.0)
        if not legacy or flags & EXTENSIONS:
            a["time_from"], a["time_to"] = r.get("<2f")
        return a
    for fname, kind in fields:
        if kind == "d":
            a[fname] = r.domain()
        elif kind == "v":
            a[fname] = r.get("<3f")
        elif kind == "f":
            a[fname] = r.get("<f")[0]
        elif kind == "u":
            a[fname] = r.get("<I")[0]
        else:
            a[fname] = r.get("<i")[0]
    return a


def read_actions(b, p, size):
    """-> (actions, layout) with layout "current" or "soc"."""
    for legacy in (False, True):
        r = _R(b, p, p + size)
        try:
            n = r.get("<I")[0]
            if n > size // 12:
                raise ParticleError("bad action count")
            acts = [_read_action(r, legacy) for _ in range(n)]
        except ParticleError:
            continue
        if r.p == p + size:
            return acts, ("soc" if legacy else "current")
    raise ParticleError("the action list matches neither the CoP nor the SoC layout")


# ---- definitions
def parse_effect(b, lo, hi):
    c = chunks(b, lo, hi)
    if 2 not in c:
        raise ParticleError("effect without a name")
    e = {"kind": "effect", "name": _cstr(b, c[2][0])[0], "max_particles": 0, "flags": 0, "shader": "", "texture": "",
         "frame": None, "time_limit": 0.0, "collision": None, "velocity_scale": None, "align_rotation": None,
         "actions": [], "layout": ""}
    if 3 in c:
        e["max_particles"] = struct.unpack_from("<I", b, c[3][0])[0]
    if 5 in c:
        e["flags"] = struct.unpack_from("<I", b, c[5][0])[0]
    if 7 in c:
        sh, q = _cstr(b, c[7][0])
        e["shader"], e["texture"] = sh, _cstr(b, q)[0]
    if 6 in c and c[6][1] >= 28:
        tx, ty, _r0, _r1, dim, count, speed = struct.unpack_from("<4fiif", b, c[6][0])
        e["frame"] = {"tex_size": (tx, ty), "dim_x": dim, "count": count, "speed": speed}
    if 8 in c:
        e["time_limit"] = struct.unpack_from("<f", b, c[8][0])[0]
    if 0x21 in c:
        e["collision"] = struct.unpack_from("<3f", b, c[0x21][0])
    if 0x22 in c:
        e["velocity_scale"] = struct.unpack_from("<3f", b, c[0x22][0])
    if 0x25 in c:
        e["align_rotation"] = struct.unpack_from("<3f", b, c[0x25][0])
    if 4 in c:
        try:
            e["actions"], e["layout"] = read_actions(b, *c[4])
        except ParticleError as ex:
            e["error"] = str(ex)
    return e


def parse_group(b, lo, hi):
    c = chunks(b, lo, hi)
    if 2 not in c:
        raise ParticleError("group without a name")
    g = {"kind": "group", "name": _cstr(b, c[2][0])[0], "flags": 0, "time_limit": 0.0, "effects": []}
    if 3 in c:
        g["flags"] = struct.unpack_from("<I", b, c[3][0])[0]
    if 5 in c:
        g["time_limit"] = struct.unpack_from("<f", b, c[5][0])[0]
    if 4 in c:
        q = c[4][0]
        n = struct.unpack_from("<I", b, q)[0]
        q += 4
        for _ in range(n):
            name, q = _cstr(b, q)
            play, q = _cstr(b, q)
            birth, q = _cstr(b, q)
            dead, q = _cstr(b, q)
            t0, t1, fl = struct.unpack_from("<ffI", b, q)
            q += 12
            g["effects"].append({"effect": name, "on_play": play, "on_birth": birth, "on_dead": dead, "time0": t0,
                                 "time1": t1, "flags": fl})
    if not g["time_limit"]:
        g["time_limit"] = max([x["time1"] for x in g["effects"]] or [0.0])
    return g


def parse_library(data):
    """particles.xr -> {"version", "effects": {name: effect}, "groups": {name: group}, "first_gen": n, "errors"}"""
    c = chunks(data)
    if 1 not in c or c[1][1] < 2:
        raise ParticleError("not a particle library (no version chunk)")
    ver = struct.unpack_from("<H", data, c[1][0])[0]
    if ver == 1:
        pe_id, pg_id, first = 3, 4, 2
    elif ver == 2:
        pe_id, pg_id, first = 2, 3, None
    else:
        raise ParticleError(f"particle library version {ver}")
    lib = {"version": ver, "effects": {}, "groups": {}, "first_gen": 0, "errors": []}
    if first is not None and first in c:
        lib["first_gen"] = struct.unpack_from("<I", data, c[first][0])[0] if c[first][1] >= 4 else 0
    for cid, fn, key in ((pe_id, parse_effect, "effects"), (pg_id, parse_group, "groups")):
        if cid not in c:
            continue
        o, s = c[cid]
        for _k, (p, sz) in sorted(chunks(data, o, o + s).items()):
            try:
                d = fn(data, p, p + sz)
            except (ParticleError, ValueError, struct.error) as ex:
                lib["errors"].append(str(ex))
                continue
            lib[key][d["name"]] = d
            if d.get("error"):
                lib["errors"].append(f"{d['name']}: {d['error']}")
    return lib


def parse_ps_static(data):
    """level.ps_static -> [{"name", "matrix" (4x4, rows = axes + position), "game_types"}]"""
    out, ver = [], 0
    c = []
    p = 0
    while p + 8 <= len(data):
        cid, size = struct.unpack_from("<II", data, p)
        if size > len(data) - p - 8:
            break
        c.append((cid, p + 8, size))
        p += 8 + size
    for cid, o, s in c:
        if cid == 0 and s == 4:
            ver = struct.unpack_from("<I", data, o)[0]
            continue
        q = o
        gt = 0
        if ver > 0:
            gt = struct.unpack_from("<H", data, q)[0]
            q += 2
        name, q = _cstr(data, q)
        if q + 64 > o + s:
            continue
        m = np.frombuffer(data, "<f4", 16, q).reshape(4, 4).astype(np.float64)
        out.append({"name": name, "matrix": m, "game_types": gt})
    return out


def write_ps_static(items, version=0):
    """[(library name, 4x4 matrix)] -> level.ps_static bytes (SoC's own: no version chunk, no game types; version 1:
    chunk 0 with the version, u16 game types 0xFFFF = any game)"""
    out = []
    if version:
        out.append(struct.pack("<III", 0, 4, version))
    for k, (name, m) in enumerate(items):
        body = (struct.pack("<H", 0xFFFF) if version else b"") + name.encode("cp1251", "replace") + b"\0" + \
            np.asarray(m, "<f4").reshape(16).tobytes()
        out.append(struct.pack("<II", k + (1 if version else 0), len(body)) + body)
    return b"".join(out)


def ps_part_items(part_text):
    """ps.part (the SDK scene's particle objects) -> [(library name, 4x4 matrix)]"""
    from . import sdk
    from .xform import compose
    out = []
    vec = lambda v: [float(x) for x in str(v).split(",")[:3]]  # noqa: E731
    for sect, o in sdk.parse_ltx(part_text or "").items():
        if not sect.startswith("object_") or not o.get("ref_name"):
            continue
        try:
            pos, rot = vec(o.get("position", "0,0,0")), vec(o.get("rotation", "0,0,0"))
            scale = vec(o.get("scale", "1,1,1"))
        except ValueError:
            continue
        out.append((o["ref_name"], compose(pos, (rot[1], rot[0], rot[2]), scale)))
    return out


def describe_domain(d):
    t = DOMAIN_NAMES[d["type"]] if d["type"] < len(DOMAIN_NAMES) else str(d["type"])
    f = lambda v: "(" + ", ".join(f"{x:.3g}" for x in v) + ")"  # noqa: E731
    if t == "point":
        return f"point {f(d['p1'])}"
    if t == "box":
        return f"box {f(d['p1'])} – {f(d['p2'])}"
    if t == "line":
        return f"line {f(d['p1'])} + {f(d['p2'])}"
    if t in ("sphere", "blob"):
        return f"{t} {f(d['p1'])} r {d['r1']:.3g}" + (f"…{d['r2']:.3g}" if t == "sphere" and d["r2"] != d["r1"] else "")
    if t in ("cylinder", "cone"):
        return f"{t} {f(d['p1'])} → +{f(d['p2'])} r {d['r2']:.3g}…{d['r1']:.3g}"
    if t == "disc":
        return f"disc {f(d['p1'])} r {d['r2']:.3g}…{d['r1']:.3g}"
    return f"{t} {f(d['p1'])}"
