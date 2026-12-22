"""Metro level objects (level.bin), ported from gmvjs `@gmvjs/4a` config.ts, levelbin-ll.ts, objects.ts.

level.bin = "levl", u32 size, then QuickLZ (Metro 2033) or the bytes as they are (Last Light / Redux): a 4A binary
config. Metro 2033 release: flags 5 (or 4), chunk 1 data with debug names (field name and type as string numbers),
chunk 2 string table. Last Light / Redux and the Metro 2033 Steam patch: no names - sections by name crc32, values in
a row; the object's uobject part (name, pose, visual) is found by its shape (an orthonormal rotation between two
string numbers), the most common place per class.

An entity: name, class, id, parent id (0xffff = none), pose (4x4 by rows: row vector x M, translation in the last
row), visual ("static\\...", "dynamic\\..." under content/meshes, "@preset" after it), attachment bone and offset."""
import struct
import zlib

import numpy as np

BASE = {"u8": 1, "s8": 1, "bool": 1, "bool8": 1, "u16": 2, "s16": 2, "u32": 4, "s32": 4, "fp32": 4, "u64": 8, "s64": 8,
        "vec2f": 8, "vec3f": 12, "vec4f": 16, "vec2i": 8, "vec3i": 12, "vec4i": 16, "vec4s16": 8, "matrix": 64,
        "matrix_43": 48, "stringz": 4}
_FMT = {"u8": "<B", "bool": "<B", "bool8": "<B", "s8": "<b", "u16": "<H", "s16": "<h", "u32": "<I", "s32": "<i",
        "fp32": "<f", "u64": "<Q", "s64": "<q"}
SKIP = {"PLAYERS_HANDS", "PLAYERS_KNIFE", "HANDS_FOR_DREZINA", "PLAYER"}
HOLDER = ("NPC NPC_FX HUMAN WOMAN WOMAN_STRIP KID PLAYER DUMMY_NPC SIMPLE_NPC SIMPLE_MONSTER MONSTER WATCHMAN NOSALIS "
          "NOSALIS_FEMALE NOSACH LURKER RAT ARAHIND HARPY LIBRARIAN DARK DARKCHILD BIG_MOTHER GRIZLY AMEBA s_actor").split()


def is_holder(cls):
    return cls in HOLDER or cls.startswith(("AQUA_", "STRETCHY_", "WEAPON", "PLAYERS_"))


def unpack_level_bin(u):
    if len(u) >= 8 and u[:4] == b"levl":
        size = struct.unpack_from("<I", u, 4)[0]
        if size == len(u) - 8:
            return u[8:]
        from .foura import quicklz
        return quicklz(u[8:], size)
    return u


# ---------------------------------------------------------------- Metro 2033: debug names
def _strings(u):
    n = struct.unpack_from("<I", u, 0)[0]
    out, p = [], 4
    while len(out) < n and p < len(u):
        e = u.find(b"\0", p)
        e = len(u) if e < 0 else e
        out.append(bytes(u[p:e]).decode("cp1251", "replace"))
        p = e + 1
    return out


def parse_config(u):
    """-> (strings, root nodes) - a node is (name, type, value); a section's value is a list of nodes"""
    if u[0] not in (4, 5):
        raise ValueError(f"4A config: type {u[0]} is not supported")
    p, data, S = 1, None, []
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > len(u):
            raise ValueError("4A config: chunk past the end")
        if cid == 1:
            data = (p + 8, p + 8 + size)
        elif cid == 2:
            S = _strings(u[p + 8:p + 8 + size])
        p += 8 + size
    if data is None:
        raise ValueError("4A config: no data chunk")
    ns = len(S)
    st = lambda i: S[i] if i < ns else f"#{i}"  # noqa: E731
    hint_base = {}
    GUESS = ["u16", "u32", "u8", "u64", "vec3f", "vec4f"]

    def valid_at(q, end):
        if q == end:
            return True
        if q + 8 > end:
            return False
        a, b = struct.unpack_from("<II", u, q)
        if a < ns:
            return b < ns
        return q + 8 + b <= end and u[q + 8] in (4, 5) and struct.unpack_from("<I", u, q + 9)[0] < ns

    def read_base(t, p):
        if t in _FMT:
            return struct.unpack_from(_FMT[t], u, p)[0]
        if t == "stringz":
            return st(struct.unpack_from("<I", u, p)[0])
        if t == "vec4s16":
            return list(struct.unpack_from("<4h", u, p))
        n = BASE[t] // 4
        return list(struct.unpack_from(("<%di" if t.endswith("i") else "<%df") % n, u, p))

    def fields(p, end):
        out = []
        while p + 8 <= end:
            a, b = struct.unpack_from("<II", u, p)
            if a >= ns:                                    # a section: name crc32, size
                s = p + 8
                nm = st(struct.unpack_from("<I", u, s + 1)[0])
                out.append((nm, "section", fields(s + 5, s + b)))
                p = s + b
                continue
            p += 8
            name, typ = st(a), st(b)
            if typ == "array" and p + 4 <= end and struct.unpack_from("<I", u, p)[0] < ns:
                out.append((name, "array-hint", None))
                continue
            if typ == "array":
                size = struct.unpack_from("<I", u, p + 4)[0]
                s = p + 8
                out.append((name, typ, fields(s + 5, s + size)))
                p = s + size
                continue
            if typ.endswith("_array") and typ[:-6] in BASE:
                t = typ[:-6]
                sz, n = BASE[t], struct.unpack_from("<I", u, p)[0]
                out.append((name, typ, [read_base(t, p + 4 + i * sz) for i in range(n)]))
                p += 4 + n * sz
                continue
            base = typ if typ in BASE else typ.split(",")[-1].strip()
            if typ not in BASE:
                if p + 4 > end or struct.unpack_from("<I", u, p)[0] == a:   # a hint with no value: the field follows
                    out.append((name, typ, None))
                    continue
                if base not in BASE:
                    t = hint_base.get(typ)
                    if t is None:
                        t = next((g for g in GUESS if valid_at(p + BASE[g], end)), None)
                        if t is None:
                            raise ValueError(f"4A config: unknown type {typ!r} of {name!r}")
                        hint_base[typ] = t
                    base = t
            out.append((name, typ, read_base(base, p)))
            p += BASE[base]
        return out
    return S, fields(*data)


def _get(nodes, name):
    return next((n for n in nodes if n[0] == name and n[2] is not None), None)


def entities_debug(root):
    arr = _get(root, "entities")
    out = []
    if not arr or not isinstance(arr[2], list):
        return out
    for e in arr[2]:
        if e[1] != "section" or not isinstance(e[2], list):
            continue
        f = e[2]
        mats = [x for x in f if x[1] == "pose, matrix" and isinstance(x[2], list)]
        pose = next((x[2] for x in mats if x[0] != "att_offset"), None)
        att = next((x[2] for x in mats if x[0] == "att_offset"), None)
        gs = lambda k: (lambda n: n[2] if n and isinstance(n[2], str) else "")(_get(f, k))  # noqa: E731
        gn = lambda k, d=0: (lambda n: n[2] if n and isinstance(n[2], (int, float)) else d)(_get(f, k))  # noqa: E731
        out.append({"name": gs("name") or e[0], "cls": gs("class"), "static_data": gs("static_data_key"),
                    "id": gn("id"), "parent": gn("parent_id", 0xFFFF) if _get(f, "parent_id") else 0xFFFF,
                    "pose": pose, "visual": gs("visual"), "att_bone": gs("att_bone_id"), "att_offset": att,
                    "fields": f})
    return out


# ---------------------------------------------------------------- Last Light / Redux / 2033 patch: no names
def crc32str(s):
    return zlib.crc32(s.encode("latin1")) & 0xFFFFFFFF


CLASSES = ("AMEBA AMMO ANIMSCRIPT ANIM_OBJECT ANOMALY AQUA_FEMALE AQUA_MALE_BIG AQUA_MALE_SMALL ARAHIND BIG_MOTHER "
           "BIOMASS_LARGE BREAKABLE_ADVANCED BREAKABLE_ICE BROADENED_LIAN BUSH BUSH_ZONE CAM_TRACK CHARGER CLAYMORE_ZONE DARK "
           "DARKCHILD DEVICE DREZINA_HAND DREZINA_MOTO DUMMY_NPC EFFECT EFFECTM FILTER FLOWER FORCE_FIELD GASMASK GATEWAY GRIZLY "
           "G_LEVEL G_PERSIS HANDS_FOR_DREZINA HARPY HEAP HEAP_ZONE HELSING_ARROW HUD_MNGR HUMAN KID KULEMET LADDER LIAN "
           "LIBRARIAN LIGHTER LURKER MEDKIT MONSTER NIGHTVISION NOSACH NOSALIS NOSALIS_FEMALE NPC NPC_FX O_AIPOINT O_ANIM_ENTITY "
           "O_BASEZONE O_BRKBL O_DUMMY O_ENTITY O_EXPLOSION O_INTEREST O_PHYSICS O_WATERZONE PARTICLES PATROL_POINT PLAYER "
           "PLAYERS_HANDS PLAYERS_KNIFE PLAYER_MAP PLAYER_TIMER PLAYER_TIMER_2033 PROXY RAGDOLL RAT SHIELD SIMPLE SIMPLE_MONSTER "
           "SIMPLE_NPC SOFT_ENTITY SOFT_ENTITY_INST STATICPROP STATICPROP_BREAKABLE STATION_STAND STRETCHY_HAND "
           "STRETCHY_HANDLEFT STRETCHY_MAN TORCH VISUALSCRIPT VISUALSCRIPT_REF WATCHMAN WEAPON WEAPON_2012 WEAPON_ABZAC "
           "WEAPON_AK74 WEAPON_AK74_TEST WEAPON_AKSU WEAPON_AK_74 WEAPON_ASHOT WEAPON_BIGUN WEAPON_C4_DYNAMITE WEAPON_CLAYMORE "
           "WEAPON_DAGGER WEAPON_DSHK WEAPON_DUPLET WEAPON_DUPLET_2B WEAPON_DUPLET_3B WEAPON_DUPLET_4B WEAPON_DYNAMITE "
           "WEAPON_FAKE WEAPON_FLAME WEAPON_FLAMETHROWER WEAPON_FLAME_DYNAMITE WEAPON_GATLING WEAPON_HELLBREATH "
           "WEAPON_HELLBREATH_SHOCK WEAPON_HELSING WEAPON_ITEM WEAPON_ITEM_LASER WEAPON_ITEM_NOOBEGUN WEAPON_ITEM_NOOBETUBE "
           "WEAPON_KNIVES WEAPON_LAUNCHER WEAPON_LAUNCHER_TIME WEAPON_MACHETA WEAPON_MAG WEAPON_MEDVED WEAPON_NOOB_LAUNCHER "
           "WEAPON_NOOB_SHOTGUN WEAPON_PADONAG WEAPON_PREVED WEAPON_REVOLVER WEAPON_RPK WEAPON_SAIGA WEAPON_SHOTGUN "
           "WEAPON_STICKY_DYNAMITE WEAPON_TIHAR WEAPON_TUMAK WEAPON_UBLUDOK WEAPON_UBOYNICHEG WEAPON_VENTIL WEAPON_VSV "
           "WEAPON_VYHLOP WEB WEB_ZONE WOMAN WOMAN_STRIP af_demon_prey coroners headquarter o_hlamp s_actor siege_bomb").split()
_BY_CRC = {crc32str(n): n for n in CLASSES}
C_STARTUP, C_PARAMS, C_ENTITIES = crc32str("startup"), crc32str("entities_params"), crc32str("entities")


def class_name(crc):
    return _BY_CRC.get(crc, f"class_{crc:08x}")


def entities_nodebug(u):
    """-> (version, entities) or None when this is not the format (Metro 2033 release has debug names)"""
    if len(u) < 30:
        return None
    flags = u[0]
    if not (flags & 4) or flags & 1 or struct.unpack_from("<I", u, 1)[0] != 1:
        return None
    size = struct.unpack_from("<I", u, 5)[0]
    d0, d1 = 9, 9 + size
    if d1 + 12 > len(u) or struct.unpack_from("<I", u, d1)[0] != 2:
        return None
    strs = _strings(u[d1 + 8:])
    ns = len(strs)

    def secs(p, end):
        out = []
        while p + 8 <= end:
            crc, sz = struct.unpack_from("<II", u, p)
            if p + 8 + sz > end:
                break
            out.append((crc, p + 8, p + 8 + sz))
            p += 8 + sz
        return out
    top = secs(d0, d1)
    if len(top) == 1 and top[0][0] != C_ENTITIES:
        top = secs(top[0][1], top[0][2])
    fb = 0 if flags & 0x20 else 1
    params = next((s for s in top if s[0] == C_PARAMS), None)
    ents = next((s for s in top if s[0] == C_ENTITIES), None)
    if ents is None and not flags & 0x20:
        for p in range(d1 - 13, d0 - 1, -1):
            if struct.unpack_from("<I", u, p)[0] == C_ENTITIES and p + 8 + struct.unpack_from("<I", u, p + 4)[0] == d1:
                ents = (C_ENTITIES, p + 8, d1)
                break
    if ents is None or (params and params[2] - params[1] != 2 + fb):
        return None
    if not any(s[0] == C_STARTUP for s in top) and len(top) > 2 and params:
        return None
    version = struct.unpack_from("<H", u, params[1] + fb)[0] if params else 0
    if params and not (28 <= version < 43):
        return None

    def st(p):
        i = struct.unpack_from("<I", u, p)[0]
        return strs[i] if i < ns else None
    m2033 = params is None
    HEAD, ROT, NAME, VIS, SPAN = (82, 1, 65, 69, 73) if m2033 else (64, 6, 0, 54, 58)
    rows = (0, 4, 8) if m2033 else (0, 3, 6)
    nf = 16 if m2033 else 12

    def fits(o, end):
        if o + SPAN > end or st(o + NAME) is None or st(o + VIS) is None:
            return False
        r = struct.unpack_from("<%df" % nf, u, o + ROT)
        if not all(np.isfinite(r)) or max(abs(x) for x in r) > 1e6:
            return False
        if m2033 and (abs(r[3]) > 1e-4 or abs(r[7]) > 1e-4 or abs(r[11]) > 1e-4 or abs(r[15] - 1) > 1e-4):
            return False
        ln = [np.sqrt(r[i] ** 2 + r[i + 1] ** 2 + r[i + 2] ** 2) for i in rows]
        if min(ln) < 0.01 or max(ln) > 100:
            return False
        for x, y in ((0, 1), (0, 2), (1, 2)):
            a, b = rows[x], rows[y]
            if abs(r[a] * r[b] + r[a + 1] * r[b + 1] + r[a + 2] * r[b + 2]) / (ln[x] * ln[y]) > 0.02:
                return False
        return True
    raw, votes = [], {}
    for _crc, s0, s1 in secs(ents[1] + fb + 4, ents[2]):
        p = s0 + fb
        if p + HEAD > s1:
            continue
        cls = struct.unpack_from("<I", u, p + (2 if m2033 else 0))[0]
        base, found = p + HEAD, -1
        for o in range(base, min(s1 - SPAN + 1, base + 256)):
            if fits(o, s1):
                found = o - base
                break
        raw.append((s1, p, cls, found))
        if found >= 0:
            v = votes.setdefault(cls, {})
            v[found] = v.get(found, 0) + 1
    best = {c: max(v.items(), key=lambda kv: kv[1])[0] for c, v in votes.items()}
    out = []
    for s1, p, cls, found in raw:
        pref = best.get(cls)
        off = pref if pref is not None and fits(p + HEAD + pref, s1) else found
        if m2033:
            eid, parent = struct.unpack_from("<HH", u, p + 10)
            cname = st(p + 2) or ""
            att_bone, att = st(p + 14) or "", list(struct.unpack_from("<16f", u, p + 18))
        else:
            eid, parent = struct.unpack_from("<HH", u, p + 12)
            cname = class_name(cls)
            a = struct.unpack_from("<12f", u, p + 16)
            att_bone = st(p + 8) or ""
            att = [a[0], a[4], a[8], 0, a[1], a[5], a[9], 0, a[2], a[6], a[10], 0, a[3], a[7], a[11], 1]
        e = {"name": "", "cls": cname, "static_data": "", "id": eid, "parent": parent, "pose": None, "visual": "",
             "att_bone": att_bone, "att_offset": att, "fields": [], "_raw": (u, p, s1, st)}
        if off >= 0:
            o = p + HEAD + off
            m = struct.unpack_from("<%df" % nf, u, o + ROT)
            e["name"] = st(o + NAME) or ""
            e["visual"] = st(o + VIS) or ""
            e["pose"] = list(m) if m2033 else [m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0,
                                                m[9], m[10], m[11], 1]
        out.append(e)
    return version, out


def raw_strings(e):
    """every string an entity of a level.bin without field names refers to (its record holds string-table indices
    among other fields; any 4 bytes that index a string count) -> [str]"""
    if not e.get("_raw"):
        return [x[2] for x in e.get("fields") or [] if isinstance(x[2], str)]
    u, p, s1, st = e["_raw"]
    out = []
    for q in range(p, s1 - 3):
        t = st(q)
        if t:
            out.append(t)
    return out


def hlamp_raw(e):
    """An o_hlamp of a level.bin without field names (Redux, Last Light): its light. The fields follow 2033's
    order - light_main_bone, dark_bone (string indices), color (4 floats), brightness, color_animator (string),
    ltype, 3 flag bytes, color_middle, color_back (4 floats each), scurve (u8), shadow_clarity, range.
    -> {"color", "brightness", "anim", "range", "bone"} or None"""
    if not e.get("_raw"):
        return None
    u, p, s1, st = e["_raw"]
    for q in range(p, s1 - 77):
        if st(q) is None or st(q + 4) is None or st(q + 28) is None:
            continue
        c = struct.unpack_from("<4f", u, q + 8)
        if not all(0.0 <= x <= 16.0 for x in c) or not (abs(c[3] - 1.0) < 1e-3 or c[3] == 0.0):
            continue
        br = struct.unpack_from("<f", u, q + 24)[0]
        rng = struct.unpack_from("<f", u, q + 73)[0]
        if not (0.0 < br < 50.0) or not np.isfinite(rng) or not (0.1 < rng < 200.0):
            continue
        return {"color": tuple(float(x) for x in c[:3]), "brightness": float(br), "anim": st(q + 28) or "",
                "range": float(rng), "bone": st(q) or ""}
    return None


def entities(level_bin):
    """level.bin bytes -> (format note, [entity])"""
    raw = unpack_level_bin(level_bin)
    nd = entities_nodebug(raw)
    if nd is not None:
        return (f"no field names, version {nd[0]}" if nd[0] else "Steam patch, no field names"), nd[1]
    _s, root = parse_config(raw)
    return "debug names", entities_debug(root)


# ---------------------------------------------------------------- placing them
def _m(rows16):
    return np.asarray(rows16, np.float64).reshape(4, 4)


def place(ents, model_of, attach_of=None):
    """Objects in the world: model_of(visual file) -> model data (foura_model.read_model) or None;
    attach_of(model data, bone) -> 4x4 bind matrix of a bone / locator or None.
    -> [(entity, world 4x4 (row vector), file, preset)]; objects hanging on another one without a bone are left out"""
    world = _world_of(ents, model_of, attach_of)
    out = []
    for e in ents:
        if not e["visual"] or not e["pose"] or e["cls"] in SKIP or e["visual"].startswith("$"):
            continue
        w = world(e)
        if w is None:
            continue
        f, _a, preset = e["visual"].lower().replace("\\", "/").partition("@")
        out.append((e, w, f, preset))
    return out


def worlds(ents, model_of=None, attach_of=None):
    """-> {entity id: world 4x4 (row vector)} of every entity that has a place (effects and lights too)"""
    world = _world_of(ents, model_of, attach_of)
    out = {}
    for e in ents:
        w = world(e)
        if w is not None:
            out[e["id"]] = w
    return out


def _world_of(ents, model_of, attach_of):
    """world(entity) -> its world matrix or None: a root's pose; a child on a holder at its bone (attach_of), else
    its own pose when it has one"""
    by_id = {e["id"]: e for e in ents}
    worlds_ = {}

    def world(e, depth=0):
        k = id(e)
        if k in worlds_:
            return worlds_[k]
        w = None
        if e["parent"] == 0xFFFF:
            w = _m(e["pose"]) if e["pose"] else None
        else:
            p = by_id.get(e["parent"])
            wp = world(p, depth + 1) if p is not None and depth < 64 else None
            if wp is not None:
                if is_holder(p["cls"]):
                    if e["att_bone"] and p["visual"] and attach_of is not None:
                        d = model_of(p["visual"].lower().replace("\\", "/").split("@")[0])
                        b = attach_of(d, e["att_bone"]) if d else None
                        if b is not None:
                            w = _m(e["att_offset"] or np.eye(4).ravel()) @ b @ wp
                elif e["pose"] and any(abs(v) > 1e-4 for v in e["pose"][12:15]):
                    w = _m(e["pose"])
        worlds_[k] = w
        return w
    return world


def attach_matrix(d, name):
    """bind matrix (row vector, model space) of a bone or locator of model data d"""
    from .foura_model import bone_local
    allb = list(d.get("bones") or []) + list(d.get("locators") or [])
    index = {b["name"].lower(): i for i, b in enumerate(allb)}
    i = index.get(name.lower())
    if i is None:
        return None
    m = None
    for _g in range(256):
        if i is None:
            break
        loc = bone_local(allb[i])
        m = loc if m is None else m @ loc
        par = allb[i]["parent"]
        i = index.get(par.lower()) if par else None
    return m


def object_meshes(placed, model_of):
    """placed (from place) -> the viewer's meshes, merged by texture and shader, in world space; a preset (@wet,
    @bloody...) changes textures by surface; collision parts are left out. -> (meshes, models read, missing files)"""
    from .foura_model import apply_preset, viewer_meshes
    groups, missing, models = {}, set(), set()
    for _e, W, f, preset in placed:
        d = model_of(f)
        if not d or not d["parts"]:
            missing.add(f)
            continue
        models.add(f)
        pre = next((p for p in d.get("presets") or [] if p["name"].lower() == preset), None) if preset else None
        R, T = W[:3, :3], W[3, :3]
        flip = np.linalg.det(R) < 0
        for m in viewer_meshes(apply_preset(d["parts"], pre)):
            g = groups.setdefault((m["texture"], m["shader"]), {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0,
                                                                  "texture": m["texture"], "shader": m["shader"],
                                                                  "material": m.get("material", "")})
            P = m["pos"].astype(np.float64) @ R + T
            N = m["nor"].astype(np.float64) @ R
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            ix = m["idx"][:, [0, 2, 1]] if flip else m["idx"]
            g["pos"].append(P.astype(np.float32))
            g["nor"].append(N.astype(np.float32))
            g["uv"].append(m["uv"])
            g["idx"].append(ix.astype(np.uint32) + g["n"])
            g["n"] += len(P)
    meshes = []
    for g in groups.values():
        n = g["n"]
        idx = np.concatenate(g["idx"])
        light = np.zeros((n, 4), np.uint8)
        light[:, 3] = 128                       # no baked light of their own: half the sky in the viewer
        meshes.append({"pos": np.concatenate(g["pos"]), "nor": np.concatenate(g["nor"]), "uv": np.concatenate(g["uv"]),
                       "uv2": np.zeros((n, 2), np.float32), "light": light, "sun": np.zeros(n, np.uint8), "lmap": "",
                       "idx": idx, "texture": g["texture"], "shader": g["shader"], "material": g["material"],
                       "inst": np.full(len(idx), -1, np.int32)})
    return meshes, models, missing
