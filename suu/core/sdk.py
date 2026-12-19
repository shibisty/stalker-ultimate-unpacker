"""X-Ray SDK formats (level editor 0.4-0.7, IX-Ray SDK): .object (editable models), LTX scene files (.level and
its .part files), the xrLC shader and game material libraries.

.object: chunk 0x7777 (object body) with version 0x10, flags, meshes (each: version 0x11, name, bbox, flags,
options, vertices, faces {point, vmref} x 3, smoothing groups, normals (IX-Ray), vmap references, faces of each
surface, vmaps), surfaces (name, engine shader, xrLC shader, game material, texture, vmap name, flags, FVF, 1)."""
import struct
import time

import numpy as np

EOBJ_BODY, EOBJ_VERSION, EOBJ_FLAGS, EOBJ_SURFACES3, EOBJ_MESHES, EOBJ_CLASSSCRIPT, EOBJ_LODS = \
    0x7777, 0x0900, 0x0903, 0x0907, 0x0910, 0x0912, 0x0925
EMESH = {"version": 0x1000, "name": 0x1001, "flags": 0x1002, "bbox": 0x1004, "verts": 0x1005, "faces": 0x1006,
         "vmrefs": 0x1008, "sface": 0x1009, "bop": 0x1010, "vmaps2": 0x1012, "sg": 0x1013, "normals": 0x1014}
EO_DYNAMIC, EO_HOM, EO_MULTIPLE_USAGE, EO_SOUND_OCCLUDER = 1, 8, 16, 32
SF_2SIDED = 1
FVF_XYZ_NORMAL_TEX1 = 0x112
FACE = np.dtype([("p0", "<i4"), ("r0", "<i4"), ("p1", "<i4"), ("r1", "<i4"), ("p2", "<i4"), ("r2", "<i4")])


def chunk(cid, payload):
    return struct.pack("<II", cid, len(payload)) + payload


def chunks(buf, lo=0, hi=None):
    hi = len(buf) if hi is None else hi
    out, p = {}, lo
    while p + 8 <= hi:
        c, s = struct.unpack_from("<II", buf, p)
        if p + 8 + s > hi:
            break
        out.setdefault(c & 0x7FFFFFFF, (p + 8, s))
        p += 8 + s
    return out


def chunk_list(buf, lo=0, hi=None):
    hi = len(buf) if hi is None else hi
    out, p = [], lo
    while p + 8 <= hi:
        c, s = struct.unpack_from("<II", buf, p)
        if p + 8 + s > hi:
            break
        out.append((c, p + 8, s))
        p += 8 + s
    return out


def sz(s):
    return (s or "").encode("cp1251", "replace") + b"\0"


def _cstr(b, p):
    e = b.index(b"\0", p)
    return b[p:e].decode("cp1251", "replace"), e + 1


# ---- .object
def write_object(meshes, surfaces, flags=0):
    """meshes: [{"name", "pos" (N,3), "uv" (N,2), "nor" (N,3) or None, "faces" (M,3) int, "surface" (M,) int}];
    surfaces: [{"name", "shader", "xrlc", "gamemtl", "texture", "two_sided"}] -> bytes of the .object file.
    Vertices are not welded: a mesh keeps the vertices as given (hard edges stay where the source split them)."""
    body = [chunk(EOBJ_VERSION, struct.pack("<H", 0x10)), chunk(EOBJ_CLASSSCRIPT, b"\0"), chunk(EOBJ_LODS, b"\0"),
            chunk(EOBJ_FLAGS, struct.pack("<I", flags))]
    ms = []
    for k, m in enumerate(meshes):
        ms.append(chunk(k, _mesh(m, surfaces)))
    body.append(chunk(EOBJ_MESHES, b"".join(ms)))
    sf = [struct.pack("<I", len(surfaces))]
    for s in surfaces:
        sf.append(sz(s["name"]) + sz(s.get("shader", "default")) + sz(s.get("xrlc", "default")) +
                  sz(s.get("gamemtl", "default")) + sz(s.get("texture", "")) + sz("Texture") +
                  struct.pack("<III", SF_2SIDED if s.get("two_sided") else 0, FVF_XYZ_NORMAL_TEX1, 1))
    body.append(chunk(EOBJ_SURFACES3, b"".join(sf)))
    return chunk(EOBJ_BODY, b"".join(body))


def _mesh(m, surfaces):
    pos = np.ascontiguousarray(m["pos"], "<f4").reshape(-1, 3)
    uv = np.ascontiguousarray(m["uv"], "<f4").reshape(-1, 2)
    faces = np.asarray(m["faces"], np.int64).reshape(-1, 3)
    n, nf = len(pos), len(faces)
    lo, hi = pos.min(0), pos.max(0)
    f = np.zeros(nf, FACE)
    for k in range(3):
        f[f"p{k}"] = faces[:, k]
        f[f"r{k}"] = faces[:, k]          # one vmap reference per vertex (vertices are not shared between UVs)
    out = [chunk(EMESH["version"], struct.pack("<H", 0x11)), chunk(EMESH["name"], sz(m["name"])),
           chunk(EMESH["bbox"], struct.pack("<6f", *lo, *hi)), chunk(EMESH["flags"], b"\x01"),
           chunk(EMESH["bop"], struct.pack("<ii", 0, 0)),
           chunk(EMESH["verts"], struct.pack("<I", n) + pos.tobytes()),
           chunk(EMESH["faces"], struct.pack("<I", nf) + f.tobytes()),
           chunk(EMESH["sg"], np.zeros(nf, "<u4").tobytes())]
    if m.get("nor") is not None:          # IX-Ray SDK: per face corner, stored with x and z negated
        nr = np.asarray(m["nor"], np.float32).reshape(-1, 3)[faces.reshape(-1)].copy()
        nr[:, 0] *= -1
        nr[:, 2] *= -1
        out.append(chunk(EMESH["normals"], nr.astype("<f4").tobytes()))
    refs = np.zeros(n, np.dtype([("c", "u1"), ("vm", "<i4"), ("i", "<i4")]))
    refs["c"], refs["vm"], refs["i"] = 1, 0, np.arange(n)
    out.append(chunk(EMESH["vmrefs"], struct.pack("<I", n) + refs.tobytes()))
    sf = [struct.pack("<H", len(np.unique(m["surface"])))]
    surf = np.asarray(m["surface"], np.int64)
    for s in np.unique(surf):
        ids = np.nonzero(surf == s)[0].astype("<i4")
        sf.append(sz(surfaces[int(s)]["name"]) + struct.pack("<I", len(ids)) + ids.tobytes())
    out.append(chunk(EMESH["sface"], b"".join(sf)))
    vm = sz("Texture") + struct.pack("<BBBI", 2, 0, 0, n) + uv.tobytes() + np.arange(n, dtype="<i4").tobytes()
    out.append(chunk(EMESH["vmaps2"], struct.pack("<I", 1) + vm))
    return b"".join(out)


def read_object(data):
    """-> {"flags", "surfaces": [...], "meshes": [{"name", "pos", "faces", "uv" (per face corner), "surface"}]}"""
    top = chunks(data)
    if EOBJ_BODY not in top:
        raise ValueError("not an .object file")
    o, s = top[EOBJ_BODY]
    body = chunks(data, o, o + s)
    flags = struct.unpack_from("<I", data, body[EOBJ_FLAGS][0])[0] if EOBJ_FLAGS in body else 0
    surfaces = []
    if EOBJ_SURFACES3 in body:
        p = body[EOBJ_SURFACES3][0]
        cnt = struct.unpack_from("<I", data, p)[0]
        p += 4
        for _ in range(cnt):
            vals = []
            for _k in range(6):
                v, p = _cstr(data, p)
                vals.append(v)
            fl = struct.unpack_from("<I", data, p)[0]
            p += 12
            surfaces.append({"name": vals[0], "shader": vals[1], "xrlc": vals[2], "gamemtl": vals[3], "texture": vals[4],
                             "two_sided": bool(fl & SF_2SIDED)})
    meshes = []
    if EOBJ_MESHES in body:
        o2, s2 = body[EOBJ_MESHES]
        for _c, mo, ms in chunk_list(data, o2, o2 + s2):
            mc = chunks(data, mo, mo + ms)
            name = _cstr(data, mc[EMESH["name"]][0])[0] if EMESH["name"] in mc else ""
            p = mc[EMESH["verts"]][0]
            nv = struct.unpack_from("<I", data, p)[0]
            pos = np.frombuffer(data, "<f4", nv * 3, p + 4).reshape(-1, 3)
            p = mc[EMESH["faces"]][0]
            nf = struct.unpack_from("<I", data, p)[0]
            fc = np.frombuffer(data, FACE, nf, p + 4)
            faces = np.stack([fc["p0"], fc["p1"], fc["p2"]], 1)
            refs = np.stack([fc["r0"], fc["r1"], fc["r2"]], 1)
            # vmap refs -> uv of each face corner (first uv vmap)
            uvc = np.zeros((nf, 3, 2), np.float32)
            if EMESH["vmrefs"] in mc and (EMESH["vmaps2"] in mc or EMESH.get("vmaps1") in mc):
                p = mc[EMESH["vmrefs"]][0]
                nref = struct.unpack_from("<I", data, p)[0]
                p += 4
                ref_vm, ref_i = np.zeros(nref, np.int64), np.zeros(nref, np.int64)
                buf = memoryview(data)
                for r in range(nref):            # each reference: count + (vmap, index) pairs; the first is the uv
                    c = buf[p]
                    ref_vm[r], ref_i[r] = struct.unpack_from("<ii", data, p + 1)
                    p += 1 + 8 * c
                p = mc[EMESH["vmaps2"]][0]
                nvm = struct.unpack_from("<I", data, p)[0]
                p += 4
                vmaps = []
                for _ in range(nvm):
                    _nm, p = _cstr(data, p)
                    dim, poly, typ, cnt = struct.unpack_from("<BBBI", data, p)
                    p += 7
                    vm = np.frombuffer(data, "<f4", cnt * dim, p).reshape(cnt, dim)
                    p += cnt * dim * 4 + cnt * 4 + (cnt * 4 if poly else 0)
                    vmaps.append((typ, vm))
                for vi, (typ, vm) in enumerate(vmaps):
                    if typ == 0:
                        sel = ref_vm[refs] == vi
                        uvc[sel] = vm[np.clip(ref_i[refs][sel], 0, len(vm) - 1)]
                        break
            surf = np.zeros(nf, np.int64)
            if EMESH["sface"] in mc:
                p = mc[EMESH["sface"]][0]
                cnt = struct.unpack_from("<H", data, p)[0]
                p += 2
                names = {s["name"]: k for k, s in enumerate(surfaces)}
                for _ in range(cnt):
                    nm, p = _cstr(data, p)
                    k = struct.unpack_from("<I", data, p)[0]
                    ids = np.frombuffer(data, "<i4", k, p + 4)
                    p += 4 + 4 * k
                    surf[ids] = names.get(nm, 0)
            nor = None
            if EMESH["normals"] in mc:          # IX-Ray: a normal per face corner, x and z negated
                o3, s3 = mc[EMESH["normals"]]
                if s3 >= nf * 36:
                    nor = np.frombuffer(data, "<f4", nf * 9, o3).reshape(nf, 3, 3).copy()
                    nor[:, :, 0] *= -1
                    nor[:, :, 2] *= -1
            meshes.append({"name": name, "pos": pos, "faces": faces, "refs": refs, "uv": uvc, "surface": surf,
                           "corner_nor": nor})
    return {"flags": flags, "surfaces": surfaces, "meshes": meshes}


# ---- LTX (CInifile) writing, the SDK's way: "[section]" then "        key = value"
class Ltx:
    def __init__(self):
        self.sections = {}

    def w(self, sect, key, value):
        self.sections.setdefault(sect, []).append((key, value))

    def text(self):
        out = []
        for name, items in self.sections.items():
            out.append(f"[{name}]")
            for k, v in items:
                if isinstance(v, str) and "\n" in v:
                    v = v.replace("\r\n", "\n").replace("\n", "\r\n")
                out.append(f"{'':8}{k:<32} = {v}".rstrip() if v != "" else f"{'':8}{k:<32} =")
            out.append(" ")
        return "\r\n".join(out) + "\r\n"

    def bytes(self):
        return self.text().encode("cp1251", "replace")


def fvec(v):
    return ",".join(f"{float(x):f}" for x in v)


def parse_ltx(text):
    """A plain LTX reader for the SDK files: {section: {key: value}} (keys in order). A value in quotes may run over
    several lines (custom data of spawn objects) and keeps its ';' and line breaks."""
    out, cur = {}, None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        i += 1
        st = raw.strip()
        if cur is not None and "=" in st and not st.startswith(("[", ";")):
            k, v = st.split("=", 1)
            v = v.lstrip()
            if v.startswith('"'):
                body = v
                if v.rstrip() == '"' and i < len(lines) and lines[i].strip().replace(" ", "") == '"=':
                    # a file an older version saved: a quoted value of blank lines was cut at its first line and
                    # its closing quote became a key - put back as an empty value
                    cur[k.strip()] = '""'
                    i += 1
                    continue
                while not (len(body.rstrip()) > 1 and body.rstrip().endswith('"')) and i < len(lines):
                    body += "\n" + lines[i]
                    i += 1
                cur[k.strip()] = body.rstrip()
                continue
            cur[k.strip()] = v.split(";", 1)[0].strip()
            continue
        line = st.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and "]" in line:
            cur = out.setdefault(line[1:line.index("]")], {})
        elif cur is not None:
            cur[line] = ""
    return out


def guid():
    import os
    return struct.unpack("<QQ", os.urandom(16))


def level_ltx(level_name, guid_pair, camera=None):
    L = Ltx()
    L.w("version", "value", 5)
    sect = "level_options"
    L.w(sect, "version", 11)
    L.w(sect, "level_path", f"{level_name}")
    L.w(sect, "level_prefix", "")
    L.w(sect, "bop", '""')
    L.w(sect, "version_bp", 9)
    L.w(sect, "light_hemi_quality", 3)
    L.w(sect, "light_sun_quality", 3)
    L.w(sect, "game_type", 1)
    bp = "build_params"
    for k, v in (("smooth_angle", "75.000000"), ("weld_distance", "0.005000"), ("light_pixel_per_meter", "10.000000"),
                 ("light_jitter_samples", 9), ("light_rms_zero", 4), ("light_rms", 4), ("light_quality", 1),
                 ("light_quality_reserved", 0)):
        L.w(bp, k, v)
    for i in range(6):
        L.w(bp, f"reserved_{i}", "0.000000")
    L.w("guid", "guid_g0", guid_pair[0])
    L.w("guid", "guid_g1", guid_pair[1])
    L.w("level_tag", "owner", "stalker_unpacker")
    L.w("level_tag", "create_time", int(time.time()))
    L.w("level_tag", "material_ids", 1)     # surfaces name game materials by their ID (see read_gamemtl)
    L.w("level_tag", "xrlc_pick", 2)        # xrLC shaders picked so that they cast shadows (see decompile._pick_xrlc)
    hpb, pos = camera or ((0.0, 0.0, 0.0), (0.0, 10.0, 0.0))
    L.w("camera", "hpb", fvec(hpb))
    L.w("camera", "pos", fvec(pos))
    return L


def part_ltx(guid_pair):
    L = Ltx()
    L.w("guid", "guid_g0", guid_pair[0])
    L.w("guid", "guid_g1", guid_pair[1])
    L.w("modif", "name", "stalker_unpacker")
    L.w("modif", "time", int(time.time()))
    return L


# ---- libraries of the game
def read_xrlc_shaders(data):
    """shaders_xrlc.xr: 144-byte records {name[128], u32 flags, translucency, ambient, lm density}."""
    out = []
    for i in range(len(data) // 144):
        rec = data[i * 144:(i + 1) * 144]
        name = rec[:128].split(b"\0", 1)[0].decode("cp1251", "replace")
        flags, tr_, amb, dens = struct.unpack_from("<Ifff", rec, 128)
        out.append({"name": name, "collision": bool(flags & 1), "rendering": bool(flags & 2), "vertex": bool(flags & 8),
                    "cast_shadow": bool(flags & 16), "translucency": tr_, "ambient": amb, "density": dens})
    return out


def read_gamemtl(data):
    """gamemtl.xr: {material ID: name}. level.cform stores the ID (SoC escape has IDs past the count of materials)."""
    import struct as _st
    top = chunks(data)
    if 0x1002 not in top:
        return {}
    o, s = top[0x1002]
    out = {}
    for _c, mo, ms in chunk_list(data, o, o + s):
        mc = chunks(data, mo, mo + ms)
        if 0x1000 in mc:
            a = mc[0x1000][0]
            out[_st.unpack_from("<I", data, a)[0]] = _cstr(data, a + 4)[0]
    return out


GM_DYNAMIC = 1 << 8           # SGameMtl::flDynamic: a material of physics objects, not allowed in level.cform


def read_gamemtl_flags(data):
    """gamemtl.xr: {material ID: flags} (chunk 0x1001 of each material)"""
    import struct as _st
    top = chunks(data)
    if 0x1002 not in top:
        return {}
    o, s = top[0x1002]
    out = {}
    for _c, mo, ms in chunk_list(data, o, o + s):
        mc = chunks(data, mo, mo + ms)
        if 0x1000 in mc and 0x1001 in mc:
            out[_st.unpack_from("<I", data, mc[0x1000][0])[0]] = _st.unpack_from("<I", data, mc[0x1001][0])[0]
    return out


def read_gamemtl_names(data):
    """gamemtl.xr: the materials' names in file order."""
    return list(read_gamemtl(data).values())
