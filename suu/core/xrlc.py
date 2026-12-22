"""Building a compiled level from an SDK scene - the first stage of our xrLC (after xrLC's Build / OGF / CForm code of
IX-Ray: OGF_Face_Save.cpp, xrMU_Model_export_geometry.cpp, xrSaveOGF.cpp, Build.cpp, xrSectors.cpp).

What it makes: level (shaders, visuals, sectors), level.geom, level.geomx (the fast path: positions only) and
level.cform, from rawdata/levels/<name>.level, its scene_object.part and sector.part, and rawdata/objects/*.object.

Light: surfaces xrLC lightmaps (default, def_lmap, def_trans, def_aref with a non-vertex xrLC shader) get lightmap
pages (core/lightmap.py: charts, packing, per texel the share of the sky and the sun with its cosine);
terrain-like surfaces whose texture has a <texture>_lm next to it ("implicit lighting") keep that texture as their
lightmap with the base uv; everything else is lit per vertex - the share of the sky in the normal's alpha, the sun in
the colour's alpha, traced against the collision. With lightmaps=False all of it is per vertex (fast draft). The lamps
of light.part are baked into the static rgb (lightmap _1, vertex colour, the props' c_bias) as xrLC lights a point;
props (MU models) get their placement's light in TREEDEF2 (c_bias) and the compiled level's LODs (kept or carried
over). Every sector's visuals hang flat under its root.

Taken from the compiled level the scene came from (when there is one): the header, the portals, the dynamic lights
(with the sun) and the glows - the shader list starts with the old one so the glows keep their shader ids."""
import os
import struct

import numpy as np

from . import cform as cf_mod, sdk
from .level import chunk_list
from .level_export import _chunks
from .xform import compose

MT_NORMAL, MT_HIERRARHY, MT_LOD, MT_TREE_ST = 0, 1, 6, 7
O_HEADER, O_CHILDREN_L, O_LODDEF2, O_TREEDEF2, O_GCONTAINER, O_FASTPATH = 1, 10, 11, 12, 21, 22
VB_LIMIT, IB_LIMIT = 4 << 20, 2 << 20           # bytes of one vertex buffer, indices of one index buffer
MAX_TRIS = 21000                                # per visual (u16 indices: at most 63 000 vertices)
CELL = 64.0                                     # metres: visuals are cut into cells for culling

DECL_VERT = [(0, 0, 2, 0, 0, 0), (0, 12, 4, 0, 3, 0), (0, 16, 4, 0, 6, 0), (0, 20, 4, 0, 7, 0), (0, 24, 4, 0, 10, 0),
             (0, 28, 6, 0, 5, 0)]               # r1_decl_vert: P, N, T, B, colour, tc (SHORT2)
DECL_TREE = [(0, 0, 2, 0, 0, 0), (0, 12, 4, 0, 3, 0), (0, 16, 4, 0, 6, 0), (0, 20, 4, 0, 7, 0), (0, 24, 7, 0, 5, 0)]
DECL_X = [(0, 0, 2, 0, 0, 0)]
DECL_LMAP = [(0, 0, 2, 0, 0, 0), (0, 12, 4, 0, 3, 0), (0, 16, 4, 0, 6, 0), (0, 20, 4, 0, 7, 0), (0, 24, 6, 0, 5, 0),
             (0, 28, 6, 0, 5, 1)]               # r1_decl_lmap: P, N, T, B, tc (SHORT2), lightmap tc (SHORT2 / 32768)
LMAP_ENGINES = ("default", "def_shaders\\def_lmap", "def_shaders\\def_trans", "def_shaders\\def_aref")
VERTEX_OF = {"default": "def_shaders\\def_vertex", "def_shaders\\def_lmap": "def_shaders\\def_vertex",
             "def_shaders\\def_trans": "def_shaders\\def_trans_v", "def_shaders\\def_aref": "def_shaders\\def_aref_v"}
TINY = 4.0                                      # texels: a chart smaller than this is lit per vertex
GROUP_TEXELS = 0.35 * 1024 * 1024               # texels of one visual's charts at most (a quarter-plus of a page)


class BuildError(ValueError):
    pass


def _chunk(cid, payload):
    return struct.pack("<II", cid, len(payload)) + payload


def _u8vec(v, alpha):
    """Unit vectors -> D3DCOLOR bytes as xrLC packs them (u8_vec4: z, y, x, alpha in memory)."""
    q = np.clip(np.floor((np.asarray(v, np.float64) + 1) * 0.5 * 255), 0, 255).astype(np.uint8)
    out = np.empty((len(q), 4), np.uint8)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = q[:, 2], q[:, 1], q[:, 0], alpha
    return out


def _tc24(uv):
    """s24_tc_base: uv x 1024 in a short, the fraction x 255 beside it."""
    r = np.asarray(uv, np.float64) * 1024
    prim = np.clip(np.floor(r), -32768, 32767)
    sec = np.clip(np.floor(255.5 * (r - prim)), 0, 255).astype(np.uint8)
    return prim.astype("<i2"), sec


def _basis(P, N, UV, F):
    """Tangent and binormal per vertex from the uv layout (accumulated over the triangles, orthogonal to N)."""
    T = np.zeros_like(P)
    B = np.zeros_like(P)
    p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    t0, t1, t2 = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = t1 - t0, t2 - t0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    tt = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    bb = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    for k in range(3):
        np.add.at(T, F[:, k], tt)
        np.add.at(B, F[:, k], bb)
    T -= N * (T * N).sum(1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    B -= N * (B * N).sum(1, keepdims=True)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
    return T, B


LAMP_SCALE = 1.0                          # the lamp's colour x brightness, as the SDK hands it to xrLC
# [build_params] of the .level, the SDK's names in brackets: the release quality the SDK's builder uses (3 / 3 / 9;
# SoC escape was built with sky dome 3: its open floors reach 216/255). The BVH and LightPoint in Rust (shadow_scene)
# make it minutes; a .level's [build_params] or SUU_BUILD_PARAMS="lm_jitter=4,hemi_quality=2" go lower for drafts
HEMI_QUALITY = 3                          # hemi_quality: sky dome 1 (26 directions), 2 (91), 3 (196)
SUN_QUALITY = 3                           # sun_quality: 1, 3x3, 4x4, 7x7 sun directions (0..3)
LM_JITTER = 9                             # lm_jitter: samples per lightmap texel (1 / 4 / 9)
DEBUG_RCAST = None                        # a dict: build() fills it with the shadow faces and their surfaces
CARRY_FILE = "carry_light.npz"     # rawdata/levels/<name>/: light carried from a level of another engine
DRAFT = {"hemi_quality": 2, "sun_quality": 2, "lm_jitter": 4}   # without the Rust module: hours otherwise


def _rays_kind(mesh):
    """how the shadow rays ran: "CUDA <card>", "CPU (Rust)" or "python"; why not the GPU, in brackets"""
    if getattr(mesh, "fast", None) is None:
        return "python"
    g = getattr(mesh, "_gpu", None)
    if g is not None:
        return f"CUDA {g.name}"
    from . import cuda_light
    return f"CPU (Rust; GPU: {cuda_light.reason or 'not used'})"


def native_rays():
    """True when the Rust module has the BVH (suu_native.Shadow): release quality takes minutes"""
    from .fast import native
    return native is not None and hasattr(native, "Shadow")
def scene_lamps(part_text, scale=LAMP_SCALE):
    """light.part -> the lamps that light the static geometry: point and spot lights with "static" in their
    light_flags (bit 1) or, for the decompiled ones, the run-time lamps (bit 2), as xrLC takes them (Build_Load):
    colour x brightness, range x 1.1 (Build_Load), attenuation; scale: [build_params] lamp_scale (1: as the SDK).
    A lamp the compiled level holds twice (each lamp of the original levels: the SDK exported them twice) bakes with
    twice its colour, as it did in the original - one object with suu_twins, or two objects of an older
    decompile. -> [dict]"""
    out = []
    if not part_text:
        return out
    vec = lambda v: np.array([float(x) for x in v.split(",")], np.float64)  # noqa: E731
    seen = {}
    for sect, o in sdk.parse_ltx(part_text).items():
        if not sect.startswith("object_") or sect.count("_") != 1 or "position" not in o:
            continue
        try:
            typ = int(o.get("type", 1) or 1)
            flags = int(o.get("light_flags", 2) or 0)
            # static (bit 1); a decompiled run-time lamp (2 alone) lit the static geometry too in the games checked,
            # unless the scene turned that off
            if typ == 3 or not (flags & 1 or (flags == 2 and o.get("suu_static", "on") != "off")):
                continue
            col = vec(o.get("color", "1,1,1"))[:3] * float(o.get("brightness", 1) or 1) * scale
            rng = float(o.get("range", 0) or 0) * 1.1
            a0, a1, a2 = (float(o.get(k, d) or 0) for k, d in (("attenuation0", 1), ("attenuation1", 0), ("attenuation2", 0)))
        except ValueError:
            continue
        if rng <= 0 or col.max() <= 0:
            continue
        den = a0 + a1 * rng + a2 * rng * rng
        key = (typ, tuple(np.round(vec(o["position"]), 3)), round(rng, 3))
        if key in seen:                           # an older decompile: the level's twin record as a second object
            # (the first one of the part wins: the twins come later, and an edit went to the first or both)
            seen[key]["copies"] += 1
            continue
        twins = [t for t in str(o.get("suu_twins", "")).split(",") if t.strip().isdigit()]
        lp = {"pos": vec(o["position"]), "color": col, "range": rng, "a": (a0, a1, a2), "copies": 1 + len(twins),
              "falloff": 1.0 / (rng * den) if den > 0 else 0.0}
        seen[key] = lp
        out.append(lp)
    for lp in out:            # the SDK handed the original levels' lamps to xrLC twice: they baked twice as bright
        lp["color"] = lp["color"] * lp.pop("copies")
    return out


class _Buffers:
    """Vertex and index buffers as xrLC's VBContainer / IBContainer: a new buffer when one would grow too big."""

    def __init__(self, decls, stride):
        self.decls, self.stride = decls, stride
        self.vb = []          # [(decl, [bytes])]
        self.ib = []          # [[arrays]]
        self._vn = {}         # decl index -> (buffer id, vertex count)
        self._in = None

    def add_vertices(self, decl, data):
        n = len(data) // self.stride[decl]
        cur = self._vn.get(decl)
        if cur is None or (cur[1] + n) * self.stride[decl] > VB_LIMIT:
            self.vb.append((decl, []))
            cur = (len(self.vb) - 1, 0)
        self.vb[cur[0]][1].append(data)
        self._vn[decl] = (cur[0], cur[1] + n)
        return cur[0], cur[1]

    def add_indices(self, idx):
        idx = np.asarray(idx, "<u2").reshape(-1)
        if self._in is None or self._in[1] + len(idx) > IB_LIMIT:
            self.ib.append([])
            self._in = (len(self.ib) - 1, 0)
        k, n = self._in
        self.ib[k].append(idx)
        self._in = (k, n + len(idx))
        return k, n

    def geom(self, header=None):
        vb = [struct.pack("<I", len(self.vb))]
        for decl, parts in self.vb:
            d = self.decls[decl]
            data = b"".join(parts)
            vb.append(b"".join(struct.pack("<HHBBBB", *e) for e in d) + struct.pack("<HHBBBB", 0xFF, 0, 17, 0, 0, 0))
            vb.append(struct.pack("<I", len(data) // self.stride[decl]) + data)
        ib = [struct.pack("<I", len(self.ib))]
        for parts in self.ib:
            a = np.concatenate(parts) if parts else np.zeros(0, "<u2")
            ib.append(struct.pack("<I", len(a)) + a.astype("<u2").tobytes())
        return (_chunk(1, header or struct.pack("<HH", 14, 0)) + _chunk(9, b"".join(vb)) + _chunk(10, b"".join(ib))
                + _chunk(11, struct.pack("<I", 0)))


def lamps_of_records(ch6, scale=LAMP_SCALE):
    """The run-time lamps of a compiled level (chunk 6; every record, twins too: each baked) as scene_lamps gives
    them. -> [dict]"""
    out = []
    for q in range(0, len(ch6 or b"") - 107, 108):
        typ = struct.unpack_from("<I", ch6, q + 4)[0]
        if typ == 3:
            continue
        col = np.array(struct.unpack_from("<3f", ch6, q + 8), np.float64) * scale
        pos = np.array(struct.unpack_from("<3f", ch6, q + 56), np.float64)
        rng, _f, a0, a1, a2 = struct.unpack_from("<5f", ch6, q + 80)
        if rng <= 0 or col.max() <= 0:
            continue                             # each record bakes, twins too (as in the original)
        rng *= 1.1
        den = a0 + a1 * rng + a2 * rng * rng
        out.append({"pos": pos, "color": col, "range": rng, "a": (a0, a1, a2),
                    "falloff": 1.0 / (rng * den) if den > 0 else 0.0})
    return out


def portals_from_part(data, n_sectors):
    """portal.part -> (level chunk 4: {u16 front, u16 back, vec3[6], u32 count} per portal, [portal numbers of each
    sector]), or (None, None) without the part. Sectors by their name sector_N; a portal with more than 6 corners
    keeps 6 (the engine's limit)."""
    if not data:
        return None, None
    recs, of = [], {s: [] for s in range(n_sectors)}
    for sect, o in sdk.parse_ltx(data.decode("cp1251", "replace")).items():
        if not sect.startswith("object_") or sect.count("_") != 1:
            continue
        idx = []
        for key in ("sector_front", "sector_back"):
            t = o.get(key, "").rsplit("_", 1)[-1]
            idx.append(int(t) if t.isdigit() else -1)
        if min(idx) < 0 or max(idx) >= n_sectors or idx[0] == idx[1]:
            continue
        try:
            V = [[float(x) for x in o[f"vertex_{i:04d}"].split(",")] for i in range(min(int(o.get("vert_count", 0)), 6))]
        except (KeyError, ValueError):
            continue
        if len(V) < 3:
            continue
        pad = V + [[0.0, 0.0, 0.0]] * (6 - len(V))
        k = len(recs)
        recs.append(struct.pack("<HH", *idx) + np.asarray(pad, "<f4").tobytes() + struct.pack("<I", len(V)))
        of[idx[0]].append(k)
        of[idx[1]].append(k)
    return b"".join(recs), of


def _mkey(M):
    return tuple(np.round(np.asarray(M, np.float64)[:, :3].reshape(-1), 2))


def old_lods(vis):
    """The compiled level's LODs of props (MT_LOD: 8 world-space faces with their picture in the level_lods atlas,
    one per placement, its children the placement's parts): {placement matrix key: (shader id, LODDEF2 bytes, M)}."""
    out = {}
    if not vis:
        return out
    V = {c: {k: (o2, s2) for k, o2, s2 in _chunks(vis, o, o + sz)} for c, o, sz in _chunks(vis, 0, len(vis))}
    for c, sub in V.items():
        if O_HEADER not in sub or O_LODDEF2 not in sub or O_CHILDREN_L not in sub:
            continue
        ho = sub[O_HEADER][0]
        if vis[ho + 1] != MT_LOD:
            continue
        o, _s = sub[O_CHILDREN_L]
        n = struct.unpack_from("<I", vis, o)[0]
        kids = struct.unpack_from(f"<{n}I", vis, o + 4) if n else ()
        td = next((V[k][O_TREEDEF2] for k in kids if k in V and O_TREEDEF2 in V[k]), None)
        if td is None:
            continue
        M = np.frombuffer(vis, "<f4", 16, td[0]).reshape(4, 4).astype(np.float64)
        lo, ls = sub[O_LODDEF2]
        out[_mkey(M)] = (struct.unpack_from("<H", vis, ho + 2)[0], bytes(vis[lo:lo + ls]), M)
    return out


def lod_moved(loddef, M_src, M_new):
    """A LOD's faces carried from one placement to another (the picture turns with the model about the vertical);
    None when the model is turned over relative to the source placement (the pictures were taken from the sides)."""
    T = np.linalg.inv(M_src) @ M_new
    sc = np.linalg.norm(T[:3, :3], axis=1)
    if abs(T[1, 1] / sc[1]) < 0.97 or T[1, 1] < 0:            # turned over more than ~14 degrees: not upright
        return None
    rec = np.frombuffer(loddef, np.dtype([("p", "<f4", 3), ("t", "<f4", 2), ("c", "<u4"), ("s", "<u4")])).copy()
    P = rec["p"].astype(np.float64)
    rec["p"] = (np.c_[P, np.ones(len(P))] @ T)[:, :3]
    return rec.tobytes()


def _header(vtype, shader, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    if len(pts):
        lo, hi = pts.min(0), pts.max(0)
    else:
        lo = hi = np.zeros(3)
    c = (lo + hi) / 2
    r = float(np.sqrt(((pts - c) ** 2).sum(1)).max()) if len(pts) else 0.0
    return _chunk(O_HEADER, struct.pack("<BBH6f4f", 4, vtype, shader, *lo, *hi, *c, r)), lo, hi


def load_scene(read_raw, level_rel):
    """-> scene objects [{name, ref, matrix, object}] and sector of each (object, mesh) from sector.part."""
    part_dir = level_rel[:-len(".level")] + "/"
    data = read_raw(part_dir + "scene_object.part")
    if data is None:
        raise BuildError(part_dir + "scene_object.part: not found")
    ltx = sdk.parse_ltx(data.decode("cp1251", "replace"))
    cache, objs, missing = {}, [], set()
    for sect, o in ltx.items():
        if not sect.startswith("object_") or o.get("clsid", "2") != "2":
            continue
        ref = o.get("reference_name", "").replace("\\", "/")
        if ref not in cache:
            d = read_raw("objects/" + ref + ".object")
            try:
                cache[ref] = sdk.read_object(d) if d else None
            except Exception:  # noqa: BLE001
                cache[ref] = None
        if cache[ref] is None:
            missing.add(ref)
            continue
        f = lambda key, dflt: [float(x) for x in o.get(key, dflt).split(",")]  # noqa: E731
        pos, rot, scale = f("position", "0,0,0"), f("rotation", "0,0,0"), f("scale", "1,1,1")
        M = compose(np.array(pos), (rot[1], rot[0], rot[2]), np.array(scale))
        objs.append({"name": o.get("name", sect), "ref": ref, "matrix": M, "object": cache[ref]})
    sector_of = {}
    sp = read_raw(part_dir + "sector.part")
    names = []
    if sp:
        for sect, o in sdk.parse_ltx(sp.decode("cp1251", "replace")).items():
            if not sect.startswith("object_"):
                continue
            nm = o.get("name", sect)
            si = int(nm.split("_")[-1]) if nm.startswith("sector_") and nm.split("_")[-1].isdigit() else len(names)
            names.append(nm)
            for k in range(int(o.get("items_count", 0))):
                sector_of[(o.get(f"item_object_name_{k:04d}", ""), o.get(f"item_mesh_name_{k:04d}", ""))] = si
    return objs, sector_of, sorted(missing)


def base_densities(level_data, geom_data, ppm):
    """Lightmap density of each texture in a compiled level, as xrLC gave it (its surfaces' xrLC shaders: 1, 0.5,
    0.3, 0.1...): sqrt(texels per square metre) / ppm, area-weighted. A level made by us (one density for all) gives
    nothing. -> {texture (lower case): density}"""
    from . import level as lvmod
    try:
        r = lvmod.parse(level_data, geom_data)
    except Exception:  # noqa: BLE001 - not a level we can read: no densities
        return {}
    acc = {}
    for m in r["meshes"]:
        if not (m.get("lmap") or "").lower().startswith("lmap") or m.get("uv2") is None:
            continue
        idx = np.asarray(m["idx"]).reshape(-1, 3)
        P = np.asarray(m["pos"], np.float64)[idx]
        U = np.asarray(m["uv2"], np.float64)[idx] * 1024
        wa = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
        e1, e2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
        ua = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
        a = acc.setdefault((m.get("texture") or "").lower(), [0.0, 0.0])
        a[0] += wa.sum()
        a[1] += ua.sum()
    out = {t: float(np.clip(np.sqrt(u / w) / ppm, 0.01, 1.0)) for t, (w, u) in acc.items() if w > 0.5}
    if len(out) < 4 or np.ptp(np.log(list(out.values()))) < np.log(2.5):
        return {}
    return out


def build(read_raw, read_game, level_rel, level_dir, progress=None, lightmaps=True, read_base=None):
    """read_raw(path from rawdata), read_game(path from gamedata); level_rel: 'levels/<name>.level';
    level_dir: 'levels/<name>/' in gamedata. read_base(path): the game's files as they were before our exports
    (the original level's lightmap density per texture comes from there). -> ({file in gamedata: bytes}, report)"""
    from . import raycast

    import time as _time
    timing, _ph = {}, [None, _time.perf_counter(), _time.perf_counter()]

    def step(i, n, what, frac=0.0):
        if what != _ph[0]:                  # seconds per phase, for the report
            now = _time.perf_counter()
            if _ph[0]:
                timing[_ph[0]] = round(timing.get(_ph[0], 0.0) + now - _ph[1], 1)
            _ph[0], _ph[1] = what, now
        if progress:
            progress(i + frac, n, what)
    step(0, 7, "scene")
    objs, sector_of, missing = load_scene(read_raw, level_rel)
    ppm = 10.0
    lvl_ltx = read_raw(level_rel)
    lvl_opts = sdk.parse_ltx(lvl_ltx.decode("cp1251", "replace")) if lvl_ltx else {}
    try:
        ppm = float(lvl_opts.get("build_params", {}).get("light_pixel_per_meter", ppm))
    except ValueError:
        pass
    lib = {s["name"].lower(): s for s in sdk.read_xrlc_shaders(read_game("shaders_xrlc.xr") or b"")}
    gm = sdk.read_gamemtl(read_game("gamemtl.xr") or b"")
    if lvl_opts.get("level_tag", {}).get("material_ids"):
        mtl = {n.lower(): i for i, n in gm.items()}             # name -> ID, as level.cform keeps it
    else:   # decompiled by an older version: it named a face's material by its ID taken as an index - undo the same way
        mtl = {n.lower(): i for i, n in enumerate(gm.values())}
    old = read_game(level_dir + "level")
    old_top = {c: (o, s) for c, o, s in _chunks(old, 0, len(old))} if old else {}

    def old_chunk(cid):
        if cid not in old_top:
            return None
        o, s = old_top[cid]
        return old[o:o + s]
    shaders = [""]
    if old_chunk(2):
        sh = old_chunk(2)
        shaders = [x.decode("cp1251", "replace") for x in sh[4:].split(b"\0")][:struct.unpack_from("<I", sh, 0)[0]]
    shader_id = {s.lower(): i for i, s in enumerate(shaders)}
    lm_form = old_shader_form(shaders)

    def lm_name(page):
        n = page + 1
        return f"lmap#{n}_1,lmap#{n}_2" if lm_form == "two" else f"lmap#{n}"

    def register(name):
        k = name.lower()
        if k not in shader_id:
            shader_id[k] = len(shaders)
            shaders.append(name)
        return shader_id[k]
    n_sectors = len(chunk_list(old_chunk(8))) if old_chunk(8) else max(list(sector_of.values()) + [0]) + 1
    n_sectors = max([n_sectors] + [v + 1 for v in sector_of.values()])      # sectors made in the scene
    portals4, sector_portals = portals_from_part(read_raw(level_rel[:-len(".level")] + "/portal.part"), n_sectors)
    # ---- the scene's faces: static ones in world space, MU models once in their own space
    step(1, 7, "faces")
    surf_key, surfs = {}, []
    base_dens = {}
    base_read = None                 # where the game's original level is (not one of our builds)
    for rd in (read_base, read_game):
        if rd is None:
            continue
        lv_, ge_ = rd(level_dir + "level"), rd(level_dir + "level.geom")
        if lv_ and ge_:
            base_dens = base_densities(lv_, ge_, ppm)
            if base_dens:
                base_read = rd
                break

    implicit_cache = {}
    # [build_params] implicit: textures lit implicitly that have no _lm yet (terrain brought from another engine):
    # baked here as xrLC does - <texture>_lm (lamps rgb + sun) and <texture> with the hemi in its alpha, in the level
    make_implicit = {t.strip().lower() for t in str(lvl_opts.get("build_params", {}).get("implicit", "")).split(",")
                     if t.strip()}

    def implicit(tex):
        """<texture>_lm in the game's textures: xrLC's implicit lighting (terrain) - that texture is the lightmap."""
        if not tex:
            return False
        if tex not in implicit_cache:
            t = tex.replace("\\", "/")
            implicit_cache[tex] = (read_game(level_dir + t + "_lm.dds") is not None      # the level's own folder first
                                   or read_game("textures/" + t + "_lm.dds") is not None)
        return implicit_cache[tex]

    # a scene decompiled before xrlc_pick 2 got def_selflight for vertex-lit faces without collision (tree leaves,
    # bushes): no shadows and lit by themselves - such a level builds them as def_vertex_ghost
    old_pick = bool(lvl_opts.get("level_tag", {}).get("material_ids")) and not lvl_opts.get("level_tag", {}).get("xrlc_pick")

    def surface(s):
        xn = s.get("xrlc", "").lower()
        if old_pick and xn == "def_shaders\\def_selflight" and "def_shaders\\def_vertex_ghost" in lib:
            xn = "def_shaders\\def_vertex_ghost"
        x = lib.get(xn, {})
        key = (s.get("shader", ""), s.get("texture", ""), s.get("gamemtl", ""), bool(x.get("collision", True)),
               bool(x.get("rendering", True)), bool(x.get("cast_shadow", True)),
               float(x.get("density", 1.0) or 1.0), s.get("xrlc", "").lower() in ("", "default"),
               float(x.get("ambient", 0.0) or 0.0), float(x.get("translucency", 0.0) or 0.0))
        if key not in surf_key:
            surf_key[key] = len(surfs)
            eng = (key[0] or "default").lower()
            bake_imp = eng not in LMAP_ENGINES and key[1].lower() in make_implicit and not implicit(key[1])
            imp = eng not in LMAP_ENGINES and (implicit(key[1]) or bake_imp)
            surfs.append({"shader": key[0], "texture": key[1], "gamemtl": key[2], "collision": key[3], "rendering": key[4],
                          "lmap": lightmaps and eng in LMAP_ENGINES and not x.get("vertex", False),
                          "implicit": imp, "bake_implicit": bake_imp, "shadow": key[5], "amb": key[8], "trans": key[9],
                          # a decompiled surface ('default'): the original level's density of its texture
                          "density": base_dens.get(key[1].lower(), key[6]) if key[7] else key[6]})
        return surf_key[key]
    CP, CN, CUV, FS, FSEC = [], [], [], [], []
    mu_models, mu_refs = {}, []
    for ob in objs:
        o = ob["object"]
        sids = [surface(s) for s in o["surfaces"]] or [surface({})]
        if o["flags"] & sdk.EO_MULTIPLE_USAGE:
            if ob["ref"] not in mu_models:
                mu_models[ob["ref"]] = {"object": o, "sids": sids}
            mu_refs.append(ob)
            continue
        M = ob["matrix"]
        R, t = M[:3, :3], M[3, :3]
        Rn = np.linalg.inv(R).T
        for m in o["meshes"]:
            F = np.asarray(m["faces"], np.int64)
            if not len(F):
                continue
            P = np.asarray(m["pos"], np.float64)
            corners = P[F] @ R + t                          # (f, 3, 3)
            if m.get("corner_nor") is not None:
                nor = m["corner_nor"] @ Rn
            else:
                fn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                acc = np.zeros((len(P), 3))
                for k in range(3):
                    np.add.at(acc, F[:, k], fn)
                acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
                nor = acc[F] @ Rn
            nor /= np.maximum(np.linalg.norm(nor, axis=2, keepdims=True), 1e-12)
            sec = sector_of.get((ob["name"], m["name"]))
            if sec is None and m["name"].startswith("sector_") and m["name"][7:].isdigit():
                sec = int(m["name"][7:])
            CP.append(corners)
            CN.append(nor)
            CUV.append(np.asarray(m["uv"], np.float64))
            FS.append(np.asarray([sids[int(s)] if int(s) < len(sids) else sids[0] for s in m["surface"]], np.int64))
            FSEC.append(np.full(len(F), -1 if sec is None else sec, np.int64))
    if not CP:
        raise BuildError("the scene has no static geometry")
    CP, CN, CUV = np.concatenate(CP), np.concatenate(CN), np.concatenate(CUV)
    FS, FSEC = np.concatenate(FS), np.concatenate(FSEC)
    rend = np.array([surfs[s]["rendering"] for s in FS])
    coll = np.array([surfs[s]["collision"] for s in FS])
    # ---- collision: static faces, then every placed MU model's
    step(2, 7, "collision")
    cP, cS, cSec = [CP[coll]], [FS[coll]], [FSEC[coll]]
    mu_world = []
    for ob in mu_refs:
        mm = mu_models[ob["ref"]]
        M = ob["matrix"]
        for m in mm["object"]["meshes"]:
            F = np.asarray(m["faces"], np.int64)
            if not len(F):
                continue
            corners = np.asarray(m["pos"], np.float64)[F] @ M[:3, :3] + M[3, :3]
            sids = np.asarray([mm["sids"][int(s)] if int(s) < len(mm["sids"]) else mm["sids"][0] for s in m["surface"]])
            mu_world.append((ob, corners, sids))
    # sectors of faces without one (collision-only objects: bush and fence collision...) and of the MU placements:
    # the sector of the nearest face below that has one. Never a face without a sector itself: those used to fall
    # back to sector 0 - a small room - and the game, taking the camera's sector from the face under it, drew only
    # that room when the player stood in a bush.
    def sector_under(points):
        out = np.full(len(points), -1, np.int64)
        known = FSEC >= 0
        if not known.any() or not len(points):
            return np.maximum(out, 0)
        tk = CP[known]
        sk = FSEC[known]
        q_ = np.round(tk.reshape(-1, 3) * 1000).astype(np.int64)
        _u_, first_, inv_ = np.unique(q_, axis=0, return_index=True, return_inverse=True)
        smesh = raycast.Mesh(tk.reshape(-1, 3)[first_].astype(np.float32), inv_.reshape(-1, 3).astype(np.uint32))
        pts = np.asarray(points, np.float64)
        for lift in (0.5, 30.0):
            todo = np.nonzero(out < 0)[0]
            if not len(todo):
                break
            o = pts[todo] + [0, lift, 0]
            _t, tri = smesh.cast(o, np.repeat([[0.0, -300.0, 0.0]], len(o), 0), 1.0)
            tri = np.asarray(tri)
            out[todo] = np.where(tri >= 0, sk[np.maximum(tri, 0)], -1)
        todo = np.nonzero(out < 0)[0]
        if len(todo):                                    # nothing below: the nearest face's sector
            cen = tk.mean(1)
            for i in todo:
                out[i] = sk[int(np.argmin(((cen - pts[i]) ** 2).sum(1)))]
        return out
    if (FSEC < 0).any():
        miss = FSEC < 0
        FSEC[miss] = sector_under(CP[miss].mean(1))
        cSec[0] = FSEC[coll]
    mu_sec = sector_under([ob["matrix"][3, :3] for ob in mu_refs]) if mu_refs else np.zeros(0, np.int64)
    sec_of_ref = {id(ob): int(s) for ob, s in zip(mu_refs, mu_sec)}
    for ob, corners, sids in mu_world:
        c = np.array([surfs[s]["collision"] for s in sids])
        if c.any():
            cP.append(corners[c])
            cS.append(sids[c])
            cSec.append(np.full(int(c.sum()), sec_of_ref[id(ob)]))
    tris = np.concatenate(cP).reshape(-1, 3)
    q = np.round(tris * 1000).astype(np.int64)
    _u, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    cv = tris[first].astype(np.float32)
    cfaces = inv.reshape(-1, 3)
    good = (cfaces[:, 0] != cfaces[:, 1]) & (cfaces[:, 1] != cfaces[:, 2]) & (cfaces[:, 0] != cfaces[:, 2])
    # a dynamic material (objects\*, creatures\*: physics objects) is not allowed in level.cform - the game stops
    # with "Game material 'N' not found"; such a face gets the default material
    _gmf = sdk.read_gamemtl_flags(read_game("gamemtl.xr") or b"")
    _dflt = mtl.get("default", 0)
    mats = np.array([(lambda i: _dflt if _gmf.get(i, 0) & sdk.GM_DYNAMIC else i)(mtl.get(surfs[s]["gamemtl"].lower(), _dflt))
                     for s in np.concatenate(cS)], np.uint32)
    secs = np.concatenate(cSec).astype(np.uint32)
    ff = np.zeros((int(good.sum()), 4), np.uint32)
    ff[:, :3] = cfaces[good]
    ff[:, 3] = (mats[good] & 0x3FFF) | (secs[good] << 16)
    cform = cf_mod.write(4, cv, ff)
    # ---- what casts shadows (xrLC's ray-cast model): every face whose xrLC shader casts them - collision or not
    # (leaves, wires, props without collision), static ones and every placed MU model's; see-through textures
    # (leaves, fences, glass) let part of the light through
    from .shadow_scene import ShadowScene, clear_share
    clear_cache = {}

    def clear_of(sid):
        sf_ = surfs[sid]
        return clear_share(read_game, sf_["texture"], sf_["shader"] or "default", clear_cache)
    s_clear = np.array([clear_of(i) for i in range(len(surfs))]) if surfs else np.zeros(0)
    s_shad = np.array([surfs[i]["shadow"] for i in range(len(surfs))], bool)
    lP, lC = [CP[s_shad[FS]]], [s_clear[FS][s_shad[FS]]]
    for ob, corners, sids in mu_world:
        c = s_shad[sids]
        if c.any():
            lP.append(corners[c])
            lC.append(s_clear[sids][c])
    mesh = ShadowScene(np.concatenate(lP), np.concatenate(lC))
    if DEBUG_RCAST is not None:          # tests and analysis: which surface each shadow face is
        lS = [FS[s_shad[FS]]] + [sids[s_shad[sids]] for _ob, _c, sids in mu_world if s_shad[sids].any()]
        DEBUG_RCAST.update(tris=np.concatenate(lP), clear=np.concatenate(lC), sid=np.concatenate(lS), surfs=surfs)
    part_dir_ = level_rel[:-len(".level")] + "/"
    _lp = read_raw(part_dir_ + "light.part")
    bp = dict(lvl_opts.get("build_params", {}))
    import os as _os2                     # SUU_BUILD_PARAMS="lm_jitter=1,hemi_quality=2": over the .level's (tests)
    for kv in filter(None, _os2.environ.get("SUU_BUILD_PARAMS", "").split(",")):
        k_, _e, v_ = kv.partition("=")
        bp[k_.strip()] = v_.strip()

    if not native_rays():                 # the Python ray caster: the old, lighter defaults
        for k_, v_ in DRAFT.items():
            bp.setdefault(k_, v_)

    def _bp(key, default, cast=float):
        try:
            return cast(bp.get(key, default))
        except (TypeError, ValueError):
            return default
    lamps = scene_lamps(_lp.decode("cp1251", "replace") if _lp else "", _bp("lamp_scale", 1.0))
    sun_dir = None
    lt = old_chunk(6)
    if lt:
        for qq in range(0, len(lt) - 107, 108):
            if struct.unpack_from("<I", lt, qq + 4)[0] == 3:
                sun_dir = np.array(struct.unpack_from("<3f", lt, qq + 68), np.float64)
                break
    if sun_dir is None and bp.get("sun_dir"):      # a level from another engine: its sun ([build_params] sun_dir)
        try:
            sun_dir = np.array([float(x) for x in str(bp["sun_dir"]).split(",")[:3]], np.float64)
        except ValueError:
            sun_dir = None
    # xrLC's static lights as the SDK makes them ([build_params]: hemi_quality 1-3, sun_quality 0-3, lm_jitter 1/4/9)
    from . import xrlc_light as xl
    # which game's xrLC: SoC levels keep a level.gct of their own, Clear Sky and Call of Pripyat do not
    xrlc_game = str(bp.get("xrlc", "")).lower() or ("soc" if (read_game(level_dir + "level.gct") or
                                                       (base_read and base_read(level_dir + "level.gct"))) else "cs")
    LS = xl.Lights(sun_dir, lamps, _bp("hemi_quality", HEMI_QUALITY, int), _bp("sun_quality", SUN_QUALITY, int),
                   falloff=xrlc_game != "soc")
    # [build_params] sky_scale: the sky dome's share of hemi (0: an underground level brought from another engine -
    # no sky reaches it, its hemi is only the carried light; outer shells must not light up from above)
    _sky = _bp("sky_scale", 1.0)
    if _sky != 1.0:
        LS.hemi_energy *= max(_sky, 0.0)
        if _sky <= 0:
            LS.hemi_dirs = LS.hemi_dirs[:1]          # nothing to gather: one ray instead of the dome
    jitter = _bp("lm_jitter", LM_JITTER, int)
    # ---- static light of lamps the level no longer has (static-only ones), carried from the original
    carry = None
    carry_far = None
    base_mu = {}
    if base_read is not None:
        from . import static_carry
        base_r = static_carry.parse_base(base_read, level_dir)
        base_mu = static_carry.mu_factors(base_r)
        pts = static_carry.original_points(base_read, level_dir, base_r)
        blv = base_read(level_dir + "level")
        if pts is not None and blv:
            btop = {c: (o, s_) for c, o, s_ in _chunks(blv, 0, len(blv))}
            b6 = blv[btop[6][0]:btop[6][0] + btop[6][1]] if 6 in btop else b""
            LB = xl.Lights(sun_dir, lamps_of_records(b6, 1.0), 1, 0, falloff=xrlc_game != "soc")
            carry = static_carry.carry_of(mesh, LS, LB, pts)    # its static-only lamps (rgb) and $hemi lamps
    if carry is None:            # a level brought from another engine: its baked light as points (metro_scene)
        _cl = read_raw(part_dir_ + CARRY_FILE)
        if _cl:
            import io as _io
            from . import static_carry
            _z = np.load(_io.BytesIO(_cl))
            _cs = _bp("carry_scale", 1.0)         # [build_params] carry_scale: brighter / darker carried light
            _v = np.c_[np.clip(_z["rgb"] * _cs, 0, 1), _z["hemi"]]
            carry = static_carry.Carry(_z["pos"], _z["nor"], _v)
            # props stand away from the walls the light was baked on: within 1.5 m, any way it faces
            carry_far = static_carry.Carry(_z["pos"][::8], _z["nor"][::8], _v[::8], cell=1.5, facing=-2.0)
    # ---- render batches: sector x surface x cell, vertices welded by position, normal and uv
    step(3, 7, "batches")
    ri = np.nonzero(rend)[0]
    cen = CP[ri].mean(1)
    cx = np.floor(cen[:, 0] / CELL).astype(np.int64)
    cz = np.floor(cen[:, 2] / CELL).astype(np.int64)
    key = np.stack([FSEC[ri], FS[ri], cx, cz], 1)
    _k, kinv = np.unique(key, axis=0, return_inverse=True)
    kinv = kinv.reshape(-1)
    order = np.argsort(kinv, kind="stable")
    bounds = np.searchsorted(kinv[order], np.arange(len(_k) + 1))
    batches = []
    allP, allN = [], []
    nv = 0
    for b in range(len(_k)):
        fsel = ri[order[bounds[b]:bounds[b + 1]]]
        for s0 in range(0, len(fsel), MAX_TRIS):
            part = fsel[s0:s0 + MAX_TRIS]
            p = CP[part].reshape(-1, 3)
            n = CN[part].reshape(-1, 3)
            uv = CUV[part].reshape(-1, 2)
            rows = np.concatenate([np.round(p * 1e4), np.round(n * 1e3), np.round(uv * 1e5)], 1).astype(np.int64)
            _uu, firstv, vinv = np.unique(rows, axis=0, return_index=True, return_inverse=True)
            batches.append({"sector": int(_k[b][0]), "surf": int(_k[b][1]), "P": p[firstv], "N": n[firstv],
                            "UV": uv[firstv], "F": vinv.reshape(-1, 3), "v0": nv})
            allP.append(p[firstv])
            allN.append(n[firstv])
            nv += len(firstv)
    # ---- lightmaps: charts of the lightmapped visuals, split into groups a page can take, packed, baked
    lm_files, lm_report = {}, {}
    lm_idx = [i for i, b in enumerate(batches) if surfs[b["surf"]]["lmap"]]
    if lm_idx:
        step(4, 7, "lightmaps")
        lm_files, lm_report = _lightmaps(batches, lm_idx, surfs, ppm, mesh, LS, old_shader_form(shaders),
                                         level_dir, lambda f: step(4, 7, "lightmaps", f), jitter, carry,
                                         _bp("lm_max_pages", 0, int))
        allP = [b["P"] for b in batches]
        allN = [b["N"] for b in batches]
        nv = 0
        for b in batches:
            b["v0"] = nv
            nv += len(b["P"])
    for b in batches:
        if surfs[b["surf"]]["implicit"]:
            b["UV2"] = b["UV"]
            b["lm"] = b["UV"]                    # marker: the texture's own _lm
    if any(s_["bake_implicit"] for s_ in surfs):
        step(4, 7, "implicit")
        lm_files.update(_implicit_maps(batches, surfs, mesh, LS, carry, read_game, level_dir,
                                       _bp("implicit_size", 512, int)))
    # ---- light per vertex
    step(4, 7, "light")
    P_all, N_all = np.concatenate(allP), np.concatenate(allN)
    # xrLight.cpp: rgb and sun x 0.5; the hemisphere as LightPoint sums it (xrPhase_AdaptiveHT)
    lamp_rgb, sun, sky = xl.light_point(mesh, P_all, N_all, LS, progress=lambda f: step(4, 7, "light", f))
    lamp_rgb *= 0.5
    sun *= 0.5
    if carry is not None:
        ca = carry.at(P_all, N_all)
        if carry_far is not None:
            miss = ~ca.any(1)
            if miss.any():
                ca[miss] = carry_far.at(P_all[miss], N_all[miss])
        lamp_rgb += ca[:, :3]
        sky = sky + ca[:, 3]
    # xrPhase_AdaptiveHT: the vertices' hemisphere x 0.5, then u_SmoothVertColors(5) over each vertex's ring
    sky = sky * 0.5
    for b in batches:
        a_, z_ = b["v0"], b["v0"] + len(b["P"])
        sky[a_:z_] = xl.smooth_ring(sky[a_:z_], b["F"], b["P"], 5)
    # ---- visuals
    step(5, 7, "visuals")
    bufs = _Buffers([DECL_VERT, DECL_TREE, DECL_LMAP], [32, 32, 32])
    xbufs = _Buffers([DECL_X], [12])
    visuals = []                 # payloads
    children = {s: [] for s in range(n_sectors)}
    sec_pts = {s: [] for s in range(n_sectors)}
    for b in batches:
        s = surfs[b["surf"]]
        engine = s["shader"] or "default"
        if "page" in b:
            sid = register(f"{engine}/{s['texture']},{lm_name(b['page'])}")
        elif "lm" in b:
            sid = register(f"{engine}/{s['texture']},{s['texture']}_lm")
        else:
            engine = VERTEX_OF.get(engine.lower(), engine)
            if engine.lower().startswith("levels\\"):           # a terrain shader with no lightmap of its own
                engine = "def_shaders\\def_vertex"
            sid = register(f"{engine}/{s['texture']}")
        P, N, UV, F = b["P"], b["N"], b["UV"], b["F"]
        T, B = _basis(P, N, UV, F)
        a, z = b["v0"], b["v0"] + len(P)
        hemi = np.clip(sky[a:z] * 255 + 0.5, 0, 255).astype(np.uint8)
        sn = np.clip(sun[a:z] * 255 + 0.5, 0, 255).astype(np.uint8)
        tu, fu = _tc24(UV[:, 0])
        tv, fv = _tc24(UV[:, 1])
        rec = np.zeros((len(P), 32), np.uint8)
        rec[:, 0:12] = P.astype("<f4").view(np.uint8).reshape(-1, 12)
        rec[:, 12:16] = _u8vec(N, hemi)
        rec[:, 16:20] = _u8vec(T, fu)
        rec[:, 20:24] = _u8vec(B, fv)
        if "UV2" in b:                                   # lightmapped: tc, lightmap tc
            rec[:, 24:28] = np.stack([tu, tv], 1).astype("<i2").view(np.uint8).reshape(-1, 4)
            l2 = np.clip(np.floor(np.asarray(b["UV2"], np.float64) * 32768 + 0.5), -32768, 32767)
            rec[:, 28:32] = l2.astype("<i2").view(np.uint8).reshape(-1, 4)
            vb, vs = bufs.add_vertices(2, rec.tobytes())
        else:
            c8 = np.clip(lamp_rgb[a:z] * 255 + 0.5, 0, 255).astype(np.uint8)
            rec[:, 24:28] = np.stack([c8[:, 2], c8[:, 1], c8[:, 0], sn], 1)   # b g r sun
            rec[:, 28:32] = np.stack([tu, tv], 1).astype("<i2").view(np.uint8).reshape(-1, 4)
            vb, vs = bufs.add_vertices(0, rec.tobytes())
        ib, is_ = bufs.add_indices(F)
        xvb, xvs = xbufs.add_vertices(0, P.astype("<f4").tobytes())
        xib, xis = xbufs.add_indices(F)
        head, lo, hi = _header(MT_NORMAL, sid, P)
        g = _chunk(O_GCONTAINER, struct.pack("<6I", vb, vs, len(P), ib, is_, F.size))
        fp = _chunk(O_FASTPATH, _chunk(O_GCONTAINER, struct.pack("<6I", xvb, xvs, len(P), xib, xis, F.size)))
        sec = b["sector"] if 0 <= b["sector"] < n_sectors else 0
        children[sec].append(len(visuals))
        sec_pts[sec] += [lo, hi]
        visuals.append(g + fp + head)
    # MU models: each part's vertices once (its own shading in the normal's alpha), a TREE visual per placement
    step(6, 7, "props")
    parts_of = {}
    for ref, mm in mu_models.items():
        o = mm["object"]
        parts = []
        # the model's own shading of itself (xrLC's xrMU_Model::calc_lighting): the share of the sky each vertex
        # sees past the model's other faces - the vertex factor in the normal's alpha
        sv = [m for m in o["meshes"] if len(m["faces"])]
        self_mesh = None
        if sv:
            sc_, cl_ = [], []
            for m in o["meshes"]:
                Fm_ = np.asarray(m["faces"], np.int64)
                if not len(Fm_):
                    continue
                sids_ = np.asarray([mm["sids"][int(x)] if int(x) < len(mm["sids"]) else mm["sids"][0] for x in m["surface"]])
                c_ = s_shad[sids_]
                sc_.append(np.asarray(m["pos"], np.float64)[Fm_][c_])
                cl_.append(s_clear[sids_][c_])
            if sum(len(x) for x in sc_):
                self_mesh = ShadowScene(np.concatenate(sc_), np.concatenate(cl_))
        # its vert_ambient as the original was built (decompiled models carry no xrLC shader): from the original's
        # factor at the same vertices against ours without ambient, after the parts below are lit (two passes)
        import re as _re
        mid_ = _re.search(r"_mu_(\d+)$", ref.replace("\\", "/").rsplit("/", 1)[-1])
        own_amb = any(surfs[g_]["amb"] > 0 for g_ in mm["sids"])       # trees: their flora shaders have it already
        orig_mu = base_mu.get(int(mid_.group(1))) if (mid_ and not own_amb) else None
        pend = []
        for m in o["meshes"]:
            Fm = np.asarray(m["faces"], np.int64)
            if not len(Fm):
                continue
            Pm = np.asarray(m["pos"], np.float64)
            fn = np.cross(Pm[Fm[:, 1]] - Pm[Fm[:, 0]], Pm[Fm[:, 2]] - Pm[Fm[:, 0]])
            if m.get("corner_nor") is not None:
                nor_c = m["corner_nor"]
            else:
                acc = np.zeros_like(Pm)
                for k in range(3):
                    np.add.at(acc, Fm[:, k], fn)
                acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
                nor_c = acc[Fm]
            for si in np.unique(m["surface"]):
                sel = np.asarray(m["surface"]) == si
                gsid = mm["sids"][int(si)] if int(si) < len(mm["sids"]) else mm["sids"][0]
                if not surfs[gsid]["rendering"]:
                    continue
                for s0 in range(0, int(sel.sum()), MAX_TRIS):
                    fsel = np.nonzero(sel)[0][s0:s0 + MAX_TRIS]
                    p = Pm[Fm[fsel]].reshape(-1, 3)
                    n = np.asarray(nor_c[fsel]).reshape(-1, 3)
                    uv = np.asarray(m["uv"][fsel], np.float64).reshape(-1, 2)
                    rows = np.concatenate([np.round(p * 1e4), np.round(n * 1e3), np.round(uv * 1e5)], 1).astype(np.int64)
                    _uu, fv_, vinv = np.unique(rows, axis=0, return_index=True, return_inverse=True)
                    P, N, UV, F = p[fv_], n[fv_], uv[fv_], vinv.reshape(-1, 3)
                    T, B = _basis(P, N, UV, F)
                    lo = P.min(0)
                    low = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, lo[1], (P[:, 2].min() + P[:, 2].max()) / 2])
                    ysz = max(P[:, 1].max() - lo[1], 1e-6)
                    frac = ((P[:, 1] - low[1]) / ysz + np.linalg.norm(P - low, axis=1) / ysz) / 2
                    amb0 = surfs[gsid]["amb"] if orig_mu is None else 0.0
                    if self_mesh is not None:          # xrMU_Model::calc_lighting: hemi only, + ambient, x 0.5
                        fac0 = xl.mu_light(self_mesh, P, N, LS, np.full(len(P), amb0), rgb=False, sun=False,
                                           rng=np.random.default_rng(len(P)))[:, 4]
                    else:
                        fac0 = np.full(len(P), 0.5 * (LS.hemi_energy * len(LS.hemi_dirs) * 0.6 + amb0))
                    pend.append((P, N, UV, F, T, B, frac, fac0, gsid))
        amb_model = None
        if orig_mu is not None and pend:
            amb_model = static_carry.ambient_of(np.concatenate([q[0] for q in pend]),
                                                np.concatenate([q[7] for q in pend]), orig_mu)
        for P, N, UV, F, T, B, frac, fac0, gsid in pend:
            amb_ = surfs[gsid]["amb"] if amb_model is None else amb_model
            fac = fac0 + 0.5 * (amb_ - (surfs[gsid]["amb"] if orig_mu is None else 0.0))
            trans_ = surfs[gsid]["trans"]
            if amb_model is not None and amb_model != surfs[gsid]["amb"]:
                # the library's shader of that ambient for such a surface (def_objects_lod: 0.1, translucency 0)
                like = [x for x in lib.values() if abs(float(x.get("ambient", 0) or 0) - amb_model) < 1e-3
                        and bool(x.get("vertex")) and bool(x.get("rendering", True))
                        and bool(x.get("collision", True)) == surfs[gsid]["collision"]]
                if like:
                    trans_ = float(min(like, key=lambda x: len(x["name"])).get("translucency", 0) or 0)
            if trans_ > 0:                     # the two sides of a leaf share light (vert_translucency)
                gk = np.unique(np.round(P * 1000).astype(np.int64), axis=0, return_inverse=True)[1]
                fac = xl.translucency(fac[:, None], gk.ravel(), np.full(len(P), trans_))[:, 0]
            rec = np.zeros((len(P), 32), np.uint8)
            rec[:, 0:12] = P.astype("<f4").view(np.uint8).reshape(-1, 12)
            rec[:, 12:16] = _u8vec(N, np.clip(fac * 255 + 0.5, 0, 255).astype(np.uint8))
            rec[:, 16:20] = _u8vec(T, 0)
            rec[:, 20:24] = _u8vec(B, 0)
            tc = np.zeros((len(P), 4), np.int64)
            tc[:, 0] = np.floor(UV[:, 0] * 2048)
            tc[:, 1] = np.floor(UV[:, 1] * 2048)
            tc[:, 2] = np.floor(frac * 2048)
            rec[:, 24:32] = np.clip(tc, -32768, 32767).astype("<i2").view(np.uint8).reshape(-1, 8)
            vb, vs = bufs.add_vertices(1, rec.tobytes())
            ib, is_ = bufs.add_indices(F)
            s = surfs[gsid]
            parts.append({"P": P, "N": N, "f": fac, "amb": np.full(len(P), amb_), "trans": np.full(len(P), trans_),
                          "gsid": gsid, "sid": register(f"{s['shader'] or 'default'}/{s['texture']}"),
                          "g": (vb, vs, len(P), ib, is_, F.size)})
        parts_of[ref] = parts
    # the light of each placement (xrMU_Reference::calc_lighting): its vertices lit in the level as the model's are
    # (6 samples, ambient, x 0.5), then per channel the regression on the model's own factor -> c_scale, c_bias
    # (the game lights a vertex with factor x c_scale + c_bias). Some of the vertices stand for all of them.
    MU_SAMPLES = 48
    samp_of = {}
    for ref, parts in parts_of.items():
        if not parts:
            continue
        P_ = np.concatenate([p["P"] for p in parts])
        N_ = np.concatenate([p["N"] for p in parts])
        f_ = np.concatenate([p["f"] for p in parts])
        a_ = np.concatenate([p["amb"] for p in parts])
        t_ = np.concatenate([p["trans"] for p in parts])
        g_ = np.unique(np.round(P_ * 1000).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
        k_ = np.random.default_rng(len(P_)).choice(len(P_), min(MU_SAMPLES, len(P_)), replace=False)
        if (t_[k_] > 0).any():                 # the other side of each sampled leaf vertex too (translucency)
            k_ = np.nonzero(np.isin(g_, g_[k_]))[0]
            if len(k_) > 4 * MU_SAMPLES:
                k_ = k_[:4 * MU_SAMPLES]
        samp_of[ref] = (P_[k_], N_[k_], f_[k_], a_[k_], t_[k_], g_[k_])
    sP, sN, sA, sT, sG, owner = [], [], [], [], [], []
    for k, ob in enumerate(mu_refs):
        if ob["ref"] not in samp_of:
            continue
        M = np.asarray(ob["matrix"], np.float64)
        Ps, Ns, _f, As, Ts, Gs = samp_of[ob["ref"]]
        Rn_ = np.linalg.inv(M[:3, :3]).T
        sP.append(Ps @ M[:3, :3] + M[3, :3])
        nw = Ns @ Rn_
        sN.append(nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9))
        sA.append(As)
        sT.append(Ts)
        sG.append(Gs)
        owner.append(np.full(len(Ps), k))
    mu_cs, mu_cb = {}, {}
    if sP:
        sP, sN, sA, owner = np.concatenate(sP), np.concatenate(sN), np.concatenate(sA), np.concatenate(owner)
        sT, sG = np.concatenate(sT), np.concatenate(sG)
        Y5 = xl.mu_light(mesh, sP, sN, LS, sA, rng=np.random.default_rng(7))        # r g b sun hemi
        if (sT > 0).any():                                  # per placement: a leaf's sides share their light
            Y5 = xl.translucency(Y5, owner.astype(np.int64) * (1 << 32) + sG, sT)
        if carry is not None:
            ca = carry.at(sP, sN)
            if carry_far is not None:
                miss = ~ca.any(1)
                if miss.any():
                    ca[miss] = carry_far.at(sP[miss], sN[miss])
            Y5[:, :3] += ca[:, :3]
            Y5[:, 4] += 0.5 * ca[:, 3]
        Y = np.clip(np.stack([Y5[:, 0], Y5[:, 1], Y5[:, 2], Y5[:, 4], Y5[:, 3]], 1), 0, 1)   # r g b hemi sun
        order = np.argsort(owner, kind="stable")
        bounds = np.searchsorted(owner[order], np.arange(len(mu_refs) + 1))
        for k, ob in enumerate(mu_refs):
            sel = order[bounds[k]:bounds[k + 1]]
            if not len(sel):
                continue
            f = samp_of[ob["ref"]][2][:len(sel)]
            cs_, cb_ = xl.mu_fit(f, Y[sel])
            mu_cs[k], mu_cb[k] = cs_.astype(np.float32), cb_.astype(np.float32)
    # LODs (the far pictures of trees and props): an unmoved placement keeps the compiled level's; a moved or new
    # one of a model that had one gets it carried over from a placement of the same model
    lods = old_lods(old_chunk(3) or b"")
    lod_of, ref_src = {}, {}
    for k, ob in enumerate(mu_refs):
        hit = lods.get(_mkey(ob["matrix"]))
        if hit is not None:
            lod_of[k] = (hit[0], hit[1])
            ref_src.setdefault(ob["ref"], hit)
    for k, ob in enumerate(mu_refs):
        if k not in lod_of and ob["ref"] in ref_src:
            sid_, ld_, M_ = ref_src[ob["ref"]]
            moved_ = lod_moved(ld_, M_, np.asarray(ob["matrix"], np.float64))
            if moved_ is not None:
                lod_of[k] = (sid_, moved_)
    report_lods = [0, 0]
    for k, ob in enumerate(mu_refs):
        M = np.asarray(ob["matrix"], np.float64)
        parts = parts_of.get(ob["ref"]) or []
        if not parts:
            continue
        cs = mu_cs.get(k, np.zeros(5, np.float32))
        cb = mu_cb.get(k, np.array([0, 0, 0, 0.5, 0.25], np.float32))
        sec = sec_of_ref.get(id(ob), 0)
        sec = sec if 0 <= sec < n_sectors else 0
        mine, pts_ = [], []
        for p in parts:
            head, lo, hi = _header(MT_TREE_ST, p["sid"], p["P"] @ M[:3, :3] + M[3, :3])
            td = M.astype("<f4").tobytes() + cs.astype("<f4").tobytes() + cb.astype("<f4").tobytes()
            visuals.append(_chunk(O_GCONTAINER, struct.pack("<6I", *p["g"])) + _chunk(O_TREEDEF2, td) + head)
            mine.append(len(visuals) - 1)
            pts_ += [lo, hi]
        if k in lod_of:                      # the placement's parts under its LOD
            sid_, ld_ = lod_of[k]
            fp = np.frombuffer(ld_, "<f4").reshape(-1, 7)[:, :3]
            head, lo, hi = _header(MT_LOD, sid_, np.vstack([np.asarray(pts_), fp]))
            visuals.append(head + _chunk(O_CHILDREN_L, struct.pack(f"<I{len(mine)}I", len(mine), *mine))
                           + _chunk(O_LODDEF2, ld_))
            mine, pts_ = [len(visuals) - 1], [lo, hi]
            report_lods[0 if lods.get(_mkey(M)) is not None else 1] += 1
        children[sec] += mine
        sec_pts[sec] += pts_
    # sector roots
    roots = {}
    for s in range(n_sectors):
        head, _lo, _hi = _header(MT_HIERRARHY, 0, np.array(sec_pts[s]) if sec_pts[s] else np.zeros((1, 3)))
        kids = children[s]
        roots[s] = len(visuals)
        visuals.append(head + _chunk(O_CHILDREN_L, struct.pack("<I", len(kids)) + struct.pack(f"<{len(kids)}I", *kids)))
    # ---- the files
    step(7, 7, "files")
    old_secs = chunk_list(old_chunk(8)) if old_chunk(8) else []
    sect_payload = []
    for s in range(n_sectors):
        portals = b""
        if portals4 is not None:                  # the scene's portals
            portals = struct.pack(f"<{len(sector_portals[s])}H", *sector_portals[s])
        elif s < len(old_secs):
            sub = {c: (o, sz) for c, o, sz in _chunks(old_secs[s], 0, len(old_secs[s]))}
            if 1 in sub:
                portals = old_secs[s][sub[1][0]:sub[1][0] + sub[1][1]]
        sect_payload.append(_chunk(s, _chunk(2, struct.pack("<I", roots[s])) + _chunk(1, portals)))
    # lights and glows: the compiled level's records, as the scene has them now (moved, deleted)
    from . import decompile_parts as dp
    part_dir = level_rel[:-len(".level")] + "/"

    def part(name):
        d = read_raw(part_dir + name)
        return d.decode("cp1251", "replace") if d else ""
    lights6 = dp.lights_chunk(old_chunk(6) or b"", part("light.part"))
    if not any(struct.unpack_from("<I", lights6, q + 4)[0] == 3 for q in range(0, len(lights6) - 107, 108)):
        # R2 stops at load without a sun ("Where is sun?", CLight_DB::Load): a level with no old one (Metro) gets
        # a directional record under the $sun controller - the weather sets its colour and direction in the game
        sun = bytearray(108)
        struct.pack_into("<II4f", sun, 0, 1, 3, 1.0, 1.0, 1.0, 1.0)      # as SoC escape's sun: controller 1
        d = np.array([0.8403, -0.4226, 0.3395]) if sun_dir is None else np.asarray(sun_dir, np.float64)
        struct.pack_into("<3f", sun, 68, *(d / np.linalg.norm(d)))
        struct.pack_into("<f", sun, 80, 1000.0)
        lights6 = bytes(sun) + lights6
    glows7 = dp.glows_chunk(old_chunk(7) or b"", part("glow.part"))
    vis = b"".join(_chunk(k, p) for k, p in enumerate(visuals))
    sh = struct.pack("<I", len(shaders)) + b"".join(x.encode("cp1251", "replace") + b"\0" for x in shaders)
    level = (_chunk(1, old_chunk(1) or struct.pack("<HH", 14, 0))
             + _chunk(4, portals4 if portals4 is not None else (old_chunk(4) or b""))
             + _chunk(6, lights6) + _chunk(7, glows7) + _chunk(3, vis) + _chunk(2, sh)
             + _chunk(8, b"".join(sect_payload)))
    def geom_header(name):
        d = read_game(level_dir + name)
        top = {c: (o, sz) for c, o, sz in _chunks(d, 0, len(d))} if d else {}
        return d[top[1][0]:top[1][0] + top[1][1]] if 1 in top else (old_chunk(1) or None)
    files = {level_dir + "level": level, level_dir + "level.geom": bufs.geom(geom_header("level.geom")),
             level_dir + "level.geomx": xbufs.geom(geom_header("level.geomx") or geom_header("level.geom")),
             level_dir + "level.cform": cform}
    files.update(lm_files)
    report = {"static_tris": int(rend.sum()), "visuals": len(visuals), "vertices": int(nv), "props": len(mu_refs),
              "models": len(mu_models), "collision_faces": int(good.sum()), "sectors": n_sectors, "missing": missing,
              "shaders": len(shaders), "lightmaps": lm_report, "lmap_visuals": sum(1 for b in batches if "page" in b),
              "implicit_visuals": sum(1 for b in batches if "lm" in b), "lods_kept": report_lods[0],
              "lods_moved": report_lods[1], "lamps": len(lamps)}
    step(7, 7, "done")
    timing["total"] = round(_time.perf_counter() - _ph[2], 1)
    report["timing"] = timing
    report["quality"] = {"lm_jitter": jitter, "hemi_quality": _bp("hemi_quality", HEMI_QUALITY, int),
                         "sun_quality": _bp("sun_quality", SUN_QUALITY, int), "xrlc": xrlc_game,
                         "rays": _rays_kind(mesh),
                         "threads": os.cpu_count()}
    return files, report


def old_shader_form(shaders):
    """How the old level names its lightmaps in shaders: "two" (lmap#N_1,lmap#N_2) or "one" (lmap#N)."""
    import re
    for x in shaders:
        if re.search(r",lmap#\d+_1,", x):
            return "two"
        if re.search(r",lmap#\d+$", x):
            return "one"
    return "two"


def _lightmaps(batches, lm_idx, surfs, ppm, mesh, LS, form, level_dir, progress=None, jitter=4, carry=None,
               max_pages=0):
    """Charts, groups, pages and baking for the lightmapped batches; they are replaced in place by their groups (each
    with "page" and "UV2"). -> ({file: bytes}, report)"""
    from . import lightmap as lm
    # charts of every batch, projected once
    work = []
    for i in lm_idx:
        b = batches[i]
        F = b["F"]
        cid = lm.charts(b["P"], F)
        C = b["P"][F]
        order = np.argsort(cid, kind="stable")
        bounds = np.searchsorted(cid[order], np.arange(cid.max() + 2))
        ch = [order[bounds[k]:bounds[k + 1]] for k in range(cid.max() + 1)]
        ch = [f for f in ch if len(f)]
        parts = []
        for f in ch:                         # snaking or hollow charts cut into compact pieces
            parts += lm.compact(f, lm.project(C[f]))
        work.append((i, [f for f, _xy in parts], [xy for _f, xy in parts], surfs[b["surf"]]["density"]))
    # the density: the level's, lowered as a whole until the charts' boxes fill at most MAX_PAGES pages
    # (charts smaller than TINY texels at that density are lit per vertex, as xrLC does with small deflectors)
    exts = [[xy.reshape(-1, 2).max(0) - xy.reshape(-1, 2).min(0) for xy in xys] for _i, _ch, xys, _d in work]
    # ([build_params] lm_max_pages: more pages for a big level brought from another engine)
    target = (max_pages if max_pages > 0 else lm.MAX_PAGES) * lm.PAGE * lm.PAGE * 0.85
    scale = 1.0
    for _ in range(8):
        tot = 0.0
        for (_i, ch, xys, dens), ex in zip(work, exts):
            d = ppm * dens * scale
            for e in ex:
                if e.max() * d >= TINY:
                    tot += (np.ceil(min(e[0] * d, lm.MAX_SIDE)) + 2 * lm.BORDER) * \
                        (np.ceil(min(e[1] * d, lm.MAX_SIDE)) + 2 * lm.BORDER)
        if tot <= target:
            break
        scale *= max(0.3, (target / tot) ** 0.5 * 0.97)
    groups, ppms, owners = [], [], []
    vertex_lit = {}
    for (i, ch, xys, dens), ex in zip(work, exts):
        b = batches[i]
        C = b["P"][b["F"]]
        d = ppm * dens * scale
        small = [k for k, e in enumerate(ex) if e.max() * d < TINY]
        if small:
            vertex_lit[i] = np.concatenate([ch[k] for k in small])
            keep = [k for k in range(len(ch)) if e_big(ex[k], d)]
            ch, xys = [ch[k] for k in keep], [xys[k] for k in keep]
        if not ch:
            continue
        rr = [lm.rect_of(C[f], d, xy) for f, xy in zip(ch, xys)]
        cur, meas, cur_t = [], [], 0.0
        for k in sorted(range(len(ch)), key=lambda k: -rr[k][0][0] * rr[k][0][1]):
            t = rr[k][0][0] * rr[k][0][1]
            if cur and cur_t + t > GROUP_TEXELS:
                groups.append(meas)
                ppms.append(d)
                owners.append((i, cur))
                cur, meas, cur_t = [], [], 0.0
            cur.append(ch[k])
            meas.append(rr[k])
            cur_t += t
        if cur:
            groups.append(meas)
            ppms.append(d)
            owners.append((i, cur))
    import os as _os
    if _os.environ.get("SUU_TIMING"):
        st = {}
        for g, d in zip(groups, ppms):
            for (w, h), xy in g:
                e1, e2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
                ta = float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)
                b = "tiny<6" if max(w, h) < 6 else "small<16" if max(w, h) < 16 else "mid<64" if max(w, h) < 64 else "big"
                x = st.setdefault(b, [0, 0, 0.0])
                x[0] += 1
                x[1] += w * h
                x[2] += ta
        for b, (n, box, ta) in st.items():
            print(f"charts {b}: {n}, boxes {box / 1048576:.2f} pages, triangles {ta / 1048576:.2f} pages", flush=True)
    atlas, placed = lm.layout(groups, ppms)
    # the batches again, one per group, with lightmap uv per corner (vertices welded again with it)
    new = {}
    items = []
    for (i, faces_list), res in zip(owners, placed):
        b = batches[i]
        faces = np.concatenate(faces_list)
        tx = np.concatenate([r[2] for r in res])
        page = res[0][0]
        Fc = b["F"][faces]
        p = b["P"][Fc].reshape(-1, 3)
        n = b["N"][Fc].reshape(-1, 3)
        uv = b["UV"][Fc].reshape(-1, 2)
        uv2 = (tx / lm.PAGE).reshape(-1, 2)
        rows = np.concatenate([np.round(p * 1e4), np.round(n * 1e3), np.round(uv * 1e5), np.round(uv2 * 1e6)],
                              1).astype(np.int64)
        _u, fv, inv = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        nb = dict(b)
        nb.update({"P": p[fv], "N": n[fv], "UV": uv[fv], "UV2": uv2[fv], "F": inv.reshape(-1, 3), "page": page})
        new.setdefault(i, []).append(nb)
        items.append((page, tx, p.reshape(-1, 3, 3), n.reshape(-1, 3, 3)))
    for i, faces in vertex_lit.items():          # the small charts' faces: a vertex-lit visual of their own
        b = batches[i]
        Fc = b["F"][faces]
        used, inv = np.unique(Fc, return_inverse=True)
        nb = dict(b)
        nb.update({"P": b["P"][used], "N": b["N"][used], "UV": b["UV"][used], "F": inv.reshape(-1, 3), "vertex_lit": True})
        new.setdefault(i, []).append(nb)
    out = []
    for i, b in enumerate(batches):
        out.extend(new.get(i, [b]))
    batches[:] = out

    from . import xrlc_light as xl

    def light(P, N, prog):                    # L_Direct: LightPoint x 0.5
        rgb_, sun_, hemi_ = xl.light_point(mesh, P, N, LS, progress=prog)
        rgb_ *= 0.5
        if carry is not None:
            ca = carry.at(P, N)
            rgb_ += ca[:, :3]
            hemi_ = hemi_ + ca[:, 3]
        return hemi_ * 0.5, sun_ * 0.5, rgb_

    def prog(pg, n, f):
        if progress:
            progress((pg + f) / max(1, n))
    pages = lm.bake(atlas, items, light, prog, jitter=jitter)
    files = {}
    for pg, (one, two) in pages.items():
        base = level_dir + f"lmap#{pg + 1}"
        if form == "two":
            files[base + "_1.dds"] = lm.dds_bgra(one)
            files[base + "_2.dds"] = lm.dds_bgra(two)
        else:
            files[base + ".dds"] = lm.dds_bgra(one)
            files[base + "_2.dds"] = lm.dds_bgra(two)
    return files, {"pages": len(pages), "charts": int(sum(len(g) for g in groups)), "groups": len(groups),
                   "vertex_lit_faces": int(sum(len(f) for f in vertex_lit.values())),
                   "scale": round(float(scale), 3), "ppm": round(float(ppm * scale), 2)}


def _implicit_maps(batches, surfs, mesh, LS, carry, read_game, level_dir, size):
    """xrLC's ImplicitLighting for the surfaces [build_params] implicit names: per texture, its faces lit at the
    texels of a size x size map over their uv -> {level file: DDS}: <texture>_lm.dds (lamps rgb + sun) and
    <texture>.dds (its colour with the hemi in the alpha); the game finds both in the level's folder first."""
    from . import dds as dds_mod, dxt, lightmap as lm, xrlc_light as xl
    by_tex = {}
    for b in batches:
        s = surfs[b["surf"]]
        if s.get("bake_implicit"):
            by_tex.setdefault(s["texture"], []).append(b)

    def light(P, N, prog):
        rgb_, sun_, hemi_ = xl.light_point(mesh, P, N, LS, progress=prog)
        rgb_ *= 0.5
        if carry is not None:
            ca = carry.at(P, N)
            rgb_ += ca[:, :3]
            hemi_ = hemi_ + ca[:, 3]
        return hemi_ * 0.5, sun_ * 0.5, rgb_
    files = {}
    for tex, bs in by_tex.items():
        uv = np.concatenate([np.asarray(b["UV"], np.float64)[b["F"]] for b in bs])
        C = np.concatenate([np.asarray(b["P"], np.float64)[b["F"]] for b in bs])
        Nc = np.concatenate([np.asarray(b["N"], np.float64)[b["F"]] for b in bs])
        lmap, hemi = lm.bake_implicit(size, uv, C, Nc, light)
        t = tex.replace("\\", "/")
        files[level_dir + t + "_lm.dds"] = lm.dds_bgra(lmap)
        base = None
        d = read_game("textures/" + t + ".dds")
        if d:
            try:
                w, h, px, _i = dds_mod.decode(d)
                img = np.frombuffer(px, np.uint8).reshape(h, w, 4)
                yi = np.minimum(h - 1, (np.arange(size) * h) // size)
                xi = np.minimum(w - 1, (np.arange(size) * w) // size)
                base = np.ascontiguousarray(img[yi][:, xi])
            except (ValueError, IndexError):
                base = None
        if base is None:
            base = np.full((size, size, 4), 128, np.uint8)
        base[..., 3] = hemi
        files[level_dir + t + ".dds"] = dxt.dds_dxt5(base)
    return files


def e_big(e, d):
    return e.max() * d >= TINY
