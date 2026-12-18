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
SKY = 32                                        # hemisphere directions traced per point ([build_params] sky_dirs)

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


def _sky_dirs(n=SKY):
    i = np.arange(n) + 0.5
    y = i / n
    r = np.sqrt(1 - y * y)
    a = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(a), y, r * np.sin(a)], 1)


LAMP_SCALE = 1.1
# vertex light against the original's (SoC escape: least squares over its vertex colours at the same places).
# (constant, x front[, x back]): front / back = light_points with the normal / turned round
VX_HEMI = (0.024, 0.876)                  # static vertex-lit faces
VX_SUN = (0.01, 0.957)
MU_HEMI = (0.19, 0.9)                     # props (MU models): the constant only as far as the place is open
MU_SUN = (0.11, 0.415)                    # (a prop in a bunker gets none: it would glow next to the walls)
TREE_HEMI = (0.31, 0.72, 0.24)            # trees and bushes (flora): light comes through the leaves
TREE_SUN = (0.20, 0.32, 0.22)
SUN_SPREAD = 0.012                                # radians: the sun as a disc, its shadows soft at the edges
SUN_RAYS = 4
SUN_LEVEL = 0.5                                   # a fully sunlit point (xrLC writes 127 for it, no cosine)


def _sun_dirs(L, n=SUN_RAYS, spread=SUN_SPREAD):
    """n directions within spread of L (the first one L itself)."""
    a = np.cross(L, [0.0, 1.0, 0.0] if abs(L[1]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(L, a)
    out = [L]
    for k in range(1, n):
        t = 2 * np.pi * k / max(1, n - 1)
        d = L + spread * (np.cos(t) * a + np.sin(t) * b)
        out.append(d / np.linalg.norm(d))
    return np.array(out)


def light_points(mesh, P, N, sun_dir, progress=None, reach=1000.0, chunk=200_000, sky_dirs=None, lift=0.02):
    """Hemisphere and sun as xrLC bakes them, seen from each point -> (sky, sun) in 0..1.

    sky: the share of the sky's directions (SKY, spread evenly over the upper hemisphere) that are in front of the
    surface and not blocked - no cosine: an open floor is 1, an open wall 1/2 (fitted against SoC escape's original
    lightmaps: correlation 0.94 against 0.86 for a cosine-weighted share).
    sun: SUN_LEVEL x the share of SUN_RAYS rays over the sun's disc that are not blocked, for a surface facing it -
    also with no cosine (the original's sunlit texels are 127 whatever their angle; the game applies the angle)."""
    from .raycast import ANY
    D = _sky_dirs(sky_dirs or SKY)
    sky = np.zeros(len(P))
    sun = np.zeros(len(P))
    L = -np.asarray(sun_dir if sun_dir is not None else (0.4, -0.8, 0.4), np.float64)
    L /= np.linalg.norm(L)
    SD = _sun_dirs(L)
    for s in range(0, len(P), chunk):
        if progress:
            progress(s / max(1, len(P)))
        p = P[s:s + chunk].astype(np.float64)
        n = N[s:s + chunk].astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        o = p + n * lift
        cos = n @ D.T                                     # (k, SKY)
        idx = np.nonzero(cos > 0)
        t, _ = mesh.cast(o[idx[0]], D[idx[1]] * reach, 1.0, ANY)
        free = np.zeros(cos.shape)
        free[idx] = (t < 0)
        sky[s:s + chunk] = free.sum(1) / len(D)
        lit = np.nonzero((n @ L) > 0)[0]
        if len(lit):
            v = np.zeros(len(p))
            for d in SD:
                t, _ = mesh.cast(o[lit], np.repeat(d[None] * reach, len(lit), 0), 1.0, ANY)
                v[lit] += (t < 0)
            sun[s:s + chunk] = SUN_LEVEL * v / len(SD)
    return sky, sun


def scene_lamps(part_text, scale=LAMP_SCALE):
    """light.part -> the lamps that light the static geometry: point and spot lights with "static" in their
    light_flags (bit 1) or, for the decompiled ones, the run-time lamps (bit 2), as xrLC takes them (Build_Load):
    colour split into energy and hue, range x 1.1, falloff so the light ends at the range. scale: the run-time
    record's colour against the light the original baked (SoC escape, against its lightmaps and vertex colours in
    the bunker, the static-only lamps apart: 1.1; the .level's [build_params] lamp_scale sets it). A lamp the level held twice (an older decompile made two
    objects of it) is baked once. -> [dict]"""
    out = []
    if not part_text:
        return out
    vec = lambda v: np.array([float(x) for x in v.split(",")], np.float64)  # noqa: E731
    seen = set()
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
            continue
        seen.add(key)
        out.append({"pos": vec(o["position"]), "color": col, "range": rng, "a": (a0, a1, a2),
                    "falloff": 1.0 / (rng * den) if den > 0 else 0.0})
    return out


def lamps_of_records(ch6, scale=LAMP_SCALE):
    """The run-time lamps of a compiled level (chunk 6; each lamp once) as scene_lamps gives them. -> [dict]"""
    out, seen = [], set()
    for q in range(0, len(ch6 or b"") - 107, 108):
        typ = struct.unpack_from("<I", ch6, q + 4)[0]
        if typ == 3:
            continue
        col = np.array(struct.unpack_from("<3f", ch6, q + 8), np.float64) * scale
        pos = np.array(struct.unpack_from("<3f", ch6, q + 56), np.float64)
        rng, _f, a0, a1, a2 = struct.unpack_from("<5f", ch6, q + 80)
        key = (typ, tuple(np.round(pos, 3)), round(rng, 3))
        if key in seen or rng <= 0 or col.max() <= 0:
            continue
        seen.add(key)
        rng *= 1.1
        den = a0 + a1 * rng + a2 * rng * rng
        out.append({"pos": pos, "color": col, "range": rng, "a": (a0, a1, a2),
                    "falloff": 1.0 / (rng * den) if den > 0 else 0.0})
    return out


def lamp_light(mesh, P, N, lamps, progress=None):
    """Static light of the lamps at each point (xrLC's LightPoint for a point light: cosine x energy x
    (1 / (a0 + a1 d + a2 d^2) - d x falloff), seen from the point). -> rgb (n, 3), not clipped"""
    from .raycast import ANY
    rgb = np.zeros((len(P), 3))
    if not lamps or not len(P):
        return rgb
    P = np.asarray(P, np.float64)
    N = np.asarray(N, np.float64)
    for li, L in enumerate(lamps):
        if progress:
            progress(li / len(lamps))
        d = L["pos"] - P
        sq = (d * d).sum(1)
        near = np.nonzero(sq < L["range"] ** 2)[0]
        if not len(near):
            continue
        R = np.sqrt(sq[near])
        Ld = d[near] / np.maximum(R, 1e-6)[:, None]
        cos = (Ld * N[near]).sum(1)
        ok = cos > 0
        near, R, Ld, cos = near[ok], R[ok], Ld[ok], cos[ok]
        if not len(near):
            continue
        a0, a1, a2 = L["a"]
        att = cos * (1.0 / np.maximum(a0 + a1 * R + a2 * R * R, 1e-6) - R * L["falloff"])
        ok = att > 1e-4
        near, R, Ld, att = near[ok], R[ok], Ld[ok], att[ok]
        if not len(near):
            continue
        o = P[near] + N[near] * 0.02
        seg = L["pos"] - o
        # up to the lamp but not into its own housing (the last 15 cm)
        tmax = np.clip(1.0 - 0.15 / np.maximum(R, 0.16), 0.0, 1.0)
        t, _ = mesh.cast(o, seg, tmax, ANY)
        vis = t < 0
        rgb[near[vis]] += att[vis, None] * L["color"][None, :]
    return rgb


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

    def step(i, n, what, frac=0.0):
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
               float(x.get("density", 1.0) or 1.0), s.get("xrlc", "").lower() in ("", "default"))
        if key not in surf_key:
            surf_key[key] = len(surfs)
            eng = (key[0] or "default").lower()
            imp = eng not in LMAP_ENGINES and implicit(key[1])
            surfs.append({"shader": key[0], "texture": key[1], "gamemtl": key[2], "collision": key[3], "rendering": key[4],
                          "lmap": lightmaps and eng in LMAP_ENGINES and not x.get("vertex", False),
                          "implicit": imp, "shadow": key[5],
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
    mats = np.array([mtl.get(surfs[s]["gamemtl"].lower(), 0) for s in np.concatenate(cS)], np.uint32)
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
    part_dir_ = level_rel[:-len(".level")] + "/"
    _lp = read_raw(part_dir_ + "light.part")
    try:
        lamp_scale = float(lvl_opts.get("build_params", {}).get("lamp_scale", LAMP_SCALE))
    except ValueError:
        lamp_scale = LAMP_SCALE
    lamps = scene_lamps(_lp.decode("cp1251", "replace") if _lp else "", lamp_scale)
    # ---- static light of lamps the level no longer has (static-only ones), carried from the original
    carry = None
    if base_read is not None:
        from . import static_carry
        pts = static_carry.original_points(base_read, level_dir)
        b6 = None
        blv = base_read(level_dir + "level")
        if pts is not None and blv:
            btop = {c: (o, s_) for c, o, s_ in _chunks(blv, 0, len(blv))}
            b6 = blv[btop[6][0]:btop[6][0] + btop[6][1]] if 6 in btop else b""
            res = pts[2] - lamp_light(mesh, pts[0], pts[1], lamps_of_records(b6, lamp_scale))
            keep = res.max(1) >= static_carry.MIN_RGB
            carry = static_carry.Carry(pts[0][keep], pts[1][keep], np.clip(res[keep], 0, 1))
    sun_dir = None
    lt = old_chunk(6)
    if lt:
        for qq in range(0, len(lt) - 107, 108):
            if struct.unpack_from("<I", lt, qq + 4)[0] == 3:
                sun_dir = np.array(struct.unpack_from("<3f", lt, qq + 68), np.float64)
                break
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
        lm_files, lm_report = _lightmaps(batches, lm_idx, surfs, ppm, mesh, sun_dir, old_shader_form(shaders),
                                         level_dir, lambda f: step(4, 7, "lightmaps", f), lamps, carry)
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
    # ---- light per vertex
    step(4, 7, "light")
    P_all, N_all = np.concatenate(allP), np.concatenate(allN)
    try:
        sky_n = int(lvl_opts.get("build_params", {}).get("sky_dirs", SKY))
    except ValueError:
        sky_n = SKY
    sky, sun = light_points(mesh, P_all, N_all, sun_dir, lambda f: step(4, 7, "light", f), sky_dirs=sky_n)
    lamp_rgb = lamp_light(mesh, P_all, N_all, lamps)
    if carry is not None:
        lamp_rgb += carry.at(P_all, N_all)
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
        if "UV2" in b:
            hemi = np.clip(sky[a:z] * 255, 0, 255).astype(np.uint8)
            sn = np.clip(sun[a:z] * 255, 0, 255).astype(np.uint8)
        else:                                            # lit per vertex: as the original's vertex colours
            hemi = np.clip((VX_HEMI[0] + VX_HEMI[1] * sky[a:z]) * 255, 0, 255).astype(np.uint8)
            sn = np.clip((VX_SUN[0] + VX_SUN[1] * sun[a:z]) * 255, 0, 255).astype(np.uint8)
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
                    rec = np.zeros((len(P), 32), np.uint8)
                    rec[:, 0:12] = P.astype("<f4").view(np.uint8).reshape(-1, 12)
                    if self_mesh is not None:
                        fac, _sun = light_points(self_mesh, P, N, sun_dir, reach=200.0, sky_dirs=16)
                    else:
                        fac = np.ones(len(P))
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
                    parts.append({"P": P, "N": N, "f": fac, "gsid": gsid, "sid": register(f"{s['shader'] or 'default'}/{s['texture']}"),
                                  "g": (vb, vs, len(P), ib, is_, F.size)})
        parts_of[ref] = parts
    # the light of each placement (xrMU_Reference::calc_lighting): hemisphere, sun and lamps at some of its vertices
    # in the level, then per channel the line through them against the vertex factor -> c_scale, c_bias (the game
    # lights a vertex with factor x c_scale + c_bias)
    MU_SAMPLES = 48
    samp_of = {}
    for ref, parts in parts_of.items():
        if not parts:
            continue
        P_ = np.concatenate([p["P"] for p in parts])
        N_ = np.concatenate([p["N"] for p in parts])
        f_ = np.concatenate([p["f"] for p in parts])
        k_ = np.random.default_rng(len(P_)).choice(len(P_), min(MU_SAMPLES, len(P_)), replace=False)
        samp_of[ref] = (P_[k_], N_[k_], f_[k_])
    sP, sN, owner = [], [], []
    for k, ob in enumerate(mu_refs):
        if ob["ref"] not in samp_of:
            continue
        M = np.asarray(ob["matrix"], np.float64)
        Ps, Ns, _f = samp_of[ob["ref"]]
        Rn_ = np.linalg.inv(M[:3, :3]).T
        sP.append(Ps @ M[:3, :3] + M[3, :3])
        nw = Ns @ Rn_
        sN.append(nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9))
        owner.append(np.full(len(Ps), k))
    mu_cs, mu_cb = {}, {}
    if sP:
        sP, sN, owner = np.concatenate(sP), np.concatenate(sN), np.concatenate(owner)
        sky_s, sun_s = light_points(mesh, sP, sN, sun_dir, sky_dirs=sky_n)
        flora = np.array([any((surfs[p_["gsid"]]["shader"] or "").lower().startswith("flora")
                              for p_ in parts_of.get(mu_refs[k]["ref"], [])) for k in range(len(mu_refs))]
                         if mu_refs else [], bool)
        tree_pt = flora[owner]
        sky_b, sun_b = np.zeros(len(sP)), np.zeros(len(sP))
        if tree_pt.any():
            sky_b[tree_pt], sun_b[tree_pt] = light_points(mesh, sP[tree_pt], -sN[tree_pt], sun_dir, sky_dirs=sky_n)
        cnt = np.maximum(np.bincount(owner, minlength=len(mu_refs)), 1)
        open_k = np.clip(np.bincount(owner, sky_s, minlength=len(mu_refs)) / cnt / 0.1, 0.0, 1.0)[owner]
        hemi_s = np.where(tree_pt, (TREE_HEMI[0] * open_k) + TREE_HEMI[1] * sky_s + TREE_HEMI[2] * sky_b,
                          MU_HEMI[0] * open_k + MU_HEMI[1] * sky_s)
        sunv_s = np.where(tree_pt, (TREE_SUN[0] * open_k) + TREE_SUN[1] * sun_s + TREE_SUN[2] * sun_b,
                          MU_SUN[0] * open_k + MU_SUN[1] * sun_s)
        rgb_s = lamp_light(mesh, sP, sN, lamps)
        if carry is not None:
            rgb_s += carry.at(sP, sN)
        rgb_s = np.clip(rgb_s, 0, 1)
        Y = np.concatenate([rgb_s, np.clip(hemi_s, 0, 1)[:, None], np.clip(sunv_s, 0, 1)[:, None]], 1)
        order = np.argsort(owner, kind="stable")
        bounds = np.searchsorted(owner[order], np.arange(len(mu_refs) + 1))
        for k, ob in enumerate(mu_refs):
            sel = order[bounds[k]:bounds[k + 1]]
            if not len(sel):
                continue
            f = samp_of[ob["ref"]][2][:len(sel)]
            y = Y[sel]
            if f.std() < 0.02:
                cs_, cb_ = np.zeros(5), y.mean(0)
            else:
                fm, ym = f.mean(), y.mean(0)
                cs_ = ((f - fm)[:, None] * (y - ym)).sum(0) / ((f - fm) ** 2).sum()
                cs_ = np.maximum(cs_, 0.0)                 # more of the sky never makes a vertex darker
                cb_ = ym - cs_ * fm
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


def _lightmaps(batches, lm_idx, surfs, ppm, mesh, sun_dir, form, level_dir, progress=None, lamps=(), carry=None):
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
    target = lm.MAX_PAGES * lm.PAGE * lm.PAGE * 0.85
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

    def light(P, N, prog):
        sky_, sun_ = light_points(mesh, P, N, sun_dir, prog)
        rgb_ = lamp_light(mesh, P, N, lamps)
        if carry is not None:
            rgb_ += carry.at(P, N)
        return sky_, sun_, rgb_

    def prog(pg, n, f):
        if progress:
            progress((pg + f) / max(1, n))
    pages = lm.bake(atlas, items, light, prog)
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


def e_big(e, d):
    return e.max() * d >= TINY
