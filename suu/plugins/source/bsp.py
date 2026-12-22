"""Source 1 maps (VBSP v19-21: HL2, CS:S, CS:GO): brush faces and displacements by material, the 3D sky area,
entities, static props (game lump sprp), world lights (the lights vrad baked; the compile drops unnamed light
entities, so these are the only record of them), the pakfile. Coordinates stay the game's (Z up, inches); see
game.py for X-Ray's. After gmvjs packages/source1 bsp.ts."""
import io
import lzma
import math
import re
import struct
import zipfile

import numpy as np

SURF_SKY2D, SURF_SKY, SURF_TRIGGER, SURF_NODRAW, SURF_HINT, SURF_SKIP = 0x2, 0x4, 0x40, 0x80, 0x100, 0x200
SKIP_FLAGS = SURF_SKY | SURF_SKY2D | SURF_NODRAW | SURF_HINT | SURF_SKIP | SURF_TRIGGER
BRUSH_SKIP = re.compile(r"^(trigger_|func_areaportal|func_occluder|func_viscluster|env_|func_ladder|func_clip|"
                        r"func_precipitation|func_buyzone|func_bomb_target|func_hostage_rescue|func_nav_)")


class BSPError(ValueError):
    pass


def parse_entities(text):
    out = []
    for block in re.findall(r"\{([^{}]*)\}", text):
        e = {}
        for k, v in re.findall(r'"([^"]*)"\s+"([^"]*)"', block):
            e.setdefault(k.lower(), v)
        out.append(e)
    return out


def vec(s, n=3):
    try:
        v = [float(x) for x in (s or "").split()[:n]]
    except ValueError:
        return [0.0] * n
    return v + [0.0] * (n - len(v))


def angle_matrix(ang, org=(0, 0, 0), scale=1.0):
    """QAngle (pitch, yaw, roll degrees) + origin -> 4x4 row-vector matrix (rows: forward, left, up, origin)"""
    p, y, r = (math.radians(a) for a in ang)
    sp, cp, sy, cy, sr, cr = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    M = np.array([[cp * cy, cp * sy, -sp, 0],
                  [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp, 0],
                  [cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp, 0],
                  [org[0], org[1], org[2], 1]], np.float64)
    M[:3, :3] *= scale
    return M


class BSP:
    def __init__(self, data):
        self.u = u = bytes(data)
        if len(u) < 1036 or u[:4] != b"VBSP":
            raise BSPError("not a Source BSP (VBSP)")
        self.version = struct.unpack_from("<i", u, 4)[0]
        if not 19 <= self.version <= 21:
            raise BSPError(f"Source BSP v{self.version} (19-21 are read)")

    def lump(self, i):
        o = 8 + i * 16
        a, b, c = struct.unpack_from("<iii", self.u, o)
        if self.version == 21 and a < 0x100 and b >= 1036:       # L4D2's order: version, offset, length
            ofs, ln = b, c
        else:
            ofs, ln = a, b
        if ofs <= 0 or ln <= 0 or ofs + ln > len(self.u):
            return b""
        d = self.u[ofs:ofs + ln]
        if d[:4] == b"LZMA":
            d = _lzma(d)
        return d

    # ------------------------------------------------------------------ reading
    def read(self):
        u, v = self.u, self.version
        F = lambda b, o: struct.unpack_from("<f", b, o)[0]  # noqa: E731
        ents_text = self.lump(0).split(b"\0", 1)[0].decode("latin1", "replace")
        self.entities = parse_entities(ents_text)
        planes = np.frombuffer(self.lump(1), "<f4").reshape(-1, 5)       # normal, dist, type (int)
        texdata = self.lump(2)
        verts = np.frombuffer(self.lump(3), "<f4").reshape(-1, 3)
        texinfo = self.lump(6)
        faces_b = self.lump(7)
        edges = np.frombuffer(self.lump(12), "<u2").reshape(-1, 2)
        surfedges = np.frombuffer(self.lump(13), "<i4")
        models = self.lump(14)
        dispinfo = self.lump(26)
        dispverts = np.frombuffer(self.lump(33), "<f4").reshape(-1, 5)   # vector, dist, alpha
        tsd, tst = self.lump(43), np.frombuffer(self.lump(44), "<i4")
        self.names = []
        for t in range(len(texdata) // 32):
            sid = struct.unpack_from("<i", texdata, t * 32 + 12)[0]
            so = int(tst[sid]) if 0 <= sid < len(tst) else -1
            self.names.append(tsd[so:tsd.index(b"\0", so)].decode("latin1", "replace") if so >= 0 else "")
        self.tex_size = [struct.unpack_from("<ii", texdata, t * 32 + 16) for t in range(len(texdata) // 32)]
        nti = len(texinfo) // 72
        fsize = 56
        nf = len(faces_b) // fsize
        fa = np.frombuffer(faces_b[:nf * fsize], np.dtype([("plane", "<u2"), ("side", "u1"), ("onnode", "u1"),
                                                          ("first", "<i4"), ("num", "<i2"), ("texinfo", "<i2"),
                                                          ("disp", "<i2"), ("fog", "<i2"), ("styles", "4u1"),
                                                          ("light", "<i4"), ("area", "<f4"), ("lmmins", "<2i4"),
                                                          ("lmsize", "<2i4"), ("orig", "<i4"), ("nprims", "<u2"),
                                                          ("firstprim", "<u2"), ("smooth", "<u4")]))
        # ---- 3D sky: the leaf area of sky_camera
        sky_faces = self._sky_faces(planes)
        # ---- brush models: the world (0) and brush entities that are seen
        offsets = {0: (0.0, 0.0, 0.0)}
        for e in self.entities:
            m = re.match(r"^\*(\d+)$", e.get("model", ""))
            if m and not BRUSH_SKIP.match(e.get("classname", "")):
                offsets[int(m.group(1))] = tuple(vec(e.get("origin")))
        groups = {}                # texdata -> lists
        done = set()
        nmodels = len(models) // 48
        self.skipped = 0
        self.disp_count = 0
        for mi, off in offsets.items():
            if mi >= nmodels:
                continue
            first, num = struct.unpack_from("<ii", models, mi * 48 + 40)
            for fi in range(first, min(first + num, nf)):
                if fi in done:
                    continue
                done.add(fi)
                f = fa[fi]
                f_ti, f_num, f_first, f_disp = int(f["texinfo"]), int(f["num"]), int(f["first"]), int(f["disp"])
                if f_ti < 0 or f_ti >= nti or f_num < 3 or fi in sky_faces:
                    self.skipped += 1
                    continue
                to = f_ti * 72
                flags, td = struct.unpack_from("<ii", texinfo, to + 64)
                if flags & SKIP_FLAGS or not 0 <= td < len(self.names):
                    self.skipped += 1
                    continue
                tv = np.frombuffer(texinfo, "<f4", 8, to).reshape(2, 4)
                tw, th = self.tex_size[td]
                # the face's front: its plane's normal as stored. "side" tells which side of the BSP node the face lies
                # on, not its direction: the vertex loop (clockwise from the front) agrees with the plane normal on
                # either side (checked on cs_office: 9 000 faces, 4 against). Flipping by it turned ceilings and half
                # the walls inside out (invisible and walk-through in the game).
                pn = planes[int(f["plane"]), :3].astype(np.float64)
                se = surfedges[f_first:f_first + f_num]
                vi = np.where(se >= 0, edges[np.abs(se), 0], edges[np.abs(se), 1]).astype(np.int64)
                P = verts[vi].astype(np.float64)
                g = groups.setdefault(td, {"pos": [], "uv": [], "idx": [], "nor": [], "n": 0, "alpha": []})
                if f_disp >= 0 and len(dispinfo) >= (f_disp + 1) * 176 and len(P) == 4:
                    self._disp(g, P, pn, dispinfo, f_disp, dispverts, tv, tw, th, off)
                    self.disp_count += 1
                    continue
                P = P + off
                uv = np.stack([(P @ tv[0, :3] + tv[0, 3]) / (tw or 256), (P @ tv[1, :3] + tv[1, 3]) / (th or 256)], 1)
                k = len(P)
                tri = np.array([[0, j + 1, j] for j in range(1, k - 1)], np.int64)   # the faces are clockwise
                g["pos"].append(P)
                g["uv"].append(uv)
                g["nor"].append(np.tile(pn, (k, 1)))
                g["idx"].append(tri + g["n"])
                g["alpha"].append(np.zeros(k))
                g["n"] += k
        self.groups = {}
        for td, g in groups.items():
            if not g["n"]:
                continue
            self.groups[td] = {"pos": np.concatenate(g["pos"]), "uv": np.concatenate(g["uv"]),
                               "nor": np.concatenate(g["nor"]), "idx": np.concatenate(g["idx"]),
                               "alpha": np.concatenate(g["alpha"])}
        self.static_props = self._static_props()
        self.lights = self._worldlights()
        return self

    def _disp(self, g, corners, pn, dispinfo, d, dispverts, tv, tw, th, off):
        o = d * 176
        start = np.array(struct.unpack_from("<3f", dispinfo, o))
        dv_start, _tri, power = struct.unpack_from("<iii", dispinfo, o + 12)
        n = (1 << power) + 1
        s0 = int(np.argmin(np.linalg.norm(corners - start, axis=1)))
        c = corners[[(s0 + k) % 4 for k in range(4)]]
        ty, tx = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
        L = c[0] + (c[1] - c[0]) * ty[..., None]
        R = c[3] + (c[2] - c[3]) * ty[..., None]
        base = (L + (R - L) * tx[..., None]).reshape(-1, 3)
        dv = dispverts[dv_start:dv_start + n * n]
        if len(dv) < n * n:
            return
        P = base + dv[:, :3] * dv[:, 3:4] + off
        uvb = base + off
        uv = np.stack([(uvb @ tv[0, :3] + tv[0, 3]) / (tw or 256), (uvb @ tv[1, :3] + tv[1, 3]) / (th or 256)], 1)
        idx = []
        for y in range(n - 1):
            for x in range(n - 1):
                a, q, r, s = y * n + x, y * n + x + 1, (y + 1) * n + x, (y + 1) * n + x + 1
                idx += [[a, r, q], [q, r, s]] if (x + y) & 1 else [[a, r, s], [a, s, q]]
        idx = np.array(idx, np.int64)
        fn = np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]])
        if (fn @ pn).sum() > 0:                     # keep the brush faces' (clockwise) sense
            idx = idx[:, [0, 2, 1]]
        N = np.zeros_like(P)
        for k in range(3):
            np.add.at(N, idx[:, k], fn)
        N *= np.sign((N @ pn).sum() or 1.0)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        g["pos"].append(P)
        g["uv"].append(uv)
        g["nor"].append(N)
        g["idx"].append(idx + g["n"])
        g["alpha"].append(dv[:, 4] / 255.0)
        g["n"] += len(P)

    def _sky_faces(self, planes):
        cam = next((e for e in self.entities if e.get("classname") == "sky_camera"), None)
        if cam is None:
            return set()
        leafs, nodes, lf, models = self.lump(10), self.lump(5), self.lump(16), self.lump(14)
        lsize = 32 if self.version != 19 or len(leafs) % 56 else 56
        nl = len(leafs) // lsize

        def area(li):
            return struct.unpack_from("<h", leafs, li * lsize + 6)[0] & 0x1FF if 0 <= li < nl else -1

        def leaf_of(p):
            if not nodes or not models:
                return -1
            node = struct.unpack_from("<i", models, 36)[0]
            for _ in range(4096):
                if node < 0:
                    return -1 - node
                pl, a, b = struct.unpack_from("<iii", nodes, node * 32)
                nx, ny, nz, dist = planes[pl, :4]
                node = a if nx * p[0] + ny * p[1] + nz * p[2] - dist >= 0 else b
            return -1
        sky = area(leaf_of(vec(cam.get("origin"))))
        start = next((e for e in self.entities if e.get("classname", "").startswith("info_player_")), None)
        if sky < 0 or (start is not None and area(leaf_of(vec(start.get("origin")))) == sky):
            return set()
        out = set()
        for li in range(nl):
            if area(li) != sky:
                continue
            first, num = struct.unpack_from("<HH", leafs, li * lsize + 20)
            for k in range(num):
                if (first + k) * 2 + 2 <= len(lf):
                    out.add(struct.unpack_from("<H", lf, (first + k) * 2)[0])
        self.sky_area = sky
        return out

    def _static_props(self):
        g = self.lump(35)
        out = []
        if len(g) < 4:
            return out
        n = struct.unpack_from("<i", g, 0)[0]
        for i in range(n):
            gid, _fl, ver, go, gl = struct.unpack_from("<4sHHii", g, 4 + i * 16)
            if gid[::-1] != b"sprp" and gid != b"sprp":
                continue
            # offsets are from the file's start
            d = self.u[go:go + gl]
            if d[:4] == b"LZMA":
                d = _lzma(d)
            p = 0
            nd = struct.unpack_from("<i", d, p)[0]
            p += 4
            names = [d[p + k * 128:p + k * 128 + 128].split(b"\0", 1)[0].decode("latin1").lower().replace("\\", "/")
                     for k in range(nd)]
            p += nd * 128
            nl = struct.unpack_from("<i", d, p)[0]
            p += 4 + nl * 2
            np_ = struct.unpack_from("<i", d, p)[0]
            p += 4
            if np_ <= 0:
                continue
            size = (len(d) - p) // np_
            for k in range(np_):
                q = p + k * size
                org = struct.unpack_from("<3f", d, q)
                ang = struct.unpack_from("<3f", d, q + 12)
                typ = struct.unpack_from("<H", d, q + 24)[0]
                solid = d[q + 30]                    # u16 first leaf 26, leaf count 28, solid 30, flags 31
                skin = struct.unpack_from("<i", d, q + 32)[0] if size >= 36 else 0
                scale = 1.0
                if ver >= 11 and size >= 76:
                    scale = struct.unpack_from("<f", d, q + size - 4)[0] or 1.0
                if typ < len(names):
                    out.append({"model": names[typ], "origin": org, "angles": ang, "skin": skin, "solid": solid,
                                "scale": scale if 0.01 < scale < 100 else 1.0, "version": ver})
        return out

    def _worldlights(self):
        """dworldlight_t: origin, intensity, normal, [shadow_cast_offset (v21? 100 bytes)], cluster, type, style,
        stopdot, stopdot2, exponent, radius, constant / linear / quadratic attenuation, flags, texinfo, owner"""
        out = []
        for lump in (54, 15):                        # HDR first
            d = self.lump(lump)
            if not d:
                continue
            size = 100 if len(d) % 100 == 0 and (len(d) % 88 or self.version >= 21) else 88
            for k in range(len(d) // size):
                o = k * size
                org = struct.unpack_from("<3f", d, o)
                inten = struct.unpack_from("<3f", d, o + 12)
                nrm = struct.unpack_from("<3f", d, o + 24)
                o2 = o + (48 if size == 100 else 36)
                _cluster, typ, _style = struct.unpack_from("<iii", d, o2)
                stopdot, stopdot2, expo, radius, c, l, q = struct.unpack_from("<7f", d, o2 + 12)
                out.append({"origin": org, "intensity": inten, "normal": nrm, "type": typ, "stopdot": stopdot,
                            "stopdot2": stopdot2, "exponent": expo, "radius": radius, "att": (c, l, q)})
            if out:
                break
        return out

    def pakfile(self):
        d = self.lump(40)
        if not d:
            return None
        try:
            return zipfile.ZipFile(io.BytesIO(d))
        except zipfile.BadZipFile:
            return None


def _lzma(d):
    """Valve's LZMA lump: "LZMA", u32 size, u32 compressed size, 5 property bytes, data"""
    size, csize = struct.unpack_from("<II", d, 4)
    props = d[12:17]
    hdr = props + struct.pack("<Q", size)
    return lzma.LZMADecompressor(lzma.FORMAT_ALONE).decompress(hdr + d[17:17 + csize])[:size]
