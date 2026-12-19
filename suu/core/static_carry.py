"""Static light of lamps that the compiled level no longer has (lamps that lit only the static geometry: xrLC baked
them and dropped them), carried over from the original level into our bake.

The original's static rgb (lightmap _1 rgb, vertex colours) is read at points of its surfaces; the part its run-time
lamps (chunk 6) give there is taken away; what is left - the static-only lamps - is added at the same places of our
build (nearest original point within CELL, facing the same way). Lamps edited in the scene then light as edited and
the bunker keeps the light it had.

The same for the sky channel: the SDK puts a lamp whose control is $hemi into xrLC's hemi lights (BuilderRemote
BuildPointLight -> layer by controller, Build_Load: L_static.hemi), a point light in LightPoint's hemi loop. Level
designers lit interiors so; those lamps are static only, so the compiled level does not have them either. What the
original's hemi has above our sky dome at a point - inside rooms, under roofs - is that light, and is carried."""
import numpy as np

CELL = 0.35            # metres: how far an original point may be from ours
MIN_RGB = 0.01         # original points with less static light than this are not kept
MIN_HEMI = 0.02        # LightPoint hemi (not halved): less than this above our dome is not carried
OPEN_HEMI = 0.6        # where our dome alone gives more, the point is outdoors: nothing carried there


class Carry:
    """values (n, k) at points pos / nor, handed to the nearest of our points (at)"""

    def __init__(self, pos, nor, rgb, cell=None, facing=0.7):
        """cell: how far a point may be (metres, default CELL); facing: the least cosine between the normals
        (-2: any way)"""
        cell = float(cell or CELL)
        self.cell, self.facing = cell, facing
        self.pos, self.nor, self.rgb = pos, nor, np.asarray(rgb, np.float64).reshape(len(pos), -1)
        self._near = None
        from .fast import native
        if native is not None and hasattr(native, "Near") and len(pos):     # the same search in Rust, in parallel
            self._near = native.Near(np.ascontiguousarray(pos, np.float32), np.ascontiguousarray(nor, np.float32),
                                     cell)
        k = self._key(np.floor(pos / cell).astype(np.int64))
        order = np.argsort(k, kind="stable")
        self.keys, self.order = k[order], order

    @staticmethod
    def _key(c):
        return (c[:, 0] + (1 << 20)) * (1 << 42) + (c[:, 1] + (1 << 20)) * (1 << 21) + (c[:, 2] + (1 << 20))

    def at(self, P, N):
        """-> values (n, k) to add at our points P with normals N"""
        P = np.asarray(P, np.float64)
        N = np.asarray(N, np.float64)
        out = np.zeros((len(P), self.rgb.shape[1]))
        if not len(self.pos) or not len(P):
            return out
        if self._near is not None:
            j = np.asarray(self._near.find(np.ascontiguousarray(P, np.float32), np.ascontiguousarray(N, np.float32),
                                           self.facing))
            ok = j >= 0
            out[ok] = self.rgb[j[ok]]
            return out
        best = np.full(len(P), self.cell * self.cell)
        c0 = np.floor(P / self.cell).astype(np.int64)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    k = self._key(c0 + [dx, dy, dz])
                    lo = np.searchsorted(self.keys, k, "left")
                    hi = np.searchsorted(self.keys, k, "right")
                    for step in range(4):              # up to 4 original points per cell
                        has = lo + step < hi
                        if not has.any():
                            break
                        q = np.nonzero(has)[0]
                        j = self.order[lo[q] + step]
                        d2 = ((self.pos[j] - P[q]) ** 2).sum(1)
                        ok = (d2 < best[q]) & ((self.nor[j] * N[q]).sum(1) > self.facing)
                        best[q[ok]] = d2[ok]
                        out[q[ok]] = self.rgb[j[ok]]
        return out


def parse_base(read, level_dir):
    """The original level parsed (level + level.geom) or None"""
    from . import level
    lv, ge = read(level_dir + "level"), read(level_dir + "level.geom")
    if not lv or not ge:
        return None
    try:
        return level.parse(lv, ge)
    except Exception:  # noqa: BLE001 - not readable: nothing carried
        return None


def mu_factors(r):
    """The original's multiple-usage models: {model id: (positions in model space (n, 3), vertex factor (n,))} -
    the factor is xrMU_Model::calc_lighting's hemi of the model alone (+ its shader's vert_ambient), x 0.5."""
    out = {}
    if r is None:
        return out
    for I in r.get("instances", []):
        mid = I.get("model")
        if mid in out or not I.get("parts"):
            continue
        P = [np.asarray(p["pos0"], np.float64) for p in I["parts"] if p.get("factor") is not None]
        F = [np.asarray(p["factor"], np.float64) for p in I["parts"] if p.get("factor") is not None]
        if P:
            out[mid] = (np.concatenate(P), np.concatenate(F))
    return out


def ambient_of(model_pos, our_factor0, orig, levels=(0.0, 0.1, 0.14, 0.15, 1.0)):
    """A model's vert_ambient as the original was built with it: the original's factor minus ours without ambient,
    x 2, at the same vertices (1 mm), snapped to the ambients the xrLC shader library has. The decompiled scene
    cannot know it (the compiled level keeps no xrLC shader): props got def_vertex (0) where the original had
    def_objects_lod-like shaders (0.1), a whole 0.05 of light missing even where a model hides from the sky."""
    if orig is None:
        return None
    op, of = orig
    if not len(op) or not len(model_pos):
        return None
    key = lambda a: [tuple(x) for x in np.round(np.asarray(a) * 1000).astype(np.int64)]  # noqa: E731
    look = dict(zip(key(op), of))
    d = [look[k] - f0 for k, f0 in zip(key(model_pos), our_factor0) if k in look]
    if len(d) < max(8, len(model_pos) // 4):
        return None
    a = 2.0 * float(np.median(d))
    return min(levels, key=lambda v: abs(v - a))


def original_points(read, level_dir, r=None):
    """The original level's static rgb and hemi at points of its surfaces -> (pos, nor, rgb, hemi) or None; hemi as
    LightPoint sums it (lightmaps and vertices keep half of it). Points with neither are left out."""
    from . import dds
    if r is None:
        r = parse_base(read, level_dir)
    if r is None:
        return None
    pages = {}

    def page(name):
        if name not in pages:
            d = read(level_dir + name + ".dds")
            try:
                w, h, px, _ = dds.decode(d) if d else (0, 0, None, None)
                pages[name] = np.frombuffer(px, np.uint8).reshape(h, w, 4) if px is not None else None
            except Exception:  # noqa: BLE001
                pages[name] = None
        return pages[name]
    P, N, C, H = [], [], [], []
    for m in r["meshes"]:
        name = (m.get("lmap") or "")
        pos = np.asarray(m["pos"], np.float64)
        nor = np.asarray(m["nor"], np.float64)
        if name.lower().startswith("lmap") and m.get("uv2") is not None:
            img = page(name)
            img2 = page(name[:-1] + "2") if name.endswith("1") else None
            if img is None:
                continue
            # _2: legacy = hemi grey rgb + sun alpha (alpha = _1's); new (CS/CoP) = sun rgb + hemi alpha
            legacy = True
            if img2 is not None and img2.shape == img.shape:
                a1 = img[..., 3].astype(np.float64)
                legacy = np.abs(img2[..., 3] - a1).mean() <= np.abs(img2[..., :3].mean(-1) - a1).mean()
            idx = np.asarray(m["idx"]).reshape(-1, 3)
            uv = np.asarray(m["uv2"], np.float64)
            hh, ww = img.shape[:2]
            # three points per triangle (towards each corner) and its centre: interiors have small faces
            for wts in ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
                w_ = np.array(wts)[None, :, None]
                p = (pos[idx] * w_).sum(1)
                u = (uv[idx] * w_).sum(1)
                x = np.clip((u[:, 0] * ww).astype(int), 0, ww - 1)
                y = np.clip((u[:, 1] * hh).astype(int), 0, hh - 1)
                c = img[y, x, :3].astype(np.float64) / 255.0
                if img2 is not None and img2.shape == img.shape:
                    h = (img2[y, x, :3].mean(1) if legacy else img2[y, x, 3]).astype(np.float64) / 255.0 * 2.0
                else:
                    h = np.zeros(len(c))
                keep = (c.max(1) >= MIN_RGB) | (h >= MIN_HEMI)
                P.append(p[keep]), N.append(nor[idx].mean(1)[keep]), C.append(c[keep]), H.append(h[keep])
        elif not name and m.get("light") is not None:
            ins = np.asarray(m.get("inst", []))
            idx = np.asarray(m["idx"]).reshape(-1, 3)
            static = np.zeros(len(pos), bool)
            static[idx[ins < 0].ravel()] = True if len(ins) == len(idx) else False
            lt = np.asarray(m["light"], np.float64)
            c = lt[:, :3] / 255.0
            h = lt[:, 3] / 255.0 * 2.0 if lt.shape[1] > 3 else np.zeros(len(c))   # stored x 0.5 (AdaptiveHT)
            keep = static & ((c.max(1) >= MIN_RGB) | (h >= MIN_HEMI))
            P.append(pos[keep]), N.append(nor[keep]), C.append(c[keep]), H.append(h[keep])
    if not P:
        return None
    nor = np.concatenate(N)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    return np.concatenate(P), nor, np.concatenate(C), np.concatenate(H)


def carry_of(mesh, L, LB, pts):
    """One Carry of (r, g, b, hemi) for the original's points: rgb = its static light minus what its run-time lamps
    (LB) give there (x 0.5, as stored); hemi = its LightPoint hemi minus our sky dome's, only where our dome gives
    little (closed places). Every original point is kept, dark ones too: the nearest point decides, so light does
    not spread from a lit spot to a dark one next to it. -> Carry or None"""
    from . import xrlc_light as xl
    pos, nor, rgb, h = pts
    res = np.clip(rgb - 0.5 * xl.light_point(mesh, pos, nor, LB, sun=False, hemi=False)[0], 0, 1)
    res[res.max(1) < MIN_RGB] = 0
    hres = np.zeros(len(pos))
    cand = np.nonzero((h >= MIN_HEMI) & (h < OPEN_HEMI * 2))[0]      # below MIN_HEMI the original has nothing to give
    if len(cand):
        ours = xl.light_point(mesh, pos[cand], nor[cand], L, rgb=False, sun=False)[2]
        r_ = h[cand] - ours
        r_[(ours >= OPEN_HEMI) | (r_ < MIN_HEMI)] = 0
        hres[cand] = np.clip(r_, 0, 2)
    if not res.any() and not hres.any():
        return None
    return Carry(pos, nor, np.c_[res, hres])
