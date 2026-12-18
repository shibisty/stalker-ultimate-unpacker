"""Static light of lamps that the compiled level no longer has (lamps that lit only the static geometry: xrLC baked
them and dropped them), carried over from the original level into our bake.

The original's static rgb (lightmap _1 rgb, vertex colours) is read at points of its surfaces; the part its run-time
lamps (chunk 6) give there is taken away; what is left - the static-only lamps - is added at the same places of our
build (nearest original point within CELL, facing the same way). Lamps edited in the scene then light as edited and
the bunker keeps the light it had."""
import numpy as np

CELL = 0.35            # metres: how far an original point may be from ours
MIN_RGB = 0.01         # original points with less static light than this are not kept


class Carry:
    def __init__(self, pos, nor, rgb):
        self.pos, self.nor, self.rgb = pos, nor, rgb
        k = self._key(np.floor(pos / CELL).astype(np.int64))
        order = np.argsort(k, kind="stable")
        self.keys, self.order = k[order], order

    @staticmethod
    def _key(c):
        return (c[:, 0] + (1 << 20)) * (1 << 42) + (c[:, 1] + (1 << 20)) * (1 << 21) + (c[:, 2] + (1 << 20))

    def at(self, P, N):
        """-> rgb (n, 3) to add at our points P with normals N"""
        P = np.asarray(P, np.float64)
        N = np.asarray(N, np.float64)
        out = np.zeros((len(P), 3))
        if not len(self.pos) or not len(P):
            return out
        best = np.full(len(P), CELL * CELL)
        c0 = np.floor(P / CELL).astype(np.int64)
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
                        ok = (d2 < best[q]) & ((self.nor[j] * N[q]).sum(1) > 0.7)
                        best[q[ok]] = d2[ok]
                        out[q[ok]] = self.rgb[j[ok]]
        return out


def original_points(read, level_dir):
    """The original level's static rgb at points of its surfaces -> (pos, nor, rgb) or None"""
    from . import dds, level
    lv, ge = read(level_dir + "level"), read(level_dir + "level.geom")
    if not lv or not ge:
        return None
    try:
        r = level.parse(lv, ge)
    except Exception:  # noqa: BLE001 - not readable: nothing carried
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
    P, N, C = [], [], []
    for m in r["meshes"]:
        name = (m.get("lmap") or "")
        pos = np.asarray(m["pos"], np.float64)
        nor = np.asarray(m["nor"], np.float64)
        if name.lower().startswith("lmap") and m.get("uv2") is not None:
            img = page(name)
            if img is None:
                continue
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
                keep = c.max(1) >= MIN_RGB
                P.append(p[keep]), N.append(nor[idx].mean(1)[keep]), C.append(c[keep])
        elif not name and m.get("light") is not None:
            ins = np.asarray(m.get("inst", []))
            idx = np.asarray(m["idx"]).reshape(-1, 3)
            static = np.zeros(len(pos), bool)
            static[idx[ins < 0].ravel()] = True if len(ins) == len(idx) else False
            c = np.asarray(m["light"], np.float64)[:, :3] / 255.0
            keep = static & (c.max(1) >= MIN_RGB)
            P.append(pos[keep]), N.append(nor[keep]), C.append(c[keep])
    if not P:
        return None
    nor = np.concatenate(N)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    return np.concatenate(P), nor, np.concatenate(C)
