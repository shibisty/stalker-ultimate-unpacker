"""What blocks light in our xrLC: opaque faces stop a ray; faces with see-through textures (leaves, fences, wire,
glass) let it through as often as their texture is clear (xrLC samples the texture's alpha where the ray hits;
we take the share of clear texels of the whole texture and decide per ray and face).

ShadowScene.cast() has the signature of raycast.Mesh.cast, for the lighting code: t < 0 where light gets through."""
import numpy as np

from . import raycast

SEE_THROUGH = ("aref", "leaf", "trans")    # engine shaders whose texture's alpha cuts it out (not trunks or terrain)
MAX_LAYERS = 8                                                   # see-through faces one ray passes at most


def clear_share(read_game, texture, engine, cache):
    """0..1: how much light a face of this texture lets through (1 - its alpha coverage); 0 for an opaque one."""
    key = (texture.lower(), engine.lower())
    if key in cache:
        return cache[key]
    v = 0.0
    if texture and any(w in engine.lower() for w in SEE_THROUGH):
        data = read_game("textures/" + texture.replace("\\", "/") + ".dds") if read_game else None
        if data:
            try:
                from . import dds
                w, h, px, _ = dds.decode(data)
                a = np.frombuffer(px, np.uint8).reshape(-1, 4)[:, 3]
                if "trans" in engine.lower() and "aref" not in engine.lower():
                    v = float(1.0 - a.mean() / 255.0)         # blended (glass): its opacity
                else:
                    v = float((a < 128).mean())                  # alpha-tested: the cut-out share
            except Exception:  # noqa: BLE001 - an unreadable texture: opaque
                v = 0.0
    cache[key] = v
    return v


def _hash01(a, b):
    x = (np.asarray(a, np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.asarray(b, np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F))
    x ^= x >> np.uint64(29)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(32)
    return (x & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


class ShadowScene:
    def __init__(self, tris, clear):
        """tris (n, 3, 3) world corners, clear (n,) 0..1 as clear_share gives."""
        tris = np.asarray(tris, np.float64).reshape(-1, 3, 3)
        clear = np.asarray(clear, np.float64)
        keep = clear < 0.98                                     # all but clear: in the scene
        op = keep & (clear <= 0.02)
        self.opaque = self._mesh(tris[op])
        tr = keep & ~op
        self.thin = self._mesh(tris[tr])
        self.thin_clear = clear[tr][self._first] if self.thin is not None else None
        self._calls = 0

    def _mesh(self, tris):
        self._first = None
        if not len(tris):
            return None
        q = np.round(tris.reshape(-1, 3) * 1000).astype(np.int64)
        _u, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        f = inv.reshape(-1, 3)
        good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        self._first = np.nonzero(good)[0]
        return raycast.Mesh(tris.reshape(-1, 3)[first].astype(np.float32), f[good].astype(np.uint32))

    def cast(self, origins, dirs, tmax, mode=0, threads=None):
        o = np.asarray(origins, np.float64).reshape(-1, 3)
        d = np.asarray(dirs, np.float64).reshape(-1, 3)
        tm = np.broadcast_to(np.asarray(tmax, np.float64), (len(o),)).copy()
        t = np.full(len(o), -1.0)
        tri = np.full(len(o), -1, np.int32)
        if self.opaque is not None:
            t, tri = self.opaque.cast(o, d, tm, raycast.ANY)
            t = np.asarray(t, np.float64)
        if self.thin is None:
            return t, tri
        self._calls += 1
        ray_id = np.arange(len(o), dtype=np.int64) + self._calls * 1_000_003
        live = np.nonzero(t < 0)[0]
        start = np.zeros(len(o))
        for _ in range(MAX_LAYERS):
            if not len(live):
                break
            oo = o[live] + d[live] * start[live, None]
            th, fid = self.thin.cast(oo, d[live], tm[live] - start[live], 0)     # the nearest see-through face
            th = np.asarray(th, np.float64)
            hit = th >= 0
            if not hit.any():
                break
            lh, fh = live[hit], np.asarray(fid)[hit]
            passes = _hash01(ray_id[lh], fh) < self.thin_clear[fh]
            blocked = lh[~passes]
            t[blocked] = start[blocked] + th[hit][~passes]
            tri[blocked] = -2
            go = lh[passes]
            start[go] = start[go] + th[hit][passes] + 1e-4 / np.maximum(np.linalg.norm(d[go], axis=1), 1e-9)
            live = go
        return t, tri
