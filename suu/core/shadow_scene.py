"""What blocks light in our xrLC (its RCAST model): every face whose xrLC shader casts shadows. A face whose
texture has alpha lets a ray through: xrLC multiplies 1 - (a/255)^2 at the texel the ray hits (getLastRP_Scale);
we take the texture's mean of that and decide per ray and face (the same on average).

ShadowScene.cast() has the signature of raycast.Mesh.cast, for the lighting code: t < 0 where light gets through.
With the Rust module built, `fast` (suu_native.Shadow: a BVH, LightPoint in parallel) does the lighting instead:
it multiplies the passing share over every see-through face a ray crosses, as getLastRP_Scale does, with no limit
on their number; cast() then only serves other callers and builds its meshes when first asked."""
import numpy as np

from . import raycast

MAX_LAYERS = 64                                                  # see-through faces one ray passes at most (a wood)


ALPHA_FORMATS = ("DXT2", "DXT3", "DXT4", "DXT5", "A8R8G8B8", "ARGB", "RGBA", "BC7", "BC3", "BC2")


def clear_share(read_game, texture, engine, cache):
    """0..1: how much light a face of this texture lets through, as xrLC's getLastRP_Scale has it: a face whose
    texture has alpha (Face::flags.bOpaque = !bHasAlpha) passes 1 - (a/255)^2 of a ray at the texel it hits; here
    the texture's mean of that. Textures without alpha (DXT1) are opaque. (engine: not used; kept for callers)"""
    key = texture.lower()
    if key in cache:
        return cache[key]
    v = 0.0
    data = read_game("textures/" + texture.replace("\\", "/") + ".dds") if (read_game and texture) else None
    if data:
        try:
            from . import dds
            inf = dds.info(data)
            fmt = str(inf.get("format", "")).upper()
            has = any(f in fmt for f in ALPHA_FORMATS)
            if not has and "DXT1" in fmt:          # DXT1 with 1-bit alpha (leaves): a block in 3-colour mode
                blk = np.frombuffer(data, np.uint8, offset=inf["offset"])
                nb = min(len(blk) // 8, ((inf["width"] + 3) // 4) * ((inf["height"] + 3) // 4))
                b = blk[:nb * 8].reshape(-1, 8)
                c0 = b[:, 0].astype(np.uint16) | (b[:, 1].astype(np.uint16) << 8)
                c1 = b[:, 2].astype(np.uint16) | (b[:, 3].astype(np.uint16) << 8)
                three = c0 <= c1
                if three.any():
                    bits = np.unpackbits(b[three, 4:8], axis=1, bitorder="little").reshape(-1, 16, 2)
                    has = bool(((bits[..., 0] == 1) & (bits[..., 1] == 1)).any())   # index 3: transparent
            if has:
                w, h, px, _ = dds.decode(data)
                a = np.frombuffer(px, np.uint8).reshape(-1, 4)[:, 3].astype(np.float64) / 255.0
                v = float((1.0 - a * a).mean())
        except Exception:  # noqa: BLE001 - an unreadable texture: opaque
            v = 0.0
    cache[key] = v
    return v


def unique_faces(tris, clear):
    """Faces with the same three corners (to 1 mm) once - a two-sided leaf is two faces on the same spot, and a ray
    crosses one leaf there, not two."""
    q = np.round(tris.reshape(-1, 3) * 1000).astype(np.int64)
    _u, inv = np.unique(q, axis=0, return_inverse=True)
    fv = np.sort(inv.reshape(-1, 3), 1)
    good = (fv[:, 0] != fv[:, 1]) & (fv[:, 1] != fv[:, 2])
    fv, idx = fv[good], np.nonzero(good)[0]
    _u2, first = np.unique(fv, axis=0, return_index=True)
    keep = idx[np.sort(first)]
    return tris[keep], clear[keep]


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
        self._tris, self._clear = tris[keep], clear[keep]
        self._calls = 0
        self.opaque = self.thin = self.thin_clear = None
        self._built = False
        self.fast = None
        from .fast import native
        if native is not None and hasattr(native, "Shadow"):
            t, c = unique_faces(self._tris, self._clear)
            self.fast = native.Shadow(np.ascontiguousarray(t.reshape(-1, 9), np.float32),
                                      np.where(c <= 0.02, 0.0, c).astype(np.float32))
        else:
            self._build()
        self._gpu = None
        self._gpu_tried = False

    def gpu(self):
        """The same tree on an NVIDIA card (cuda_light.GpuShadow), made on first use; None without one."""
        if not self._gpu_tried:
            self._gpu_tried = True
            from . import cuda_light
            self._gpu = cuda_light.gpu_for(self.fast)
        return self._gpu

    def _build(self):
        if self._built:
            return
        tris, clear = self._tris, self._clear
        op = clear <= 0.02
        self.opaque = self._mesh(tris[op])
        tr = ~op
        self.thin = self._mesh(tris[tr])
        self.thin_clear = clear[tr][self._first] if self.thin is not None else None
        self._built = True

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
        self._build()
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
