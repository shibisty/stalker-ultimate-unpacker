"""Landscape components of UE levels: a grid of (ComponentSizeQuads + 1)² vertices in component space (one unit per
quad), heights from the heightmap texture (R high byte, G low byte; (h - 32768) / 128 units), split into
NumSubsections² subsections of SubsectionSizeQuads + 1 texels each in the heightmap (edge vertices repeat there).
Chunks of any grid step carry a skirt hanging down along the border (hides cracks between neighbours shown at other
levels of detail). A port of gmvjs @gmvjs/unreal5 landscape.ts (numpy)."""
import numpy as np


class LandscapeGrid:
    __slots__ = ("size", "subsection_quads", "subsections", "bias")

    def __init__(self, size, sq, subs, bias):
        self.size, self.subsection_quads, self.subsections, self.bias = size, sq, subs, bias


def landscape_grid(p):
    sb = p.get("HeightmapScaleBias") or [0, 0, 0, 0]
    subs = int(p.get("NumSubsections") or 1)
    sq = int(p.get("SubsectionSizeQuads") or p.get("ComponentSizeQuads") or 0)
    return LandscapeGrid(int(p.get("ComponentSizeQuads") or sq * subs), sq, subs, (float(sb[2]), float(sb[3])))


def axis(size, step):
    """sample positions along a component side: every step quads, the last edge always included"""
    v = list(range(0, size, step))
    v.append(size)
    return np.array(v, np.int64)


def heights(g, hm):
    """full-resolution heights of a component: (size + 1)² values in component units; hm: RGBA (h, w, 4) uint8"""
    H, W = hm.shape[:2]
    n, sq = g.size + 1, g.subsection_quads
    ox, oy = int(round(g.bias[0] * W)), int(round(g.bias[1] * H))
    v = np.arange(n)
    s = np.minimum(g.subsections - 1, v // max(sq, 1))
    t = s * (sq + 1) + (v - s * sq)
    tx, ty = np.minimum(W - 1, ox + t), np.minimum(H - 1, oy + t)
    px = hm[ty[:, None], tx[None, :]]
    return ((px[..., 0].astype(np.int32) << 8) | px[..., 1]).astype(np.float32) / 128 - 256


def resample(h, frm, to):
    """heights at positions `to` (a subset of `frm`) of a square grid sampled at `frm`"""
    idx = np.searchsorted(frm, to)
    return h[np.ix_(idx, idx)]


def chunk(h, xs, M, skirt, uv):
    """a terrain chunk: heights h (n, n) sampled at xs × xs (component units), placed by M (4×4 row vectors,
    component -> UE world, cm), a skirt `skirt` cm down along the border; uv(x, y) -> (u, v) arrays.
    -> pos (UE cm), nor (UE), uv, idx (m, 3)"""
    xs = np.asarray(xs, np.float64)
    n = len(xs)
    X, Y = np.meshgrid(xs, xs)               # [j, i]: y rows, x columns
    # normals in component space (grid in quads, heights in the same units)
    pad = np.pad(h, 1, mode="edge").astype(np.float64)
    xp = np.pad(xs, 1, mode="edge")
    dxs = xp[2:] - xp[:-2]
    dxs[dxs == 0] = 1
    dx = (pad[1:-1, 2:] - pad[1:-1, :-2]) / dxs[None, :]
    dy = (pad[2:, 1:-1] - pad[:-2, 1:-1]) / dxs[:, None]
    nc = np.stack([-dx, -dy, np.ones_like(dx)], -1).reshape(-1, 3)
    pc = np.stack([X, Y, h.astype(np.float64)], -1).reshape(-1, 3)
    # skirt: the border ring again, lowered
    ring = list(range(n - 1)) + [j * n + n - 1 for j in range(n - 1)] + \
        [(n - 1) * n + i for i in range(n - 1, 0, -1)] + [j * n for j in range(n - 1, 0, -1)]
    ring = np.array(ring, np.int64)
    R = np.asarray(M, np.float64)[:3, :3]
    zs = np.linalg.norm(R[2]) or 1.0
    ps = pc[ring].copy()
    ps[:, 2] -= skirt / zs
    P = np.concatenate([pc, ps]) @ R + np.asarray(M, np.float64)[3, :3]
    Nn = np.concatenate([nc, nc[ring]]) @ np.linalg.inv(R).T
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
    u, v = uv(np.concatenate([pc[:, 0], pc[ring, 0]]), np.concatenate([pc[:, 1], pc[ring, 1]]))
    a = (np.arange(n - 1)[None, :] + np.arange(n - 1)[:, None] * n).reshape(-1)
    b, d = a + 1, a + n
    e = d + 1
    grid = np.concatenate([np.stack([a, d, b], 1), np.stack([b, d, e], 1)])
    B = len(ring)
    r0 = np.arange(B)
    ra, rb = ring, ring[(r0 + 1) % B]
    sa, sb = n * n + r0, n * n + (r0 + 1) % B
    skirt_t = np.concatenate([np.stack([ra, rb, sa], 1), np.stack([rb, sb, sa], 1)])
    idx = np.concatenate([grid, skirt_t])
    if np.linalg.det(R) < 0:
        idx = idx[:, [0, 2, 1]]
    return P, Nn, np.stack([u, v], 1).astype(np.float32), idx
