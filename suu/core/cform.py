"""level.cform: the collision mesh of a compiled level (v2-4: header, vertices, faces {u32 v[3], u32 material
(14 bits) | suppress shadows | suppress wallmarks | sector (16 bits)}).

Props in it: xrLC adds the collision faces of every placed MU model, simplified with the rest of the level, so their
vertices no longer match the render model. A prop's faces are found as the connected pieces of the collision mesh
that lie inside the prop's box and hug its render surface (terrain under a tree goes on past the box; a rock that
happens to stand inside a tree's box is further from the tree's surface than from its own)."""
import struct

import numpy as np

HEADER = struct.Struct("<3I6f")


class CformError(ValueError):
    pass


def parse(data):
    """-> (version, verts (N, 3) float32 copy, faces (M, k) uint32 copy, stride)"""
    ver, nv, nt = struct.unpack_from("<3I", data, 0)
    stride = 16 if ver == 4 else ((len(data) - 36 - nv * 12) // nt if nt else 16)
    if ver < 2 or ver > 4 or stride < 12 or stride % 4 or 36 + nv * 12 + nt * stride > len(data):
        raise CformError("not a level.cform")
    v = np.frombuffer(data, "<f4", nv * 3, 36).reshape(-1, 3).copy()
    f = np.frombuffer(data, "<u4", nt * stride // 4, 36 + nv * 12).reshape(nt, stride // 4).copy()
    return ver, v, f, stride


def write(ver, v, f):
    lo, hi = v.min(0), v.max(0)
    return HEADER.pack(ver, len(v), len(f), *lo, *hi) + v.astype("<f4").tobytes() + f.astype("<u4").tobytes()


def _components(faces):
    """Connected pieces of a set of faces (sharing vertices) -> label per face."""
    n = len(faces)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    first = {}
    for i, tri in enumerate(faces[:, :3].tolist()):
        for vtx in tri:
            j = first.setdefault(vtx, i)
            if j != i:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def _surface_dist(points, tris):
    """Distance of points (n, 3) to the nearest of triangles (m, 3, 3), sampled on a barycentric grid (a few cm)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    samples = []
    for u in np.linspace(0, 1, 7):
        for w in np.linspace(0, 1 - u, int(round((1 - u) * 6)) + 1):
            samples.append(a + (b - a) * u + (c - a) * w)
    S = np.concatenate(samples)
    out = np.full(len(points), np.inf)
    for s in range(0, len(S), 4096):
        d = np.sqrt(((points[:, None, :] - S[None, s:s + 4096]) ** 2).sum(2)).min(1)
        out = np.minimum(out, d)
    return out


def prop_faces(v, f, mesh, world_tris, rivals=(), near=0.6, margin=1.0):
    """Faces of the collision mesh that belong to a prop whose render triangles (world space, (m, 3, 3)) are given.
    rivals: render triangles of the props whose boxes overlap this one: a piece nearer to one of them is theirs.
    mesh: a raycast.Mesh over (v, f) for the box query, or None (then all faces are scanned)."""
    pts = world_tris.reshape(-1, 3)
    lo, hi = pts.min(0) - margin, pts.max(0) + margin   # collision often goes on below the render model
    cand = mesh.box(lo, hi) if mesh is not None else np.arange(len(f))
    if not len(cand):
        return np.zeros(0, np.int64)
    fv = v[f[cand, :3]]
    touch = np.any(np.all((fv >= lo) & (fv <= hi), axis=2), axis=1)
    cand = np.asarray(cand)[touch]
    if not len(cand):
        return np.zeros(0, np.int64)
    # faces sharing vertices with the candidates but reaching out of the box mark their piece as "not the prop"
    lab = _components(f[cand])
    inside = np.all(np.all((v[f[cand, :3]] >= lo) & (v[f[cand, :3]] <= hi), axis=2), axis=1)
    out = []
    for c in np.unique(lab):
        m = lab == c
        if not inside[m].all():
            continue
        ids = cand[m]
        d = _surface_dist(v[np.unique(f[ids, :3])].astype(np.float64), world_tris.astype(np.float64))
        if np.median(d) < near and d.max() < near * 3.5:
            pv = v[np.unique(f[ids, :3])].astype(np.float64)
            if not any(np.median(_surface_dist(pv, np.asarray(r, np.float64))) < np.median(d) for r in rivals):
                out.append(ids)
    if not out:
        return np.zeros(0, np.int64)
    return np.concatenate(out)


def move(v, f, ids, m_from, m_to):
    """Vertices of faces ids: placement m_from -> m_to (4x4, row vectors). Shared vertices are split off first."""
    if not len(ids):
        return v, f
    vids = np.unique(f[ids, :3])
    others = np.ones(len(f), bool)
    others[ids] = False
    shared = np.intersect1d(vids, f[others, :3].ravel()) if others.any() else np.zeros(0, np.int64)
    if len(shared):            # give the prop its own copies
        remap = {int(s): len(v) + k for k, s in enumerate(shared)}
        v = np.vstack([v, v[shared]])
        sub = f[ids, :3]
        for s, n in remap.items():
            sub[sub == s] = n
        f = f.copy()
        f[ids, :3] = sub
        vids = np.unique(f[ids, :3])
    A = np.linalg.inv(np.asarray(m_from, np.float64)) @ np.asarray(m_to, np.float64)
    p = v[vids].astype(np.float64)
    v = v.copy()
    v[vids] = (np.c_[p, np.ones(len(p))] @ A)[:, :3]
    return v, f
