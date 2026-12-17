"""Grass and small details: level.details (models + a map of 2x2 m cells) placed on the level collision
(level.cform). The engine places details at display time (CDetailManager): a jittered point grid, the model is
chosen by the interpolated density with ordered dithering, the height comes from a ray down onto the collision,
yaw and scale are random. The same rules are used here (the random numbers themselves differ)."""
import struct

import numpy as np

SLOT, DENSITY = 2.0, 0.3
TRI_BUDGET = 1_500_000


class DetailsError(ValueError):
    pass


def _chunks(u):
    out, p = {}, 0
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > len(u):
            break
        out.setdefault(cid & 0x7FFFFFFF, u[p + 8:p + 8 + size])
        p += 8 + size
    return out


def parse_dm(u):
    e1 = u.index(b"\0")
    e2 = u.index(b"\0", e1 + 1)
    shader, texture = u[:e1].decode("cp1251", "replace"), u[e1 + 1:e2].decode("cp1251", "replace")
    p = e2 + 1
    flags, smin, smax, nv, ni = struct.unpack_from("<IffII", u, p)
    p += 20
    if nv > 65536 or ni % 3 or p + nv * 20 + ni * 2 > len(u):
        raise DetailsError(".dm: bad vertex or index count")
    v = np.frombuffer(u, "<f4", nv * 5, p).reshape(nv, 5)
    idx = np.frombuffer(u, "<u2", ni, p + nv * 20).astype(np.int64)
    return {"shader": shader, "texture": texture, "smin": smin, "smax": smax, "pos": v[:, :3].copy(), "uv": v[:, 3:5].copy(), "idx": idx}


def dm_mesh(u):
    """A single .dm file as a mesh for the model view."""
    m = parse_dm(u)
    nor = np.zeros_like(m["pos"])
    nor[:, 1] = 1
    return {"pos": m["pos"], "nor": nor, "uv": m["uv"], "idx": m["idx"].reshape(-1, 3), "texture": m["texture"], "shader": m["shader"] + " details"}


def parse_cform(cform):
    """Level collision: u32 version, vertices, triangles, box (6 x f32); vertices f32 x3; triangles of 16 bytes (version 4)
    or 32 bytes (versions 2-3, early builds: RAPID::tri), the first three words are vertex indices."""
    ver, nv, nt = struct.unpack_from("<3I", cform, 0)
    stride = 16 if ver == 4 else ((len(cform) - 36 - nv * 12) // nt if nt else 0)
    if ver < 2 or ver > 4 or stride < 12 or stride % 4 or 36 + nv * 12 + nt * stride > len(cform):
        raise DetailsError("level.cform: unknown format")
    V = np.frombuffer(cform, "<f4", nv * 3, 36).reshape(nv, 3)
    T = np.frombuffer(cform, "<u4", nt * stride // 4, 36 + nv * 12).reshape(nt, stride // 4)[:, :3]   # a view, no copy
    if len(T) and T.max() >= nv:
        raise DetailsError("level.cform: vertex index out of range")
    return V, T


def _slots_v2(src, n):
    """Early builds (DETAIL_VERSION 2): a cell is 22 bytes - f32 y_min, y_max, 4 x (u8 id, 0xff = empty; u16 densities,
    4 bits per corner), u16 colour. Packed into the version 3 layout (y_base 0.2 m down, height 0.1 m up)."""
    raw = np.frombuffer(src, np.uint8, n * 22).reshape(n, 22)
    y = np.nan_to_num(np.ascontiguousarray(raw[:, 0:8]).view("<f4").reshape(n, 2).astype(np.float64), nan=-200.0, posinf=1e4, neginf=-1e4)
    ids = raw[:, [8, 11, 14, 17]].astype(np.uint32)
    ids[ids == 0xFF] = 63
    ids = np.minimum(ids, 63)
    dens = np.stack([raw[:, 9 + k * 3].astype(np.uint32) | (raw[:, 10 + k * 3].astype(np.uint32) << 8) for k in range(4)], 1)
    base = np.clip(np.floor((y[:, 0] + 200) / 0.2), 0, 4095).astype(np.uint32)
    lo = base * 0.2 - 200
    h = np.clip(np.ceil((y[:, 1] - lo) / 0.1), 0, 255).astype(np.uint32)
    out = np.zeros((n, 4), np.uint32)
    out[:, 0] = base | (h << 12) | (ids[:, 0] << 20) | (ids[:, 1] << 26)
    out[:, 1] = ids[:, 2] | (ids[:, 3] << 6)
    out[:, 2] = dens[:, 0] | (dens[:, 1] << 16)
    out[:, 3] = dens[:, 2] | (dens[:, 3] << 16)
    return out.tobytes()


def _dither():
    m = np.array([[0]])
    n = 1
    while n < 16:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
        n *= 2
    return m.reshape(-1).astype(np.int32)


def build(details, cform, budget=TRI_BUDGET, seed=0x12071980):
    """-> (meshes, info). meshes: one per detail model, like level meshes."""
    c = _chunks(details)
    if 0 not in c or 1 not in c or 2 not in c or len(c[0]) < 24:
        raise DetailsError("level.details: no header, models or cells")
    # offsets are signed: the grid of a level lying far on one side starts below zero (Anomaly, l11_hospital: -377)
    version, _n, offs_x, offs_z, size_x, size_z = struct.unpack_from("<2I2i2I", c[0], 0)
    if version not in (2, 3):
        raise DetailsError(f"level.details version {version} is not supported")
    ncell = size_x * size_z
    if ncell * (22 if version == 2 else 16) > len(c[2]):
        raise DetailsError("level.details: cells are cut")
    slots = c[2] if version == 3 else _slots_v2(c[2], ncell)
    models = [parse_dm(b) for _, b in sorted(_chunks(c[1]).items())]
    nobj = len(models)
    V, T = parse_cform(cform)

    sl = np.frombuffer(slots, "<u4", ncell * 4).reshape(ncell, 4)
    a, b = sl[:, 0], sl[:, 1]
    ids = np.stack([(a >> 20) & 63, (a >> 26) & 63, b & 63, (b >> 6) & 63], 1).astype(np.int32)
    pal = np.frombuffer(slots, "<u2", ncell * 8).reshape(ncell, 8)[:, 4:8].astype(np.int32)
    ok = ((ids < nobj) & (pal > 0)).any(1)
    cells = np.nonzero(ok)[0]
    if not len(cells) or not nobj:
        return [], {"models": nobj, "items": 0, "candidates": 0, "keep": 1.0}
    y_lo = (a & 0xFFF).astype(np.float32) * 0.2 - 200
    y_hi = y_lo + ((a >> 12) & 0xFF).astype(np.float32) * 0.1
    rng = np.random.default_rng(seed)
    tri_of = np.array([len(m["idx"]) // 3 for m in models])
    from .fast import native
    if native is not None:          # the Rust version of the placement (native_rs/src/grass.rs): same rules
        obj, px, py, pz, candidates, keep = native.grass_place(
            np.ascontiguousarray(sl, np.uint32), int(offs_x), int(offs_z), int(size_x), int(size_z),
            np.ascontiguousarray(tri_of, np.uint32), np.ascontiguousarray(V, np.float32),
            np.ascontiguousarray(T, np.uint32), float(budget), int(seed))
        return _meshes(models, obj, px, py, pz, rng, nobj, candidates, keep)
    dither = _dither()
    dsize = int(np.ceil(SLOT / DENSITY))
    g = np.arange(dsize + 1)
    gx, gz = [x.reshape(-1) for x in np.meshgrid(g, g)]
    cx, cz = np.minimum(gx, dsize - 1), np.minimum(gz, dsize - 1)
    fx, fz = cx / dsize, cz / dsize
    npt = len(gx)
    tri_of = np.array([len(m["idx"]) // 3 for m in models])

    # ---- candidates: which model stands at every grid point
    P_obj, P_x, P_z, P_cell = [], [], [], []
    for s in range(0, len(cells), 4000):     # (cells x 4 models x points) arrays: ~60 MB per chunk
        cc = cells[s:s + 4000]
        n = len(cc)
        al = np.stack([(pal[cc] >> (4 * j)) & 15 for j in range(4)], 2) * (255 / 15)   # (n, 4 models, 4 corners)
        c01 = al[:, :, 0, None] * (1 - fx) + al[:, :, 1, None] * fx
        c02 = al[:, :, 2, None] * (1 - fx) + al[:, :, 3, None] * fx
        dens = np.floor(c01 * (1 - fz) + c02 * fz + 0.5)                               # (n, 4, npt)
        shx, shz = rng.integers(0, 16, (n, npt)), rng.integers(0, 16, (n, npt))
        thr = dither[((cx + shx) % 16) * 16 + (cz + shz) % 16]
        sel = (dens > thr[:, None, :]) & (ids[cc] < nobj)[:, :, None]
        pick = (sel * rng.random((n, 4, npt))).argmax(1)                              # a random one of the selected
        has = sel.any(1)
        ci, pi = np.nonzero(has)
        cell = cc[ci]
        P_obj.append(ids[cell, pick[ci, pi]])
        P_x.append(((cell % size_x) - offs_x) * SLOT + gx[pi] / dsize * SLOT)
        P_z.append(((cell // size_x) - offs_z) * SLOT + gz[pi] / dsize * SLOT)
        P_cell.append(cell)
    obj, px, pz, pcell = (np.concatenate(x) for x in (P_obj, P_x, P_z, P_cell))
    candidates = len(obj)
    jit = DENSITY / 1.7
    px = px + rng.uniform(-jit, jit, candidates)
    pz = pz + rng.uniform(-jit, jit, candidates)
    cand_tris = int(tri_of[obj].sum())
    keep = min(1.0, budget / cand_tris) if cand_tris else 1.0
    if keep < 1:
        m = rng.random(candidates) < keep
        obj, px, pz, pcell = obj[m], px[m], pz[m], pcell[m]

    # ---- collision triangles per cell (cells with grass only), as CSR lists. In chunks of triangles, dropping walls
    # (no area seen from above) and triangles outside grass cells at once: a 200 MB cform (Anomaly's Truck Cemetery,
    # 8.8 M triangles) needed 3 GB done in one go
    T_of, PC = [], []
    for s0 in range(0, len(T), 1 << 20):
        tv = V[T[s0:s0 + (1 << 20)]]                           # (n, 3, 3)
        e1, e2 = tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]
        flat = np.abs(e1[:, 0] * e2[:, 2] - e2[:, 0] * e1[:, 2]) > 1e-6
        x0 = np.floor(tv[:, :, 0].min(1) / SLOT).astype(np.int32) + offs_x
        x1 = np.floor(tv[:, :, 0].max(1) / SLOT).astype(np.int32) + offs_x
        z0 = np.floor(tv[:, :, 2].min(1) / SLOT).astype(np.int32) + offs_z
        z1 = np.floor(tv[:, :, 2].max(1) / SLOT).astype(np.int32) + offs_z
        del tv, e1, e2
        x0, z0 = np.maximum(x0, 0), np.maximum(z0, 0)
        x1, z1 = np.minimum(x1, size_x - 1), np.minimum(z1, size_z - 1)
        nx, nz = x1 - x0 + 1, z1 - z0 + 1
        tid = np.nonzero(flat & (nx > 0) & (nz > 0) & (nx * nz <= 4096))[0].astype(np.int32)
        cnt = (nx * nz)[tid]
        rep = np.repeat(np.arange(len(tid), dtype=np.int32), cnt)
        k = np.arange(len(rep), dtype=np.int32) - np.repeat((np.cumsum(cnt) - cnt).astype(np.int32), cnt)
        t_loc = tid[rep]
        del rep
        pc = (z0[t_loc] + k // nx[t_loc]) * size_x + x0[t_loc] + k % nx[t_loc]
        m = ok[pc]
        T_of.append(t_loc[m] + s0)
        PC.append(pc[m].astype(np.int32))
    t_of, pc = np.concatenate(T_of), np.concatenate(PC)
    del T_of, PC
    order = np.argsort(pc, kind="stable")
    t_of, pc = t_of[order], pc[order]
    del order
    start = np.searchsorted(pc, np.arange(ncell))
    count = np.searchsorted(pc, np.arange(ncell), "right") - start
    del pc
    # only the triangles that matter keep their geometry; t_of points into the compact arrays
    used, t_of = np.unique(t_of, return_inverse=True)
    t_of = t_of.astype(np.int32)
    tv = V[T[used]]
    del used
    A, E1, E2 = tv[:, 0], tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]
    del tv

    # ---- height of every point: the highest triangle under it within the cell's height range
    py = np.full(len(obj), -1e9, np.float32)
    det_all = E1[:, 0] * E2[:, 2] - E2[:, 0] * E1[:, 2]
    # chunks of points sized by point x triangle pairs (a few million), not by points: dense collision has
    # hundreds of triangles per cell
    pairs = np.cumsum(count[pcell])
    bounds = [0]
    while bounds[-1] < len(obj):
        base = pairs[bounds[-1] - 1] if bounds[-1] else 0
        bounds.append(max(bounds[-1] + 1, int(np.searchsorted(pairs, base + 4_000_000, "right"))))
    for s, e in zip(bounds, bounds[1:]):
        e = min(e, len(obj))
        cn = count[pcell[s:e]]
        tot = int(cn.sum())
        if not tot:
            continue
        pidx = np.repeat(np.arange(s, e), cn)
        kk = np.arange(tot) - np.repeat(np.cumsum(cn) - cn, cn)
        tri = t_of[np.repeat(start[pcell[s:e]], cn) + kk]
        det = det_all[tri]
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        qx, qz = px[pidx] - A[tri, 0], pz[pidx] - A[tri, 2]
        u = (qx * E2[tri, 2] - E2[tri, 0] * qz) / det
        v = (E1[tri, 0] * qz - qx * E1[tri, 2]) / det
        y = A[tri, 1] + u * E1[tri, 1] + v * E2[tri, 1]
        inside = (u >= 0) & (v >= 0) & (u + v <= 1) & (y <= y_hi[pcell[pidx]] + 1e-3)
        np.maximum.at(py, pidx[inside], y[inside].astype(np.float32))
    del A, E1, E2, det_all, t_of, start, count, pairs   # the collision is not needed any more
    m = py >= y_lo[pcell] - 0.01
    obj, px, py, pz = obj[m], px[m], py[m], pz[m]

    return _meshes(models, obj, px, py, pz, rng, nobj, candidates, keep)


def _meshes(models, obj, px, py, pz, rng, nobj, candidates, keep):
    """Placed details -> one mesh per model (random scale and yaw)."""
    meshes = []
    for oi, mdl in enumerate(models):
        sel = np.nonzero(obj == oi)[0]
        if not len(sel) or not len(mdl["idx"]):
            continue
        n, nvm = len(sel), len(mdl["pos"])
        scale = rng.uniform(mdl["smin"] * 0.5, max(mdl["smax"] * 0.9, mdl["smin"] * 0.5), n).astype(np.float32)
        yaw = rng.uniform(0, 2 * np.pi, n)
        cs, sn = np.cos(yaw).astype(np.float32), np.sin(yaw).astype(np.float32)
        lp = mdl["pos"][None] * scale[:, None, None]                     # (n, nvm, 3)
        pos = np.empty((n, nvm, 3), np.float32)
        pos[:, :, 0] = px[sel, None] + lp[:, :, 0] * cs[:, None] + lp[:, :, 2] * sn[:, None]
        pos[:, :, 1] = py[sel, None] + lp[:, :, 1]
        pos[:, :, 2] = pz[sel, None] - lp[:, :, 0] * sn[:, None] + lp[:, :, 2] * cs[:, None]
        nor = np.zeros((n * nvm, 3), np.float32)
        nor[:, 1] = 1
        idx = (mdl["idx"][None] + (np.arange(n) * nvm)[:, None]).reshape(-1, 3)
        light = np.zeros((n * nvm, 4), np.uint8)
        light[:, 3] = 170
        meshes.append({"pos": pos.reshape(-1, 3), "nor": nor, "uv": np.tile(mdl["uv"], (n, 1)), "idx": idx, "texture": mdl["texture"],
                       "shader": mdl["shader"] + " details", "light": light, "sun": np.full(n * nvm, 150, np.uint8), "grass": True})
    return meshes, {"models": nobj, "items": int(len(obj)), "candidates": candidates, "keep": keep,
                    "tris": sum(len(m["idx"]) for m in meshes)}
