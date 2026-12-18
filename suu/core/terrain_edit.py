"""Terrain and grass edited with brushes in the SDK scene.

Terrain: strokes (raise / lower / flatten, a round brush with a soft edge) on the terrain objects' vertices. They are
kept as a list and played again on the .object file when the scene is saved (every stroke is a function of the
vertex's place, so the same list gives the same ground), the normals of the changed meshes computed again.

Grass (level.details, version 3: a grid of 2 x 2 m slots, each with up to 4 detail models and a 4-corner density of
each, and the height range the engine looks for the ground in): strokes that take the grass out of the slots under
the brush or plant one model there; after the terrain changed, the slots under it get the new height range, or the
engine would not find the ground to put the grass on."""
import struct

import numpy as np

from . import sdk

MODES = ("raise", "lower", "flatten", "grass_erase", "grass_paint")
SLOT = 2.0


def falloff(d, r):
    """1 in the middle, 0 at the edge, smooth."""
    x = np.clip(1.0 - (d / max(r, 1e-6)) ** 2, 0.0, 1.0)
    return x * x


def apply_strokes(P, strokes):
    """World points P (n, 3) after the terrain strokes [{"mode", "at" (3), "r", "s", "y"}] in order. -> new P"""
    P = np.array(P, np.float64)
    for st in strokes:
        if st["mode"] not in ("raise", "lower", "flatten"):
            continue
        c = np.asarray(st["at"], np.float64)
        d = np.hypot(P[:, 0] - c[0], P[:, 2] - c[2])
        near = d < st["r"]
        if not near.any():
            continue
        w = falloff(d[near], st["r"])
        if st["mode"] == "raise":
            P[near, 1] += st["s"] * w
        elif st["mode"] == "lower":
            P[near, 1] -= st["s"] * w
        else:
            P[near, 1] += (st["y"] - P[near, 1]) * np.clip(st["s"] * w, 0.0, 1.0)
    return P


def patch_object(data, M, strokes):
    """An .object file with the strokes played on its vertices (placed with M); bounding boxes and the normals
    (IX-Ray: per face corner, x and z negated) follow. -> bytes"""
    buf = bytearray(data)
    M = np.asarray(M, np.float64)
    R, t = M[:3, :3], M[3, :3]
    Ri = np.linalg.inv(R)
    top = sdk.chunks(buf)
    o, s = top[sdk.EOBJ_BODY]
    body = sdk.chunks(buf, o, o + s)
    mo, ms = body[sdk.EOBJ_MESHES]
    for _cid, (mo2, ms2) in sorted(((c, v) for c, v in sdk.chunks(buf, mo, mo + ms).items()), key=lambda kv: kv[1][0]):
        mc = sdk.chunks(buf, mo2, mo2 + ms2)
        if sdk.EMESH["verts"] not in mc:
            continue
        vo, _vs = mc[sdk.EMESH["verts"]]
        n = struct.unpack_from("<I", buf, vo)[0]
        loc = np.frombuffer(bytes(buf[vo + 4:vo + 4 + n * 12]), "<f4").reshape(n, 3).astype(np.float64)
        W = loc @ R + t
        W2 = apply_strokes(W, strokes)
        if np.array_equal(W2, W):
            continue
        new = ((W2 - t) @ Ri).astype("<f4")
        buf[vo + 4:vo + 4 + n * 12] = new.tobytes()
        if sdk.EMESH["bbox"] in mc:
            bo, _bs = mc[sdk.EMESH["bbox"]]
            struct.pack_into("<6f", buf, bo, *new.min(0), *new.max(0))
        if sdk.EMESH["faces"] in mc and sdk.EMESH["normals"] in mc:
            fo, _fs = mc[sdk.EMESH["faces"]]
            nf = struct.unpack_from("<I", buf, fo)[0]
            F = np.frombuffer(bytes(buf[fo + 4:fo + 4 + nf * 24]), sdk.FACE)
            idx = np.stack([F["p0"], F["p1"], F["p2"]], 1).astype(np.int64)
            no, ns = mc[sdk.EMESH["normals"]]
            if ns == nf * 36 and len(idx) and idx.max() < n:
                V = new.astype(np.float64)
                fn = np.cross(V[idx[:, 1]] - V[idx[:, 0]], V[idx[:, 2]] - V[idx[:, 0]])
                vn = np.zeros((n, 3))
                for k in range(3):
                    np.add.at(vn, idx[:, k], fn)
                vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
                old = np.frombuffer(bytes(buf[no:no + ns]), "<f4").reshape(-1, 3).copy()
                moved = np.any(np.abs(new.astype(np.float64) - loc) > 1e-6, axis=1)
                corner = vn[idx.reshape(-1)].astype("<f4")
                corner[:, 0] *= -1
                corner[:, 2] *= -1
                touched = moved[idx.reshape(-1)] | np.repeat(moved[idx].any(1), 3)
                old[touched] = corner[touched]
                buf[no:no + ns] = old.astype("<f4").tobytes()
    return bytes(buf)


# ---- level.details
def _slots(details):
    from .details import _chunks
    c = _chunks(details)
    version, _n, offs_x, offs_z, size_x, size_z = struct.unpack_from("<2I2i2I", c[0], 0)
    return c, version, offs_x, offs_z, size_x, size_z


def slot_points(details):
    """The grass map for the view: (slot centres (n, 3), total density 0..1 (n,)) of the slots that have grass or a
    ground range."""
    c, version, ox, oz, sx, sz = _slots(details)
    if version != 3:
        return np.zeros((0, 3)), np.zeros(0)
    n = sx * sz
    sl = np.frombuffer(c[2], "<u4", n * 4).reshape(n, 4)
    pal = np.frombuffer(c[2], "<u2", n * 8).reshape(n, 8)[:, 4:8].astype(np.int64)
    a = sl[:, 0]
    ylo = (a & 0xFFF).astype(np.float64) * 0.2 - 200
    yhi = ylo + ((a >> 12) & 0xFF).astype(np.float64) * 0.1
    dens = np.zeros(n)
    for j in range(4):
        for k in range(4):
            dens += (pal[:, j] >> (4 * k)) & 15
    keep = np.nonzero((dens > 0))[0]
    i = keep
    x = ((i % sx) - ox) * SLOT + SLOT / 2
    z = ((i // sx) - oz) * SLOT + SLOT / 2
    return np.stack([x, yhi[i], z], 1), np.clip(dens[i] / 60.0, 0, 1)


def apply_details(details, strokes, heights=None):
    """level.details with the grass strokes played, and (heights: fn(x (n,), z (n,)) -> (lo, hi) of the ground in
    each 2 x 2 m slot, or None where unknown) the slots under the terrain strokes given the new ground range.
    -> bytes"""
    c, version, ox, oz, sx, sz = _slots(details)
    if version != 3:
        raise ValueError(f"level.details version {version}: only version 3 can be edited")
    n = sx * sz
    slots = bytearray(c[2])
    sl = np.frombuffer(slots, "<u4", n * 4).reshape(n, 4).copy()
    pal = np.frombuffer(slots, "<u2", n * 8).reshape(n, 8).copy()
    cx = ((np.arange(n) % sx) - ox) * SLOT + SLOT / 2
    cz = ((np.arange(n) // sx) - oz) * SLOT + SLOT / 2
    terrain_touch = np.zeros(n, bool)
    for st in strokes:
        cc = np.asarray(st["at"], np.float64)
        d = np.hypot(cx - cc[0], cz - cc[2])
        near = np.nonzero(d < st["r"] + SLOT * 0.71)[0]
        if not len(near):
            continue
        if st["mode"] in ("raise", "lower", "flatten"):
            terrain_touch[near] = True
            continue
        w = falloff(np.maximum(d[near] - SLOT * 0.5, 0), st["r"])
        if st["mode"] == "grass_erase":
            keep = (1.0 - np.clip(st["s"] * w * 4, 0, 1))
            for j in range(4):
                p = pal[near, 4 + j].astype(np.int64)
                nib = np.stack([(p >> (4 * k)) & 15 for k in range(4)], 1)
                nib = np.floor(nib * keep[:, None]).astype(np.int64)
                pal[near, 4 + j] = sum(nib[:, k] << (4 * k) for k in range(4)).astype(np.uint16)
        else:                                       # plant model st["model"]
            m = int(st.get("model", 0)) & 63
            target = np.clip(np.round(15 * np.clip(st["s"] * w * 4, 0, 1)), 0, 15).astype(np.int64)
            a, b = sl[near, 0].astype(np.int64), sl[near, 1].astype(np.int64)
            ids = np.stack([(a >> 20) & 63, (a >> 26) & 63, b & 63, (b >> 6) & 63], 1)
            tot = np.stack([sum(((pal[near, 4 + j].astype(np.int64) >> (4 * k)) & 15) for k in range(4))
                            for j in range(4)], 1)
            for r_, s_ in enumerate(near):
                hit = np.nonzero(ids[r_] == m)[0]
                j = int(hit[0]) if len(hit) else int(tot[r_].argmin())
                if not len(hit):                    # the emptiest layer becomes this model
                    if j == 0:
                        a[r_] = (a[r_] & ~(63 << 20)) | (m << 20)
                    elif j == 1:
                        a[r_] = (a[r_] & ~(63 << 26)) | (m << 26)
                    elif j == 2:
                        b[r_] = (b[r_] & ~63) | m
                    else:
                        b[r_] = (b[r_] & ~(63 << 6)) | (m << 6)
                    pal[s_, 4 + j] = 0
                p = int(pal[s_, 4 + j])
                nib = [max((p >> (4 * k)) & 15, int(target[r_])) for k in range(4)]
                pal[s_, 4 + j] = sum(v << (4 * k) for k, v in enumerate(nib))
            sl[near, 0] = (a & 0xFFFFFFFF).astype(np.uint32)
            sl[near, 1] = (b & 0xFFFFFFFF).astype(np.uint32)
    if heights is not None and terrain_touch.any():
        ids_ = np.nonzero(terrain_touch)[0]
        lo, hi = heights(cx[ids_], cz[ids_])
        ok = np.isfinite(lo) & np.isfinite(hi)
        ids_, lo, hi = ids_[ok], lo[ok] - 0.3, hi[ok] + 0.3
        base = np.clip(np.floor((lo + 200) / 0.2), 0, 4095).astype(np.int64)
        h = np.clip(np.ceil((hi - (base * 0.2 - 200)) / 0.1), 0, 255).astype(np.int64)
        a = sl[ids_, 0].astype(np.int64)
        a = (a & ~0xFFFFF) | base | (h << 12)
        sl[ids_, 0] = (a & 0xFFFFFFFF).astype(np.uint32)
    slots_b = bytearray(sl.tobytes())
    v8 = np.frombuffer(slots_b, "<u2").reshape(n, 8).copy()
    v8[:, 4:8] = pal[:, 4:8]
    new2 = v8.tobytes() + bytes(slots[n * 16:])
    # chunks again: 0 header, 1 models, 2 slots (the rest as they were)
    res, p = [], 0
    while p + 8 <= len(details):
        cid, size = struct.unpack_from("<II", details, p)
        payload = details[p + 8:p + 8 + size]
        if cid & 0x7FFFFFFF == 2:
            payload = new2
            res.append(struct.pack("<II", cid & 0x7FFFFFFF, len(payload)) + payload)
        else:
            res.append(details[p:p + 8 + size])
        p += 8 + size
    return b"".join(res)


def ground_heights(points, slot=SLOT):
    """Terrain points (n, 3) -> fn(x, z) giving each slot's lowest and highest ground (NaN where none)."""
    P = np.asarray(points, np.float64)
    if not len(P):
        return lambda x, z: (np.full(len(x), np.nan), np.full(len(x), np.nan))
    kx = np.floor(P[:, 0] / slot).astype(np.int64)
    kz = np.floor(P[:, 2] / slot).astype(np.int64)
    key = kx * 1_000_003 + kz
    order = np.argsort(key)
    key, y = key[order], P[order, 1]
    u, st = np.unique(key, return_index=True)
    lo = np.minimum.reduceat(y, st)
    hi = np.maximum.reduceat(y, st)

    def fn(x, z):
        k = np.floor((np.asarray(x) - slot / 2) / slot + 0.5).astype(np.int64) * 1_000_003 + \
            np.floor((np.asarray(z) - slot / 2) / slot + 0.5).astype(np.int64)
        i = np.searchsorted(u, k)
        i = np.clip(i, 0, len(u) - 1)
        ok = u[i] == k
        return np.where(ok, lo[i], np.nan), np.where(ok, hi[i], np.nan)
    return fn
