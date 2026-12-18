"""Editing texels of a level's lightmaps (levels/<name>/lmap#N_1.dds and _2.dds) in place.

xrLC writes (Lightmap.cpp, lm_layer::Pack / Pack_hemi, legacy layout): _1 = static light rgb + sun in alpha,
_2 = hemisphere as grey rgb + sun in alpha; DXT5 (or plain 32-bit RGBA from newer builders), no mip maps. Only the
4x4 blocks holding changed texels are encoded again: in _1 just the alpha half of the block (the colour stays bit for
bit), in _2 both halves."""
import struct

import numpy as np

from . import dds


class LmapError(ValueError):
    pass


def _alpha_pal(hi, lo):
    return np.array([hi, lo] + [((7 - i) * hi + i * lo) // 7 for i in range(1, 7)], np.int32)


def _encode_alpha(a, old=None):
    """16 alpha values -> 8 bytes (8-value mode); the old block's end points are kept when they fit as well."""
    a = np.asarray(a, np.int32)
    cands = [(int(a.max()), int(a.min()))]
    if old is not None and old[0] > old[1]:
        cands.append((old[0], old[1]))
    best = None
    for hi, lo in cands:
        if hi == lo:
            err, idx = int(((a - hi) ** 2).sum()), np.zeros(16, np.int64)
        else:
            pal = _alpha_pal(hi, lo)
            d = np.abs(a[:, None] - pal[None])
            idx = d.argmin(1)
            err = int((d.min(1) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, hi, lo, idx)
    _e, hi, lo, idx = best
    bits = 0
    for i, v in enumerate(idx.tolist()):
        bits |= v << (3 * i)
    return bytes([hi, lo]) + bits.to_bytes(6, "little")


def _to565(c):
    r, g, b = (int(x) for x in c)
    return ((r * 31 + 127) // 255) << 11 | ((g * 63 + 127) // 255) << 5 | ((b * 31 + 127) // 255)


def _from565(v):
    r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
    return np.array([(r * 527 + 23) >> 6, (g * 259 + 33) >> 6, (b * 527 + 23) >> 6], np.int32)


def _encode_color(rgb, old=None):
    """16 rgb values -> 8 bytes (4-colour mode): end points by brightness, or the old block's when they fit better."""
    rgb = np.asarray(rgb, np.int32)
    lum = rgb @ np.array([3, 6, 1])
    cands = [(_to565(rgb[lum.argmax()]), _to565(rgb[lum.argmin()]))]
    if old is not None:
        cands.append(old)
    best = None
    for c0, c1 in cands:
        if c0 < c1:
            c0, c1 = c1, c0
        p0, p1 = _from565(c0), _from565(c1)
        if c0 == c1:
            pal = np.stack([p0, p0, p0, p0])
        else:
            pal = np.stack([p0, p1, (2 * p0 + p1 + 1) // 3, (p0 + 2 * p1 + 1) // 3])
        d = ((rgb[:, None, :] - pal[None]) ** 2).sum(2)
        idx = d.argmin(1)
        err = int(d.min(1).sum())
        if best is None or err < best[0]:
            best = (err, c0, c1, idx)
    _e, c0, c1, idx = best
    bits = 0
    if c0 != c1:
        for i, v in enumerate(idx.tolist()):
            bits |= v << (2 * i)
    return struct.pack("<HHI", c0, c1, bits)


class Lmap:
    def __init__(self, data):
        if len(data) < 128 or data[:4] != b"DDS ":
            raise LmapError("not a DDS file")
        self.data = bytearray(data)
        self.h, self.w = struct.unpack_from("<II", data, 12)
        self.fourcc = bytes(data[84:88])
        self.bits = struct.unpack_from("<I", data, 88)[0]
        if self.fourcc == b"DXT5":
            self.kind = "dxt5"
        elif self.fourcc == b"\0\0\0\0" and self.bits == 32:
            self.kind = "rgba"
            self.masks = struct.unpack_from("<4I", data, 92)
        else:
            raise LmapError(f"lightmap format {self.fourcc!r} is not supported")
        w, h, rgba, _i = dds.decode(bytes(data))
        self.px = np.frombuffer(rgba, np.uint8).reshape(h, w, 4).astype(np.int32)     # (h, w, 4) rgba
        self.touched = set()

    def set(self, ys, xs, rgb=None, alpha=None):
        """Texels (ys, xs) get rgb (n, 3) and/or alpha (n,)."""
        ys, xs = np.asarray(ys, np.int64), np.asarray(xs, np.int64)
        if rgb is not None:
            self.px[ys, xs, :3] = np.clip(rgb, 0, 255)
        if alpha is not None:
            self.px[ys, xs, 3] = np.clip(alpha, 0, 255)
        self.touched |= set(zip((ys // 4).tolist(), (xs // 4).tolist()))
        self._rgb_changed = getattr(self, "_rgb_changed", False) or rgb is not None

    def to_bytes(self):
        out = self.data
        if self.kind == "rgba":
            sh = [((m & -m).bit_length() - 1) if m else None for m in self.masks]
            px = self.px.astype(np.uint32)
            word = np.zeros(px.shape[:2], np.uint32)
            for c, s in enumerate(sh):
                if s is not None:
                    word |= (px[:, :, c] & 255) << np.uint32(s)
            out[128:128 + self.w * self.h * 4] = word.astype("<u4").tobytes()
            return bytes(out)
        bw = (self.w + 3) // 4
        for by, bx in self.touched:
            blk = self.px[by * 4:by * 4 + 4, bx * 4:bx * 4 + 4]
            if blk.shape[:2] != (4, 4):
                continue
            o = 128 + (by * bw + bx) * 16
            out[o:o + 8] = _encode_alpha(blk[:, :, 3].reshape(-1), (out[o], out[o + 1]))
            if getattr(self, "_rgb_changed", False):
                out[o + 8:o + 16] = _encode_color(blk[:, :, :3].reshape(-1, 3), struct.unpack_from("<HH", out, o + 8))
        return bytes(out)


def raster(uv, tris, w, h, pad=1.5):
    """Texels covered by triangles in lightmap space (uv in 0..1), a little past their edges (the borders xrLC
    dilates). -> (ys, xs, triangle, barycentric (n, 3))"""
    Y, X, T, B = [], [], [], []
    px = np.asarray(uv, np.float64) * [w, h]
    for t, (a, b, c) in enumerate(np.asarray(tris, np.int64)):
        A, Bv, C = px[a], px[b], px[c]
        lo = np.floor(np.minimum(np.minimum(A, Bv), C) - pad).astype(int)
        hi = np.ceil(np.maximum(np.maximum(A, Bv), C) + pad).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [w - 1, h - 1])
        if (hi < lo).any():
            continue
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        P = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
        v0, v1 = Bv - A, C - A
        d = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(d) < 1e-12:
            continue
        q = P - A
        u = (q[:, 0] * v1[1] - q[:, 1] * v1[0]) / d
        v = (v0[0] * q[:, 1] - v0[1] * q[:, 0]) / d
        bary = np.stack([1 - u - v, u, v], 1)
        # texels inside, or within pad of an edge (clamped onto the triangle)
        inside = (bary >= 0).all(1)
        near = ~inside
        if near.any():
            cl = np.clip(bary[near], 0, None)
            cl /= np.maximum(cl.sum(1, keepdims=True), 1e-9)
            pts = cl @ np.stack([A, Bv, C])
            ok = np.linalg.norm(pts - P[near], axis=1) <= pad
            bary[near] = cl
            inside[np.nonzero(near)[0][ok]] = True
        sel = np.nonzero(inside)[0]
        if not len(sel):
            continue
        Y.append(ys.ravel()[sel])
        X.append(xs.ravel()[sel])
        T.append(np.full(len(sel), t))
        B.append(bary[sel])
    if not Y:
        z = np.zeros(0, np.int64)
        return z, z, z, np.zeros((0, 3))
    Y, X, T, B = np.concatenate(Y), np.concatenate(X), np.concatenate(T), np.concatenate(B)
    # a texel shared by triangles: the first keeps it
    key = Y * w + X
    _u, first = np.unique(key, return_index=True)
    return Y[first], X[first], T[first], B[first]
