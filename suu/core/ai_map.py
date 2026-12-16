"""level.ai: the AI grid (level graph) of a compiled level.

Header (hdrNODES): u32 version, u32 count, float cell size, float size_y, Fbox aabb, xrGUID (16 bytes) = 56 bytes.
A node (NodeCompressed, packed):
  * v8 (SoC) and v9 (CS): u8 links[12] (4 links of 23 bits, light in the top nibble of byte 11), u16 cover (4 x 4 bits),
    u16 plane (compressed normal), u8 position[5] (u24 packed x-z, u16 y) = 21 bytes;
  * v10 (CoP): the same with two covers (high, low) = 23 bytes.
The nodes are sorted by packed x-z: the engine finds a node under a point by binary search, so a node added anywhere
means renumbering, and every reference to a node (cross table, game graph, spawn objects, patrol paths) is remapped.
Links: 0 = -x, 1 = +z, 2 = +x, 3 = -z (packed x = x * row + z); 0x7fffff = none."""
import struct

import numpy as np

HDR = struct.Struct("<IIff6f16s")
NONE = 0x7FFFFF
EPS_L, EPS_S = 0.0001, 0.0000001
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))      # link index -> (dx, dz) in cells


class AIError(ValueError):
    pass


# ---- compressed normals (xrCore/_compressed_normal.cpp)
def _uv_table():
    idx = np.arange(0x2000)
    xb, yb = idx >> 7, idx & 0x7F
    flip = xb + yb >= 127
    xb, yb = np.where(flip, 127 - xb, xb), np.where(flip, 127 - yb, yb)
    return 1.0 / np.sqrt(xb.astype(np.float32) ** 2 + yb ** 2 + (126 - xb - yb) ** 2)


_UV = _uv_table().astype(np.float32)


def pv_decompress(m):
    m = np.asarray(m, np.uint16).astype(np.int64)
    xb, yb = (m & 0x1F80) >> 7, m & 0x7F
    flip = xb + yb >= 127
    xb, yb = np.where(flip, 127 - xb, xb), np.where(flip, 127 - yb, yb)
    adj = _UV[m & 0x1FFF]
    v = np.stack([adj * xb, adj * yb, adj * (126 - xb - yb)], -1).astype(np.float32)
    for bit, k in ((0x8000, 0), (0x4000, 1), (0x2000, 2)):
        v[:, k] = np.where(m & bit, -v[:, k], v[:, k])
    return v


def pv_compress(n):
    n = np.atleast_2d(np.asarray(n, np.float32))
    out = np.zeros(len(n), np.int64)
    a = np.abs(n)
    for bit, k in ((0x8000, 0), (0x4000, 1), (0x2000, 2)):
        out |= np.where(n[:, k] < 0, bit, 0)
    s = a.sum(1)
    zero = s < 1e-12
    w = 126.0 / np.where(zero, 1, s)
    xb = np.floor(a[:, 0] * w).astype(np.int64)
    yb = np.floor(a[:, 1] * w).astype(np.int64)
    hi = xb >= 64
    xb, yb = np.where(hi, 127 - xb, xb), np.where(hi, 127 - yb, yb)
    out |= (xb << 7) | yb
    out[zero] = 0
    return out.astype(np.uint16)


class LevelAI:
    def __init__(self, data):
        if len(data) < HDR.size:
            raise AIError("level.ai too short")
        v = HDR.unpack_from(data, 0)
        self.version, count, self.cell, self.size_y = v[0], v[1], v[2], v[3]
        self.lo, self.hi, self.guid = np.array(v[4:7], np.float32), np.array(v[7:10], np.float32), v[10]
        if self.version not in (8, 9, 10):
            raise AIError(f"level.ai version {self.version} is not supported")
        self.stride = 23 if self.version >= 10 else 21
        if HDR.size + count * self.stride > len(data):
            raise AIError("level.ai is cut")
        raw = np.frombuffer(data, np.uint8, count * self.stride, HDR.size).reshape(count, self.stride)
        self.row = int(np.floor((self.hi[2] - self.lo[2]) / self.cell + EPS_L + 1.5))
        self.columns = int(np.floor((self.hi[0] - self.lo[0]) / self.cell + EPS_L + 1.5))
        b = raw[:, :12].astype(np.uint64)
        # 96 bits of links little-endian: bits 0-22, 23-45, 46-68, 69-91, light 92-95
        lo64 = np.zeros(count, np.uint64)
        for i in range(8):
            lo64 |= b[:, i] << np.uint64(8 * i)
        hi32 = np.zeros(count, np.uint64)
        for i in range(4):
            hi32 |= b[:, 8 + i] << np.uint64(8 * i)
        m = np.uint64(NONE)
        self.links = np.stack([lo64 & m, (lo64 >> np.uint64(23)) & m,
                               ((lo64 >> np.uint64(46)) | (hi32 << np.uint64(18))) & m,
                               (hi32 >> np.uint64(5)) & m], 1).astype(np.int64)
        self.light = (raw[:, 11] >> 4).astype(np.uint8)
        q = 12
        ncov = 2 if self.version >= 10 else 1
        self.covers = [raw[:, q + 2 * i:q + 2 * i + 2].copy().view("<u2").ravel() for i in range(ncov)]
        q += 2 * ncov
        self.plane = raw[:, q:q + 2].copy().view("<u2").ravel()
        q += 2
        p = raw[:, q:q + 5]
        self.xz = (p[:, 0].astype(np.int64) | (p[:, 1].astype(np.int64) << 8) | (p[:, 2].astype(np.int64) << 16))
        self.y16 = p[:, 3].astype(np.int64) | (p[:, 4].astype(np.int64) << 8)

    # ---- geometry
    @property
    def count(self):
        return len(self.xz)

    def ix(self):
        return self.xz // self.row

    def iz(self):
        return self.xz % self.row

    def positions(self):
        if getattr(self, "_pos", None) is not None and len(self._pos) == self.count:
            return self._pos
        x = (self.ix() * self.cell + self.lo[0]).astype(np.float32)
        z = (self.iz() * self.cell + self.lo[2]).astype(np.float32)
        y = (self.y16.astype(np.float32) / 65535.0 * self.size_y + self.lo[1]).astype(np.float32)
        self._pos = np.stack([x, y, z], 1)
        return self._pos

    def normals(self):
        if getattr(self, "_nrm", None) is not None and len(self._nrm) == self.count:
            return self._nrm
        self._nrm = pv_decompress(self.plane)
        return self._nrm

    def _changed(self):
        self._pos = self._nrm = None

    def pack_y(self, y):
        return np.clip(np.floor(65535.0 * (np.asarray(y, np.float64) - self.lo[1]) / self.size_y + EPS_S), 0, 65535).astype(np.int64)

    def pack_xz(self, x, z):
        ix = np.floor((np.asarray(x, np.float64) - self.lo[0]) / self.cell + 0.5).astype(np.int64)
        iz = np.floor((np.asarray(z, np.float64) - self.lo[2]) / self.cell + 0.5).astype(np.int64)
        return ix * self.row + iz

    def plane_y(self, ids, x, z):
        """Height of the nodes' planes at (x, z)."""
        ids = np.asarray(ids)
        p = self.positions()[ids]
        n = self.normals()[ids]
        d = -(n * p).sum(1)
        return -(n[:, 0] * x + n[:, 2] * z + d) / np.where(np.abs(n[:, 1]) < 1e-6, 1e-6, n[:, 1])

    def vertex_id(self, pos):
        """The node under a point, as CLevelGraph::vertex_id: the cell's nodes, the nearest plane below (else above)."""
        x, y, z = pos
        key = int(self.pack_xz(x, z))
        a = int(np.searchsorted(self.xz, key, "left"))
        b = int(np.searchsorted(self.xz, key, "right"))
        if a == b:
            return -1
        ids = np.arange(a, b)
        ys = self.plane_y(ids, x, z)
        below = ys <= y + 1e-4
        if below.any():
            return int(ids[below][np.argmax(ys[below])])
        return int(ids[np.argmin(ys)])

    def nearest_vertex(self, pos, radius=10.0):
        """A node near a point when none is under it (the nearest by distance within radius)."""
        v = self.vertex_id(pos)
        if v >= 0:
            return v
        P = self.positions()
        d = ((P - np.asarray(pos, np.float32)) ** 2).sum(1)
        k = int(np.argmin(d))
        return k if d[k] <= radius * radius else -1

    # ---- writing
    def to_bytes(self):
        n = self.count
        out = np.zeros((n, self.stride), np.uint8)
        L = np.where(self.links < 0, NONE, self.links).astype(np.uint64) & np.uint64(NONE)
        lo64 = L[:, 0] | (L[:, 1] << np.uint64(23)) | (L[:, 2] << np.uint64(46))
        hi32 = (L[:, 2] >> np.uint64(18)) | (L[:, 3] << np.uint64(5)) | (self.light.astype(np.uint64) << np.uint64(28))
        for i in range(8):
            out[:, i] = ((lo64 >> np.uint64(8 * i)) & np.uint64(0xFF)).astype(np.uint8)
        for i in range(4):
            out[:, 8 + i] = ((hi32 >> np.uint64(8 * i)) & np.uint64(0xFF)).astype(np.uint8)
        q = 12
        for c in self.covers:
            out[:, q:q + 2] = np.asarray(c, "<u2").view(np.uint8).reshape(n, 2)
            q += 2
        out[:, q:q + 2] = np.asarray(self.plane, "<u2").view(np.uint8).reshape(n, 2)
        q += 2
        out[:, q] = self.xz & 0xFF
        out[:, q + 1] = (self.xz >> 8) & 0xFF
        out[:, q + 2] = (self.xz >> 16) & 0xFF
        out[:, q + 3] = self.y16 & 0xFF
        out[:, q + 4] = (self.y16 >> 8) & 0xFF
        hdr = HDR.pack(self.version, n, self.cell, self.size_y, *self.lo, *self.hi, self.guid)
        return hdr + out.tobytes()

    def subset(self, keep):
        """Drop nodes (keep: bool mask) -> old id -> new id map (-1 for dropped); links to dropped nodes are cut."""
        self._changed()
        new = np.full(self.count + 1, -1, np.int64)
        new[np.nonzero(keep)[0]] = np.arange(int(keep.sum()))
        L = self.links[keep]
        L = np.where(L == NONE, -1, L)
        L = np.where(L >= 0, new[np.clip(L, 0, self.count)], -1)
        self.links = np.where(L < 0, NONE, L)
        self.light = self.light[keep]
        self.covers = [c[keep] for c in self.covers]
        self.plane, self.xz, self.y16 = self.plane[keep], self.xz[keep], self.y16[keep]
        return new[:-1]

    def append(self, xz, y16, plane, light, covers, links):
        """New nodes at the end (links: (n, 4) ids in the final numbering of this array, -1 none)."""
        self._changed()
        self.xz = np.concatenate([self.xz, xz])
        self.y16 = np.concatenate([self.y16, y16])
        self.plane = np.concatenate([self.plane, plane]).astype(np.uint16)
        self.light = np.concatenate([self.light, light]).astype(np.uint8)
        self.covers = [np.concatenate([c, cv]).astype(np.uint16) for c, cv in zip(self.covers, covers)]
        self.links = np.concatenate([self.links, np.where(links < 0, NONE, links)])

    def sort(self):
        """Back to the engine's order (stable by packed x-z) -> old id -> new id."""
        self._changed()
        order = np.argsort(self.xz, kind="stable")
        new = np.empty(len(order), np.int64)
        new[order] = np.arange(len(order))
        L = self.links[order]
        self.links = np.where(L == NONE, NONE, new[np.clip(L, 0, len(order) - 1)])
        self.light = self.light[order]
        self.covers = [c[order] for c in self.covers]
        self.plane, self.xz, self.y16 = self.plane[order], self.xz[order], self.y16[order]
        return new
