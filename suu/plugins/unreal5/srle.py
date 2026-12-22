"""SRLEAsset (S.T.A.L.K.E.R. 2's own bitmaps: biomes, foliage and grass layers of the GSC foliage generator, the
regions map): a byte image cut into blocks of BlockSize pixels, row-major; each block u32 n, n values (u8),
u32 n, n run starts (u16, the first 0) - a value holds from its start to the next run's start."""
import struct

import numpy as np


class SrleError(ValueError):
    pass


def decode(u, start, sx, sy, block, count):
    """-> ((sy, sx) uint8, the end of the data)"""
    if sx * sy != block * count or block > 65536:
        raise SrleError("SRLE: size does not match the blocks")
    out = np.zeros((count, block), np.uint8)
    p = start
    for k in range(count):
        if p + 4 > len(u):
            raise SrleError("SRLE: data is cut")
        n, = struct.unpack_from("<I", u, p)
        p += 4
        if n > block or p + n + 4 > len(u):
            raise SrleError("SRLE: bad block")
        vals = np.frombuffer(u, np.uint8, n, p)
        p += n
        m, = struct.unpack_from("<I", u, p)
        p += 4
        if m != n or p + 2 * m > len(u):
            raise SrleError("SRLE: bad block")
        st = np.frombuffer(u, "<u2", m, p).astype(np.int64)
        p += 2 * m
        if n:
            if st[0] != 0 or (np.diff(st) <= 0).any() or st[-1] >= block:
                raise SrleError("SRLE: bad runs")
            out[k] = np.repeat(vals, np.diff(np.append(st, block)))
    return out.reshape(sy, sx), p


def read(g, name):
    """an SRLEAsset package -> (sy, sx) uint8 or None"""
    pk, _rd = g.package(name)
    if pk is None:
        return None
    e = next((x for x in pk.exports if g.class_name(x) == "SRLEAsset"), None)
    if e is None:
        return None
    p, r = g.read_props(pk, e)
    sx, sy, block, count = (int(p.get(k) or 0) for k in ("SizeX", "SizeY", "BlockSize", "BlocksCount"))
    data = pk.bytes[:e.offset + e.size]
    end = e.offset + e.size
    for s in [r.p] + list(range(r.p - 8, r.p + 64)):     # the blocks follow the properties (a few bytes after)
        try:
            img, q = decode(data, s, sx, sy, block, count)
        except SrleError:
            continue
        if q == end:
            return img
    return None
