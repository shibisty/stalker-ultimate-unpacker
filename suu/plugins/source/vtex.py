"""Source 2 textures (vtex_c) -> DDS: the DATA block's header, then the mips after the resource (smallest first,
each LZ4-packed when the COMPRESSED_MIP_SIZE extra data says so). The first face / slice is kept; mips are reordered
largest first and those above MAX_SIDE dropped. After gmvjs source2 texture.ts."""
import struct

from .resource import Resource
from .s2codec import lz4_block

DXT1, DXT5, I8, RGBA, BC6H, BC7, ATI2N, IA88, ATI1N, BGRA, R8 = 1, 2, 3, 4, 19, 20, 21, 22, 27, 28, 33
BLOCK = {DXT1: 8, DXT5: 16, I8: 1, RGBA: 4, BC6H: 16, BC7: 16, ATI2N: 16, IA88: 2, ATI1N: 8, BGRA: 4, R8: 1}
COMPRESSED = {DXT1, DXT5, BC6H, BC7, ATI2N, ATI1N}
CUBE = 1 << 4
MAX_SIDE = 2048
FOURCC = {DXT1: b"DXT1", DXT5: b"DXT5", ATI1N: b"ATI1", ATI2N: b"ATI2"}


class VtexError(ValueError):
    pass


def _bytes(fmt, w, h, faces=1):
    if fmt in COMPRESSED:
        return max(1, (w + 3) >> 2) * max(1, (h + 3) >> 2) * BLOCK[fmt] * faces
    return w * h * BLOCK[fmt] * faces


def info(u):
    r = u if isinstance(u, Resource) else Resource(u)
    b = r.block("DATA")
    if b is None:
        raise VtexError("vtex: no DATA block")
    o = b[1]
    ver, flags = struct.unpack_from("<HH", r.u, o)
    if ver != 1:
        raise VtexError(f"vtex: version {ver}")
    w, h, depth = struct.unpack_from("<HHH", r.u, o + 20)
    fmt, mips = r.u[o + 26], max(1, r.u[o + 27])
    comp = None
    ex_off = o + 32 + struct.unpack_from("<I", r.u, o + 32)[0]
    ex_n = struct.unpack_from("<I", r.u, o + 36)[0]
    for i in range(ex_n if ex_n < 16 else 0):
        e = ex_off + i * 12
        t = struct.unpack_from("<I", r.u, e)[0]
        d = e + 4 + struct.unpack_from("<I", r.u, e + 4)[0]
        if t == 4:
            method = struct.unpack_from("<I", r.u, d)[0]
            lst = d + 4 + struct.unpack_from("<I", r.u, d + 4)[0]
            n = struct.unpack_from("<I", r.u, d + 8)[0]
            if method == 1:
                comp = list(struct.unpack_from(f"<{n}i", r.u, lst))
            elif method == 2:
                raise VtexError("vtex: ZSTD mips")
    return {"res": r, "width": w, "height": h, "depth": max(1, depth), "format": fmt, "mips": mips, "flags": flags,
            "comp": comp, "data_end": b[1] + b[2]}


def mips_of(u, max_side=MAX_SIDE):
    """-> (info, [(w, h, bytes of the first face)] largest first)"""
    i = info(u)
    fmt, W, H = i["format"], i["width"], i["height"]
    if fmt not in BLOCK:
        raise VtexError(f"vtex: format {fmt}")
    faces = (6 if i["flags"] & CUBE else 1) * i["depth"]
    src = i["res"].u
    p = i["data_end"]
    comp = i["comp"]
    out = []
    for m in range(i["mips"] - 1, -1, -1):
        w, h = max(1, W >> m), max(1, H >> m)
        size = _bytes(fmt, w, h, faces)
        stored = comp[m] if comp and m < len(comp) and comp[m] < size else size
        if max(w, h) <= max_side or m == i["mips"] - 1:
            if stored < size:
                data = bytes(lz4_block(src[p:p + stored], size))
            else:
                data = src[p:p + size]
            one = _bytes(fmt, w, h)
            if len(data) < one:
                raise VtexError("vtex: data cut")
            out.append((w, h, data[:one]))
        p += stored
    out.reverse()
    # keep largest <= max_side first
    while len(out) > 1 and max(out[0][0], out[0][1]) > max_side:
        out.pop(0)
    return i, out


def to_dds(u, max_side=MAX_SIDE):
    """vtex_c bytes -> (DDS bytes, format); DXT / ATI as they are, BC7 in a DX10 header, RGBA / BGRA / I8 as 32-bit
    RGBA; BC6H (HDR sky) is not taken"""
    i, mm = mips_of(u, max_side)
    fmt = i["format"]
    if fmt == BC6H:
        raise VtexError("vtex: HDR (BC6H)")
    w, h = mm[0][0], mm[0][1]
    dx10 = b""
    if fmt in FOURCC:
        pf = struct.pack("<II4sIIIII", 32, 0x4, FOURCC[fmt], 0, 0, 0, 0, 0)
        body = b"".join(m[2] for m in mm)
        pitch = len(mm[0][2])
        flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    elif fmt == BC7:
        pf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
        dx10 = struct.pack("<IIIII", 98, 3, 0, 1, 0)
        body = b"".join(m[2] for m in mm)
        pitch = len(mm[0][2])
        flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    else:
        import numpy as np
        conv = []
        for mw, mh, d in mm:
            a = np.frombuffer(d, np.uint8)
            if fmt in (RGBA, BGRA):
                px = a[:mw * mh * 4].reshape(-1, 4)
                if fmt == BGRA:
                    px = px[:, [2, 1, 0, 3]]
            elif fmt in (I8, R8):
                v = a[:mw * mh]
                px = np.stack([v, v, v, np.full_like(v, 255)], 1)
            elif fmt == IA88:
                v = a[:mw * mh * 2].reshape(-1, 2)
                px = np.stack([v[:, 0], v[:, 0], v[:, 0], v[:, 1]], 1)
            else:
                raise VtexError(f"vtex: format {fmt}")
            conv.append(np.ascontiguousarray(px, np.uint8).tobytes())
        pf = struct.pack("<II4sIIIII", 32, 0x41, b"\0\0\0\0", 32, 0xFF, 0xFF00, 0xFF0000, 0xFF000000)
        body = b"".join(conv)
        pitch = w * 4
        flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x20000
    hdr = struct.pack("<4sIIIIIII44x", b"DDS ", 124, flags, h, w, pitch, 0, len(mm))
    caps = struct.pack("<IIII4x", 0x1000 | 0x8 | 0x400000 if len(mm) > 1 else 0x1000, 0, 0, 0)
    return hdr + pf + caps + dx10 + body, fmt
