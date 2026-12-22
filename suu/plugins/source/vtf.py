"""VTF (Source 1 textures) -> DDS: DXT1/3/5 copied with their mips (VTF keeps them smallest first, DDS largest
first), the first frame and face; other formats decoded and made DXT5 (core.dxt). After gmvjs source1 vtf.ts."""
import struct

import numpy as np

DXT = {13: (b"DXT1", 8), 15: (b"DXT5", 16), 14: (b"DXT3", 16), 20: (b"DXT1", 8)}   # 20: DXT1 with one-bit alpha
BYTES = {0: 4, 1: 4, 2: 3, 3: 3, 4: 2, 5: 1, 6: 2, 7: 1, 8: 1, 11: 4, 12: 4, 16: 4, 17: 2, 21: 2, 22: 2, 24: 8}


class VTFError(ValueError):
    pass


def _size(fmt, w, h):
    if fmt in DXT:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * DXT[fmt][1]
    if fmt not in BYTES:
        raise VTFError(f"VTF format {fmt}")
    return w * h * BYTES[fmt]


def info(u):
    if len(u) < 64 or u[:4] != b"VTF\0":
        raise VTFError("not a VTF")
    vmaj, vmin, hsize = struct.unpack_from("<III", u, 4)
    w, h, flags, frames, first = struct.unpack_from("<HHIHH", u, 16)
    fmt = struct.unpack_from("<i", u, 52)[0]
    mips = u[56] or 1
    lofmt = struct.unpack_from("<i", u, 57)[0]
    lw, lh = u[61], u[62]
    depth = struct.unpack_from("<H", u, 63)[0] if (vmaj, vmin) >= (7, 2) else 1
    return {"w": w, "h": h, "flags": flags, "frames": frames or 1, "fmt": fmt, "mips": mips, "lofmt": lofmt,
            "lw": lw, "lh": lh, "hsize": hsize, "version": (vmaj, vmin), "depth": depth or 1}


def _data_start(u, i):
    """where the high-res image data begins (7.3+: the resource directory names it)"""
    if i["version"] >= (7, 3):
        n = struct.unpack_from("<I", u, 68)[0]
        for k in range(n):
            tag, _fl, off = struct.unpack_from("<3sBI", u, 80 + k * 8)
            if tag == b"\x30\0\0":
                return off
    p = i["hsize"]
    if i["lofmt"] >= 0 and i["lw"] and i["lh"]:
        p += _size(i["lofmt"], i["lw"], i["lh"])
    return p


def _levels(u, i):
    """-> [(w, h, offset of frame 0 face 0)] largest first"""
    faces = 6 if i["flags"] & 0x4000 else 1
    p = _data_start(u, i)
    out = []
    for m in range(i["mips"] - 1, -1, -1):
        w, h = max(1, i["w"] >> m), max(1, i["h"] >> m)
        out.append((w, h, p))
        p += _size(i["fmt"], w, h) * i["frames"] * faces * i["depth"]
    return out[::-1]


def _rgba(u, fmt, w, h, p):
    n = w * h
    b = np.frombuffer(u, np.uint8, n * BYTES[fmt], p)
    out = np.full((n, 4), 255, np.uint8)
    if fmt in (0, 1, 11, 12):
        b = b.reshape(n, 4)
        order = {0: (0, 1, 2, 3), 1: (3, 2, 1, 0), 11: (1, 2, 3, 0), 12: (2, 1, 0, 3)}[fmt]
        out[:] = b[:, order]
    elif fmt in (2, 3, 16):
        b = b.reshape(n, 3)
        out[:, :3] = b if fmt == 2 else b[:, ::-1]
    elif fmt in (5, 7):
        out[:, :3] = b[:, None]
    elif fmt == 8:
        out[:, 3] = b
    elif fmt == 6:
        b = b.reshape(n, 2)
        out[:, :3] = b[:, :1]
        out[:, 3] = b[:, 1]
    elif fmt in (4, 17):
        v = np.frombuffer(u, "<u2", n, p).astype(np.int32)
        r, g, bl = (v >> 11) * 255 // 31, ((v >> 5) & 63) * 255 // 63, (v & 31) * 255 // 31
        out[:, 0], out[:, 1], out[:, 2] = (r, g, bl) if fmt == 4 else (bl, g, r)
    elif fmt == 24:                                  # RGBA16161616F (HDR): tone down to 8 bits
        f = np.frombuffer(u, "<f2", n * 4, p).astype(np.float32).reshape(n, 4)
        out[:] = np.clip(f / (1.0 + f) * 2.0 * 255, 0, 255).astype(np.uint8)
        out[:, 3] = 255
    else:
        raise VTFError(f"VTF format {fmt}")
    return out.reshape(h, w, 4)


def to_dds(u):
    """VTF bytes -> DDS bytes"""
    i = info(u)
    lv = _levels(u, i)
    w, h = i["w"], i["h"]
    if i["fmt"] in DXT:
        four, bs = DXT[i["fmt"]]
        body = b"".join(u[p:p + _size(i["fmt"], lw, lh)] for lw, lh, p in lv)
        flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | 0x20000
        hdr = struct.pack("<4sIIIIIII44x", b"DDS ", 124, flags, h, w, _size(i["fmt"], w, h), 0, len(lv))
        pf = struct.pack("<II4sIIIII", 32, 0x4, four, 0, 0, 0, 0, 0)
        caps = struct.pack("<IIII4x", 0x1000 | 0x8 | 0x400000, 0, 0, 0)
        return hdr + pf + caps + body
    from ...core import dxt
    return dxt.dds_dxt5(_rgba(u, i["fmt"], w, h, lv[0][2]))


def rgba(u):
    """VTF -> (h, w, 4) uint8 of the largest mip"""
    from ...core import dds
    d = to_dds(u)
    w, h, px, _i = dds.decode(d)
    return np.frombuffer(px, np.uint8).reshape(h, w, 4)
