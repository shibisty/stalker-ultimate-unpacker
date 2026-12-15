"""TGA decoder (numpy): uncompressed and RLE, true colour, grey and colour-mapped, 8/15/16/24/32 bits. Qt's own TGA
reader refuses files without the TrueVision 2.0 footer, and the early X-Ray builds have many of those."""
import struct

import numpy as np


class TgaError(ValueError):
    pass


def _unrle(b, p, count, px):
    out = bytearray(count * px)
    o, n = 0, len(b)
    while o < len(out) and p < n:
        h = b[p]
        p += 1
        k = (h & 0x7F) + 1
        if h & 0x80:
            out[o:o + k * px] = b[p:p + px] * k
            p += px
        else:
            out[o:o + k * px] = b[p:p + k * px]
            p += k * px
        o += k * px
    return bytes(out)


def decode(data):
    """-> (width, height, RGBA bytes)"""
    if len(data) < 18:
        raise TgaError("not a TGA file")
    idlen, cmtype, itype, cmfirst, cmlen, cmbits, _x, _y, w, h, bpp, desc = struct.unpack_from("<BBBHHBHHHHBB", data, 0)
    if itype not in (1, 2, 3, 9, 10, 11) or not w or not h or w > 16384 or h > 16384:
        raise TgaError("unsupported TGA")
    p = 18 + idlen
    pal = None
    if cmtype == 1:
        cb = (cmbits + 7) // 8
        pal = np.frombuffer(data, np.uint8, cmlen * cb, p).reshape(cmlen, cb)
        p += cmlen * cb
    px = (bpp + 7) // 8
    raw = _unrle(data, p, w * h, px) if itype >= 9 else data[p:p + w * h * px]
    if len(raw) < w * h * px:
        raise TgaError("TGA is cut")
    a = np.frombuffer(raw, np.uint8, w * h * px).reshape(h, w, px)
    img = np.empty((h, w, 4), np.uint8)
    img[..., 3] = 255
    kind = itype & 3

    def from_bgr(src, bits):
        if bits in (15, 16):
            v = src[..., 0].astype(np.uint16) | (src[..., 1].astype(np.uint16) << 8)
            img[..., 0] = ((v >> 10) & 31) * 255 // 31
            img[..., 1] = ((v >> 5) & 31) * 255 // 31
            img[..., 2] = (v & 31) * 255 // 31
        else:
            img[..., 0], img[..., 1], img[..., 2] = src[..., 2], src[..., 1], src[..., 0]
            if bits == 32:
                img[..., 3] = src[..., 3]
    if kind == 3:
        img[..., 0] = img[..., 1] = img[..., 2] = a[..., 0]
        if px == 2:
            img[..., 3] = a[..., 1]
    elif kind == 1:
        if pal is None:
            raise TgaError("colour map is missing")
        idx = a[..., 0].astype(np.int64) if px == 1 else (a[..., 0].astype(np.int64) | (a[..., 1].astype(np.int64) << 8))
        from_bgr(pal[np.clip(idx - cmfirst, 0, len(pal) - 1)], cmbits)
    else:
        from_bgr(a, bpp)
    if not desc & 0x20:   # origin at the bottom
        img = img[::-1]
    if desc & 0x10:       # origin at the right
        img = img[:, ::-1]
    return w, h, np.ascontiguousarray(img).tobytes()
