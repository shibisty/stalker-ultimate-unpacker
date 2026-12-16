"""BC7 (BPTC) textures of DX11 mods (OGSR, Anomaly...): the C decoder of native/bcn.c through ctypes, or the same
algorithm in Python (slow: about 10 s for 1024 x 1024) when the native library is not built.
The tables and the decoding are Pillow's BcnDecode.c, which is in the public domain (CC0 1.0)."""
import ctypes
import os
import sys

import numpy as np

MODES = [(3, 4, 0, 0, 4, 0, 1, 0, 3, 0), (2, 6, 0, 0, 6, 0, 0, 1, 3, 0), (3, 6, 0, 0, 5, 0, 0, 0, 2, 0),
         (2, 6, 0, 0, 7, 0, 1, 0, 2, 0), (1, 0, 2, 1, 5, 6, 0, 0, 2, 3), (1, 0, 2, 0, 7, 8, 0, 0, 2, 2),
         (1, 0, 0, 0, 7, 7, 1, 0, 4, 0), (2, 6, 0, 0, 5, 5, 1, 0, 2, 0)]   # ns pb rb isb cb ab epb spb ib ib2
SI2 = [
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec,
    0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000, 0xf710, 0x008e, 0x7100, 0x08ce,
    0x008c, 0x7310, 0x3100, 0x8cce, 0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0,
    0x718e, 0x399c, 0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a,
    0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660, 0x0272, 0x04e4,
    0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718,
    0xccf0, 0x0fcc, 0x7744, 0xee22,
]
SI3 = [
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050, 0x5555a0a0,
    0x5a5a5050, 0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090, 0x94949494, 0xa4a4a4a4,
    0xa9a59450, 0x2a0a4250, 0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0, 0xa8a85454,
    0x6a6a4040, 0xa4a45000, 0x1a1a0500, 0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400,
    0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200, 0xa9a58000, 0x5090a0a8, 0xa8a09050,
    0x24242424, 0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50, 0x500aa550, 0xaaaa4444,
    0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600, 0xaa444444,
    0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
    0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000, 0x40804080, 0xa9a8a9a8, 0xaaaaaa44,
    0x2a4a5254,
]
AI0 = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
    6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
]
AI1 = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3,
    3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
    8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15,
    3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
]
AI2 = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8,
    15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
    15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8,
    15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
]
WEIGHTS = {2: (0, 21, 43, 64), 3: (0, 9, 18, 27, 37, 46, 55, 64), 4: (0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64)}


def _load_native():
    name = {"win32": "bcn.dll", "darwin": "bcn.dylib"}.get(sys.platform, "bcn.so")
    for d in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "native"),
              os.path.join(getattr(sys, "_MEIPASS", ""), "suu", "core", "native")):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            try:
                fn = ctypes.CDLL(p).bc7_decode
                fn.argtypes = (ctypes.c_char_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
                fn.restype = ctypes.c_int64
                return fn
            except (OSError, AttributeError):
                pass
    return None


_native = _load_native()
BACKEND = "native" if _native else "python"


def _bits(v, bit, n):
    return (v >> bit) & ((1 << n) - 1) if n else 0


def _expand(v, b):
    v = (v << (8 - b)) & 255
    return v | (v >> b)


def _block(blk):
    """16 bytes -> 16 RGBA tuples (Pillow's decode_bc7_block)."""
    v = int.from_bytes(blk, "little")
    if not v & 0xFF:
        return [(0, 0, 0, 255)] * 16
    mode = (v & 0xFF & -(v & 0xFF)).bit_length() - 1
    ns, pb, rb, isb, cb, ab, epb, spb, ib0, ib2m = MODES[mode]
    bit = mode + 1
    part = _bits(v, bit, pb); bit += pb
    rot = _bits(v, bit, rb); bit += rb
    sel = _bits(v, bit, isb); bit += isb
    ne = ns * 2
    ep = [[0, 0, 0, 255] for _ in range(ne)]
    for c in range(3):
        for i in range(ne):
            ep[i][c] = _bits(v, bit, cb); bit += cb
    if ab:
        for i in range(ne):
            ep[i][3] = _bits(v, bit, ab); bit += ab
    if epb:
        cb += 1
        ab = ab + 1 if ab else 0
        for i in range(ne):
            p = _bits(v, bit, 1); bit += 1
            for c in range(4 if ab else 3):
                ep[i][c] = (ep[i][c] << 1) | p
    if spb:
        cb += 1
        ab = ab + 1 if ab else 0
        for i in range(0, ne, 2):
            p = _bits(v, bit, 1); bit += 1
            for j in (0, 1):
                for c in range(4 if ab else 3):
                    ep[i + j][c] = (ep[i + j][c] << 1) | p
    for e in ep:
        for c in range(3):
            e[c] = _expand(e[c], cb)
        if ab:
            e[3] = _expand(e[3], ab)
    cw = WEIGHTS[ib0]
    aw = WEIGHTS[ib2m if (ab and ib2m) else ib0]
    cib, aib = bit, bit + 16 * ib0 - ns
    out = []
    for i in range(16):
        s = (1 & (SI2[part] >> i) if ns == 2 else 3 & (SI3[part] >> (2 * i)) if ns == 3 else 0) * 2
        ib = ib0
        if i == 0 or (ns == 2 and i == AI0[part]) or (ns == 3 and i in (AI1[part], AI2[part])):
            ib -= 1
        i0 = _bits(v, cib, ib); cib += ib
        if ab and ib2m:
            ib2 = ib2m - 1 if i == 0 else ib2m
            i1 = _bits(v, aib, ib2); aib += ib2
            s0, s1 = (aw[i1], cw[i0]) if sel else (cw[i0], aw[i1])
        else:
            s0 = s1 = cw[i0]
        e0, e1 = ep[s], ep[s + 1]
        px = [((64 - s0) * e0[c] + s0 * e1[c] + 32) >> 6 for c in range(3)] + [((64 - s1) * e0[3] + s1 * e1[3] + 32) >> 6]
        if rot:
            px[rot - 1], px[3] = px[3], px[rot - 1]
        out.append(tuple(px))
    return out


def decode(buf, w, h):
    """BC7 blocks -> (h, w, 4) uint8 RGBA."""
    bw, bh = (w + 3) // 4, (h + 3) // 4
    data = bytes(buf[:bw * bh * 16])
    if _native is not None:
        out = np.zeros((h, w, 4), np.uint8)
        _native(data, len(data), out.ctypes.data, w, h)
        return out
    full = np.zeros((bh * 4, bw * 4, 4), np.uint8)
    for n in range(min(bw * bh, len(data) // 16)):
        by, bx = divmod(n, bw)
        full[by * 4:by * 4 + 4, bx * 4:bx * 4 + 4] = np.array(_block(data[n * 16:n * 16 + 16]), np.uint8).reshape(4, 4, 4)
    return full[:h, :w]
