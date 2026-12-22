"""A small DXT5 (BC3) encoder in numpy, for textures made by the program (normal maps turned into X-Ray bumps,
TGA / BMP textures of other games): colour endpoints from the block's box in RGB (inset a little), alpha endpoints
min / max, every texel to its nearest palette entry. Not a quality compressor, but what the game reads."""
import struct

import numpy as np

CHUNK = 16384                # blocks at a time (memory)


def _blocks(img):
    h, w = img.shape[:2]
    H, W = (h + 3) // 4 * 4, (w + 3) // 4 * 4
    if (H, W) != (h, w):
        img = np.pad(img, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
    return img.reshape(H // 4, 4, W // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)


def _to565(c):
    c = np.clip(np.rint(c), 0, 255).astype(np.int32)
    return ((c[..., 0] * 31 + 127) // 255 << 11) | ((c[..., 1] * 63 + 127) // 255 << 5) | ((c[..., 2] * 31 + 127) // 255)


def _from565(v):
    r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.float32)


def _encode(blk):
    n = len(blk)
    rgb = blk[..., :3].astype(np.float32)
    a = blk[..., 3].astype(np.float32)
    # colour: the box, inset by 1/16 as common encoders do
    lo, hi = rgb.min(1), rgb.max(1)
    inset = (hi - lo) / 16.0
    c0, c1 = _to565(hi - inset), _to565(lo + inset)
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    p0, p1 = _from565(c0), _from565(c1)
    pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1)              # (n, 4, 3)
    d = ((rgb[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)                     # (n, 16, 4)
    ci = d.argmin(-1).astype(np.uint32)
    ci[c0 == c1] = 0
    cbits = (ci << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    # alpha: 8 levels between max and min
    a0, a1 = a.max(1), a.min(1)
    k = np.arange(8, dtype=np.float32)
    apal = np.empty((n, 8), np.float32)
    apal[:, 0], apal[:, 1] = a0, a1
    for j in range(1, 7):
        apal[:, j + 1] = ((7 - j) * a0 + j * a1) / 7.0
    ai = np.abs(a[:, :, None] - apal[:, None, :]).argmin(-1).astype(np.uint64)
    ai[a0 == a1] = 0
    abits = (ai << (3 * np.arange(16, dtype=np.uint64))).sum(1).astype(np.uint64)
    out = np.zeros((n, 16), np.uint8)
    out[:, 0], out[:, 1] = a0.astype(np.uint8), a1.astype(np.uint8)
    for j in range(6):
        out[:, 2 + j] = ((abits >> np.uint64(8 * j)) & np.uint64(255)).astype(np.uint8)
    out[:, 8], out[:, 9] = c0 & 255, c0 >> 8
    out[:, 10], out[:, 11] = c1 & 255, c1 >> 8
    for j in range(4):
        out[:, 12 + j] = (cbits >> (8 * j)) & 255
    del k
    return out


def encode_dxt5(img):
    """(h, w, 4) RGBA uint8 -> DXT5 blocks bytes (native_rs dxt.rs when built: the same encoder, in parallel)"""
    b = _blocks(np.ascontiguousarray(img, np.uint8))
    from .fast import native
    if native is not None and hasattr(native, "dxt5"):
        return native.dxt5(np.ascontiguousarray(b).tobytes())
    return b"".join(_encode(b[i:i + CHUNK]).tobytes() for i in range(0, len(b), CHUNK))


def mips(img):
    out = [img]
    while out[-1].shape[0] > 1 or out[-1].shape[1] > 1:
        a = out[-1].astype(np.uint16)
        if a.shape[0] > 1:
            a = (a[0:a.shape[0] // 2 * 2:2] + a[1:a.shape[0] // 2 * 2:2]) // 2
        if a.shape[1] > 1:
            a = (a[:, 0:a.shape[1] // 2 * 2:2] + a[:, 1:a.shape[1] // 2 * 2:2]) // 2
        out.append(a.astype(np.uint8))
    return out


def dds_dxt5(img, with_mips=True):
    """(h, w, 4) RGBA -> a DXT5 DDS with its mip chain"""
    h, w = img.shape[:2]
    levels = mips(img) if with_mips else [img]
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (0x20000 if with_mips else 0)
    linear = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    hdr = struct.pack("<4sIIIIIII44x", b"DDS ", 124, flags, h, w, linear, 0, len(levels))
    pf = struct.pack("<II4sIIIII", 32, 0x4, b"DXT5", 0, 0, 0, 0, 0)
    caps = struct.pack("<IIII4x", 0x1000 | (0x8 | 0x400000 if with_mips else 0), 0, 0, 0)
    return hdr + pf + caps + b"".join(encode_dxt5(lv) for lv in levels)


def encode_dxt1(img):
    """(h, w, 4) RGBA uint8 -> DXT1 blocks bytes, opaque (the alpha is not kept): the colour halves of the DXT5
    blocks, put in DXT1's four-colour order (c0 > c1; with c0 <= c1 a DXT1 block has a transparent index)"""
    b = np.frombuffer(encode_dxt5(img), np.uint8).reshape(-1, 16)[:, 8:].copy()
    c = b[:, :4].copy().view("<u2")
    idx = b[:, 4:].copy().view("<u4")[:, 0]
    swap = c[:, 0] < c[:, 1]
    c[swap] = c[swap][:, ::-1]
    idx[swap] ^= 0x55555555                    # indices 0 <-> 1, 2 <-> 3
    idx[c[:, 0] == c[:, 1]] = 0
    out = np.empty((len(b), 8), np.uint8)
    out[:, :4] = c.view(np.uint8)
    out[:, 4:] = idx.astype("<u4").view(np.uint8).reshape(-1, 4)
    return out.tobytes()


def dds_dxt1(img, with_mips=True):
    """(h, w, 4) RGBA -> an opaque DXT1 DDS with its mip chain: half the size of DXT5"""
    h, w = img.shape[:2]
    levels = mips(img) if with_mips else [img]
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (0x20000 if with_mips else 0)
    linear = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
    hdr = struct.pack("<4sIIIIIII44x", b"DDS ", 124, flags, h, w, linear, 0, len(levels))
    pf = struct.pack("<II4sIIIII", 32, 0x4, b"DXT1", 0, 0, 0, 0, 0)
    caps = struct.pack("<IIII4x", 0x1000 | (0x8 | 0x400000 if with_mips else 0), 0, 0, 0)
    return hdr + pf + caps + b"".join(encode_dxt1(lv) for lv in levels)
