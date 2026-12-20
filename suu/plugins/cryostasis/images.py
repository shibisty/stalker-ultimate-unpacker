"""TGA / BMP (the game keeps some textures so) -> RGBA, and RGBA -> an uncompressed DDS (A8R8G8B8 with mipmaps) that
the viewer and X-Ray read."""
import struct

import numpy as np


def tga(u):
    """uncompressed or RLE TGA, 8 / 24 / 32 bits (true colour or grey) -> (h, w, 4) uint8 RGBA"""
    idl, cmt, it = u[0], u[1], u[2]
    w, h, bpp, desc = struct.unpack_from("<HHBB", u, 12)
    if cmt or it not in (2, 3, 10, 11) or bpp not in (8, 24, 32):
        raise ValueError(f"TGA type {it}/{bpp} not read")
    p, ch, n = 18 + idl, bpp // 8, w * h
    if it in (2, 3):
        px = np.frombuffer(u, np.uint8, n * ch, p).reshape(n, ch)
    else:
        out, k = np.empty((n, ch), np.uint8), 0
        while k < n:
            c = u[p]
            p += 1
            cnt = (c & 0x7F) + 1
            if c & 0x80:
                out[k:k + cnt] = np.frombuffer(u, np.uint8, ch, p)
                p += ch
            else:
                out[k:k + cnt] = np.frombuffer(u, np.uint8, cnt * ch, p).reshape(cnt, ch)
                p += cnt * ch
            k += cnt
        px = out
    rgba = np.empty((n, 4), np.uint8)
    if ch == 1:
        rgba[:, :3] = px[:, :1]
        rgba[:, 3] = 255
    else:
        rgba[:, 0], rgba[:, 1], rgba[:, 2] = px[:, 2], px[:, 1], px[:, 0]
        rgba[:, 3] = px[:, 3] if ch == 4 else 255
    img = rgba.reshape(h, w, 4)
    if not desc & 0x20:                     # bottom-up
        img = img[::-1]
    if desc & 0x10:
        img = img[:, ::-1]
    return np.ascontiguousarray(img)


def bmp(u):
    """uncompressed BMP, 8 (palette) / 24 / 32 bits -> (h, w, 4) uint8 RGBA"""
    if u[:2] != b"BM":
        raise ValueError("not a BMP")
    off = struct.unpack_from("<I", u, 10)[0]
    hs, w, h, _pl, bpp, comp = struct.unpack_from("<IiiHHI", u, 14)
    if comp not in (0, 3) or bpp not in (8, 24, 32):
        raise ValueError(f"BMP {bpp} bits, compression {comp} not read")
    flip, h = h > 0, abs(h)
    row = (w * bpp // 8 + 3) & ~3
    raw = np.frombuffer(u, np.uint8, row * h, off).reshape(h, row)
    rgba = np.empty((h, w, 4), np.uint8)
    if bpp == 8:
        ncol = struct.unpack_from("<I", u, 46)[0] or 256
        pal = np.frombuffer(u, np.uint8, ncol * 4, 14 + hs).reshape(ncol, 4)
        px = pal[raw[:, :w]]
        rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = px[..., 2], px[..., 1], px[..., 0], 255
    else:
        ch = bpp // 8
        px = raw[:, :w * ch].reshape(h, w, ch)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = px[..., 2], px[..., 1], px[..., 0]
        rgba[..., 3] = 255
    return np.ascontiguousarray(rgba[::-1] if flip else rgba)


def decode(u, ext):
    return tga(u) if ext == ".tga" else bmp(u)


def dds(img):
    """(h, w, 4) RGBA -> DDS A8R8G8B8 with a full mip chain"""
    h, w = img.shape[:2]
    levels = [img]
    while levels[-1].shape[0] > 1 or levels[-1].shape[1] > 1:
        a = levels[-1].astype(np.uint16)
        if a.shape[0] > 1:
            a = (a[0:a.shape[0] // 2 * 2:2] + a[1:a.shape[0] // 2 * 2:2]) // 2
        if a.shape[1] > 1:
            a = (a[:, 0:a.shape[1] // 2 * 2:2] + a[:, 1:a.shape[1] // 2 * 2:2]) // 2
        levels.append(a.astype(np.uint8))
    flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000            # caps height width pitch pixelformat mipmapcount
    hdr = struct.pack("<4sIIIIIII44x", b"DDS ", 124, flags, h, w, w * 4, 0, len(levels))
    pf = struct.pack("<IIIIIIII", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    caps = struct.pack("<IIII4x", 0x1000 | 0x8 | 0x400000, 0, 0, 0)
    body = b"".join(np.ascontiguousarray(lv[..., [2, 1, 0, 3]]).tobytes() for lv in levels)
    return hdr + pf + caps + body


BUMP_MAX = 1024              # bumps larger than this are halved down to it
GLOSS = 24                   # X-Ray's gloss (bump red) where the game has no specular map (SoC's own: 20-50)


def _fit(img, size):
    while max(img.shape[:2]) > size:
        a = img.astype(np.uint16)
        a = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) // 4 if min(a.shape[:2]) > 1 else a[::2, ::2]
        img = a.astype(np.uint8)
    return img


def bump(normal, specular=None):
    """the game's normal map (RGB = x y z, A = height) and specular map -> X-Ray's (bump, bump#) DDS:
    bump = gloss, z, y, x (R2 reads normal = bump.wzy, gloss = bump.x), bump# = the DXT error of x y z (+0.5) and
    the height (R2: Ne = bump.wzy + bump#.xyz - 1)"""
    from ...core import dds as dds_mod, dxt
    n = _fit(np.ascontiguousarray(normal, np.uint8), BUMP_MAX)
    h, w = n.shape[:2]
    if specular is not None:
        s = np.asarray(specular, np.float32)
        yi = (np.arange(h) * s.shape[0] // h)
        xi = (np.arange(w) * s.shape[1] // w)
        lum = s[yi][:, xi, :3].mean(-1)
        gloss = np.clip(lum * 0.3, 4, 255).astype(np.uint8)
    else:
        gloss = np.full((h, w), GLOSS, np.uint8)
    b = np.stack([gloss, n[..., 2], n[..., 1], n[..., 0]], -1)
    data = dxt.dds_dxt5(b)
    _w, _h, px, _i = dds_mod.decode(data)
    dec = np.frombuffer(px, np.uint8).reshape(h, w, 4).astype(np.int16)
    err = b.astype(np.int16) - dec
    e = np.empty((h, w, 4), np.uint8)
    e[..., 0] = np.clip(128 + err[..., 3], 0, 255)          # x (bump.w)
    e[..., 1] = np.clip(128 + err[..., 2], 0, 255)          # y (bump.z)
    e[..., 2] = np.clip(128 + err[..., 1], 0, 255)          # z (bump.y)
    e[..., 3] = n[..., 3]                                   # height
    return data, dxt.dds_dxt5(e)
