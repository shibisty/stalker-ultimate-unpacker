"""DDS decoder (numpy): DXT1/3/5, ATI1/ATI2, uncompressed RGB(A)/luminance/alpha. Returns the top mip (or a
cube face) as RGBA8."""
import struct

import numpy as np


class DdsError(ValueError):
    pass


def _rgb565(c):
    r = ((c >> 11) & 31).astype(np.uint16)
    g = ((c >> 5) & 63).astype(np.uint16)
    b = (c & 31).astype(np.uint16)
    return np.stack([(r * 527 + 23) >> 6, (g * 259 + 33) >> 6, (b * 527 + 23) >> 6], -1).astype(np.uint16)


def _unblock(px, bw, bh):
    """(blocks, 16, C) -> (bh*4, bw*4, C)"""
    c = px.shape[-1]
    return px.reshape(bh, bw, 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, c)


def _color_block(blk, dxt1):
    c0 = blk[:, 0].astype(np.uint16) | (blk[:, 1].astype(np.uint16) << 8)
    c1 = blk[:, 2].astype(np.uint16) | (blk[:, 3].astype(np.uint16) << 8)
    p0, p1 = _rgb565(c0), _rgb565(c1)
    pal = np.zeros((len(blk), 4, 4), np.uint16)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[:, :, 3] = 255
    four = (c0 > c1) | (not dxt1)
    f = four[:, None]
    pal[:, 2, :3] = np.where(f, (2 * p0 + p1 + 1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(f, (p0 + 2 * p1 + 1) // 3, 0)
    if dxt1:
        pal[:, 3, 3] = np.where(four, 255, 0)
    bits = blk[:, 4:8].astype(np.uint32)
    code = bits[:, 0] | (bits[:, 1] << 8) | (bits[:, 2] << 16) | (bits[:, 3] << 24)
    idx = (code[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    return np.take_along_axis(pal, idx[:, :, None].astype(np.intp), 1).astype(np.uint8)


def _alpha_block(blk):
    """BC4-style 8 bytes -> (blocks, 16) uint8"""
    a0 = blk[:, 0].astype(np.int32)
    a1 = blk[:, 1].astype(np.int32)
    pal = np.zeros((len(blk), 8), np.int32)
    pal[:, 0], pal[:, 1] = a0, a1
    gt = a0 > a1
    for i in range(1, 7):
        pal[:, i + 1] = np.where(gt, ((7 - i) * a0 + i * a1) // 7, np.where(i < 5, ((5 - i) * a0 + i * a1) // 5, 0 if i == 5 else 255))
    code = np.zeros(len(blk), np.uint64)
    for i in range(6):
        code |= blk[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    idx = (code[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)
    return np.take_along_axis(pal, idx.astype(np.intp), 1).astype(np.uint8)


def info(data):
    if len(data) < 128 or data[:4] != b"DDS ":
        raise DdsError("not a DDS file")
    h, w = struct.unpack_from("<II", data, 12)
    depth, mips = struct.unpack_from("<II", data, 24)
    pf_flags, fourcc, bits, rm, gm, bm, am = struct.unpack_from("<I4sIIIII", data, 80)
    caps2 = struct.unpack_from("<I", data, 112)[0]
    off = 128
    fmt = ""
    if pf_flags & 4:
        fmt = fourcc.decode("latin1").strip("\0 ")
        if fmt == "DX10":
            dxgi = struct.unpack_from("<I", data, 128)[0]
            off = 148
            fmt = {71: "DXT1", 72: "DXT1", 74: "DXT3", 75: "DXT3", 77: "DXT5", 78: "DXT5", 80: "ATI1", 83: "ATI2",
                   28: "RGBA8", 29: "RGBA8", 87: "BGRA8", 91: "BGRA8", 98: "BC7", 99: "BC7", 95: "BC6H"}.get(dxgi, f"DXGI {dxgi}")
    elif bits:
        fmt = {(32, True): "ARGB8", (32, False): "XRGB8", (24, False): "RGB8", (16, True): "ARGB16", (16, False): "RGB565",
               (8, False): "L8", (8, True): "A8"}.get((bits, bool(pf_flags & 1) or (pf_flags & 2 and bits == 8)), f"{bits} bit")
    return {"width": w, "height": h, "mips": max(1, mips), "format": fmt, "cube": bool(caps2 & 0x200), "offset": off,
            "bits": bits, "masks": (rm, gm, bm, am), "pf_flags": pf_flags}


def decode(data):
    """-> (width, height, RGBA bytes, info dict)"""
    i = info(data)
    w, h, fmt, off = i["width"], i["height"], i["format"], i["offset"]
    if w == 0 or h == 0 or w > 16384 or h > 16384:
        raise DdsError("bad size")
    buf = np.frombuffer(data, np.uint8, offset=off)
    if fmt == "BC7":
        from . import bc7
        need = ((w + 3) // 4) * ((h + 3) // 4) * 16
        if len(buf) < need:
            raise DdsError("file is cut")
        return w, h, np.ascontiguousarray(bc7.decode(buf, w, h)).tobytes(), i
    if fmt in ("DXT1", "DXT2", "DXT3", "DXT4", "DXT5", "ATI1", "ATI2", "BC4U", "BC5U"):
        bw, bh = (w + 3) // 4, (h + 3) // 4
        bs = 8 if fmt in ("DXT1", "ATI1", "BC4U") else 16
        need = bw * bh * bs
        if len(buf) < need:   # some tools write one block row / column short (LA DC ui textures): pad, do not fail
            if len(buf) < need // 2:
                raise DdsError("file is cut")
            buf, i["cut"] = np.concatenate([buf, np.zeros(need - len(buf), np.uint8)]), need - len(buf)
        blk = buf[:need].reshape(-1, bs)
        if fmt == "DXT1":
            px = _color_block(blk, True)
        elif fmt in ("DXT2", "DXT3"):
            px = _color_block(blk[:, 8:], False)
            a = blk[:, :8]
            nib = np.stack([a & 15, a >> 4], -1).reshape(len(blk), 16)
            px[:, :, 3] = nib * 17
        elif fmt in ("DXT4", "DXT5"):
            px = _color_block(blk[:, 8:], False)
            px[:, :, 3] = _alpha_block(blk[:, :8])
        elif fmt in ("ATI1", "BC4U"):
            r = _alpha_block(blk)
            px = np.stack([r, r, r, np.full_like(r, 255)], -1)
        else:  # ATI2 / BC5: X, Y of a normal; Z is rebuilt
            x = _alpha_block(blk[:, :8]).astype(np.float32) / 127.5 - 1
            y = _alpha_block(blk[:, 8:]).astype(np.float32) / 127.5 - 1
            z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
            px = np.stack([(x + 1) * 127.5, (y + 1) * 127.5, (z + 1) * 127.5, np.full_like(x, 255)], -1).astype(np.uint8)
        img = _unblock(px, bw, bh)[:h, :w]
    elif i["bits"] in (8, 16, 24, 32) and not (i["pf_flags"] & 4 and fmt not in ("RGBA8", "BGRA8")):
        bpp = i["bits"] // 8 if not i["pf_flags"] & 4 else 4
        need = w * h * bpp
        if len(buf) < need:
            if len(buf) < need // 2:
                raise DdsError("file is cut")
            buf, i["cut"] = np.concatenate([buf, np.zeros(need - len(buf), np.uint8)]), need - len(buf)
        raw = buf[:need].reshape(h, w, bpp)
        v = np.zeros((h, w), np.uint32)
        for k in range(bpp):
            v |= raw[:, :, k].astype(np.uint32) << (8 * k)
        masks = i["masks"]
        if i["pf_flags"] & 4:
            masks = (0xFF, 0xFF00, 0xFF0000, 0xFF000000) if fmt == "RGBA8" else (0xFF0000, 0xFF00, 0xFF, 0xFF000000)
        img = np.zeros((h, w, 4), np.uint8)
        lum = bool(i["pf_flags"] & 0x20000) or (bpp == 1 and masks[0] and not masks[1])
        for c, m in enumerate(masks):
            if not m:
                img[:, :, c] = 255 if c == 3 else 0
                continue
            sh = (m & -m).bit_length() - 1
            mx = m >> sh
            img[:, :, c] = ((v & m) >> sh).astype(np.float32) * (255.0 / mx)
        if lum:
            img[:, :, 1] = img[:, :, 2] = img[:, :, 0]
        if bpp == 1 and not masks[0] and masks[3]:
            img[:, :, :3] = 255
    else:
        raise DdsError(f"unsupported DDS format: {fmt}")
    return w, h, np.ascontiguousarray(img).tobytes(), i


def _level_size(i, w, h):
    fmt = i["format"]
    if fmt in ("DXT1", "ATI1", "BC4U"):
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
    if fmt in ("DXT2", "DXT3", "DXT4", "DXT5", "ATI2", "BC5U", "BC7"):
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    bpp = 4 if i["pf_flags"] & 4 else max(1, i["bits"] // 8)
    return w * h * bpp


def decode_cube(data):
    """A cube map -> (size, [RGBA bytes of the faces +X, -X, +Y, -Y, +Z, -Z]); each face is stored with its mips."""
    i = info(data)
    if not i["cube"]:
        raise DdsError("not a cube map")
    w, h, off = i["width"], i["height"], i["offset"]
    face = 0
    for m in range(i["mips"]):
        face += _level_size(i, max(1, w >> m), max(1, h >> m))
    out = []
    for k in range(6):
        part = data[:off] + data[off + k * face: off + (k + 1) * face]
        _w, _h, px, _i = decode(part)
        out.append(px)
    return w, out
