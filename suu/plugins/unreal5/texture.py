"""Texture2D of cooked UE5 packages: the native data after the properties - strip flags, cooked platform data
(size, pixel format, mips with bulk data inline / in .ubulk / .uptnl) or virtual texture data (128 px tiles with
borders, Morton order, chunks in .ubulk) - turned into a DDS of the largest mip not bigger than max_size. A port of
gmvjs texture.ts (decoding is left to core.dds)."""
import struct



class TextureError(ValueError):
    pass


def _fail(what):
    raise TextureError(f"текстура UE5: {what}")


F_INLINE, F_SEPARATE, F_OPTIONAL, F_MEMMAP = 0x40, 0x100, 0x800, 0x1000


def read_bulk(r, bulk):
    """FByteBulkData of a zen package: an index into its bulk map -> ("inline", bytes) | (file, offset, size) | None;
    file is "ubulk", "uptnl" or "m.ubulk" """
    i = r.i32()
    if i < 0:
        return None
    if i >= len(bulk):
        _fail(f"bulk-данные {i} вне карты ({len(bulk)})")
    off, _dup, size, flags = bulk[i]
    if flags & F_INLINE or not flags & (F_SEPARATE | F_OPTIONAL | F_MEMMAP):
        return ("inline", bytes(r.bytes(size)))
    return ("uptnl" if flags & F_OPTIONAL else "m.ubulk" if flags & F_MEMMAP else "ubulk", off, size)


def load_bulk(ref, read):
    return ref[1] if ref[0] == "inline" else read(ref[0], ref[1], ref[2])


class UeTexture:
    pass


def _u32arr(r):
    n = r.i32()
    if n < 0 or n > 1 << 24:
        _fail(f"массив {n}")
    return list(struct.unpack_from(f"<{n}I", r.u, r.need(n * 4)))


def read_texture2d(r, pk):
    """the native part of a Texture2D export (r right after the properties) -> UeTexture or None (not cooked)"""
    if r.bool32():
        r.bytes(16)
    r.u16()
    r.u16()
    if not r.bool32():
        return None
    serialize_mips = r.bool32()
    found = None
    while True:
        fmt = r.fname()
        if fmt == "None":
            break
        at = r.p
        skip = at + r.i64()
        if found is None:
            found = _platform_data(r, pk, serialize_mips)
        r.p = skip
    return found


def _platform_data(r, pk, serialize_mips):
    if r.u8():
        _fail("данные из кэша DDC (не cooked)")
    r.bytes(15)
    width, height, packed = r.i32(), r.i32(), r.u32()
    t = UeTexture()
    t.format = r.fstring()
    if packed & (1 << 30):
        r.bytes(8)
    if packed & (1 << 29):
        _fail("CPU-копия текстуры не поддерживается")
    r.i32()
    n = r.i32()
    if n < 0 or n > 32:
        _fail(f"число мипов {n}")
    t.mips = []
    for _ in range(n):
        data = read_bulk(r, pk.bulk) if serialize_mips else None
        w, h = r.i32(), r.i32()
        r.i32()
        t.mips.append((w, h, data))
    t.vt = _vt(r, pk) if r.bool32() else None
    if t.vt:
        t.width, t.height = t.vt["width"], t.vt["height"]
    else:
        t.width, t.height = (t.mips[0][0], t.mips[0][1]) if t.mips else (width, height)
    t.slices = packed & 0x1FFFFFFF
    return t


def _vt(r, pk):
    r.bool32()
    nl = r.u32()
    if nl < 1 or nl > 8:
        _fail(f"слоёв VT {nl}")
    r.u32()
    r.u32()
    v = {"tile_size": r.u32(), "border": r.u32(), "tile_data_offset": _u32arr(r)}
    v["num_mips"], v["width"], v["height"] = r.u32(), r.u32(), r.u32()
    v["chunk_index"], v["base_offset"] = _u32arr(r), _u32arr(r)
    tod = []
    for _ in range(r.i32()):
        w, h, mx = r.u32(), r.u32(), r.u32()
        tod.append((w, h, mx, _u32arr(r), _u32arr(r)))
    v["tod"] = tod
    _u32arr(r)
    _u32arr(r)
    if _u32arr(r):
        _fail("устаревший формат VT (TileOffsetInChunk)")
    v["layers"] = [r.fstring() for _ in range(nl)]
    for _ in range(nl):
        r.bytes(16)
    chunks = []
    for _ in range(r.i32()):
        r.bytes(20)
        size = r.u32()
        r.u32()
        codec = []
        for _l in range(nl):
            codec.append(r.u8())
            r.u32()
        chunks.append((size, codec, read_bulk(r, pk.bulk)))
    v["chunks"] = chunks
    return v


# pixel format -> (block side, bytes per block, DDS FourCC or DXGI format)
FORMATS = {"PF_DXT1": (4, 8, b"DXT1"), "PF_DXT3": (4, 16, b"DXT3"), "PF_DXT5": (4, 16, b"DXT5"),
           "PF_BC4": (4, 8, b"ATI1"), "PF_BC5": (4, 16, b"ATI2"), "PF_BC7": (4, 16, 98),
           "PF_B8G8R8A8": (1, 4, "bgra"), "PF_R8G8B8A8": (1, 4, "rgba"), "PF_G8": (1, 1, "g8"),
           "PF_FloatRGBA": (1, 8, "half")}


def supported(fmt):
    return fmt in FORMATS


def _dds(fmt, w, h, data):
    block, bpb, kind = FORMATS[fmt]
    hdr_flags = 0x1 | 0x2 | 0x4 | 0x1000
    dx10 = b""
    if isinstance(kind, bytes):
        pf = struct.pack("<II4sIIIII", 32, 0x4, kind, 0, 0, 0, 0, 0)
        pitch = max(1, (w + 3) // 4) * bpb
        hdr_flags |= 0x80000
    elif isinstance(kind, int):
        pf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
        dx10 = struct.pack("<IIIII", kind, 3, 0, 1, 0)
        pitch = max(1, (w + 3) // 4) * bpb
        hdr_flags |= 0x80000
    else:
        import numpy as np
        a = np.frombuffer(data, np.uint8)
        if kind == "bgra":
            px = a[:w * h * 4].reshape(-1, 4)[:, [2, 1, 0, 3]]
        elif kind == "rgba":
            px = a[:w * h * 4].reshape(-1, 4)
        elif kind == "g8":
            g = a[:w * h]
            px = np.stack([g, g, g, np.full_like(g, 255)], 1)
        else:
            f = np.frombuffer(data, "<f2")[:w * h * 4].astype(np.float32)
            px = np.clip(np.rint(f * 255), 0, 255).astype(np.uint8).reshape(-1, 4)
        data = np.ascontiguousarray(px, np.uint8).tobytes()
        pf = struct.pack("<II4sIIIII", 32, 0x41, b"\0\0\0\0", 32, 0xFF, 0xFF00, 0xFF0000, 0xFF000000)
        pitch = w * 4
        hdr_flags |= 0x8
    hdr = struct.pack("<4sIIIIIII44x", b"DDS ", 124, hdr_flags, h, w, pitch, 0, 1)
    caps = struct.pack("<IIII4x", 0x1000, 0, 0, 0)
    return hdr + pf + caps + dx10 + bytes(data)


def _need(fmt, w, h):
    block, bpb, _k = FORMATS[fmt]
    return ((w + block - 1) // block) * ((h + block - 1) // block) * bpb


def to_dds(t, read, max_size=2048):
    """UeTexture -> (DDS bytes, width, height, pixel format) at the largest mip not bigger than max_size"""
    fmt = t.vt["layers"][0] if t.vt else t.format
    if fmt not in FORMATS:
        _fail(f"формат {fmt} не поддерживается")
    if t.vt:
        w, h, data = _vt_level(t.vt, fmt, read, max_size)
        return _dds(fmt, w, h, data), w, h, fmt
    avail = [m for m in t.mips if m[2]]
    if not avail:
        _fail("нет данных мипов")
    m = next((x for x in avail if max(x[0], x[1]) <= max_size), avail[-1])
    data = load_bulk(m[2], read)
    if len(data) < _need(fmt, m[0], m[1]):
        _fail(f"мало данных мипа: {len(data)}")
    return _dds(fmt, m[0], m[1], data[:_need(fmt, m[0], m[1]) if FORMATS[fmt][0] == 4 else len(data)]), m[0], m[1], fmt


def morton2(x, y):
    r = 0
    for i in range(16):
        r |= (((x >> i) & 1) << (2 * i)) | (((y >> i) & 1) << (2 * i + 1))
    return r


def _tile_offset(tod, addr):
    a, offs = tod[3], tod[4]
    if not a:
        return 0xFFFFFFFF
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if a[mid] <= addr:
            lo = mid
        else:
            hi = mid - 1
    base = offs[lo]
    return base if base == 0xFFFFFFFF else base + (addr - a[lo])


def _vt_level(vt, fmt, read, max_size):
    level = 0
    while level < vt["num_mips"] - 1 and max(vt["width"] >> level, vt["height"] >> level) > max_size:
        level += 1
    w, h = max(1, vt["width"] >> level), max(1, vt["height"] >> level)
    T = vt["tile_size"]
    return vt_region(vt, fmt, read, level, 0, 0, (w + T - 1) // T, (h + T - 1) // T, (w, h))


def vt_region(vt, fmt, read, level, tx0, ty0, tx1, ty1, size=None):
    """tiles [tx0, tx1) x [ty0, ty1) of a virtual texture mip -> (width, height, block data); size: the pixel size
    of the output when it is less than the tiles (a whole small mip)"""
    if level >= len(vt["tod"]):
        _fail(f"нет таблицы тайлов мипа {level}")
    tod = vt["tod"][level]
    ci, base = vt["chunk_index"][level], vt["base_offset"][level]
    _size, codec, ref = vt["chunks"][ci]
    if codec[0] != 4:
        _fail(f"кодек тайлов VT {codec[0]}")
    if ref is None:
        _fail("нет данных чанка VT")
    block, bpb, _k = FORMATS[fmt]
    tile_bytes = vt["tile_data_offset"][-1]
    T, B = vt["tile_size"], vt["border"]
    if B % block or T % block:
        _fail("граница тайла не кратна блоку")
    w, h = size or ((tx1 - tx0) * T, (ty1 - ty0) * T)
    pb, inner, boff = (T + 2 * B) // block, T // block, B // block
    bw, bh = (w + block - 1) // block, (h + block - 1) // block
    tiles = []
    for ty in range(ty0, min(ty1, tod[1])):
        for tx in range(tx0, min(tx1, tod[0])):
            to = _tile_offset(tod, morton2(tx, ty))
            if to != 0xFFFFFFFF and base != 0xFFFFFFFF:
                tiles.append((tx, ty, base + to * tile_bytes))
    out = bytearray(bw * bh * bpb)
    if not tiles:
        return w, h, bytes(out)
    lo, hi = min(x[2] for x in tiles), max(x[2] for x in tiles) + tile_bytes
    if ref[0] == "inline":
        data = ref[1][lo:hi]
    else:
        data = read(ref[0], ref[1] + lo, min(hi, ref[2]) - lo)
    for tx, ty, src in tiles:
        src -= lo
        if src + tile_bytes > len(data):
            _fail("тайл за концом чанка")
        cols = min(inner, bw - (tx - tx0) * inner)
        if cols <= 0:
            continue
        for y in range(inner):
            oy = (ty - ty0) * inner + y
            if oy >= bh:
                break
            a = src + ((y + boff) * pb + boff) * bpb
            d = (oy * bw + (tx - tx0) * inner) * bpb
            out[d:d + cols * bpb] = data[a:a + cols * bpb]
    return w, h, bytes(out)


def region_dds(t, read, level, tx0, ty0, tx1, ty1):
    """a block of tiles of a virtual texture's mip as a DDS"""
    fmt = t.vt["layers"][0]
    if fmt not in FORMATS:
        _fail(f"формат {fmt} не поддерживается")
    w, h, data = vt_region(t.vt, fmt, read, level, tx0, ty0, tx1, ty1)
    return _dds(fmt, w, h, data)


def to_rgba(t, read, max_size=4096):
    """UeTexture -> RGBA pixels (h, w, 4) uint8 of the largest mip not bigger than max_size"""
    import numpy as np
    fmt = t.vt["layers"][0] if t.vt else t.format
    if not t.vt and fmt in ("PF_B8G8R8A8", "PF_R8G8B8A8") and fmt in FORMATS:
        avail = [m for m in t.mips if m[2]]
        if not avail:
            _fail("нет данных мипов")
        m = next((x for x in avail if max(x[0], x[1]) <= max_size), avail[-1])
        a = np.frombuffer(load_bulk(m[2], read), np.uint8)[:m[0] * m[1] * 4].reshape(m[1], m[0], 4)
        return a[..., [2, 1, 0, 3]] if fmt == "PF_B8G8R8A8" else a
    from ...core import dds
    d = to_dds(t, read, max_size)[0]
    w, h, px, _i = dds.decode(d)
    return np.frombuffer(px, np.uint8).reshape(h, w, 4)
