"""4A (Metro) textures: headerless DXT blocks split into files by side - "name.512" holds level 512 and the whole mip
chain below it, "name.1024" / ".2048" / ".4096" (Redux) only their own level. DXT1 or DXT5 by size (8 or 16 bytes per
4x4 block). Ported from gmvjs `@gmvjs/4a` texture.ts. Crunch pieces of Last Light (".512c") are not read yet."""
import re
import struct

PIECE_RE = re.compile(r"\.(512|1024|2048|4096)c?$", re.I)
SIDES = (4096, 2048, 1024, 512)


def _dxt(w, h, bpb):
    return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * bpb


def _chain(side, bpb):
    t, w = 0, side
    while w >= 1:
        t += _dxt(w, w, bpb)
        w >>= 1
    return t


def piece_format(side, nbytes):
    """-> (fourcc, mip levels) or None"""
    for fourcc, bpb in (("DXT1", 8), ("DXT5", 16)):
        if nbytes == _chain(side, bpb):
            return fourcc, side.bit_length()
        if nbytes == _dxt(side, side, bpb):
            return fourcc, 1
    return None


def dds_from_pieces(pieces):
    """pieces: [(side, bytes)] -> a DDS: the continuous chain from the biggest piece down to the one with mips"""
    used, fourcc, levels = [], None, 0
    for side, data in sorted(pieces, key=lambda x: -x[0]):
        f = piece_format(side, len(data))
        if f is None or (fourcc and f[0] != fourcc):
            continue
        if used and side * 2 != used[-1][0]:
            continue
        fourcc = f[0]
        used.append((side, data))
        levels += f[1]
        if f[1] > 1:
            break
    if not used:
        raise ValueError("4A: unknown texture format")
    top = used[0][0]
    bpb = 8 if fourcc == "DXT1" else 16
    hdr = bytearray(128)
    struct.pack_into("<4sIIIIII", hdr, 0, b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (0x20000 if levels > 1 else 0),
                     top, top, _dxt(top, top, bpb), 0)
    struct.pack_into("<I", hdr, 28, levels)
    struct.pack_into("<II4s", hdr, 76, 32, 0x4, fourcc.encode())
    struct.pack_into("<I", hdr, 108, 0x1000 | (0x400008 if levels > 1 else 0))
    return bytes(hdr) + b"".join(d for _s, d in used)


def texture_dds(read, base, max_side=4096):
    """read(path) -> bytes or None; base = "textures/<name>" (no extension) -> DDS bytes or None. max_side: the
    biggest piece taken (Redux keeps 4096 pieces: 16 MB each, too much for a viewer of a whole level)"""
    pieces = []
    for side in SIDES:
        if side > max_side:
            continue
        d = read(f"{base}.{side}")
        if d:
            pieces.append((side, d))
    return dds_from_pieces(pieces) if pieces else None


def texture_aliases(data):
    """scripts/texture_aliases.bin (Redux, Last Light): {alias: texture} - names levels and models still use for
    textures that were merged into others ("concrete\\concrete_opalubkaub" -> "concrete\\concrete_opalubka").
    A 4A config without field names: crc, size, u8, u32 count, then records (crc, size 9, u8, u32 alias, u32 name)
    as indices into the string table that follows."""
    from .foura_objects import _strings
    if not data or len(data) < 30 or data[0] not in (4, 5):
        return {}
    try:
        s1 = struct.unpack_from("<I", data, 5)[0]
        S = _strings(data[9 + s1 + 8:])
        d = data[9:9 + s1]
        n = struct.unpack_from("<I", d, 9)[0]
        p, out = 13, {}
        for _ in range(n):
            _crc, sz = struct.unpack_from("<II", d, p)
            if sz >= 9:
                a, b = struct.unpack_from("<II", d, p + 9)
                if a < len(S) and b < len(S):
                    out[S[a].lower().replace("\\", "/")] = S[b].lower().replace("\\", "/")
            p += 8 + sz
        return out
    except (struct.error, IndexError):
        return {}


def placeholder_dds(grey=128):
    """a 4x4 grey A8R8G8B8 DDS (a texture the game does not have: the level loads, the surface is plain)"""
    hdr = bytearray(128)
    struct.pack_into("<4sIIIIII", hdr, 0, b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8, 4, 4, 16, 0)
    struct.pack_into("<IIIIIIII", hdr, 76, 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    struct.pack_into("<I", hdr, 108, 0x1000)
    return bytes(hdr) + bytes([grey, grey, grey, 255]) * 16
