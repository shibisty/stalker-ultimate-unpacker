"""OGSR Engine level files: level.fog_vol (DX11 volumetric fog boxes). level.puddles is plain LTX."""
import math
import struct


class FogVolError(ValueError):
    pass


def _line(b, p):
    """IReader::r_string: a line up to CR/LF, the line break skipped."""
    e = p
    while e < len(b) and b[e] not in (13, 10):
        e += 1
    s = b[p:e].decode("cp1251", "replace")
    if e < len(b) and b[e] == 13:
        e += 1
    if e < len(b) and b[e] == 10:
        e += 1
    return s, e


def _matrix(b, p):
    if p + 64 > len(b):
        raise FogVolError("file is cut")
    m = struct.unpack_from("<16f", b, p)
    return [m[0:4], m[4:8], m[8:12], m[12:16]], p + 64


def parse_fog_vol(b):
    """-> [{"profile", "matrix" (4 rows), "obstacles": [matrix]}]; version 3 as OGSR's r4_loader reads it."""
    if len(b) < 6:
        raise FogVolError("file is cut")
    ver, cnt = struct.unpack_from("<HI", b, 0)
    if ver != 3:
        raise FogVolError(f"unknown level.fog_vol version {ver}")
    p, out = 6, []
    for _ in range(cnt):
        prof, p = _line(b, p)
        m, p = _matrix(b, p)
        if p + 4 > len(b):
            raise FogVolError("file is cut")
        n = struct.unpack_from("<I", b, p)[0]
        p += 4
        obst = []
        for _ in range(n):
            o, p = _matrix(b, p)
            obst.append(o)
        out.append({"profile": prof, "matrix": m, "obstacles": obst})
    return out


def _fmt(v):
    return ", ".join(f"{x:.3f}" for x in v)


def fog_vol_text(b):
    """level.fog_vol as LTX-like text: one section per volume (the volume is a unit box scaled by the matrix)."""
    vols = parse_fog_vol(b)
    lines = [f"; level.fog_vol, version 3, {len(vols)} volume(s), decoded", ""]
    for i, v in enumerate(vols):
        m = v["matrix"]
        size = [math.sqrt(sum(c * c for c in m[k][:3])) for k in range(3)]
        lines += [f"[volume_{i}]", f"profile   = {v['profile']}", f"position  = {_fmt(m[3][:3])}",
                  f"size      = {_fmt(size)}", f"obstacles = {len(v['obstacles'])}"]
        lines += [f"matrix_{k}  = {_fmt(m[k])}" for k in range(4)]
        for j, o in enumerate(v["obstacles"]):
            osz = [math.sqrt(sum(c * c for c in o[k][:3])) for k in range(3)]
            lines.append(f"obstacle_{j} = position {_fmt(o[3][:3])}; size {_fmt(osz)}")
        lines.append("")
    return "\n".join(lines)
